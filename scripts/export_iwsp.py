#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Export BF16 .iwsp sidecar adapters from daisyrose_heretic_v2_wsp.safetensors."""
from __future__ import annotations

import struct
from pathlib import Path
import torch
from safetensors import safe_open

ROOT = Path("/home/kongpop/AI/alr-dr")
SRC = ROOT / "wsp_artifacts/daisyrose_heretic_v2_wsp.safetensors"
OUT_DIR = ROOT / "wsp_artifacts"

MAGIC = b"IWSP0001"
HIDDEN = 5120
INTER = 17408

V1_LAYERS = [32, 34, 36, 38, 40, 42, 44, 46, 48]
ALL_LAYERS = [32, 34, 36, 38, 40, 42, 44, 46, 48, 51, 55, 59, 62, 63]


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.contiguous().to(torch.bfloat16).view(torch.uint16).cpu().numpy().tobytes()


def write_iwsp(out_path: Path, entries: list[tuple[int, list[float], torch.Tensor, torch.Tensor]], rank: int):
    buf = bytearray()
    buf += struct.pack("<8sIIII", MAGIC, len(entries), HIDDEN, INTER, rank)
    for layer_idx, scales, U, V in entries:
        assert U.shape == (rank, INTER), f"bad U {U.shape}"
        assert V.shape == (rank, HIDDEN), f"bad V {V.shape}"
        sc = (list(scales) + [0.0, 0.0, 0.0, 0.0])[:4]
        buf += struct.pack("<I4f", layer_idx, *sc)
        buf += to_bf16_bytes(U)
        buf += to_bf16_bytes(V)
    out_path.write_bytes(buf)
    # Round-trip header verification
    raw = out_path.read_bytes()
    m, nl, h, it, r = struct.unpack("<8sIIII", raw[:24])
    expected = 24 + nl * (20 + r * (it + h) * 2)
    assert m == MAGIC and nl == len(entries) and h == HIDDEN and it == INTER and r == rank
    assert len(raw) == expected, f"size mismatch {len(raw)} != {expected}"
    print(f"Exported {out_path.name:28s} layers={nl:2d} rank={r} bytes={len(raw):9,d} ({len(raw)/1e6:.2f} MB)")


def main():
    with safe_open(str(SRC), framework="pt", device="cpu") as f:
        # 1. WSP v1 (9 even mid layers, rank 1, ARA-orthogonalized)
        e_v1 = []
        for L in V1_LAYERS:
            p = f"layers.{L}"
            u = f.get_tensor(f"{p}.wsp_v1.u").unsqueeze(0)          # [1, 17408]
            v = f.get_tensor(f"{p}.wsp_v1.v_orth").unsqueeze(0)     # [1, 5120]
            s = [float(f.get_tensor(f"{p}.wsp_v1.scale").item())]
            e_v1.append((L, s, u, v))
        write_iwsp(OUT_DIR / "wsp_v1_orth.iwsp", e_v1, rank=1)

        # 2. Norm-matched random control v1
        e_r1 = []
        for L in V1_LAYERS:
            p = f"layers.{L}"
            u = f.get_tensor(f"{p}.rand_v1.u").unsqueeze(0)
            v = f.get_tensor(f"{p}.rand_v1.v").unsqueeze(0)
            s = [float(f.get_tensor(f"{p}.rand_v1.scale").item())]
            e_r1.append((L, s, u, v))
        write_iwsp(OUT_DIR / "rand_v1.iwsp", e_r1, rank=1)

        # 3. WSP v2.4 (14 mid+late layers, rank 4, ARA-orthogonalized)
        e_v24 = []
        for L in ALL_LAYERS:
            p = f"layers.{L}"
            U = f.get_tensor(f"{p}.wsp_v24.U")                      # [4, 17408]
            V = f.get_tensor(f"{p}.wsp_v24.V_orth").T.contiguous()  # [4, 5120]
            s = [float(x) for x in f.get_tensor(f"{p}.wsp_v24.scale").tolist()]
            e_v24.append((L, s, U, V))
        write_iwsp(OUT_DIR / "wsp_v24_orth.iwsp", e_v24, rank=4)

        # 4. WSP v2.4 mid-only (9 even layers 32..48, rank 4, ARA-orthogonalized)
        write_iwsp(OUT_DIR / "wsp_v24_mid_orth.iwsp", [e for e in e_v24 if e[0] in V1_LAYERS], rank=4)

        # 5. Norm-matched random control v2.4 (14 layers & 9 mid layers, rank 4)
        e_r24 = []
        for L in ALL_LAYERS:
            p = f"layers.{L}"
            U = f.get_tensor(f"{p}.rand_v24.U")
            V = f.get_tensor(f"{p}.rand_v24.V").T.contiguous()
            s = [float(x) for x in f.get_tensor(f"{p}.rand_v24.scale").tolist()]
            e_r24.append((L, s, U, V))
        write_iwsp(OUT_DIR / "rand_v24.iwsp", e_r24, rank=4)
        write_iwsp(OUT_DIR / "rand_mid_2p.iwsp", [e for e in e_r24 if e[0] in V1_LAYERS], rank=4)

        # 6. Sign-fixed hybrid WSP v2.4 (Step 4):
        #    Subspace 0: +u_think    -> v_concise   (always-positive <think> settling)
        #    Subspace 1: -U_v24[1]   -> v_antidoubt (ReLU fires ONLY on doubt/loop tokens!)
        #    Subspace 2: -U_v24[2]   -> v_close     (ReLU fires ONLY on mid-think tokens!)
        #    Subspace 3: +U_v24[3]   -> v_phase2    (ReLU fires ONLY after </think> in Phase 2!)
        e_hyb_mid = []
        e_hyb_taper = []
        e_pure_mid = []
        for L in ALL_LAYERS:
            p = f"layers.{L}"
            u_th = f.get_tensor(f"{p}.wsp_v1.u")
            U_raw = f.get_tensor(f"{p}.wsp_v24.U")                  # [4, 17408]
            V_orth = f.get_tensor(f"{p}.wsp_v24.V_orth").T.contiguous()  # [4, 5120]
            s_base = [float(x) for x in f.get_tensor(f"{p}.wsp_v24.scale").tolist()]
            U_hyb = torch.stack([u_th, -U_raw[1], -U_raw[2], U_raw[3]], dim=0)
            U_pure = torch.stack([-U_raw[0], -U_raw[1], -U_raw[2], U_raw[3]], dim=0)
            taper = 1.0 if L in V1_LAYERS else 0.4
            s_tap = [x * taper for x in s_base]
            e_hyb_taper.append((L, s_tap, U_hyb, V_orth))
            if L in V1_LAYERS:
                e_hyb_mid.append((L, s_base, U_hyb, V_orth))
                e_pure_mid.append((L, s_base, U_pure, V_orth))
        write_iwsp(OUT_DIR / "wsp_v24_fixed_mid.iwsp", e_hyb_mid, rank=4)
        write_iwsp(OUT_DIR / "wsp_v24_fixed_taper.iwsp", e_hyb_taper, rank=4)
        write_iwsp(OUT_DIR / "wsp_v24_pure_relu_mid.iwsp", e_pure_mid, rank=4)


if __name__ == "__main__":
    main()
