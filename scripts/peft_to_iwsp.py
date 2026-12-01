#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Convert a PEFT rank<=4 mlp.down_proj LoRA adapter into an Ignis Track B .iwsp file
plus an exact layer-wise Frobenius-norm-matched random control .iwsp.

Math equivalence (with IGNIS_WSP_RELU=0, IGNIS_WSP_GATES=1,1,1,1, IGNIS_WSP_SCALE=1.0):
  PEFT:  y = W x + (lora_alpha / r) * (lora_B @ (lora_A @ x))
  Ignis: residual += sum_{i=0..r-1} (scales[i] * dot(x, U[i])) * V[i]
  => U = lora_A [r, inter], V = lora_B.T [r, hidden], scales = [lora_alpha / r] * r
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

MAGIC = b"IWSP0001"
HIDDEN = 5120
INTER = 17408
LAYER_RE = re.compile(r"layers\.(\d+)\.mlp\.down_proj\.lora_(A|B)\.(?:default\.)?weight$")


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.contiguous().to(torch.bfloat16).view(torch.uint16).cpu().numpy().tobytes()


def write_iwsp(
    out_path: Path,
    entries: list[tuple[int, list[float], torch.Tensor, torch.Tensor]],
    rank: int,
    hidden: int = HIDDEN,
    inter: int = INTER,
) -> None:
    assert 1 <= rank <= 4, f"Ignis Track B supports rank 1..4, got {rank}"
    buf = bytearray()
    buf += struct.pack("<8sIIII", MAGIC, len(entries), hidden, inter, rank)
    for layer_idx, scales, U, V in entries:
        assert U.shape == (rank, inter), f"L{layer_idx}: expected U ({rank}, {inter}), got {tuple(U.shape)}"
        assert V.shape == (rank, hidden), f"L{layer_idx}: expected V ({rank}, {hidden}), got {tuple(V.shape)}"
        sc = (list(scales) + [0.0, 0.0, 0.0, 0.0])[:4]
        buf += struct.pack("<I4f", layer_idx, *sc)
        buf += to_bf16_bytes(U)
        buf += to_bf16_bytes(V)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)

    raw = out_path.read_bytes()
    m, nl, h, it, r = struct.unpack("<8sIIII", raw[:24])
    expected = 24 + nl * (20 + r * (it + h) * 2)
    assert m == MAGIC and nl == len(entries) and h == hidden and it == inter and r == rank
    assert len(raw) == expected, f"size mismatch {len(raw)} != {expected}"


def read_iwsp(path: Path) -> tuple[dict, list[tuple[int, list[float], torch.Tensor, torch.Tensor]]]:
    raw = path.read_bytes()
    m, nl, h, it, r = struct.unpack("<8sIIII", raw[:24])
    assert m == MAGIC, f"bad magic {m!r}"
    off = 24
    entries = []
    u_nbytes = r * it * 2
    v_nbytes = r * h * 2
    for _ in range(nl):
        layer_idx, s0, s1, s2, s3 = struct.unpack("<I4f", raw[off : off + 20])
        off += 20
        U = torch.frombuffer(bytearray(raw[off : off + u_nbytes]), dtype=torch.bfloat16).view(r, it).clone()
        off += u_nbytes
        V = torch.frombuffer(bytearray(raw[off : off + v_nbytes]), dtype=torch.bfloat16).view(r, h).clone()
        off += v_nbytes
        entries.append((layer_idx, [s0, s1, s2, s3][:r], U, V))
    assert off == len(raw)
    return {"num_layers": nl, "hidden": h, "inter": it, "rank": r}, entries


def convert_peft_dir(
    peft_dir: Path,
    out_path: Path,
    rand_out_path: Path | None = None,
    seed: int = 20261201,
) -> dict:
    cfg = json.loads((peft_dir / "adapter_config.json").read_text())
    rank = int(cfg["r"])
    lora_alpha = float(cfg["lora_alpha"])
    if not (1 <= rank <= 4):
        raise ValueError(f"Ignis Track B supports rank 1..4, got r={rank}")
    scale = lora_alpha / rank

    st_path = peft_dir / "adapter_model.safetensors"
    if not st_path.is_file():
        raise FileNotFoundError(f"Missing {st_path}")
    tensors = load_file(str(st_path), device="cpu")

    by_layer: dict[int, dict[str, torch.Tensor]] = {}
    ignored = []
    for k, v in tensors.items():
        m = LAYER_RE.search(k)
        if not m:
            ignored.append(k)
            continue
        L, side = int(m.group(1)), m.group(2)
        by_layer.setdefault(L, {})[side] = v
    if ignored:
        raise ValueError(f"Non-down_proj LoRA weights cannot map to Track B .iwsp: {ignored[:5]}")
    if not by_layer:
        raise ValueError(f"No layers.*.mlp.down_proj.lora_{{A,B}}.weight keys found in {st_path}")

    entries = []
    rand_entries = []
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for L in sorted(by_layer):
        pair = by_layer[L]
        assert "A" in pair and "B" in pair, f"Incomplete LoRA pair at layer {L}"
        U = pair["A"].float()            # [r, inter]
        V = pair["B"].float().T.contiguous()  # [r, hidden]
        entries.append((L, [scale] * rank, U, V))

        if rand_out_path is not None:
            # Norm-matched random control per rank row (exact U_r and V_r L2 norms preserved)
            Ur = torch.randn(U.shape, generator=gen, dtype=torch.float32)
            Vr = torch.randn(V.shape, generator=gen, dtype=torch.float32)
            Ur = Ur * (U.norm(dim=1, keepdim=True) / Ur.norm(dim=1, keepdim=True).clamp_min(1e-12))
            Vr = Vr * (V.norm(dim=1, keepdim=True) / Vr.norm(dim=1, keepdim=True).clamp_min(1e-12))
            rand_entries.append((L, [scale] * rank, Ur, Vr))

    write_iwsp(out_path, entries, rank=rank)
    if rand_out_path is not None:
        write_iwsp(rand_out_path, rand_entries, rank=rank)

    return {
        "layers": sorted(by_layer),
        "num_layers": len(entries),
        "rank": rank,
        "scale": scale,
        "bytes": out_path.stat().st_size,
        "out": str(out_path),
        "rand_out": str(rand_out_path) if rand_out_path else None,
    }


def self_check() -> None:
    """Verify exact numerical equivalence between PEFT forward and Ignis .iwsp forward."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        rank, alpha = 4, 8.0
        (p / "adapter_config.json").write_text(json.dumps({"r": rank, "lora_alpha": alpha}))
        torch.manual_seed(7)
        A = torch.randn(rank, INTER, dtype=torch.bfloat16) * 0.02
        B = torch.randn(HIDDEN, rank, dtype=torch.bfloat16) * 0.02
        save_file(
            {
                "base_model.model.model.language_model.layers.32.mlp.down_proj.lora_A.weight": A,
                "base_model.model.model.language_model.layers.32.mlp.down_proj.lora_B.weight": B,
            },
            str(p / "adapter_model.safetensors"),
        )
        out = p / "test.iwsp"
        rout = p / "rand.iwsp"
        info = convert_peft_dir(p, out, rout)
        assert info["num_layers"] == 1 and info["layers"] == [32] and info["scale"] == 2.0

        meta, entries = read_iwsp(out)
        assert meta["rank"] == 4
        L, scales, U, V = entries[0]
        assert L == 32 and scales == [2.0, 2.0, 2.0, 2.0]

        x = torch.randn(3, INTER, dtype=torch.bfloat16)
        y_peft = (alpha / rank) * ((x.float() @ A.float().T) @ B.float().T)
        y_ignis = torch.zeros(3, HIDDEN, dtype=torch.float32)
        for r in range(rank):
            proj = (x.float() @ U[r].float()) * scales[r]
            y_ignis += proj.unsqueeze(1) * V[r].float().unsqueeze(0)
        max_err = (y_peft - y_ignis).abs().max().item()
        assert max_err < 1e-5, f"mismatch {max_err}"

        # Verify norm-matched random control matches row norms
        _, rentries = read_iwsp(rout)
        _, _, Ur, Vr = rentries[0]
        assert abs(U.float().norm().item() - Ur.float().norm().item()) / U.float().norm().item() < 1e-2
        assert abs(V.float().norm().item() - Vr.float().norm().item()) / V.float().norm().item() < 1e-2
    print(f"peft_to_iwsp self-check passed (max_err={max_err:.2e}, exact PEFT==Ignis BF16 match).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert PEFT down_proj LoRA (r<=4) to Ignis .iwsp")
    ap.add_argument("--peft-dir", type=Path, help="Directory with adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", type=Path, help="Output .iwsp path")
    ap.add_argument("--rand-out", type=Path, default=None, help="Optional norm-matched random control .iwsp path")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--check", action="store_true", help="Run round-trip math self-check")
    args = ap.parse_args()
    if args.check:
        self_check()
        return
    if not args.peft_dir or not args.out:
        ap.error("--peft-dir and --out are required unless --check is set")
    info = convert_peft_dir(args.peft_dir, args.out, args.rand_out, seed=args.seed)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
