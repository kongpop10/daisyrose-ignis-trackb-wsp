#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Step 2 (Gate 2A): EXL3 K3 vs K4 Trellis quantization survival pre-flight for WSP edits.

Tests whether 0.5% (and 1.0%) relative-Frobenius WSP v1 / WSP v2.4 edits survive EXL3
re-quantization on real DaisyRose Heretic V2 mlp.down_proj matrices with real SwiGLU
Hessians H = X^T X from held-out calibration traces. Decides Track A vs Track B.

Note: Run with exclusive GPU via shell wrapper that stops/restarts local-llm-manager.service
OUTSIDE Python so CUDA context is released before Basalt starts.
"""
from __future__ import annotations

import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

ROOT = Path("/home/kongpop/AI/alr-dr")
TRACES_PATH = ROOT / "step1_traces.json"
WSP_PATH = ROOT / "wsp_artifacts/daisyrose_heretic_v2_wsp.safetensors"
OUT_PATH = ROOT / "step2_survival_report.json"
WORK_DIR = ROOT / "step2_tmp"

HERETIC_EXL3 = "/home/kongpop/AI/models/DaisyRose-27B-Heretic-V2-EXL3/quant"
TEST_LAYERS = [32, 42, 46, 48]  # early-mid, mid, peak anti-doubt, peak concise/closure
MAX_SEQ_LEN = 1024


def gpu_check() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,gpu_recovery_action", "--format=csv,noheader"],
        text=True, timeout=5,
    ).strip().split(",")
    t, r = int(out[0].strip()), out[1].strip()
    if t >= 80 or r != "None":
        raise RuntimeError(f"GPU cutoff triggered: temp={t}C recovery={r}")
    return t


def load_wsp_deltas(layer: int) -> dict[str, torch.Tensor]:
    """Return intended ΔW in ExLlamaV3 [in=17408, out=5120] layout (FP32 CPU)."""
    p = f"layers.{layer}"
    with safe_open(str(WSP_PATH), framework="pt", device="cpu") as f:
        v1 = f.get_tensor(f"{p}.wsp_v1.v_orth").float()   # [5120]
        u1 = f.get_tensor(f"{p}.wsp_v1.u").float()        # [17408]
        s1 = float(f.get_tensor(f"{p}.wsp_v1.scale").item())
        V24 = f.get_tensor(f"{p}.wsp_v24.V_orth").float() # [5120, 4]
        U24 = f.get_tensor(f"{p}.wsp_v24.U").float()      # [4, 17408]
        s24 = f.get_tensor(f"{p}.wsp_v24.scale").float()  # [4]

    # In ExLlamaV3 layout [in=17408, out=5120], y = x @ W, so ΔW = u @ v^T * s
    dw_v1_05 = torch.outer(u1, v1) * s1
    dw_v1_10 = dw_v1_05 * 2.0
    # Phase-1 subspaces [0..2] scaled to exact 0.5% total norm (rescale sqrt(4/3) so ||ΔW||_F == s1)
    V_p1 = V24[:, :3]      # [5120, 3]
    U_p1 = U24[:3, :]      # [3, 17408]
    s_p1 = s1 / math.sqrt(3.0)
    dw_v24_p1 = (U_p1.T @ V_p1.T) * s_p1
    return {
        "wsp_v1_0.5pct": dw_v1_05,
        "wsp_v1_1.0pct": dw_v1_10,
        "wsp_v24_p1_0.5pct": dw_v24_p1,
    }


def eval_delta(dw_real: torch.Tensor, dw_ideal: torch.Tensor, X_val: torch.Tensor) -> dict:
    """Measure weight-space and activation-space retention, cosine, collateral noise, and SNR."""
    # Use FP64 reductions across 89M elements to avoid FP32 summation drift
    ideal_sq = float((dw_ideal * dw_ideal).sum(dtype=torch.float64))
    real_sq = float((dw_real * dw_real).sum(dtype=torch.float64))
    ideal_frob = math.sqrt(max(ideal_sq, 0.0))
    real_frob = math.sqrt(max(real_sq, 0.0))
    dot_w = float((dw_real * dw_ideal).sum(dtype=torch.float64))
    err = dw_real - dw_ideal
    err_frob = math.sqrt(max(float((err * err).sum(dtype=torch.float64)), 0.0))
    proj_ret = dot_w / max(ideal_sq, 1e-12)
    w_cos = dot_w / max(real_frob * ideal_frob, 1e-12)
    collateral_ratio = err_frob / max(ideal_frob, 1e-12)

    y_ideal = X_val @ dw_ideal  # [N_val, 5120]
    y_real = X_val @ dw_real
    y_err = y_real - y_ideal
    yi_sq = float((y_ideal * y_ideal).sum(dtype=torch.float64))
    yr_sq = float((y_real * y_real).sum(dtype=torch.float64))
    ye_sq = float((y_err * y_err).sum(dtype=torch.float64))
    dot_y = float((y_real * y_ideal).sum(dtype=torch.float64))
    yi_n, yr_n, ye_n = math.sqrt(max(yi_sq, 0.0)), math.sqrt(max(yr_sq, 0.0)), math.sqrt(max(ye_sq, 0.0))
    act_ret = dot_y / max(yi_sq, 1e-12)
    act_cos = dot_y / max(yr_n * yi_n, 1e-12)
    act_snr = yi_n / max(ye_n, 1e-12)
    return {
        "proj_retention": round(proj_ret, 4),
        "weight_cos": round(w_cos, 4),
        "collateral_ratio": round(collateral_ratio, 3),
        "real_to_ideal_frob": round(real_frob / max(ideal_frob, 1e-12), 3),
        "act_retention": round(act_ret, 4),
        "act_cos": round(act_cos, 4),
        "act_snr": round(act_snr, 4),
    }


def self_check():
    assert TRACES_PATH.is_file() and WSP_PATH.is_file()
    dws = load_wsp_deltas(32)
    for name, m in dws.items():
        assert m.shape == (17408, 5120), f"bad shape {name}: {m.shape}"
        assert torch.isfinite(m).all()
    # Exact lossless reference check (Track B behavior)
    g = torch.Generator().manual_seed(0)
    X = torch.randn(16, 17408, generator=g)
    m = eval_delta(dws["wsp_v1_0.5pct"], dws["wsp_v1_0.5pct"], X)
    assert abs(m["proj_retention"] - 1.0) < 1e-3 and abs(m["act_cos"] - 1.0) < 1e-3 and m["collateral_ratio"] < 1e-3
    print("Step 2 self-check passed (delta shapes, Track B ideal identity verified).")


def main():
    if "--check" in sys.argv:
        self_check()
        return

    self_check()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    raw = json.loads(TRACES_PATH.read_text())
    traces = raw["traces"]

    # Build sequences (capped at MAX_SEQ_LEN for fast Hessian capture)
    seqs = []
    think_spans = []
    for t in traces:
        ids = (t["prompt_ids"] + t["think_ids"] + t["close_ids"] + t["ans_ids"])[:MAX_SEQ_LEN]
        ts = len(t["prompt_ids"])
        te = min(len(ids), ts + len(t["think_ids"]))
        seqs.append(ids)
        think_spans.append((ts, te))

    from exllamav3 import Config, Model
    from exllamav3.modules.quant.exl3_lib.quantize import get_temp_buffers, quantize_exl3
    from exllamav3.util.memory import free_mem

    torch.set_grad_enabled(False)
    device = torch.device("cuda:0")
    cfg = Config.from_directory(HERETIC_EXL3)
    model = Model.from_config(cfg)

    orig_ids = [torch.tensor([s], dtype=torch.long) for s in seqs]
    state = [x.clone() for x in orig_ids]
    preserves = [{} for _ in state]

    layer_results = {}
    max_idx = max(TEST_LAYERS) + 1

    with torch.inference_mode():
        for idx in range(max_idx + 1):
            gpu_check()
            get_temp_buffers.cache_clear()
            free_mem()
            t0 = time.time()
            mod = model.modules[idx]
            layer = idx - 1
            load_dev = torch.device("cpu") if mod.caps.get("prefer_cpu") else device

            defer = mod.can_defer_load()
            if defer:
                cfg.stc.begin_deferred_load()
            try:
                mod.load(load_dev)
            finally:
                if defer:
                    cfg.stc.end_deferred_load()
            cfg.stc.close()

            is_test = layer in TEST_LAYERS
            captured_a = [None]
            orig_down_fwd = None
            H_acc = None
            H_count = 0
            val_chunks = []

            if is_test:
                mod.mlp.bc = None
                down_mod = mod.mlp.downs[0]
                orig_down_fwd = down_mod.forward
                H_acc = torch.zeros(17408, 17408, dtype=torch.float32, device=device)

                def wrapped_down(a, params, _orig=orig_down_fwd):
                    captured_a[0] = a.detach()
                    return _orig(a, params)

                down_mod.forward = wrapped_down

            for i in range(len(state)):
                params = {"attn_mode": "flash_attn_nc", "input_ids": orig_ids[i]}
                params.update(preserves[i])
                params["quant_preserve"] = preserves[i]
                x_in = mod.prepare_for_device(state[i], params)
                rs = mod.forward(x_in, params)
                preserves[i] = params["quant_preserve"]

                if is_test:
                    a2d = captured_a[0][0].float()  # [T, 17408] on GPU
                    captured_a[0] = None
                    H_acc.addmm_(a2d.T, a2d)
                    H_count += a2d.shape[0]
                    # Hold out every 4th trace's <think> tokens for real activation-space evaluation
                    if i % 4 == 0:
                        ts, te = think_spans[i]
                        if te > ts:
                            step = max(1, (te - ts) // 64)
                            val_chunks.append(a2d[ts:te:step].cpu())
                state[i] = rs.cpu()

            if is_test:
                mod.mlp.downs[0].forward = orig_down_fwd
                W0_cpu = mod.mlp.downs[0].inner.get_weight_tensor().float().cpu()  # [17408, 5120]
                mod.unload()
                H_cpu = H_acc.cpu()
                del H_acc
                free_mem()

                X_val_gpu = torch.cat(val_chunks, dim=0).to(device=device, dtype=torch.float32)
                dws = load_wsp_deltas(layer)
                print(f"\n=== TEST LAYER L{layer} (pass={time.time()-t0:.1f}s, H_tokens={H_count}, X_val={X_val_gpu.shape[0]}) ===", flush=True)

                l_res = {"H_tokens": H_count, "X_val_tokens": int(X_val_gpu.shape[0]), "w_norm": round(float(W0_cpu.norm()), 4), "bits": {}}

                for K in (3, 4):
                    gpu_check()
                    qargs_base = {
                        "seed": idx,
                        "K": K,
                        "devices": [0],
                        "device_ratios": None,
                        "apply_out_scales": True,
                        "mul1": True,
                        "sigma_reg_out": 0.025,
                        "debug_dir": str(WORK_DIR / "debug"),
                    }

                    def make_H_data():
                        return {
                            "H": H_cpu.clone(),
                            "H_swap_device": device,
                            "first_key": f"layers.{layer}.mlp.down_proj",
                            "count": H_count,
                            "finalized": False,
                            "num_total": H_count,
                            "inf_nan": torch.zeros(2, dtype=torch.long),
                            "device": device,
                        }

                    tq0 = time.time()
                    Wq0, perr0, _ = quantize_exl3(W0_cpu.clone(), make_H_data(), dict(qargs_base), return_weight_q=True, verbose=False)
                    Wq0_gpu = Wq0.to(device=device, dtype=torch.float32)
                    del Wq0
                    k_res = {"base_proxy_err": round(float(perr0), 6), "base_quant_s": round(time.time() - tq0, 1), "edits": {}}

                    for ename, dw_cpu in dws.items():
                        gpu_check()
                        tq = time.time()
                        Wq1, perr1, _ = quantize_exl3((W0_cpu + dw_cpu).clone(), make_H_data(), dict(qargs_base), return_weight_q=True, verbose=False)
                        Wq1_gpu = Wq1.to(device=device, dtype=torch.float32)
                        dw_gpu = dw_cpu.to(device=device, dtype=torch.float32)
                        metrics = eval_delta(Wq1_gpu - Wq0_gpu, dw_gpu, X_val_gpu)
                        metrics["proxy_err"] = round(float(perr1), 6)
                        metrics["quant_s"] = round(time.time() - tq, 1)
                        k_res["edits"][ename] = metrics
                        print(f"  K{K} [{ename:17s}] ret(W)={metrics['proj_retention']:+.3f} ret(act)={metrics['act_retention']:+.3f} "
                              f"cos(act)={metrics['act_cos']:+.3f} collat={metrics['collateral_ratio']:.2f}x snr={metrics['act_snr']:.3f} ({metrics['quant_s']}s)", flush=True)
                        del Wq1, Wq1_gpu, dw_gpu
                        get_temp_buffers.cache_clear()
                        free_mem()

                    del Wq0_gpu
                    free_mem()
                    l_res["bits"][f"K{K}"] = k_res

                layer_results[str(layer)] = l_res
                del W0_cpu, H_cpu, X_val_gpu
                free_mem()
            else:
                mod.unload()
                if idx == 0 or layer % 8 == 0:
                    print(f"  [pass mod {idx:2d} L{layer:2d}] {time.time()-t0:.1f}s", flush=True)

    # Aggregate summary & automated Track A vs Track B verdict
    summary = {}
    for K_key in ("K3", "K4"):
        summary[K_key] = {}
        for ename in ("wsp_v1_0.5pct", "wsp_v1_1.0pct", "wsp_v24_p1_0.5pct"):
            vals = [layer_results[str(L)]["bits"][K_key]["edits"][ename] for L in TEST_LAYERS]
            summary[K_key][ename] = {
                k: round(sum(v[k] for v in vals) / len(vals), 4)
                for k in ("proj_retention", "act_retention", "act_cos", "collateral_ratio", "act_snr")
            }

    k3_v1 = summary["K3"]["wsp_v1_0.5pct"]
    k4_v1 = summary["K4"]["wsp_v1_0.5pct"]
    k4_v24 = summary["K4"]["wsp_v24_p1_0.5pct"]

    def passes_track_a(m: dict) -> bool:
        return m["act_retention"] >= 0.70 and m["act_cos"] >= 0.60 and m["collateral_ratio"] <= 2.5

    track_a_k3_ok = passes_track_a(k3_v1)
    track_a_k4_ok = passes_track_a(k4_v1)
    verdict = "TRACK_A_VIABLE" if (track_a_k3_ok or track_a_k4_ok) else "TRACK_B_REQUIRED"

    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "test_layers": TEST_LAYERS,
        "verdict": verdict,
        "track_a_k3_v1_pass": track_a_k3_ok,
        "track_a_k4_v1_pass": track_a_k4_ok,
        "track_a_k4_v24_pass": passes_track_a(k4_v24),
        "thresholds": {"act_retention_min": 0.70, "act_cos_min": 0.60, "collateral_ratio_max": 2.5},
        "summary_means": summary,
        "layers": layer_results,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2) + "\n")
    print("\n=== STEP 2 SUMMARY MEANS ===")
    print(json.dumps(summary, indent=2))
    print(f"\nVERDICT: {verdict} (K3_v1={track_a_k3_ok}, K4_v1={track_a_k4_ok}, K4_v24={passes_track_a(k4_v24)})")
    print(f"Saved report to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
