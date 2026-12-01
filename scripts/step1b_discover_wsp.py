#!/home/kongpop/AI/work/daisyrose-convert-py312/bin/python
"""Step 1B: Gradient-free WSP discovery (v1 + v2.4 4-subspace) + norm-matched random controls
+ Heretic V2 ARA overlap audit on DaisyRose-27B-Heretic-V2-EXL3.

Runs layer-by-layer through ExLlamaV3 (< 2 GB peak VRAM, zero offload) over held-out
calibration traces from step1_traces.json. Always restores local-llm-manager.service.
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
from safetensors.torch import save_file

ROOT = Path("/home/kongpop/AI/alr-dr")
TRACES_PATH = ROOT / "step1_traces.json"
OUT_DIR = ROOT / "wsp_artifacts"
SAFETENSORS_PATH = OUT_DIR / "daisyrose_heretic_v2_wsp.safetensors"
REPORT_PATH = ROOT / "step1_report.json"

HERETIC_EXL3 = "/home/kongpop/AI/models/DaisyRose-27B-Heretic-V2-EXL3/quant"
STOCK_EXL3 = "/home/kongpop/AI/models/DaisyRose-27B-EXL3-pinned"

# Target layers: 9 alternating even mid layers (WSP v1) + 5 late layers (WSP v2.4).
# Explicitly avoids direct edits on DFlash2 tap layers [5, 19, 33, 47, 61].
WSP_V1_LAYERS = [32, 34, 36, 38, 40, 42, 44, 46, 48]
WSP_LATE_LAYERS = [51, 55, 59, 62, 63]
ALL_TARGET_LAYERS = sorted(set(WSP_V1_LAYERS + WSP_LATE_LAYERS))
DFLASH2_TAPS = {5, 19, 33, 47, 61}

MAX_SEQ_LEN = 1536
TARGET_REL_NORM = 0.005  # 0.5% relative Frobenius norm per Concept Country WSP
RIDGE_LAMBDA = 100.0
RIDGE_MAX_SAMPLES = 3072
CONTROL_SEED = 20261201


def gpu_check() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=temperature.gpu,gpu_recovery_action", "--format=csv,noheader"],
        text=True, timeout=5,
    ).strip().split(",")
    t, r = int(out[0].strip()), out[1].strip()
    if t >= 80 or r != "None":
        raise RuntimeError(f"GPU cutoff triggered: temp={t}C recovery={r}")
    return t


def find_ngram_repeat_positions(ids: list[int], n: int = 8) -> set[int]:
    """Flag positions inside repeated n-grams (captures loops even without explicit doubt words)."""
    seen = {}
    flagged = set()
    for i in range(max(0, len(ids) - n + 1)):
        gram = tuple(ids[i:i + n])
        if gram in seen:
            for k in range(i, i + n):
                flagged.add(k)
        else:
            seen[gram] = i
    return flagged


def unit(v: torch.Tensor) -> torch.Tensor:
    n = v.norm()
    if float(n) < 1e-12:
        raise ValueError("Zero-norm vector encountered")
    return v / n


def gram_schmidt_cols(mat: torch.Tensor) -> torch.Tensor:
    """Orthonormalize columns of [D, R] tensor in FP64 -> return FP32 [D, R]."""
    m = mat.double().clone()
    cols = []
    for j in range(m.shape[1]):
        v = m[:, j]
        for prev in cols:
            v = v - torch.dot(v, prev) * prev
        n = v.norm()
        if float(n) < 1e-10:
            raise ValueError(f"Collinear column {j} in Gram-Schmidt")
        cols.append(v / n)
    return torch.stack(cols, dim=1).float()


def dual_ridge_unit(X: torch.Tensor, y: torch.Tensor, lam: float = RIDGE_LAMBDA) -> tuple[torch.Tensor, float]:
    """Exact Woodbury dual-space ridge regression: u = X^T (X X^T + lam I)^-1 y.

    Returns (unit_u [D], corr_r).
    """
    Xf = X.float()
    yf = y.float()
    K = Xf @ Xf.T
    K.diagonal().add_(lam)
    alpha = torch.linalg.solve(K, yf)
    u = Xf.T @ alpha
    u_unit = unit(u)
    preds = Xf @ u_unit
    active = yf != 0
    if active.sum() >= 4:
        pa, ya = preds[active], yf[active]
        pa = pa - pa.mean()
        ya = ya - ya.mean()
        denom = float(pa.norm() * ya.norm())
        corr = float(torch.dot(pa, ya) / denom) if denom > 1e-12 else 0.0
    else:
        corr = 0.0
    return u_unit, corr


def fit_ridge_cv(X: torch.Tensor, y: torch.Tensor, trace_ids: torch.Tensor,
                 lams=(1e2, 1e3, 1e4, 1e5)) -> tuple[torch.Tensor, float, float]:
    """Select ridge lambda by trace-level 75/25 held-out split, then refit on all data.

    Returns (unit_u [D], best_lam, heldout_val_corr).
    """
    val_mask = (trace_ids % 4) == 0
    tr_mask = ~val_mask
    X_tr, y_tr = X[tr_mask], y[tr_mask]
    X_va, y_va = X[val_mask], y[val_mask]
    va_active = y_va != 0

    best_lam = float(lams[1])
    best_val_r = -2.0
    if int(va_active.sum()) >= 8 and int((y_tr != 0).sum()) >= 8:
        # Balance train labels
        yt = y_tr.clone()
        np_, nn_ = float((yt > 0).sum()), float((yt < 0).sum())
        if np_ > 0 and nn_ > 0:
            yt[yt > 0] = 1.0 / np_
            yt[yt < 0] = -1.0 / nn_
            yt = yt * math.sqrt(np_ * nn_)
        K_tr = X_tr.float() @ X_tr.float().T
        yv = y_va[va_active].float()
        yv_c = yv - yv.mean()
        yv_n = float(yv_c.norm())
        for lam in lams:
            K = K_tr.clone()
            K.diagonal().add_(float(lam))
            alpha = torch.linalg.solve(K, yt.float())
            u_cand = unit(X_tr.float().T @ alpha)
            pv = (X_va[va_active].float() @ u_cand)
            pv_c = pv - pv.mean()
            denom = float(pv_c.norm()) * yv_n
            vr = float(torch.dot(pv_c, yv_c) / denom) if denom > 1e-12 else 0.0
            if vr > best_val_r:
                best_val_r = vr
                best_lam = float(lam)
    else:
        best_val_r = 0.0

    # Refit on all traces at best_lam
    yf = y.clone()
    np_, nn_ = float((yf > 0).sum()), float((yf < 0).sum())
    if np_ > 0 and nn_ > 0:
        yf[yf > 0] = 1.0 / np_
        yf[yf < 0] = -1.0 / nn_
        yf = yf * math.sqrt(np_ * nn_)
    u_final, _ = dual_ridge_unit(X, yf, lam=best_lam)
    return u_final, best_lam, round(best_val_r, 4)


def build_trace_masks(traces: list[dict]) -> tuple[list[list[int]], list[dict], dict]:
    """Build per-trace token IDs and boolean/index masks for all behavioral contrasts."""
    correct_lens = sorted(t["think_tokens"] for t in traces if t["correct"] and t["think_tokens"] > 0)
    all_lens = sorted(t["think_tokens"] for t in traces if t["think_tokens"] > 0)
    p35 = correct_lens[max(0, int(0.35 * len(correct_lens)) - 1)]
    p75 = all_lens[min(len(all_lens) - 1, int(0.75 * len(all_lens)))]

    seqs = []
    meta = []
    counts = {k: 0 for k in ("short_think", "long_think", "doubt", "decisive", "pre_close", "mid_think", "phase2", "think_all")}
    n_short_tr = n_long_tr = 0

    for t in traces:
        p_ids = t["prompt_ids"]
        th_ids = t["think_ids"]
        cl_ids = t["close_ids"]
        an_ids = t["ans_ids"]

        # Keep prompt + think (capped if needed so close+ans always fit inside MAX_SEQ_LEN)
        budget_th = MAX_SEQ_LEN - len(p_ids) - len(cl_ids) - len(an_ids)
        if budget_th < 32:
            budget_th = max(32, MAX_SEQ_LEN - len(p_ids) - len(cl_ids))
            an_ids = an_ids[:max(0, MAX_SEQ_LEN - len(p_ids) - len(cl_ids) - budget_th)]
        th_kept = th_ids[:budget_th]
        full_ids = p_ids + th_kept + cl_ids + an_ids

        th_start = len(p_ids)
        th_end = th_start + len(th_kept)
        ans_start = th_end + len(cl_ids)
        ans_end = len(full_ids)

        is_short = bool(t["correct"] and t["think_tokens"] <= p35)
        is_long = bool(t["think_tokens"] >= p75 or t["forced_at"] is not None)
        if is_short: n_short_tr += 1
        if is_long: n_long_tr += 1

        # Doubt/loop token positions inside kept thinking span
        rep_rel = find_ngram_repeat_positions(th_kept, n=8)
        doubt_rel = set()
        for idx in t.get("doubt_rel_indices", []):
            for off in (-1, 0, 1):
                j = idx + off
                if 0 <= j < len(th_kept):
                    doubt_rel.add(j)
        doubt_rel |= rep_rel

        think_idx = list(range(th_start, th_end))
        doubt_idx = sorted(th_start + j for j in doubt_rel)
        decisive_idx = sorted(i for i in think_idx if (i - th_start) not in doubt_rel) if t["correct"] else []

        if t["correct"] and t["forced_at"] is None and len(th_kept) >= 20:
            pre_close_idx = list(range(th_end - 12, th_end))
            mid_think_idx = list(range(th_start, th_end - 12))
        else:
            pre_close_idx = []
            mid_think_idx = []

        phase2_idx = list(range(ans_start, ans_end)) if t["correct"] else []

        m = {
            "id": t["id"],
            "think_all": think_idx,
            "short_think": think_idx if is_short else [],
            "long_think": think_idx if is_long else [],
            "doubt": doubt_idx,
            "decisive": decisive_idx,
            "pre_close": pre_close_idx,
            "mid_think": mid_think_idx,
            "phase2": phase2_idx,
        }
        for k in counts:
            counts[k] += len(m[k])
        seqs.append(full_ids)
        meta.append(m)

    summary = {
        "num_traces": len(traces),
        "p35_think_tokens": p35,
        "p75_think_tokens": p75,
        "short_traces": n_short_tr,
        "long_traces": n_long_tr,
        "total_tokens": sum(len(s) for s in seqs),
        "mask_token_counts": counts,
    }
    return seqs, meta, summary


def orient_down_weight(W: torch.Tensor) -> torch.Tensor:
    """Return mlp.down_proj weight in standard PyTorch [out=5120, in=17408] orientation."""
    if W.shape == (5120, 17408):
        return W
    if W.shape == (17408, 5120):
        return W.T.contiguous()
    raise ValueError(f"Unexpected down_proj weight shape: {tuple(W.shape)}")


def compute_ara_overlap(heretic_W_map: dict[int, torch.Tensor], device: torch.device) -> dict[int, dict]:
    """Compare Heretic V2 vs Stock DaisyRose mlp.down_proj to extract ARA residual subspace.

    Reads EXL3 tensors directly via safetensors + LinearEXL3 (no preprocessor_config needed).
    """
    from safetensors import safe_open
    from exllamav3.modules.quant import LinearEXL3
    from exllamav3.util.memory import free_mem

    stock_dir = Path(STOCK_EXL3)
    wmap = json.loads((stock_dir / "model.safetensors.index.json").read_text())["weight_map"]
    handles = {}

    def get_t(key: str):
        shard = wmap[key]
        if shard not in handles:
            handles[shard] = safe_open(str(stock_dir / shard), framework="pt", device=str(device))
        return handles[shard].get_tensor(key)

    ara_info = {}
    for L in ALL_TARGET_LAYERS:
        gpu_check()
        prefix = f"model.language_model.layers.{L}.mlp.down_proj"
        lin = LinearEXL3(
            config=None,
            in_features=17408,
            out_features=5120,
            suh=get_t(prefix + ".suh"),
            svh=get_t(prefix + ".svh"),
            trellis=get_t(prefix + ".trellis"),
            mul1=get_t(prefix + ".mul1"),
            key=prefix,
        )
        W_s = orient_down_weight(lin.get_weight_tensor().float()).to(device)
        lin.unload()
        del lin
        W_h = heretic_W_map[L].to(device)
        diff = W_h - W_s
        w_norm = float(W_h.norm())
        s_norm = float(W_s.norm())
        rel_diff = float(diff.norm() / max(s_norm, 1e-12))
        U_svd, S_svd, _ = torch.linalg.svd(diff, full_matrices=False)
        U_ara = U_svd[:, :8].cpu()
        top_sv_ratio = float(S_svd[:8].pow(2).sum() / max(float(S_svd.pow(2).sum()), 1e-12))
        ara_info[L] = {
            "w_heretic_norm": round(w_norm, 4),
            "w_stock_norm": round(s_norm, 4),
            "rel_diff_heretic_vs_stock": round(rel_diff, 5),
            "top8_sv_energy_ratio": round(top_sv_ratio, 4),
            "U_ara": U_ara,
        }
        del W_s, W_h, diff, U_svd, S_svd
        free_mem()
    handles.clear()
    return ara_info


def self_check():
    """Unit-check Gram-Schmidt, Woodbury dual ridge equivalence, and norm-matched control."""
    g = torch.Generator().manual_seed(7)
    X = torch.randn(64, 128, generator=g)
    y = torch.randn(64, generator=g)
    lam = 10.0
    # Primal ridge vs dual ridge
    u_primal = torch.linalg.solve(X.T @ X + lam * torch.eye(128), X.T @ y)
    u_primal = unit(u_primal)
    u_dual, _ = dual_ridge_unit(X, y, lam=lam)
    assert float(torch.dot(u_primal, u_dual).abs()) > 0.99999, "Dual ridge mismatch"
    Q = gram_schmidt_cols(torch.randn(32, 4, generator=g))
    assert float((Q.T @ Q - torch.eye(4)).abs().max()) < 1e-5, "Gram-Schmidt failed"
    assert not (set(ALL_TARGET_LAYERS) & DFLASH2_TAPS), "Target layers collide with DFlash2 taps!"
    print("Step 1B self-check passed (Woodbury dual ridge, Gram-Schmidt, DFlash2 tap disjointness).")


def main():
    if "--check" in sys.argv:
        self_check()
        return

    self_check()
    assert TRACES_PATH.is_file(), f"Missing {TRACES_PATH}; run step1a_collect_traces.py first"
    raw = json.loads(TRACES_PATH.read_text())
    traces = raw["traces"]
    seqs, meta, mask_summary = build_trace_masks(traces)
    print("Mask summary:", json.dumps(mask_summary, indent=2), flush=True)

    # Exclusive GPU access
    print("Stopping local-llm-manager.service for Step 1B activation discovery...", flush=True)
    subprocess.run(["systemctl", "--user", "stop", "local-llm-manager.service"], check=True)
    time.sleep(3)

    try:
        from exllamav3 import Config, Model
        from exllamav3.util.memory import free_mem

        torch.set_grad_enabled(False)
        device = torch.device("cuda:0")
        cfg = Config.from_directory(HERETIC_EXL3)
        model = Model.from_config(cfg)

        orig_ids = [torch.tensor([s], dtype=torch.long) for s in seqs]
        state = [x.clone() for x in orig_ids]
        preserves = [{} for _ in state]

        layer_stats = {}
        heretic_W_map = {}

        with torch.inference_mode():
            max_idx = max(ALL_TARGET_LAYERS) + 1  # module index = layer + 1
            for idx in range(max_idx + 1):
                gpu_check()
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

                is_target = layer in ALL_TARGET_LAYERS
                captured_a = [None]
                orig_down_fwd = None
                if is_target:
                    mod.mlp.bc = None  # ensure explicit SwiGLU intermediate passes through downs[0]
                    down_mod = mod.mlp.downs[0]
                    orig_down_fwd = down_mod.forward

                    def wrapped_down(a, params, _orig=orig_down_fwd):
                        captured_a[0] = a.detach()
                        return _orig(a, params)

                    down_mod.forward = wrapped_down

                    # Streaming accumulators in FP64 on CPU for numerical precision
                    sum_h = {k: torch.zeros(5120, dtype=torch.float64) for k in
                             ("short_think", "long_think", "doubt", "decisive", "pre_close", "mid_think", "phase2", "think_all")}
                    cnt_h = {k: 0 for k in sum_h}
                    sum_u_think = torch.zeros(17408, dtype=torch.float64)
                    cnt_u_think = 0

                    # Subsampled SwiGLU inputs X, trace IDs, and labels for exact Woodbury 4-subspace ridge
                    ridge_X_chunks = []
                    ridge_tid_chunks = []
                    ridge_y_chunks = [[], [], [], []]  # 0:concise, 1:antidoubt, 2:close, 3:phase2
                    rng_sub = torch.Generator().manual_seed(1000 + layer)

                for i in range(len(state)):
                    params = {"attn_mode": "flash_attn_nc", "input_ids": orig_ids[i]}
                    params.update(preserves[i])
                    params["quant_preserve"] = preserves[i]
                    x_in = mod.prepare_for_device(state[i], params)
                    rs = mod.forward(x_in, params)
                    preserves[i] = params["quant_preserve"]

                    if is_target:
                        h_cpu = rs[0].float().cpu()          # [T, 5120]
                        a_cpu = captured_a[0][0].float().cpu()  # [T, 17408]
                        captured_a[0] = None
                        m = meta[i]

                        for k in sum_h:
                            idxs = m[k]
                            if idxs:
                                sum_h[k] += h_cpu[idxs].double().sum(dim=0)
                                cnt_h[k] += len(idxs)
                        if m["think_all"]:
                            sum_u_think += a_cpu[m["think_all"]].double().sum(dim=0)
                            cnt_u_think += len(m["think_all"])

                        # Collect balanced subsample per trace (~64 tokens/trace -> ~3000 total)
                        # Union of contrast-relevant indices
                        c_sets = [
                            (m["short_think"], m["long_think"]),
                            (m["decisive"], m["doubt"]),
                            (m["pre_close"], m["mid_think"]),
                            (m["phase2"], m["think_all"]),
                        ]
                        rel_pos = sorted(set(
                            m["short_think"] + m["long_think"] + m["doubt"] +
                            m["pre_close"] + m["phase2"] + m["think_all"]
                        ))
                        if rel_pos:
                            # Always prioritize rare classes (doubt, pre_close, phase2) + uniform sample
                            rare = sorted(set(m["doubt"] + m["pre_close"] + m["phase2"]))
                            other = [p for p in rel_pos if p not in set(rare)]
                            cap_other = max(0, 64 - min(len(rare), 40))
                            if len(rare) > 40:
                                perm = torch.randperm(len(rare), generator=rng_sub)[:40].tolist()
                                rare = [rare[j] for j in perm]
                            if len(other) > cap_other:
                                perm = torch.randperm(len(other), generator=rng_sub)[:cap_other].tolist()
                                other = [other[j] for j in perm]
                            sel = sorted(set(rare + other))
                            sel_set_maps = [{p for p in pos} for pos, _ in c_sets]
                            neg_set_maps = [{p for p in neg} for _, neg in c_sets]
                            ridge_X_chunks.append(a_cpu[sel].to(torch.float16))
                            ridge_tid_chunks.append(torch.full((len(sel),), i, dtype=torch.int32))
                            for c_idx in range(4):
                                yv = [1.0 if p in sel_set_maps[c_idx] else (-1.0 if p in neg_set_maps[c_idx] else 0.0) for p in sel]
                                ridge_y_chunks[c_idx].append(torch.tensor(yv, dtype=torch.float32))

                    state[i] = rs.cpu()

                if is_target:
                    mod.mlp.downs[0].forward = orig_down_fwd
                    # Extract Heretic V2 weight tensor before unloading
                    W_h = orient_down_weight(mod.mlp.downs[0].inner.get_weight_tensor().float()).cpu()
                    heretic_W_map[layer] = W_h
                    w_norm = float(W_h.norm())

                    # Compute residual contrast means
                    means = {k: (sum_h[k] / max(cnt_h[k], 1)).float() for k in sum_h}
                    u_think = (sum_u_think / max(cnt_u_think, 1)).float()

                    v_concise = unit(means["short_think"] - means["long_think"])
                    v_antidoubt = unit(means["decisive"] - means["doubt"])
                    v_close = unit(means["pre_close"] - means["mid_think"])
                    v_phase2 = unit(means["phase2"] - means["think_all"])
                    v_wsp1 = unit(0.50 * v_concise + 0.30 * v_antidoubt + 0.20 * v_close)
                    u_wsp1 = unit(u_think)

                    # Orthonormal 4-subspace V for WSP v2.4
                    V_v24 = gram_schmidt_cols(torch.stack([v_concise, v_antidoubt, v_close, v_phase2], dim=1))

                    # Exact Woodbury dual-space ridge with trace-level held-out CV for U_v24 [4, 17408]
                    X_all = torch.cat(ridge_X_chunks, dim=0)
                    tids_all = torch.cat(ridge_tid_chunks, dim=0)
                    y_all = [torch.cat(ridge_y_chunks[c], dim=0) for c in range(4)]
                    if X_all.shape[0] > RIDGE_MAX_SAMPLES:
                        perm = torch.randperm(X_all.shape[0], generator=rng_sub)[:RIDGE_MAX_SAMPLES]
                        X_all = X_all[perm]
                        tids_all = tids_all[perm]
                        y_all = [yc[perm] for yc in y_all]

                    X_gpu = X_all.to(device=device, dtype=torch.float32)
                    tids_gpu = tids_all.to(device=device)
                    U_rows = []
                    val_corrs = []
                    best_lams = []
                    for c_idx in range(4):
                        u_c, lam_c, vr_c = fit_ridge_cv(X_gpu, y_all[c_idx].to(device), tids_gpu)
                        U_rows.append(u_c.cpu())
                        val_corrs.append(vr_c)
                        best_lams.append(lam_c)
                    U_v24 = torch.stack(U_rows, dim=0)  # [4, 17408]
                    del X_gpu, tids_gpu, X_all

                    layer_stats[layer] = {
                        "w_norm": w_norm,
                        "u_wsp1": u_wsp1,
                        "v_wsp1": v_wsp1,
                        "v_concise": v_concise,
                        "v_antidoubt": v_antidoubt,
                        "v_close": v_close,
                        "v_phase2": v_phase2,
                        "V_v24": V_v24,
                        "U_v24": U_v24,
                        "ridge_corrs": {
                            "concise": val_corrs[0],
                            "antidoubt": val_corrs[1],
                            "close": val_corrs[2],
                            "phase2": val_corrs[3],
                        },
                        "ridge_lams": best_lams,
                        "u_think_norm": round(float(u_think.norm()), 4),
                        "contrast_l2": {
                            "concise": round(float((means["short_think"] - means["long_think"]).norm()), 4),
                            "antidoubt": round(float((means["decisive"] - means["doubt"]).norm()), 4),
                            "close": round(float((means["pre_close"] - means["mid_think"]).norm()), 4),
                            "phase2": round(float((means["phase2"] - means["think_all"]).norm()), 4),
                        },
                    }
                    print(f"  [TARGET L{layer:2d}] {time.time()-t0:.1f}s | w_norm={w_norm:.2f} | "
                          f"heldout_r={val_corrs} lams={[int(x) for x in best_lams]}", flush=True)
                elif idx == 0 or layer % 8 == 0:
                    print(f"  [pass mod {idx:2d} L{layer:2d}] {time.time()-t0:.1f}s", flush=True)

                mod.unload()

        del state, orig_ids, preserves, model
        gc.collect()
        free_mem()

        # Heretic V2 vs Stock ARA overlap analysis
        print("\nComputing Heretic V2 vs Stock DaisyRose ARA overlap across 14 target layers...", flush=True)
        ara_info = compute_ara_overlap(heretic_W_map, device)
        del heretic_W_map
        gc.collect()
        free_mem()

        # Assemble tensors + norm-matched random controls + ARA-orthogonalized variants
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tensors_out = {}
        report_layers = {}
        ctrl_rng = torch.Generator().manual_seed(CONTROL_SEED)

        for L in ALL_TARGET_LAYERS:
            st = layer_stats[L]
            ara = ara_info[L]
            U_ara = ara["U_ara"]  # [5120, 8]
            w_norm = st["w_norm"]

            # Measure cosine overlap with Heretic V2 ARA subspace
            cos_v1 = (U_ara.T @ st["v_wsp1"]).abs()
            max_cos_v1 = float(cos_v1.max())
            proj_v1 = float(cos_v1.norm())  # ||U_ara^T v1||_2

            V24 = st["V_v24"]  # [5120, 4]
            cos_v24_mat = (U_ara.T @ V24).abs()  # [8, 4]
            max_cos_v24 = float(cos_v24_mat.max())
            subspace_overlap_v24 = float(cos_v24_mat.norm() / math.sqrt(4.0))

            # ARA-orthogonalized copies (exact projection out of top-8 Heretic diff directions)
            v1_orth = unit(st["v_wsp1"] - U_ara @ (U_ara.T @ st["v_wsp1"]))
            V24_orth = gram_schmidt_cols(V24 - U_ara @ (U_ara.T @ V24))

            # Scaling for 0.5% relative Frobenius norm
            s_v1 = TARGET_REL_NORM * w_norm
            s_v24 = (TARGET_REL_NORM * w_norm) / 2.0  # sqrt(4 * s^2) = 2s = 0.005 * ||W||_F

            # Norm-matched random controls (orthogonal to WSP V)
            r_v1 = torch.randn(5120, generator=ctrl_rng)
            r_v1 = unit(r_v1 - torch.dot(r_v1, st["v_wsp1"]) * st["v_wsp1"])
            r_u1 = unit(torch.randn(17408, generator=ctrl_rng))

            R_V24 = torch.randn(5120, 4, generator=ctrl_rng)
            R_V24 = R_V24 - V24 @ (V24.T @ R_V24)
            R_V24 = gram_schmidt_cols(R_V24)
            R_U24 = torch.stack([unit(torch.randn(17408, generator=ctrl_rng)) for _ in range(4)], dim=0)

            # Verify exact Frobenius norm match
            # ||v s u^T||_F == s (since ||v||=||u||=1)
            # ||V diag(s) U||_F == sqrt(sum_k s^2 ||U[k]||^2) == 2*s (since V^T V = I_4, ||U[k]||=1)
            frob_v24 = float((V24 * s_v24).pow(2).sum().sqrt())
            frob_rand24 = float((R_V24 * s_v24).pow(2).sum().sqrt())
            assert abs(frob_v24 - TARGET_REL_NORM * w_norm) < 1e-3
            assert abs(frob_v24 - frob_rand24) < 1e-4

            p = f"layers.{L}"
            # WSP v1 (unit factors + scalar)
            tensors_out[f"{p}.wsp_v1.v"] = st["v_wsp1"].to(torch.float32)
            tensors_out[f"{p}.wsp_v1.v_orth"] = v1_orth.to(torch.float32)
            tensors_out[f"{p}.wsp_v1.u"] = st["u_wsp1"].to(torch.float32)
            tensors_out[f"{p}.wsp_v1.scale"] = torch.tensor([s_v1], dtype=torch.float32)
            # Individual contrast axes for ablations
            tensors_out[f"{p}.axes.v_concise"] = st["v_concise"].to(torch.float32)
            tensors_out[f"{p}.axes.v_antidoubt"] = st["v_antidoubt"].to(torch.float32)
            tensors_out[f"{p}.axes.v_close"] = st["v_close"].to(torch.float32)
            tensors_out[f"{p}.axes.v_phase2"] = st["v_phase2"].to(torch.float32)
            # WSP v2.4 4-subspace (BF16 ready for Track B + FP32 master)
            tensors_out[f"{p}.wsp_v24.V"] = V24.to(torch.float32)           # [5120, 4]
            tensors_out[f"{p}.wsp_v24.V_orth"] = V24_orth.to(torch.float32) # [5120, 4]
            tensors_out[f"{p}.wsp_v24.U"] = st["U_v24"].to(torch.float32)   # [4, 17408]
            tensors_out[f"{p}.wsp_v24.scale"] = torch.tensor([s_v24] * 4, dtype=torch.float32)
            # Norm-matched random controls
            tensors_out[f"{p}.rand_v1.v"] = r_v1.to(torch.float32)
            tensors_out[f"{p}.rand_v1.u"] = r_u1.to(torch.float32)
            tensors_out[f"{p}.rand_v1.scale"] = torch.tensor([s_v1], dtype=torch.float32)
            tensors_out[f"{p}.rand_v24.V"] = R_V24.to(torch.float32)
            tensors_out[f"{p}.rand_v24.U"] = R_U24.to(torch.float32)
            tensors_out[f"{p}.rand_v24.scale"] = torch.tensor([s_v24] * 4, dtype=torch.float32)

            report_layers[str(L)] = {
                "is_v1_layer": L in WSP_V1_LAYERS,
                "is_late_layer": L in WSP_LATE_LAYERS,
                "w_heretic_norm": ara["w_heretic_norm"],
                "w_stock_norm": ara["w_stock_norm"],
                "rel_diff_heretic_vs_stock": ara["rel_diff_heretic_vs_stock"],
                "ara_top8_energy_ratio": ara["top8_sv_energy_ratio"],
                "wsp_v1_max_cos_ara": round(max_cos_v1, 4),
                "wsp_v1_proj_ara": round(proj_v1, 4),
                "wsp_v24_max_cos_ara": round(max_cos_v24, 4),
                "wsp_v24_subspace_overlap_ara": round(subspace_overlap_v24, 4),
                "ridge_corrs": st["ridge_corrs"],
                "contrast_l2": st["contrast_l2"],
                "scale_v1_frob": round(s_v1, 4),
                "scale_v24_per_subspace": round(s_v24, 4),
                "target_rel_norm": TARGET_REL_NORM,
            }
            print(f"  L{L:2d}: rel_diff(H-S)={ara['rel_diff_heretic_vs_stock']:.4f} | "
                  f"max_cos_ARA(v1={max_cos_v1:.4f}, v24={max_cos_v24:.4f}) | "
                  f"ridge_r={list(st['ridge_corrs'].values())}", flush=True)

        save_file(tensors_out, str(SAFETENSORS_PATH))
        # Calculate exact BF16 Track B VRAM footprint (14 layers x rank-4 x (5120+17408) x 2B)
        track_b_bytes = len(ALL_TARGET_LAYERS) * 4 * (5120 + 17408) * 2
        report = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "source_traces": str(TRACES_PATH),
            "heretic_exl3": HERETIC_EXL3,
            "stock_exl3": STOCK_EXL3,
            "artifact_safetensors": str(SAFETENSORS_PATH),
            "artifact_bytes": SAFETENSORS_PATH.stat().st_size,
            "track_b_bf16_vram_bytes": track_b_bytes,
            "wsp_v1_layers": WSP_V1_LAYERS,
            "wsp_late_layers": WSP_LATE_LAYERS,
            "dflash2_taps": sorted(DFLASH2_TAPS),
            "dflash2_tap_collision": sorted(set(ALL_TARGET_LAYERS) & DFLASH2_TAPS),
            "target_rel_norm": TARGET_REL_NORM,
            "control_seed": CONTROL_SEED,
            "mask_summary": mask_summary,
            "layers": report_layers,
        }
        REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nSaved WSP artifact: {SAFETENSORS_PATH} ({SAFETENSORS_PATH.stat().st_size / 1e6:.2f} MB)")
        print(f"Track B BF16 VRAM footprint (14 layers x rank 4): {track_b_bytes / 1e6:.2f} MB")
        print(f"Saved report: {REPORT_PATH}", flush=True)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        time.sleep(2)
        print("Restoring local-llm-manager.service...", flush=True)
        subprocess.run(["systemctl", "--user", "reset-failed", "local-llm-manager.service"], check=False)
        subprocess.run(["systemctl", "--user", "start", "local-llm-manager.service"], check=False)


if __name__ == "__main__":
    main()
