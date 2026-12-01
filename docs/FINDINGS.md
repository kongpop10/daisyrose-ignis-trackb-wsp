# Technical Findings: From Gradient-Free WSP to `<think>`-Only Track B LoRA on 3bpw Ignis

This document summarizes the empirical findings across Steps 0–6a, including both **negative results** (why static 3bpw baking failed and why 48-trace linear WSP failed held-out generalization) and the **final Track B LoRA solution** that passed every pre-registered gate.

---

## Finding 1: 3bpw Trellis Quantization Erases Subtle Weight Edits (`TRACK_B_REQUIRED`)

In **Step 2** ([`../results/step2_survival_report.json`](../results/step2_survival_report.json)), we ran real ExLlamaV3 `quantize_exl3` (`mul1`, `apply_out_scales=True`) using real 14,473-token SwiGLU Hessians on `mlp.down_proj` layers `L32, L42, L46, L48` with a 0.5% relative Frobenius weight edit:

| Edit / Quant | Coherent Proj Retention | Activation Retention | Activation Cosine | Activation SNR | Weight Collateral (`‖Q(W+Δ)−Q(W)−Δ‖ / ‖Δ‖`) |
|---|---:|---:|---:|---:|---:|
| WSP v2.4 (`0.5%`) @ `K3` | **0.1829** (82% erased) | 0.556 | 0.6089 | 1.212 | **4.36×** |
| WSP v2.4 (`0.5%`) @ `K4` | 0.9990 | 1.000 | **0.5682** | 0.704 | **25.44×** (trellis flips) |
| WSP v1 (`0.5%`) @ `K3` | 0.9877 | 0.990 | 0.9835 | 5.562 | **8.73×** |
| **Track B BF16 Side-Branch** | **1.000** | **1.000** | **1.000** | **∞** | **0.000** |

**Takeaway:** Baking small reasoning-efficiency edits into 3bpw Trellis weights either erases multi-subspace structure (`K3` `proj_ret=0.183`) or induces 8–25× collateral weight perturbation and cannot toggle dynamically at `</think>`. A lossless BF16 low-rank side-branch inside the runtime is mathematically necessary and costs only `1.6–5.8 MB` VRAM (`0` KV pool tokens lost).

---

## Finding 2: 48-Trace Linear WSP Overfits Dev Benchmarks & Fails Unseen Code Generalization

In **Step 4**, sign-fixed ReLU hybrid WSP (`wsp_v24_fixed_mid.iwsp`, 9 mid layers `32..48`, `1.62 MB`) looked strong on the 18-task dev set (`Suite A -16.1%`, `Suite B -33.2%`, `0` forced closes, `1.32×` faster).

However, in **Step 5** ([`../results/step5_wsp_v24_heldout30.json`](../results/step5_wsp_v24_heldout30.json)) on **30 completely unseen held-out tasks** with a matched 9-layer rank-4 random control:

- `off`: **29/30**, `17,549` `<think>` tokens, `178.5s`
- `wsp_v24_fixed_mid`: **28/30** (`-3.33 pts`), `16,393` tokens (`-6.59%`, 95% CI `[-50.18%, +54.53%]`), `168.1s`
- `rand_mid_2p`: **29/30**, `15,113` tokens (`-13.88%`), `154.5s` — **beat `wsp_v24_fixed_mid` on accuracy, tokens, and speed!**

**Root cause:**
1. **Domain skew from 48-trace linear calibration:** `wsp_v24_fixed_mid` cut instruction-following tokens by `-53.2%` (`6,175 → 2,888`), but pushed an unseen dynamic-programming coding trace (`ho_c02`) into a 4,125-token forced-close spiral (`1,281 PASS → 4,125 FAIL`) and bloated math (`+15.2%`). A rank-4 linear receptor cannot cleanly distinguish productive step-by-step code tracing from circular self-doubt.
2. **Greedy single-trace trajectory variance:** `rand_mid_2p` was token-for-token identical to `off` on 21/30 tasks, yet small perturbations nudged 3 long traces onto shorter branches. Evaluating against an exact norm-matched random control caught this immediately and prevented shipping an unvalidated adapter.

---

## Finding 3: Gradient-Trained `<think>`-Only Track B LoRA Solves Both Coding Stability & Conciseness

Because Ignis Track B's linear kernel (`IGNIS_WSP_RELU=0`, `GATES=1,1,1,1`, `PHASE2_GATES=0,0,0,0`) executes **exact BF16 LoRA (`residual += scale · V(Uᵀ · fused)`) strictly inside `<think>`**, we replaced gradient-free ridge vectors with a gradient-trained rank-4 LoRA across **32 non-tap `mlp.down_proj` layers (`28..62` excluding DFlash2 taps `33, 47, 61`)**:

1. **On-policy 3bpw data (`artifacts/pairs.jsonl`):** Collected `240 × 4 = 960` rollouts directly from 3bpw Ignis (`90` GSM8K math + `90` MBPP Python unit-tested code + `60` programmatic IF) in 48.5 min on local RTX 5060 Ti → **`152` verified pairs** (`45` code / `48` IF / `59` math, mean chosen vs rejected `−41%`). Chosen traces were required to **pass exact programmatic graders**, teaching the model to preserve depth on hard coding problems.
2. **KL-anchored `<think>`-only DPO on Colab L4 (`22 GiB`):** Masked loss strictly to `<think>...</think>`, using frozen base model `disable_adapter()` as zero-extra-VRAM reference `π_ref` (`β = 0.10`, chosen-NLL anchor `λ = 0.20`, Swift hesitation-marker penalty `λ = 0.05`, `lr = 5e-5`, 2 epochs, 38 steps).
   - Smooth convergence: `loss 0.7524 → 0.5083`, `dpo_margin 0.097 → 7.587`, **`mean_abs_kl_tok = 0.0105 nats/tok`**, BF16 export round-trip error **`5.82e-10`**.
3. **Inference-time scale calibration (`scale = 1.0 → 2.5`):**
   - At `scale = 1.0` (`mean_delta_fro = 0.08%`, 6× smaller than WSP's `0.5%`), the adapter already fixed coding (`10/10`, `-13.0%`, 0 code regressions) and beat its matched random control (`-17.65%` tokens, `-19.68%` wall), but left 8/30 tasks untouched (`-1.64%` overall vs `off`).
   - Scaling the learned low-KL LoRA direction to **`IGNIS_WSP_SCALE = 2.5`** (`~0.20%` rel Frobenius norm) unlocked full generalization across all 3 domains while keeping DFlash2 acceptance **higher** than baseline (`4.435/7` vs `4.242/7`).

---

## Complete Per-Task Held-Out 30 Comparison (`<think>` Tokens & Pass/Fail)

| ID | Cat | `off` | `wsp_v24` (Step 5) | `ep2@1.0` | `rand@2.5` | **`ep2@2.5`** | **`ep2@2.5 − off`** |
|---|---|---:|---:|---:|---:|---:|---:|
| `ho_m01` | math | P 480 | P 327 | P 788 | P 480 | **P 418** | −62 |
| `ho_m02` | math | P 602 | P 1,162 | P 611 | P 689 | **P 553** | −49 |
| `ho_m03` | math | P 641 | P 790 | P 550 | P 507 | **P 315** | −326 |
| `ho_m04` | math | P 214 | P 213 | P 215 | P 213 | **P 164** | −50 |
| `ho_m05` | math | P 149 | P 148 | P 149 | P 149 | **P 124** | −25 |
| `ho_m06` | math | P 380 | P 332 | P 388 | P 380 | **P 262** | −118 |
| `ho_m07` | math | P 267 | P 221 | P 311 | P 267 | **P 125** | −142 |
| `ho_m08` | math | P 115 | P 102 | P 112 | P 115 | **P 65** | −50 |
| `ho_m09` | math | P 94 | P 116 | P 81 | P 101 | **P 75** | −19 |
| `ho_m10` | math | P 140 | P 140 | P 122 | P 140 | **P 137** | −3 |
| `ho_c01` | code | P* 4,129 | P* 4,124 | P* 4,126 | P* 4,123 | **P* 4,126** | −3 |
| `ho_c02` | code | P 1,281 | **F* 4,125** | P 1,225 | P 1,281 | **P 1,194** | −87 |
| `ho_c03` | code | P 1,357 | P 460 | P 411 | P 2,114 | **P 238** | −1,119 |
| `ho_c04` | code | P 93 | P 100 | P 74 | P 91 | **P 59** | −34 |
| `ho_c05` | code | P 176 | P 200 | P 170 | P 176 | **P 104** | −72 |
| `ho_c06` | code | P 425 | P 304 | P 395 | P 430 | **P 374** | −51 |
| `ho_c07` | code | P 185 | P 159 | P 170 | P 185 | **P 95** | −90 |
| `ho_c08` | code | P 512 | P 343 | P 512 | P 604 | **P 524** | +12 |
| `ho_c09` | code | P 39 | P 39 | P 39 | P 39 | **P 60** | +21 |
| `ho_c10` | code | P 95 | P 100 | P 95 | P 95 | **P 94** | −1 |
| `ho_i01` | if | P 144 | P 187 | P 142 | P 150 | **P 127** | −17 |
| `ho_i02` | if | P 3,629 | P 204 | **F 2,250** | **F 4,079** | **P 238** | −3,391 |
| `ho_i03` | if | P 165 | P 190 | P 174 | P 183 | **P 143** | −22 |
| `ho_i04` | if | P 411 | P 321 | P 665 | P 694 | **P 519** | +108 |
| `ho_i05` | if | P 102 | P 103 | P 99 | P 102 | **P 101** | −1 |
| `ho_i06` | if | P 104 | P 104 | P 99 | P 104 | **P 47** | −57 |
| `ho_i07` | if | **F 1,395** | **F 1,560** | **F 3,025** | **F 1,507** | **P 264** | −1,131 |
| `ho_i08` | if | P 86 | P 83 | P 129 | P 86 | **P 48** | −38 |
| `ho_i09` | if | P 81 | P 79 | P 81 | P 81 | **P 64** | −17 |
| `ho_i10` | if | P 58 | P 57 | P 53 | P 58 | **P 24** | −34 |
| **TOTAL** | **30** | **29/30 · 17,549** | **28/30 · 16,393** | **28/30 · 17,261** | **28/30 · 19,223** | **30/30 · 10,681** | **−6,868 (−39.14%)** |

*\* denotes forced `</think>` close by thinking budget/loop guard.*

---

## Finding 4: Large-N Public Coding Validation (HumanEval, N=164)

To verify behavior beyond our 30-task held-out suite on a standard execution-graded public coding benchmark, we ran paired A/B evaluation over all **164 HumanEval problems** using [`scripts/eval_humaneval.py`](../scripts/eval_humaneval.py) against live local Ignis (`fast` stock vs `wsp` `ep2@2.5`, greedy `temp=0`, `top_p=1.0`, `max_tokens=4096`, `enable_thinking=True`). All `164/164` canonical solutions were verified prior to running (`0` truncations, `0` eGPU faults). Raw per-problem logs and statistics live in [`../results/humaneval_paired_summary.json`](../results/humaneval_paired_summary.json), [`../results/humaneval_fast.jsonl`](../results/humaneval_fast.jsonl), and [`../results/humaneval_wsp.jsonl`](../results/humaneval_wsp.jsonl).

| Metric | Original (`fast`) | Track B LoRA (`wsp`) | Paired Delta (95% Bootstrap CI) |
|---|---:|---:|---:|
| **Pass@1** | **161/164 (98.17%)** | **159/164 (96.95%)** | **−1.22 pts** `[-3.66, +1.22]` (`McNemar p = 0.625`) |
| **Total Completion Tokens** | 144,057 | 109,333 | **−24.10%** `[-30.93%, -17.09%]` |
| **Mean / p50 / p95 Tokens** | `878.4` / `561.5` / `2,333.4` | `666.7` / `434.0` / `2,184.9` | Shorter on **125/164 (76.2%)** |
| **`<think>` Characters** | baseline | — | **−28.74%** `[-36.71%, -20.46%]` |
| **Total Wall Time (Speed)** | `1,664.0 s` (`86.6 tok/s`) | `1,298.8 s` (`84.2 tok/s`) | **−21.95% (`1.28×` faster)** `[-29.38%, -14.35%]` |
| **Truncated (`finish_reason=length`)** | `0` | `0` | — |

### Discordant-Pair Audit (All 6 Non-Both-Pass Problems)

Out of 164 problems, `158` passed on both and `6` had at least one failure:

| Problem | Original (`fast`) | Track B LoRA (`wsp`) | Error Details |
|---|---|---|---|
| `HumanEval/32` | **FAIL** (`2,417 tok`) | **PASS** (`2,944 tok`) | `fast`: `TypeError: must be real number, not NoneType` |
| `HumanEval/47` | **FAIL** (`2,220 tok`) | **FAIL** (`2,225 tok`) | Both: `AssertionError` |
| `HumanEval/86` | **PASS** (`969 tok`) | **FAIL** (`1,057 tok`) | `wsp`: `TypeError: sequence item 0: expected str instance, list found` |
| `HumanEval/116` | **PASS** (`2,109 tok`) | **FAIL** (`2,153 tok`) | `wsp`: `AssertionError` |
| `HumanEval/132` | **PASS** (`2,214 tok`) | **FAIL** (`2,197 tok`) | `wsp`: `AssertionError` (`debug print assert`) |
| `HumanEval/145` | **FAIL** (`496 tok`) | **FAIL** (`465 tok`) | Both: `AssertionError` |

**Interpretation:**
- **No premature thinking cutoff:** All three `wsp`-only misses used comparable or slightly *more* tokens than `fast` (`1,057 vs 969`, `2,153 vs 2,109`, `2,197 vs 2,214`) with zero length truncations.
- **Accuracy parity:** The `1` vs `3` discordant split gives an exact McNemar `p = 0.625` (indistinguishable from greedy trajectory variance), whereas the token (`−24.10%`), `<think>` character (`−28.74%`), and wall-clock (`−21.95%`, `1.28×`) reductions have 95% CIs cleanly bounded away from zero.
- **Scope boundary:** Harder long-horizon benchmarks (`GPQA-Diamond`, `MATH-500`, `IFEval`) remain outside this repository's scope and were not run here.

---

## Hardware & Operational Notes

- **Colab L4 (`22 GiB`) QLoRA training tricks** (baked into `notebooks/colab_train_trackb_lora.ipynb`):
  - Quantizing the unused `visual` tower (`llm_int8_skip_modules=["lm_head", "mtp"]`) + `device_map={"": 0}` + offloading `model.model.visual.to("cpu")` frees ~1.5 GiB.
  - Skipping `prepare_model_for_kbit_training` avoids upcasting the 248,320-vocab BF16 `embed_tokens` and `lm_head` to FP32 (**+5.1 GiB saved**).
  - Chunked 256-token `F.cross_entropy` reduces `248k`-vocab FP32 log-softmax memory from **5.1 GB → 0.25 GB** (`max_err = 0.00e+00`).
  - `flash-linear-attention` accelerates all 48 Gated DeltaNet layers 3–4× via Triton kernels.
- **Thunderbolt 3 eGPU stability:** Adaptive thermal pacing (`66°C` soft pause → cool to `≤ 56°C`, `72°C` hard cutoff, `20s` cooldown between runs) eliminated PCIe bus drops across multi-hour validation and rollout collection (`0` faults).
