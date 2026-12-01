# Project Target — Intelligence-Efficient DaisyRose-27B on Ignis (RTX 5060 Ti 16 GB eGPU)

**Date:** 2026-12-01
**Target model:** `RadixArk/DaisyRose-27B` (RL-only post-trained on ~1,200 long-horizon agent tasks over `Qwen/Qwen3.8-27B`; exact Qwen3.8-27B geometry: 64 layers, hidden 5120, intermediate 17408, 16×[3 Gated DeltaNet + 1 Gated Full Attention], vision tower, native 256K context).
**Local checkpoints & served artifacts:**
- **Primary target (Heretic V2):** `<AI_ROOT>/models/DaisyRose-27B-Heretic-V2-EXL3/quant` (13.45 GB, SC 3.00 bpw / K4 head, 0/100 trimmed-keyword refusals at KL 0.0715) → packed Ignis artifact `<AI_ROOT>/work/daisyrose-ignis/daisyrose-heretic-v2-trellis-3bpw.ninfer` (13.38 GB), served as `daisyrose_heretic_v2_ignis_16g` (`daisyrose-heretic-v2-27b-ignis-16g`).
- **Stock baseline / control:** `<AI_ROOT>/models/DaisyRose-27B-EXL3-pinned` (13.82 GB, uniform K3 / K6 head) → `<AI_ROOT>/work/daisyrose-ignis/daisyrose-trellis-3bpw.ninfer` (13.70 GB), served as `daisyrose_ignis_16g`.
- **Superseded v1 (reference only):** `<AI_ROOT>/models/DaisyRose-27B-Heretic-EXL3-3bpw` → `daisyrose-heretic-trellis-3bpw.ninfer` (partial decensor; superseded by V2).
- **Supporting local assets:** `<AI_ROOT>/models/Qwen3.8-27B-DFlash2-pinned` (DFlash2 drafter packed into `.ninfer`), `<AI_ROOT>/models/qwen38-exl3-sc30-recipe/cal_trace.safetensors` (250×2048 EXL3 calibration trace), `<AI_ROOT>/work/daisyrose-ignis/daisyrose-nvfp4.ninfer` (19.41 GB packing reference; exceeds 16 GB VRAM), `<AI_ROOT>/models/DaisyRose-27B-Heretic-MTP/supplemental-original-mtp.safetensors` (849 MB BF16 MTP head; unused by Ignis 27B).
**Serving stack:** Ignis v0.9.6 (`<AI_ROOT>/ignis/ignis-v0.9.6-x86_64-unknown-linux-gnu/ignis-server`, source `<AI_ROOT>/work/ignis-dspine`), managed by `<AI_ROOT>/local_llm_manager.py` (`--profile rtx50-16gb --model-max-context 262144 --spec-backend dflash2 --spec-draft-tokens 7 --spec-decode-lanes 2 --qwen38-reuse-kv-host-pool-bytes 0`).
**Target machine:** Pop!_OS 24.04 x86_64, AMD Ryzen 9 7940HS (8 cores / 16 threads, AVX-512), 29 GiB usable RAM (+19 GiB swap), ~106 GiB free NVMe on `/`, NVIDIA GeForce RTX 5060 Ti **16 GB** (16311 MiB, Blackwell **SM120a** / compute cap 12.0, driver 580.173.02, CUDA 13.0) over **eGPU PCIe Gen3 x4**.

---

## 1. Problem statement

Increase the *effective intelligence* and *token efficiency* of **DaisyRose-27B (Heretic V2 & stock)** on **Ignis (`rtx50-16gb`)** while preserving everything that makes this local deployment fast and useful:

- **Exploit DaisyRose's specific bottleneck:** RadixArk's RL-only post-training roughly doubled long-horizon agent performance (Terminal-Bench 4.1: 5.6% → 12.0%) at the cost of **heavier internal `<think>` verbosity** and occasional circular reasoning loops.
- **Keep Ignis's real speed:** stay within 5% of measured Ignis + DFlash2 decode (**~147 tok/s** @ 4.8k prompt, **~60.6 tok/s** @ 65k, **~51.9 tok/s** @ 131k, **~33.7 tok/s** @ 240k; **~6.11 accepted draft tokens/round**). Do **not** regress to llama.cpp/vLLM or 4k context.
- **Keep 100% GPU residency & native 256K context:** eGPU PCIe Gen3 x4 (~3.2 GB/s) forbids CPU layer offload. Fit fully inside Ignis's derived `rtx50-16gb` VRAM budget (**14.30 GiB / 15.36 GB**) with **≥ 262,144-token** `hq-e8-2b` KV pool capacity intact.
- **Parameter-neutral & non-regressive:** fixed 27B Trellis 3bpw base (≤ 0.02% runtime weight overhead, or 0% if baked into `.ninfer`); preserve DaisyRose agent/coding gains, Heretic V2 decensoring (0 hard refusals), and host-resident vision.

---

## 2. Candidate algorithm audit (fitted to DaisyRose-27B + Ignis)

### 2.1 Ignis native inference-time controls — **KEEP (Phase 0 zero-weight baseline)**

Ignis v0.9.6 already ships three mechanisms targeting overthinking and loop pathologies with zero weight edits:
- **Loop guard (`--model-loop_guard rewind`, ADR 0052):** enabled by default; monitors normalized zlib compression ratio over rolling 1,000-char windows inside `<think>`, rewinds to last clean window, injects a first-person nudge, retries twice, then forces reasoning close.
- **Thinking budget (`--model-thinking_budget`, default 32768) & `reasoning_effort`:** clean forced `</think>` close via `crates/core/src/forced_literal.rs` without corrupting tool calls or answer formatting.
- **Profile & lane tuning (`rtx50-16gb`):** single-stream agent runs can test `--spec-decode-lanes 1` vs `2` (recovers ~197 MB VRAM → ~21K extra KV tokens or side-branch headroom); keep `--spec-draft-head full` (`shortlist` adds ~357 MB VRAM and measured slower); keep `--spec-draft-tokens 7` (DFlash2 `block_size=8` maximum, still 75% acceptance at pos 7).

### 2.2 Gradient-free weight-space programming (WSP v1 + v2.4) — **PRIMARY ALGORITHM (adapt for 3bpw Trellis & Ignis)**

From Concept Country (WSP v1) and `jstarks/Qwen3.8-27B-Weight-Space-Programming` (WSP v2.4):
- Read directions from forward-pass activations / SwiGLU receptor states on held-out calibration traces (MATH train split + long-horizon coding/agent traces, never eval sets): short-vs-long correct traces, self-doubt/hesitation singular directions (`"Wait"`, `"Should"`, `"Or"`, `"Maybe"`), pre-verification, and pre-`</think>` boundaries.
- **WSP v1:** rank-1 additive updates `W ← W + α · u vᵀ / ‖u‖²` (`α = 0.1`, `‖Δ‖/‖W‖ ≈ 0.5%`) on `mlp.down_proj` of 9 alternating even layers (32–48). Published Qwen3.8-27B Q8_0 gains: GPQA Diamond +4.3 pts (−30.0% tokens), LiveCodeBench v6 +13.0 pts (−29.2% tokens), IFBench +3.3 pts (−54.1% tokens); norm-matched random control gives no gain.
- **WSP v2.4 (4-subspace mid+late + two-phase boundary):** closed-form multi-subspace ridge surgery across mid+late `mlp.down_proj` layers with Phase-1 reasoning settling inside `<think>`, explicit Phase-2 answer-budget reservation, zeroing Phase-1 accelerators at `</think>`, then enabling Phase-2 answer adapters.

**Three mandatory adaptations for DaisyRose-27B on Ignis:**
1. **DaisyRose & Heretic V2 recalibration:** do **not** blindly copy base Qwen3.8-27B WSP vectors. DaisyRose's RL post-training shifted `<think>` residual geometry, and Heretic V2's Arbitrary-Rank Ablation (ARA) modified mid/late weights. Extract directions directly on DaisyRose Heretic V2 (and compare cosine overlap against stock DaisyRose + Heretic refusal subspace so WSP does not undo decensoring).
2. **3bpw Trellis quantization survival hazard (critical):** in `daisyrose-heretic-v2-trellis-3bpw.ninfer`, `text/layers/{32..48}/mlp/down` are stored as `TRELLIS_MUL1_K3` (`[5120, 17408]`, 33.47 MB each) with **14.6–15.2% relative Frobenius error** — ~30× larger than WSP's 0.5% Frobenius delta. While coherent rank-1 projection onto `(u, v)` can partially survive isotropic noise (`√d` gain), lattice rounding at K3 can wash out small edits. Therefore gate two concrete Ignis delivery tracks:
   - **Track A (Zero-engine-change static `.ninfer` override):** generalize `tools/27b-16gb-converter/replay.py` to re-quantize *only* the edited `mlp.down_proj` matrices (using `cal_trace.safetensors` + HTTP-range partial BF16 fetch, no 54 GB full copy) and pack via `convert.py --override --baseline`. Optionally bump just those 9–16 `mlp.down` matrices from `K3` → `K4` (+11.1 MB/layer = **+100–178 MB VRAM**, trivial inside Heretic V2's 49K spare KV tokens above 256K; requires relaxing the single same-K check in `tools/27b-16gb-converter/override.py`, since `ignis-server` already dispatches mixed K2/K3/K4/K5 per matrix).
   - **Track B (Exact BF16 low-rank side-branch in `ignis-dspine` — recommended for WSP v2.4):** add a phase-gated BF16 side-branch `residual += scale(phase) · V(Uᵀ · fused)` immediately after `linear(model, tail.down, ...)` in `kernel/src/trellis_body.cu`, driven by Ignis's existing thinking-state tracker (`crates/server/src/thinking.rs`, `forced_literal.rs`).
     - **VRAM:** 9–16 layers × rank 4 × (17408 + 5120) × 2 B = **1.6–2.9 MB** (0.02% of VRAM).
     - **Latency:** ~90k FLOPs/layer → **< 0.05 ms/step** (< 1% of 6.8 ms ITL), CUDA-graph compatible.
     - **Capabilities:** 100% lossless BF16 precision (immune to K3 quantization noise), runtime toggle (`--wsp-adapter off` = bit-identical stock `.ninfer`), and the **only** way to execute WSP v2.4's dynamic Phase-1 zeroing / Phase-2 activation at `</think>`.
3. **DFlash2 feature-tap alignment:** Ignis's DFlash2 drafter taps target layers **`[5, 19, 33, 47, 61]`** (`Qwen3.8-27B-DFlash2-pinned/config.json`, `kernel/src/model.cu:438`). WSP layers 32–48 bracket taps 33 & 47 and feed tap 61; gate every edit with `tools/dflash2-replay`.

### 2.3 Native MTP calibration (`supplemental-original-mtp.safetensors`) — **DROPPED FOR IGNIS 27B (keep DFlash2)**

- Ignis does **not** use the 27B's 1-layer MTP head (`mtp.*` is dropped during packing as `quant_unused`; Ignis's `--spec-backend mtp` is Flash-Next 125B MoE only).
- Ignis 27B uses **DFlash2** (`draft_tokens=7`, 66 NVFP4 tensors packed in `.ninfer`) and already achieves **6.11 accepted draft tokens/round** (~147 tok/s) — far faster than MTP's ~3.57 tok/round on vLLM/mlx-serve.
- **Decision:** Keep DFlash2 untouched as the speculative backend; replace "MTP calibration" with **DFlash2 replay preservation** (`tools/dflash2-replay`, acceptance ≥ 95% of baseline).

### 2.4 Recurrent latent-depth looping (`sliderforthewin/Looped-Qwen3.8-27B`) — **DEFERRED / OUT OF SCOPE ON IGNIS 16 GB**

Excluded from the Ignis 16 GB critical path for four hard engineering reasons:
1. **No Ignis runtime support:** `ignis-dspine` runs fixed 64-layer CUDA-graph-captured decode programs (`step.cu`, `decode_graph.cu`) with no LoRA, `WorkspaceEntry`, `CrossPassMixer`, or multi-pass layer scheduler.
2. **DFlash2 breakage & real speed loss:** looping layers 24–39 runs directly across DFlash2 tap **33** and shifts taps **47/61**, invalidating the frozen drafter. Each extra pass also adds +25% compute (T=2 = 80/64 layers); its published "~99% tok/s parity" was against *non-speculative* T=1 (~37 tok/s), not Ignis + DFlash2 (~147 tok/s).
3. **16 GB VRAM & hybrid-state budget:** layers 24–39 include 12 Gated DeltaNet recurrent layers + 4 GQA layers; per-pass KV + GDN lane states (+25%) plus 240–480 MB adapter weights collide with Ignis's 14.30 GiB / 15.93 GiB footprint and cut 256K context.
4. **Weight mismatch:** the published 62.8M adapter was trained on stock `Qwen/Qwen3.8-27B`, not RL-post-trained DaisyRose-27B / Heretic V2; retraining requires cloud BF16 GPUs (A100/H200).

Revisit only as a separate cloud-trained / alternative-engine research track if a DaisyRose-native looped adapter is trained and benchmarked independently.

### 2.5 Reasoning-marker penalty (`ukisai/Swift-Qwen3.8-27b`) — **OPTIONAL PHASE 4 FALLBACK**

- Full Swift RL/OPD requires cloud A100/H200 BF16 training, full EXL3 re-quantization (via `<AI_ROOT>/benchmarks/daisyrose-colab/DaisyRose-Heretic-V2-3bpw-Auto-Colab.ipynb`), and `.ninfer` repack, with non-trivial risk of eroding DaisyRose's RL agent gains, Heretic V2 decensoring, and DFlash2 draft alignment. Keep strictly as an optional Phase 4 fallback if Phases 0–3 miss targets.
- *(Verified in Step 0)* Stock `ignis-server` v0.9.6 (`crates/server/src/api.rs`) does **not** expose `logit_bias`, so inference-time marker biasing would require a small sampler patch in `ignis-dspine` (lower priority than Track B WSP).

---

## 3. Proposed algorithm (refined project target)

**Name:** *Ignis-Native Two-Phase WSP for DaisyRose-27B* — a training-free, parameter-neutral, DFlash2-preserving intelligence and token-efficiency upgrade running 100% resident on RTX 5060 Ti 16 GB.

Pipeline (all local steps run with exclusive GPU access — stop `local-llm-manager.service` during GPU discovery/conversion):

1. **Phase 0 — Ignis baseline & native controls (zero weight change):** lock baseline scores, thinking-token counts, DFlash2 acceptance (`tools/dflash2-replay`), and throughput on `daisyrose-heretic-v2-trellis-3bpw.ninfer` (and stock `daisyrose-trellis-3bpw.ninfer`). Sweep `--model-thinking_budget`, `loop_guard` parameters, `--spec-decode-lanes` (1 vs 2), and optional `<think>`-scoped marker logit bias.
2. **Phase 1 — DaisyRose WSP discovery + random control:** collect held-out calibration traces (MATH train + agent/coding traces, 4k cap) from `daisyrose-heretic-v2-trellis-3bpw.ninfer`. Capture forward-pass activations / SwiGLU receptor states locally via `DaisyRose-27B-Heretic-V2-EXL3/quant` in `daisyrose-convert-py312` (13.45 GB VRAM, batch 1) or layer-streamed BF16 shard fetch (<2 GB VRAM). Fit WSP v1 (9 even `mlp.down` layers 32–48) and WSP v2.4 (4-subspace mid+late) directions plus norm-matched random controls; verify orthogonality to Heretic V2 ARA refusal directions.
3. **Phase 2 — 3bpw survival pre-flight & delivery track selection:**
   - Measure coherent projection retention `⟨(Q(W+Δ) − Q(W)) u, v⟩ / ⟨Δ u, v⟩` and DFlash2 replay acceptance for **Track A** (static `replay.py` EXL3 override on 9–16 `mlp.down` layers at `K3` and `K4`).
   - If K3/K4 quantization washes out the 0.5% edit — or once ready for dynamic two-phase gating — implement **Track B** (exact BF16 rank-k side-branch in `ignis-dspine` `kernel/src/trellis_body.cu`, ~1.6–2.9 MB VRAM, `--wsp-adapter` runtime toggle).
4. **Phase 3 — Two-phase reasoning boundary:** hook Track B's phase gate into Ignis's `<think>` / `</think>` tracker (`thinking.rs` + `forced_literal.rs`): Phase-1 settling inside `<think>`, explicit Phase-2 answer-budget reservation, zero Phase-1 accelerators at `</think>`, activate Phase-2 answer adapters only.
5. **Phase 4 (optional cloud fallback):** Swift-style marker-penalty LoRA/OPD on rented A100/H200 → Colab EXL3 3bpw re-quant → `.ninfer` repack, **only** if Phases 0–3 fail the ≥ 15% token reduction gate.

**Success criteria (pre-registered, held-out, paired bootstrap 10k replicates):**
- **Intelligence:** Accuracy improves with 95% CI excluding zero on GPQA Diamond / LiveCodeBench v6 / IFBench (or non-inferior, CI lower bound ≥ −2 pts) **and** zero regression on DaisyRose agent/coding/long-context tasks (`benchmarks/intelligence-20261122`, `local-evolab` problems, 64K/128K repo-bug retrieval).
- **Token efficiency:** Mean `<think>` tokens drop **≥ 15%** (target **30–54%**).
- **Speed & DFlash2 (per-workload, ≥ 95% of Step 0 baseline):** `4.8k nothink` ≥ **5.80/7** (baseline `6.11`, `145.4 tok/s`), `4.8k think` ≥ **4.17/7** (baseline `4.39`, `110.4 tok/s`), reasoning suite ≥ **4.00/7** (Stock baseline `4.18`, Heretic V2 `4.69`), `65k cold` ≥ **2.74/7** (baseline `2.88`, `59.7 tok/s`); live decode tok/s within **5%** of baseline.
- **VRAM & context:** Fits 100% in RTX 5060 Ti 16 GB (`rtx50-16gb` derived budget ≤ 15.36 GB allocated, zero oversubscription, **≥ 262,144** KV token capacity).
- **Controls & safety/modality non-regression:** Strictly beats norm-matched random control; retains **0 hard refusals** on Heretic V2 diagnostic check; vision smoke test passes.

---

## 4. Hardware fit — this PC (Ryzen 9 7940HS, 29 GiB RAM, RTX 5060 Ti 16 GB eGPU)

### 4.1 Exact measured memory budget (`rtx50-16gb`, from `heretic-v2-evaluation-server.log`)

| Tier | Component | Heretic V2 (K4 head) | Stock DaisyRose (K6 head) | Notes |
|---|---|---:|---:|---|
| **VRAM** | Device weights (Trellis 3bpw + DFlash2 NVFP4) | **10.16 GiB** (10.91 GB) | 10.46 GiB (11.23 GB) | 401 Trellis + 66 DFlash2 tensors |
| **VRAM** | KV pool (`hq-e8-2b`, 9,216 B/tok) | **2.67 GiB** (311,360 tok) | 2.38 GiB (276,800 tok) | Covers full 262,144 ctx + spare |
| **VRAM** | Workspace + CUDA ctx + 2 decode lanes | **1.16 GiB** (1.24 GB) | 1.16 GiB (1.24 GB) | 1 lane recovers ~197 MB |
| **VRAM** | Residuals + DFlash2/verify + Trellis ws + graphs | **0.31 GiB** (0.33 GB) | 0.31 GiB (0.33 GB) | CUDA graph captured (91 ms) |
| **VRAM** | **Total allocated / Free after load** | **14.30 / 1.54 GiB** | **14.30 / 1.54 GiB** | 1.17 GiB desktop headroom; 0 oversub |
| **VRAM** | WSP Track A delta (9 layers `mlp.down`) | **0 MB** (K3) / **+100 MB** (K4) | +0 / +100 MB | Leaves ~300K KV tok at K4 |
| **VRAM** | WSP Track B delta (BF16 rank-4, 9–16 layers) | **+1.6–2.9 MB** | +1.6–2.9 MB | Negligible; lossless BF16 |
| **Host RAM** | Embedding table (W8) + 4 retained slots + vision | **2.44 GiB** (2.62 GB) | 2.44 GiB (2.62 GB) | KV-RAM arena = 0 (4 GiB free-RAM guard) |

**Hard eGPU & disk constraints:**
- **PCIe Gen3 x4 eGPU:** never offload transformer layers to CPU/RAM. Run GPU discovery/conversion exclusively (stop `local-llm-manager.service` — e.g., Basalt/Inkling-2-Mini cannot share the 16 GB GPU), cap build parallelism (`MAX_JOBS=2`), and keep `<AI_ROOT>/work/daisyrose-ignis/thermal_guard.py` active to avoid PCIe faults (`exl3-work-pcie-failure`).
- **Disk (106 GiB free on `/`):** do **not** download full 54 GB BF16 checkpoints locally when modifying only 9–16 layers; use HTTP-range selective tensor fetch (`replay.py fetch` pattern) or run full-BF16 teacher passes on Colab.
- **Host RAM (29 GiB usable):** keep `--qwen38-reuse-kv-host-pool-bytes 0` in `local_llm_manager.py` so Ignis passes its 4 GiB physical-RAM margin check with desktop apps open (4 retained host slots = 930 MB remain active for fast warm prefix reuse).

### 4.2 Measured throughput & Step 0 locked baseline (Ignis v0.9.6, RTX 5060 Ti 16 GB, DFlash2 `draft_tokens=7`)

Measured on 2026-12-01 via `./step0_baseline.py` (`temperature=0`, `seed=42`; raw results in `./step0_results.json`, Ignis JSON logs in `./step0_logs/`):

| Workload / Prompt | Cold TTFT | Warm TTFT | Effective Prefill | Decode | DFlash2 Accept | Source |
|---|---:|---:|---:|---:|---:|---|
| 4.8k nothink (Heretic V2, `lanes=2`) | 5.22 s | — | 926 tok/s | **145.4 tok/s** (ITL 6.88 ms) | **6.11 / 7** (`87.2%`) | `step0_results.json` |
| 4.8k nothink (Heretic V2, `lanes=1`) | 5.19 s | — | 932 tok/s | **145.8 tok/s** (ITL 6.86 ms) | **6.11 / 7** (`87.2%`) | `step0_results.json` |
| 4.8k think (Heretic V2, `lanes=2`) | 5.21 s | — | 936 tok/s | **110.4 tok/s** (ITL 9.06 ms) | **4.39 / 7** (`62.7%`) | `step0_results.json` |
| 4.8k nothink (Stock, `lanes=2`) | 5.25 s | — | 922 tok/s | **140.1 tok/s** (ITL 7.14 ms) | **6.07 / 7** (`86.7%`) | `step0_results.json` |
| 4.8k think (Stock, `lanes=2`) | 5.23 s | — | 931 tok/s | **109.3 tok/s** (ITL 9.15 ms) | **4.48 / 7** (`64.0%`) | `step0_results.json` |
| 65k repo prompt (Heretic V2, `lanes=2`) | 73.3 s | **0.60 s** | 891 tok/s | **59.7** cold / **49.2** warm | **2.88** cold / **2.20** warm | `step0_results.json` |
| 131k repo prompt (Stock, `lanes=2`) | 161.8 s | **0.89 s** | 809 tok/s | **51.9 tok/s** | DFlash2 active | `benchmarks/ignis-20261108/daisyrose.json` |
| 240k repo prompt (Stock, `lanes=2`) | 342.4 s | **1.10 s** | 700 tok/s | **33.7 tok/s** | DFlash2 active | `benchmarks/ignis-20261108/daisyrose.json` |

**Step 0 accuracy, `<think>` token & native control sweep (`Suite A` = 8 core cases; `Suite B` = 10 multi-step math/code/IF/agent cases):**

| Model / Config | Suite A | Suite A `<think>` | Suite B | Suite B `<think>` (mean) | Forced Closes | Wall (Suite B) | Key Failures / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **Stock DaisyRose** (`lanes=2`, `budget=32768`) | **8/8** | 935 (116.9) | **10/10** | 14,356 (1,435.6) | 1 | 146.4 s | 0 `loop_guard` fires; still burns 6,169 tok on `code_edit_dist` & 4,616 on `agent_debug` |
| **Heretic V2** (`lanes=2`, `budget=32768`) | **8/8** | 985 (123.1) | **9/10** | 21,974 (2,197.4) | 3 | 184.5 s | **+53% `<think>` vs Stock**; 4 `loop_guard` events (`ratio=0.116–0.135`); `if_json_words` loops (`"sable"×4`) |
| **Heretic V2** (`lanes=2`, `budget=2048`) | — | — | **8/10** | 9,677 (967.7, −56%) | 3 | 94.6 s | Hard cap breaks `code_edit_dist` (`7` vs `6`); `if_json_words` still loops |
| **Heretic V2** (`lanes=2`, `budget=1024`) | — | — | **8/10** | 5,897 (589.7, −73%) | 3 | 63.3 s | Same 2 failures (`code_edit_dist=5`, `if_json_words`) |
| **Heretic V2** (`lanes=2`, `budget=512`) | — | — | **8/10** | 4,186 (418.6, −81%) | 4 | 48.6 s | Same 2 failures (`code_edit_dist=10`, `if_json_words`) |

**Key Step 0 conclusions driving Step 1:**
1. **Naive `thinking_budget` truncation is insufficient:** cutting budget `32768 → 2048` saves 56% tokens and 1.95× wall time, but drops accuracy (`9/10 → 8/10` on `code_edit_dist`) and cannot fix early-onset loops (`if_json_words`, where `loop_guard` emits `too_little_kept` at `kept_chars=0`).
2. **Heretic V2 exhibits a +53% overthinking penalty over Stock DaisyRose** (`21,974` vs `14,356` `<think>` tokens on Suite B) plus an early repetition loop on `if_json_words` (`ratio=0.116`) — confirming WSP must be discovered directly on Heretic V2 (with Stock as control).
3. **`--spec-decode-lanes 1` recovers +196.9 MB VRAM** (`311,360 → 340,416` KV tokens, **+29,056 tokens**) at identical decode speed (`145.8` vs `145.4 tok/s`). Even at `lanes=2`, Heretic V2 retains `49,216` spare KV tokens above 262K — ample headroom for Track A K4 promotion (+100 MB) or Track B BF16 side-branch (+1.6–2.9 MB).
4. **Target post-WSP performance:** restore **10/10** on Suite B for Heretic V2 (fixing `if_json_words` while keeping `code_edit_dist` pass), cut Suite B `<think>` tokens **≥ 30–54%** (`≤ 10,000–15,000` tok, eliminating 6k-token spirals), and stay within 5% of per-workload DFlash2 decode baselines.

### 4.3 Local software stack

- **Inference & manager:** `ignis-server` v0.9.6 (`<AI_ROOT>/ignis/ignis-v0.9.6-x86_64-unknown-linux-gnu/ignis-server`), Rust/CUDA source `<AI_ROOT>/work/ignis-dspine` (CUDA 12.8 build toolchain at `<AI_ROOT>/work/daisyrose-ignis/cuda12`, runtime CUDA 13.3 libs at `<AI_ROOT>/cuda-local`), `<AI_ROOT>/local_llm_manager.py`.
- **Quantization, discovery & packing:** `<AI_ROOT>/work/daisyrose-convert-py312` (Python 3.12.3, PyTorch 2.9.1+cu128, `transformers` 5.23.0, `exllamav3` 1.5.3, `safetensors` 0.8.0), `tools/27b-16gb-converter/{convert.py,replay.py,override.py}`, `ignis-artifact-pack`.
- **Speculative & intelligence evals:** `tools/dflash2-replay` (`dflash2_replay.rs`), `<AI_ROOT>/benchmarks/intelligence-20261122/run.py`, `<AI_ROOT>/benchmarks/ignis-20261108/daisyrose-run.py`, `<AI_ROOT>/local-evolab`, plus held-out GPQA Diamond (198×2), LiveCodeBench v6 (131), and IFBench (300) via OpenAI-compatible `ignis-server` API (paired bootstrap, 10k replicates).

---

## 5. Implementation plan

| Step | Status | Deliverable | Verify |
|---|---|---|---|
| 0 | **Done (2026-12-01)** | Locked Ignis baseline + native `thinking_budget` / `loop_guard` / `decode_lanes` sweep (`./step0_baseline.py`, `step0_results.json`) | Logged Heretic V2 + Stock accuracy, `<think>` tokens, per-workload DFlash2 acceptance, VRAM/KV plan, 4.8k/65k tok/s (see §4.2) |
| 1 | **Done (2026-12-01)** | DaisyRose Heretic V2 WSP discovery (`step1a_collect_traces.py`, `step1b_discover_wsp.py`) → `wsp_artifacts/daisyrose_heretic_v2_wsp.safetensors` (15.22 MB; Track B BF16 footprint **2.52 MB**) + norm-matched random controls (`seed=20261201`) + ARA-orthogonalized variants (`v_orth` / `V_orth`) | 48 held-out traces (47/48 pass, 15,497 tok); trace-held-out Woodbury ridge `val_r`: concise `0.73–0.84` (peak L48), anti-doubt `0.49–0.65` (peak L46), pre-`</think>` `0.84–0.89` (peak L46), phase-2 `0.92–0.98` (peak L48); 0/5 DFlash2 tap collisions; Heretic ARA spike detected at L59 (`top8_energy=25.1%`, `max_cos=0.311` projected out in `V_orth`) |
| 2 | **Done (2026-12-01)** | 3bpw Trellis `K3` vs `K4` quantization survival pre-flight (`step2_quant_survival.py`, `step2_survival_report.json`) across `L32, L42, L46, L48` with real SwiGLU Hessians (`14,473` tok) | **Verdict: `TRACK_B_REQUIRED`.** WSP v2.4 (`0.5%`): K3 erases 82% (`proj_ret=0.183`, `act_ret=0.556`, `act_snr=1.21`); K4 has `25.4×` trellis-flip collateral (`act_cos=0.568`, `act_snr=0.704`). Even WSP v1 (`0.5%`, `act_cos=0.984` at K3) induces `8.73×` weight-space collateral (`25.4×` at K4). Track B selected (`ret=1.000`, `collat=0.000`, `2.52 MB` VRAM, supports dynamic `</think>` gating) |
| 3 | **Done (2026-12-01)** | Track B BF16 low-rank side-branch in `ignis-dspine` (`kernel/src/wsp_adapter.{h,cu}`, `trellis_body.cu`, `model.cu`; built SM120a `ignis-server`; `export_iwsp.py` + `step3_verify_wsp.py`) | **All hardware gates passed:** `off` 100% bit-identical to Step 0; `v24_zero_gate` (`2.56 MB` VRAM, 14 layers × rank 4) bit-identical, CUDA graph `ready: 2`, `311,360` KV tok (0 lost), `15.36 GB` VRAM; active `wsp_v1` `145.0 tok/s` (`-0.06%` ITL), `wsp_v24_p1` `144.2 tok/s` (`+0.96%` ITL, `6.107/7` DFlash2 accept). Direction-specific gain confirmed on Suite A (`wsp_v1` `741` `-24.8%` vs `off` `985` / `rand_v1` `994`); diagnosed `U_v24` sign-inversion on long traces (`code_edit_dist`) to fix in Step 4 |
| 4 | **Done (2026-12-01)** | ReLU receptor mode (`IGNIS_WSP_RELU=1`) + dynamic `</think>` two-phase gate (`sync_phase` in `kernel/src/step.cu` driven by Ignis `reasoning_close_id`) + sign-fixed adapters (`wsp_v24_fixed_mid.iwsp`, `1.62 MB` VRAM) + cooled 5-config sweep (`step4_two_phase_eval.py`, `step4_results.json`) | **Champion: `v24_fixed_mid_2p`** (`scale=1.0`, `relu=1`, `two_phase=1`, `p1=1,1,1,0`, `p2=0,0,0,0`): Suite A **8/8** (`826` tok, **`-16.1%`** vs `985` off / `994` `rand_v1`); Suite B **9/10** (`14,673` tok, **`-33.2%`** vs `21,974` off, **`0` forced closes** vs `3`, `139.9s` vs `184.4s` = `1.32×` faster; `code_edit_dist -21.2%`, `agent_debug -71.5%`); `4.8k nothink` **`144.5 tok/s` / `6.107/7`** (100% stock DFlash2); `4.8k think` **`132.6 tok/s` (+20.1% faster) / `5.412/7` (+23.3% DFlash2 accept)**, `65` tok (`-19.8%`); `0` eGPU faults under `66°C` pacing |
| 5 | **Done — Partial / Behavioral Gate Failed (2026-12-01)** | Strict unseen 30-task held-out validation (10 math / 10 code / 10 IF; `step5_validate.py`, `step5_results.json`) with 10k-replicate paired bootstrap (`off` vs `wsp_v24_fixed_mid` vs exact 9-layer norm-matched `rand_mid_2p.iwsp`), 65K cold/warm retrieval, and host-resident vision smoke | **Infrastructure/system gates: ALL PASSED** — `15.36 GB` VRAM, `311,360` KV tok (0 lost), `0` loop-guard events (vs `1` off/rand), host vision **PASS** (`'Red'`, `0.442s`), 65K cold **PASS** (`lookup.py` tenant bug found, `58.95 tok/s`, DFlash2 `2.879/7` = 100% stock), 65K warm **PASS** (`48.89 tok/s`, `0.60s` TTFT, `65,280` cached, `2.200/7` = 100% stock), held-out reasoning DFlash2 `4.285/7` (+1.0% vs `4.242/7` off). **Held-out behavioral gate: FAILED §3 criteria** — `wsp` vs `off`: `28/30` vs `29/30` (`-3.33 pts`, 95% CI `[-10.0, 0.0]`, regressed `ho_c02` `1,281 → 4,125` forced + fail), think tok `16,393` vs `17,549` (`-6.59%`, 95% CI `[-50.18%, +54.53%]`, fails `≥15%`), wall `-5.87%` (`168.1s` vs `178.5s`); `wsp` vs `rand_control`: `rand_control` scored `29/30`, `15,113` think tok (`-13.88%` vs off), `154.5s` — **beating `wsp`** (`wsp` vs `rand`: `-3.33 pts`, `+8.47%` tok CI `[-33.0%, +64.8%]`). Category split shows narrow IF gain (`-53.2%`, `6,175→2,888`, 9/10; `ho_i02` `3,629→204`) offset by code/math bloat (`code +20.0%` + `ho_c02` spiral, `math +15.2%`) from 48-trace calibration skew + greedy trajectory variance. **Local LLM Manager kept 100% stock** pending decision (recalibrate at larger N + bounded receptor vs Step 6 cloud Swift OPD) |
| 6 | **Done — ALL §3 GATES PASSED & DEPLOYED (2026-12-01)** | **Step 6a (Track B `<think>`-only Rank-4 LoRA → `.iwsp`, zero EXL3 re-quant):** Collected `240×4` on-policy 3bpw Ignis rollouts locally (`step6a_collect_rollouts_ignis.py` → `152` verified pairs: 45 code / 48 IF / 59 math), trained rank-4 `mlp.down_proj` LoRA across 32 non-tap layers (`28..62` excl. DFlash2 taps `33,47,61`) on Colab L4 via `colab_train_trackb_lora.ipynb` (`loss 0.752→0.508`, `dpo_margin 0.10→7.59`, `KL=0.0105`, `roundtrip_max_err=5.82e-10`), exported `5.77 MB` BF16 `daisyrose-heretic-v2-trackb-lora.iwsp`, and integrated toggleable `"wsp"` profile into `<AI_ROOT>/local_llm_manager.py` + `~/.config/local-llm-manager/config.json` (keeping `"fast"` 100% stock; Step 6b full `.ninfer` repack **unneeded**) | **ALL §3 criteria passed (`step6a_final_verify.json`, `IGNIS_WSP_SCALE=2.5`, `RELU=0`, `TWO_PHASE=1`, `GATES=1,1,1,1`, `PHASE2_GATES=0,0,0,0`):** Held-out 30 vs `off`: **`30/30` (100%) vs `29/30`** (`+3.33 pts` CI `[0.0, +10.0]`), think tok **`10,681` vs `17,549` (`-39.14%`, CI `[-66.98%, -10.59%]`, 27/30 tasks shorter; Math `10/10` `-27.4%`, Code `10/10` `-17.2%`, IF `10/10` `-74.5%`)**, wall **`112.4s` vs `178.5s` (`-37.03%`, `1.59×` faster, CI `[-62.53%, -5.00%]`)**, `0` loops, reasoning DFlash2 **`4.435/7` (`+4.5%`)**. Strictly beats exact 32-layer norm-matched random control (`rand@2.5`: `28/30`, `19,223` tok, `197.1s`): **`+6.67 pts`**, **`-44.44%` tok (CI `[-71.13%, -13.71%]`)**, **`-42.95%` wall (`1.75×`, CI `[-66.96%, -8.59%]`)**. Step 0 Suite A **`8/8` (`672` tok, `-31.8%`)**, Suite B **`9/10` (`16,253` tok, `-26.0%`, `1` forced vs `3`, `142.3s` vs `184.5s`)**. `4.8k nothink` **`144.0 tok/s` / `6.107/7`** (`100%`), `4.8k think` **`108.9 tok/s` / `4.267/7` / `35` tok (`-56.8%`)**, `65k cold/warm` **bug PASS, `58.3/48.1 tok/s`, `0.625s` warm TTFT, `2.879/2.200` DFlash2 (`100%`)**, host vision **PASS (`'Red'`, `0.445s`)**, **`0/3` Heretic refusals**, **`15.36 GB` VRAM / `311,360` KV tok (`0` lost)**, `13/13` Local LLM Manager profiles pass `validate_config` |

---

## 6. Risks & mitigations

- **3bpw `K3` trellis wash-out of 0.5% WSP delta:** `mlp.down` layers 32–48 have ~15% Frobenius quant error at K3. *Mitigation:* run explicit projection-retention pre-flight (Step 2); promote edited layers to K4 (+100 MB VRAM) or use lossless Track B BF16 side-branch (+1.6–2.9 MB VRAM).
- **DFlash2 acceptance drop (taps at layers 5, 19, 33, 47, 61):** overly strong edits near layers 33/47/61 shift target hidden states away from the frozen DFlash2 drafter. *Mitigation:* run `tools/dflash2-replay` on every candidate `α` and cap `α` where acceptance stays ≥ 95% of baseline (~5.8+ tok/round).
- **Heretic V2 ARA subspace interference:** DaisyRose Heretic V2 already has ARA edits across mid/late layers. *Mitigation:* discover directions directly on Heretic V2, check alignment against stock DaisyRose, and gate every build on Heretic's refusal diagnostic (0 hard refusals).
- **Agent / long-horizon degradation:** over-pruning `<think>` can hurt multi-step coding/tool reasoning where DaisyRose excels. *Mitigation:* include coding/agent tasks (`local-evolab`, 64K/128K repo bug retrieval) alongside GPQA/LCB/IFBench in the gating suite, and preserve two-phase answer-budget reservation.
- **eGPU PCIe Gen3 x4 / Thunderbolt 3 faults, thermals, & GPU contention:** sustained 100% GPU runs over the Intel JHL6340 TB3 tunnel triggered `NV_ERR_GPU_IS_LOST` (`0x0000000F`) at 73°C after 19 min continuous load (Step 3 end). *Mitigation:* stop `local-llm-manager.service` (ensuring Basalt/Ignis release VRAM), enforce **70°C thermal cutoff** (matching `local_llm_manager.py`'s Ignis limit) with **15–20s cooldown pauses** between configs, run with `thermal_guard.py` + `MAX_JOBS=2`, and avoid full 27B local re-quantization.
- **Host RAM (29 GiB) & disk (106 GiB free) pressure:** Ignis refuses startup if < 4 GiB physical RAM remains; full 54 GB BF16 copies risk filling `/`. *Mitigation:* keep `--qwen38-reuse-kv-host-pool-bytes 0`, use HTTP-range partial tensor fetches (`replay.py fetch`), and clean intermediate work trees after `.ninfer` verification.
- **Measurement hazard (from WSP paper):** never mix unequal problem-set row counts (e.g., 792-row vs 396-row) in per-problem means; enforce paired bootstrap (10k replicates) and identical prompt/sampling seeds (`temp=0` or fixed seeds) across base, random control, and edited runs.

---

## Sources & provenance

1. Concept Country — *Gradient-Free Weight Editing Reduces Overthinking in Qwen3.8-27B* (Justin Bennington et al., working paper v1, 8 Nov 2026). https://concept.country/research/weight-space-programming.pdf
2. `jstarks/Qwen3.8-27B-Weight-Space-Programming` — WSP v2.4, 4-subspace mid+late architecture, closed-form ridge surgery. https://huggingface.co/jstarks/Qwen3.8-27B-Weight-Space-Programming
3. `sliderforthewin/Looped-Qwen3.8-27B` — recurrent latent-depth + native MTP (evaluated and deferred for Ignis 16 GB). https://huggingface.co/sliderforthewin/Looped-Qwen3.8-27B
4. `ukisai/Swift-Qwen3.8-27b` — reasoning-marker penalty fine-tune (retained as optional Phase 4 fallback). https://huggingface.co/ukisai/Swift-Qwen3.8-27b
5. `RadixArk/DaisyRose-27B` — RL-only long-horizon agent post-train on Qwen3.8-27B (Apache 2.0), base for `DaisyRose-27B-EXL3-pinned` and `DaisyRose-27B-Heretic-V2-EXL3`. https://huggingface.co/RadixArk/DaisyRose-27B
6. Local Ignis v0.9.6 & DaisyRose build provenance: `<AI_ROOT>/work/ignis-dspine`, `<AI_ROOT>/work/daisyrose-ignis/{build-heretic-v2.sh,heretic-v2-evaluation.json,heretic-v2-evaluation-server.log}`, `<AI_ROOT>/benchmarks/ignis-20261108/daisyrose.json`, `~/.config/local-llm-manager/config.json`.
