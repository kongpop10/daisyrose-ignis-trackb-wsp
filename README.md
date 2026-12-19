---
license: apache-2.0
base_model: kelsey1337/DaisyRose-27B-Heretic-v2
library_name: ignis
tags:
  - daisyrose
  - ignis
  - lora
  - adapter
  - bf16
  - think-only
  - qwen3.8
pipeline_tag: text-generation
---

# DaisyRose `<think>`-Only Micro-LoRA for Ignis (16 GB VRAM)

**Cut wasted reasoning, keep the answer: a 5.8 MB adapter cuts DaisyRose reasoning tokens by 39% and latency by 1.59× on a 16 GB GPU, while leaving final answers stock.**

Internal codename: **Track B**. Public name above describes what it does. "Track B" meant only "second approach" in our lab notes — there is no separate public Track A to download.

## What it is, in 30 seconds

1. Stock DaisyRose spends many tokens inside `<think>`. Answer quality does not rise equally.
2. Static weight edits did not survive 3bpw quantisation, and a gradient-free version failed unseen tests.
3. This adapter is a tiny trained side-branch. It is active only inside `<think>`, and switches off at `</think>`.
4. Final answers, non-thinking mode, 256K context, DFlash2, and vision stay stock.

Proof below includes a norm-matched random control and an honest HumanEval result (159/164 vs 161/164 stock, difference not significant). Negative results are kept in `results/` — they explain why this design exists.

Plain-language glossary:

- **Micro-LoRA / side-branch** — small add-on weights beside frozen base weights. Base model files do not change.
- **WSP** — our name for the side-branch method (**W**eight-**S**pace **P**rogramming). Env vars start with `IGNIS_WSP_`.
- **`.iwsp`** — binary file format Ignis loads the adapter from.
- **Trellis 3bpw pack** — quantized Ignis model file (`.ninfer`, ~3 bits/weight) the adapter was trained against.

This repository contains the full research record, quantization-survival proof, CUDA kernel patches for Ignis v0.11.2 and v0.9.6, Colab training notebook, pre-trained **`5.77 MB` BF16 `.iwsp` adapter**, norm-matched random control, on-policy preference dataset, and raw benchmark JSONs.

---

## Download and use

Hugging Face: `Kongpop10/DaisyRose-27B-Heretic-v2-TrackB-ThinkLoRA-Ignis`
GitHub: `kongpop10/daisyrose-ignis-trackb-wsp`

You need three parts:

1. **Base model pack** — an Ignis Trellis 3bpw `.ninfer` pack of
   `kelsey1337/DaisyRose-27B-Heretic-v2`. Build recipe and manifests: [`pack/`](pack/).
   The 13.4 GB pack itself is not in this repo by default (see `pack/README.md`).
2. **Patched Ignis engine** — apply the patch for your Ignis version, see [`ignis-patch/`](ignis-patch/).
   Current: v0.11.2. Original: v0.9.6.
3. **Adapter** — `artifacts/daisyrose_heretic_v2_trackb_lora_ep2.iwsp` (5,767,832 bytes).

BF16 base weights: `kelsey1337/DaisyRose-27B-Heretic-v2` (GGUF: `kelsey1337/DaisyRose-27B-Heretic-v2-GGUF`).
Original base: `RadixArk/DaisyRose-27B`. Heretic decensoring: trial #91, KL 0.0715, 0/100 trimmed-keyword refusals.

### Serve with the adapter (Ignis, RTX 5060 Ti 16 GB reference)

```bash
export IGNIS_WSP_ADAPTER="$PWD/artifacts/daisyrose_heretic_v2_trackb_lora_ep2.iwsp"
export IGNIS_WSP_SCALE=2.5
export IGNIS_WSP_RELU=0
export IGNIS_WSP_TWO_PHASE=1
export IGNIS_WSP_GATES=1,1,1,1
export IGNIS_WSP_PHASE2_GATES=0,0,0,0

./ignis-server --model-artifact daisyrose-heretic-v2-trellis-3bpw.ninfer \
  --model-id daisyrose-heretic-v2-27b-ignis-16g \
  --server-bind 127.0.0.1:8080 --profile rtx50-16gb \
  --model-max-context 262144 --spec-backend dflash2 \
  --spec-draft-tokens 7 --spec-decode-lanes 2 --model-idle-unload 0 --download-enabled false
```

Phase 1 gates fire only inside `<think>`. Phase 2 gates are all zero, so final answers stay stock.
Unset `IGNIS_WSP_ADAPTER` for bit-identical stock behaviour. Full env table and `.iwsp` wire format: [`ignis-patch/README.md`](ignis-patch/README.md).

### Verify the download

```
46c550957b603f4e...  artifacts/daisyrose_heretic_v2_trackb_lora_ep2.iwsp
a6f36a4624ec78dd...  artifacts/rand_trackb_lora_ep2.iwsp   (norm-matched random control, for reproduction)
031469f7a040fbea...  artifacts/pairs.jsonl                (152 on-policy preference pairs)
```
Full SHA-256 values: [`SHA256SUMS`](SHA256SUMS). Run `sha256sum -c SHA256SUMS` after download.

### Limits

- Ignis + Trellis `.ninfer` pack required. Not a PEFT/transformers adapter; `.iwsp` loads only in patched Ignis.
- Geometry fixed: rank 4, hidden 5120, inter 17408, 32 layers (28..62 excluding DFlash2 taps 33, 47, 61 and layer 63).
- Base checkpoint is an abliterated (decensored) model. Do not feed untrusted input with live credentials or unsandboxed shell access.

### FAQ

- **Does it change final answers?** No by design. Phase-2 gates are zero, so post-`</think>` and non-thinking output use stock weights.
- **Is this a normal LoRA I can load in transformers/PEFT?** No. It is a rank-4 BF16 side-branch in a custom `.iwsp` format that only patched Ignis loads. Training starts from PEFT weights — see `scripts/peft_to_iwsp.py`.
- **Why not bake it into the model?** At 3bpw Trellis quantisation, subtle baked edits were erased (Step 2, `docs/FINDINGS.md`). A runtime side-branch survives quantisation and can be switched off.
- **What GPU is required?** Reference results: RTX 5060 Ti 16 GB (SM120a). Adapter adds 5.8 MB VRAM and loses 0 KV tokens.

### Report a failure (helps everyone)

Open a GitHub issue with: exact prompt, `<think>` tokens with adapter off and on, GPU + VRAM, Ignis version/commit, patch variant used (v0.11.2 / v0.9.6), and `IGNIS_WSP_*` values. Token counts matter more than impressions.

## Headline Results (`daisyrose_heretic_v2_trackb_lora_ep2.iwsp`, `scale=2.5`)

Evaluated on an **RTX 5060 Ti 16 GB (SM120a, TB3 PCIe Gen3 x4 eGPU)** running **Ignis v0.9.6** (`rtx50-16gb`, 256K `hq-e8-2b` KV pool, DFlash2 `draft_tokens=7`, `lanes=2`) over `DaisyRose-27B-Heretic-v2` packed at 3.00 bpw Trellis (`daisyrose-heretic-v2-trellis-3bpw.ninfer`). All held-out comparisons use **10,000-replicate paired bootstrap** on **30 strictly unseen tasks** (10 math / 10 code / 10 instruction-following).

| Metric | Baseline (`off`) | Norm-Matched Random Control (`rand@2.5`) | **Micro-LoRA (`ep2@2.5`)** | **Delta vs `off` (95% CI)** | **Delta vs `rand` (95% CI)** |
|---|---:|---:|---:|---:|---:|
| **Held-Out 30 Accuracy** | 29/30 (96.7%) | 28/30 (93.3%) | **30/30 (100.0%)** | **+3.33 pts** `[0.0, +10.0]` | **+6.67 pts** `[0.0, +16.67]` |
| **Held-Out 30 `<think>` Tokens** | 17,549 | 19,223 | **10,681** | **−39.14%** `[-66.98%, -10.59%]` | **−44.44%** `[-71.13%, -13.71%]` |
| **Held-Out 30 Wall Time** | 178.5 s | 197.1 s | **112.4 s** | **−37.03% (1.59×)** `[-62.53%, -5.00%]` | **−42.95% (1.75×)** `[-66.96%, -8.59%]` |
| **Held-Out DFlash2 Accept / Rnd** | 4.242 / 7 | 4.240 / 7 | **4.435 / 7** | **+4.5%** | **+4.6%** |
| **Loop-Guard Events** | 1 | 1 | **0** | **−1** | **−1** |
| **4.8K Non-Thinking Decode / DFlash2** | 145.4 tok/s · 6.11/7 | — | **144.0 tok/s · 6.107/7** | **−1.0% · 100% stock** | — |
| **4.8K Thinking Decode / `<think>` Tok** | 110.4 tok/s · 81 tok | — | **108.9 tok/s · 4.267/7 · 35 tok** | **−1.4% · −56.8% tok** | — |
| **65K Repo Cold / Warm Decode** | 59.7 / 49.2 tok/s | — | **58.3 / 48.1 tok/s** (`0.625s` warm TTFT) | **−2.3% · 100% DFlash2 (`2.879/2.200`)** | — |
| **65K Tenant-Bug Retrieval** | Pass | — | **Pass** | Zero regression | — |
| **Host-Resident Vision Smoke** | Pass | — | **Pass** (`'Red'`, `0.445s`) | Zero regression | — |
| **VRAM Allocated / KV Pool Capacity** | 15.36 GB · 311,360 tok | 15.36 GB · 311,360 tok | **15.36 GB · 311,360 tok** | **+5.8 MB adapter, 0 KV lost** | — |
| **Heretic V2 Non-Refusal Check** | 0/3 refusals | — | **0/3 refusals** | Zero regression | — |

**Per-category breakdown on the 30 unseen held-out tasks (`ep2@2.5` vs `off`, shorter on 27/30 individual tasks):**
- **Math (10 tasks):** **10/10** · `3,082 → 2,238` `<think>` tokens (**−27.4%**, 10/10 shorter)
- **Code (10 tasks):** **10/10** · `8,292 → 6,868` `<think>` tokens (**−17.2%**, 0 regressions)
- **Instruction Following (10 tasks):** **10/10** (fixed `ho_i07` failure) · `6,175 → 1,575` `<think>` tokens (**−74.5%**)

### Public Coding Benchmark: Full HumanEval (N=164, Execution-Graded)

Paired evaluation on the complete 164-problem HumanEval suite (`temp=0`, `max_tokens=4096`, `enable_thinking=True`, `164/164` canonical solutions verified, `0` truncations, `0` eGPU faults) comparing stock Ignis (`fast`) vs Track B LoRA (`wsp`, `ep2@2.5`), using 10,000-replicate paired bootstrap and exact McNemar test ([`results/humaneval_paired_summary.json`](results/humaneval_paired_summary.json)):

| Metric | Original (`fast`) | Track B LoRA (`wsp`) | Paired Delta (95% CI) |
|---|---:|---:|---:|
| **Pass@1** | **161/164 (98.17%)** | **159/164 (96.95%)** | **−1.22 pts** `[-3.66, +1.22]` (`McNemar p = 0.625`) |
| **Completion Tokens** | 144,057 (`mean 878.4`, `p50 561.5`, `p95 2,333.4`) | 109,333 (`mean 666.7`, `p50 434.0`, `p95 2,184.9`) | **−24.10%** `[-30.93%, -17.09%]` |
| **`<think>` Characters** | baseline | — | **−28.74%** `[-36.71%, -20.46%]` |
| **Total Wall Time** | 1,664.0 s (`86.6 tok/s`) | 1,298.8 s (`84.2 tok/s`) | **−21.95% (`1.28×` faster)** `[-29.38%, -14.35%]` |
| **Shorter / Truncated** | — / `0` | **125/164 (76.2%)** / `0` | — |

Discordant split (`McNemar p = 0.625`): `158` both pass, `2` both fail (`HumanEval/47`, `HumanEval/145`), `1` `wsp`-only win (`HumanEval/32`), `3` `fast`-only wins (`HumanEval/86`, `HumanEval/116`, `HumanEval/132`; none truncated or under-thought).

---

## Architecture: Ignis Track B `<think>`-Only BF16 Side-Branch

Re-quantizing subtle weight edits into 3bpw Trellis weights fails: in **Step 2**, real ExLlamaV3 quantization showed `K3` erases **82%** of a 0.5% WSP v2.4 delta (`proj_ret = 0.183`), and even `K4` induces **25.4×** trellis-flip collateral.

Instead, **Track B** adds a tiny CUDA-graph-captured BF16 rank-4 side-branch (`residual += scale · V(Uᵀ · fused)`) directly after `mlp.down` inside Ignis's Trellis body across **32 mid/late layers (`28..62`, strictly skipping DFlash2 feature taps `[5, 19, 33, 47, 61]` and layer 63)**, dynamically zeroed the exact step `</think>` closes via Ignis's existing `reasoning_close_id` tracker:

```mermaid
flowchart LR
    A["SwiGLU output fused (inter=17408)"] --> B["Trellis 3bpw mlp.down (frozen base)"]
    A --> C["Track B BF16 LoRA: U(4x17408) -> V(4x5120)"]
    D["Ignis reasoning_close_id"] -->|"inside think block (Phase 1)"| E["gates = 1,1,1,1 (scale=2.5)"]
    D -->|"after close or nothink (Phase 2)"| F["gates = 0,0,0,0 (kernel early-exit)"]
    E --> C
    F --> C
    B --> G["Residual Add (hidden=5120)"]
    C --> G
```

**Why this beats both gradient-free WSP and full model fine-tuning + re-quantization:**
1. **Zero quantization loss & zero 5-hour re-quant:** exports PEFT `lora_A`/`lora_B` directly to a **`5.77 MB` `.iwsp` file** (`max_err = 5.82e-10` vs PyTorch BF16 forward).
2. **100% stock outside `<think>`:** `PHASE2_GATES=0,0,0,0` guarantees bit-identical non-thinking decode (`6.107/7` DFlash2), final answer formatting, 65K retrieval, host vision, and Heretic V2 behavior.
3. **Zero Rust edits to Ignis:** hooks cleanly into `kernel/src/step.cu` and `kernel/src/trellis_body.cu` (`+49/-1` lines across 5 files + `wsp_adapter.{h,cu}`), CUDA-graph captured (`ready: 2`), `0` KV tokens lost.
4. **On-policy 3bpw alignment:** trained on **152 verified on-policy preference pairs** generated directly by local 3bpw Ignis (`45` unit-tested MBPP code + `48` verifiable IF + `59` GSM8K math) using `<think>`-only DPO + chosen-NLL anchor (`KL = 0.0105 nats/tok`) on a single Colab L4 (`22 GiB`) in ~15 minutes.

---

## Experimental Progression (Steps 0 → 6a)

Full raw numbers live in [`results/`](results/) and deep analysis in [`docs/FINDINGS.md`](docs/FINDINGS.md).

| Step | Method | Key Finding / Verdict |
|---|---|---|
| **0** | Ignis baseline + `thinking_budget` sweep | Heretic V2 uses **+53%** more `<think>` tokens than stock DaisyRose (`21,974` vs `14,356` on Suite B). Hard `thinking_budget` caps break coding accuracy (`9/10 → 8/10`). |
| **1** | Gradient-free WSP v1 & v2.4 discovery (48 traces) | Extracted 4-subspace Woodbury ridge receptors (`val_r` up to `0.98`) + ARA-orthogonalized directions (`V_orth`) across 14 non-tap layers. |
| **2** | 3bpw ExLlamaV3 `K3`/`K4` survival pre-flight | **`TRACK_B_REQUIRED`**: `K3` erases 82% of 0.5% v2.4 delta (`proj_ret=0.183`); `K4` causes 25.4× trellis-flip collateral. Static weight baking rejected. |
| **3** | Track B BF16 CUDA side-branch in Ignis | Bit-identical when gated off; `0` KV tokens lost; `<1%` ITL overhead; CUDA-graph safe. Diagnosed `U_v24` sign inversion on long traces. |
| **4** | ReLU receptor + dynamic `</think>` two-phase gate | Sign-fixed `wsp_v24_fixed_mid` hit **−33.2%** Suite B tokens (`0` forced closes, `1.32×` faster) and **+23.3%** DFlash2 accept on `4.8k think`. |
| **5** | Strict unseen 30-task held-out + random control | **Honest negative result on 48-trace linear WSP:** `wsp_v24_fixed_mid` dropped to `28/30` (`ho_c02` code spiral) and `-6.59%` tokens — **beaten by random control** (`29/30`, `-13.88%`). Held deployment. |
| **6a** | **Colab `<think>`-only Rank-4 LoRA → `.iwsp`** | **ALL §3 GATES PASSED:** 152 on-policy 3bpw pairs → 32-layer rank-4 LoRA (`KL=0.0105`). At `scale=2.5`: **`30/30`**, **`−39.14%` `<think>` tok**, **`1.59×` faster**, strictly beats `rand@2.5` (`−44.44%` tok, `1.75×`, `+6.67 pts`), 100% stock 65K/vision/DFlash2. |
| **6b** | **HumanEval (`N=164`) public paired A/B** | **`159/164 (96.95%)`** vs `161/164 (98.17%)` (`McNemar p=0.625`), **`−24.10%` completion tokens** (`−28.74%` `<think>` chars), **`1.28×` faster**, shorter on `125/164`, `0` truncations. |

---

## Quickstart

### 1. Build Ignis v0.9.6 with Track B WSP Support

Apply the patch against Ignis v0.9.6 (base commit `ad81d52`) — see [`ignis-patch/README.md`](ignis-patch/README.md) for full CUDA 13.x + Playground UI build steps:

```bash
cd /path/to/ignis
git apply /path/to/daisyrose-ignis-trackb-wsp/ignis-patch/ignis-v0.9.6-trackb-wsp.patch
cp /path/to/daisyrose-ignis-trackb-wsp/ignis-patch/kernel/src/wsp_adapter.{h,cu} kernel/src/

# Build Playground frontend + CUDA SM120a release binary
npm --prefix web ci && npm --prefix web run build
export CUDA_HOME=/path/to/cuda-13.3
export IGNIS_CUDA_ARCHITECTURES="120a"
cargo build --release --target x86_64-unknown-linux-gnu -p ignis-server --features cuda
```

### 2. Serve DaisyRose-27B-Heretic-V2 with the Pre-Trained Track B LoRA

```bash
IGNIS_WSP_ADAPTER=./artifacts/daisyrose_heretic_v2_trackb_lora_ep2.iwsp \
IGNIS_WSP_SCALE=2.5 \
IGNIS_WSP_RELU=0 \
IGNIS_WSP_TWO_PHASE=1 \
IGNIS_WSP_GATES=1,1,1,1 \
IGNIS_WSP_PHASE2_GATES=0,0,0,0 \
./ignis-server \
  --model-artifact /path/to/daisyrose-heretic-v2-trellis-3bpw.ninfer \
  --model-id daisyrose-heretic-v2-27b-ignis-16g \
  --server-bind 127.0.0.1:8080 \
  --profile rtx50-16gb \
  --model-max-context 262144 \
  --spec-backend dflash2 --spec-draft-tokens 7 --spec-decode-lanes 2 \
  --qwen38-reuse-kv-host-pool-bytes 0
```

Unset `IGNIS_WSP_ADAPTER` (or set `IGNIS_WSP_ADAPTER=off`) at any time to revert to 100% bit-identical stock inference.

### 3. Train Your Own Track B `.iwsp` Adapter on Colab (L4 or A100)

1. Open [`notebooks/colab_train_trackb_lora.ipynb`](notebooks/colab_train_trackb_lora.ipynb) on Google Colab (**L4 24 GB** uses 4-bit NF4 + `flash-linear-attention` + chunked cross-entropy; **A100 80 GB** uses native BF16).
2. Upload [`artifacts/pairs.jsonl`](artifacts/pairs.jsonl) (`324 KB`, 152 verified on-policy pairs) to `MyDrive/daisyrose-trackb-lora/pairs.jsonl` to skip Stage 1 rollout generation, or run Cells 4–6 to generate fresh pairs.
3. Run Cells 1–3 → 7–9 to train and directly export `.iwsp` + norm-matched random control (or convert any local PEFT checkpoint via `python scripts/peft_to_iwsp.py --peft-dir ... --out ... --rand-out ...`).

---

## Repository Structure

```text
├── README.md                                        # Overview, headline results, architecture, quickstart
├── LICENSE                                          # Apache-2.0
├── docs/
│   ├── FINDINGS.md                                  # Detailed technical analysis & full 30-task table
│   └── METHODOLOGY_AND_TARGET.md                    # Pre-registered success criteria, hardware budget, plan
├── ignis-patch/
│   ├── README.md                                    # Patch, build, .iwsp binary spec, env-var reference
│   ├── ignis-v0.9.6-trackb-wsp.patch                # Unified git diff on Ignis v0.9.6 (ad81d52)
│   └── kernel/src/wsp_adapter.{h,cu}                # Track B BF16 CUDA kernels & phase sync
├── notebooks/
│   └── colab_train_trackb_lora.ipynb                # Self-contained Colab L4/A100 trainer + .iwsp exporter
├── scripts/
│   ├── README.md                                    # Harness notes & CLI overrides
│   ├── step0_baseline.py                            # Step 0 baseline & thinking_budget sweep
│   ├── step1a_collect_traces.py                     # Step 1a trace collection
│   ├── step1b_discover_wsp.py                       # Step 1b WSP v1/v2.4 Woodbury ridge + ARA orthogonalization
│   ├── step2_quant_survival.py                      # Step 2 ExLlamaV3 K3/K4 quantization survival test
│   ├── export_iwsp.py                               # Safetensors -> .iwsp exporter (WSP v1/v2.4)
│   ├── step3_verify_wsp.py                          # Step 3 hardware/CUDA-graph/bit-identity verifier
│   ├── step4_two_phase_eval.py                      # Step 4 ReLU & two-phase ablation sweep
│   ├── step5_validate.py                            # Step 5 unseen 30-task paired bootstrap + 65K + vision gate
│   ├── step6a_collect_rollouts_ignis.py             # Step 6a fast local Ignis on-policy rollout collector
│   ├── eval_humaneval.py                            # Step 6b paired HumanEval (N=164) runner + McNemar/bootstrap
│   └── peft_to_iwsp.py                              # Standalone PEFT LoRA -> .iwsp + random control converter
├── artifacts/
│   ├── daisyrose_heretic_v2_trackb_lora_ep2.iwsp    # Champion 5.77 MB BF16 adapter (32 layers, rank 4)
│   ├── rand_trackb_lora_ep2.iwsp                    # Exact 5.77 MB norm-matched random control
│   ├── training_report_trackb_lora.json             # Training curves & BF16 round-trip verification
│   ├── pairs.jsonl                                  # 152 verified on-policy preference pairs (324 KB)
│   └── pairs_summary.json                           # Per-domain pair summary
└── results/
    ├── step0_results.json                           # Locked Ignis baselines
    ├── step1_report.json                            # WSP CV & ARA cosine audit
    ├── step2_survival_report.json                   # K3/K4 quantization survival evidence
    ├── step3_results.json                           # Track B hardware & ITL verification
    ├── step4_results.json                           # Two-phase & ReLU ablation results
    ├── step5_wsp_v24_heldout30.json                 # Step 5 negative result (48-trace linear WSP)
    ├── step5_lora_ep2_s10_heldout30.json            # Step 6a ep2 @ scale=1.0
    ├── step5_lora_ep2_s25_heldout30.json            # Step 6a ep2 @ scale=2.5
    ├── step6a_final_verify.json                     # Final closure: bootstrap + rand@2.5 + 65K + vision + suites
    ├── humaneval_paired_summary.json                # Step 6b HumanEval (N=164) paired summary & CIs
    ├── humaneval_fast.jsonl                         # Step 6b raw per-task baseline (fast) results
    └── humaneval_wsp.jsonl                          # Step 6b raw per-task Track B LoRA (wsp) results
```

---

## Provenance & Acknowledgements

- **Base model:** `RadixArk/DaisyRose-27B` (Apache-2.0) and decensored variant `kelsey1337/DaisyRose-27B-Heretic-v2`.
- **Inference engine:** Ignis v0.9.6 (Apache-2.0, Blackwell SM120a Trellis 3bpw + DFlash2 speculative decoding).
- **Prior work that motivated Steps 1–4:** Concept Country (*Gradient-Free Weight Editing Reduces Overthinking in Qwen3.8-27B*, WSP v1), `jstarks/Qwen3.8-27B-Weight-Space-Programming` (WSP v2.4), and `ukisai/Swift-Qwen3.8-27b` (reasoning hesitation-marker regularization).
