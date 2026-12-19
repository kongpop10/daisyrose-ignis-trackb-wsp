# Ignis v0.9.6 Track B WSP / `<think>`-Only BF16 LoRA Patch

Minimal C++/CUDA patch against **Ignis v0.11.2** (`88cf671`, recommended) and **v0.9.6** (`ad81d52`) adding a CUDA-graph-compatible, dynamically phase-gated BF16 low-rank (`rank <= 4`) side-branch on Trellis `mlp.down` layers with **zero Rust changes**.

## Two variants

| Ignis base | Patch | Sources |
|---|---|---|
| **v0.11.2** (`88cf671`) — current | `ignis-v0.11.2-trackb-wsp.patch` | `kernel-v0.11.2/src/wsp_adapter.{h,cu}` |
| v0.9.6 (`ad81d52`) — original | `ignis-v0.9.6-trackb-wsp.patch` | `kernel/src/wsp_adapter.{h,cu}` |

### v0.11.2 variant

`+159 / -4` lines across 5 files, plus 2 new files (653 lines).
Extra file vs v0.9.6: `decode_graph.cu` wires the adapter into the captured decode graph.
The v0.9.6 `kernel/build.sh` change is not needed. Env vars and `.iwsp` format below are identical.

```bash
cd /path/to/ignis && git checkout 88cf671
git apply /path/to/daisyrose-ignis-trackb-wsp/ignis-patch/ignis-v0.11.2-trackb-wsp.patch
cp /path/to/daisyrose-ignis-trackb-wsp/ignis-patch/kernel-v0.11.2/src/wsp_adapter.{h,cu} kernel/src/
cargo build --release --target x86_64-unknown-linux-gnu -p ignis-server --features cuda
```

## v0.9.6 Diff Summary

- **Modified (5 files, `+49 / -1` lines):**
  - `kernel/src/model_internal.h` — adds `WspAdapter` state struct to `ignis_model`
  - `kernel/src/model.cu` — loads adapter from `IGNIS_WSP_ADAPTER` at model init and frees on destroy
  - `kernel/src/trellis_body.cu` — calls `ignis::wsp::apply(...)` right after `linear(model, tail.down, ...)`
  - `kernel/src/step.cu` — calls `ignis::wsp::sync_phase(*model, sampling->reasoning_close_id >= 0)` before prefill/decode/verify steps
  - `kernel/build.sh` — builds only `ignis_kernel ignis_vendor` targets when `--test` is omitted
- **Added (2 files):**
  - `kernel/src/wsp_adapter.h` — host/device API (`load_from_env`, `destroy`, `sync_phase`, `apply`, `ignis_model_set_wsp_gates`)
  - `kernel/src/wsp_adapter.cu` — vectorized `uint4` (8-BF16) dot-product projection + rank-4 residual add CUDA kernels

## Apply & Build (Linux x86_64 + Blackwell SM120a)

```bash
cd /path/to/ignis
git checkout ad81d52
git apply /path/to/daisyrose-ignis-trackb-wsp/ignis-patch/ignis-v0.9.6-trackb-wsp.patch
cp /path/to/daisyrose-ignis-trackb-wsp/ignis-patch/kernel/src/wsp_adapter.{h,cu} kernel/src/

# 1. Build embedded Playground web frontend (required for /ui/)
npm --prefix web ci
npm --prefix web run build

# 2. Build CUDA SM120a release binary (requires CUDA 13.x nvcc/ptxas for SM120a NVFP4 kernels)
export CUDA_HOME=/path/to/cuda-13.3
export PATH="$CUDA_HOME/bin:$PATH"
export IGNIS_CUDA_ARCHITECTURES="120a"
export IGNIS_KERNEL_BUILD_JOBS=4
cargo build --release --target x86_64-unknown-linux-gnu -p ignis-server --features cuda
```

> **Note:** Always pass `--features cuda`. Building without `--features cuda` compiles the CPU-only `MockCompute` stub (`max_model_len=8192`).

## Runtime Environment Variables

| Variable | Default | Description |
|---|---|---|
| `IGNIS_WSP_ADAPTER` | unset (`off`) | Path to `.iwsp` binary file. Unset or `off` = zero overhead, bit-identical stock model. |
| `IGNIS_WSP_SCALE` | `1.0` | Global scalar multiplier applied to all layer scales at load time (`2.5` for champion LoRA). |
| `IGNIS_WSP_RELU` | `0` | `0` = exact linear LoRA `V(Uᵀ·x)`; `1` = ReLU-gated receptor `V(relu(Uᵀ·x))`. |
| `IGNIS_WSP_TWO_PHASE` | `0` | `1` = dynamically switch gates at `</think>` via Ignis's `reasoning_close_id`. |
| `IGNIS_WSP_GATES` | `1,1,1,0` (two-phase) / `1,1,1,1` | 4 comma-separated Phase-1 (`<think>`) rank gates (`1,1,1,1` for rank-4 LoRA). |
| `IGNIS_WSP_PHASE2_GATES` | `0,0,0,1` | 4 comma-separated Phase-2 (post-`</think>` & non-thinking) gates (`0,0,0,0` for 100% stock answers). |
| `IGNIS_WSP_LOG` | `0` | `1` = log every dynamic phase switch to stdout. |

## `.iwsp` Binary Wire Format (`IWSP0001`)

Little-endian, tightly packed, verified on load by `wsp_adapter.cu`:

1. **Header (24 bytes):**
   - `magic[8]`: `"IWSP0001"`
   - `uint32 num_layers` (`1..64`)
   - `uint32 hidden` (`5120`)
   - `uint32 inter` (`17408`)
   - `uint32 rank` (`1..4`)
2. **Per-layer entry (`num_layers` records):**
   - `uint32 layer_idx` (`0..63`)
   - `float32 scales[4]` (per-rank scale; padded with `0.0f` for unused ranks; e.g. `lora_alpha / r`)
   - `bf16 U[rank, inter]` (`rank * 17408 * 2` bytes; equals PEFT `lora_A.weight`)
   - `bf16 V[rank, hidden]` (`rank * 5120 * 2` bytes; equals PEFT `lora_B.weight.T`)

Total file size for 32 layers × rank 4 = `24 + 32 × (20 + 4 × 22528 × 2) = 5,767,832` bytes (`5.77 MB`).
