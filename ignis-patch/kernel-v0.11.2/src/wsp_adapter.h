#pragma once

#include <cuda_runtime.h>

#include <cstdint>

struct ignis_model;
struct WspAdapterLayer;

namespace ninfer {
struct Tensor;
}  // namespace ninfer

namespace ignis::wsp {

// Loads an optional BF16 low-rank WSP side-branch from IGNIS_WSP_ADAPTER.
// Unset / empty / "off" leaves every layer's rank = 0 (bit-identical stock).
// Throws std::runtime_error on invalid file, shape mismatch, or CUDA error.
void load_from_env(ignis_model &model);

// True when this layer has a loaded WSP adapter and WSP is not currently bypassed
// (e.g. Phase-2 all-zero bypass graph capture or Phase-2 runtime execution).
bool is_active(const ignis_model &model, const WspAdapterLayer &wsp);

// Side-stream overlap helpers (CUDA-graph capture and replay safe):
// fork_project_u records fork on `stream`, waits on `model.wsp_branch.stream`,
// launches the single-pass rank-4 U-projection on `model.wsp_branch.stream`,
// and records join so `tail.down` on `stream` overlaps with U-projection.
void fork_project_u(const ignis_model &model, const WspAdapterLayer &wsp,
                    const ninfer::Tensor &fused, cudaStream_t stream);

// Best-effort join if `tail.down` throws after fork_project_u (keeps capture state clean).
void join_quietly(const ignis_model &model, cudaStream_t stream) noexcept;

// Waits on `model.wsp_branch.join` from `stream`, then launches uint4-vectorized
// V-add in-place on `residual` on `stream`.
void join_and_add_v(const ignis_model &model, const WspAdapterLayer &wsp,
                    ninfer::Tensor &residual, uint32_t tokens, cudaStream_t stream);

// Sequential fallback on `stream` (used when tokens > wsp_proj_capacity or no side stream).
void apply(const ignis_model &model, const WspAdapterLayer &wsp, const ninfer::Tensor &fused,
           ninfer::Tensor &residual, cudaStream_t stream);

// Updates the device 4-float phase gate (and wsp_bypass flag when Phase-2 gates are all zero)
// when IGNIS_WSP_TWO_PHASE=1 and phase changes (in_reasoning=true -> Phase 1 inside <think>,
// false -> Phase 2 after </think>). No-op when adapter is disabled or phase is unchanged.
void sync_phase(ignis_model &model, bool in_reasoning);

}  // namespace ignis::wsp

extern "C" int32_t ignis_model_set_wsp_gates(struct ignis_model *model, const float gates[4]);
