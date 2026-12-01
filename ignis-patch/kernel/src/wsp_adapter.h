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

// Applies residual += sum_{r=0..rank-1} (scale[r] * d_gates[r] * phi(U[r] . fused)) * V[r]
// in-place on `residual` ([hidden, T] BF16) from `fused` ([inter, T] BF16), where phi is
// identity (default) or ReLU (when IGNIS_WSP_RELU=1).
// CUDA-graph capture and replay safe (fixed device pointers, zero host sync).
void apply(const ignis_model &model, const WspAdapterLayer &wsp, const ninfer::Tensor &fused,
           ninfer::Tensor &residual, cudaStream_t stream);

// Updates the device 4-float phase gate when IGNIS_WSP_TWO_PHASE=1 and phase changes
// (in_reasoning=true -> Phase 1 inside <think>, false -> Phase 2 after </think>).
// No-op when adapter is disabled or phase is unchanged (zero per-step PCIe traffic).
void sync_phase(ignis_model &model, bool in_reasoning);

}  // namespace ignis::wsp

extern "C" int32_t ignis_model_set_wsp_gates(struct ignis_model *model, const float gates[4]);
