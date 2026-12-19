// ignis kernel leaf - Track B exact BF16 low-rank WSP side-branch for trellis mlp.down
// Applies ΔW = sum_r (scale[r] * gate[r]) * V[r] U[r]^T in BF16/FP32 without trellis
// quantization loss, zero overhead when disabled (rank == 0) or in Phase-2 bypass graph.
//
// Phase 1 optimizations:
//  - Single-pass rank-4 wsp_project_u_kernel (reads `fused` once per token, 4x less traffic).
//  - uint4 (128-bit, 8-BF16) vectorized wsp_add_v_vec_kernel.
//  - Side-stream overlap of wsp_project_u with `tail.down` via SideBranch (CUDA graph safe).
//  - Dual CUDA graphs (Phase-1 WSP-on, Phase-2 all-zero WSP-off bypass for 0% Phase-2 overhead).

#include "wsp_adapter.h"

#include "model_internal.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ignis::wsp {
namespace {

constexpr char kMagic[8] = {'I', 'W', 'S', 'P', '0', '0', '0', '1'};
constexpr uint32_t kMaxRank = 4;
constexpr uint32_t kDefaultProjCap = 8192;

struct IwspHeader {
  char magic[8];
  uint32_t num_layers;
  uint32_t hidden;
  uint32_t inter;
  uint32_t rank;
};

static_assert(sizeof(IwspHeader) == 24, "IwspHeader must be tightly packed 24 bytes");

__device__ __forceinline__ float warp_reduce_sum(float v) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float dot_u_vec(const uint4 &uv, float2 ff0, float2 ff1, float2 ff2, float2 ff3) {
  const __nv_bfloat162 *u2 = reinterpret_cast<const __nv_bfloat162 *>(&uv);
  const float2 uu0 = __bfloat1622float2(u2[0]);
  const float2 uu1 = __bfloat1622float2(u2[1]);
  const float2 uu2 = __bfloat1622float2(u2[2]);
  const float2 uu3 = __bfloat1622float2(u2[3]);
  float s = ff0.x * uu0.x + ff0.y * uu0.y;
  s += ff1.x * uu1.x + ff1.y * uu1.y;
  s += ff2.x * uu2.x + ff2.y * uu2.y;
  s += ff3.x * uu3.x + ff3.y * uu3.y;
  return s;
}

// Single-pass rank-4 projection: reads `fused[t]` once per token and computes all active
// rank dot products against U[0..rank-1] in registers.
// Grid: (tokens, 1, 1), Block: 256 threads (8 warps).
// fused: [inter, tokens] BF16 (token t at t * inter + k).
// U:     [rank, inter]   BF16 (subspace r at r * inter + k).
// proj:  [tokens, 4]     FP32 (written at t * 4 + r).
__global__ void wsp_project_u_kernel(const __nv_bfloat16 *__restrict__ fused,
                                     const __nv_bfloat16 *__restrict__ U,
                                     const float *__restrict__ d_gates,
                                     float s0, float s1, float s2, float s3,
                                     int relu_mode,
                                     float *__restrict__ proj,
                                     uint32_t inter, uint32_t rank, uint32_t tokens) {
  const uint32_t t = blockIdx.x;
  if (t >= tokens) {
    return;
  }

  const float scales[4] = {s0, s1, s2, s3};
  float eff[4];
  #pragma unroll
  for (uint32_t r = 0; r < kMaxRank; ++r) {
    eff[r] = (r < rank) ? (scales[r] * d_gates[r]) : 0.0f;
  }

  if (eff[0] == 0.0f && eff[1] == 0.0f && eff[2] == 0.0f && eff[3] == 0.0f) {
    if (threadIdx.x < kMaxRank) {
      proj[static_cast<size_t>(t) * kMaxRank + threadIdx.x] = 0.0f;
    }
    return;
  }

  const __nv_bfloat16 *f_row = fused + static_cast<size_t>(t) * inter;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  // Vectorized 8-BF16 (128-bit) single-pass load when inter is divisible by 8 (17408 % 8 == 0).
  if ((inter & 7u) == 0u) {
    const uint32_t vec_n = inter >> 3;
    const auto *f_vec = reinterpret_cast<const uint4 *>(f_row);
    const auto *u0_vec = reinterpret_cast<const uint4 *>(U);
    const auto *u1_vec = reinterpret_cast<const uint4 *>(U + static_cast<size_t>(inter));
    const auto *u2_vec = reinterpret_cast<const uint4 *>(U + static_cast<size_t>(2) * inter);
    const auto *u3_vec = reinterpret_cast<const uint4 *>(U + static_cast<size_t>(3) * inter);
    for (uint32_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
      const uint4 fv = f_vec[i];
      const __nv_bfloat162 *f2 = reinterpret_cast<const __nv_bfloat162 *>(&fv);
      const float2 ff0 = __bfloat1622float2(f2[0]);
      const float2 ff1 = __bfloat1622float2(f2[1]);
      const float2 ff2 = __bfloat1622float2(f2[2]);
      const float2 ff3 = __bfloat1622float2(f2[3]);
      if (eff[0] != 0.0f) acc0 += dot_u_vec(u0_vec[i], ff0, ff1, ff2, ff3);
      if (eff[1] != 0.0f) acc1 += dot_u_vec(u1_vec[i], ff0, ff1, ff2, ff3);
      if (eff[2] != 0.0f) acc2 += dot_u_vec(u2_vec[i], ff0, ff1, ff2, ff3);
      if (eff[3] != 0.0f) acc3 += dot_u_vec(u3_vec[i], ff0, ff1, ff2, ff3);
    }
  } else {
    for (uint32_t k = threadIdx.x; k < inter; k += blockDim.x) {
      const float fv = __bfloat162float(f_row[k]);
      if (eff[0] != 0.0f) acc0 += fv * __bfloat162float(U[k]);
      if (eff[1] != 0.0f) acc1 += fv * __bfloat162float(U[static_cast<size_t>(inter) + k]);
      if (eff[2] != 0.0f) acc2 += fv * __bfloat162float(U[static_cast<size_t>(2) * inter + k]);
      if (eff[3] != 0.0f) acc3 += fv * __bfloat162float(U[static_cast<size_t>(3) * inter + k]);
    }
  }

  // Block reduction (256 threads = 8 warps) for all 4 ranks in one barrier.
  __shared__ float smem[kMaxRank][8];
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  acc0 = warp_reduce_sum(acc0);
  acc1 = warp_reduce_sum(acc1);
  acc2 = warp_reduce_sum(acc2);
  acc3 = warp_reduce_sum(acc3);
  if (lane == 0) {
    smem[0][warp] = acc0;
    smem[1][warp] = acc1;
    smem[2][warp] = acc2;
    smem[3][warp] = acc3;
  }
  __syncthreads();

  // Warp 0 reduces all 4 ranks in parallel (4 sub-warps of 8 lanes each).
  if (warp == 0) {
    const uint32_t r = lane >> 3;
    const uint32_t w = lane & 7u;
    float v = smem[r][w];
    v += __shfl_down_sync(0xffffffffu, v, 4, 8);
    v += __shfl_down_sync(0xffffffffu, v, 2, 8);
    v += __shfl_down_sync(0xffffffffu, v, 1, 8);
    if (w == 0) {
      if (eff[r] == 0.0f) {
        proj[static_cast<size_t>(t) * kMaxRank + r] = 0.0f;
      } else {
        if (relu_mode && v < 0.0f) {
          v = 0.0f;
        }
        proj[static_cast<size_t>(t) * kMaxRank + r] = v * eff[r];
      }
    }
  }
}

__device__ __forceinline__ void accum_v_vec(float p, const uint4 &vv,
                                            float2 &d0, float2 &d1, float2 &d2, float2 &d3) {
  const __nv_bfloat162 *v2 = reinterpret_cast<const __nv_bfloat162 *>(&vv);
  const float2 vf0 = __bfloat1622float2(v2[0]);
  const float2 vf1 = __bfloat1622float2(v2[1]);
  const float2 vf2 = __bfloat1622float2(v2[2]);
  const float2 vf3 = __bfloat1622float2(v2[3]);
  d0.x += p * vf0.x; d0.y += p * vf0.y;
  d1.x += p * vf1.x; d1.y += p * vf1.y;
  d2.x += p * vf2.x; d2.y += p * vf2.y;
  d3.x += p * vf3.x; d3.y += p * vf3.y;
}

// Vectorized 128-bit (uint4 = 8 BF16) V-add kernel.
// Grid: (ceil((hidden/8) / 128), tokens), Block: 128 threads.
__global__ void wsp_add_v_vec_kernel(const float *__restrict__ proj,
                                     const __nv_bfloat16 *__restrict__ V,
                                     __nv_bfloat16 *__restrict__ residual,
                                     uint32_t hidden, uint32_t rank, uint32_t tokens) {
  const uint32_t vec_n = hidden >> 3;
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t t = blockIdx.y;
  if (idx >= vec_n || t >= tokens) {
    return;
  }

  const float *p = proj + static_cast<size_t>(t) * kMaxRank;
  const float p0 = (rank > 0) ? p[0] : 0.0f;
  const float p1 = (rank > 1) ? p[1] : 0.0f;
  const float p2 = (rank > 2) ? p[2] : 0.0f;
  const float p3 = (rank > 3) ? p[3] : 0.0f;
  if (p0 == 0.0f && p1 == 0.0f && p2 == 0.0f && p3 == 0.0f) {
    return;
  }

  float2 d0{0.0f, 0.0f};
  float2 d1{0.0f, 0.0f};
  float2 d2{0.0f, 0.0f};
  float2 d3{0.0f, 0.0f};
  if (p0 != 0.0f) {
    const auto *v0 = reinterpret_cast<const uint4 *>(V);
    accum_v_vec(p0, v0[idx], d0, d1, d2, d3);
  }
  if (p1 != 0.0f) {
    const auto *v1 = reinterpret_cast<const uint4 *>(V + static_cast<size_t>(hidden));
    accum_v_vec(p1, v1[idx], d0, d1, d2, d3);
  }
  if (p2 != 0.0f) {
    const auto *v2 = reinterpret_cast<const uint4 *>(V + static_cast<size_t>(2) * hidden);
    accum_v_vec(p2, v2[idx], d0, d1, d2, d3);
  }
  if (p3 != 0.0f) {
    const auto *v3 = reinterpret_cast<const uint4 *>(V + static_cast<size_t>(3) * hidden);
    accum_v_vec(p3, v3[idx], d0, d1, d2, d3);
  }

  auto *resid_vec = reinterpret_cast<uint4 *>(residual + static_cast<size_t>(t) * hidden);
  uint4 rv = resid_vec[idx];
  __nv_bfloat162 *r2 = reinterpret_cast<__nv_bfloat162 *>(&rv);
  const float2 rf0 = __bfloat1622float2(r2[0]);
  const float2 rf1 = __bfloat1622float2(r2[1]);
  const float2 rf2 = __bfloat1622float2(r2[2]);
  const float2 rf3 = __bfloat1622float2(r2[3]);
  r2[0] = __floats2bfloat162_rn(rf0.x + d0.x, rf0.y + d0.y);
  r2[1] = __floats2bfloat162_rn(rf1.x + d1.x, rf1.y + d1.y);
  r2[2] = __floats2bfloat162_rn(rf2.x + d2.x, rf2.y + d2.y);
  r2[3] = __floats2bfloat162_rn(rf3.x + d3.x, rf3.y + d3.y);
  resid_vec[idx] = rv;
}

// Scalar fallback when hidden is not divisible by 8 or unaligned.
__global__ void wsp_add_v_scalar_kernel(const float *__restrict__ proj,
                                        const __nv_bfloat16 *__restrict__ V,
                                        __nv_bfloat16 *__restrict__ residual,
                                        uint32_t hidden, uint32_t rank, uint32_t tokens) {
  const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t t = blockIdx.y;
  if (j >= hidden || t >= tokens) {
    return;
  }
  const float *p = proj + static_cast<size_t>(t) * kMaxRank;
  float delta = 0.0f;
  #pragma unroll
  for (uint32_t r = 0; r < kMaxRank; ++r) {
    if (r < rank && p[r] != 0.0f) {
      delta += p[r] * __bfloat162float(V[static_cast<size_t>(r) * hidden + j]);
    }
  }
  if (delta != 0.0f) {
    __nv_bfloat16 *dst = residual + static_cast<size_t>(t) * hidden + j;
    *dst = __float2bfloat16(__bfloat162float(*dst) + delta);
  }
}

void launch_project_u(const ignis_model &model, const WspAdapterLayer &wsp,
                      const __nv_bfloat16 *fused_ptr, uint32_t tokens, cudaStream_t stream) {
  auto *proj_base = static_cast<float *>(model.wsp_proj_buffer->p);
  const auto *d_gates = static_cast<const float *>(model.wsp_gate_buffer->p);
  const auto *u_ptr = static_cast<const __nv_bfloat16 *>(wsp.u_bf16);
  wsp_project_u_kernel<<<tokens, 256, 0, stream>>>(
      fused_ptr,
      u_ptr,
      d_gates,
      wsp.scales[0], wsp.scales[1], wsp.scales[2], wsp.scales[3],
      model.wsp_relu_mode ? 1 : 0,
      proj_base,
      wsp.inter, wsp.rank, tokens);
}

void launch_add_v(const ignis_model &model, const WspAdapterLayer &wsp,
                  __nv_bfloat16 *resid_ptr, uint32_t tokens, cudaStream_t stream) {
  const auto *proj_base = static_cast<const float *>(model.wsp_proj_buffer->p);
  const auto *v_ptr = static_cast<const __nv_bfloat16 *>(wsp.v_bf16);
  const bool vec_ok = ((wsp.hidden & 7u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(resid_ptr) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(v_ptr) & 15u) == 0u);
  if (vec_ok) {
    const uint32_t vec_n = wsp.hidden >> 3;
    const dim3 grid_v((vec_n + 127u) / 128u, tokens, 1);
    wsp_add_v_vec_kernel<<<grid_v, 128, 0, stream>>>(
        proj_base, v_ptr, resid_ptr, wsp.hidden, wsp.rank, tokens);
  } else {
    const dim3 grid_v((wsp.hidden + 255u) / 256u, tokens, 1);
    wsp_add_v_scalar_kernel<<<grid_v, 256, 0, stream>>>(
        proj_base, v_ptr, resid_ptr, wsp.hidden, wsp.rank, tokens);
  }
}

std::array<float, 4> parse_gates_var(const char *var_name, std::array<float, 4> fallback) {
  const char *env = std::getenv(var_name);
  if (env == nullptr || env[0] == '\0') {
    return fallback;
  }
  std::array<float, 4> gates{0.0f, 0.0f, 0.0f, 0.0f};
  std::stringstream ss(env);
  std::string item;
  size_t idx = 0;
  while (std::getline(ss, item, ',') && idx < 4) {
    gates[idx++] = std::stof(item);
  }
  if (idx != 4) {
    throw std::runtime_error(std::string(var_name) + " must contain 4 comma-separated floats, got: " + env);
  }
  return gates;
}

bool parse_bool_env(const char *var_name) {
  const char *env = std::getenv(var_name);
  return env != nullptr && (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "on") == 0);
}

float parse_scale_env() {
  const char *env = std::getenv("IGNIS_WSP_SCALE");
  if (env == nullptr || env[0] == '\0') {
    return 1.0f;
  }
  return std::stof(env);
}

}  // namespace

bool is_active(const ignis_model &model, const WspAdapterLayer &wsp) {
  return !model.wsp_bypass && wsp.rank > 0 && wsp.u_bf16 != nullptr && wsp.v_bf16 != nullptr;
}

void load_from_env(ignis_model &model) {
  const char *path_env = std::getenv("IGNIS_WSP_ADAPTER");
  if (path_env == nullptr || path_env[0] == '\0' || std::strcmp(path_env, "off") == 0) {
    return;
  }
  if (!model.is_trellis_body) {
    throw std::runtime_error("IGNIS_WSP_ADAPTER is only supported on trellis body models");
  }

  const float global_scale = parse_scale_env();
  const bool two_phase = parse_bool_env("IGNIS_WSP_TWO_PHASE");
  const bool relu_mode = parse_bool_env("IGNIS_WSP_RELU");
  const bool log_phase = parse_bool_env("IGNIS_WSP_LOG");
  const std::array<float, 4> default_p1 = two_phase ? std::array<float, 4>{1.0f, 1.0f, 1.0f, 0.0f}
                                                    : std::array<float, 4>{1.0f, 1.0f, 1.0f, 1.0f};
  const std::array<float, 4> gates = parse_gates_var("IGNIS_WSP_GATES", default_p1);
  const std::array<float, 4> p2_gates = parse_gates_var("IGNIS_WSP_PHASE2_GATES", {0.0f, 0.0f, 0.0f, 1.0f});

  std::ifstream in(path_env, std::ios::binary);
  if (!in) {
    throw std::runtime_error(std::string("IGNIS_WSP_ADAPTER: cannot open file: ") + path_env);
  }

  IwspHeader hdr{};
  in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!in || std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
    throw std::runtime_error(std::string("IGNIS_WSP_ADAPTER: invalid magic header in ") + path_env);
  }
  if (hdr.num_layers == 0 || hdr.num_layers > model.layers.size()) {
    throw std::runtime_error("IGNIS_WSP_ADAPTER: invalid num_layers=" + std::to_string(hdr.num_layers));
  }
  if (hdr.hidden != model.hidden) {
    throw std::runtime_error("IGNIS_WSP_ADAPTER: hidden mismatch (" + std::to_string(hdr.hidden) +
                             " vs model " + std::to_string(model.hidden) + ")");
  }
  if (hdr.rank == 0 || hdr.rank > kMaxRank) {
    throw std::runtime_error("IGNIS_WSP_ADAPTER: rank must be in 1..4, got " + std::to_string(hdr.rank));
  }

  const size_t u_bytes = static_cast<size_t>(hdr.rank) * hdr.inter * sizeof(uint16_t);
  const size_t v_bytes = static_cast<size_t>(hdr.rank) * hdr.hidden * sizeof(uint16_t);
  // Align each tensor slice to 16 bytes for uint4 vectorized loads.
  const size_t u_stride = (u_bytes + 15u) & ~size_t{15u};
  const size_t v_stride = (v_bytes + 15u) & ~size_t{15u};
  const size_t layer_stride = u_stride + v_stride;
  const size_t total_weight_bytes = static_cast<size_t>(hdr.num_layers) * layer_stride;

  std::vector<uint8_t> host_buf(total_weight_bytes, 0);
  struct EntryMeta {
    uint32_t layer_idx;
    float scales[4];
    size_t u_off;
    size_t v_off;
  };
  std::vector<EntryMeta> entries;
  entries.reserve(hdr.num_layers);

  for (uint32_t i = 0; i < hdr.num_layers; ++i) {
    uint32_t layer_idx = 0;
    float scales[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    in.read(reinterpret_cast<char *>(&layer_idx), sizeof(layer_idx));
    in.read(reinterpret_cast<char *>(scales), sizeof(scales));
    if (!in) {
      throw std::runtime_error("IGNIS_WSP_ADAPTER: truncated entry header at index " + std::to_string(i));
    }
    if (layer_idx >= model.layers.size()) {
      throw std::runtime_error("IGNIS_WSP_ADAPTER: layer_idx out of range: " + std::to_string(layer_idx));
    }
    const TrellisTail &tail = (model.layers[layer_idx].kind == IGNIS_LAYER_GQA)
                                  ? model.layers[layer_idx].gqa.trellis.tail
                                  : model.layers[layer_idx].gdn.trellis.tail;
    if (tail.down.in != hdr.inter || tail.down.out != hdr.hidden) {
      throw std::runtime_error("IGNIS_WSP_ADAPTER: down_proj shape mismatch at layer " + std::to_string(layer_idx));
    }
    const size_t base_off = static_cast<size_t>(i) * layer_stride;
    in.read(reinterpret_cast<char *>(host_buf.data() + base_off), static_cast<std::streamsize>(u_bytes));
    in.read(reinterpret_cast<char *>(host_buf.data() + base_off + u_stride), static_cast<std::streamsize>(v_bytes));
    if (!in) {
      throw std::runtime_error("IGNIS_WSP_ADAPTER: truncated U/V payload at layer " + std::to_string(layer_idx));
    }
    for (uint32_t r = 0; r < 4; ++r) {
      scales[r] = (r < hdr.rank) ? (scales[r] * global_scale) : 0.0f;
    }
    entries.push_back(EntryMeta{layer_idx, {scales[0], scales[1], scales[2], scales[3]}, base_off, base_off + u_stride});
  }

  model.wsp_weights_buffer = std::make_unique<ninfer::DeviceBuffer>(total_weight_bytes);
  const uint32_t proj_cap = std::max<uint32_t>(kDefaultProjCap, model.prefill_chunk_tokens);
  model.wsp_proj_capacity = proj_cap;
  model.wsp_proj_buffer = std::make_unique<ninfer::DeviceBuffer>(static_cast<size_t>(proj_cap) * kMaxRank * sizeof(float));
  model.wsp_gate_buffer = std::make_unique<ninfer::DeviceBuffer>(kMaxRank * sizeof(float));

  std::string branch_error;
  if (!model.wsp_branch.create(&branch_error)) {
    throw std::runtime_error("IGNIS_WSP_ADAPTER: " + branch_error);
  }

  cudaError_t err = cudaMemcpyAsync(model.wsp_weights_buffer->p, host_buf.data(), total_weight_bytes,
                                    cudaMemcpyHostToDevice, model.stream);
  if (err == cudaSuccess) {
    err = cudaMemcpyAsync(model.wsp_gate_buffer->p, gates.data(), sizeof(gates),
                          cudaMemcpyHostToDevice, model.stream);
  }
  if (err == cudaSuccess) {
    err = cudaStreamSynchronize(model.stream);
  }
  if (err != cudaSuccess) {
    model.wsp_branch.destroy();
    throw std::runtime_error(std::string("IGNIS_WSP_ADAPTER: CUDA copy failed: ") + cudaGetErrorString(err));
  }

  const auto *dev_base = static_cast<const uint8_t *>(model.wsp_weights_buffer->p);
  for (const auto &e : entries) {
    TrellisTail &tail = (model.layers[e.layer_idx].kind == IGNIS_LAYER_GQA)
                            ? model.layers[e.layer_idx].gqa.trellis.tail
                            : model.layers[e.layer_idx].gdn.trellis.tail;
    tail.wsp.u_bf16 = dev_base + e.u_off;
    tail.wsp.v_bf16 = dev_base + e.v_off;
    for (uint32_t r = 0; r < 4; ++r) {
      tail.wsp.scales[r] = e.scales[r];
    }
    tail.wsp.rank = hdr.rank;
    tail.wsp.inter = hdr.inter;
    tail.wsp.hidden = hdr.hidden;
  }

  const bool p2_zero = (p2_gates[0] == 0.0f && p2_gates[1] == 0.0f &&
                        p2_gates[2] == 0.0f && p2_gates[3] == 0.0f);
  model.wsp_has_layers = true;
  model.wsp_relu_mode = relu_mode;
  model.wsp_two_phase = two_phase;
  model.wsp_phase2_all_zero = p2_zero;
  model.wsp_bypass = false;
  model.wsp_log_phase = log_phase;
  for (int r = 0; r < 4; ++r) {
    model.wsp_phase1_gates[r] = gates[static_cast<size_t>(r)];
    model.wsp_phase2_gates[r] = p2_gates[static_cast<size_t>(r)];
  }
  model.wsp_last_phase = -1;
  model.wsp_phase_switches = 0;

  std::fprintf(stderr,
               "[ignis-wsp] loaded %s layers=%u rank=%u vram_bytes=%zu scale=%.4f relu=%d two_phase=%d "
               "p2_bypass=%d p1=[%.2f,%.2f,%.2f,%.2f] p2=[%.2f,%.2f,%.2f,%.2f]\n",
               path_env, hdr.num_layers, hdr.rank,
               total_weight_bytes + model.wsp_proj_buffer->bytes + model.wsp_gate_buffer->bytes,
               global_scale, relu_mode ? 1 : 0, two_phase ? 1 : 0,
               (two_phase && p2_zero) ? 1 : 0,
               gates[0], gates[1], gates[2], gates[3],
               p2_gates[0], p2_gates[1], p2_gates[2], p2_gates[3]);
  std::fflush(stderr);
}

void sync_phase(ignis_model &model, bool in_reasoning) {
  if (!model.wsp_two_phase || !model.wsp_gate_buffer) {
    return;
  }
  const int32_t target_phase = in_reasoning ? 1 : 2;
  if (model.wsp_last_phase == target_phase) {
    return;
  }
  const float *src = in_reasoning ? model.wsp_phase1_gates : model.wsp_phase2_gates;
  const cudaError_t err = cudaMemcpyAsync(model.wsp_gate_buffer->p, src, 4 * sizeof(float),
                                          cudaMemcpyHostToDevice, model.stream);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("wsp::sync_phase copy failed: ") + cudaGetErrorString(err));
  }
  model.wsp_last_phase = target_phase;
  model.wsp_bypass = model.wsp_phase2_all_zero && !in_reasoning;
  ++model.wsp_phase_switches;
  if (model.wsp_log_phase || model.wsp_phase_switches <= 6) {
    std::fprintf(stderr, "[ignis-wsp] phase_switch #%llu -> phase=%d bypass=%d gates=[%.2f,%.2f,%.2f,%.2f]\n",
                 static_cast<unsigned long long>(model.wsp_phase_switches), target_phase,
                 model.wsp_bypass ? 1 : 0,
                 src[0], src[1], src[2], src[3]);
    std::fflush(stderr);
  }
}

void fork_project_u(const ignis_model &model, const WspAdapterLayer &wsp,
                    const ninfer::Tensor &fused, cudaStream_t stream) {
  const uint32_t tokens = static_cast<uint32_t>(fused.ne[1]);
  if (tokens == 0) {
    return;
  }
  cudaError_t err = cudaEventRecord(model.wsp_branch.fork, stream);
  if (err == cudaSuccess) {
    err = cudaStreamWaitEvent(model.wsp_branch.stream, model.wsp_branch.fork, 0);
  }
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("wsp::fork_project_u fork failed: ") + cudaGetErrorString(err));
  }
  launch_project_u(model, wsp, static_cast<const __nv_bfloat16 *>(fused.data), tokens, model.wsp_branch.stream);
  err = cudaGetLastError();
  if (err == cudaSuccess) {
    err = cudaEventRecord(model.wsp_branch.join, model.wsp_branch.stream);
  }
  if (err != cudaSuccess) {
    join_quietly(model, stream);
    throw std::runtime_error(std::string("wsp::fork_project_u launch/join-record failed: ") + cudaGetErrorString(err));
  }
}

void join_quietly(const ignis_model &model, cudaStream_t stream) noexcept {
  if (model.wsp_branch.stream != nullptr && model.wsp_branch.join != nullptr) {
    (void)cudaEventRecord(model.wsp_branch.join, model.wsp_branch.stream);
    (void)cudaStreamWaitEvent(stream, model.wsp_branch.join, 0);
  }
}

void join_and_add_v(const ignis_model &model, const WspAdapterLayer &wsp,
                    ninfer::Tensor &residual, uint32_t tokens, cudaStream_t stream) {
  if (tokens == 0) {
    return;
  }
  cudaError_t err = cudaStreamWaitEvent(stream, model.wsp_branch.join, 0);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("wsp::join_and_add_v wait failed: ") + cudaGetErrorString(err));
  }
  launch_add_v(model, wsp, static_cast<__nv_bfloat16 *>(residual.data), tokens, stream);
  err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("wsp::join_and_add_v launch failed: ") + cudaGetErrorString(err));
  }
}

void apply(const ignis_model &model, const WspAdapterLayer &wsp, const ninfer::Tensor &fused,
           ninfer::Tensor &residual, cudaStream_t stream) {
  if (!is_active(model, wsp)) {
    return;
  }
  const uint32_t total_tokens = static_cast<uint32_t>(fused.ne[1]);
  if (total_tokens == 0) {
    return;
  }
  const uint32_t cap = model.wsp_proj_capacity;
  const auto *fused_base = static_cast<const __nv_bfloat16 *>(fused.data);
  auto *resid_base = static_cast<__nv_bfloat16 *>(residual.data);

  for (uint32_t off = 0; off < total_tokens; off += cap) {
    const uint32_t chunk = std::min<uint32_t>(cap, total_tokens - off);
    launch_project_u(model, wsp, fused_base + static_cast<size_t>(off) * wsp.inter, chunk, stream);
    launch_add_v(model, wsp, resid_base + static_cast<size_t>(off) * wsp.hidden, chunk, stream);
  }
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("wsp::apply kernel launch failed: ") + cudaGetErrorString(err));
  }
}

}  // namespace ignis::wsp

extern "C" int32_t ignis_model_set_wsp_gates(struct ignis_model *model, const float gates[4]) {
  if (model == nullptr || gates == nullptr) {
    return -1;
  }
  if (!model->wsp_gate_buffer) {
    return 0;  // Adapter not loaded: no-op.
  }
  const cudaError_t err = cudaMemcpyAsync(model->wsp_gate_buffer->p, gates, 4 * sizeof(float),
                                          cudaMemcpyHostToDevice, model->stream);
  if (err == cudaSuccess) {
    model->wsp_bypass = (gates[0] == 0.0f && gates[1] == 0.0f && gates[2] == 0.0f && gates[3] == 0.0f);
  }
  return err == cudaSuccess ? 0 : -1;
}
