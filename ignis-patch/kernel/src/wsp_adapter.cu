// ignis kernel leaf - Track B exact BF16 low-rank WSP side-branch for trellis mlp.down
// Applies ΔW = sum_r (scale[r] * gate[r]) * V[r] U[r]^T in BF16/FP32 without trellis
// quantization loss, zero overhead when disabled (rank == 0), CUDA-graph capture safe.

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
constexpr uint32_t kDefaultProjCap = 2048;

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

// Grid: (tokens, rank), Block: 256 threads.
// fused: [inter, tokens] BF16 (token t at t * inter + k).
// U:     [rank, inter]   BF16 (subspace r at r * inter + k).
// proj:  [tokens, 4]     FP32 (written at t * 4 + r).
__global__ void wsp_project_u_kernel(const __nv_bfloat16 *__restrict__ fused,
                                     const __nv_bfloat16 *__restrict__ U,
                                     const float *__restrict__ d_gates,
                                     float s0, float s1, float s2, float s3,
                                     int relu_mode,
                                     float *__restrict__ proj,
                                     uint32_t inter, uint32_t tokens) {
  const uint32_t t = blockIdx.x;
  const uint32_t r = blockIdx.y;
  if (t >= tokens || r >= kMaxRank) {
    return;
  }

  const float scales[4] = {s0, s1, s2, s3};
  const float eff_scale = scales[r] * d_gates[r];
  if (eff_scale == 0.0f) {
    if (threadIdx.x == 0) {
      proj[t * kMaxRank + r] = 0.0f;
    }
    return;
  }

  const __nv_bfloat16 *f_row = fused + static_cast<size_t>(t) * inter;
  const __nv_bfloat16 *u_row = U + static_cast<size_t>(r) * inter;

  float acc = 0.0f;
  // Vectorized 8-BF16 (128-bit) loads when inter is divisible by 8 (17408 % 8 == 0).
  const uint32_t vec_n = inter >> 3;
  const auto *f_vec = reinterpret_cast<const uint4 *>(f_row);
  const auto *u_vec = reinterpret_cast<const uint4 *>(u_row);
  for (uint32_t i = threadIdx.x; i < vec_n; i += blockDim.x) {
    const uint4 fv = f_vec[i];
    const uint4 uv = u_vec[i];
    const __nv_bfloat162 *f2 = reinterpret_cast<const __nv_bfloat162 *>(&fv);
    const __nv_bfloat162 *u2 = reinterpret_cast<const __nv_bfloat162 *>(&uv);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 ff = __bfloat1622float2(f2[j]);
      const float2 uu = __bfloat1622float2(u2[j]);
      acc += ff.x * uu.x + ff.y * uu.y;
    }
  }
  const uint32_t tail_start = vec_n << 3;
  for (uint32_t k = tail_start + threadIdx.x; k < inter; k += blockDim.x) {
    acc += __bfloat162float(f_row[k]) * __bfloat162float(u_row[k]);
  }

  // Block reduction (256 threads = 8 warps).
  __shared__ float smem[8];
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    smem[warp] = acc;
  }
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
    v = warp_reduce_sum(v);
    if (lane == 0) {
      if (relu_mode && v < 0.0f) {
        v = 0.0f;
      }
      proj[t * kMaxRank + r] = v * eff_scale;
    }
  }
}

// Grid: (ceil(hidden / 256), tokens), Block: 256 threads.
// residual: [hidden, tokens] BF16 (in-place +=).
// V:        [rank, hidden]   BF16 (subspace r at r * hidden + j).
__global__ void wsp_add_v_kernel(const float *__restrict__ proj,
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
    if (r < rank) {
      delta += p[r] * __bfloat162float(V[static_cast<size_t>(r) * hidden + j]);
    }
  }
  if (delta != 0.0f) {
    __nv_bfloat16 *dst = residual + static_cast<size_t>(t) * hidden + j;
    *dst = __float2bfloat16(__bfloat162float(*dst) + delta);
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

  model.wsp_relu_mode = relu_mode;
  model.wsp_two_phase = two_phase;
  model.wsp_log_phase = log_phase;
  for (int r = 0; r < 4; ++r) {
    model.wsp_phase1_gates[r] = gates[static_cast<size_t>(r)];
    model.wsp_phase2_gates[r] = p2_gates[static_cast<size_t>(r)];
  }
  model.wsp_last_phase = -1;
  model.wsp_phase_switches = 0;

  std::fprintf(stderr,
               "[ignis-wsp] loaded %s layers=%u rank=%u vram_bytes=%zu scale=%.4f relu=%d two_phase=%d "
               "p1=[%.2f,%.2f,%.2f,%.2f] p2=[%.2f,%.2f,%.2f,%.2f]\n",
               path_env, hdr.num_layers, hdr.rank,
               total_weight_bytes + model.wsp_proj_buffer->bytes + model.wsp_gate_buffer->bytes,
               global_scale, relu_mode ? 1 : 0, two_phase ? 1 : 0,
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
  ++model.wsp_phase_switches;
  if (model.wsp_log_phase || model.wsp_phase_switches <= 6) {
    std::fprintf(stderr, "[ignis-wsp] phase_switch #%llu -> phase=%d gates=[%.2f,%.2f,%.2f,%.2f]\n",
                 static_cast<unsigned long long>(model.wsp_phase_switches), target_phase,
                 src[0], src[1], src[2], src[3]);
    std::fflush(stderr);
  }
}

void apply(const ignis_model &model, const WspAdapterLayer &wsp, const ninfer::Tensor &fused,
           ninfer::Tensor &residual, cudaStream_t stream) {
  if (wsp.rank == 0 || wsp.u_bf16 == nullptr || wsp.v_bf16 == nullptr) {
    return;
  }
  const uint32_t total_tokens = static_cast<uint32_t>(fused.ne[1]);
  if (total_tokens == 0) {
    return;
  }
  const uint32_t cap = model.wsp_proj_capacity;
  auto *proj_base = static_cast<float *>(model.wsp_proj_buffer->p);
  const auto *d_gates = static_cast<const float *>(model.wsp_gate_buffer->p);
  const auto *fused_base = static_cast<const __nv_bfloat16 *>(fused.data);
  auto *resid_base = static_cast<__nv_bfloat16 *>(residual.data);
  const auto *u_ptr = static_cast<const __nv_bfloat16 *>(wsp.u_bf16);
  const auto *v_ptr = static_cast<const __nv_bfloat16 *>(wsp.v_bf16);

  for (uint32_t off = 0; off < total_tokens; off += cap) {
    const uint32_t chunk = std::min<uint32_t>(cap, total_tokens - off);
    const dim3 grid_u(chunk, wsp.rank, 1);
    wsp_project_u_kernel<<<grid_u, 256, 0, stream>>>(
        fused_base + static_cast<size_t>(off) * wsp.inter,
        u_ptr,
        d_gates,
        wsp.scales[0], wsp.scales[1], wsp.scales[2], wsp.scales[3],
        model.wsp_relu_mode ? 1 : 0,
        proj_base,
        wsp.inter, chunk);

    const dim3 grid_v((wsp.hidden + 255u) / 256u, chunk, 1);
    wsp_add_v_kernel<<<grid_v, 256, 0, stream>>>(
        proj_base,
        v_ptr,
        resid_base + static_cast<size_t>(off) * wsp.hidden,
        wsp.hidden, wsp.rank, chunk);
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
  return err == cudaSuccess ? 0 : -1;
}
