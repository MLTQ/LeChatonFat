#include "model/runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

#include "core/cuda_check.h"
#include "kernels/common/dense.cuh"
#include "kernels/dsa/dsa.h"
#include "kernels/gdp/gdp.h"
#include "kernels/moe/moe.h"
#include "kernels/resid/wide_residual.h"

namespace lechaton {

namespace {

std::size_t query_host_available_ram_bytes() {
  std::ifstream ifs("/proc/meminfo");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("MemAvailable:", 0) == 0) {
      std::istringstream iss(line.substr(13));
      std::size_t kb = 0;
      iss >> kb;
      return kb * 1024ULL;
    }
  }
  return 32ULL * 1024 * 1024 * 1024;
}

__global__ void gather_embed_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ row, float* __restrict__ out, int H) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i < H) out[i] = __bfloat162float(row[i]);
}

__global__ void pack_mtp_cat_f32_kernel(
    const float* __restrict__ e_norm, const float* __restrict__ h_norm,
    float* __restrict__ out_cat, int H) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= 2 * H) return;
  const float val = (i < H)
                        ? e_norm[static_cast<std::size_t>(tok) * static_cast<std::size_t>(H) + i]
                        : h_norm[static_cast<std::size_t>(tok) * static_cast<std::size_t>(H) + (i - H)];
  out_cat[static_cast<std::size_t>(tok) * static_cast<std::size_t>(2 * H) + i] = val;
}

__global__ void capture_wide_resid_tap_bf16_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ readout_logit,
    __nv_bfloat16* __restrict__ tap_buf,  // [TB, num_taps, H]
    int tap_idx, int num_taps, int H, int num_res) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  float sum = 0.0f;
  const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  for (int s = 0; s < num_res; ++s) {
    const float lg = __bfloat162float(readout_logit[s]);
    const float w = 1.0f / (1.0f + expf(-lg));
    sum += w * streams[base + static_cast<std::size_t>(s) * H + i];
  }
  const std::size_t dst_off =
      (static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_taps) + static_cast<std::size_t>(tap_idx)) * H + i;
  tap_buf[dst_off] = __float2bfloat16_rn(sum);
}

__global__ void capture_wide_resid_extract_f32_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ readout_logit,
    float* __restrict__ extract_buf,  // [4, H]
    int tok, int slot, int H, int num_res) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  float sum = 0.0f;
  const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  for (int s = 0; s < num_res; ++s) {
    const float lg = __bfloat162float(readout_logit[s]);
    const float w = 1.0f / (1.0f + expf(-lg));
    sum += w * streams[base + static_cast<std::size_t>(s) * H + i];
  }
  extract_buf[static_cast<std::size_t>(slot) * H + i] = sum;
}

__global__ void accumulate_wide_resid_f32_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ readout_logit,  // nullptr => uniform 1/num_res mean
    float* __restrict__ accum_buf,                    // [num_slots, H]
    int tok_start, int tok_end, int slot, int H, int num_res) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  float w_arr[8];
  const int ns = (num_res < 8) ? num_res : 8;
  if (readout_logit != nullptr) {
    for (int s = 0; s < ns; ++s) {
      const float lg = __bfloat162float(readout_logit[s]);
      w_arr[s] = 1.0f / (1.0f + expf(-lg));
    }
  } else {
    const float inv = 1.0f / static_cast<float>(ns);
    for (int s = 0; s < ns; ++s) w_arr[s] = inv;
  }
  float acc = 0.0f;
  for (int tok = tok_start; tok < tok_end; ++tok) {
    const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
    float sum = 0.0f;
    for (int s = 0; s < ns; ++s) {
      sum += w_arr[s] * streams[base + static_cast<std::size_t>(s) * H + i];
    }
    acc += sum;
  }
  accum_buf[static_cast<std::size_t>(slot) * H + i] += acc;
}

__global__ void capture_wide_resid_traj_bf16_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ readout_logit,  // nullptr => uniform 1/num_res mean
    __nv_bfloat16* __restrict__ traj_buf,             // [num_slots, T_total, H]
    int slot, int base_pos, int T_total, int H, int num_res) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  float sum = 0.0f;
  const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  if (readout_logit != nullptr) {
    for (int s = 0; s < num_res; ++s) {
      const float lg = __bfloat162float(readout_logit[s]);
      const float w = 1.0f / (1.0f + expf(-lg));
      sum += w * streams[base + static_cast<std::size_t>(s) * H + i];
    }
  } else {
    const float inv = 1.0f / static_cast<float>(num_res);
    for (int s = 0; s < num_res; ++s) {
      sum += inv * streams[base + static_cast<std::size_t>(s) * H + i];
    }
  }
  const std::size_t dst_off =
      (static_cast<std::size_t>(slot) * static_cast<std::size_t>(T_total) +
       static_cast<std::size_t>(base_pos + tok)) * static_cast<std::size_t>(H) +
      static_cast<std::size_t>(i);
  traj_buf[dst_off] = __float2bfloat16_rn(sum);
}

__global__ void add_wide_resid_steering_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ block_delta,  // [num_res, H]
    int H, int num_res) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= H) return;
  const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  for (int s = 0; s < num_res; ++s) {
    streams[base + static_cast<std::size_t>(s) * H + i] +=
        block_delta[static_cast<std::size_t>(s) * H + i];
  }
}

// Per-token, per-stream directional ablation for negative Xenobrane Sculpt Pins (concept suppression):
// For each active ablated unit-L2 direction u_k with factor beta_k > 0:
//   dot = <stream_s, u_k>;  if (dot > 0) stream_s -= beta_k * dot * u_k
// Leaves unrelated thoughts (dot <= 0) 100% untouched!
__global__ void ablate_wide_resid_dirs_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ ablate_vecs,      // [n_ablate, H] unit-L2
    const float* __restrict__ ablate_betas,     // [n_ablate]
    const std::uint32_t* __restrict__ ablate_smasks,  // [n_ablate]
    std::uint32_t block_mask,
    int n_ablate, int H, int num_res) {
  __shared__ float smem[256];
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t tok_base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_res) * H;
  for (int k = 0; k < n_ablate; ++k) {
    if (((block_mask >> k) & 1u) == 0u) continue;
    const float* u = ablate_vecs + static_cast<std::size_t>(k) * H;
    const float beta = ablate_betas[k];
    const std::uint32_t smask = ablate_smasks[k];
    for (int s = 0; s < num_res; ++s) {
      if (((smask >> s) & 1u) == 0u) continue;
      float* st = streams + tok_base + static_cast<std::size_t>(s) * H;
      float local_dot = 0.0f;
      for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
        local_dot += st[i] * u[i];
      }
      smem[tid] = local_dot;
      __syncthreads();
      for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
      }
      const float dot = smem[0];
      if (dot > 0.0f) {
        const float sub = beta * dot;
        for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
          st[i] -= sub * u[i];
        }
      }
      __syncthreads();
    }
  }
}

// Single-block per-stream RMS-matched Wide Residual patch for Patchscopes / SelfIE peak decoding.
// Matches each of the `num_res` wide residual streams' live RMS norm so patching never causes norm shock!
__global__ void patch_wide_resid_rms_matched_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ unit_vec,  // [H] unit-RMS FP32 vector
    int tok_slot, int H, int num_res, float scale, float blend) {
  __shared__ float smem[256];
  const int tid = static_cast<int>(threadIdx.x);
  const std::size_t tok_base =
      static_cast<std::size_t>(tok_slot) * static_cast<std::size_t>(num_res) * H;
  for (int s = 0; s < num_res; ++s) {
    float* st = streams + tok_base + static_cast<std::size_t>(s) * H;
    float local_sq = 0.0f;
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
      const float v = st[i];
      local_sq += v * v;
    }
    smem[tid] = local_sq;
    __syncthreads();
    for (int stride = static_cast<int>(blockDim.x) / 2; stride > 0; stride >>= 1) {
      if (tid < stride) smem[tid] += smem[tid + stride];
      __syncthreads();
    }
    const float rms = sqrtf(smem[0] / static_cast<float>(H) + 1e-6f);
    const float gain = rms * scale;
    const float keep = 1.0f - blend;
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
      st[i] = keep * st[i] + blend * (unit_vec[i] * gain);
    }
    __syncthreads();
  }
}

// Fused multi-expert dispatcher for BOTH TB=1 and TB=2..4:
//   - Packs ALL single-token experts across all TB tokens into ONE MultiExpertBatch launch!
//   - Packs ALL shared count=2, 3, 4 experts into ONE MultiIndexedBatch launch per count!
//   - Zero serial single-expert launches; 100% canonical slot output ordering!
void dispatch_fused_moe_experts(
    const std::vector<std::size_t>& indices,
    int TB,
    const BatchAcquirePlan& plan,
    const float* h_topk_weights,
    const std::vector<kernels::IndexedExpertRun>& unique_runs,
    const float* d_routed_in,
    float* d_exp_act,
    float* d_exp_partial,
    int latent_dim,
    int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream) {
  if (indices.empty()) return;
  if (TB == 1) {
    kernels::MultiExpertBatch mb{};
    mb.count = static_cast<int>(indices.size());
    for (int i = 0; i < mb.count; ++i) {
      const std::size_t idx = indices[static_cast<std::size_t>(i)];
      mb.ptrs[i] = plan.handles[idx].device_ptr;
      mb.weights[i] = h_topk_weights[idx];
      mb.tok_ids[i] = 0;
      mb.out_slots[i] = static_cast<int>(idx);
    }
    kernels::launch_moe_mxfp4_multi_expert_partial_f32(
        mb, d_routed_in, d_exp_act, d_exp_partial,
        latent_dim, expert_hidden_dim, clamp_scale, stream);
    return;
  }

  kernels::MultiExpertBatch mb1{};
  kernels::MultiIndexedBatch mb_shared[3]{};  // index 0->tb=2, 1->tb=3, 2->tb=4
  mb_shared[0].tb = 2;
  mb_shared[1].tb = 3;
  mb_shared[2].tb = 4;

  for (std::size_t idx : indices) {
    const auto& r = unique_runs[idx];
    const void* ptr = plan.handles[idx].device_ptr;
    if (r.count == 1) {
      const int p = mb1.count++;
      mb1.ptrs[p] = ptr;
      mb1.weights[p] = r.weights[0];
      mb1.tok_ids[p] = r.tok_ids[0];
      mb1.out_slots[p] = r.out_slots[0];
    } else if (r.count >= 2 && r.count <= 4) {
      auto& sb = mb_shared[r.count - 2];
      const int p = sb.num_experts++;
      sb.ptrs[p] = ptr;
      for (int t = 0; t < r.count; ++t) {
        sb.tok_ids[p][t] = r.tok_ids[t];
        sb.out_slots[p][t] = r.out_slots[t];
        sb.weights[p][t] = r.weights[t];
      }
    }
  }

  if (mb1.count > 0) {
    kernels::launch_moe_mxfp4_multi_expert_partial_f32(
        mb1, d_routed_in, d_exp_act, d_exp_partial,
        latent_dim, expert_hidden_dim, clamp_scale, stream);
  }
  for (int si = 0; si < 3; ++si) {
    if (mb_shared[si].num_experts > 0) {
      kernels::launch_moe_mxfp4_multi_indexed_batch_f32(
          mb_shared[si], d_routed_in, d_exp_act, d_exp_partial,
          latent_dim, expert_hidden_dim, clamp_scale, stream);
    }
  }
}

}  // namespace

NemoChonkRuntime::NemoChonkRuntime(const CheckpointManifest& manifest, const RuntimeOptions& opts)
    : manifest_(manifest), opts_(opts) {
  if (opts_.primary_device < 0) {
    int ndev = 0;
    LECHATON_CUDA_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev <= 0) throw std::runtime_error("NemoChonkRuntime: no CUDA devices found");
    std::size_t best_mem = 0;
    int best_dev = 0;
    for (int d = 0; d < ndev; ++d) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.totalGlobalMem > best_mem) {
        best_mem = prop.totalGlobalMem;
        best_dev = d;
      }
    }
    opts_.primary_device = best_dev;
  }
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  LECHATON_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream_, cudaStreamNonBlocking));
  LECHATON_CUDA_CHECK(cudaStreamCreateWithFlags(&copy_stream_, cudaStreamNonBlocking));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&copy_done_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&route_ready_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&meta_done_ev_, cudaEventDisableTiming));

  // 1. Load spine weights (BF16 or online-quantized MXFP8 1x32)
  SpineLoadOptions sopt;
  sopt.device_id = opts_.primary_device;
  sopt.spine_fp8 = opts_.spine_fp8;
  sopt.gdp_fp8 = opts_.gdp_fp8;
  sopt.lm_head_fp8 = opts_.lm_head_fp8;
  sopt.embed_on_cpu = opts_.embed_on_cpu;
  sopt.load_mtp = opts_.use_mtp;
  spine_.load(manifest_, sopt);

  // 2. Allocate recurrent GDP states, MTP rollback snapshots, DSA KV caches, and scratch
  allocate_state_and_scratch();

  // 3. Auto-size strictly exclusive L1A VRAM + L2 Host RAM expert pools with OS/desktop guards!
  std::size_t free_vram = 0, total_vram = 0;
  LECHATON_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));

  ExpertCacheConfig ccfg;
  ccfg.primary_device = opts_.primary_device;
  ccfg.sidecar_device = opts_.sidecar_device;
  ccfg.use_o_direct = opts_.use_o_direct;
  ccfg.io_threads = opts_.io_threads;
  ccfg.l1_staging_slots = 64;  // Enough for worst-case TB=4 (40 unique experts) with zero wrap!

  if (opts_.l1_vram_override_bytes > 0) {
    ccfg.l1_vram_bytes = opts_.l1_vram_override_bytes;
  } else {
    ccfg.l1_vram_bytes =
        (free_vram > opts_.vram_guard_bytes) ? (free_vram - opts_.vram_guard_bytes) : (512ULL << 20);
  }

  if (opts_.l2_ram_override_bytes > 0) {
    ccfg.l2_ram_bytes = opts_.l2_ram_override_bytes;
  } else {
    const std::size_t avail_ram = query_host_available_ram_bytes();
    ccfg.l2_ram_bytes =
        (avail_ram > opts_.ram_guard_bytes) ? (avail_ram - opts_.ram_guard_bytes) : (4ULL << 30);
  }

  cache_ = std::make_unique<Mxfp4ExpertCache>(manifest_, ccfg);
  const int nb = static_cast<int>(spine_.blocks().size());
  tap_blocks_.clear();
  if (!opts_.tap_blocks.empty()) {
    for (int b : opts_.tap_blocks) {
      const int cb = std::clamp(b, 0, std::max(0, nb - 1));
      if (std::find(tap_blocks_.begin(), tap_blocks_.end(), cb) == tap_blocks_.end()) {
        tap_blocks_.push_back(cb);
      }
    }
    std::sort(tap_blocks_.begin(), tap_blocks_.end());
    if (tap_blocks_.size() > 40) tap_blocks_.resize(40);
  }
  if (tap_blocks_.empty()) {
    if (nb >= 8) {
      // Full-model 8-layer cortical stack (for 40 blocks: 4,9,14,19,24,29,34,39 — exact quartile superset of 9,19,29,39!)
      for (int k = 1; k <= 8; ++k) {
        tap_blocks_.push_back(std::max(0, (k * nb) / 8 - 1));
      }
    } else if (nb >= 4) {
      tap_blocks_ = {std::max(0, nb / 4 - 1), std::max(0, nb / 2 - 1),
                     std::max(0, (3 * nb) / 4 - 1), nb - 1};
    } else if (nb > 0) {
      tap_blocks_ = {nb - 1};
    }
  }
  steer_block_active_.assign(static_cast<std::size_t>(std::max(1, nb)), 0);
  ablate_block_mask_.assign(static_cast<std::size_t>(std::max(1, nb)), 0u);
  if (!opts_.tap_socket.empty() && !tap_blocks_.empty()) {
    tap_streamer_ = std::make_unique<TapStreamer>(
        opts_.tap_socket, manifest_.config.dim, static_cast<std::int32_t>(tap_blocks_.size()));
  }
  reset_state();
}

NemoChonkRuntime::~NemoChonkRuntime() {
  tap_streamer_.reset();
  cache_.reset();
  free_state_and_scratch();
  spine_.release();
  if (meta_done_ev_) cudaEventDestroy(meta_done_ev_);
  if (route_ready_ev_) cudaEventDestroy(route_ready_ev_);
  if (copy_done_ev_) cudaEventDestroy(copy_done_ev_);
  if (copy_stream_) cudaStreamDestroy(copy_stream_);
  if (compute_stream_) cudaStreamDestroy(compute_stream_);
}

void NemoChonkRuntime::allocate_state_and_scratch() {
  const auto& c = manifest_.config;
  const int H = c.dim;
  const int num_res = c.wide_residual.num_residuals;
  const int topk = c.moe.num_experts_per_tok;

  auto malloc_f32 = [](std::size_t n) -> float* {
    float* p = nullptr;
    LECHATON_CUDA_CHECK(cudaMalloc(&p, n * sizeof(float)));
    return p;
  };

  // GDP states + kMaxBatch=4 rollback snapshots (total ~121 MiB for all 32 layers)
  d_gdp_ssm_.resize(static_cast<std::size_t>(c.num_gdp_layers), nullptr);
  d_gdp_conv_.resize(static_cast<std::size_t>(c.num_gdp_layers), nullptr);
  d_gdp_ssm_snaps_.resize(static_cast<std::size_t>(c.num_gdp_layers), nullptr);
  d_gdp_conv_snaps_.resize(static_cast<std::size_t>(c.num_gdp_layers), nullptr);
  const std::size_t ssm_elems =
      static_cast<std::size_t>(c.gdp.n_v_heads) * c.gdp.v_head_dim * c.gdp.qk_head_dim;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * c.gdp.conv_dim();
  for (int i = 0; i < c.num_gdp_layers; ++i) {
    d_gdp_ssm_[i] = malloc_f32(ssm_elems);
    d_gdp_conv_[i] = malloc_f32(conv_elems);
    if (opts_.spec_mtp && spine_.mtp().loaded) {
      d_gdp_ssm_snaps_[i] = malloc_f32(static_cast<std::size_t>(kMaxBatch) * ssm_elems);
      d_gdp_conv_snaps_[i] = malloc_f32(static_cast<std::size_t>(kMaxBatch) * conv_elems);
    }
  }

  // DSA KV + Indexer K caches: start at min(max_ctx, 32768) (~186 MiB) so short contexts keep the
  // full L1 hot expert pool, then expand on demand up to opts_.max_ctx (1M) via ensure_kv_capacity().
  kv_cap_ = std::min<std::size_t>(std::max<std::size_t>(opts_.max_ctx, 1ULL), 32768ULL);
  d_dsa_kv_.resize(static_cast<std::size_t>(c.num_dsa_layers), nullptr);
  d_dsa_idx_k_.resize(static_cast<std::size_t>(c.num_dsa_layers), nullptr);
  const std::size_t kv_row_bytes =
      opts_.fp8_kv ? static_cast<std::size_t>(kernels::kDsaFp8KvRowBytes)
                   : static_cast<std::size_t>(2 * c.head_dim * sizeof(__nv_bfloat16));
  const std::size_t kv_bytes = kv_cap_ * kv_row_bytes;
  const std::size_t idx_bytes = kv_cap_ * static_cast<std::size_t>(kernels::kDsaFp8IdxRowBytes);
  for (int i = 0; i < c.num_dsa_layers; ++i) {
    LECHATON_CUDA_CHECK(cudaMalloc(&d_dsa_kv_[i], kv_bytes));
    LECHATON_CUDA_CHECK(cudaMalloc(&d_dsa_idx_k_[i], idx_bytes));
  }
  if (spine_.mtp().loaded) {
    LECHATON_CUDA_CHECK(cudaMalloc(&d_mtp_kv_, kv_bytes));
    LECHATON_CUDA_CHECK(cudaMalloc(&d_mtp_idx_k_, idx_bytes));
  }

  // Activation scratch sized for kMaxBatch = 4
  d_embed_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_streams_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * num_res * H);
  d_x_attn_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_x_shortcut_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_x_ffn_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_mixer_out_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_shared_out_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_routed_out_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  const int ffn_max = std::max(c.hidden_dim, c.moe.expert_hidden_dim * c.moe.num_shared_experts);
  d_ffn_mid_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * ffn_max);
  d_routed_in_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.moe.expert_latent_dim);
  d_routed_lat_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.moe.expert_latent_dim);
  d_routed_norm_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.moe.expert_latent_dim);
  d_exp_act_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * topk * c.moe.expert_hidden_dim);
  d_exp_partial_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * topk * c.moe.expert_latent_dim);
  d_router_logits_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.moe.num_experts);
  LECHATON_CUDA_CHECK(cudaMalloc(&d_topk_ids_, static_cast<std::size_t>(kMaxBatch) * topk * sizeof(int)));
  d_topk_weights_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * topk);
  LECHATON_CUDA_CHECK(cudaMalloc(&d_res_mask_, c.moe.num_experts));

  // GDP scratch (sized for kMaxBatch = 4)
  d_gdp_qkv_gate_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * (c.gdp.conv_dim() + c.gdp.out_dim()));
  d_gdp_decay_beta_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.n_v_heads * (1 + c.gdp.num_householder));
  d_gdp_qkv_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.conv_dim());
  d_gdp_gate_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.out_dim());
  d_gdp_decay_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.n_v_heads);
  d_gdp_beta_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.n_v_heads * c.gdp.num_householder);
  d_gdp_o_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.out_dim());
  d_gdp_onorm_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.gdp.out_dim());

  // DSA scratch (sized for kMaxBatch = 4)
  d_dsa_qkv_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * (c.n_heads + 2 * c.n_kv_heads) * c.head_dim);
  d_dsa_q_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.n_heads * c.head_dim);
  d_dsa_k_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.n_kv_heads * c.head_dim);
  d_dsa_v_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.n_kv_heads * c.head_dim);
  d_dsa_o_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.n_heads * c.head_dim);
  d_idx_qin_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_idx_q_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.dsa.n_heads * c.dsa.head_dim);
  d_idx_kw_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * (c.dsa.head_dim + c.dsa.n_heads));
  d_idx_k_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.dsa.head_dim);
  d_idx_w_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.dsa.n_heads);
  d_idx_scores_ = malloc_f32(kv_cap_);
  LECHATON_CUDA_CHECK(cudaMalloc(&d_idx_topk_, c.dsa.topk * sizeof(int)));

  // Output & MTP scratch
  d_final_h_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_last_h_ = malloc_f32(H);
  d_logits_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * c.vocab_size);
  LECHATON_CUDA_CHECK(cudaMalloc(&d_argmax_id_, static_cast<std::size_t>(kMaxBatch) * sizeof(std::int32_t)));
  d_mtp_cat_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * 2 * H);
  d_mtp_h_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);
  d_mtp_prev_h_ = malloc_f32(H);
  d_mtp_res_ = malloc_f32(static_cast<std::size_t>(kMaxBatch) * H);

  // Pinned host scratch
  LECHATON_CUDA_CHECK(cudaMallocHost(&h_embed_tmp_, static_cast<std::size_t>(kMaxBatch) * H * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMallocHost(&h_topk_ids_, static_cast<std::size_t>(kMaxBatch) * topk * sizeof(int)));
  LECHATON_CUDA_CHECK(cudaMallocHost(&h_topk_weights_, static_cast<std::size_t>(kMaxBatch) * topk * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMallocHost(&h_argmax_id_, static_cast<std::size_t>(kMaxBatch) * sizeof(std::int32_t)));
  h_res_mask_.assign(static_cast<std::size_t>(c.moe.num_experts), 0);

  // Live multi-depth tap & multi-block FP32 extraction scratch (sized for up to 40 blocks)
  const std::size_t live_tap_slots = std::max<std::size_t>(4ULL, std::max<std::size_t>(tap_blocks_.size(), spine_.blocks().size()));
  LECHATON_CUDA_CHECK(cudaMalloc(
      &d_tap_buf_, static_cast<std::size_t>(kMaxBatch) * live_tap_slots * static_cast<std::size_t>(H) * sizeof(__nv_bfloat16)));
  extract_buf_slots_ = std::max<std::size_t>(4ULL, spine_.blocks().size());
  d_extract_buf_ = malloc_f32(extract_buf_slots_ * static_cast<std::size_t>(H));
}

void NemoChonkRuntime::free_state_and_scratch() {
  cudaSetDevice(opts_.primary_device);
  auto cf = [](auto*& p) {
    if (p) {
      cudaFree(p);
      p = nullptr;
    }
  };
  for (auto*& p : d_gdp_ssm_) cf(p);
  for (auto*& p : d_gdp_conv_) cf(p);
  for (auto*& p : d_gdp_ssm_snaps_) cf(p);
  for (auto*& p : d_gdp_conv_snaps_) cf(p);
  for (auto*& p : d_dsa_kv_) cf(p);
  for (auto*& p : d_dsa_idx_k_) cf(p);
  cf(d_mtp_kv_);
  cf(d_mtp_idx_k_);
  kv_cap_ = 0;

  cf(d_embed_);
  cf(d_streams_);
  cf(d_x_attn_);
  cf(d_x_shortcut_);
  cf(d_x_ffn_);
  cf(d_mixer_out_);
  cf(d_shared_out_);
  cf(d_routed_out_);
  cf(d_ffn_mid_);
  cf(d_routed_in_);
  cf(d_routed_lat_);
  cf(d_routed_norm_);
  cf(d_exp_act_);
  cf(d_exp_partial_);
  cf(d_router_logits_);
  cf(d_topk_ids_);
  cf(d_topk_weights_);
  cf(d_res_mask_);

  cf(d_gdp_qkv_gate_);
  cf(d_gdp_decay_beta_);
  cf(d_gdp_qkv_);
  cf(d_gdp_gate_);
  cf(d_gdp_decay_);
  cf(d_gdp_beta_);
  cf(d_gdp_o_);
  cf(d_gdp_onorm_);

  cf(d_dsa_qkv_);
  cf(d_dsa_q_);
  cf(d_dsa_k_);
  cf(d_dsa_v_);
  cf(d_dsa_o_);
  cf(d_idx_qin_);
  cf(d_idx_q_);
  cf(d_idx_kw_);
  cf(d_idx_k_);
  cf(d_idx_w_);
  cf(d_idx_scores_);
  cf(d_idx_topk_);

  cf(d_final_h_);
  cf(d_last_h_);
  cf(d_logits_);
  cf(d_argmax_id_);
  cf(d_mtp_cat_);
  cf(d_mtp_h_);
  cf(d_mtp_prev_h_);
  cf(d_mtp_res_);
  cf(d_tap_buf_);
  cf(d_extract_buf_);
  extract_buf_slots_ = 0;
  cf(d_steer_table_);
  cf(d_ablate_vecs_);
  cf(d_ablate_betas_);
  cf(d_ablate_smasks_);
  cf(d_patch_vec_);

  if (h_embed_tmp_) { cudaFreeHost(h_embed_tmp_); h_embed_tmp_ = nullptr; }
  if (h_topk_ids_) { cudaFreeHost(h_topk_ids_); h_topk_ids_ = nullptr; }
  if (h_topk_weights_) { cudaFreeHost(h_topk_weights_); h_topk_weights_ = nullptr; }
  if (h_argmax_id_) { cudaFreeHost(h_argmax_id_); h_argmax_id_ = nullptr; }
}

void NemoChonkRuntime::ensure_kv_capacity(std::size_t needed_tokens) {
  if (needed_tokens <= kv_cap_) return;
  if (needed_tokens > opts_.max_ctx) {
    throw std::runtime_error("NemoChonkRuntime: max_ctx exceeded");
  }
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(copy_stream_));

  std::size_t new_cap = std::max<std::size_t>(1ULL, kv_cap_);
  while (new_cap < needed_tokens) {
    new_cap = (new_cap <= opts_.max_ctx / 2) ? (new_cap * 2) : opts_.max_ctx;
  }
  if (new_cap > opts_.max_ctx) new_cap = opts_.max_ctx;

  const auto& c = manifest_.config;
  const std::size_t kv_row_bytes =
      opts_.fp8_kv ? static_cast<std::size_t>(kernels::kDsaFp8KvRowBytes)
                   : static_cast<std::size_t>(2 * c.head_dim * sizeof(__nv_bfloat16));
  const std::size_t idx_row_bytes = static_cast<std::size_t>(kernels::kDsaFp8IdxRowBytes);
  const std::size_t n_dsa_total = d_dsa_kv_.size() + (d_mtp_kv_ ? 1ULL : 0ULL);
  const std::size_t net_growth =
      (new_cap - kv_cap_) * (n_dsa_total * (kv_row_bytes + idx_row_bytes) + sizeof(float));
  const std::size_t peak_extra = new_cap * kv_row_bytes + (128ULL << 20);
  const std::size_t target_free = net_growth + peak_extra;

  std::size_t free_vram = 0, total_vram = 0;
  LECHATON_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  if (free_vram < target_free && cache_) {
    cache_->shrink_l1_bytes(target_free - free_vram);
  }

  // Copy seq_len_ + kMaxBatch (clamped to kv_cap_) so any in-progress MTP draft rows stay intact.
  const std::size_t live_rows =
      std::min(kv_cap_, static_cast<std::size_t>(seq_len_ + kMaxBatch));

  auto grow_buf = [&](void*& ptr, std::size_t row_bytes, bool copy_live) {
    if (!ptr) return;
    void* next = nullptr;
    LECHATON_CUDA_CHECK(cudaMalloc(&next, new_cap * row_bytes));
    if (copy_live && live_rows > 0) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          next, ptr, live_rows * row_bytes, cudaMemcpyDeviceToDevice, compute_stream_));
      LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    }
    LECHATON_CUDA_CHECK(cudaFree(ptr));
    ptr = next;
  };

  {
    void* p = d_idx_scores_;
    grow_buf(p, sizeof(float), /*copy_live=*/false);
    d_idx_scores_ = static_cast<float*>(p);
  }
  for (std::size_t i = 0; i < d_dsa_kv_.size(); ++i) {
    grow_buf(d_dsa_kv_[i], kv_row_bytes, /*copy_live=*/true);
    void* p = d_dsa_idx_k_[i];
    grow_buf(p, idx_row_bytes, /*copy_live=*/true);
    d_dsa_idx_k_[i] = static_cast<std::uint8_t*>(p);
  }
  if (d_mtp_kv_) {
    grow_buf(d_mtp_kv_, kv_row_bytes, /*copy_live=*/true);
  }
  if (d_mtp_idx_k_) {
    void* p = d_mtp_idx_k_;
    grow_buf(p, idx_row_bytes, /*copy_live=*/true);
    d_mtp_idx_k_ = static_cast<std::uint8_t*>(p);
  }

  const std::size_t old_cap = kv_cap_;
  kv_cap_ = new_cap;
  std::cerr << "[lechaton] Grew elastic DSA KV cache: " << old_cap << " -> " << kv_cap_
            << " tok (max_ctx=" << opts_.max_ctx << ", L1 slots="
            << (cache_ ? cache_->stats().l1_slots : 0) << ")\n";
}

void NemoChonkRuntime::reset_state() {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  const auto& c = manifest_.config;
  const std::size_t ssm_bytes =
      static_cast<std::size_t>(c.gdp.n_v_heads) * c.gdp.v_head_dim * c.gdp.qk_head_dim * sizeof(float);
  const std::size_t conv_bytes =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * c.gdp.conv_dim() * sizeof(float);
  for (int i = 0; i < c.num_gdp_layers; ++i) {
    LECHATON_CUDA_CHECK(cudaMemsetAsync(d_gdp_ssm_[i], 0, ssm_bytes, compute_stream_));
    LECHATON_CUDA_CHECK(cudaMemsetAsync(d_gdp_conv_[i], 0, conv_bytes, compute_stream_));
  }
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  seq_len_ = 0;
  prefix_snap_valid_ = false;
  prefix_snap_mtp_primed_ = false;
  prefix_snap_tokens_.clear();
}

void NemoChonkRuntime::rollback_gdp_to_snap(int snap_idx) {
  const auto& c = manifest_.config;
  const std::size_t ssm_elems =
      static_cast<std::size_t>(c.gdp.n_v_heads) * c.gdp.v_head_dim * c.gdp.qk_head_dim;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * c.gdp.conv_dim();
  const std::size_t ssm_bytes = ssm_elems * sizeof(float);
  const std::size_t conv_bytes = conv_elems * sizeof(float);
  for (int i = 0; i < c.num_gdp_layers; ++i) {
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_gdp_ssm_[i], d_gdp_ssm_snaps_[i] + static_cast<std::size_t>(snap_idx) * ssm_elems,
        ssm_bytes, cudaMemcpyDeviceToDevice, compute_stream_));
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_gdp_conv_[i], d_gdp_conv_snaps_[i] + static_cast<std::size_t>(snap_idx) * conv_elems,
        conv_bytes, cudaMemcpyDeviceToDevice, compute_stream_));
  }
}

void NemoChonkRuntime::save_decision_prefix_snap() {
  const auto& c = manifest_.config;
  const std::size_t ssm_elems =
      static_cast<std::size_t>(c.gdp.n_v_heads) * c.gdp.v_head_dim * c.gdp.qk_head_dim;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * c.gdp.conv_dim();
  const std::size_t ssm_bytes = ssm_elems * sizeof(float);
  const std::size_t conv_bytes = conv_elems * sizeof(float);
  const bool use_gpu_slot0 =
      !d_gdp_ssm_snaps_.empty() && d_gdp_ssm_snaps_[0] != nullptr &&
      !d_gdp_conv_snaps_.empty() && d_gdp_conv_snaps_[0] != nullptr;
  if (use_gpu_slot0) {
    for (int i = 0; i < c.num_gdp_layers; ++i) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          d_gdp_ssm_snaps_[i], d_gdp_ssm_[i], ssm_bytes, cudaMemcpyDeviceToDevice, compute_stream_));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          d_gdp_conv_snaps_[i], d_gdp_conv_[i], conv_bytes, cudaMemcpyDeviceToDevice, compute_stream_));
    }
  } else {
    h_gdp_ssm_snap_.resize(static_cast<std::size_t>(c.num_gdp_layers));
    h_gdp_conv_snap_.resize(static_cast<std::size_t>(c.num_gdp_layers));
    for (int i = 0; i < c.num_gdp_layers; ++i) {
      h_gdp_ssm_snap_[i].resize(ssm_elems);
      h_gdp_conv_snap_[i].resize(conv_elems);
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          h_gdp_ssm_snap_[i].data(), d_gdp_ssm_[i], ssm_bytes, cudaMemcpyDeviceToHost, compute_stream_));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          h_gdp_conv_snap_[i].data(), d_gdp_conv_[i], conv_bytes, cudaMemcpyDeviceToHost, compute_stream_));
    }
  }
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

void NemoChonkRuntime::restore_decision_prefix_snap() {
  const auto& c = manifest_.config;
  const std::size_t ssm_elems =
      static_cast<std::size_t>(c.gdp.n_v_heads) * c.gdp.v_head_dim * c.gdp.qk_head_dim;
  const std::size_t conv_elems =
      static_cast<std::size_t>(c.gdp.conv_kernel_size - 1) * c.gdp.conv_dim();
  const std::size_t ssm_bytes = ssm_elems * sizeof(float);
  const std::size_t conv_bytes = conv_elems * sizeof(float);
  const bool use_gpu_slot0 =
      !d_gdp_ssm_snaps_.empty() && d_gdp_ssm_snaps_[0] != nullptr &&
      !d_gdp_conv_snaps_.empty() && d_gdp_conv_snaps_[0] != nullptr;
  if (use_gpu_slot0) {
    rollback_gdp_to_snap(0);
  } else {
    for (int i = 0; i < c.num_gdp_layers; ++i) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          d_gdp_ssm_[i], h_gdp_ssm_snap_[i].data(), ssm_bytes, cudaMemcpyHostToDevice, compute_stream_));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          d_gdp_conv_[i], h_gdp_conv_snap_[i].data(), conv_bytes, cudaMemcpyHostToDevice, compute_stream_));
    }
  }
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

void NemoChonkRuntime::embed_tokens_to_gpu(const std::int32_t* token_ids, int TB, float* d_dst_h) {
  const int H = manifest_.config.dim;
  if (spine_.embed_on_cpu()) {
    for (int t = 0; t < TB; ++t) {
      std::int32_t tid = token_ids[t];
      if (tid < 0 || tid >= manifest_.config.vocab_size) tid = 0;
      const __nv_bfloat16* row =
          spine_.tok_embeddings() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(H);
      const auto* raw = reinterpret_cast<const std::uint16_t*>(row);
      float* dst_row = h_embed_tmp_ + static_cast<std::size_t>(t) * static_cast<std::size_t>(H);
      for (int i = 0; i < H; ++i) {
        const std::uint32_t u = static_cast<std::uint32_t>(raw[i]) << 16;
        float f = 0.0f;
        std::memcpy(&f, &u, sizeof(float));
        dst_row[i] = f;
      }
    }
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_dst_h, h_embed_tmp_, static_cast<std::size_t>(TB) * static_cast<std::size_t>(H) * sizeof(float),
        cudaMemcpyHostToDevice, compute_stream_));
  } else {
    for (int t = 0; t < TB; ++t) {
      std::int32_t tid = token_ids[t];
      if (tid < 0 || tid >= manifest_.config.vocab_size) tid = 0;
      const __nv_bfloat16* row =
          spine_.tok_embeddings() + static_cast<std::size_t>(tid) * static_cast<std::size_t>(H);
      gather_embed_bf16_to_f32_kernel<<<(H + 255) / 256, 256, 0, compute_stream_>>>(
          row, d_dst_h + static_cast<std::size_t>(t) * H, H);
    }
  }
}

void NemoChonkRuntime::run_gdp_block_batch(
    const BlockWeights& bw, const float* d_x_attn, float* d_out, int TB, bool save_snaps) {
  const auto& c = manifest_.config;
  const int conv_dim = c.gdp.conv_dim();
  const int out_dim = c.gdp.out_dim();

  // Fused projections reading weights ONCE across all TB tokens!
  launch_linear_weight_f32(bw.gdp.wqkv_gate, d_x_attn, d_gdp_qkv_gate_, TB, compute_stream_);
  launch_linear_weight_f32(bw.gdp.w_decay_beta, d_x_attn, d_gdp_decay_beta_, TB, compute_stream_);

  float* d_qkv = nullptr;
  const float* d_gate = nullptr;
  const float* d_decay = nullptr;
  const float* d_beta = nullptr;

  if (TB == 1) {
    d_qkv = d_gdp_qkv_gate_;
    d_gate = d_gdp_qkv_gate_ + conv_dim;
    d_decay = d_gdp_decay_beta_;
    d_beta = d_gdp_decay_beta_ + c.gdp.n_v_heads;
  } else {
    kernels::launch_gdp_split_proj_batch_f32(
        d_gdp_qkv_gate_, d_gdp_decay_beta_,
        d_gdp_qkv_, d_gdp_gate_, d_gdp_decay_, d_gdp_beta_,
        TB, conv_dim, out_dim, c.gdp.n_v_heads, c.gdp.num_householder, compute_stream_);
    d_qkv = d_gdp_qkv_;
    d_gate = d_gdp_gate_;
    d_decay = d_gdp_decay_;
    d_beta = d_gdp_beta_;
  }

  float* conv_snaps = save_snaps ? d_gdp_conv_snaps_[bw.spec.gdp_idx] : nullptr;
  float* ssm_snaps = save_snaps ? d_gdp_ssm_snaps_[bw.spec.gdp_idx] : nullptr;

  kernels::launch_gdp_conv1d_silu_f32(
      d_qkv, d_gdp_conv_[bw.spec.gdp_idx], bw.gdp.conv_w,
      TB, conv_dim, c.gdp.conv_kernel_size, compute_stream_, conv_snaps);

  kernels::launch_gdp_recurrence_f32(
      d_qkv, d_decay, d_beta, bw.gdp.A_log, bw.gdp.dt_bias,
      d_gdp_ssm_[bw.spec.gdp_idx], d_gdp_o_,
      TB, c.gdp.n_v_heads, c.gdp.qk_head_dim, c.gdp.v_head_dim, c.gdp.num_householder,
      c.gdp.decay_lower_bound.has_value(),
      c.gdp.decay_lower_bound.value_or(-1e30f), compute_stream_, ssm_snaps);

  kernels::launch_gdp_mamba2_o_norm_f32(
      d_gdp_o_, d_gate, bw.gdp.o_norm, d_gdp_onorm_,
      TB, c.gdp.n_v_heads, c.gdp.v_head_dim, c.norm_eps, compute_stream_);

  launch_linear_weight_f32(bw.gdp.wo, d_gdp_onorm_, d_out, TB, compute_stream_);
}

void NemoChonkRuntime::run_dsa_block_batch(
    const DsaLayerWeights& dsa, int dsa_slot, int base_pos, int TB,
    const float* d_x_attn, float* d_out, bool is_mtp) {
  const auto& c = manifest_.config;
  const auto& dcfg = is_mtp ? c.mtp.dsa : c.dsa;
  void* kv_buf = is_mtp ? d_mtp_kv_ : d_dsa_kv_[dsa_slot];
  std::uint8_t* idx_k_buf = is_mtp ? d_mtp_idx_k_ : d_dsa_idx_k_[dsa_slot];

  const int q_sz = c.n_heads * c.head_dim;
  const int kv_sz = c.n_kv_heads * c.head_dim;

  // Fused QKV projection across all TB tokens
  launch_linear_weight_f32(dsa.wqkv, d_x_attn, d_dsa_qkv_, TB, compute_stream_);

  const float* d_q = nullptr;
  const float* d_k = nullptr;
  const float* d_v = nullptr;
  if (TB == 1) {
    d_q = d_dsa_qkv_;
    d_k = d_dsa_qkv_ + q_sz;
    d_v = d_dsa_qkv_ + q_sz + kv_sz;
  } else {
    kernels::launch_dsa_split_qkv_batch_f32(
        d_dsa_qkv_, d_dsa_q_, d_dsa_k_, d_dsa_v_, TB, q_sz, kv_sz, compute_stream_);
    d_q = d_dsa_q_;
    d_k = d_dsa_k_;
    d_v = d_dsa_v_;
  }

  // Write K, V for all TB tokens into KV cache at base_pos .. base_pos + TB - 1
  if (opts_.fp8_kv) {
    kernels::launch_dsa_kv_write_fp8_f32(
        d_k, d_v, static_cast<std::uint8_t*>(kv_buf), base_pos, TB,
        c.dsa.fp8_kv_cache_scale_floor, compute_stream_);
  } else {
    kernels::launch_dsa_kv_write_bf16_f32(
        d_k, d_v, static_cast<__nv_bfloat16*>(kv_buf), base_pos, TB, compute_stream_);
  }

  const bool any_sparse = (base_pos + TB > dcfg.topk);
  const float* d_iw_all = nullptr;
  if (dsa.has_indexer) {
    launch_linear_weight_f32(dsa.indexer.wk_weights, d_x_attn, d_idx_kw_, TB, compute_stream_);
    const float* d_ik_all = nullptr;
    if (TB == 1) {
      d_ik_all = d_idx_kw_;
      d_iw_all = d_idx_kw_ + dcfg.head_dim;
    } else {
      kernels::launch_dsa_split_idx_kw_batch_f32(
          d_idx_kw_, d_idx_k_, d_idx_w_, TB, dcfg.head_dim, dcfg.n_heads, compute_stream_);
      d_ik_all = d_idx_k_;
      d_iw_all = d_idx_w_;
    }
    kernels::launch_dsa_indexer_k_write_fp8_f32(
        d_ik_all, dsa.indexer.k_norm_w, dsa.indexer.k_norm_b, idx_k_buf,
        base_pos, TB, dcfg.head_dim, dcfg.norm_eps, c.dsa.fp8_indexer_k_amax_floor, compute_stream_);

    if (any_sparse) {
      kernels::launch_layernorm_f32(
          d_x_attn, dsa.indexer.q_input_norm_w, dsa.indexer.q_input_norm_b, d_idx_qin_,
          TB, c.dim, dcfg.norm_eps, compute_stream_);
      launch_linear_weight_f32(dsa.indexer.wq_b, d_idx_qin_, d_idx_q_, TB, compute_stream_);
    }
  }

  // Causal attention per token t in [0..TB-1]
  for (int t = 0; t < TB; ++t) {
    const int causal_len = base_pos + t + 1;
    const int* topk_ptr = nullptr;
    int k_count = causal_len;
    if (causal_len > dcfg.topk) {
      if (dsa.has_indexer) {
        kernels::launch_dsa_indexer_score_fp8_f32(
            d_idx_q_ + static_cast<std::size_t>(t) * dcfg.n_heads * dcfg.head_dim,
            d_iw_all + static_cast<std::size_t>(t) * dcfg.n_heads,
            idx_k_buf, d_idx_scores_, causal_len, dcfg.n_heads, dcfg.head_dim, compute_stream_);
        kernels::launch_dsa_select_topk_f32(
            d_idx_scores_, d_idx_topk_, causal_len, dcfg.topk, compute_stream_);
      }
      topk_ptr = d_idx_topk_;
      k_count = dcfg.topk;
    }
    kernels::launch_dsa_sparse_mqa_attn_f32(
        d_q + static_cast<std::size_t>(t) * q_sz,
        kv_buf, topk_ptr,
        d_dsa_o_ + static_cast<std::size_t>(t) * q_sz,
        c.n_heads, c.head_dim, k_count, opts_.fp8_kv, compute_stream_);
  }

  launch_linear_weight_f32(dsa.wo, d_dsa_o_, d_out, TB, compute_stream_);
}

void NemoChonkRuntime::set_steering(const std::vector<SteeringSpec>& specs) {
  const auto& c = manifest_.config;
  const int nb = static_cast<int>(spine_.blocks().size());
  const int num_res = c.wide_residual.num_residuals;
  const int H = c.dim;

  std::vector<float> table(static_cast<std::size_t>(nb) * num_res * H, 0.0f);
  steer_block_active_.assign(static_cast<std::size_t>(nb), 0);
  ablate_block_mask_.assign(static_cast<std::size_t>(nb), 0u);
  std::vector<float> ablate_vecs;
  std::vector<float> ablate_betas;
  std::vector<std::uint32_t> ablate_smasks;

  active_steering_count_ = 0;
  active_ablate_count_ = 0;
  bool any_add = false;

  for (const auto& sp : specs) {
    if (std::abs(sp.strength) < 1e-5f || static_cast<int>(sp.vector.size()) != H) continue;
    const int l0 = std::clamp(sp.layer_start, 0, nb - 1);
    const int l1 = std::clamp(sp.layer_end, l0, nb - 1);
    const std::uint32_t mask = (sp.stream_mask == 0u) ? ((1u << num_res) - 1u) : sp.stream_mask;
    ++active_steering_count_;

    if (sp.directional_ablate && (sp.ablate_beta > 0.0f || sp.strength < 0.0f) &&
        active_ablate_count_ < kMaxAblate) {
      // Orthogonal projection ablation along unit-L2 concept direction (surgical suppression / blindness!)
      double sq = 0.0;
      for (int i = 0; i < H; ++i) {
        const double v = static_cast<double>(sp.vector[static_cast<std::size_t>(i)]);
        sq += v * v;
      }
      if (sq > 1e-12) {
        const float inv = static_cast<float>(1.0 / std::sqrt(sq));
        const int idx = active_ablate_count_++;
        ablate_vecs.reserve(static_cast<std::size_t>(active_ablate_count_) * H);
        for (int i = 0; i < H; ++i) {
          ablate_vecs.push_back(sp.vector[static_cast<std::size_t>(i)] * inv);
        }
        const float beta = (sp.ablate_beta > 0.0f) ? sp.ablate_beta : (-sp.strength);
        ablate_betas.push_back(std::clamp(beta, 0.05f, 1.85f));
        ablate_smasks.push_back(mask);
        for (int b = l0; b <= l1; ++b) {
          ablate_block_mask_[static_cast<std::size_t>(b)] |= (1u << idx);
        }
      }
      // If ablate_beta was NOT explicitly paired with an additive repulsion strength, skip additive table
      if (sp.ablate_beta <= 0.0f) continue;
    }

    const int n_layers = std::max(1, l1 - l0 + 1);
    // Distribute cleanly across the active layer span so strength=1.0 is well-calibrated!
    const float per_layer_scale = sp.rms_distributed
                                      ? (sp.strength / std::sqrt(static_cast<float>(n_layers)))
                                      : (sp.strength / static_cast<float>(n_layers));
    any_add = true;
    for (int b = l0; b <= l1; ++b) {
      steer_block_active_[static_cast<std::size_t>(b)] = 1;
      for (int s = 0; s < num_res; ++s) {
        if (((mask >> s) & 1u) == 0u) continue;
        float* dst = table.data() +
                     (static_cast<std::size_t>(b) * num_res + static_cast<std::size_t>(s)) * H;
        for (int i = 0; i < H; ++i) {
          dst[i] += sp.vector[static_cast<std::size_t>(i)] * per_layer_scale;
        }
      }
    }
  }

  has_active_steering_ = any_add || (active_ablate_count_ > 0);
  prefix_snap_valid_ = false;
  prefix_snap_mtp_primed_ = false;
  if (any_add || active_ablate_count_ > 0) {
    LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  }
  if (any_add) {
    const std::size_t bytes = table.size() * sizeof(float);
    if (!d_steer_table_) {
      LECHATON_CUDA_CHECK(cudaMalloc(&d_steer_table_, bytes));
    }
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_steer_table_, table.data(), bytes, cudaMemcpyHostToDevice, compute_stream_));
  }
  if (active_ablate_count_ > 0) {
    if (!d_ablate_vecs_) {
      LECHATON_CUDA_CHECK(cudaMalloc(&d_ablate_vecs_, static_cast<std::size_t>(kMaxAblate) * H * sizeof(float)));
    }
    if (!d_ablate_betas_) {
      LECHATON_CUDA_CHECK(cudaMalloc(&d_ablate_betas_, static_cast<std::size_t>(kMaxAblate) * sizeof(float)));
    }
    if (!d_ablate_smasks_) {
      LECHATON_CUDA_CHECK(cudaMalloc(&d_ablate_smasks_, static_cast<std::size_t>(kMaxAblate) * sizeof(std::uint32_t)));
    }
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_ablate_vecs_, ablate_vecs.data(), ablate_vecs.size() * sizeof(float),
        cudaMemcpyHostToDevice, compute_stream_));
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_ablate_betas_, ablate_betas.data(), ablate_betas.size() * sizeof(float),
        cudaMemcpyHostToDevice, compute_stream_));
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        d_ablate_smasks_, ablate_smasks.data(), ablate_smasks.size() * sizeof(std::uint32_t),
        cudaMemcpyHostToDevice, compute_stream_));
  }
  if (any_add || active_ablate_count_ > 0) {
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  }
}

std::vector<float> NemoChonkRuntime::extract_residual(
    const std::vector<std::int32_t>& prompt_ids, int block_idx,
    TapPoolMode pool, TapReadoutMode readout) {
  const int nb = static_cast<int>(spine_.blocks().size());
  const int target_b = std::clamp(block_idx, 0, nb - 1);
  return extract_taps(prompt_ids, {target_b}, pool, readout);
}

std::vector<float> NemoChonkRuntime::extract_taps(
    const std::vector<std::int32_t>& prompt_ids,
    const std::vector<int>& blocks,
    TapPoolMode pool,
    TapReadoutMode readout) {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  const int H = manifest_.config.dim;
  const int nb = static_cast<int>(spine_.blocks().size());
  if (blocks.empty()) return {};
  const std::size_t n_slots = blocks.size();
  if (prompt_ids.empty()) return std::vector<float>(n_slots * static_cast<std::size_t>(H), 0.0f);

  std::vector<int> clamped(n_slots);
  int max_block = 0;
  for (std::size_t i = 0; i < n_slots; ++i) {
    clamped[i] = std::clamp(blocks[i], 0, nb - 1);
    max_block = std::max(max_block, clamped[i]);
  }

  if (n_slots > extract_buf_slots_) {
    if (d_extract_buf_) {
      LECHATON_CUDA_CHECK(cudaFree(d_extract_buf_));
      d_extract_buf_ = nullptr;
    }
    LECHATON_CUDA_CHECK(cudaMalloc(&d_extract_buf_, n_slots * static_cast<std::size_t>(H) * sizeof(float)));
    extract_buf_slots_ = n_slots;
  }

  // Temporarily disable steering during extraction so extracted directions are pure baseline!
  struct SteerGuard {
    bool& flag;
    bool saved;
    ~SteerGuard() { flag = saved; }
  } steer_guard{has_active_steering_, has_active_steering_};
  has_active_steering_ = false;
  reset_state();
  ensure_kv_capacity(prompt_ids.size());
  LECHATON_CUDA_CHECK(cudaMemsetAsync(
      d_extract_buf_, 0, n_slots * static_cast<std::size_t>(H) * sizeof(float), compute_stream_));

  const int N = static_cast<int>(prompt_ids.size());
  const bool skip_first_bos = (pool == TapPoolMode::MeanNoBos && N > 1);
  int pooled_count = 0;

  int pos = 0;
  while (pos < N) {
    const int tb = std::min(kMaxBatch, N - pos);
    const bool is_last = (pos + tb == N);

    BatchTapCapture cap;
    cap.blocks = &clamped;
    cap.readout = readout;
    cap.stop_after_block = max_block;
    cap.accum_buf = d_extract_buf_;
    if (pool == TapPoolMode::Last) {
      cap.tok_start = is_last ? (tb - 1) : tb;
      cap.tok_end = tb;
    } else {
      cap.tok_start = (skip_first_bos && pos == 0) ? 1 : 0;
      cap.tok_end = tb;
    }
    if (cap.tok_end > cap.tok_start) {
      pooled_count += (cap.tok_end - cap.tok_start);
    }

    forward_batch_tokens(
        prompt_ids.data() + pos, tb, nullptr, nullptr,
        /*save_gdp_snaps=*/false, /*last_token_logits_only=*/true,
        /*capture_extract_block=*/-1, /*capture_extract_all_taps=*/false,
        &cap);
    pos += tb;
  }

  std::vector<float> out(n_slots * static_cast<std::size_t>(H), 0.0f);
  LECHATON_CUDA_CHECK(cudaMemcpy(
      out.data(), d_extract_buf_, n_slots * static_cast<std::size_t>(H) * sizeof(float),
      cudaMemcpyDeviceToHost));
  if (pooled_count > 1) {
    const float inv = 1.0f / static_cast<float>(pooled_count);
    for (float& v : out) v *= inv;
  }
  return out;
}

std::vector<float> NemoChonkRuntime::extract_taps_last_token(
    const std::vector<std::int32_t>& prompt_ids) {
  return extract_taps(
      prompt_ids,
      tap_blocks_,
      TapPoolMode::Last,
      TapReadoutMode::Final);
}

std::vector<std::uint16_t> NemoChonkRuntime::extract_trajectory_bf16(
    const std::vector<std::int32_t>& prompt_ids,
    const std::vector<int>& blocks,
    TapReadoutMode readout) {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  const int H = manifest_.config.dim;
  const int nb = static_cast<int>(spine_.blocks().size());
  if (blocks.empty() || prompt_ids.empty()) return {};

  const std::size_t n_slots = blocks.size();
  const int N = static_cast<int>(prompt_ids.size());
  std::vector<int> clamped(n_slots);
  int max_block = 0;
  for (std::size_t i = 0; i < n_slots; ++i) {
    clamped[i] = std::clamp(blocks[i], 0, nb - 1);
    max_block = std::max(max_block, clamped[i]);
  }

  const std::size_t total_elems = n_slots * static_cast<std::size_t>(N) * static_cast<std::size_t>(H);
  struct DeviceBufGuard {
    __nv_bfloat16* ptr = nullptr;
    ~DeviceBufGuard() {
      if (ptr) cudaFree(ptr);
    }
  } traj_guard;
  LECHATON_CUDA_CHECK(cudaMalloc(&traj_guard.ptr, total_elems * sizeof(__nv_bfloat16)));

  struct SteerGuard {
    bool& flag;
    bool saved;
    ~SteerGuard() { flag = saved; }
  } steer_guard{has_active_steering_, has_active_steering_};
  has_active_steering_ = false;
  reset_state();
  ensure_kv_capacity(prompt_ids.size());

  int pos = 0;
  while (pos < N) {
    const int tb = std::min(kMaxBatch, N - pos);
    BatchTapCapture cap;
    cap.blocks = &clamped;
    cap.readout = readout;
    cap.stop_after_block = max_block;
    cap.traj_buf = traj_guard.ptr;
    cap.traj_base_pos = pos;
    cap.traj_total_tokens = N;

    forward_batch_tokens(
        prompt_ids.data() + pos, tb, nullptr, nullptr,
        /*save_gdp_snaps=*/false, /*last_token_logits_only=*/true,
        /*capture_extract_block=*/-1, /*capture_extract_all_taps=*/false,
        &cap);
    pos += tb;
  }

  std::vector<std::uint16_t> out(total_elems, 0);
  LECHATON_CUDA_CHECK(cudaMemcpy(
      out.data(), traj_guard.ptr, total_elems * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
  return out;
}

void NemoChonkRuntime::forward_batch_tokens(
    const std::int32_t* token_ids, int TB,
    float* host_logits_out, std::int32_t* host_argmax_out,
    bool save_gdp_snaps, bool last_token_logits_only,
    int capture_extract_block, bool capture_extract_all_taps,
    const BatchTapCapture* tap_cap,
    const ResidualPatch* patch) {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  if (TB <= 0 || TB > kMaxBatch) {
    throw std::runtime_error("NemoChonkRuntime::forward_batch_tokens: TB must be in 1..4");
  }
  if (static_cast<std::size_t>(seq_len_ + TB) > opts_.max_ctx) {
    throw std::runtime_error("NemoChonkRuntime: max_ctx exceeded");
  }
  ensure_kv_capacity(static_cast<std::size_t>(seq_len_ + TB));

  const auto& c = manifest_.config;
  const int H = c.dim;
  const int num_res = c.wide_residual.num_residuals;
  const float max_forget = c.wide_residual.max_forget;
  const float clamp = c.squared_relu_tanh_clamp_scale;
  const int topk = c.moe.num_experts_per_tok;
  const int base_pos = seq_len_;
  const bool allow_r1 = (opts_.sidecar_device >= 0);
  const bool capture_live_taps = (!suppress_taps_ && tap_streamer_ && tap_streamer_->has_listener());

  // 1. Embed TB tokens and broadcast across 3 wide residual streams
  embed_tokens_to_gpu(token_ids, TB, d_embed_);
  kernels::launch_wide_resid_init_f32(d_embed_, d_streams_, TB, H, num_res, compute_stream_);
  if (patch != nullptr && patch->d_unit_vec != nullptr && patch->block_idx == -1 &&
      patch->tok_slot >= 0 && patch->tok_slot < TB) {
    patch_wide_resid_rms_matched_f32_kernel<<<1, 256, 0, compute_stream_>>>(
        d_streams_, patch->d_unit_vec, patch->tok_slot, H, num_res, patch->scale, patch->blend);
  }

  // 2. Run all 40 fused decoder blocks with ZERO-STALL Shortcut-MoE pipeline!
  std::vector<std::pair<int, int>> unique_req;
  unique_req.reserve(static_cast<std::size_t>(TB * topk));
  std::vector<kernels::IndexedExpertRun> unique_runs;
  unique_runs.reserve(static_cast<std::size_t>(TB * topk));
  BatchAcquirePlan plan;

  const auto& all_blocks = spine_.blocks();
  for (int b_idx = 0; b_idx < static_cast<int>(all_blocks.size()); ++b_idx) {
    const auto& bw = all_blocks[static_cast<std::size_t>(b_idx)];
    const bool is_moe = (bw.spec.ffn == FfnType::MoE);

    if (is_moe) {
      kernels::launch_wide_resid_dual_read_rmsnorm_f32(
          d_streams_,
          bw.attn_conn.read_logit, bw.attn_norm, d_x_attn_,
          bw.moe.shortcut_read_logit, bw.moe.shortcut_pre_norm, d_x_shortcut_,
          TB, H, num_res, c.norm_eps, compute_stream_);

      // Route ALL TB tokens immediately on pre-mixer x_shortcut
      launch_linear_weight_f32(bw.moe.gate, d_x_shortcut_, d_router_logits_, TB, compute_stream_);
      const std::uint8_t* res_mask_ptr = nullptr;
      if (opts_.sticky_bias != 0.0f) {
        cache_->fill_layer_residency_mask(bw.spec.moe_idx, h_res_mask_.data(), /*include_l2=*/true);
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            d_res_mask_, h_res_mask_.data(), h_res_mask_.size(),
            cudaMemcpyHostToDevice, compute_stream_));
        res_mask_ptr = d_res_mask_;
      }
      kernels::launch_moe_sigmoid_bias_topk_f32(
          d_router_logits_, bw.moe.router_biases, res_mask_ptr,
          d_topk_ids_, d_topk_weights_, TB, c.moe.num_experts, topk,
          c.moe.routed_scale, c.moe.router_bias_space, opts_.sticky_bias, compute_stream_);

      // Signal copy_stream_ to pull tiny router metadata while compute_stream_ NEVER stalls!
      LECHATON_CUDA_CHECK(cudaEventRecord(route_ready_ev_, compute_stream_));
      LECHATON_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, route_ready_ev_, 0));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          h_topk_ids_, d_topk_ids_, static_cast<std::size_t>(TB * topk) * sizeof(int),
          cudaMemcpyDeviceToHost, copy_stream_));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          h_topk_weights_, d_topk_weights_, static_cast<std::size_t>(TB * topk) * sizeof(float),
          cudaMemcpyDeviceToHost, copy_stream_));
      LECHATON_CUDA_CHECK(cudaEventRecord(meta_done_ev_, copy_stream_));

      // IMMEDIATELY enqueue routed_down_proj + Mixer + attn_write + ffn_read + shared_experts!
      launch_linear_weight_f32(bw.moe.routed_down_proj, d_x_shortcut_, d_routed_in_, TB, compute_stream_);
      if (bw.spec.mixer == MixerType::GDP) {
        run_gdp_block_batch(bw, d_x_attn_, d_mixer_out_, TB, save_gdp_snaps);
      } else {
        run_dsa_block_batch(bw.dsa, bw.spec.dsa_idx, base_pos, TB, d_x_attn_, d_mixer_out_, false);
      }
      kernels::launch_wide_resid_write_f32(
          d_streams_, d_mixer_out_, nullptr,
          bw.attn_conn.write_logit, bw.attn_conn.retention_logit,
          TB, H, num_res, max_forget, compute_stream_);
      kernels::launch_wide_resid_read_rmsnorm_f32(
          d_streams_, bw.ffn_conn.read_logit, bw.ffn_norm, d_x_ffn_,
          TB, H, num_res, c.norm_eps, compute_stream_);
      const int sh_inter = c.moe.expert_hidden_dim * c.moe.num_shared_experts;
      launch_linear_weight_f32(bw.moe.shared_w1, d_x_ffn_, d_ffn_mid_, TB, compute_stream_);
      kernels::launch_clamped_relu2_f32(
          d_ffn_mid_, d_ffn_mid_, static_cast<std::size_t>(TB) * sh_inter, clamp, compute_stream_);
      launch_linear_weight_f32(bw.moe.shared_w2, d_ffn_mid_, d_shared_out_, TB, compute_stream_);

      // Wait ONLY for the tiny router metadata event while GPU runs mixer + shared_experts!
      LECHATON_CUDA_CHECK(cudaEventSynchronize(meta_done_ev_));

      // Deduplicate unique experts across all TB tokens (cuts PCIe H2D & HBM reads by ~2x at TB=4!)
      unique_req.clear();
      unique_runs.clear();
      if (TB == 1) {
        for (int k = 0; k < topk; ++k) {
          unique_req.emplace_back(bw.spec.moe_idx, h_topk_ids_[k]);
        }
      } else {
        for (int t = 0; t < TB; ++t) {
          for (int k = 0; k < topk; ++k) {
            const int flat = t * topk + k;
            const int eid = h_topk_ids_[flat];
            const float w = h_topk_weights_[flat];
            int found = -1;
            for (int u = 0; u < static_cast<int>(unique_req.size()); ++u) {
              if (unique_req[static_cast<std::size_t>(u)].second == eid) {
                found = u;
                break;
              }
            }
            if (found < 0) {
              unique_req.emplace_back(bw.spec.moe_idx, eid);
              kernels::IndexedExpertRun r{};
              r.count = 1;
              r.tok_ids[0] = t;
              r.out_slots[0] = flat;
              r.weights[0] = w;
              unique_runs.push_back(r);
            } else {
              auto& r = unique_runs[static_cast<std::size_t>(found)];
              const int ci = r.count++;
              r.tok_ids[ci] = t;
              r.out_slots[ci] = flat;
              r.weights[ci] = w;
            }
          }
        }
      }

      // Speculative verify (`TB > 1 && save_gdp_snaps`): allow L1 admission for tok 0 (verified)
      // and tok 1 (high-acceptance first draft; TinyLFU already filters 1-hit rejections!), while
      // keeping deeper speculative drafts (`tok >= 2`) stage-only so they never thrash L1!
      std::vector<std::uint8_t> allow_admit;
      const std::vector<std::uint8_t>* allow_admit_ptr = nullptr;
      if (TB > 2 && save_gdp_snaps) {
        allow_admit.resize(unique_req.size());
        for (std::size_t u = 0; u < unique_req.size(); ++u) {
          allow_admit[u] = (unique_runs[u].tok_ids[0] <= 1) ? 1u : 0u;
        }
        allow_admit_ptr = &allow_admit;
      }

      cache_->begin_acquire_batch(
          unique_req, plan, copy_stream_, /*launch_l3_async=*/true, allow_r1, allow_admit_ptr);

      // Run ALL L1-hit experts immediately in fused grid launches while L2/L3 transfers overlap!
      dispatch_fused_moe_experts(
          plan.hit_indices, TB, plan, h_topk_weights_, unique_runs,
          d_routed_in_, d_exp_act_, d_exp_partial_,
          c.moe.expert_latent_dim, c.moe.expert_hidden_dim, clamp, compute_stream_);

      // Join L3 NVMe reads, queue H2D, wait on copy_done_ev_, and run all miss experts!
      cache_->finish_acquire_batch(plan, copy_stream_);
      if (plan.any_h2d_queued) {
        LECHATON_CUDA_CHECK(cudaEventRecord(copy_done_ev_, copy_stream_));
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, copy_done_ev_, 0));
      }
      dispatch_fused_moe_experts(
          plan.miss_indices, TB, plan, h_topk_weights_, unique_runs,
          d_routed_in_, d_exp_act_, d_exp_partial_,
          c.moe.expert_latent_dim, c.moe.expert_hidden_dim, clamp, compute_stream_);

      // Canonical deterministic reduction over k = 0..topk-1 (100% cache-order-independent!)
      kernels::launch_moe_reduce_latent_f32(
          d_exp_partial_, d_routed_lat_, TB, topk, c.moe.expert_latent_dim, compute_stream_);

      // Latent RMSNorm -> up_proj (768 -> 3072) -> write (routed_out + shared_out)
      kernels::launch_rmsnorm_f32(
          d_routed_lat_, bw.moe.routed_norm, d_routed_norm_, TB,
          c.moe.expert_latent_dim, c.norm_eps, compute_stream_);
      launch_linear_weight_f32(bw.moe.routed_up_proj, d_routed_norm_, d_routed_out_, TB, compute_stream_);
      kernels::launch_wide_resid_write_f32(
          d_streams_, d_routed_out_, d_shared_out_,
          bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit,
          TB, H, num_res, max_forget, compute_stream_);
    } else {
      // Non-MoE block (mixer only or mixer + Dense FFN)
      kernels::launch_wide_resid_read_rmsnorm_f32(
          d_streams_, bw.attn_conn.read_logit, bw.attn_norm, d_x_attn_,
          TB, H, num_res, c.norm_eps, compute_stream_);
      if (bw.spec.mixer == MixerType::GDP) {
        run_gdp_block_batch(bw, d_x_attn_, d_mixer_out_, TB, save_gdp_snaps);
      } else {
        run_dsa_block_batch(bw.dsa, bw.spec.dsa_idx, base_pos, TB, d_x_attn_, d_mixer_out_, false);
      }
      kernels::launch_wide_resid_write_f32(
          d_streams_, d_mixer_out_, nullptr,
          bw.attn_conn.write_logit, bw.attn_conn.retention_logit,
          TB, H, num_res, max_forget, compute_stream_);

      if (bw.spec.ffn == FfnType::Dense) {
        kernels::launch_wide_resid_read_rmsnorm_f32(
            d_streams_, bw.ffn_conn.read_logit, bw.ffn_norm, d_x_ffn_,
            TB, H, num_res, c.norm_eps, compute_stream_);
        launch_linear_weight_f32(bw.dense_ffn.w1, d_x_ffn_, d_ffn_mid_, TB, compute_stream_);
        kernels::launch_clamped_relu2_f32(
            d_ffn_mid_, d_ffn_mid_, static_cast<std::size_t>(TB) * c.hidden_dim, clamp, compute_stream_);
        launch_linear_weight_f32(bw.dense_ffn.w2, d_ffn_mid_, d_shared_out_, TB, compute_stream_);
        kernels::launch_wide_resid_write_f32(
            d_streams_, d_shared_out_, nullptr,
            bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit,
            TB, H, num_res, max_forget, compute_stream_);
      }
    }

    // Optional Patchscopes / SelfIE single-token RMS-matched residual injection
    if (patch != nullptr && patch->d_unit_vec != nullptr && patch->block_idx == b_idx &&
        patch->tok_slot >= 0 && patch->tok_slot < TB) {
      patch_wide_resid_rms_matched_f32_kernel<<<1, 256, 0, compute_stream_>>>(
          d_streams_, patch->d_unit_vec, patch->tok_slot, H, num_res, patch->scale, patch->blend);
    }

    // Live Affect Lab 3-stream Wide Residual steering hook (0% overhead when inactive!)
    if (has_active_steering_ && steer_block_active_[static_cast<std::size_t>(b_idx)]) {
      const dim3 sgrid((H + 255) / 256, TB);
      const float* blk_delta =
          d_steer_table_ + static_cast<std::size_t>(b_idx) * static_cast<std::size_t>(num_res) * H;
      add_wide_resid_steering_f32_kernel<<<sgrid, 256, 0, compute_stream_>>>(
          d_streams_, blk_delta, H, num_res);
    }

    // Directional Ablation hook for negative pinned Xenobrane Sculpt concepts (0% overhead when inactive!)
    if (has_active_steering_ && active_ablate_count_ > 0 &&
        b_idx < static_cast<int>(ablate_block_mask_.size()) &&
        ablate_block_mask_[static_cast<std::size_t>(b_idx)] != 0u) {
      ablate_wide_resid_dirs_f32_kernel<<<TB, 256, 0, compute_stream_>>>(
          d_streams_, d_ablate_vecs_, d_ablate_betas_, d_ablate_smasks_,
          ablate_block_mask_[static_cast<std::size_t>(b_idx)],
          active_ablate_count_, H, num_res);
    }

    // Optional single-block FP32 residual extraction (for Affect Lab contrastive extraction)
    if (capture_extract_block == b_idx) {
      capture_wide_resid_extract_f32_kernel<<<(H + 255) / 256, 256, 0, compute_stream_>>>(
          d_streams_, spine_.wide_readout_logit(), d_extract_buf_, TB - 1, 0, H, num_res);
    }

    // Live multi-depth ITAP / Xenobrane tap capture (default 8-layer full-model stack, up to 40 blocks)
    if (capture_live_taps || capture_extract_all_taps) {
      const int n_live = static_cast<int>(tap_blocks_.size());
      for (int ti = 0; ti < n_live; ++ti) {
        if (b_idx == tap_blocks_[static_cast<std::size_t>(ti)]) {
          if (capture_live_taps) {
            const dim3 tgrid((H + 255) / 256, TB);
            capture_wide_resid_tap_bf16_kernel<<<tgrid, 256, 0, compute_stream_>>>(
                d_streams_, spine_.wide_readout_logit(), d_tap_buf_, ti, n_live, H, num_res);
          }
          if (capture_extract_all_taps && static_cast<std::size_t>(ti) < extract_buf_slots_) {
            capture_wide_resid_extract_f32_kernel<<<(H + 255) / 256, 256, 0, compute_stream_>>>(
                d_streams_, spine_.wide_readout_logit(), d_extract_buf_, TB - 1, ti, H, num_res);
          }
          break;
        }
      }
    }
    // Generic arbitrary-block pooled/trajectory extraction hook (0% overhead when inactive!)
    if (tap_cap != nullptr && tap_cap->blocks != nullptr) {
      const auto& req_blocks = *tap_cap->blocks;
      const int nb_all = static_cast<int>(all_blocks.size());
      const __nv_bfloat16* readout_ptr = nullptr;
      if (tap_cap->readout == TapReadoutMode::Final) {
        readout_ptr = spine_.wide_readout_logit();
      } else if (tap_cap->readout == TapReadoutMode::NextBlock) {
        readout_ptr = (b_idx + 1 < nb_all) ? all_blocks[static_cast<std::size_t>(b_idx + 1)].attn_conn.read_logit
                                           : spine_.wide_readout_logit();
      }
      for (std::size_t ti = 0; ti < req_blocks.size(); ++ti) {
        if (b_idx == req_blocks[ti]) {
          if (tap_cap->accum_buf != nullptr && tap_cap->tok_end > tap_cap->tok_start) {
            accumulate_wide_resid_f32_kernel<<<(H + 255) / 256, 256, 0, compute_stream_>>>(
                d_streams_, readout_ptr, tap_cap->accum_buf,
                tap_cap->tok_start, tap_cap->tok_end, static_cast<int>(ti), H, num_res);
          }
          if (tap_cap->traj_buf != nullptr && tap_cap->traj_total_tokens > 0) {
            const dim3 tgrid((H + 255) / 256, TB);
            capture_wide_resid_traj_bf16_kernel<<<tgrid, 256, 0, compute_stream_>>>(
                d_streams_, readout_ptr, tap_cap->traj_buf,
                static_cast<int>(ti), tap_cap->traj_base_pos, tap_cap->traj_total_tokens, H, num_res);
          }
        }
      }
      if (tap_cap->stop_after_block >= 0 && b_idx == tap_cap->stop_after_block) {
        break;
      }
    }
  }

  // 3. Final wide-residual readout + RMSNorm (ALWAYS compute d_final_h_[0..TB-1] when MTP is active!)
  const bool need_logits = (host_logits_out != nullptr) || (host_argmax_out != nullptr);
  const bool need_final_h =
      need_logits || (tap_cap == nullptr && opts_.spec_mtp && spine_.mtp().loaded);
  if (need_final_h) {
    kernels::launch_wide_resid_read_rmsnorm_f32(
        d_streams_, spine_.wide_readout_logit(), spine_.final_norm(), d_final_h_,
        TB, H, num_res, c.norm_eps, compute_stream_);
  }
  if (need_logits) {
    const int lm_t = last_token_logits_only ? 1 : TB;
    const float* lm_in =
        last_token_logits_only ? (d_final_h_ + static_cast<std::size_t>(TB - 1) * H) : d_final_h_;
    launch_linear_weight_f32(spine_.lm_head(), lm_in, d_logits_, lm_t, compute_stream_);
    if (host_logits_out != nullptr) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          host_logits_out, d_logits_,
          static_cast<std::size_t>(lm_t) * static_cast<std::size_t>(c.vocab_size) * sizeof(float),
          cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (host_argmax_out != nullptr) {
      for (int t = 0; t < lm_t; ++t) {
        kernels::launch_argmax_f32(
            d_logits_ + static_cast<std::size_t>(t) * c.vocab_size,
            d_argmax_id_ + t, c.vocab_size, compute_stream_);
      }
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          h_argmax_id_, d_argmax_id_, static_cast<std::size_t>(lm_t) * sizeof(std::int32_t),
          cudaMemcpyDeviceToHost, compute_stream_));
    }
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    if (host_argmax_out != nullptr) {
      for (int t = 0; t < lm_t; ++t) host_argmax_out[t] = h_argmax_id_[t];
    }
  } else {
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
  }
  seq_len_ += TB;
}

void NemoChonkRuntime::forward_one_token(
    std::int32_t token_id, float* host_logits_out, std::int32_t* host_argmax_out) {
  forward_batch_tokens(&token_id, 1, host_logits_out, host_argmax_out, false, false);
}

void NemoChonkRuntime::run_mtp_batch(
    const std::int32_t* token_ids, const float* d_prev_h, int TB,
    int mtp_base_pos, float* d_out_h,
    float* host_logits_out, std::int32_t* host_argmax_out,
    bool need_last_logits) {
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  if (TB <= 0 || TB > kMaxBatch) {
    throw std::runtime_error("NemoChonkRuntime::run_mtp_batch: TB must be in 1..4");
  }
  ensure_kv_capacity(static_cast<std::size_t>(mtp_base_pos + TB));
  const auto& c = manifest_.config;
  const auto& mtp = spine_.mtp();
  const int H = c.dim;
  const int topk = c.moe.num_experts_per_tok;
  const float clamp = c.squared_relu_tanh_clamp_scale;
  const bool allow_r1 = (opts_.sidecar_device >= 0);

  // 1. Megatron MTP input projection: cat(norm_e(embed(tok)), norm_h(prev_h)) @ mtp_linear.T
  embed_tokens_to_gpu(token_ids, TB, d_embed_);
  kernels::launch_rmsnorm_f32(d_embed_, mtp.norm_e, d_x_attn_, TB, H, c.norm_eps, compute_stream_);
  kernels::launch_rmsnorm_f32(d_prev_h, mtp.norm_h, d_x_ffn_, TB, H, c.norm_eps, compute_stream_);
  const dim3 cat_grid((2 * H + 255) / 256, TB);
  pack_mtp_cat_f32_kernel<<<cat_grid, 256, 0, compute_stream_>>>(d_x_attn_, d_x_ffn_, d_mtp_cat_, H);
  launch_linear_weight_f32(mtp.mtp_linear, d_mtp_cat_, d_mtp_res_, TB, compute_stream_);

  // 2. Single-stream MTP decoder layer (Sparse MQA + Shortcut Latent MoE)
  kernels::launch_rmsnorm_f32(d_mtp_res_, mtp.attn_norm, d_x_attn_, TB, H, c.norm_eps, compute_stream_);
  kernels::launch_rmsnorm_f32(
      d_mtp_res_, mtp.moe.shortcut_pre_norm, d_x_shortcut_, TB, H, c.norm_eps, compute_stream_);

  // Zero-stall shortcut routing on pre-attn x_shortcut
  launch_linear_weight_f32(mtp.moe.gate, d_x_shortcut_, d_router_logits_, TB, compute_stream_);
  kernels::launch_moe_sigmoid_bias_topk_f32(
      d_router_logits_, mtp.moe.router_biases, nullptr,
      d_topk_ids_, d_topk_weights_, TB, c.moe.num_experts, topk,
      c.moe.routed_scale, c.moe.router_bias_space, 0.0f, compute_stream_);
  LECHATON_CUDA_CHECK(cudaEventRecord(route_ready_ev_, compute_stream_));
  LECHATON_CUDA_CHECK(cudaStreamWaitEvent(copy_stream_, route_ready_ev_, 0));
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      h_topk_ids_, d_topk_ids_, static_cast<std::size_t>(TB * topk) * sizeof(int),
      cudaMemcpyDeviceToHost, copy_stream_));
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      h_topk_weights_, d_topk_weights_, static_cast<std::size_t>(TB * topk) * sizeof(float),
      cudaMemcpyDeviceToHost, copy_stream_));
  LECHATON_CUDA_CHECK(cudaEventRecord(meta_done_ev_, copy_stream_));

  // Enqueue down_proj + DSA + residual + shared_experts back-to-back while router D2H completes!
  launch_linear_weight_f32(mtp.moe.routed_down_proj, d_x_shortcut_, d_routed_in_, TB, compute_stream_);
  run_dsa_block_batch(mtp.dsa, 0, mtp_base_pos, TB, d_x_attn_, d_mixer_out_, /*is_mtp=*/true);
  kernels::launch_vec_add_f32(
      d_mtp_res_, d_mixer_out_, d_mtp_res_, static_cast<std::size_t>(TB) * H, compute_stream_);
  kernels::launch_rmsnorm_f32(d_mtp_res_, mtp.ffn_norm, d_x_ffn_, TB, H, c.norm_eps, compute_stream_);

  const int sh_inter = c.moe.expert_hidden_dim * c.moe.num_shared_experts;
  launch_linear_weight_f32(mtp.moe.shared_w1, d_x_ffn_, d_ffn_mid_, TB, compute_stream_);
  kernels::launch_clamped_relu2_f32(
      d_ffn_mid_, d_ffn_mid_, static_cast<std::size_t>(TB) * sh_inter, clamp, compute_stream_);
  launch_linear_weight_f32(mtp.moe.shared_w2, d_ffn_mid_, d_shared_out_, TB, compute_stream_);

  LECHATON_CUDA_CHECK(cudaEventSynchronize(meta_done_ev_));

  std::vector<std::pair<int, int>> unique_req;
  std::vector<kernels::IndexedExpertRun> unique_runs;
  unique_req.reserve(static_cast<std::size_t>(TB * topk));
  unique_runs.reserve(static_cast<std::size_t>(TB * topk));
  const int mtp_moe_idx = c.num_moe_layers;
  if (TB == 1) {
    for (int k = 0; k < topk; ++k) {
      unique_req.emplace_back(mtp_moe_idx, h_topk_ids_[k]);
    }
  } else {
    for (int t = 0; t < TB; ++t) {
      for (int k = 0; k < topk; ++k) {
        const int flat = t * topk + k;
        const int eid = h_topk_ids_[flat];
        const float w = h_topk_weights_[flat];
        int found = -1;
        for (int u = 0; u < static_cast<int>(unique_req.size()); ++u) {
          if (unique_req[static_cast<std::size_t>(u)].second == eid) {
            found = u;
            break;
          }
        }
        if (found < 0) {
          unique_req.emplace_back(mtp_moe_idx, eid);
          kernels::IndexedExpertRun r{};
          r.count = 1;
          r.tok_ids[0] = t;
          r.out_slots[0] = flat;
          r.weights[0] = w;
          unique_runs.push_back(r);
        } else {
          auto& r = unique_runs[static_cast<std::size_t>(found)];
          const int ci = r.count++;
          r.tok_ids[ci] = t;
          r.out_slots[ci] = flat;
          r.weights[ci] = w;
        }
      }
    }
  }

  BatchAcquirePlan plan;
  cache_->begin_acquire_batch(unique_req, plan, copy_stream_, true, allow_r1);

  dispatch_fused_moe_experts(
      plan.hit_indices, TB, plan, h_topk_weights_, unique_runs,
      d_routed_in_, d_exp_act_, d_exp_partial_,
      c.moe.expert_latent_dim, c.moe.expert_hidden_dim, clamp, compute_stream_);

  cache_->finish_acquire_batch(plan, copy_stream_);
  if (plan.any_h2d_queued) {
    LECHATON_CUDA_CHECK(cudaEventRecord(copy_done_ev_, copy_stream_));
    LECHATON_CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, copy_done_ev_, 0));
  }
  dispatch_fused_moe_experts(
      plan.miss_indices, TB, plan, h_topk_weights_, unique_runs,
      d_routed_in_, d_exp_act_, d_exp_partial_,
      c.moe.expert_latent_dim, c.moe.expert_hidden_dim, clamp, compute_stream_);

  kernels::launch_moe_reduce_latent_f32(
      d_exp_partial_, d_routed_lat_, TB, topk, c.moe.expert_latent_dim, compute_stream_);
  kernels::launch_rmsnorm_f32(
      d_routed_lat_, mtp.moe.routed_norm, d_routed_norm_, TB,
      c.moe.expert_latent_dim, c.norm_eps, compute_stream_);
  launch_linear_weight_f32(mtp.moe.routed_up_proj, d_routed_norm_, d_routed_out_, TB, compute_stream_);
  kernels::launch_vec_add_f32(
      d_routed_out_, d_shared_out_, d_shared_out_, static_cast<std::size_t>(TB) * H, compute_stream_);
  kernels::launch_vec_add_f32(
      d_mtp_res_, d_shared_out_, d_mtp_res_, static_cast<std::size_t>(TB) * H, compute_stream_);

  // Final MTP norm -> optional shared LM head on LAST token ONLY!
  kernels::launch_rmsnorm_f32(d_mtp_res_, mtp.final_norm, d_out_h, TB, H, c.norm_eps, compute_stream_);
  if (need_last_logits) {
    const float* last_h = d_out_h + static_cast<std::size_t>(TB - 1) * static_cast<std::size_t>(H);
    launch_linear_weight_f32(spine_.lm_head(), last_h, d_logits_, 1, compute_stream_);
    if (host_logits_out != nullptr) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          host_logits_out, d_logits_, static_cast<std::size_t>(c.vocab_size) * sizeof(float),
          cudaMemcpyDeviceToHost, compute_stream_));
    }
    if (host_argmax_out != nullptr) {
      kernels::launch_argmax_f32(d_logits_, d_argmax_id_, c.vocab_size, compute_stream_);
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          h_argmax_id_, d_argmax_id_, sizeof(std::int32_t),
          cudaMemcpyDeviceToHost, compute_stream_));
    }
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
    if (host_argmax_out != nullptr) *host_argmax_out = *h_argmax_id_;
  }
}

void NemoChonkRuntime::prefill(
    const std::vector<std::int32_t>& prompt_ids, float* host_last_logits) {
  if (prompt_ids.empty()) return;
  ensure_kv_capacity(static_cast<std::size_t>(seq_len_) + prompt_ids.size());
  const int N = static_cast<int>(prompt_ids.size());
  const int H = manifest_.config.dim;
  const bool prime_mtp = (opts_.spec_mtp && spine_.mtp().loaded);

  int pos = 0;
  while (pos < N) {
    const int tb = std::min(kMaxBatch, N - pos);
    const bool is_last_batch = (pos + tb == N);
    forward_batch_tokens(
        prompt_ids.data() + pos, tb,
        is_last_batch ? host_last_logits : nullptr,
        nullptr,
        /*save_gdp_snaps=*/false,
        /*last_token_logits_only=*/true);
    if (prime_mtp) {
      const int mtp_n = std::min(tb, N - 1 - pos);
      if (mtp_n > 0) {
        run_mtp_batch(
            prompt_ids.data() + pos + 1, d_final_h_, mtp_n, /*mtp_base_pos=*/pos,
            d_mtp_h_, nullptr, nullptr, /*need_last_logits=*/false);
      }
      if (is_last_batch) {
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            d_last_h_, d_final_h_ + static_cast<std::size_t>(tb - 1) * H,
            static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
      }
    }
    pos += tb;
  }
}

DecisionBatchResult NemoChonkRuntime::score_decision_batch(
    const std::vector<std::int32_t>& prefix_tokens,
    const std::vector<DecisionQuestionTokens>& questions,
    bool reuse_prefix,
    const std::function<bool(int, int)>& on_progress) {
  DecisionBatchResult res;
  res.prefix_tokens = static_cast<int>(prefix_tokens.size());
  res.questions.resize(questions.size());
  if (prefix_tokens.empty()) {
    throw std::invalid_argument("score_decision_batch: prefix_tokens must be non-empty");
  }
  std::size_t max_suffix = 0;
  for (const auto& q : questions) {
    max_suffix = std::max(max_suffix, q.suffix_tokens.size());
  }
  if (prefix_tokens.size() + max_suffix > opts_.max_ctx) {
    throw std::invalid_argument("score_decision_batch: prompt exceeds max_ctx");
  }

  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  const auto& c = manifest_.config;
  const int H = c.dim;
  const int V = c.vocab_size;
  const int P = static_cast<int>(prefix_tokens.size());
  const bool prime_mtp = (opts_.spec_mtp && spine_.mtp().loaded);

  auto score_logits = [&](const float* logits_ptr, const DecisionQuestionTokens& q) {
    DecisionQuestionResult qr;
    qr.suffix_tokens = static_cast<int>(q.suffix_tokens.size());
    float max_all = -std::numeric_limits<float>::infinity();
    for (int v = 0; v < V; ++v) {
      if (logits_ptr[v] > max_all) max_all = logits_ptr[v];
    }
    double sum_all = 0.0;
    for (int v = 0; v < V; ++v) {
      sum_all += std::exp(static_cast<double>(logits_ptr[v] - max_all));
    }
    qr.full_logsumexp = static_cast<double>(max_all) + std::log(std::max(sum_all, 1e-300));

    qr.option_logits.reserve(q.option_token_ids.size());
    for (const auto& ids : q.option_token_ids) {
      if (ids.empty()) {
        qr.option_logits.push_back(-std::numeric_limits<float>::infinity());
        continue;
      }
      if (ids.size() == 1) {
        const std::int32_t tid = ids[0];
        qr.option_logits.push_back(
            (tid >= 0 && tid < V) ? logits_ptr[tid] : -std::numeric_limits<float>::infinity());
        continue;
      }
      float m = -std::numeric_limits<float>::infinity();
      for (std::int32_t tid : ids) {
        if (tid >= 0 && tid < V && logits_ptr[tid] > m) m = logits_ptr[tid];
      }
      if (!std::isfinite(m)) {
        qr.option_logits.push_back(-std::numeric_limits<float>::infinity());
        continue;
      }
      double s = 0.0;
      for (std::int32_t tid : ids) {
        if (tid >= 0 && tid < V) s += std::exp(static_cast<double>(logits_ptr[tid] - m));
      }
      qr.option_logits.push_back(static_cast<float>(static_cast<double>(m) + std::log(std::max(s, 1e-300))));
    }
    return qr;
  };

  const auto tp0 = std::chrono::steady_clock::now();
  if (!reuse_prefix) {
    // True no-reuse ground-truth path: prefill full `prefix + suffix` from scratch per question!
    res.reused_prefix_tokens = 0;
    res.prefix_ms = 0.0;
    const auto tq0 = std::chrono::steady_clock::now();
    std::vector<float> q_logits(static_cast<std::size_t>(V));
    std::vector<std::int32_t> full;
    for (std::size_t qi = 0; qi < questions.size(); ++qi) {
      const auto& q = questions[qi];
      full.clear();
      full.reserve(prefix_tokens.size() + q.suffix_tokens.size());
      full.insert(full.end(), prefix_tokens.begin(), prefix_tokens.end());
      full.insert(full.end(), q.suffix_tokens.begin(), q.suffix_tokens.end());
      reset_state();
      ensure_kv_capacity(full.size());
      const int F = static_cast<int>(full.size());
      int fpos = 0;
      while (fpos < F) {
        const int tb = std::min(kMaxBatch, F - fpos);
        const bool is_last = (fpos + tb == F);
        forward_batch_tokens(
            full.data() + fpos, tb,
            is_last ? q_logits.data() : nullptr,
            nullptr,
            /*save_gdp_snaps=*/false,
            /*last_token_logits_only=*/true);
        fpos += tb;
        if (on_progress && !on_progress(fpos, F)) {
          res.cancelled = true;
          return res;
        }
      }
      res.questions[qi] = score_logits(q_logits.data(), q);
    }
    const auto tq1 = std::chrono::steady_clock::now();
    res.questions_ms = std::chrono::duration<double, std::milli>(tq1 - tq0).count();
    return res;
  }

  const bool exact_hit =
      prefix_snap_valid_ && seq_len_ == P &&
      prefix_snap_tokens_ == prefix_tokens &&
      static_cast<int>(prefix_snap_logits_.size()) == V &&
      (!prime_mtp || prefix_snap_mtp_primed_);

  if (exact_hit) {
    ensure_kv_capacity(static_cast<std::size_t>(P) + max_suffix);
    res.reused_prefix_tokens = P;
  } else {
    reset_state();
    ensure_kv_capacity(static_cast<std::size_t>(P) + max_suffix);
    prefix_snap_logits_.resize(static_cast<std::size_t>(V));
    int pos = 0;
    while (pos < P) {
      const int tb = std::min(kMaxBatch, P - pos);
      const bool is_last = (pos + tb == P);
      forward_batch_tokens(
          prefix_tokens.data() + pos, tb,
          is_last ? prefix_snap_logits_.data() : nullptr,
          nullptr,
          /*save_gdp_snaps=*/false,
          /*last_token_logits_only=*/true);
      if (prime_mtp) {
        const int mtp_n = std::min(tb, P - 1 - pos);
        if (mtp_n > 0) {
          run_mtp_batch(
              prefix_tokens.data() + pos + 1, d_final_h_, mtp_n, /*mtp_base_pos=*/pos,
              d_mtp_h_, nullptr, nullptr, /*need_last_logits=*/false);
        }
        if (is_last) {
          LECHATON_CUDA_CHECK(cudaMemcpyAsync(
              d_last_h_, d_final_h_ + static_cast<std::size_t>(tb - 1) * H,
              static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
          LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        }
      }
      pos += tb;
      if (on_progress && !on_progress(pos, P)) {
        res.cancelled = true;
        return res;
      }
    }
    save_decision_prefix_snap();
    prefix_snap_tokens_ = prefix_tokens;
    prefix_snap_valid_ = true;
    prefix_snap_mtp_primed_ = prime_mtp;
    res.reused_prefix_tokens = 0;
  }
  const auto tp1 = std::chrono::steady_clock::now();
  res.prefix_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  const auto tq0 = std::chrono::steady_clock::now();
  std::vector<float> q_logits(static_cast<std::size_t>(V));
  bool dirty_state = false;
  for (std::size_t qi = 0; qi < questions.size(); ++qi) {
    const auto& q = questions[qi];
    if (q.suffix_tokens.empty()) {
      res.questions[qi] = score_logits(prefix_snap_logits_.data(), q);
      continue;
    }
    if (dirty_state) {
      restore_decision_prefix_snap();
      seq_len_ = P;
      dirty_state = false;
    }
    const int S = static_cast<int>(q.suffix_tokens.size());
    int spos = 0;
    while (spos < S) {
      const int tb = std::min(kMaxBatch, S - spos);
      const bool is_last = (spos + tb == S);
      forward_batch_tokens(
          q.suffix_tokens.data() + spos, tb,
          is_last ? q_logits.data() : nullptr,
          nullptr,
          /*save_gdp_snaps=*/false,
          /*last_token_logits_only=*/true);
      spos += tb;
      dirty_state = true;
      if (on_progress && !on_progress(P + spos, P + S)) {
        restore_decision_prefix_snap();
        seq_len_ = P;
        res.cancelled = true;
        return res;
      }
    }
    res.questions[qi] = score_logits(q_logits.data(), q);
  }

  // Leave exact prefix state restored at seq_len_ == P so consecutive `/v1/decisions` or
  // the immediately following `generate()` reuses the prefix with zero double-prefill!
  if (dirty_state) {
    restore_decision_prefix_snap();
    seq_len_ = P;
  }
  const auto tq1 = std::chrono::steady_clock::now();
  res.questions_ms = std::chrono::duration<double, std::milli>(tq1 - tq0).count();
  return res;
}

PeakDecodeResult NemoChonkRuntime::decode_patchscope(
    const std::vector<std::int32_t>& prefix_ids,
    std::int32_t placeholder_id,
    const std::vector<std::int32_t>& suffix_ids,
    const std::vector<float>& residual_vec,
    int inject_block,
    int max_new_tokens,
    float patch_scale,
    float patch_blend,
    std::int32_t eos_id,
    std::int32_t newline_id,
    std::int32_t think_open_id) {
  PeakDecodeResult res{};
  const auto& c = manifest_.config;
  const int H = c.dim;
  const int V = c.vocab_size;
  const int nb = static_cast<int>(spine_.blocks().size());
  if (static_cast<int>(residual_vec.size()) != H || prefix_ids.empty() || max_new_tokens <= 0) {
    return res;
  }

  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));
  if (!d_patch_vec_) {
    LECHATON_CUDA_CHECK(cudaMalloc(&d_patch_vec_, static_cast<std::size_t>(H) * sizeof(float)));
  }

  // Normalize residual vector to exact unit-RMS so per-stream RMS matching stays exact
  std::vector<float> unit_v(static_cast<std::size_t>(H), 0.0f);
  double sq = 0.0;
  for (int i = 0; i < H; ++i) {
    const float v = std::isfinite(residual_vec[static_cast<std::size_t>(i)]) ? residual_vec[static_cast<std::size_t>(i)] : 0.0f;
    unit_v[static_cast<std::size_t>(i)] = v;
    sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const float rms = std::sqrt(static_cast<float>(sq / static_cast<double>(H)) + 1e-8f);
  const float inv_rms = 1.0f / rms;
  for (int i = 0; i < H; ++i) unit_v[static_cast<std::size_t>(i)] *= inv_rms;
  LECHATON_CUDA_CHECK(cudaMemcpyAsync(
      d_patch_vec_, unit_v.data(), static_cast<std::size_t>(H) * sizeof(float),
      cudaMemcpyHostToDevice, compute_stream_));

  // RAII guard: suppress live ITAP taps & Affect Lab steering during Patchscopes decoding
  struct ProbeGuard {
    bool& steer;
    bool& sup_tap;
    bool prev_steer;
    bool prev_tap;
    ProbeGuard(bool& s, bool& t) : steer(s), sup_tap(t), prev_steer(s), prev_tap(t) {
      steer = false;
      sup_tap = true;
    }
    ~ProbeGuard() {
      steer = prev_steer;
      sup_tap = prev_tap;
    }
  } guard(has_active_steering_, suppress_taps_);

  const int P = static_cast<int>(prefix_ids.size());
  const int S = static_cast<int>(suffix_ids.size());
  const std::size_t total_needed =
      static_cast<std::size_t>(P + 1 + S + max_new_tokens + 4);

  const auto tp0 = std::chrono::steady_clock::now();
  const bool exact_hit =
      prefix_snap_valid_ && seq_len_ == P && prefix_snap_tokens_ == prefix_ids;
  if (exact_hit) {
    ensure_kv_capacity(total_needed);
    res.reused_prefix = true;
  } else {
    reset_state();
    ensure_kv_capacity(total_needed);
    int pos = 0;
    while (pos < P) {
      const int tb = std::min(kMaxBatch, P - pos);
      forward_batch_tokens(
          prefix_ids.data() + pos, tb, nullptr, nullptr,
          /*save_gdp_snaps=*/false, /*last_token_logits_only=*/true);
      pos += tb;
    }
    save_decision_prefix_snap();
    prefix_snap_tokens_ = prefix_ids;
    prefix_snap_logits_.clear();
    prefix_snap_valid_ = true;
    prefix_snap_mtp_primed_ = false;
    res.reused_prefix = false;
  }
  const auto tp1 = std::chrono::steady_clock::now();
  res.prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

  const auto td0 = std::chrono::steady_clock::now();
  ResidualPatch patch{};
  patch.block_idx = std::clamp(inject_block, -1, nb - 1);
  patch.tok_slot = 0;
  patch.d_unit_vec = d_patch_vec_;
  patch.scale = std::clamp(patch_scale, 0.1f, 4.0f);
  patch.blend = std::clamp(patch_blend, 0.05f, 1.0f);

  const bool ban_think = (think_open_id >= 0 && think_open_id < V);
  std::vector<float> logits(ban_think ? static_cast<std::size_t>(V) : 0);
  auto pick_greedy = [&](std::int32_t gpu_argmax) -> std::int32_t {
    if (!ban_think) return gpu_argmax;
    logits[static_cast<std::size_t>(think_open_id)] = -1e30f;
    int best = 0;
    float best_v = logits[0];
    for (int v = 1; v < V; ++v) {
      if (logits[static_cast<std::size_t>(v)] > best_v) {
        best_v = logits[static_cast<std::size_t>(v)];
        best = v;
      }
    }
    return best;
  };

  // 1. Run the single patched placeholder token
  std::int32_t next_tok = eos_id;
  forward_batch_tokens(
      &placeholder_id, 1,
      (S == 0 && ban_think) ? logits.data() : nullptr,
      (S == 0 && !ban_think) ? &next_tok : nullptr,
      /*save_gdp_snaps=*/false, /*last_token_logits_only=*/true,
      /*capture_extract_block=*/-1, /*capture_extract_all_taps=*/false,
      /*tap_cap=*/nullptr, &patch);
  if (S == 0 && ban_think) next_tok = pick_greedy(next_tok);

  // 2. Run suffix tokens after the patched token
  int spos = 0;
  while (spos < S) {
    const int tb = std::min(kMaxBatch, S - spos);
    const bool is_last = (spos + tb == S);
    forward_batch_tokens(
        suffix_ids.data() + spos, tb,
        (is_last && ban_think) ? logits.data() : nullptr,
        (is_last && !ban_think) ? &next_tok : nullptr,
        /*save_gdp_snaps=*/false, /*last_token_logits_only=*/true);
    spos += tb;
  }
  if (S > 0 && ban_think) next_tok = pick_greedy(next_tok);

  // 3. Greedy short concept phrase decode (stops on EOS or newline)
  res.token_ids.reserve(static_cast<std::size_t>(max_new_tokens));
  for (int step = 0; step < max_new_tokens; ++step) {
    if (next_tok == eos_id || (newline_id >= 0 && next_tok == newline_id && !res.token_ids.empty())) {
      break;
    }
    res.token_ids.push_back(next_tok);
    if (step + 1 >= max_new_tokens) break;
    std::int32_t arg = eos_id;
    forward_batch_tokens(
        &next_tok, 1,
        ban_think ? logits.data() : nullptr,
        ban_think ? nullptr : &arg,
        /*save_gdp_snaps=*/false, /*last_token_logits_only=*/true);
    next_tok = pick_greedy(arg);
  }

  // Restore cached SelfIE prefix state so the next hover peak decode hits prefix cache in <1 ms!
  restore_decision_prefix_snap();
  seq_len_ = P;

  const auto td1 = std::chrono::steady_clock::now();
  res.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
  return res;
}

std::vector<std::int32_t> NemoChonkRuntime::generate(
    const std::vector<std::int32_t>& prompt_ids,
    int max_new_tokens,
    const kernels::SamplingParams& sampling,
    std::int32_t eos_id,
    const std::function<bool(std::int32_t)>& on_token,
    GenerateStats* out_stats,
    const std::function<void(int, int)>& on_prefill,
    const BranchSteerOptions* branch_steer) {
  if (prompt_ids.empty() || max_new_tokens <= 0) return {};
  LECHATON_CUDA_CHECK(cudaSetDevice(opts_.primary_device));

  struct BranchSteerGuard {
    NemoChonkRuntime* rt = nullptr;
    const BranchSteerOptions* opts = nullptr;
    bool prev_suppress = false;
    ~BranchSteerGuard() {
      if (rt) {
        rt->suppress_taps_ = prev_suppress;
        if (opts) rt->set_steering(opts->base_specs);
      }
    }
  } branch_guard{branch_steer ? this : nullptr, branch_steer, suppress_taps_};

  const bool suppress_prefill_taps = (branch_steer != nullptr && branch_steer->suppress_prefill_taps);
  if (branch_steer != nullptr) {
    set_steering(branch_steer->base_specs);
  }

  const auto& c = manifest_.config;
  const int H = c.dim;
  const int V = c.vocab_size;
  const bool greedy = (sampling.temperature <= 0.0f);
  const bool ban_think_open =
      (sampling.max_think_tokens == 0 && sampling.think_open_id >= 0 && sampling.think_open_id < V);
  const bool use_gpu_argmax = greedy && !ban_think_open;
  const bool use_spec =
      opts_.spec_mtp && spine_.mtp().loaded && opts_.mtp_steps > 0 && max_new_tokens > 1 &&
      !d_gdp_ssm_snaps_.empty() && d_gdp_ssm_snaps_[0] != nullptr;
  const int max_draft = std::clamp(opts_.mtp_steps, 1, kMaxBatch - 1);

  std::vector<float> logits(
      use_gpu_argmax ? 0 : static_cast<std::size_t>(use_spec ? kMaxBatch : 1) * static_cast<std::size_t>(V));
  std::mt19937_64 rng(sampling.seed);

  auto mask_logits_if_needed = [&](float* row) {
    if (ban_think_open) row[sampling.think_open_id] = -1e30f;
  };

  // Check if a hot decision/auto-think prefix snapshot matches `prompt_ids[0..P-1]`!
  int start_pos = 0;
  const int N = static_cast<int>(prompt_ids.size());
  const int P_snap = static_cast<int>(prefix_snap_tokens_.size());
  const bool reuse_hot_prefix =
      (branch_steer == nullptr) &&
      prefix_snap_valid_ && P_snap > 0 && P_snap <= N && seq_len_ == P_snap &&
      std::equal(prefix_snap_tokens_.begin(), prefix_snap_tokens_.end(), prompt_ids.begin()) &&
      (!use_spec || prefix_snap_mtp_primed_);
  if (reuse_hot_prefix) {
    // Consume the live GPU state (MTP decode will overwrite d_gdp_ssm_snaps_).
    prefix_snap_valid_ = false;
    prefix_snap_mtp_primed_ = false;
    start_pos = P_snap;
    ensure_kv_capacity(prompt_ids.size());
  } else {
    reset_state();
    ensure_kv_capacity(prompt_ids.size());
  }
  cache_->reset_stats();

  bool in_thinking = sampling.start_in_thinking;
  int think_tokens = 0;
  auto update_think = [&](std::int32_t tid) {
    if (tid == sampling.think_open_id) {
      in_thinking = true;
    } else if (tid == sampling.think_close_id) {
      in_thinking = false;
    } else if (in_thinking) {
      ++think_tokens;
    }
  };
  auto emit_tap_slot = [&](int slot, TapPhase phase, std::int32_t tok_id, int pos,
                           std::uint16_t spec_acc, std::uint16_t spec_w) {
    if (!tap_streamer_ || !tap_streamer_->has_listener()) return;
    const auto& cs = cache_->stats();
    const double tot = std::max<double>(1.0, static_cast<double>(cs.total_requests));
    const float l1_pct = static_cast<float>(100.0 * cs.l1_hits / tot);
    const __nv_bfloat16* ptr =
        d_tap_buf_ + static_cast<std::size_t>(slot) * tap_blocks_.size() * static_cast<std::size_t>(H);
    tap_streamer_->emit_device(
        ptr, compute_stream_, phase, tok_id, pos, spec_acc, spec_w,
        pack_tap_meta(sampling.temperature, in_thinking, l1_pct));
  };

  if (!suppress_prefill_taps && tap_streamer_ && tap_streamer_->has_listener()) {
    tap_streamer_->emit_tokens(TapPhase::Prefill, 0, prompt_ids);
  }

  const auto t0 = std::chrono::steady_clock::now();
  std::int32_t first_tok = 0;
  int last_tb = 1;
  {
    if (start_pos == N) {
      // 100% exact prefix hit (0 suffix tokens): sample directly from cached prefix logits!
      if (on_prefill) on_prefill(N, N);
      if (use_gpu_argmax) {
        int best = 0;
        float best_v = prefix_snap_logits_[0];
        for (int v = 1; v < V; ++v) {
          if (prefix_snap_logits_[static_cast<std::size_t>(v)] > best_v) {
            best_v = prefix_snap_logits_[static_cast<std::size_t>(v)];
            best = v;
          }
        }
        first_tok = best;
      } else {
        std::copy(prefix_snap_logits_.begin(), prefix_snap_logits_.end(), logits.begin());
        mask_logits_if_needed(logits.data());
        first_tok = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
      }
    } else {
      // Bridge MTP KV at position `start_pos - 1` when resuming from a hot prefix snapshot
      if (use_spec && start_pos > 0) {
        run_mtp_batch(
            prompt_ids.data() + start_pos, d_last_h_, 1, /*mtp_base_pos=*/start_pos - 1,
            d_mtp_h_, nullptr, nullptr, /*need_last_logits=*/false);
      }
      if (branch_steer != nullptr) {
        // 1) Prefill tokens [0..N-2] cleanly under original `base_specs` (suppressing prefill taps if requested)
        suppress_taps_ = suppress_prefill_taps;
        int pos = start_pos;
        const int pre_end = std::max(start_pos, N - 1);
        while (pos < pre_end) {
          const int tb = std::min(kMaxBatch, pre_end - pos);
          forward_batch_tokens(
              prompt_ids.data() + pos, tb, nullptr, nullptr,
              /*save_gdp_snaps=*/false, /*last_token_logits_only=*/true);
          if (use_spec) {
            const int mtp_n = std::min(tb, N - 1 - pos);
            if (mtp_n > 0) {
              run_mtp_batch(
                  prompt_ids.data() + pos + 1, d_final_h_, mtp_n, /*mtp_base_pos=*/pos,
                  d_mtp_h_, nullptr, nullptr, /*need_last_logits=*/false);
            }
          }
          pos += tb;
          if (on_prefill) on_prefill(pos, N);
        }
        // 2) Apply sculpted `branch_specs` at the exact paused branch token `N - 1`!
        suppress_taps_ = false;
        set_steering(branch_steer->branch_specs);
        last_tb = 1;
        forward_batch_tokens(
            prompt_ids.data() + (N - 1), 1,
            (!use_gpu_argmax) ? logits.data() : nullptr,
            (use_gpu_argmax) ? &first_tok : nullptr,
            /*save_gdp_snaps=*/false, /*last_token_logits_only=*/true);
        if (use_spec) {
          LECHATON_CUDA_CHECK(cudaMemcpyAsync(
              d_last_h_, d_final_h_,
              static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
          LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
        }
        if (on_prefill) on_prefill(N, N);
        if (!use_gpu_argmax) {
          mask_logits_if_needed(logits.data());
          first_tok = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
        }
        // 3) In impulse-only mode, release steering immediately after the branch token!
        if (branch_steer->impulse_only) {
          set_steering(branch_steer->base_specs);
        }
      } else {
        int pos = start_pos;
        while (pos < N) {
          const int tb = std::min(kMaxBatch, N - pos);
          last_tb = tb;
          const bool is_last_batch = (pos + tb == N);
          forward_batch_tokens(
              prompt_ids.data() + pos, tb,
              (!use_gpu_argmax && is_last_batch) ? logits.data() : nullptr,
              (use_gpu_argmax && is_last_batch) ? &first_tok : nullptr,
              /*save_gdp_snaps=*/false, /*last_token_logits_only=*/true);
          if (tap_streamer_ && tap_streamer_->has_listener()) {
            emit_tap_slot(tb - 1, TapPhase::Prefill, prompt_ids[static_cast<std::size_t>(pos + tb - 1)],
                          pos + tb - 1, 0, 0);
          }
          if (use_spec) {
            const int mtp_n = std::min(tb, N - 1 - pos);
            if (mtp_n > 0) {
              run_mtp_batch(
                  prompt_ids.data() + pos + 1, d_final_h_, mtp_n, /*mtp_base_pos=*/pos,
                  d_mtp_h_, nullptr, nullptr, /*need_last_logits=*/false);
            }
            if (is_last_batch) {
              LECHATON_CUDA_CHECK(cudaMemcpyAsync(
                  d_last_h_, d_final_h_ + static_cast<std::size_t>(tb - 1) * H,
                  static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
              LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
            }
          }
          pos += tb;
          if (on_prefill) on_prefill(pos, N);
        }
        if (!use_gpu_argmax) {
          mask_logits_if_needed(logits.data());
          first_tok = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
        }
      }
    }
  }
  const auto t1 = std::chrono::steady_clock::now();

  std::vector<std::int32_t> generated;
  generated.reserve(static_cast<std::size_t>(max_new_tokens));

  int mtp_drafted = 0;
  int mtp_accepted = 0;

  // Emit first token from prompt prefill
  generated.push_back(first_tok);
  update_think(first_tok);
  if (tap_streamer_ && tap_streamer_->has_listener()) {
    const std::int32_t one[1] = {first_tok};
    tap_streamer_->emit_tokens(TapPhase::Decode, seq_len_, one);
    emit_tap_slot(last_tb - 1, TapPhase::Decode, first_tok, seq_len_, 0, 1);
  }
  bool stop = (on_token && !on_token(first_tok)) || (first_tok == eos_id);
  std::int32_t tok_cur = first_tok;

  if (!use_spec) {
    while (!stop && static_cast<int>(generated.size()) < max_new_tokens) {
      const int cur_pos = seq_len_;
      if (sampling.max_think_tokens > 0 && in_thinking && think_tokens >= sampling.max_think_tokens &&
          sampling.think_close_id >= 0) {
        // Gracefully close thinking block once continuous budget is reached
        forward_batch_tokens(&tok_cur, 1, nullptr, nullptr, false, false);
        tok_cur = sampling.think_close_id;
      } else if (use_gpu_argmax) {
        forward_batch_tokens(&tok_cur, 1, nullptr, &tok_cur, false, false);
      } else {
        forward_batch_tokens(&tok_cur, 1, logits.data(), nullptr, false, false);
        mask_logits_if_needed(logits.data());
        tok_cur = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
      }
      generated.push_back(tok_cur);
      update_think(tok_cur);
      if (tap_streamer_ && tap_streamer_->has_listener()) {
        const std::int32_t one[1] = {tok_cur};
        tap_streamer_->emit_tokens(TapPhase::Decode, cur_pos + 1, one);
        emit_tap_slot(0, TapPhase::Decode, tok_cur, cur_pos + 1, 0, 1);
      }
      if ((on_token && !on_token(tok_cur)) || tok_cur == eos_id) break;
    }
  } else {
    // ── NATIVE LOSSLESS BATCHED-MTP SPECULATIVE DECODE LOOP ──────────────────────────────────
    std::int32_t pending_mtp_toks[kMaxBatch];
    pending_mtp_toks[0] = first_tok;
    int pending_mtp_n = 1;
    const float* pending_mtp_h = d_last_h_;
    int pending_mtp_pos = seq_len_ - 1;

    while (!stop && static_cast<int>(generated.size()) < max_new_tokens) {
      if (sampling.max_think_tokens > 0 && in_thinking && think_tokens >= sampling.max_think_tokens &&
          sampling.think_close_id >= 0) {
        // Flush pending MTP rows, advance backbone by tok_cur, and inject [/THINK] cleanly!
        const int cur_pos = seq_len_;
        run_mtp_batch(
            pending_mtp_toks, pending_mtp_h, pending_mtp_n, pending_mtp_pos,
            d_mtp_h_, nullptr, nullptr, /*need_last_logits=*/false);
        forward_batch_tokens(&tok_cur, 1, nullptr, nullptr, false, false);
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            d_last_h_, d_final_h_, static_cast<std::size_t>(H) * sizeof(float),
            cudaMemcpyDeviceToDevice, compute_stream_));
        LECHATON_CUDA_CHECK(cudaStreamSynchronize(compute_stream_));

        tok_cur = sampling.think_close_id;
        generated.push_back(tok_cur);
        update_think(tok_cur);
        if (tap_streamer_ && tap_streamer_->has_listener()) {
          const std::int32_t one[1] = {tok_cur};
          tap_streamer_->emit_tokens(TapPhase::Decode, cur_pos + 1, one);
          emit_tap_slot(0, TapPhase::Decode, tok_cur, cur_pos + 1, 0, 1);
        }
        if ((on_token && !on_token(tok_cur)) || tok_cur == eos_id) break;

        pending_mtp_toks[0] = tok_cur;
        pending_mtp_n = 1;
        pending_mtp_h = d_last_h_;
        pending_mtp_pos = seq_len_ - 1;
        continue;
      }

      const int rem_toks = max_new_tokens - static_cast<int>(generated.size());
      const int ctx_room = static_cast<int>(opts_.max_ctx) - seq_len_ - 1;
      const int K = std::min({max_draft, rem_toks - 1, ctx_room});

      if (K <= 0) {
        const int cur_pos = seq_len_;
        if (use_gpu_argmax) {
          forward_batch_tokens(&tok_cur, 1, nullptr, &tok_cur, false, false);
        } else {
          forward_batch_tokens(&tok_cur, 1, logits.data(), nullptr, false, false);
          mask_logits_if_needed(logits.data());
          tok_cur = kernels::sample_logits_host_f32(logits.data(), V, sampling, rng).token_id;
        }
        generated.push_back(tok_cur);
        update_think(tok_cur);
        if (tap_streamer_ && tap_streamer_->has_listener()) {
          const std::int32_t one[1] = {tok_cur};
          tap_streamer_->emit_tokens(TapPhase::Decode, cur_pos + 1, one);
          emit_tap_slot(0, TapPhase::Decode, tok_cur, cur_pos + 1, 0, 1);
        }
        if (on_token) on_token(tok_cur);
        break;
      }

      const int base_pos = seq_len_;
      ensure_kv_capacity(static_cast<std::size_t>(seq_len_ + 1 + K));
      std::int32_t draft[kMaxBatch];

      // 1a. Fused MTP refresh + first draft token `draft[0]` (TB = pending_mtp_n, LM head on last!)
      run_mtp_batch(
          pending_mtp_toks, pending_mtp_h, pending_mtp_n, pending_mtp_pos,
          d_mtp_h_, nullptr, &draft[0], /*need_last_logits=*/true);

      // 1b. Optional additional draft steps `k = 1 .. K - 1`
      if (K > 1) {
        LECHATON_CUDA_CHECK(cudaMemcpyAsync(
            d_mtp_prev_h_,
            d_mtp_h_ + static_cast<std::size_t>(pending_mtp_n - 1) * static_cast<std::size_t>(H),
            static_cast<std::size_t>(H) * sizeof(float), cudaMemcpyDeviceToDevice, compute_stream_));
        std::int32_t in_tok = draft[0];
        for (int k = 1; k < K; ++k) {
          std::int32_t d_tok = 0;
          run_mtp_batch(
              &in_tok, d_mtp_prev_h_, 1, (base_pos - 1) + k,
              d_mtp_h_, nullptr, &d_tok, /*need_last_logits=*/true);
          draft[k] = d_tok;
          if (k + 1 < K) {
            LECHATON_CUDA_CHECK(cudaMemcpyAsync(
                d_mtp_prev_h_, d_mtp_h_, static_cast<std::size_t>(H) * sizeof(float),
                cudaMemcpyDeviceToDevice, compute_stream_));
            in_tok = d_tok;
          }
        }
      }

      // 2. ONE batched target verification pass over [tok_cur, draft[0], ..., draft[K-1]] (TB = K+1)
      std::int32_t verify_in[kMaxBatch];
      verify_in[0] = tok_cur;
      for (int k = 0; k < K; ++k) verify_in[k + 1] = draft[k];
      const int TB = K + 1;

      std::int32_t verify_argmax[kMaxBatch]{};
      forward_batch_tokens(
          verify_in, TB,
          use_gpu_argmax ? nullptr : logits.data(),
          use_gpu_argmax ? verify_argmax : nullptr,
          /*save_gdp_snaps=*/true,
          /*last_token_logits_only=*/false);

      // 3. Mathematically lossless verification!
      std::vector<std::int32_t> accepted;
      if (use_gpu_argmax) {
        accepted.reserve(static_cast<std::size_t>(TB));
        bool all_ok = true;
        for (int k = 0; k < K; ++k) {
          if (verify_argmax[k] == draft[k]) {
            accepted.push_back(draft[k]);
          } else {
            accepted.push_back(verify_argmax[k]);
            all_ok = false;
            break;
          }
        }
        if (all_ok) {
          accepted.push_back(verify_argmax[K]);  // Bonus token!
        }
      } else {
        if (ban_think_open) {
          for (int t = 0; t < TB; ++t) {
            mask_logits_if_needed(logits.data() + static_cast<std::size_t>(t) * V);
          }
        }
        accepted = kernels::verify_speculative_lossless_f32(
            draft, nullptr, logits.data(), K, V, sampling, rng);
      }

      const int m = static_cast<int>(accepted.size());  // in [1 .. K+1]
      mtp_drafted += K;

      // 4. Emit accepted tokens + per-token ITAP/ITOK telemetry, truncating cleanly if think budget hit!
      int keep_m = 0;
      for (int i = 0; i < m; ++i) {
        const std::int32_t emitted = accepted[static_cast<std::size_t>(i)];
        generated.push_back(emitted);
        update_think(emitted);
        ++keep_m;
        if (tap_streamer_ && tap_streamer_->has_listener()) {
          const std::int32_t one[1] = {emitted};
          tap_streamer_->emit_tokens(TapPhase::Decode, base_pos + i + 1, one);
          emit_tap_slot(i, TapPhase::Decode, emitted, base_pos + i + 1,
                        static_cast<std::uint16_t>(m - 1), static_cast<std::uint16_t>(TB));
        }
        if ((on_token && !on_token(emitted)) || emitted == eos_id ||
            static_cast<int>(generated.size()) >= max_new_tokens) {
          stop = true;
          break;
        }
        if (sampling.max_think_tokens > 0 && in_thinking && think_tokens >= sampling.max_think_tokens &&
            sampling.think_close_id >= 0) {
          break;  // Rollback to `keep_m` and close [/THINK] cleanly at top of next iteration!
        }
      }
      mtp_accepted += std::max(0, keep_m - 1);
      if (stop) break;

      // 5. Instant O(1) rollback of target GDP state + queue fused MTP refresh/draft for next step!
      if (keep_m < TB) {
        rollback_gdp_to_snap(keep_m - 1);
      }
      seq_len_ = base_pos + keep_m;
      tok_cur = accepted[static_cast<std::size_t>(keep_m - 1)];

      pending_mtp_n = keep_m;
      for (int j = 0; j < keep_m; ++j) {
        pending_mtp_toks[j] = accepted[static_cast<std::size_t>(j)];
      }
      pending_mtp_h = d_final_h_;
      pending_mtp_pos = base_pos;
    }
  }
  const auto t2 = std::chrono::steady_clock::now();
  if (tap_streamer_ && tap_streamer_->has_listener()) {
    tap_streamer_->emit_idle(seq_len_);
  }

  if (out_stats) {
    out_stats->prompt_tokens = static_cast<int>(prompt_ids.size());
    out_stats->generated_tokens = static_cast<int>(generated.size());
    out_stats->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out_stats->decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out_stats->mtp_drafted = mtp_drafted;
    out_stats->mtp_accepted = mtp_accepted;
    out_stats->cache_stats = cache_->stats();
  }
  return generated;
}

}  // namespace lechaton
