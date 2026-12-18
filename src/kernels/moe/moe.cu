#include "kernels/moe/moe.h"

#include <cfloat>
#include <cmath>
#include <cstddef>

#include "kernels/common/mxfp4.cuh"

namespace lechaton::kernels {

namespace {

__device__ __forceinline__ float sigmoidf_moe(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// 1 block per token, 256 threads, supports up to 1024 experts (Nano/Flash have 512).
// Deterministic lower-expert-ID tie-breaking matching Mistral's Triton `_sigmoid_bias_topk_kernel`.
__global__ void moe_sigmoid_bias_topk_f32_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_biases,
    const std::uint8_t* __restrict__ residency_mask,
    int* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int num_experts, int topk, float routed_scale, int bias_on_logits, float sticky_bias) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  __shared__ float sm_scores[1024];
  __shared__ float sm_keys[1024];
  __shared__ float sm_best_val[8];
  __shared__ int sm_best_id[8];

  const float* row = logits + static_cast<std::size_t>(tok) * num_experts;
  for (int e = tid; e < num_experts; e += stride) {
    const float l = row[e];
    const float sc = sigmoidf_moe(l);
    const float b = (router_biases != nullptr) ? router_biases[e] : 0.0f;
    float key = (bias_on_logits ? l : sc) + b;
    if (residency_mask != nullptr && sticky_bias != 0.0f && residency_mask[e] != 0u) {
      key += sticky_bias;
    }
    if (isnan(key)) key = INFINITY;
    sm_scores[e] = sc;
    sm_keys[e] = key;
  }
  __syncthreads();

  int* ids_out = topk_ids + static_cast<std::size_t>(tok) * topk;
  float* w_out = topk_weights + static_cast<std::size_t>(tok) * topk;

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_warps = stride >> 5;

  float sum_w = 0.0f;
  for (int k = 0; k < topk; ++k) {
    float best_v = -FLT_MAX;
    int best_e = num_experts;
    for (int e = tid; e < num_experts; e += stride) {
      const float v = sm_keys[e];
      if (v > best_v || (v == best_v && e < best_e)) {
        best_v = v;
        best_e = e;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
      const int oe = __shfl_down_sync(0xffffffffu, best_e, off);
      if (ov > best_v || (ov == best_v && oe < best_e)) {
        best_v = ov;
        best_e = oe;
      }
    }
    if (lane == 0) {
      sm_best_val[warp] = best_v;
      sm_best_id[warp] = best_e;
    }
    __syncthreads();

    if (tid == 0) {
      float gv = -FLT_MAX;
      int ge = num_experts;
      for (int w = 0; w < n_warps; ++w) {
        if (sm_best_val[w] > gv || (sm_best_val[w] == gv && sm_best_id[w] < ge)) {
          gv = sm_best_val[w];
          ge = sm_best_id[w];
        }
      }
      ids_out[k] = ge;
      const float sw = sm_scores[ge];
      w_out[k] = sw;
      sum_w += sw;
      sm_keys[ge] = -FLT_MAX;
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float inv_sum = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
    for (int k = 0; k < topk; ++k) {
      w_out[k] *= inv_sum;
    }
  }
}

// Fused multi-expert w1 + clamped_relu2: grid = ((M + 3)/4, batch.count), per-expert tok_ids[e]!
template <int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_multi_w1_clamped_relu2_f32_kernel(
    MultiExpertBatch batch,
    const float* __restrict__ x_latent_all,
    float* __restrict__ act_multi,
    int M, int K,
    std::size_t w1_w_bytes,
    float clamp_scale, float inv_clamp_scale) {
  extern __shared__ __half2 sm_x2[];
  const int e = static_cast<int>(blockIdx.y);
  const int tok = batch.tok_ids[e];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(
      x_latent_all + static_cast<std::size_t>(tok) * static_cast<std::size_t>(K));
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  const std::uint8_t* w1_w = base;
  const std::uint8_t* w1_s = base + w1_w_bytes;
  const int n_blocks = K >> 5;

  const std::uint8_t* w_row = w1_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w1_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  const float v = mxfp4_dot_row_h2(w_row, s_row, sm_x2, n_blocks, lane);
  if (lane == 0) {
    act_multi[static_cast<std::size_t>(e) * static_cast<std::size_t>(M) + row] =
        clamped_relu2_val(v, clamp_scale, inv_clamp_scale);
  }
}

// Fused multi-expert w2: grid = ((latent_dim + 3)/4, batch.count) -> writes partial_y[e, row]
template <int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_multi_w2_f32_kernel(
    MultiExpertBatch batch,
    const float* __restrict__ act_multi,
    float* __restrict__ partial_y,
    int M, int K,
    std::size_t w2_w_off, std::size_t w2_s_off) {
  extern __shared__ __half2 sm_x2[];
  const int e = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(
      act_multi + static_cast<std::size_t>(e) * static_cast<std::size_t>(K));
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  const std::uint8_t* w2_w = base + w2_w_off;
  const std::uint8_t* w2_s = base + w2_s_off;
  const int n_blocks = K >> 5;

  const std::uint8_t* w_row = w2_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w2_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  const float val = mxfp4_dot_row_h2(w_row, s_row, sm_x2, n_blocks, lane) * batch.weights[e];
  if (lane == 0) {
    partial_y[static_cast<std::size_t>(batch.out_slots[e]) * static_cast<std::size_t>(M) + row] = val;
  }
}

// Indexed batched TB=1..4 expert w1 + clamped_relu2 (reads x_all[run.tok_ids[t]] directly into smem!)
template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_indexed_w1_clamped_relu2_f32_kernel(
    IndexedExpertRun run,
    const float* __restrict__ x_all,
    float* __restrict__ act_batch,
    int M, int K,
    std::size_t w1_w_bytes,
    float clamp_scale, float inv_clamp_scale) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const float2* x2 = reinterpret_cast<const float2*>(
        x_all + static_cast<std::size_t>(run.tok_ids[t]) * static_cast<std::size_t>(K));
    __half2* dst = sm_x2 + t * k2;
    for (int i = tid; i < k2; i += kThreads) {
      dst[i] = __float22half2_rn(x2[i]);
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(run.ptr);
  const int n_blocks = K >> 5;
  const std::uint8_t* w_row = base + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row =
      base + w1_w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);

  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      act_batch[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] =
          clamped_relu2_val(acc[t], clamp_scale, inv_clamp_scale);
    }
  }
}

// Indexed batched TB=1..4 expert w2: multiplies by run.weights[t] and writes partial_y[run.out_slots[t]]!
template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_indexed_w2_f32_kernel(
    IndexedExpertRun run,
    const float* __restrict__ act_batch,
    float* __restrict__ partial_y_all,
    int M, int K,
    std::size_t w2_w_off, std::size_t w2_s_off) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(act_batch);
  for (int i = tid; i < TB * k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(run.ptr);
  const int n_blocks = K >> 5;
  const std::uint8_t* w_row =
      base + w2_w_off + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row =
      base + w2_s_off + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);

  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      partial_y_all[static_cast<std::size_t>(run.out_slots[t]) * static_cast<std::size_t>(M) + row] =
          acc[t] * run.weights[t];
    }
  }
}

// Fused multi-expert shared TB=2..4 w1 + clamped_relu2: grid = ((M + 3)/4, batch.num_experts)
template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_multi_indexed_w1_clamped_relu2_f32_kernel(
    MultiIndexedBatch batch,
    const float* __restrict__ x_all,
    float* __restrict__ act_multi,
    int M, int K,
    std::size_t w1_w_bytes,
    float clamp_scale, float inv_clamp_scale) {
  extern __shared__ __half2 sm_x2[];
  const int e = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
#pragma unroll
  for (int t = 0; t < TB; ++t) {
    const float2* x2 = reinterpret_cast<const float2*>(
        x_all + static_cast<std::size_t>(batch.tok_ids[e][t]) * static_cast<std::size_t>(K));
    __half2* dst = sm_x2 + t * k2;
    for (int i = tid; i < k2; i += kThreads) {
      dst[i] = __float22half2_rn(x2[i]);
    }
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  const int n_blocks = K >> 5;
  const std::uint8_t* w_row = base + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row =
      base + w1_w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);

  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
    const std::size_t base_row = static_cast<std::size_t>(e) * static_cast<std::size_t>(TB);
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      act_multi[(base_row + static_cast<std::size_t>(t)) * static_cast<std::size_t>(M) + row] =
          clamped_relu2_val(acc[t], clamp_scale, inv_clamp_scale);
    }
  }
}

// Fused multi-expert shared TB=2..4 w2: grid = ((M + 3)/4, batch.num_experts)
template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_multi_indexed_w2_f32_kernel(
    MultiIndexedBatch batch,
    const float* __restrict__ act_multi,
    float* __restrict__ partial_y_all,
    int M, int K,
    std::size_t w2_w_off, std::size_t w2_s_off) {
  extern __shared__ __half2 sm_x2[];
  const int e = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(
      act_multi + static_cast<std::size_t>(e) * static_cast<std::size_t>(TB) * static_cast<std::size_t>(K));
  for (int i = tid; i < TB * k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const auto* base = static_cast<const std::uint8_t*>(batch.ptrs[e]);
  const int n_blocks = K >> 5;
  const std::uint8_t* w_row =
      base + w2_w_off + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row =
      base + w2_s_off + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);

  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      partial_y_all[static_cast<std::size_t>(batch.out_slots[e][t]) * static_cast<std::size_t>(M) + row] =
          acc[t] * batch.weights[e][t];
    }
  }
}

__global__ void reduce_canonical_latent_kernel(
    const float* __restrict__ partial_y_all,
    float* __restrict__ y_out,
    int topk, int latent_dim) {
  const int tok = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i >= latent_dim) return;
  const std::size_t base_slot = static_cast<std::size_t>(tok) * static_cast<std::size_t>(topk);
  float sum = 0.0f;
  for (int k = 0; k < topk; ++k) {
    sum += partial_y_all[(base_slot + static_cast<std::size_t>(k)) * static_cast<std::size_t>(latent_dim) + i];
  }
  y_out[static_cast<std::size_t>(tok) * static_cast<std::size_t>(latent_dim) + i] = sum;
}

}  // namespace

void launch_moe_sigmoid_bias_topk_f32(
    const float* logits, const float* router_biases, const std::uint8_t* residency_mask,
    int* topk_ids, float* topk_weights, int T, int num_experts, int topk,
    float routed_scale, RouterBiasSpace bias_space, float sticky_bias, cudaStream_t stream) {
  moe_sigmoid_bias_topk_f32_kernel<<<T, 256, 0, stream>>>(
      logits, router_biases, residency_mask, topk_ids, topk_weights,
      num_experts, topk, routed_scale, bias_space == RouterBiasSpace::Logit ? 1 : 0, sticky_bias);
}

void launch_moe_mxfp4_expert_f32(
    const void* expert_blob, const float* x_latent, float* act_scratch, float* y_latent_accum,
    int latent_dim, int expert_hidden_dim, float clamp_scale, float route_weight,
    cudaStream_t stream) {
  const auto* base = static_cast<const std::uint8_t*>(expert_blob);
  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);

  const std::uint8_t* w1_w = base;
  const std::uint8_t* w1_s = base + w1_w_bytes;
  const std::uint8_t* w2_w = base + w1_w_bytes + w1_s_bytes;
  const std::uint8_t* w2_s = base + w1_w_bytes + w1_s_bytes + w2_w_bytes;

  launch_mxfp4_w1_clamped_relu2_f32(
      w1_w, w1_s, x_latent, act_scratch, expert_hidden_dim, latent_dim,
      clamp_scale, /*route_weight=*/1.0f, stream);
  launch_mxfp4_gemv_add_f32(
      w2_w, w2_s, act_scratch, y_latent_accum, latent_dim, expert_hidden_dim,
      /*out_scale=*/route_weight, stream);
}

void launch_moe_mxfp4_multi_expert_partial_f32(
    const MultiExpertBatch& batch,
    const float* x_latent,
    float* act_scratch_multi,
    float* partial_y_multi,
    int latent_dim, int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream) {
  if (batch.count <= 0) return;
  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);
  const std::size_t w2_w_off = w1_w_bytes + w1_s_bytes;
  const std::size_t w2_s_off = w2_w_off + w2_w_bytes;

  constexpr int kWarpsW1 = 8;
  constexpr int kWarpsW2 = 4;
  const dim3 g1((expert_hidden_dim + kWarpsW1 - 1) / kWarpsW1, batch.count);
  const std::size_t sm1 = static_cast<std::size_t>(latent_dim) * sizeof(__half);
  mxfp4_multi_w1_clamped_relu2_f32_kernel<kWarpsW1><<<g1, kWarpsW1 * 32, sm1, stream>>>(
      batch, x_latent, act_scratch_multi, expert_hidden_dim, latent_dim,
      w1_w_bytes, clamp_scale, 1.0f / clamp_scale);

  const dim3 g2((latent_dim + kWarpsW2 - 1) / kWarpsW2, batch.count);
  const std::size_t sm2 = static_cast<std::size_t>(expert_hidden_dim) * sizeof(__half);
  mxfp4_multi_w2_f32_kernel<kWarpsW2><<<g2, kWarpsW2 * 32, sm2, stream>>>(
      batch, act_scratch_multi, partial_y_multi, latent_dim, expert_hidden_dim,
      w2_w_off, w2_s_off);
}

void launch_moe_mxfp4_multi_indexed_batch_f32(
    const MultiIndexedBatch& batch,
    const float* x_latent_all,
    float* act_scratch_multi,
    float* partial_y_all,
    int latent_dim, int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream) {
  if (batch.num_experts <= 0) return;
  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);
  const std::size_t w2_w_off = w1_w_bytes + w1_s_bytes;
  const std::size_t w2_s_off = w2_w_off + w2_w_bytes;

  constexpr int kWarpsW1 = 8;
  constexpr int kWarpsW2 = 4;
  const dim3 g1((expert_hidden_dim + kWarpsW1 - 1) / kWarpsW1, batch.num_experts);
  const dim3 g2((latent_dim + kWarpsW2 - 1) / kWarpsW2, batch.num_experts);
  const float inv_clamp = 1.0f / clamp_scale;

  auto dispatch = [&](auto tag) {
    constexpr int kTB = decltype(tag)::value;
    const std::size_t sm1 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(latent_dim) * sizeof(__half);
    const std::size_t sm2 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(expert_hidden_dim) * sizeof(__half);
    mxfp4_multi_indexed_w1_clamped_relu2_f32_kernel<kTB, kWarpsW1><<<g1, kWarpsW1 * 32, sm1, stream>>>(
        batch, x_latent_all, act_scratch_multi, expert_hidden_dim, latent_dim,
        w1_w_bytes, clamp_scale, inv_clamp);
    mxfp4_multi_indexed_w2_f32_kernel<kTB, kWarpsW2><<<g2, kWarpsW2 * 32, sm2, stream>>>(
        batch, act_scratch_multi, partial_y_all, latent_dim, expert_hidden_dim,
        w2_w_off, w2_s_off);
  };

  if (batch.tb == 2) dispatch(std::integral_constant<int, 2>{});
  else if (batch.tb == 3) dispatch(std::integral_constant<int, 3>{});
  else dispatch(std::integral_constant<int, 4>{});
}

void launch_moe_mxfp4_indexed_batch_f32(
    const IndexedExpertRun& run,
    const float* x_latent_all,
    float* act_scratch_batch,
    float* partial_y_all,
    int latent_dim, int expert_hidden_dim,
    float clamp_scale,
    cudaStream_t stream) {
  if (run.count <= 0) return;
  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);
  const std::size_t w2_w_off = w1_w_bytes + w1_s_bytes;
  const std::size_t w2_s_off = w2_w_off + w2_w_bytes;

  constexpr int kWarps = 4;
  const int b1 = (expert_hidden_dim + kWarps - 1) / kWarps;
  const int b2 = (latent_dim + kWarps - 1) / kWarps;
  const float inv_clamp = 1.0f / clamp_scale;

  auto dispatch = [&](auto tag) {
    constexpr int kTB = decltype(tag)::value;
    const std::size_t sm1 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(latent_dim) * sizeof(__half);
    const std::size_t sm2 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(expert_hidden_dim) * sizeof(__half);
    mxfp4_indexed_w1_clamped_relu2_f32_kernel<kTB, kWarps><<<b1, kWarps * 32, sm1, stream>>>(
        run, x_latent_all, act_scratch_batch, expert_hidden_dim, latent_dim,
        w1_w_bytes, clamp_scale, inv_clamp);
    mxfp4_indexed_w2_f32_kernel<kTB, kWarps><<<b2, kWarps * 32, sm2, stream>>>(
        run, act_scratch_batch, partial_y_all, latent_dim, expert_hidden_dim,
        w2_w_off, w2_s_off);
  };

  if (run.count == 1) dispatch(std::integral_constant<int, 1>{});
  else if (run.count == 2) dispatch(std::integral_constant<int, 2>{});
  else if (run.count == 3) dispatch(std::integral_constant<int, 3>{});
  else dispatch(std::integral_constant<int, 4>{});
}

void launch_moe_reduce_latent_f32(
    const float* partial_y_all, float* y_latent_out,
    int T, int topk, int latent_dim, cudaStream_t stream) {
  const dim3 grid((latent_dim + 255) / 256, T);
  reduce_canonical_latent_kernel<<<grid, 256, 0, stream>>>(
      partial_y_all, y_latent_out, topk, latent_dim);
}

void launch_moe_mxfp4_expert_batch_f32(
    const void* expert_blob, const float* x_latent_batch, float* act_scratch_batch,
    float* y_latent_accum_batch, int TB, int latent_dim, int expert_hidden_dim,
    float clamp_scale, const float* route_weights, cudaStream_t stream) {
  if (TB <= 0) return;
  if (TB == 1) {
    launch_moe_mxfp4_expert_f32(
        expert_blob, x_latent_batch, act_scratch_batch, y_latent_accum_batch,
        latent_dim, expert_hidden_dim, clamp_scale, route_weights[0], stream);
    return;
  }

  const auto* base = static_cast<const std::uint8_t*>(expert_blob);
  const std::size_t w1_w_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 2);
  const std::size_t w1_s_bytes =
      static_cast<std::size_t>(expert_hidden_dim) * static_cast<std::size_t>(latent_dim / 32);
  const std::size_t w2_w_bytes =
      static_cast<std::size_t>(latent_dim) * static_cast<std::size_t>(expert_hidden_dim / 2);
  const std::uint8_t* w1_w = base;
  const std::uint8_t* w1_s = base + w1_w_bytes;
  const std::uint8_t* w2_w = base + w1_w_bytes + w1_s_bytes;
  const std::uint8_t* w2_s = base + w1_w_bytes + w1_s_bytes + w2_w_bytes;

  float4 rw4{route_weights[0],
             TB > 1 ? route_weights[1] : 0.0f,
             TB > 2 ? route_weights[2] : 0.0f,
             TB > 3 ? route_weights[3] : 0.0f};
  constexpr int kWarps = 4;
  const int b1 = (expert_hidden_dim + kWarps - 1) / kWarps;
  const int b2 = (latent_dim + kWarps - 1) / kWarps;
  const float inv_clamp = 1.0f / clamp_scale;

  auto dispatch = [&](auto tag) {
    constexpr int kTB = decltype(tag)::value;
    const std::size_t sm1 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(latent_dim) * sizeof(__half);
    const std::size_t sm2 = static_cast<std::size_t>(kTB) * static_cast<std::size_t>(expert_hidden_dim) * sizeof(__half);
    mxfp4_w1_clamped_relu2_batch_f32_kernel<kTB, kWarps><<<b1, kWarps * 32, sm1, stream>>>(
        w1_w, w1_s, x_latent_batch, act_scratch_batch, expert_hidden_dim, latent_dim,
        clamp_scale, inv_clamp, rw4);
    mxfp4_w2_accum_batch_f32_kernel<kTB, kWarps><<<b2, kWarps * 32, sm2, stream>>>(
        w2_w, w2_s, act_scratch_batch, y_latent_accum_batch, latent_dim, expert_hidden_dim);
  };

  if (TB == 2) dispatch(std::integral_constant<int, 2>{});
  else if (TB == 3) dispatch(std::integral_constant<int, 3>{});
  else dispatch(std::integral_constant<int, 4>{});
}

}  // namespace lechaton::kernels
