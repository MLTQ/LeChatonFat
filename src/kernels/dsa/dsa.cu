#include "kernels/dsa/dsa.h"

#include <cfloat>
#include <cmath>
#include <cstddef>

#include "kernels/common/dense.cuh"

namespace lechaton::kernels {

namespace {

// Exact 528-byte FP8 KV writer matching `sparse_mqa_fp8_cache.py`
__global__ void dsa_kv_write_fp8_f32_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    std::uint8_t* __restrict__ kv_cache,
    int start_pos,
    float amax_floor) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);  // 128 threads = 1 group!
  const int pos = start_pos + tok;

  std::uint8_t* row = kv_cache + static_cast<std::size_t>(pos) * kDsaFp8KvRowBytes;
  float* scales = reinterpret_cast<float*>(row + 512);

  __shared__ float sm_max[4];
  __shared__ float sm_inv_sc;
  const float* srcs[2] = {
      k + static_cast<std::size_t>(tok) * 256,
      v + static_cast<std::size_t>(tok) * 256};

  for (int part = 0; part < 2; ++part) {
    for (int grp = 0; grp < 2; ++grp) {
      const float val = srcs[part][grp * 128 + tid];
      float am = fabsf(val);
      for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_down_sync(0xffffffffu, am, off));
      if ((tid & 31) == 0) sm_max[tid >> 5] = am;
      __syncthreads();
      if (tid == 0) {
        float gmax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        const float sc = ceil_pow2_fp8_scale(gmax, amax_floor);
        scales[part * 2 + grp] = sc;
        sm_inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
      }
      __syncthreads();
      row[part * 256 + grp * 128 + tid] = f32_to_fp8_e4m3(val * sm_inv_sc);
      __syncthreads();
    }
  }
}

__global__ void dsa_kv_write_bf16_f32_kernel(
    const float* __restrict__ k,
    const float* __restrict__ v,
    __nv_bfloat16* __restrict__ kv_cache,
    int start_pos) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);  // 256 threads
  __nv_bfloat16* row = kv_cache + static_cast<std::size_t>(start_pos + tok) * 512;
  row[tid] = __float2bfloat16(k[static_cast<std::size_t>(tok) * 256 + tid]);
  row[256 + tid] = __float2bfloat16(v[static_cast<std::size_t>(tok) * 256 + tid]);
}

// Fused LayerNorm(k_raw) + FP8 132-byte indexer K cache writer matching `indexer.py`
__global__ void dsa_indexer_k_write_fp8_f32_kernel(
    const float* __restrict__ k_raw,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_b,
    std::uint8_t* __restrict__ idx_cache,
    int start_pos, int D, float eps, float amax_floor) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);  // 128 threads = D
  if (tid >= D) return;

  const float x = k_raw[static_cast<std::size_t>(tok) * D + tid];
  __shared__ float sm[4];
  __shared__ float sm_mean;
  __shared__ float sm_rstd;
  __shared__ float sm_inv_sc;

  // Mean
  float s = x;
  for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
  if ((tid & 31) == 0) sm[tid >> 5] = s;
  __syncthreads();
  if (tid == 0) sm_mean = (sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(D);
  __syncthreads();
  const float mean = sm_mean;

  // Variance
  const float diff = x - mean;
  float v = diff * diff;
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if ((tid & 31) == 0) sm[tid >> 5] = v;
  __syncthreads();
  if (tid == 0) sm_rstd = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / static_cast<float>(D) + eps);
  __syncthreads();
  const float rstd = sm_rstd;

  // Normed (round to BF16 -> F32 to match reference `indexer.py` line 345)
  const float normed = __bfloat162float(
      __float2bfloat16(diff * rstd * __bfloat162float(k_norm_w[tid]) + __bfloat162float(k_norm_b[tid])));

  // Amax + ceil pow2 scale
  float am = fabsf(normed);
  for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_down_sync(0xffffffffu, am, off));
  if ((tid & 31) == 0) sm[tid >> 5] = am;
  __syncthreads();

  std::uint8_t* row = idx_cache + static_cast<std::size_t>(start_pos + tok) * kDsaFp8IdxRowBytes;
  if (tid == 0) {
    const float gmax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    const float sc = ceil_pow2_fp8_scale(gmax, amax_floor);
    *reinterpret_cast<float*>(row + 128) = sc;
    sm_inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
  }
  __syncthreads();
  row[tid] = f32_to_fp8_e4m3(normed * sm_inv_sc);
}

// Lightning Indexer MQA scoring kernel (4 warps/block, 1 warp per key position `t`)
__global__ void dsa_indexer_score_fp8_f32_kernel(
    const float* __restrict__ q_idx,
    const float* __restrict__ weights_proj,
    const std::uint8_t* __restrict__ idx_k_cache,
    float* __restrict__ scores_out,
    int causal_len, int n_idx_heads, int idx_head_dim, float weights_scale) {
  extern __shared__ float sm_q[];  // [n_idx_heads * idx_head_dim + n_idx_heads]
  const int tid = static_cast<int>(threadIdx.x);
  const int total_q = n_idx_heads * idx_head_dim;
  for (int i = tid; i < total_q; i += blockDim.x) sm_q[i] = q_idx[i];
  float* sm_w = sm_q + total_q;
  if (tid < n_idx_heads) sm_w[tid] = weights_proj[tid] * weights_scale;
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int pos = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + warp;
  if (pos >= causal_len) return;

  const std::uint8_t* row = idx_k_cache + static_cast<std::size_t>(pos) * kDsaFp8IdxRowBytes;
  const float k_scale = *reinterpret_cast<const float*>(row + 128);

  // Load 4 FP8 elements per lane for D=128
  float kv[4];
  const int base_c = lane * 4;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    kv[c] = (base_c + c < idx_head_dim) ? (fp8_e4m3_to_f32(row[base_c + c]) * k_scale) : 0.0f;
  }

  float total_score = 0.0f;
  for (int h = 0; h < n_idx_heads; ++h) {
    const float* qh = sm_q + h * idx_head_dim + base_c;
    float dot = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      if (base_c + c < idx_head_dim) dot = fmaf(qh[c], kv[c], dot);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, off);
    if (lane == 0) {
      total_score = fmaf(sm_w[h], fmaxf(0.0f, dot), total_score);
    }
  }
  if (lane == 0) scores_out[pos] = total_score;
}

// Fast GPU top-K selector (single-block radix/threshold filter when causal_len > topk,
// or trivial dense fill when causal_len <= topk).
__global__ void dsa_fill_dense_indices_kernel(int* __restrict__ topk_indices, int causal_len, int topk) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (i < topk) topk_indices[i] = (i < causal_len) ? i : -1;
}

// Exact threshold-histogram GPU top-K selection over arbitrary causal_len up to 1M tokens!
// Uses 11-bit MSB order-preserving float histogram (2048 buckets) + exact refinement in 1 block.
__global__ void dsa_select_topk_hist_kernel(
    const float* __restrict__ scores, int* __restrict__ topk_indices, int causal_len, int topk) {
  __shared__ unsigned int hist[2048];
  __shared__ unsigned int threshold_bucket;
  __shared__ unsigned int above_count;
  __shared__ unsigned int out_cursor;

  const int tid = static_cast<int>(threadIdx.x);
  const int nthreads = static_cast<int>(blockDim.x);

  auto ordered_u32 = [](float f) -> std::uint32_t {
    std::uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
  };

  for (int b = tid; b < 2048; b += nthreads) hist[b] = 0u;
  __syncthreads();

  for (int i = tid; i < causal_len; i += nthreads) {
    const std::uint32_t bucket = ordered_u32(scores[i]) >> 21;  // top 11 bits -> 0..2047
    atomicAdd(&hist[bucket], 1u);
  }
  __syncthreads();

  if (tid == 0) {
    unsigned int acc = 0;
    int chosen = 0;
    for (int b = 2047; b >= 0; --b) {
      if (acc + hist[b] >= static_cast<unsigned int>(topk)) {
        chosen = b;
        break;
      }
      acc += hist[b];
    }
    threshold_bucket = static_cast<unsigned int>(chosen);
    above_count = acc;
    out_cursor = 0;
  }
  __syncthreads();

  // Pass 1: emit all strictly-above-threshold elements
  const unsigned int tb = threshold_bucket;
  for (int i = tid; i < causal_len; i += nthreads) {
    const std::uint32_t b = ordered_u32(scores[i]) >> 21;
    if (b > tb) {
      const unsigned int pos = atomicAdd(&out_cursor, 1u);
      if (pos < static_cast<unsigned int>(topk)) topk_indices[pos] = i;
    }
  }
  __syncthreads();

  // Pass 2: refine inside the boundary bucket `tb` using lower 11 bits [20:10]
  for (int b = tid; b < 2048; b += nthreads) hist[b] = 0u;
  __syncthreads();

  const unsigned int need = (static_cast<unsigned int>(topk) > above_count)
                                ? (static_cast<unsigned int>(topk) - above_count)
                                : 0u;
  if (need == 0u) return;

  for (int i = tid; i < causal_len; i += nthreads) {
    const std::uint32_t o = ordered_u32(scores[i]);
    if ((o >> 21) == tb) {
      const std::uint32_t sub = (o >> 10) & 0x7FFu;
      atomicAdd(&hist[sub], 1u);
    }
  }
  __syncthreads();

  if (tid == 0) {
    unsigned int acc = 0;
    int chosen = 0;
    for (int b = 2047; b >= 0; --b) {
      if (acc + hist[b] >= need) {
        chosen = b;
        break;
      }
      acc += hist[b];
    }
    threshold_bucket = static_cast<unsigned int>(chosen);
  }
  __syncthreads();

  const unsigned int sub_tb = threshold_bucket;
  // Emit strictly above sub_tb
  for (int i = tid; i < causal_len; i += nthreads) {
    const std::uint32_t o = ordered_u32(scores[i]);
    if ((o >> 21) == tb && ((o >> 10) & 0x7FFu) > sub_tb) {
      const unsigned int pos = atomicAdd(&out_cursor, 1u);
      if (pos < static_cast<unsigned int>(topk)) topk_indices[pos] = i;
    }
  }
  __syncthreads();

  // Fill remaining slots from boundary sub_tb
  for (int i = tid; i < causal_len; i += nthreads) {
    const std::uint32_t o = ordered_u32(scores[i]);
    if ((o >> 21) == tb && ((o >> 10) & 0x7FFu) == sub_tb) {
      const unsigned int pos = atomicAdd(&out_cursor, 1u);
      if (pos < static_cast<unsigned int>(topk)) topk_indices[pos] = i;
    }
  }
}

// 16-head NoPE Sparse MQA attention kernel (`head_dim = 256`, `n_kv_heads = 1`).
// 1 block per query head (16 blocks), 256 threads (8 warps).
// Warps split the `k_count` selected KV entries with exact online softmax, then merge across warps!
template <bool FP8_KV>
__global__ void dsa_sparse_mqa_attn_f32_kernel(
    const float* __restrict__ q,
    const void* __restrict__ kv_cache,
    const int* __restrict__ topk_indices,
    float* __restrict__ out,
    int head_dim, int k_count, float scale) {
  constexpr int kWarps = 8;
  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);  // 256 threads
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Each lane handles 8 dims of head_dim=256 (32 * 8 = 256!)
  const float* qh = q + static_cast<std::size_t>(h) * head_dim;
  float q_reg[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q_reg[i] = qh[lane * 8 + i] * scale;
  }

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float m_max = -FLT_MAX;
  float l_sum = 0.0f;

  for (int j = warp; j < k_count; j += kWarps) {
    const int pos = (topk_indices != nullptr) ? topk_indices[j] : j;
    if (pos < 0) continue;

    float k_reg[8];
    float v_reg[8];
    if constexpr (FP8_KV) {
      const std::uint8_t* row =
          static_cast<const std::uint8_t*>(kv_cache) + static_cast<std::size_t>(pos) * kDsaFp8KvRowBytes;
      const float* scales = reinterpret_cast<const float*>(row + 512);
      const int grp = (lane * 8) >> 7;  // 0 for cols 0..127, 1 for cols 128..255
      const float ks = scales[grp];
      const float vs = scales[2 + grp];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = lane * 8 + i;
        k_reg[i] = fp8_e4m3_to_f32(row[c]) * ks;
        v_reg[i] = fp8_e4m3_to_f32(row[256 + c]) * vs;
      }
    } else {
      const __nv_bfloat16* row =
          static_cast<const __nv_bfloat16*>(kv_cache) + static_cast<std::size_t>(pos) * 512;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int c = lane * 8 + i;
        k_reg[i] = __bfloat162float(row[c]);
        v_reg[i] = __bfloat162float(row[256 + c]);
      }
    }

    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(q_reg[i], k_reg[i], dot);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);

    const float new_m = fmaxf(m_max, dot);
    const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_m);
    const float p = expf(dot - new_m);
    l_sum = l_sum * alpha + p;
    m_max = new_m;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      acc[i] = acc[i] * alpha + p * v_reg[i];
    }
  }

  // Merge partial (m_max, l_sum, acc[8]) across the 8 warps via shared memory!
  __shared__ float sm_m[kWarps];
  __shared__ float sm_l[kWarps];
  __shared__ float sm_o[kWarps][256];

  if (lane == 0) {
    sm_m[warp] = m_max;
    sm_l[warp] = l_sum;
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sm_o[warp][lane * 8 + i] = acc[i];
  }
  __syncthreads();

  // Final reduction: 256 threads write 256 output dims
  float global_m = -FLT_MAX;
  for (int w = 0; w < kWarps; ++w) global_m = fmaxf(global_m, sm_m[w]);

  float global_l = 0.0f;
  float global_o = 0.0f;
  for (int w = 0; w < kWarps; ++w) {
    if (sm_l[w] > 0.0f) {
      const float scale_w = expf(sm_m[w] - global_m);
      global_l += sm_l[w] * scale_w;
      global_o = fmaf(sm_o[w][tid], scale_w, global_o);
    }
  }
  out[static_cast<std::size_t>(h) * head_dim + tid] =
      (global_l > 0.0f) ? (global_o / global_l) : 0.0f;
}

__global__ void dsa_split_qkv_batch_f32_kernel(
    const float* __restrict__ qkv_fused, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out, int T, int q_sz, int kv_sz) {
  const int row_sz = q_sz + 2 * kv_sz;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (idx >= T * row_sz) return;
  const int t = idx / row_sz;
  const int c = idx - t * row_sz;
  const float val = qkv_fused[idx];
  if (c < q_sz) {
    q_out[static_cast<std::size_t>(t) * q_sz + c] = val;
  } else if (c < q_sz + kv_sz) {
    k_out[static_cast<std::size_t>(t) * kv_sz + (c - q_sz)] = val;
  } else {
    v_out[static_cast<std::size_t>(t) * kv_sz + (c - q_sz - kv_sz)] = val;
  }
}

__global__ void dsa_split_idx_kw_batch_f32_kernel(
    const float* __restrict__ kw_fused, float* __restrict__ k_out, float* __restrict__ w_out,
    int T, int idx_hd, int idx_h) {
  const int row_sz = idx_hd + idx_h;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (idx >= T * row_sz) return;
  const int t = idx / row_sz;
  const int c = idx - t * row_sz;
  const float val = kw_fused[idx];
  if (c < idx_hd) {
    k_out[static_cast<std::size_t>(t) * idx_hd + c] = val;
  } else {
    w_out[static_cast<std::size_t>(t) * idx_h + (c - idx_hd)] = val;
  }
}

}  // namespace

void launch_dsa_split_qkv_batch_f32(
    const float* qkv_fused, float* q_out, float* k_out, float* v_out,
    int T, int q_sz, int kv_sz, cudaStream_t stream) {
  const int total = T * (q_sz + 2 * kv_sz);
  dsa_split_qkv_batch_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      qkv_fused, q_out, k_out, v_out, T, q_sz, kv_sz);
}

void launch_dsa_split_idx_kw_batch_f32(
    const float* kw_fused, float* k_out, float* w_out,
    int T, int idx_hd, int idx_h, cudaStream_t stream) {
  const int total = T * (idx_hd + idx_h);
  dsa_split_idx_kw_batch_f32_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
      kw_fused, k_out, w_out, T, idx_hd, idx_h);
}

void launch_dsa_kv_write_fp8_f32(
    const float* k, const float* v, std::uint8_t* kv_cache_fp8,
    int start_pos, int T, float scale_floor, cudaStream_t stream) {
  dsa_kv_write_fp8_f32_kernel<<<T, 128, 0, stream>>>(
      k, v, kv_cache_fp8, start_pos, 448.0f * scale_floor);
}

void launch_dsa_kv_write_bf16_f32(
    const float* k, const float* v, __nv_bfloat16* kv_cache_bf16,
    int start_pos, int T, cudaStream_t stream) {
  dsa_kv_write_bf16_f32_kernel<<<T, 256, 0, stream>>>(k, v, kv_cache_bf16, start_pos);
}

void launch_dsa_indexer_k_write_fp8_f32(
    const float* k_raw, const __nv_bfloat16* k_norm_w, const __nv_bfloat16* k_norm_b,
    std::uint8_t* idx_k_cache_fp8, int start_pos, int T, int idx_head_dim,
    float norm_eps, float amax_floor, cudaStream_t stream) {
  dsa_indexer_k_write_fp8_f32_kernel<<<T, 128, 0, stream>>>(
      k_raw, k_norm_w, k_norm_b, idx_k_cache_fp8, start_pos, idx_head_dim, norm_eps, amax_floor);
}

void launch_dsa_indexer_score_fp8_f32(
    const float* q_idx, const float* weights_proj, const std::uint8_t* idx_k_cache_fp8,
    float* scores_out, int causal_len, int n_idx_heads, int idx_head_dim, cudaStream_t stream) {
  constexpr int kWarps = 4;
  const int blocks = (causal_len + kWarps - 1) / kWarps;
  const std::size_t smem =
      static_cast<std::size_t>(n_idx_heads * idx_head_dim + n_idx_heads) * sizeof(float);
  const float w_scale = 1.0f / std::sqrt(static_cast<float>(idx_head_dim) * static_cast<float>(n_idx_heads));
  dsa_indexer_score_fp8_f32_kernel<<<blocks, kWarps * 32, smem, stream>>>(
      q_idx, weights_proj, idx_k_cache_fp8, scores_out, causal_len, n_idx_heads, idx_head_dim, w_scale);
}

void launch_dsa_select_topk_f32(
    const float* scores, int* topk_indices, int causal_len, int topk, cudaStream_t stream) {
  if (causal_len <= topk) {
    constexpr int kThreads = 256;
    dsa_fill_dense_indices_kernel<<<(topk + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        topk_indices, causal_len, topk);
    return;
  }
  dsa_select_topk_hist_kernel<<<1, 256, 0, stream>>>(scores, topk_indices, causal_len, topk);
}

void launch_dsa_sparse_mqa_attn_f32(
    const float* q, const void* kv_cache, const int* topk_indices, float* out,
    int n_heads, int head_dim, int k_count, bool fp8_kv, cudaStream_t stream) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  if (fp8_kv) {
    dsa_sparse_mqa_attn_f32_kernel<true><<<n_heads, 256, 0, stream>>>(
        q, kv_cache, topk_indices, out, head_dim, k_count, scale);
  } else {
    dsa_sparse_mqa_attn_f32_kernel<false><<<n_heads, 256, 0, stream>>>(
        q, kv_cache, topk_indices, out, head_dim, k_count, scale);
  }
}

}  // namespace lechaton::kernels
