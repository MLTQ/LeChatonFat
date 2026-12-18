#pragma once

// High-throughput sm_75 / sm_89 / sm_120a MXFP4 (E2M1 nibbles + UE8M0 group-32 scales) kernels
// specialized for Mistral 5 ("NemoChonk") Latent MoE experts:
//   - Register-only sm_89 PRMT (__byte_perm) E2M1 -> FP16x2 unpack (native PTX on sm_120a)
//   - Half2 shared-memory activation caching (1.5 KiB for latent K=768, 8 KiB for hidden K=4096)
//   - Fused w1 GEMV + tanh-clamped squared-ReLU: relu(clamp * tanh(x / clamp))^2 * route_weight
//   - Fused w2 GEMV + accumulate into latent output [768]
//   - Batched TB=2..4 variants for prefill and 4-token MTP speculative verification

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace lechaton::kernels {

#ifdef __CUDACC__

__device__ __forceinline__ __half2 e2m1_unpack_byte_h2(std::uint32_t byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  std::uint32_t out;
  asm volatile("cvt.rn.f16x2.e2m1x2 %0, %1;" : "=r"(out) : "h"(static_cast<std::uint16_t>(byte)));
  return *reinterpret_cast<const __half2*>(&out);
#else
  // Single-PRMT branchless E2M1x2 -> FP16x2 decode:
  //   kLutLo bytes [0..3] = {0.0, 0.5, 1.0, 1.5} FP16 high bytes (byte 0 is 0x00 -> free zero low byte!)
  //   kLutHi bytes [4..7] = {2.0, 3.0, 4.0, 6.0} FP16 high bytes
  constexpr std::uint32_t kLutLo = 0x3E3C3800u;
  constexpr std::uint32_t kLutHi = 0x46444240u;
  const std::uint32_t sel = ((byte & 0x07u) << 4) | ((byte & 0x70u) << 8);
  const std::uint32_t mag = __byte_perm(kLutLo, kLutHi, sel);
  const std::uint32_t sgn = ((byte & 0x08u) << 12) | ((byte & 0x80u) << 24);
  const std::uint32_t packed = mag | sgn;
  return *reinterpret_cast<const __half2*>(&packed);
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(std::uint8_t e) {
  if (e == 255u) return 0.0f;
  if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127 exact subnormal
  return __uint_as_float(static_cast<std::uint32_t>(e) << 23);
}

__device__ __forceinline__ float clamped_relu2_val(float x, float clamp_scale, float inv_clamp_scale) {
  const float c = clamp_scale * tanhf(x * inv_clamp_scale);
  const float r = (c > 0.0f) ? c : 0.0f;
  return r * r;
}

__device__ __forceinline__ float mxfp4_dot_row_h2(
    const std::uint8_t* __restrict__ w_row,
    const std::uint8_t* __restrict__ s_row,
    const __half2* __restrict__ sm_x2,
    int n_blocks,
    int lane) {
  float acc = 0.0f;
  const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
  for (int blk = lane; blk < n_blocks; blk += 32) {
    const uint4 packed = w4[blk];
    const float scale = ue8m0_to_f32(s_row[blk]);
    const __half2* xb = sm_x2 + (blk << 4);  // 16 half2 = 32 elements

    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};
    __half2 bacc0 = __float2half2_rn(0.0f);
    __half2 bacc1 = __float2half2_rn(0.0f);
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const std::uint32_t u = words[wi];
      bacc0 = __hfma2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>(u & 0xFFu)), xb[wi * 4 + 0], bacc0);
      bacc1 = __hfma2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 8) & 0xFFu)), xb[wi * 4 + 1], bacc1);
      bacc0 = __hfma2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 16) & 0xFFu)), xb[wi * 4 + 2], bacc0);
      bacc1 = __hfma2(e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 24) & 0xFFu)), xb[wi * 4 + 3], bacc1);
    }
    const float2 s0 = __half22float2(bacc0);
    const float2 s1 = __half22float2(bacc1);
    acc = fmaf((s0.x + s0.y) + (s1.x + s1.y), scale, acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  return acc;
}

template <int WARPS_PER_BLOCK = 4, bool ACCUM = false>
__global__ void mxfp4_gemv_f32_kernel(
    const std::uint8_t* __restrict__ weights,
    const std::uint8_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int M,
    int K,
    float out_scale) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(x);
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = K >> 5;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const std::uint8_t* w_row = weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = scales + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  const float val = mxfp4_dot_row_h2(w_row, s_row, sm_x2, n_blocks, lane) * out_scale;
  if (lane == 0) {
    if constexpr (ACCUM) {
      y[row] += val;
    } else {
      y[row] = val;
    }
  }
}

// Fused non-gated MXFP4 w1 GEMV + Clamped Squared-ReLU for NemoChonk experts!
// Note: K = expert_latent_dim = 768 -> n_blocks = 24 (< 32!), so a single warp finishes 1 row in
// ONE loop iteration with ZERO extra loops!
template <int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_w1_clamped_relu2_f32_kernel(
    const std::uint8_t* __restrict__ w1_w,
    const std::uint8_t* __restrict__ w1_s,
    const float* __restrict__ x,
    float* __restrict__ act_out,
    int M,
    int K,
    float clamp_scale,
    float inv_clamp_scale,
    float route_weight) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(x);
  for (int i = tid; i < k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = K >> 5;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const std::uint8_t* w_row = w1_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w1_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  const float v = mxfp4_dot_row_h2(w_row, s_row, sm_x2, n_blocks, lane);
  if (lane == 0) {
    act_out[row] = clamped_relu2_val(v, clamp_scale, inv_clamp_scale) * route_weight;
  }
}

// Batched TB=2..4 MXFP4 dot product: unpacks E2M1 nibbles ONCE and reuses across all TB tokens.
template <int TB>
__device__ __forceinline__ void mxfp4_dot_row_batch_h2(
    const std::uint8_t* __restrict__ w_row,
    const std::uint8_t* __restrict__ s_row,
    const __half2* __restrict__ sm_x2,  // [TB, K/2]
    int k2,
    int n_blocks,
    int lane,
    float acc[TB]) {
#pragma unroll
  for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
  const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
  for (int blk = lane; blk < n_blocks; blk += 32) {
    const uint4 packed = w4[blk];
    const float scale = ue8m0_to_f32(s_row[blk]);
    const std::uint32_t words[4] = {packed.x, packed.y, packed.z, packed.w};

    __half2 w_h2[16];
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      const std::uint32_t u = words[wi];
      w_h2[wi * 4 + 0] = e2m1_unpack_byte_h2(static_cast<std::uint8_t>(u & 0xFFu));
      w_h2[wi * 4 + 1] = e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 8) & 0xFFu));
      w_h2[wi * 4 + 2] = e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 16) & 0xFFu));
      w_h2[wi * 4 + 3] = e2m1_unpack_byte_h2(static_cast<std::uint8_t>((u >> 24) & 0xFFu));
    }

#pragma unroll
    for (int t = 0; t < TB; ++t) {
      const __half2* xb = sm_x2 + t * k2 + (blk << 4);
      __half2 bacc0 = __float2half2_rn(0.0f);
      __half2 bacc1 = __float2half2_rn(0.0f);
#pragma unroll
      for (int j = 0; j < 16; j += 2) {
        bacc0 = __hfma2(w_h2[j], xb[j], bacc0);
        bacc1 = __hfma2(w_h2[j + 1], xb[j + 1], bacc1);
      }
      const float2 s0 = __half22float2(bacc0);
      const float2 s1 = __half22float2(bacc1);
      acc[t] = fmaf((s0.x + s0.y) + (s1.x + s1.y), scale, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < TB; ++t) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      acc[t] += __shfl_down_sync(0xffffffffu, acc[t], off);
    }
  }
}

template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_w1_clamped_relu2_batch_f32_kernel(
    const std::uint8_t* __restrict__ w1_w,
    const std::uint8_t* __restrict__ w1_s,
    const float* __restrict__ x_batch,  // [TB, K]
    float* __restrict__ act_batch,      // [TB, M]
    int M,
    int K,
    float clamp_scale,
    float inv_clamp_scale,
    float4 rw4) {
  extern __shared__ __half2 sm_x2[];
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kThreads = WARPS_PER_BLOCK * 32;
  const int k2 = K >> 1;
  const float2* x2 = reinterpret_cast<const float2*>(x_batch);
  for (int i = tid; i < TB * k2; i += kThreads) {
    sm_x2[i] = __float22half2_rn(x2[i]);
  }
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_blocks = K >> 5;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const std::uint8_t* w_row = w1_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w1_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
    const float rws[4] = {rw4.x, rw4.y, rw4.z, rw4.w};
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      act_batch[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] =
          clamped_relu2_val(acc[t], clamp_scale, inv_clamp_scale) * rws[t];
    }
  }
}

template <int TB, int WARPS_PER_BLOCK = 4>
__global__ void mxfp4_w2_accum_batch_f32_kernel(
    const std::uint8_t* __restrict__ w2_w,
    const std::uint8_t* __restrict__ w2_s,
    const float* __restrict__ act_batch,  // [TB, K]
    float* __restrict__ y_batch,          // [TB, M]
    int M,
    int K) {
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
  const int n_blocks = K >> 5;
  const int row = static_cast<int>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= M) return;

  const std::uint8_t* w_row = w2_w + static_cast<std::size_t>(row) * static_cast<std::size_t>(K >> 1);
  const std::uint8_t* s_row = w2_s + static_cast<std::size_t>(row) * static_cast<std::size_t>(n_blocks);
  float acc[TB];
  mxfp4_dot_row_batch_h2<TB>(w_row, s_row, sm_x2, k2, n_blocks, lane, acc);
  if (lane == 0) {
#pragma unroll
    for (int t = 0; t < TB; ++t) {
      y_batch[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + row] += acc[t];
    }
  }
}

inline void launch_mxfp4_gemv_f32(
    const std::uint8_t* weights, const std::uint8_t* scales, const float* x, float* y,
    int M, int K, float out_scale = 1.0f, cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  const int blocks = (M + kWarps - 1) / kWarps;
  const std::size_t smem = static_cast<std::size_t>(K) * sizeof(__half);
  mxfp4_gemv_f32_kernel<kWarps, false><<<blocks, kWarps * 32, smem, stream>>>(
      weights, scales, x, y, M, K, out_scale);
}

inline void launch_mxfp4_gemv_add_f32(
    const std::uint8_t* weights, const std::uint8_t* scales, const float* x, float* y_accum,
    int M, int K, float out_scale = 1.0f, cudaStream_t stream = nullptr) {
  constexpr int kWarps = 4;
  const int blocks = (M + kWarps - 1) / kWarps;
  const std::size_t smem = static_cast<std::size_t>(K) * sizeof(__half);
  mxfp4_gemv_f32_kernel<kWarps, true><<<blocks, kWarps * 32, smem, stream>>>(
      weights, scales, x, y_accum, M, K, out_scale);
}

inline void launch_mxfp4_w1_clamped_relu2_f32(
    const std::uint8_t* w1_w, const std::uint8_t* w1_s, const float* x, float* act_out,
    int M, int K, float clamp_scale = 16.0f, float route_weight = 1.0f,
    cudaStream_t stream = nullptr) {
  constexpr int kWarps = 8;
  const int blocks = (M + kWarps - 1) / kWarps;
  const std::size_t smem = static_cast<std::size_t>(K) * sizeof(__half);
  mxfp4_w1_clamped_relu2_f32_kernel<kWarps><<<blocks, kWarps * 32, smem, stream>>>(
      w1_w, w1_s, x, act_out, M, K, clamp_scale, 1.0f / clamp_scale, route_weight);
}

#endif  // __CUDACC__

}  // namespace lechaton::kernels
