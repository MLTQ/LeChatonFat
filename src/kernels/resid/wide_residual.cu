#include "kernels/resid/wide_residual.h"

#include <cmath>
#include <cstddef>

namespace lechaton::kernels {

namespace {

__device__ __forceinline__ float sigmoidf_exact(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__global__ void wide_resid_init_f32_kernel(
    const float* __restrict__ embed, float* __restrict__ streams,
    int T, int H, int num_streams) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  if (idx >= total) return;
  const int tok = static_cast<int>(idx / static_cast<std::size_t>(H));
  const int col = static_cast<int>(idx % static_cast<std::size_t>(H));
  const float v = embed[idx];
  float* dst = streams + static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_streams * H);
  for (int s = 0; s < num_streams; ++s) {
    dst[static_cast<std::size_t>(s) * static_cast<std::size_t>(H) + col] = v;
  }
}

__global__ void wide_resid_read_rmsnorm_f32_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_weight,
    float* __restrict__ out,
    int H, int num_streams, float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  float rf[8];
  for (int s = 0; s < num_streams; ++s) {
    rf[s] = sigmoidf_exact(__bfloat162float(read_logit[s]));
  }

  const float* sr = streams + static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_streams * H);
  float* dst = out + static_cast<std::size_t>(tok) * static_cast<std::size_t>(H);

  float ss = 0.0f;
  for (int col = tid; col < H; col += stride) {
    float mix = 0.0f;
    for (int s = 0; s < num_streams; ++s) {
      mix = fmaf(rf[s], sr[static_cast<std::size_t>(s) * H + col], mix);
    }
    dst[col] = mix;
    ss = fmaf(mix, mix, ss);
  }

  for (int off = 16; off > 0; off >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, off);
  __shared__ float sm[32];
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (stride >> 5)) ? sm[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    if (tid == 0) sm[0] = rsqrtf(v / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  for (int col = tid; col < H; col += stride) {
    dst[col] = dst[col] * inv * __bfloat162float(norm_weight[col]);
  }
}

__global__ void wide_resid_dual_read_rmsnorm_f32_kernel(
    const float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ read_logit1,
    const __nv_bfloat16* __restrict__ norm_weight1,
    float* __restrict__ out1,
    const __nv_bfloat16* __restrict__ read_logit2,
    const __nv_bfloat16* __restrict__ norm_weight2,
    float* __restrict__ out2,
    int H, int num_streams, float eps) {
  const int tok = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);

  float rf1[8], rf2[8];
  for (int s = 0; s < num_streams; ++s) {
    rf1[s] = sigmoidf_exact(__bfloat162float(read_logit1[s]));
    rf2[s] = sigmoidf_exact(__bfloat162float(read_logit2[s]));
  }

  const float* sr = streams + static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_streams * H);
  float* dst1 = out1 + static_cast<std::size_t>(tok) * static_cast<std::size_t>(H);
  float* dst2 = out2 + static_cast<std::size_t>(tok) * static_cast<std::size_t>(H);

  float ss1 = 0.0f;
  float ss2 = 0.0f;
  for (int col = tid; col < H; col += stride) {
    float mix1 = 0.0f;
    float mix2 = 0.0f;
    for (int s = 0; s < num_streams; ++s) {
      const float x = sr[static_cast<std::size_t>(s) * H + col];
      mix1 = fmaf(rf1[s], x, mix1);
      mix2 = fmaf(rf2[s], x, mix2);
    }
    dst1[col] = mix1;
    dst2[col] = mix2;
    ss1 = fmaf(mix1, mix1, ss1);
    ss2 = fmaf(mix2, mix2, ss2);
  }

  for (int off = 16; off > 0; off >>= 1) {
    ss1 += __shfl_down_sync(0xffffffffu, ss1, off);
    ss2 += __shfl_down_sync(0xffffffffu, ss2, off);
  }
  __shared__ float sm1[32], sm2[32];
  if ((tid & 31) == 0) {
    sm1[tid >> 5] = ss1;
    sm2[tid >> 5] = ss2;
  }
  __syncthreads();
  if (tid < 32) {
    float v1 = (tid < (stride >> 5)) ? sm1[tid] : 0.0f;
    float v2 = (tid < (stride >> 5)) ? sm2[tid] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      v1 += __shfl_down_sync(0xffffffffu, v1, off);
      v2 += __shfl_down_sync(0xffffffffu, v2, off);
    }
    if (tid == 0) {
      sm1[0] = rsqrtf(v1 / static_cast<float>(H) + eps);
      sm2[0] = rsqrtf(v2 / static_cast<float>(H) + eps);
    }
  }
  __syncthreads();
  const float inv1 = sm1[0];
  const float inv2 = sm2[0];
  for (int col = tid; col < H; col += stride) {
    dst1[col] = dst1[col] * inv1 * __bfloat162float(norm_weight1[col]);
    dst2[col] = dst2[col] * inv2 * __bfloat162float(norm_weight2[col]);
  }
}

__global__ void wide_resid_write_f32_kernel(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const __nv_bfloat16* __restrict__ write_logit,
    const __nv_bfloat16* __restrict__ retention_logit,
    int T, int H, int num_streams, float max_forget) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  if (idx >= total) return;

  const int tok = static_cast<int>(idx / static_cast<std::size_t>(H));
  const int col = static_cast<int>(idx % static_cast<std::size_t>(H));
  float upd = update[idx];
  if (extra_update != nullptr) {
    upd += extra_update[idx];
  }

  float* sr = streams + static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_streams * H);
  for (int s = 0; s < num_streams; ++s) {
    const float w = 2.0f * sigmoidf_exact(__bfloat162float(write_logit[s]));
    const float ret = 1.0f - max_forget * sigmoidf_exact(-__bfloat162float(retention_logit[s]));
    const std::size_t off = static_cast<std::size_t>(s) * static_cast<std::size_t>(H) + col;
    sr[off] = fmaf(upd, w, sr[off] * ret);
  }
}

}  // namespace

void launch_wide_resid_init_f32(
    const float* embed, float* streams, int T, int H, int num_streams, cudaStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  constexpr int kThreads = 256;
  wide_resid_init_f32_kernel<<<static_cast<int>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      embed, streams, T, H, num_streams);
}

void launch_wide_resid_read_rmsnorm_f32(
    const float* streams, const __nv_bfloat16* read_logit, const __nv_bfloat16* norm_weight,
    float* out, int T, int H, int num_streams, float eps, cudaStream_t stream) {
  wide_resid_read_rmsnorm_f32_kernel<<<T, 256, 0, stream>>>(
      streams, read_logit, norm_weight, out, H, num_streams, eps);
}

void launch_wide_resid_dual_read_rmsnorm_f32(
    const float* streams,
    const __nv_bfloat16* read_logit1, const __nv_bfloat16* norm_weight1, float* out1,
    const __nv_bfloat16* read_logit2, const __nv_bfloat16* norm_weight2, float* out2,
    int T, int H, int num_streams, float eps, cudaStream_t stream) {
  wide_resid_dual_read_rmsnorm_f32_kernel<<<T, 256, 0, stream>>>(
      streams, read_logit1, norm_weight1, out1, read_logit2, norm_weight2, out2,
      H, num_streams, eps);
}

void launch_wide_resid_write_f32(
    float* streams, const float* update, const float* extra_update,
    const __nv_bfloat16* write_logit, const __nv_bfloat16* retention_logit,
    int T, int H, int num_streams, float max_forget, cudaStream_t stream) {
  const std::size_t total = static_cast<std::size_t>(T) * static_cast<std::size_t>(H);
  constexpr int kThreads = 256;
  wide_resid_write_f32_kernel<<<static_cast<int>((total + kThreads - 1) / kThreads), kThreads, 0, stream>>>(
      streams, update, extra_update, write_logit, retention_logit, T, H, num_streams, max_forget);
}

}  // namespace lechaton::kernels
