#include "kernels/gdp/gdp.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace lechaton::kernels {

namespace {

__device__ __forceinline__ float siluf(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf_exact(float x) {
  return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__global__ void gdp_conv1d_silu_f32_kernel(
    float* __restrict__ mixed_qkv,
    float* __restrict__ conv_state,
    float* __restrict__ conv_state_snaps,
    const __nv_bfloat16* __restrict__ conv_w,
    int T, int conv_dim, int k) {
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  if (c >= conv_dim) return;

  // Load weights for this channel (k=4 typical, support up to k=8)
  float w[8];
  for (int j = 0; j < k; ++j) {
    w[j] = __bfloat162float(conv_w[static_cast<std::size_t>(c) * static_cast<std::size_t>(k) + j]);
  }
  // Load previous k-1 inputs from conv_state [k-1, conv_dim]
  float hist[8];
  for (int j = 0; j < k - 1; ++j) {
    hist[j] = conv_state[static_cast<std::size_t>(j) * static_cast<std::size_t>(conv_dim) + c];
  }

  const std::size_t snap_stride = static_cast<std::size_t>(k - 1) * static_cast<std::size_t>(conv_dim);
  for (int t = 0; t < T; ++t) {
    const std::size_t idx = static_cast<std::size_t>(t) * static_cast<std::size_t>(conv_dim) + c;
    const float cur = mixed_qkv[idx];
    float acc = cur * w[k - 1];
    for (int j = 0; j < k - 1; ++j) {
      acc = fmaf(hist[j], w[j], acc);
    }
    // Shift rolling window
    for (int j = 0; j < k - 2; ++j) {
      hist[j] = hist[j + 1];
    }
    if (k >= 2) hist[k - 2] = cur;
    mixed_qkv[idx] = siluf(acc);
    if (conv_state_snaps != nullptr) {
      float* dst = conv_state_snaps + static_cast<std::size_t>(t) * snap_stride;
      for (int j = 0; j < k - 1; ++j) {
        dst[static_cast<std::size_t>(j) * static_cast<std::size_t>(conv_dim) + c] = hist[j];
      }
    }
  }

  // Write back updated conv_state
  for (int j = 0; j < k - 1; ++j) {
    conv_state[static_cast<std::size_t>(j) * static_cast<std::size_t>(conv_dim) + c] = hist[j];
  }
}

__global__ void gdp_split_proj_batch_f32_kernel(
    const float* __restrict__ qkv_gate_fused,
    const float* __restrict__ decay_beta_fused,
    float* __restrict__ qkv_out,
    float* __restrict__ gate_out,
    float* __restrict__ decay_out,
    float* __restrict__ beta_out,
    int T, int conv_dim, int out_dim, int n_v_heads, int num_householder) {
  const int fused_qkvg = conv_dim + out_dim;
  const int idx = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + threadIdx.x;
  const int total = T * fused_qkvg;
  if (idx < total) {
    const int t = idx / fused_qkvg;
    const int c = idx - t * fused_qkvg;
    const float v = qkv_gate_fused[idx];
    if (c < conv_dim) {
      qkv_out[static_cast<std::size_t>(t) * conv_dim + c] = v;
    } else {
      gate_out[static_cast<std::size_t>(t) * out_dim + (c - conv_dim)] = v;
    }
  }
  const int fused_db = n_v_heads * (1 + num_householder);
  if (idx < T * fused_db) {
    const int t = idx / fused_db;
    const int c = idx - t * fused_db;
    const float v = decay_beta_fused[idx];
    if (c < n_v_heads) {
      decay_out[static_cast<std::size_t>(t) * n_v_heads + c] = v;
    } else {
      beta_out[static_cast<std::size_t>(t) * (n_v_heads * num_householder) + (c - n_v_heads)] = v;
    }
  }
}

// Register-resident warp-per-row Gated DeltaProduct kernel (specialized for k_dim=128, v_dim=64,
// generalized cleanly to any k_dim <= 256 multiple of 32 and v_dim <= 128!).
// Launch with grid = n_heads, blockDim = 256 (8 warps).
// Each warp owns `rows_per_warp = ceil(v_dim / 8)` rows of S[h, v_dim, k_dim] (8 rows for v_dim=64),
// and each lane owns `k_dim / 32` cols (4 cols for k_dim=128) -> only 32 floats/thread in registers!
template <int K_DIM, int V_DIM>
__global__ void gdp_recurrence_reg_f32_kernel(
    const float* __restrict__ mixed_qkv,
    const float* __restrict__ decay_logits,
    const float* __restrict__ beta_logits,
    const __nv_bfloat16* __restrict__ A_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    float* __restrict__ ssm_state_snaps,
    float* __restrict__ out,
    int T, int n_heads, int num_householder,
    bool has_lower_bound, float lower_bound) {
  constexpr int kWarps = 8;
  constexpr int kColsPerLane = K_DIM / 32;  // 4 for K_DIM=128
  constexpr int kRowsPerWarp = (V_DIM + kWarps - 1) / kWarps;  // 8 for V_DIM=64

  const int h = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q_dim = n_heads * K_DIM;
  const int k_dim_all = n_heads * num_householder * K_DIM;
  const int v_dim_all = n_heads * num_householder * V_DIM;
  const int conv_dim = q_dim + k_dim_all + v_dim_all;

  const float a_exp = expf(__bfloat162float(A_log[h]));
  const float dt_b = __bfloat162float(dt_bias[h]);
  const float q_scale = rsqrtf(static_cast<float>(K_DIM));

  // Load S[h, :, :] into registers ONCE for the entire T-token sequence!
  float s_reg[kRowsPerWarp][kColsPerLane];
  float* s_head = ssm_state + static_cast<std::size_t>(h) * static_cast<std::size_t>(V_DIM * K_DIM);
#pragma unroll
  for (int ri = 0; ri < kRowsPerWarp; ++ri) {
    const int r = warp * kRowsPerWarp + ri;
    if (r < V_DIM) {
      const float* s_row = s_head + static_cast<std::size_t>(r) * K_DIM + lane * kColsPerLane;
#pragma unroll
      for (int ci = 0; ci < kColsPerLane; ++ci) {
        s_reg[ri][ci] = s_row[ci];
      }
    }
  }

  __shared__ float sm_k[K_DIM];
  __shared__ float sm_q[K_DIM];
  __shared__ float sm_v[V_DIM];

  for (int t = 0; t < T; ++t) {
    const float* tok_qkv = mixed_qkv + static_cast<std::size_t>(t) * static_cast<std::size_t>(conv_dim);
    const float* q_ptr = tok_qkv + static_cast<std::size_t>(h) * K_DIM;
    const float* k_head_ptr = tok_qkv + q_dim + static_cast<std::size_t>(h) * (num_householder * K_DIM);
    const float* v_head_ptr = tok_qkv + q_dim + k_dim_all + static_cast<std::size_t>(h) * (num_householder * V_DIM);

    // 1. Token decay (applied ONCE before Householder step 0)
    const float d_logit = decay_logits[static_cast<std::size_t>(t) * n_heads + h];
    float log_g = -a_exp * softplusf_exact(d_logit + dt_b);
    if (has_lower_bound && log_g < lower_bound) log_g = lower_bound;
    const float decay_fac = expf(log_g);

#pragma unroll
    for (int ri = 0; ri < kRowsPerWarp; ++ri) {
#pragma unroll
      for (int ci = 0; ci < kColsPerLane; ++ci) {
        s_reg[ri][ci] *= decay_fac;
      }
    }

    // 2. Apply P = num_householder delta-rule updates sequentially
    for (int p = 0; p < num_householder; ++p) {
      // Load & L2-normalize k[t, h, p, :] into sm_k (warp 0 handles k, warp 1 loads v!)
      if (warp == 0) {
        float kv[kColsPerLane];
        float ss = 0.0f;
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          const int c = lane * kColsPerLane + ci;
          kv[ci] = k_head_ptr[p * K_DIM + c];
          ss = fmaf(kv[ci], kv[ci], ss);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv_n = rsqrtf(ss + 1e-6f);
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          sm_k[lane * kColsPerLane + ci] = kv[ci] * inv_n;
        }
      } else if (warp == 1) {
        for (int r = lane; r < V_DIM; r += 32) {
          sm_v[r] = v_head_ptr[p * V_DIM + r];
        }
      }
      // On the last Householder step, warp 2 also pre-normalizes q in parallel!
      if (p == num_householder - 1 && warp == 2) {
        float qv[kColsPerLane];
        float ss = 0.0f;
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          const int c = lane * kColsPerLane + ci;
          qv[ci] = q_ptr[c];
          ss = fmaf(qv[ci], qv[ci], ss);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
        const float inv_n = rsqrtf(ss + 1e-6f) * q_scale;
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          sm_q[lane * kColsPerLane + ci] = qv[ci] * inv_n;
        }
      }
      __syncthreads();

      const float b_logit =
          beta_logits[(static_cast<std::size_t>(t) * n_heads + h) * num_householder + p];
      const float beta = 1.0f / (1.0f + expf(-b_logit));

      float k_loc[kColsPerLane];
#pragma unroll
      for (int ci = 0; ci < kColsPerLane; ++ci) {
        k_loc[ci] = sm_k[lane * kColsPerLane + ci];
      }

#pragma unroll
      for (int ri = 0; ri < kRowsPerWarp; ++ri) {
        const int r = warp * kRowsPerWarp + ri;
        if (r < V_DIM) {
          float pred = 0.0f;
#pragma unroll
          for (int ci = 0; ci < kColsPerLane; ++ci) {
            pred = fmaf(s_reg[ri][ci], k_loc[ci], pred);
          }
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) pred += __shfl_xor_sync(0xffffffffu, pred, off);
          const float delta = beta * (sm_v[r] - pred);
#pragma unroll
          for (int ci = 0; ci < kColsPerLane; ++ci) {
            s_reg[ri][ci] = fmaf(delta, k_loc[ci], s_reg[ri][ci]);
          }
        }
      }
      __syncthreads();
    }

    // 3. Read output ONCE after final Householder update: o[t, h, r] = dot(S[h, r, :], q_norm * scale)
    float q_loc[kColsPerLane];
#pragma unroll
    for (int ci = 0; ci < kColsPerLane; ++ci) {
      q_loc[ci] = sm_q[lane * kColsPerLane + ci];
    }
    float* out_ptr = out + (static_cast<std::size_t>(t) * n_heads + h) * V_DIM;
#pragma unroll
    for (int ri = 0; ri < kRowsPerWarp; ++ri) {
      const int r = warp * kRowsPerWarp + ri;
      if (r < V_DIM) {
        float o_val = 0.0f;
#pragma unroll
        for (int ci = 0; ci < kColsPerLane; ++ci) {
          o_val = fmaf(s_reg[ri][ci], q_loc[ci], o_val);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) o_val += __shfl_down_sync(0xffffffffu, o_val, off);
        if (lane == 0) out_ptr[r] = o_val;
      }
    }
    if (ssm_state_snaps != nullptr) {
      const std::size_t snap_state_stride =
          static_cast<std::size_t>(n_heads) * static_cast<std::size_t>(V_DIM * K_DIM);
      float* snap_head = ssm_state_snaps + static_cast<std::size_t>(t) * snap_state_stride +
                         static_cast<std::size_t>(h) * static_cast<std::size_t>(V_DIM * K_DIM);
#pragma unroll
      for (int ri = 0; ri < kRowsPerWarp; ++ri) {
        const int r = warp * kRowsPerWarp + ri;
        if (r < V_DIM) {
          float* snap_row = snap_head + static_cast<std::size_t>(r) * K_DIM + lane * kColsPerLane;
#pragma unroll
          for (int ci = 0; ci < kColsPerLane; ++ci) {
            snap_row[ci] = s_reg[ri][ci];
          }
        }
      }
    }
  }

  // Store final S[h, :, :] back to global memory ONCE
#pragma unroll
  for (int ri = 0; ri < kRowsPerWarp; ++ri) {
    const int r = warp * kRowsPerWarp + ri;
    if (r < V_DIM) {
      float* s_row = s_head + static_cast<std::size_t>(r) * K_DIM + lane * kColsPerLane;
#pragma unroll
      for (int ci = 0; ci < kColsPerLane; ++ci) {
        s_row[ci] = s_reg[ri][ci];
      }
    }
  }
}

// Mamba2 gated RMSNorm (`norm_before_gate = false`, `group_size = v_dim`, `activation = silu`):
//   z = o * silu(gate); out = RMSNorm_per_head(z, o_norm_weight, eps)
__global__ void gdp_mamba2_o_norm_f32_kernel(
    const float* __restrict__ o,
    const float* __restrict__ gate,
    const __nv_bfloat16* __restrict__ o_norm_weight,
    float* __restrict__ out,
    int n_heads, int v_dim, float eps) {
  const int tok = static_cast<int>(blockIdx.y);
  const int h = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);  // 32 threads per head

  const std::size_t base = (static_cast<std::size_t>(tok) * n_heads + h) * v_dim;
  const int w_base = h * v_dim;

  float ss = 0.0f;
  float vals[8];  // supports v_dim up to 256 (v_dim=64 -> 2 elems/lane)
  int count = 0;
  for (int i = lane; i < v_dim; i += 32) {
    const float z = o[base + i] * siluf(gate[base + i]);
    vals[count++] = z;
    ss = fmaf(z, z, ss);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float inv = rsqrtf(ss / static_cast<float>(v_dim) + eps);

  count = 0;
  for (int i = lane; i < v_dim; i += 32) {
    out[base + i] = vals[count++] * inv * __bfloat162float(o_norm_weight[w_base + i]);
  }
}

}  // namespace

void launch_gdp_conv1d_silu_f32(
    float* mixed_qkv, float* conv_state, const __nv_bfloat16* conv_w,
    int T, int conv_dim, int k, cudaStream_t stream, float* conv_state_snaps) {
  constexpr int kThreads = 256;
  const int grid = (conv_dim + kThreads - 1) / kThreads;
  gdp_conv1d_silu_f32_kernel<<<grid, kThreads, 0, stream>>>(
      mixed_qkv, conv_state, conv_state_snaps, conv_w, T, conv_dim, k);
}

void launch_gdp_split_proj_batch_f32(
    const float* qkv_gate_fused, const float* decay_beta_fused,
    float* qkv_out, float* gate_out, float* decay_out, float* beta_out,
    int T, int conv_dim, int out_dim, int n_v_heads, int num_householder, cudaStream_t stream) {
  constexpr int kThreads = 256;
  const int total = T * (conv_dim + out_dim);
  const int grid = (total + kThreads - 1) / kThreads;
  gdp_split_proj_batch_f32_kernel<<<grid, kThreads, 0, stream>>>(
      qkv_gate_fused, decay_beta_fused, qkv_out, gate_out, decay_out, beta_out,
      T, conv_dim, out_dim, n_v_heads, num_householder);
}

void launch_gdp_recurrence_f32(
    const float* mixed_qkv, const float* decay_logits, const float* beta_logits,
    const __nv_bfloat16* A_log, const __nv_bfloat16* dt_bias,
    float* ssm_state, float* out,
    int T, int n_heads, int k_dim, int v_dim, int num_householder,
    bool has_decay_lower_bound, float decay_lower_bound, cudaStream_t stream,
    float* ssm_state_snaps) {
  if (k_dim == 128 && v_dim == 64) {
    gdp_recurrence_reg_f32_kernel<128, 64><<<n_heads, 256, 0, stream>>>(
        mixed_qkv, decay_logits, beta_logits, A_log, dt_bias, ssm_state, ssm_state_snaps, out,
        T, n_heads, num_householder, has_decay_lower_bound, decay_lower_bound);
  } else if (k_dim == 128 && v_dim == 128) {
    gdp_recurrence_reg_f32_kernel<128, 128><<<n_heads, 256, 0, stream>>>(
        mixed_qkv, decay_logits, beta_logits, A_log, dt_bias, ssm_state, ssm_state_snaps, out,
        T, n_heads, num_householder, has_decay_lower_bound, decay_lower_bound);
  } else if (k_dim == 64 && v_dim == 64) {
    gdp_recurrence_reg_f32_kernel<64, 64><<<n_heads, 256, 0, stream>>>(
        mixed_qkv, decay_logits, beta_logits, A_log, dt_bias, ssm_state, ssm_state_snaps, out,
        T, n_heads, num_householder, has_decay_lower_bound, decay_lower_bound);
  } else {
    throw std::runtime_error("launch_gdp_recurrence_f32: unsupported (k_dim, v_dim)");
  }
}

void launch_gdp_mamba2_o_norm_f32(
    const float* o, const float* gate, const __nv_bfloat16* o_norm_weight, float* out,
    int T, int n_heads, int v_dim, float eps, cudaStream_t stream) {
  const dim3 grid(n_heads, T);
  gdp_mamba2_o_norm_f32_kernel<<<grid, 32, 0, stream>>>(
      o, gate, o_norm_weight, out, n_heads, v_dim, eps);
}

}  // namespace lechaton::kernels
