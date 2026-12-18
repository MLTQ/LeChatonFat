#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace lechaton::kernels {

// Causal depthwise Conv1D (k=4, no bias) + SiLU over mixed_qkv `[T, conv_dim]`,
// updating rolling `conv_state [k-1, conv_dim]` (FP32) in place.
// `conv_weight` is `[conv_dim, k]` in BF16 (stacked q_conv1d, k_conv1d, v_conv1d).
// Optional `conv_state_snaps [T, k-1, conv_dim]` records post-step conv state after each token t
// for zero-recompute MTP speculative rollback.
void launch_gdp_conv1d_silu_f32(
    float* mixed_qkv,                // [T, conv_dim] in/out
    float* conv_state,               // [k-1, conv_dim] in/out
    const __nv_bfloat16* conv_w,     // [conv_dim, k]
    int T, int conv_dim, int k,
    cudaStream_t stream = nullptr,
    float* conv_state_snaps = nullptr);

// Split fused `[T, conv_dim + out_dim]` -> `[T, conv_dim]` + `[T, out_dim]`
// and `[T, n_v_heads * (1 + P)]` -> `[T, n_v_heads]` + `[T, n_v_heads * P]` when T > 1.
void launch_gdp_split_proj_batch_f32(
    const float* qkv_gate_fused,
    const float* decay_beta_fused,
    float* qkv_out,
    float* gate_out,
    float* decay_out,
    float* beta_out,
    int T, int conv_dim, int out_dim, int n_v_heads, int num_householder,
    cudaStream_t stream = nullptr);

// Gated DeltaProduct (GDP) recurrence for `T` tokens and `num_householder` updates per token:
//   - Optional `ssm_state_snaps [T, n_heads, v_dim, k_dim]` records post-step S after each token t
//     for zero-recompute MTP speculative rollback!
void launch_gdp_recurrence_f32(
    const float* mixed_qkv,          // [T, conv_dim] containing [q | k | v]
    const float* decay_logits,       // [T, n_heads]
    const float* beta_logits,        // [T, n_heads * P]
    const __nv_bfloat16* A_log,      // [n_heads]
    const __nv_bfloat16* dt_bias,    // [n_heads]
    float* ssm_state,                // [n_heads, v_dim, k_dim]
    float* out,                      // [T, n_heads * v_dim]
    int T, int n_heads, int k_dim, int v_dim, int num_householder,
    bool has_decay_lower_bound, float decay_lower_bound,
    cudaStream_t stream = nullptr,
    float* ssm_state_snaps = nullptr);

// Mamba2-style output gate (`norm_before_gate = false`, `group_size = v_dim`, `activation = silu`):
//   For each token t, head h in [0, n_heads):
//     z[i]   = o[t, h, i] * silu(gate[t, h, i])
//     out[i] = z[i] * rsqrt(mean(z^2) + eps) * o_norm_weight[h * v_dim + i]
void launch_gdp_mamba2_o_norm_f32(
    const float* o,
    const float* gate,
    const __nv_bfloat16* o_norm_weight,
    float* out,
    int T, int n_heads, int v_dim, float eps,
    cudaStream_t stream = nullptr);

}  // namespace lechaton::kernels
