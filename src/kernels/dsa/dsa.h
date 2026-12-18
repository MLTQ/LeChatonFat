#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace lechaton::kernels {

// Exact 528-byte native Mistral FP8 Sparse MQA KV cache row:
//   [0..256)    K in FP8 E4M3FN
//   [256..512)  V in FP8 E4M3FN
//   [512..528)  4 x float32 power-of-two scales (K[0..127], K[128..255], V[0..127], V[128..255])
static constexpr int kDsaFp8KvRowBytes = 528;

// Exact 132-byte native Mistral FP8 Indexer K cache row:
//   [0..128)    K_idx in FP8 E4M3FN (after LayerNorm(k, k_norm.w, k_norm.b, 1e-6))
//   [128..132)  1 x float32 power-of-two scale
static constexpr int kDsaFp8IdxRowBytes = 132;

// Quantize and write `T` tokens of K [T, 256] and V [T, 256] into FP8 KV cache starting at `start_pos`.
void launch_dsa_kv_write_fp8_f32(
    const float* k, const float* v, std::uint8_t* kv_cache_fp8,
    int start_pos, int T, float scale_floor = 0.0f, cudaStream_t stream = nullptr);

// Write `T` tokens of K [T, 256] and V [T, 256] into BF16 KV cache `[max_ctx, 512]` starting at `start_pos`.
void launch_dsa_kv_write_bf16_f32(
    const float* k, const float* v, __nv_bfloat16* kv_cache_bf16,
    int start_pos, int T, cudaStream_t stream = nullptr);

// Fused LayerNorm + FP8 quant + write into 132-byte indexer K cache starting at `start_pos`.
void launch_dsa_indexer_k_write_fp8_f32(
    const float* k_raw,
    const __nv_bfloat16* k_norm_w,
    const __nv_bfloat16* k_norm_b,
    std::uint8_t* idx_k_cache_fp8,
    int start_pos, int T, int idx_head_dim, float norm_eps, float amax_floor = 1e-10f,
    cudaStream_t stream = nullptr);

// Score all causal keys `t in [0, causal_len)` for query token `q_tok` using Mistral 5's
// Lightning Indexer formula:
//   score[t] = sum_{h=0}^{n_idx_heads-1} (w_proj[h] * weights_scale) * max(0, dot(q_idx[h], k_idx[t]))
// where weights_scale = (idx_head_dim^-0.5) * (n_idx_heads^-0.5).
void launch_dsa_indexer_score_fp8_f32(
    const float* q_idx,                  // [n_idx_heads, idx_head_dim]
    const float* weights_proj,           // [n_idx_heads]
    const std::uint8_t* idx_k_cache_fp8, // [max_ctx, 132]
    float* scores_out,                   // [causal_len]
    int causal_len, int n_idx_heads, int idx_head_dim,
    cudaStream_t stream = nullptr);

// Select top-K positions from `scores[0..causal_len-1]` into `topk_indices[0..out_k-1]`.
// When `causal_len <= topk`, writes dense `[0 .. causal_len - 1]` and pads remaining with `-1`.
void launch_dsa_select_topk_f32(
    const float* scores, int* topk_indices, int causal_len, int topk,
    cudaStream_t stream = nullptr);

// Split fused `[T, q_sz + 2*kv_sz]` -> `[T, q_sz]`, `[T, kv_sz]`, `[T, kv_sz]` when T > 1.
void launch_dsa_split_qkv_batch_f32(
    const float* qkv_fused, float* q_out, float* k_out, float* v_out,
    int T, int q_sz, int kv_sz, cudaStream_t stream = nullptr);

// Split fused `[T, idx_hd + idx_h]` -> `[T, idx_hd]`, `[T, idx_h]` when T > 1.
void launch_dsa_split_idx_kw_batch_f32(
    const float* kw_fused, float* k_out, float* w_out,
    int T, int idx_hd, int idx_h, cudaStream_t stream = nullptr);

// 16-head NoPE Sparse MQA attention over `k_count` selected KV positions (reading 528-byte FP8 rows
// or BF16 rows, `head_dim = 256`, `n_kv_heads = 1`, `scale = 1 / sqrt(head_dim)`):
//   If `topk_indices == nullptr`, attends densely over `[0 .. kv_len - 1]`.
void launch_dsa_sparse_mqa_attn_f32(
    const float* q,                      // [n_heads, head_dim]
    const void* kv_cache,                // [max_ctx, 528] uint8 if fp8_kv else [max_ctx, 512] bf16
    const int* topk_indices,             // [k_count] or nullptr for dense [0..k_count-1]
    float* out,                          // [n_heads, head_dim]
    int n_heads, int head_dim, int k_count, bool fp8_kv,
    cudaStream_t stream = nullptr);

}  // namespace lechaton::kernels
