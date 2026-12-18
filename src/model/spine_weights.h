#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "lechaton/config.h"

namespace lechaton {

// Holds a linear layer weight in either BF16 or online-quantized Block-1x32 MXFP8 (FP8 E4M3 + UE8M0).
struct LinearWeight {
  int M = 0;
  int K = 0;
  bool is_mxfp8 = false;
  __nv_bfloat16* bf16 = nullptr;   // [M, K] if !is_mxfp8
  std::uint8_t* fp8 = nullptr;     // [M, K] if is_mxfp8
  std::uint8_t* scale = nullptr;   // [M, K/32] UE8M0 if is_mxfp8
};

struct WideResidWeights {
  __nv_bfloat16* read_logit = nullptr;       // [num_residuals]
  __nv_bfloat16* write_logit = nullptr;      // [num_residuals]
  __nv_bfloat16* retention_logit = nullptr;  // [num_residuals]
};

struct GdpLayerWeights {
  // Fused [wq | wk | wv | wo_gate] -> [conv_dim + out_dim, H] (1 launch instead of 4!)
  LinearWeight wqkv_gate;
  LinearWeight wo;           // [H, out_dim]
  // Fused [w_decay | w_beta] -> [n_v_heads * (1 + P), H] (1 launch instead of 2!)
  LinearWeight w_decay_beta;
  // Stacked [q_conv1d | k_conv1d | v_conv1d] -> [conv_dim, k]
  __nv_bfloat16* conv_w = nullptr;
  __nv_bfloat16* A_log = nullptr;    // [n_v_heads]
  __nv_bfloat16* dt_bias = nullptr;  // [n_v_heads]
  __nv_bfloat16* o_norm = nullptr;   // [out_dim]
};

struct DsaIndexerWeights {
  __nv_bfloat16* q_input_norm_w = nullptr;  // [H]
  __nv_bfloat16* q_input_norm_b = nullptr;  // [H]
  LinearWeight wq_b;                        // [idx_heads * idx_head_dim, H]
  // Fused [wk | weights_proj] -> [idx_head_dim + idx_heads, H]
  LinearWeight wk_weights;
  __nv_bfloat16* k_norm_w = nullptr;        // [idx_head_dim]
  __nv_bfloat16* k_norm_b = nullptr;        // [idx_head_dim]
};

struct DsaLayerWeights {
  // Fused [wq | wk | wv] -> [(n_heads + 2 * n_kv_heads) * head_dim, H]
  LinearWeight wqkv;
  LinearWeight wo;  // [H, n_heads * head_dim]
  bool has_indexer = false;
  DsaIndexerWeights indexer;
};

struct DenseFfnWeights {
  LinearWeight w1;  // [hidden_dim, H]
  LinearWeight w2;  // [H, hidden_dim]
};

struct MoeSpineWeights {
  __nv_bfloat16* shortcut_read_logit = nullptr;   // [num_residuals] (null in MTP)
  __nv_bfloat16* shortcut_pre_norm = nullptr;     // [H]
  LinearWeight gate;                              // [num_experts, H] BF16 (computed in FP32)
  float* router_biases = nullptr;                 // [num_experts] FP32
  LinearWeight routed_down_proj;                  // [latent_dim, H]
  __nv_bfloat16* routed_norm = nullptr;           // [latent_dim]
  LinearWeight routed_up_proj;                    // [H, latent_dim]
  LinearWeight shared_w1;                         // [expert_hidden_dim * n_shared, H]
  LinearWeight shared_w2;                         // [H, expert_hidden_dim * n_shared]
};

struct BlockWeights {
  BlockSpec spec;
  __nv_bfloat16* attn_norm = nullptr;   // [H]
  WideResidWeights attn_conn;
  GdpLayerWeights gdp;
  DsaLayerWeights dsa;

  __nv_bfloat16* ffn_norm = nullptr;    // [H] (if has_ffn)
  WideResidWeights ffn_conn;
  DenseFfnWeights dense_ffn;
  MoeSpineWeights moe;
};

struct MtpWeights {
  bool loaded = false;
  __nv_bfloat16* norm_e = nullptr;     // [H]
  __nv_bfloat16* norm_h = nullptr;     // [H]
  LinearWeight mtp_linear;             // [H, 2*H]
  __nv_bfloat16* attn_norm = nullptr;  // [H]
  DsaLayerWeights dsa;
  __nv_bfloat16* ffn_norm = nullptr;   // [H]
  MoeSpineWeights moe;
  __nv_bfloat16* final_norm = nullptr; // [H]
};

struct SpineLoadOptions {
  int device_id = 0;
  bool spine_fp8 = true;     // Online quantize weights that have qscale_weight to MXFP8 1x32
  bool gdp_fp8 = false;      // Optional: also online-quantize GDP wqkv_gate & wo to MXFP8 1x32 (-1.7 GiB VRAM!)
  bool lm_head_fp8 = false;  // Optional: also online-quantize LM head to MXFP8 1x32 (-0.73 GiB VRAM, 2x faster!)
  bool embed_on_cpu = true;  // Keep tok_embeddings in pinned host RAM (0 GB VRAM)
  bool load_mtp = true;
};

// Owns all GPU & pinned-host allocations for the non-routed spine of Mistral 5 ("NemoChonk").
class SpineWeights {
 public:
  SpineWeights() = default;
  ~SpineWeights();

  SpineWeights(const SpineWeights&) = delete;
  SpineWeights& operator=(const SpineWeights&) = delete;

  void load(const CheckpointManifest& manifest, const SpineLoadOptions& opts);
  void release();

  const ModelConfig& config() const noexcept { return cfg_; }
  bool is_loaded() const noexcept { return loaded_; }
  std::size_t vram_bytes() const noexcept { return vram_bytes_; }
  std::size_t host_ram_bytes() const noexcept { return host_ram_bytes_; }

  // Token embedding table (`[vocab_size, H]` BF16) on host RAM or GPU
  bool embed_on_cpu() const noexcept { return embed_on_cpu_; }
  const __nv_bfloat16* tok_embeddings() const noexcept { return tok_embeddings_; }

  const std::vector<BlockWeights>& blocks() const noexcept { return blocks_; }
  const __nv_bfloat16* wide_readout_logit() const noexcept { return wide_readout_logit_; }
  const __nv_bfloat16* final_norm() const noexcept { return final_norm_; }
  const LinearWeight& lm_head() const noexcept { return lm_head_; }
  const MtpWeights& mtp() const noexcept { return mtp_; }

 private:
  int device_id_ = 0;
  bool loaded_ = false;
  bool embed_on_cpu_ = true;
  ModelConfig cfg_;

  std::size_t vram_bytes_ = 0;
  std::size_t host_ram_bytes_ = 0;
  std::vector<void*> gpu_allocs_;
  void* host_embed_alloc_ = nullptr;

  __nv_bfloat16* tok_embeddings_ = nullptr;
  __nv_bfloat16* wide_readout_logit_ = nullptr;
  __nv_bfloat16* final_norm_ = nullptr;
  LinearWeight lm_head_{};
  std::vector<BlockWeights> blocks_;
  MtpWeights mtp_;
};

// Dispatch a LinearWeight (BF16 or MXFP8 1x32) over `[T, K] -> [T, M]` FP32.
void launch_linear_weight_f32(
    const LinearWeight& w, const float* x, float* y, int T, cudaStream_t stream = nullptr);

}  // namespace lechaton
