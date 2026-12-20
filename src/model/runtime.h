#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "cache/expert_cache.h"
#include "kernels/head/head.h"
#include "lechaton/config.h"
#include "model/spine_weights.h"
#include "model/tap_stream.h"

namespace lechaton {

// Live 3-Stream Wide Residual steering vector for Affect Lab (0% overhead when inactive!)
struct SteeringSpec {
  std::string slug;
  std::string label;
  std::string opposite = "Opposite";
  std::string description;
  float snr = 0.0f;
  float strength = 0.0f;
  int layer_start = 16;          // 0..39 (40 fused blocks)
  int layer_end = 28;
  std::uint32_t stream_mask = 0x7u;  // 3-stream Wide Residual bitmask (S0=1, S1=2, S2=4)
  bool rms_distributed = false;
  bool directional_ablate = false;   // When true: strip positive projection along unit-L2 vector via ablate_beta
  float ablate_beta = 0.0f;          // Orthogonal projection removal factor (0 = derive from -strength)
  std::vector<float> vector;         // [H] (3072) unit-RMS direction (or unit-L2 when directional_ablate)
};

enum class TapPoolMode {
  Last,        // Single last token (legacy default when omitted)
  Mean,        // All-token mean-pool across all T tokens (matches DeepSeek/Qwen4/LFM3/Braid)
  MeanNoBos,   // All-token mean-pool skipping token 0 (BOS) when T > 1
};

enum class TapReadoutMode {
  Final,        // sigmoid(wide_readout_logit) — matches live ITAP taps
  NextBlock,    // Next block's attention reader weights (wide_readout_logit at final block)
  MeanStreams,  // Uniform 1/num_res average across the 3 wide residual streams
};

struct RuntimeOptions {
  int primary_device = -1;   // -1 = auto-select largest VRAM GPU
  int sidecar_device = -1;
  std::size_t max_ctx = 1048576;
  bool spine_fp8 = true;
  bool gdp_fp8 = false;      // Optional: online MXFP8 1x32 for GDP wqkv_gate & wo (-1.7 GiB VRAM)
  bool lm_head_fp8 = false;  // Optional: online MXFP8 1x32 for LM head (-0.73 GiB VRAM, 2x faster!)
  bool fp8_kv = true;
  bool embed_on_cpu = true;
  bool use_mtp = true;
  bool spec_mtp = true;      // Native lossless MTP speculative decoding (0% quality degradation!)
  int mtp_steps = 1;         // Speculative draft depth (1..3; 1 is fastest on single RTX 4090)
  bool use_o_direct = true;
  int io_threads = 8;
  float sticky_bias = 0.0f;  // Optional cache-aware routing nudge (0.0 = 100% exact stock routing)
  std::string tap_socket;    // Optional AF_UNIX SOCK_DGRAM path for ITAP/ITOK live telemetry
  std::vector<int> tap_blocks;  // Optional live ITAP block indices (empty => 8-layer full-model default)
  std::size_t vram_guard_bytes = 1536ULL * 1024 * 1024;   // Keep >= 1.5 GiB display VRAM free
  std::size_t ram_guard_bytes = 10ULL * 1024 * 1024 * 1024;  // Keep >= 10 GiB host RAM free
  std::size_t l1_vram_override_bytes = 0;  // 0 = auto from cudaMemGetInfo - guard
  std::size_t l2_ram_override_bytes = 0;   // 0 = auto from /proc/meminfo - guard
};

struct GenerateStats {
  int prompt_tokens = 0;
  int generated_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  int mtp_drafted = 0;
  int mtp_accepted = 0;
  ExpertCacheStats cache_stats{};
};

struct DecisionQuestionTokens {
  std::vector<std::int32_t> suffix_tokens;
  std::vector<std::vector<std::int32_t>> option_token_ids;
};

struct DecisionQuestionResult {
  std::vector<float> option_logits;
  double full_logsumexp = 0.0;
  int suffix_tokens = 0;
};

struct DecisionBatchResult {
  std::vector<DecisionQuestionResult> questions;
  int prefix_tokens = 0;
  int reused_prefix_tokens = 0;
  double prefix_ms = 0.0;
  double questions_ms = 0.0;
  bool cancelled = false;
};

// Single-token RMS-matched 3-stream Wide Residual injection for Patchscopes / SelfIE peak decoding.
struct ResidualPatch {
  int block_idx = 2;                 // Inject right AFTER this block (-1 = right after embed init, before block 0)
  int tok_slot = 0;                  // Token index in TB [0..TB-1]
  const float* d_unit_vec = nullptr; // [H] unit-RMS FP32 vector on GPU
  float scale = 1.0f;                // Scale multiplier relative to target stream RMS
  float blend = 1.0f;                // 1.0 = full replace; <1.0 = linear blend
};

struct PeakDecodeResult {
  std::vector<std::int32_t> token_ids;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  bool reused_prefix = false;
};

// Counterfactual branch-and-steer hook for live Xenobrane concept sculpting:
// Prefills tokens [0..N-2] cleanly under `base_specs` (suppressing duplicate prefill ITAP packets
// so the desktop viewer keeps the original prefix intact), injects `branch_specs` at the paused
// branch token N-1, and either holds them (`impulse_only=false`) or releases them (`impulse_only=true`).
struct BranchSteerOptions {
  std::vector<SteeringSpec> base_specs;
  std::vector<SteeringSpec> branch_specs;
  bool impulse_only = false;
  bool suppress_prefill_taps = true;
};

// Full C++20/CUDA inference engine for Mistral 5 ("NemoChonk"):
//   - 3-stream Wide Residual + 32 GDP (num_householder=3) + 8 DSA Sparse MQA + 28 Shortcut Latent MoE
//   - Shortcut-MoE overlapped expert streaming (routes on pre-mixer x_shortcut -> overlaps H2D/NVMe behind GDP/DSA!)
//   - Native 3-step MTP speculative decoding with lossless verification
class NemoChonkRuntime {
 public:
  NemoChonkRuntime(const CheckpointManifest& manifest, const RuntimeOptions& opts);
  ~NemoChonkRuntime();

  NemoChonkRuntime(const NemoChonkRuntime&) = delete;
  NemoChonkRuntime& operator=(const NemoChonkRuntime&) = delete;

  void reset_state();
  int seq_len() const noexcept { return seq_len_; }
  std::size_t kv_capacity() const noexcept { return kv_cap_; }
  const ModelConfig& config() const noexcept { return manifest_.config; }
  const SpineWeights& spine() const noexcept { return spine_; }
  const Mxfp4ExpertCache& cache() const noexcept { return *cache_; }

  // Forward a single token at `seq_len_`, advancing state by 1.
  void forward_one_token(
      std::int32_t token_id, float* host_logits_out, std::int32_t* host_argmax_out = nullptr);

  // Forward a batch of TB in [1..4] tokens at `seq_len_ .. seq_len_ + TB - 1`.
  struct BatchTapCapture {
    const std::vector<int>* blocks = nullptr;  // Requested block indices (each 0..num_blocks-1)
    TapReadoutMode readout = TapReadoutMode::Final;
    int stop_after_block = -1;                 // Early-exit block loop after this block (-1 = all)
    // Accumulation mode (`accum_buf != nullptr`): sums tokens [tok_start, tok_end) into [L, H] FP32
    float* accum_buf = nullptr;
    int tok_start = 0;
    int tok_end = 0;
    // Trajectory mode (`traj_buf != nullptr`): writes all TB tokens into [L, T_total, H] BF16
    __nv_bfloat16* traj_buf = nullptr;
    int traj_base_pos = 0;
    int traj_total_tokens = 0;
  };

  void forward_batch_tokens(
      const std::int32_t* token_ids, int TB,
      float* host_logits_out, std::int32_t* host_argmax_out,
      bool save_gdp_snaps = false, bool last_token_logits_only = false,
      int capture_extract_block = -1, bool capture_extract_all_taps = false,
      const BatchTapCapture* tap_cap = nullptr,
      const ResidualPatch* patch = nullptr);

  // Prefill a prompt of `prompt_ids`, populating logits for the last token.
  void prefill(const std::vector<std::int32_t>& prompt_ids, float* host_last_logits);

  // Live Affect Lab 3-stream Wide Residual steering (hot-swapped in <0.1 ms, 0% overhead when off)
  void set_steering(const std::vector<SteeringSpec>& specs);
  int active_steering_count() const noexcept { return active_steering_count_; }

  // Extract 3-stream weighted residual vector [H] FP32 at `block_idx` (0..39).
  std::vector<float> extract_residual(
      const std::vector<std::int32_t>& prompt_ids, int block_idx,
      TapPoolMode pool = TapPoolMode::Last, TapReadoutMode readout = TapReadoutMode::Final);

  // Extract arbitrary block residual taps [blocks.size() * H] FP32 with configurable pooling
  // (Last, Mean across all tokens, or MeanNoBos) and early-exit after max(blocks).
  std::vector<float> extract_taps(
      const std::vector<std::int32_t>& prompt_ids,
      const std::vector<int>& blocks,
      TapPoolMode pool = TapPoolMode::Mean,
      TapReadoutMode readout = TapReadoutMode::Final);

  // Active live ITAP tap block indices (default 8-layer full-model stack: 4,9,14,19,24,29,34,39)
  const std::vector<int>& tap_blocks() const noexcept { return tap_blocks_; }

  // Extract all live Xenobrane depth taps [num_taps * H] FP32 for last prompt token.
  std::vector<float> extract_taps_last_token(const std::vector<std::int32_t>& prompt_ids);

  // Extract full per-token trajectory [blocks.size() * prompt_ids.size() * H] BF16 (`uint16_t`),
  // matching Qwunner/Whalord's `/v1/state/extract_trajectory` binary `[L, T, H]` layout.
  std::vector<std::uint16_t> extract_trajectory_bf16(
      const std::vector<std::int32_t>& prompt_ids,
      const std::vector<int>& blocks,
      TapReadoutMode readout = TapReadoutMode::Final);

  // Zero-output-token decision scoring over a shared prefix + 1..N question suffixes.
  // Snapshots recurrent GDP state at `prefix_tokens.size()` (0 B extra VRAM when MTP snaps exist!)
  // and leaves the exact prefix state hot so an immediately following `generate()` skips re-prefill.
  DecisionBatchResult score_decision_batch(
      const std::vector<std::int32_t>& prefix_tokens,
      const std::vector<DecisionQuestionTokens>& questions,
      bool reuse_prefix = true,
      const std::function<bool(int, int)>& on_progress = nullptr);

  // Patchscopes / SelfIE live residual peak decoder:
  // Injects `residual_vec` [H] (RMS-matched per wide stream) at `placeholder_id` after `inject_block`
  // inside a cached few-shot prefix, then greedily decodes `max_new_tokens` concept tokens.
  // Automatically suppresses live ITAP emission and steering during decoding, and restores prefix cache.
  PeakDecodeResult decode_patchscope(
      const std::vector<std::int32_t>& prefix_ids,
      std::int32_t placeholder_id,
      const std::vector<std::int32_t>& suffix_ids,
      const std::vector<float>& residual_vec,
      int inject_block = 2,
      int max_new_tokens = 10,
      float patch_scale = 1.0f,
      float patch_blend = 1.0f,
      std::int32_t eos_id = 2,
      std::int32_t newline_id = -1,
      std::int32_t think_open_id = -1);

  // End-to-end generation loop with token callback (returns generated token IDs and timing stats).
  std::vector<std::int32_t> generate(
      const std::vector<std::int32_t>& prompt_ids,
      int max_new_tokens,
      const kernels::SamplingParams& sampling,
      std::int32_t eos_id,
      const std::function<bool(std::int32_t)>& on_token,
      GenerateStats* out_stats = nullptr,
      const std::function<void(int, int)>& on_prefill = nullptr,
      const BranchSteerOptions* branch_steer = nullptr);

 private:
  static constexpr int kMaxBatch = 4;

  void allocate_state_and_scratch();
  void free_state_and_scratch();
  void ensure_kv_capacity(std::size_t needed_tokens);
  void rollback_gdp_to_snap(int snap_idx);
  void save_decision_prefix_snap();
  void restore_decision_prefix_snap();

  void embed_tokens_to_gpu(const std::int32_t* token_ids, int TB, float* d_dst_h);
  void run_gdp_block_batch(const BlockWeights& bw, const float* d_x_attn, float* d_out,
                           int TB, bool save_snaps);
  void run_dsa_block_batch(const DsaLayerWeights& dsa, int dsa_slot, int base_pos, int TB,
                           const float* d_x_attn, float* d_out, bool is_mtp);
  void run_mtp_batch(const std::int32_t* token_ids, const float* d_prev_h, int TB,
                     int mtp_base_pos, float* d_out_h,
                     float* host_logits_out, std::int32_t* host_argmax_out,
                     bool need_last_logits);

  CheckpointManifest manifest_;
  RuntimeOptions opts_;
  SpineWeights spine_;
  std::unique_ptr<Mxfp4ExpertCache> cache_;

  cudaStream_t compute_stream_ = nullptr;
  cudaStream_t copy_stream_ = nullptr;
  cudaEvent_t copy_done_ev_ = nullptr;
  cudaEvent_t route_ready_ev_ = nullptr;
  cudaEvent_t meta_done_ev_ = nullptr;

  int seq_len_ = 0;

  // Recurrent GDP states (32 layers) + 4-step MTP rollback snapshots (96 + 24.75 MiB):
  //   d_gdp_ssm_[l]       : [n_v_heads, v_dim, k_dim] FP32
  //   d_gdp_conv_[l]      : [k-1, conv_dim] FP32
  //   d_gdp_ssm_snaps_[l] : [kMaxBatch, n_v_heads, v_dim, k_dim] FP32
  //   d_gdp_conv_snaps_[l]: [kMaxBatch, k-1, conv_dim] FP32
  std::vector<float*> d_gdp_ssm_;
  std::vector<float*> d_gdp_conv_;
  std::vector<float*> d_gdp_ssm_snaps_;
  std::vector<float*> d_gdp_conv_snaps_;

  // DSA Sparse MQA KV caches (8 backbone layers + 1 optional MTP layer):
  //   Elastic capacity starts at min(max_ctx, 32768) and grows on demand up to max_ctx (1M)!
  //   FP8: [kv_cap_, 528] uint8;  BF16: [kv_cap_, 512] bf16
  //   Indexer K: [kv_cap_, 132] uint8
  std::size_t kv_cap_ = 0;
  std::vector<void*> d_dsa_kv_;
  std::vector<std::uint8_t*> d_dsa_idx_k_;
  void* d_mtp_kv_ = nullptr;
  std::uint8_t* d_mtp_idx_k_ = nullptr;

  // Reusable GPU activation scratch buffers (single-token decode)
  float* d_embed_ = nullptr;         // [H]
  float* d_streams_ = nullptr;       // [num_residuals * H]
  float* d_x_attn_ = nullptr;        // [H]
  float* d_x_shortcut_ = nullptr;    // [H]
  float* d_x_ffn_ = nullptr;         // [H]
  float* d_mixer_out_ = nullptr;     // [H]
  float* d_shared_out_ = nullptr;    // [H]
  float* d_routed_out_ = nullptr;    // [H]
  float* d_ffn_mid_ = nullptr;       // [max(hidden_dim, expert_hidden_dim * n_shared)]
  float* d_routed_in_ = nullptr;     // [latent_dim]
  float* d_routed_lat_ = nullptr;    // [latent_dim]
  float* d_routed_norm_ = nullptr;   // [latent_dim]
  float* d_exp_act_ = nullptr;       // [num_experts_per_tok * expert_hidden_dim]
  float* d_exp_partial_ = nullptr;   // [num_experts_per_tok * latent_dim]
  float* d_router_logits_ = nullptr; // [num_experts]
  int* d_topk_ids_ = nullptr;        // [top_k]
  float* d_topk_weights_ = nullptr;  // [top_k]
  std::uint8_t* d_res_mask_ = nullptr;  // [num_experts]

  // GDP scratch (sized for kMaxBatch=4!)
  float* d_gdp_qkv_gate_ = nullptr;    // [kMaxBatch, conv_dim + out_dim]
  float* d_gdp_decay_beta_ = nullptr;  // [kMaxBatch, n_v_heads * (1 + P)]
  float* d_gdp_qkv_ = nullptr;         // [kMaxBatch, conv_dim] (unpacked when TB > 1)
  float* d_gdp_gate_ = nullptr;        // [kMaxBatch, out_dim]
  float* d_gdp_decay_ = nullptr;       // [kMaxBatch, n_v_heads]
  float* d_gdp_beta_ = nullptr;        // [kMaxBatch, n_v_heads * P]
  float* d_gdp_o_ = nullptr;           // [kMaxBatch, out_dim]
  float* d_gdp_onorm_ = nullptr;       // [kMaxBatch, out_dim]

  // DSA scratch (sized for kMaxBatch=4!)
  float* d_dsa_qkv_ = nullptr;       // [kMaxBatch, (n_heads + 2 * n_kv_heads) * head_dim]
  float* d_dsa_q_ = nullptr;         // [kMaxBatch, n_heads * head_dim]
  float* d_dsa_k_ = nullptr;         // [kMaxBatch, n_kv_heads * head_dim]
  float* d_dsa_v_ = nullptr;         // [kMaxBatch, n_kv_heads * head_dim]
  float* d_dsa_o_ = nullptr;         // [kMaxBatch, n_heads * head_dim]
  float* d_idx_qin_ = nullptr;       // [kMaxBatch, H]
  float* d_idx_q_ = nullptr;         // [kMaxBatch, idx_heads * idx_head_dim]
  float* d_idx_kw_ = nullptr;        // [kMaxBatch, idx_head_dim + idx_heads]
  float* d_idx_k_ = nullptr;         // [kMaxBatch, idx_head_dim]
  float* d_idx_w_ = nullptr;         // [kMaxBatch, idx_heads]
  float* d_idx_scores_ = nullptr;    // [max_ctx]
  int* d_idx_topk_ = nullptr;        // [index_topk]

  // Output / MTP scratch
  float* d_final_h_ = nullptr;       // [kMaxBatch, H]
  float* d_last_h_ = nullptr;        // [H] last accepted target hidden state for MTP
  float* d_logits_ = nullptr;        // [kMaxBatch, vocab_size]
  std::int32_t* d_argmax_id_ = nullptr;  // [kMaxBatch]
  float* d_mtp_cat_ = nullptr;       // [2 * H]
  float* d_mtp_h_ = nullptr;         // [H]
  float* d_mtp_prev_h_ = nullptr;    // [H]
  float* d_mtp_res_ = nullptr;       // [H]

  // Host pinned scratch for fast router D2H, embed H2D & greedy argmax D2H (sized for kMaxBatch=4)
  float* h_embed_tmp_ = nullptr;         // [kMaxBatch * H]
  int* h_topk_ids_ = nullptr;            // [kMaxBatch * top_k]
  float* h_topk_weights_ = nullptr;      // [kMaxBatch * top_k]
  std::int32_t* h_argmax_id_ = nullptr;  // [kMaxBatch]
  std::vector<std::uint8_t> h_res_mask_;

  // Live ITAP/ITOK telemetry & Xenobrane tap capture (default 8-layer full-model stack, up to 40 blocks)
  std::unique_ptr<TapStreamer> tap_streamer_;
  __nv_bfloat16* d_tap_buf_ = nullptr;   // [kMaxBatch, num_taps, H] BF16
  float* d_extract_buf_ = nullptr;       // [extract_buf_slots_, H] FP32 for exact extraction
  std::size_t extract_buf_slots_ = 0;
  std::vector<int> tap_blocks_ = {4, 9, 14, 19, 24, 29, 34, 39};

  // Live Affect Lab 3-stream Wide Residual steering table ([num_blocks, num_res, H] FP32)
  // + Directional Ablation table (up to kMaxAblate pinned suppressed concept directions)
  static constexpr int kMaxAblate = 16;
  float* d_steer_table_ = nullptr;
  float* d_ablate_vecs_ = nullptr;         // [kMaxAblate * H] FP32 unit-L2 directions
  float* d_ablate_betas_ = nullptr;        // [kMaxAblate] FP32 projection factors (>0)
  std::uint32_t* d_ablate_smasks_ = nullptr;  // [kMaxAblate] uint32 stream masks
  float* d_patch_vec_ = nullptr;   // [H] FP32 unit-RMS Patchscopes/SelfIE injection vector
  bool suppress_taps_ = false;     // Temporarily suppress live ITAP emissions during internal probes
  std::vector<std::uint8_t> steer_block_active_;
  std::vector<std::uint32_t> ablate_block_mask_;
  int active_ablate_count_ = 0;
  bool has_active_steering_ = false;
  int active_steering_count_ = 0;

  // Decision-mode & Auto-Think shared-prefix snapshot state (0 B extra VRAM when MTP snaps exist!)
  std::vector<std::int32_t> prefix_snap_tokens_;
  std::vector<float> prefix_snap_logits_;
  bool prefix_snap_valid_ = false;
  bool prefix_snap_mtp_primed_ = false;
  std::vector<std::vector<float>> h_gdp_ssm_snap_;
  std::vector<std::vector<float>> h_gdp_conv_snap_;
};

}  // namespace lechaton
