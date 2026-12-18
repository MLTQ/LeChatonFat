#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "core/cuda_check.h"
#include "kernels/common/dense.cuh"
#include "kernels/common/mxfp4.cuh"
#include "kernels/dsa/dsa.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "kernels/resid/wide_residual.h"
#include "lechaton/config.h"

namespace {

template <typename Fn>
double bench_kernel_us(Fn&& fn, int warmup, int iters, cudaStream_t stream) {
  for (int i = 0; i < warmup; ++i) fn();
  LECHATON_CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaEvent_t ev0, ev1;
  LECHATON_CUDA_CHECK(cudaEventCreate(&ev0));
  LECHATON_CUDA_CHECK(cudaEventCreate(&ev1));
  LECHATON_CUDA_CHECK(cudaEventRecord(ev0, stream));
  for (int i = 0; i < iters; ++i) fn();
  LECHATON_CUDA_CHECK(cudaEventRecord(ev1, stream));
  LECHATON_CUDA_CHECK(cudaEventSynchronize(ev1));
  float ms = 0.0f;
  LECHATON_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
}

}  // namespace

int main(int argc, char** argv) {
  int device = -1;
  int iters = 100;
  int ctx_len = 32768;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--device" && i + 1 < argc) device = std::stoi(argv[++i]);
    else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
    else if (a == "--ctx" && i + 1 < argc) ctx_len = std::stoi(argv[++i]);
  }

  // Pick fastest/largest GPU automatically if --device not specified
  if (device < 0) {
    int count = 0;
    LECHATON_CUDA_CHECK(cudaGetDeviceCount(&count));
    std::size_t best_mem = 0;
    device = 0;
    for (int d = 0; d < count; ++d) {
      cudaDeviceProp p{};
      cudaGetDeviceProperties(&p, d);
      if (p.totalGlobalMem > best_mem) {
        best_mem = p.totalGlobalMem;
        device = d;
      }
    }
  }
  LECHATON_CUDA_CHECK(cudaSetDevice(device));
  cudaDeviceProp prop{};
  LECHATON_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "=== LeChatonFat Kernel Microbenchmark (NemoChonk-Nano-95B-A7B geometry) ===\n";
  std::cout << "  GPU: [" << device << "] " << prop.name << " (sm_" << prop.major << prop.minor
            << ", " << (static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0))
            << " GiB)\n\n";

  const auto cfg = lechaton::ModelConfig::nemo_chonk_nano_default();
  cudaStream_t stream = nullptr;
  LECHATON_CUDA_CHECK(cudaStreamCreate(&stream));

  // 1. MXFP4 Routed Expert (rotate across 48 experts = 160 MB > 72 MB L2 for true cold-VRAM BW!)
  const std::size_t exp_bytes = cfg.moe.expert_mxfp4_bytes();
  const int kExpRing = 48;
  std::uint8_t* d_exp_ring = nullptr;
  float *d_lat_in = nullptr, *d_exp_act = nullptr, *d_lat_out = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_exp_ring, static_cast<std::size_t>(kExpRing) * exp_bytes));
  LECHATON_CUDA_CHECK(cudaMemset(d_exp_ring, 0x33, static_cast<std::size_t>(kExpRing) * exp_bytes));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_lat_in, 4 * cfg.moe.expert_latent_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_exp_act, 4 * cfg.moe.expert_hidden_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_lat_out, 4 * cfg.moe.expert_latent_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMemset(d_lat_in, 0, 4 * cfg.moe.expert_latent_dim * sizeof(float)));

  int exp_cur = 0;
  const double mxfp4_1tok_us = bench_kernel_us([&]() {
    const void* ep = d_exp_ring + static_cast<std::size_t>(exp_cur++ % kExpRing) * exp_bytes;
    lechaton::kernels::launch_moe_mxfp4_expert_f32(
        ep, d_lat_in, d_exp_act, d_lat_out,
        cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, 16.0f, 0.316f, stream);
  }, 20, iters, stream);
  const double mxfp4_bw_gbs = (static_cast<double>(exp_bytes) / 1e9) / (mxfp4_1tok_us / 1e6);

  const float rw4[4] = {0.3f, 0.3f, 0.3f, 0.3f};
  const double mxfp4_4tok_us = bench_kernel_us([&]() {
    const void* ep = d_exp_ring + static_cast<std::size_t>(exp_cur++ % kExpRing) * exp_bytes;
    lechaton::kernels::launch_moe_mxfp4_expert_batch_f32(
        ep, d_lat_in, d_exp_act, d_lat_out, 4,
        cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, 16.0f, rw4, stream);
  }, 20, iters, stream);

  std::cout << "  [MoE MXFP4 Expert 3.19 MiB] 1-tok: " << std::setw(7) << mxfp4_1tok_us << " us ("
            << std::setw(6) << mxfp4_bw_gbs << " GB/s) | 4-tok MTP batch: " << std::setw(7)
            << mxfp4_4tok_us << " us (" << (mxfp4_4tok_us / 4.0) << " us/tok)\n";

  // 2. Shared Expert: BF16 vs MXFP8 1x32 (rotate across >150 MB ring for honest cold-HBM BW!)
  const int kBf16Ring = 8;   // 8 x 25.17 MB = 201 MB
  const int kFp8Ring = 12;   // 12 x 12.97 MB = 156 MB
  __nv_bfloat16* d_bf16_w = nullptr;
  std::uint8_t *d_fp8_w = nullptr, *d_fp8_s = nullptr;
  float *d_h = nullptr, *d_mid = nullptr, *d_h2 = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_bf16_w, static_cast<std::size_t>(kBf16Ring) * 4096ULL * 3072 * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_fp8_w, static_cast<std::size_t>(kFp8Ring) * 4096ULL * 3072));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_fp8_s, static_cast<std::size_t>(kFp8Ring) * 4096ULL * (3072 / 32)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_h, cfg.dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_mid, 12288 * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_h2, cfg.dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMemset(d_fp8_s, 127, static_cast<std::size_t>(kFp8Ring) * 4096ULL * (3072 / 32)));

  int b_cur = 0, f_cur = 0;
  const double bf16_sh_us = bench_kernel_us([&]() {
    const __nv_bfloat16* wp = d_bf16_w + static_cast<std::size_t>(b_cur++ % kBf16Ring) * 4096ULL * 3072;
    lechaton::kernels::launch_bf16_matvec_f32(wp, d_h, d_mid, 1, 4096, 3072, stream);
  }, 20, iters, stream);
  const double fp8_sh_us = bench_kernel_us([&]() {
    const int idx = f_cur++ % kFp8Ring;
    lechaton::kernels::launch_mxfp8_1x32_matvec_f32(
        d_fp8_w + static_cast<std::size_t>(idx) * 4096ULL * 3072,
        d_fp8_s + static_cast<std::size_t>(idx) * 4096ULL * (3072 / 32),
        d_h, d_mid, 1, 4096, 3072, stream);
  }, 20, iters, stream);

  std::cout << "  [Linear 4096x3072]          BF16 : " << std::setw(7) << bf16_sh_us << " us ("
            << ((4096.0 * 3072.0 * 2.0 / 1e9) / (bf16_sh_us / 1e6)) << " GB/s) | MXFP8 1x32: "
            << std::setw(7) << fp8_sh_us << " us ("
            << ((4096.0 * 3072.0 * 1.03125 / 1e9) / (fp8_sh_us / 1e6)) << " GB/s)\n";

  // 3. 3-Stream Wide Residual Dual Read + RMSNorm & Write
  float* d_streams = nullptr;
  __nv_bfloat16 *d_logits3 = nullptr, *d_norm = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_streams, 3 * cfg.dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_logits3, 3 * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_norm, cfg.dim * sizeof(__nv_bfloat16)));

  const double wr_dual_us = bench_kernel_us([&]() {
    lechaton::kernels::launch_wide_resid_dual_read_rmsnorm_f32(
        d_streams, d_logits3, d_norm, d_h, d_logits3, d_norm, d_h2, 1, cfg.dim, 3, 1e-5f, stream);
  }, 20, iters, stream);
  const double wr_write_us = bench_kernel_us([&]() {
    lechaton::kernels::launch_wide_resid_write_f32(
        d_streams, d_h, d_h2, d_logits3, d_logits3, 1, cfg.dim, 3, 0.1f, stream);
  }, 20, iters, stream);
  std::cout << "  [Wide Residual 3-stream]    DualRead+RMS: " << std::setw(5) << wr_dual_us
            << " us | Write: " << std::setw(5) << wr_write_us << " us\n";

  // 4. GDP (Gated DeltaProduct num_householder=3) Recurrence + Conv1D + Mamba2 O-Norm
  float *d_qkv = nullptr, *d_conv_st = nullptr, *d_ssm = nullptr, *d_dec = nullptr, *d_bet = nullptr,
        *d_gdp_o = nullptr, *d_gdp_g = nullptr;
  __nv_bfloat16 *d_conv_w = nullptr, *d_alog = nullptr, *d_dtb = nullptr, *d_onw = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_qkv, cfg.gdp.conv_dim() * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_conv_st, 3 * cfg.gdp.conv_dim() * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_ssm, cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_dec, cfg.gdp.n_v_heads * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_bet, cfg.gdp.n_v_heads * cfg.gdp.num_householder * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_gdp_o, cfg.gdp.out_dim() * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_gdp_g, cfg.gdp.out_dim() * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_conv_w, cfg.gdp.conv_dim() * 4 * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_alog, cfg.gdp.n_v_heads * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_dtb, cfg.gdp.n_v_heads * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_onw, cfg.gdp.out_dim() * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMemset(d_ssm, 0, cfg.gdp.n_v_heads * cfg.gdp.v_head_dim * cfg.gdp.qk_head_dim * sizeof(float)));

  const double gdp_core_us = bench_kernel_us([&]() {
    lechaton::kernels::launch_gdp_conv1d_silu_f32(d_qkv, d_conv_st, d_conv_w, 1, cfg.gdp.conv_dim(), 4, stream);
    lechaton::kernels::launch_gdp_recurrence_f32(
        d_qkv, d_dec, d_bet, d_alog, d_dtb, d_ssm, d_gdp_o, 1,
        cfg.gdp.n_v_heads, cfg.gdp.qk_head_dim, cfg.gdp.v_head_dim, cfg.gdp.num_householder,
        false, -20.0f, stream);
    lechaton::kernels::launch_gdp_mamba2_o_norm_f32(
        d_gdp_o, d_gdp_g, d_onw, d_gdp_o, 1, cfg.gdp.n_v_heads, cfg.gdp.v_head_dim, 1e-5f, stream);
  }, 20, iters, stream);
  std::cout << "  [GDP Core P=3 (24x64x128)]  Conv1D+Recurrence+Mamba2Gate: " << std::setw(6)
            << gdp_core_us << " us\n";

  // 5. DSA Sparse MQA (16Q:1KV, D=256, topk=2048, FP8 528B KV) + Lightning Indexer @ ctx_len
  std::uint8_t *d_kv_fp8 = nullptr, *d_idx_k_fp8 = nullptr;
  float *d_dsa_q = nullptr, *d_dsa_o = nullptr, *d_idx_q = nullptr, *d_idx_w = nullptr, *d_scores = nullptr;
  int* d_topk = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_kv_fp8, static_cast<std::size_t>(ctx_len) * lechaton::kernels::kDsaFp8KvRowBytes));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_idx_k_fp8, static_cast<std::size_t>(ctx_len) * lechaton::kernels::kDsaFp8IdxRowBytes));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_dsa_q, cfg.n_heads * cfg.head_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_dsa_o, cfg.n_heads * cfg.head_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_idx_q, cfg.dsa.n_heads * cfg.dsa.head_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_idx_w, cfg.dsa.n_heads * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_scores, ctx_len * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_topk, cfg.dsa.topk * sizeof(int)));
  lechaton::kernels::launch_dsa_select_topk_f32(d_scores, d_topk, 2048, 2048, stream);

  const double dsa_idx_us = bench_kernel_us([&]() {
    lechaton::kernels::launch_dsa_indexer_score_fp8_f32(
        d_idx_q, d_idx_w, d_idx_k_fp8, d_scores, ctx_len, cfg.dsa.n_heads, cfg.dsa.head_dim, stream);
    lechaton::kernels::launch_dsa_select_topk_f32(d_scores, d_topk, ctx_len, cfg.dsa.topk, stream);
  }, 10, iters / 2, stream);

  const double dsa_attn_us = bench_kernel_us([&]() {
    lechaton::kernels::launch_dsa_sparse_mqa_attn_f32(
        d_dsa_q, d_kv_fp8, d_topk, d_dsa_o, cfg.n_heads, cfg.head_dim, cfg.dsa.topk, true, stream);
  }, 20, iters, stream);
  std::cout << "  [DSA Sparse MQA FP8]        Indexer(@" << ctx_len << "): " << std::setw(6)
            << dsa_idx_us << " us | TopK-2048 Attn: " << std::setw(6) << dsa_attn_us << " us\n";

  // 6. Projected full 95B-A7B token time on this GPU
  const double total_routed_compute_ms = (28.0 * 10.0 * mxfp4_1tok_us) / 1000.0;
  // Spine active bytes in MXFP8 mode: ~3.42 GB GDP BF16 + ~1.88 GB MXFP8 (DSA+shared+dense) + 0.35 GB routers + 1.61 GB LM head = ~7.26 GB
  const double measured_bf16_gbs = (4096.0 * 3072.0 * 2.0 / 1e9) / (bf16_sh_us / 1e6);
  const double measured_fp8_gbs = (4096.0 * 3072.0 * 1.03125 / 1e9) / (fp8_sh_us / 1e6);
  const double est_spine_ms =
      (3.42 + 0.35 + 1.61) / measured_bf16_gbs * 1000.0 +
      (1.88 / measured_fp8_gbs) * 1000.0 +
      (32.0 * gdp_core_us + 8.0 * (dsa_attn_us + dsa_idx_us)) / 1000.0;

  std::cout << "\n=== Projected NemoChonk-Nano-95B-A7B Decode Throughput (on " << prop.name << ") ===\n";
  std::cout << "  Active Spine + GDP + DSA + LM Head : " << est_spine_ms << " ms/tok\n";
  std::cout << "  280 Active MXFP4 Experts (L1 GPU)  : " << total_routed_compute_ms << " ms/tok\n";
  std::cout << "  ---------------------------------------------------------------\n";
  for (double l1_hit : {1.00, 0.75, 0.50}) {
    // Remaining misses stream from L2 Pinned RAM over PCIe 4.0 x16 (~24 GB/s), partially overlapped
    // behind GDP/DSA + shared expert via Shortcut MoE (~50% hidden!).
    const double miss_gb = (1.0 - l1_hit) * (280.0 * static_cast<double>(exp_bytes) / 1e9);
    const double exposed_pcie_ms = std::max(0.0, (miss_gb / 24.0) * 1000.0 - 0.35 * est_spine_ms);
    const double tot_ms = est_spine_ms + total_routed_compute_ms + exposed_pcie_ms;
    std::cout << "  L1 Hit=" << std::setw(3) << static_cast<int>(l1_hit * 100)
              << "% (L2 PCIe miss=" << std::setw(5) << (miss_gb * 1000.0) << " MB) : "
              << std::setw(6) << tot_ms << " ms/tok -> " << std::setw(5) << (1000.0 / tot_ms)
              << " tok/s (est. w/ MTP-3: ~" << std::setw(5) << (2.2 * 1000.0 / tot_ms) << " tok/s)\n";
  }

  cudaStreamDestroy(stream);
  return 0;
}
