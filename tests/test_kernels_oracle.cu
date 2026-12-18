#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <vector>

#define LECHATON_TEST_CHECK(cond)                                                        \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

#include "core/cuda_check.h"
#include "kernels/common/dense.cuh"
#include "kernels/common/mxfp4.cuh"
#include "kernels/dsa/dsa.h"
#include "kernels/gdp/gdp.h"
#include "kernels/head/head.h"
#include "kernels/moe/moe.h"
#include "kernels/resid/wide_residual.h"

namespace {

double e2m1_decode_cpu(std::uint8_t n) {
  static constexpr double kMag[8] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0};
  const double v = kMag[n & 7u];
  return (n & 8u) ? -v : v;
}

double ue8m0_decode_cpu(std::uint8_t e) {
  if (e == 255u) return 0.0;
  if (e == 0u) return std::ldexp(1.0, -127);
  return std::ldexp(1.0, static_cast<int>(e) - 127);
}

double max_abs_diff(const std::vector<float>& gpu, const std::vector<double>& ref) {
  LECHATON_TEST_CHECK(gpu.size() == ref.size());
  double m = 0.0;
  for (std::size_t i = 0; i < gpu.size(); ++i) {
    m = std::max(m, std::abs(static_cast<double>(gpu[i]) - ref[i]));
  }
  return m;
}

double rel_rms(const std::vector<float>& gpu, const std::vector<double>& ref) {
  double err2 = 0.0, ref2 = 0.0;
  for (std::size_t i = 0; i < gpu.size(); ++i) {
    const double d = static_cast<double>(gpu[i]) - ref[i];
    err2 += d * d;
    ref2 += ref[i] * ref[i];
  }
  return std::sqrt(err2 / std::max(ref2, 1e-30));
}

void test_mxfp4_latent_expert_oracle() {
  const int L = 768;
  const int H = 4096;
  const float clamp = 16.0f;
  const float rw = 0.316f;
  const std::size_t w1_w_sz = static_cast<std::size_t>(H) * (L / 2);
  const std::size_t w1_s_sz = static_cast<std::size_t>(H) * (L / 32);
  const std::size_t w2_w_sz = static_cast<std::size_t>(L) * (H / 2);
  const std::size_t w2_s_sz = static_cast<std::size_t>(L) * (H / 32);
  const std::size_t blob_sz = w1_w_sz + w1_s_sz + w2_w_sz + w2_s_sz;

  std::mt19937 rng(1234);
  std::uniform_int_distribution<int> byte_d(0, 255);
  std::uniform_int_distribution<int> exp_d(120, 127);
  std::normal_distribution<float> norm_d(0.0f, 0.25f);

  std::vector<std::uint8_t> blob(blob_sz);
  for (std::size_t i = 0; i < w1_w_sz; ++i) blob[i] = static_cast<std::uint8_t>(byte_d(rng));
  for (std::size_t i = 0; i < w1_s_sz; ++i) blob[w1_w_sz + i] = static_cast<std::uint8_t>(exp_d(rng));
  for (std::size_t i = 0; i < w2_w_sz; ++i) blob[w1_w_sz + w1_s_sz + i] = static_cast<std::uint8_t>(byte_d(rng));
  for (std::size_t i = 0; i < w2_s_sz; ++i) blob[w1_w_sz + w1_s_sz + w2_w_sz + i] = static_cast<std::uint8_t>(exp_d(rng));

  std::vector<float> x(L);
  for (int i = 0; i < L; ++i) x[i] = norm_d(rng);

  // FP64 CPU reference
  std::vector<double> act_ref(H, 0.0);
  for (int r = 0; r < H; ++r) {
    double acc = 0.0;
    for (int blk = 0; blk < L / 32; ++blk) {
      const double sc = ue8m0_decode_cpu(blob[w1_w_sz + static_cast<std::size_t>(r) * (L / 32) + blk]);
      double bacc = 0.0;
      for (int j = 0; j < 16; ++j) {
        const std::uint8_t b = blob[static_cast<std::size_t>(r) * (L / 2) + blk * 16 + j];
        bacc += e2m1_decode_cpu(b & 0xFu) * x[blk * 32 + 2 * j];
        bacc += e2m1_decode_cpu((b >> 4) & 0xFu) * x[blk * 32 + 2 * j + 1];
      }
      acc += bacc * sc;
    }
    const double c = clamp * std::tanh(acc / clamp);
    const double relu = (c > 0.0) ? c : 0.0;
    act_ref[r] = relu * relu * rw;
  }
  std::vector<double> y_ref(L, 0.5);
  const std::size_t w2_w_off = w1_w_sz + w1_s_sz;
  const std::size_t w2_s_off = w2_w_off + w2_w_sz;
  for (int r = 0; r < L; ++r) {
    double acc = 0.0;
    for (int blk = 0; blk < H / 32; ++blk) {
      const double sc = ue8m0_decode_cpu(blob[w2_s_off + static_cast<std::size_t>(r) * (H / 32) + blk]);
      double bacc = 0.0;
      for (int j = 0; j < 16; ++j) {
        const std::uint8_t b = blob[w2_w_off + static_cast<std::size_t>(r) * (H / 2) + blk * 16 + j];
        bacc += e2m1_decode_cpu(b & 0xFu) * act_ref[blk * 32 + 2 * j];
        bacc += e2m1_decode_cpu((b >> 4) & 0xFu) * act_ref[blk * 32 + 2 * j + 1];
      }
      acc += bacc * sc;
    }
    y_ref[r] += acc;
  }

  void* d_blob = nullptr;
  float *d_x = nullptr, *d_act = nullptr, *d_y = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_blob, blob_sz));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_x, L * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_act, H * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_y, L * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_blob, blob.data(), blob_sz, cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_x, x.data(), L * sizeof(float), cudaMemcpyHostToDevice));
  std::vector<float> y_init(L, 0.5f);
  LECHATON_CUDA_CHECK(cudaMemcpy(d_y, y_init.data(), L * sizeof(float), cudaMemcpyHostToDevice));

  lechaton::kernels::launch_moe_mxfp4_expert_f32(d_blob, d_x, d_act, d_y, L, H, clamp, rw);
  LECHATON_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> y_gpu(L);
  LECHATON_CUDA_CHECK(cudaMemcpy(y_gpu.data(), d_y, L * sizeof(float), cudaMemcpyDeviceToHost));
  const double rr = rel_rms(y_gpu, y_ref);
  std::cout << "[PASS] MXFP4 Latent Expert (768->4096->768) rel_rms=" << rr << "\n";
  LECHATON_TEST_CHECK(rr < 2e-3);

  cudaFree(d_blob); cudaFree(d_x); cudaFree(d_act); cudaFree(d_y);
}

void test_mxfp8_1x32_oracle() {
  const int M = 256, K = 512;
  std::mt19937 rng(77);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<__nv_bfloat16> w_bf16(M * K);
  std::vector<float> qscale(M * (K / 32));
  std::vector<float> x(K);
  for (int i = 0; i < K; ++i) x[i] = nd(rng);
  for (int r = 0; r < M; ++r) {
    for (int bk = 0; bk < K / 32; ++bk) {
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        const float v = nd(rng);
        w_bf16[r * K + bk * 32 + j] = __float2bfloat16(v);
        amax = std::max(amax, std::abs(__bfloat162float(w_bf16[r * K + bk * 32 + j])));
      }
      // Power-of-two UE8M0 scale
      const float raw = std::max(amax, 1e-6f) / 448.0f;
      int exp_i = 0;
      std::frexp(raw, &exp_i);
      qscale[r * (K / 32) + bk] = std::ldexp(1.0f, exp_i);
    }
  }

  // Reference: BF16 matvec
  std::vector<double> y_ref(M, 0.0);
  for (int r = 0; r < M; ++r) {
    for (int c = 0; c < K; ++c) {
      y_ref[r] += static_cast<double>(__bfloat162float(w_bf16[r * K + c])) * x[c];
    }
  }

  __nv_bfloat16* d_w = nullptr;
  float *d_qs = nullptr, *d_x = nullptr, *d_y = nullptr;
  std::uint8_t *d_fp8 = nullptr, *d_s = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_w, M * K * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_qs, M * (K / 32) * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_y, M * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_fp8, M * K));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_s, M * (K / 32)));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_w, w_bf16.data(), M * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_qs, qscale.data(), M * (K / 32) * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_x, x.data(), K * sizeof(float), cudaMemcpyHostToDevice));

  lechaton::kernels::launch_quantize_bf16_to_mxfp8_1x32(d_w, d_qs, d_fp8, d_s, M, K);
  lechaton::kernels::launch_mxfp8_1x32_matvec_f32(d_fp8, d_s, d_x, d_y, 1, M, K);
  LECHATON_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> y_gpu(M);
  LECHATON_CUDA_CHECK(cudaMemcpy(y_gpu.data(), d_y, M * sizeof(float), cudaMemcpyDeviceToHost));
  const double rr = rel_rms(y_gpu, y_ref);
  std::cout << "[PASS] Online BF16->MXFP8 1x32 GEMV rel_rms=" << rr << "\n";
  LECHATON_TEST_CHECK(rr < 0.04);  // FP8 E4M3 quantization noise is ~2-3%

  cudaFree(d_w); cudaFree(d_qs); cudaFree(d_x); cudaFree(d_y); cudaFree(d_fp8); cudaFree(d_s);
}

void test_wide_residual_oracle() {
  const int H = 3072, S = 3;
  const float max_forget = 0.1f, eps = 1e-5f;
  std::mt19937 rng(42);
  std::normal_distribution<float> nd(0.0f, 0.8f);

  std::vector<float> streams(S * H), upd(H), extra(H);
  std::vector<__nv_bfloat16> wl(S), rl(S), rd1(S), rd2(S), nw1(H), nw2(H);
  for (auto& v : streams) v = nd(rng);
  for (auto& v : upd) v = nd(rng);
  for (auto& v : extra) v = nd(rng);
  for (int s = 0; s < S; ++s) {
    wl[s] = __float2bfloat16(nd(rng));
    rl[s] = __float2bfloat16(nd(rng));
    rd1[s] = __float2bfloat16(nd(rng));
    rd2[s] = __float2bfloat16(nd(rng));
  }
  for (int i = 0; i < H; ++i) {
    nw1[i] = __float2bfloat16(1.0f + 0.1f * nd(rng));
    nw2[i] = __float2bfloat16(1.0f + 0.1f * nd(rng));
  }

  // FP64 CPU reference
  std::vector<double> s_ref(S * H);
  for (int s = 0; s < S; ++s) {
    const double w = 2.0 / (1.0 + std::exp(-static_cast<double>(__bfloat162float(wl[s]))));
    const double ret = 1.0 - max_forget / (1.0 + std::exp(static_cast<double>(__bfloat162float(rl[s]))));
    for (int i = 0; i < H; ++i) {
      s_ref[s * H + i] = streams[s * H + i] * ret + (static_cast<double>(upd[i]) + extra[i]) * w;
    }
  }
  auto read_rms_ref = [&](const std::vector<__nv_bfloat16>& rlog, const std::vector<__nv_bfloat16>& nw) {
    std::vector<double> out(H, 0.0);
    double ss = 0.0;
    for (int i = 0; i < H; ++i) {
      double mix = 0.0;
      for (int s = 0; s < S; ++s) {
        const double rf = 1.0 / (1.0 + std::exp(-static_cast<double>(__bfloat162float(rlog[s]))));
        mix += rf * s_ref[s * H + i];
      }
      out[i] = mix;
      ss += mix * mix;
    }
    const double inv = 1.0 / std::sqrt(ss / H + eps);
    for (int i = 0; i < H; ++i) out[i] *= inv * static_cast<double>(__bfloat162float(nw[i]));
    return out;
  };
  const auto o1_ref = read_rms_ref(rd1, nw1);
  const auto o2_ref = read_rms_ref(rd2, nw2);

  float *d_s = nullptr, *d_u = nullptr, *d_e = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
  __nv_bfloat16 *d_wl = nullptr, *d_rl = nullptr, *d_rd1 = nullptr, *d_rd2 = nullptr, *d_nw1 = nullptr, *d_nw2 = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_s, S * H * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_u, H * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_e, H * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_o1, H * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_o2, H * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_wl, S * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_rl, S * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_rd1, S * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_rd2, S * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_nw1, H * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_nw2, H * sizeof(__nv_bfloat16)));

  LECHATON_CUDA_CHECK(cudaMemcpy(d_s, streams.data(), S * H * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_u, upd.data(), H * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_e, extra.data(), H * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_wl, wl.data(), S * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_rl, rl.data(), S * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_rd1, rd1.data(), S * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_rd2, rd2.data(), S * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_nw1, nw1.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_nw2, nw2.data(), H * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  lechaton::kernels::launch_wide_resid_write_f32(d_s, d_u, d_e, d_wl, d_rl, 1, H, S, max_forget);
  lechaton::kernels::launch_wide_resid_dual_read_rmsnorm_f32(
      d_s, d_rd1, d_nw1, d_o1, d_rd2, d_nw2, d_o2, 1, H, S, eps);
  LECHATON_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> o1_gpu(H), o2_gpu(H);
  LECHATON_CUDA_CHECK(cudaMemcpy(o1_gpu.data(), d_o1, H * sizeof(float), cudaMemcpyDeviceToHost));
  LECHATON_CUDA_CHECK(cudaMemcpy(o2_gpu.data(), d_o2, H * sizeof(float), cudaMemcpyDeviceToHost));
  const double d1 = max_abs_diff(o1_gpu, o1_ref);
  const double d2 = max_abs_diff(o2_gpu, o2_ref);
  std::cout << "[PASS] Wide Residual 3-stream Write + DualReadRMSNorm max_diff=" << std::max(d1, d2) << "\n";
  LECHATON_TEST_CHECK(d1 < 1e-5 && d2 < 1e-5);

  cudaFree(d_s); cudaFree(d_u); cudaFree(d_e); cudaFree(d_o1); cudaFree(d_o2);
  cudaFree(d_wl); cudaFree(d_rl); cudaFree(d_rd1); cudaFree(d_rd2); cudaFree(d_nw1); cudaFree(d_nw2);
}

void test_gdp_deltaproduct_oracle() {
  const int T = 5, n_heads = 24, k_dim = 128, v_dim = 64, P = 3, conv_k = 4;
  const int q_dim = n_heads * k_dim;
  const int k_all = n_heads * P * k_dim;
  const int v_all = n_heads * P * v_dim;
  const int conv_dim = q_dim + k_all + v_all;
  const int out_dim = n_heads * v_dim;

  std::mt19937 rng(99);
  std::normal_distribution<float> nd(0.0f, 0.4f);

  std::vector<float> qkv(T * conv_dim), decay(T * n_heads), beta(T * n_heads * P), gate(T * out_dim);
  std::vector<__nv_bfloat16> conv_w(conv_dim * conv_k), A_log(n_heads), dt_bias(n_heads), o_norm(out_dim);
  for (auto& v : qkv) v = nd(rng);
  for (auto& v : decay) v = nd(rng);
  for (auto& v : beta) v = nd(rng);
  for (auto& v : gate) v = nd(rng);
  for (auto& v : conv_w) v = __float2bfloat16(nd(rng));
  for (auto& v : A_log) v = __float2bfloat16(nd(rng) * 0.5f);
  for (auto& v : dt_bias) v = __float2bfloat16(nd(rng));
  for (auto& v : o_norm) v = __float2bfloat16(1.0f + 0.1f * nd(rng));

  // FP64 CPU Reference: Conv1D + SiLU -> GDP Recurrence (P=3) -> Mamba2 O-Norm!
  std::vector<double> conv_out(T * conv_dim, 0.0);
  for (int c = 0; c < conv_dim; ++c) {
    double hist[3] = {0.0, 0.0, 0.0};
    for (int t = 0; t < T; ++t) {
      const double cur = qkv[t * conv_dim + c];
      double acc = cur * __bfloat162float(conv_w[c * conv_k + 3]);
      for (int j = 0; j < 3; ++j) acc += hist[j] * __bfloat162float(conv_w[c * conv_k + j]);
      hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = cur;
      conv_out[t * conv_dim + c] = acc / (1.0 + std::exp(-acc));
    }
  }

  std::vector<double> ssm(n_heads * v_dim * k_dim, 0.0);
  std::vector<double> o_ref(T * out_dim, 0.0);
  const double q_scale = 1.0 / std::sqrt(static_cast<double>(k_dim));

  for (int h = 0; h < n_heads; ++h) {
    const double a_exp = std::exp(static_cast<double>(__bfloat162float(A_log[h])));
    const double dt_b = static_cast<double>(__bfloat162float(dt_bias[h]));
    for (int t = 0; t < T; ++t) {
      const double x = static_cast<double>(decay[t * n_heads + h]) + dt_b;
      const double sp = (x <= 20.0) ? std::log1p(std::exp(x)) : x;
      const double g = std::exp(-a_exp * sp);
      // Decay ONCE per token before Householder step 0
      for (int i = 0; i < v_dim * k_dim; ++i) ssm[h * v_dim * k_dim + i] *= g;

      for (int p = 0; p < P; ++p) {
        double k_vec[128], ss = 0.0;
        for (int c = 0; c < k_dim; ++c) {
          k_vec[c] = conv_out[t * conv_dim + q_dim + (h * P + p) * k_dim + c];
          ss += k_vec[c] * k_vec[c];
        }
        const double inv = 1.0 / std::sqrt(ss + 1e-6);
        for (int c = 0; c < k_dim; ++c) k_vec[c] *= inv;
        const double b = 1.0 / (1.0 + std::exp(-static_cast<double>(beta[(t * n_heads + h) * P + p])));
        for (int r = 0; r < v_dim; ++r) {
          double pred = 0.0;
          for (int c = 0; c < k_dim; ++c) pred += ssm[(h * v_dim + r) * k_dim + c] * k_vec[c];
          const double v_val = conv_out[t * conv_dim + q_dim + k_all + (h * P + p) * v_dim + r];
          const double delta = b * (v_val - pred);
          for (int c = 0; c < k_dim; ++c) ssm[(h * v_dim + r) * k_dim + c] += delta * k_vec[c];
        }
      }
      double q_vec[128], qss = 0.0;
      for (int c = 0; c < k_dim; ++c) {
        q_vec[c] = conv_out[t * conv_dim + h * k_dim + c];
        qss += q_vec[c] * q_vec[c];
      }
      const double qinv = q_scale / std::sqrt(qss + 1e-6);
      for (int c = 0; c < k_dim; ++c) q_vec[c] *= qinv;

      double z[64], zss = 0.0;
      for (int r = 0; r < v_dim; ++r) {
        double ov = 0.0;
        for (int c = 0; c < k_dim; ++c) ov += ssm[(h * v_dim + r) * k_dim + c] * q_vec[c];
        const double gv = gate[(t * n_heads + h) * v_dim + r];
        z[r] = ov * (gv / (1.0 + std::exp(-gv)));
        zss += z[r] * z[r];
      }
      const double oinv = 1.0 / std::sqrt(zss / v_dim + 1e-5);
      for (int r = 0; r < v_dim; ++r) {
        o_ref[(t * n_heads + h) * v_dim + r] =
            z[r] * oinv * static_cast<double>(__bfloat162float(o_norm[h * v_dim + r]));
      }
    }
  }

  float *d_qkv = nullptr, *d_cst = nullptr, *d_dec = nullptr, *d_bet = nullptr, *d_ssm = nullptr,
        *d_o = nullptr, *d_g = nullptr, *d_y = nullptr;
  __nv_bfloat16 *d_cw = nullptr, *d_al = nullptr, *d_dt = nullptr, *d_on = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_qkv, T * conv_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_cst, 3 * conv_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_dec, T * n_heads * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_bet, T * n_heads * P * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_ssm, n_heads * v_dim * k_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_o, T * out_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_g, T * out_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_y, T * out_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_cw, conv_dim * conv_k * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_al, n_heads * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_dt, n_heads * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_on, out_dim * sizeof(__nv_bfloat16)));

  LECHATON_CUDA_CHECK(cudaMemcpy(d_qkv, qkv.data(), T * conv_dim * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemset(d_cst, 0, 3 * conv_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_dec, decay.data(), T * n_heads * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_bet, beta.data(), T * n_heads * P * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemset(d_ssm, 0, n_heads * v_dim * k_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_g, gate.data(), T * out_dim * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_cw, conv_w.data(), conv_dim * conv_k * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_al, A_log.data(), n_heads * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_dt, dt_bias.data(), n_heads * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_on, o_norm.data(), out_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  lechaton::kernels::launch_gdp_conv1d_silu_f32(d_qkv, d_cst, d_cw, T, conv_dim, conv_k);
  lechaton::kernels::launch_gdp_recurrence_f32(
      d_qkv, d_dec, d_bet, d_al, d_dt, d_ssm, d_o, T, n_heads, k_dim, v_dim, P, false, -20.0f);
  lechaton::kernels::launch_gdp_mamba2_o_norm_f32(d_o, d_g, d_on, d_y, T, n_heads, v_dim, 1e-5f);
  LECHATON_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> y_gpu(T * out_dim);
  LECHATON_CUDA_CHECK(cudaMemcpy(y_gpu.data(), d_y, T * out_dim * sizeof(float), cudaMemcpyDeviceToHost));
  const double diff = max_abs_diff(y_gpu, o_ref);
  std::cout << "[PASS] GDP Conv1D+DeltaProduct(P=3)+Mamba2Gate (T=" << T << ") max_diff=" << diff << "\n";
  LECHATON_TEST_CHECK(diff < 5e-5);

  cudaFree(d_qkv); cudaFree(d_cst); cudaFree(d_dec); cudaFree(d_bet); cudaFree(d_ssm);
  cudaFree(d_o); cudaFree(d_g); cudaFree(d_y); cudaFree(d_cw); cudaFree(d_al); cudaFree(d_dt); cudaFree(d_on);
}

void test_dsa_sparse_mqa_and_indexer_oracle() {
  const int seq_len = 3000;
  const int topk = 2048;
  const int n_heads = 16, head_dim = 256;
  const int idx_heads = 4, idx_dim = 128;

  std::mt19937 rng(314);
  std::normal_distribution<float> nd(0.0f, 0.5f);

  std::vector<float> k_all(seq_len * head_dim), v_all(seq_len * head_dim), q(n_heads * head_dim);
  std::vector<float> idx_k_raw(seq_len * idx_dim), idx_q(idx_heads * idx_dim), idx_w(idx_heads);
  std::vector<__nv_bfloat16> kn_w(idx_dim), kn_b(idx_dim);
  for (auto& x : k_all) x = nd(rng);
  for (auto& x : v_all) x = nd(rng);
  for (auto& x : q) x = nd(rng);
  for (auto& x : idx_k_raw) x = nd(rng);
  for (auto& x : idx_q) x = nd(rng);
  for (auto& x : idx_w) x = nd(rng);
  for (int i = 0; i < idx_dim; ++i) {
    kn_w[i] = __float2bfloat16(1.0f);
    kn_b[i] = __float2bfloat16(0.0f);
  }

  float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_o = nullptr;
  float *d_ik = nullptr, *d_iq = nullptr, *d_iw = nullptr, *d_sc = nullptr;
  __nv_bfloat16 *d_knw = nullptr, *d_knb = nullptr;
  std::uint8_t *d_kv_fp8 = nullptr, *d_ik_fp8 = nullptr;
  int* d_topk = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_k, seq_len * head_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_v, seq_len * head_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_q, n_heads * head_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_o, n_heads * head_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_ik, seq_len * idx_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_iq, idx_heads * idx_dim * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_iw, idx_heads * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_sc, seq_len * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_knw, idx_dim * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_knb, idx_dim * sizeof(__nv_bfloat16)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_kv_fp8, static_cast<std::size_t>(seq_len) * lechaton::kernels::kDsaFp8KvRowBytes));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_ik_fp8, static_cast<std::size_t>(seq_len) * lechaton::kernels::kDsaFp8IdxRowBytes));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_topk, topk * sizeof(int)));

  LECHATON_CUDA_CHECK(cudaMemcpy(d_k, k_all.data(), seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_v, v_all.data(), seq_len * head_dim * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_q, q.data(), n_heads * head_dim * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_ik, idx_k_raw.data(), seq_len * idx_dim * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_iq, idx_q.data(), idx_heads * idx_dim * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_iw, idx_w.data(), idx_heads * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_knw, kn_w.data(), idx_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_knb, kn_b.data(), idx_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

  lechaton::kernels::launch_dsa_kv_write_fp8_f32(d_k, d_v, d_kv_fp8, 0, seq_len);
  lechaton::kernels::launch_dsa_indexer_k_write_fp8_f32(d_ik, d_knw, d_knb, d_ik_fp8, 0, seq_len, idx_dim, 1e-6f);
  lechaton::kernels::launch_dsa_indexer_score_fp8_f32(d_iq, d_iw, d_ik_fp8, d_sc, seq_len, idx_heads, idx_dim);
  lechaton::kernels::launch_dsa_select_topk_f32(d_sc, d_topk, seq_len, topk);
  lechaton::kernels::launch_dsa_sparse_mqa_attn_f32(d_q, d_kv_fp8, d_topk, d_o, n_heads, head_dim, topk, true);
  LECHATON_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<int> topk_gpu(topk);
  std::vector<float> scores_gpu(seq_len), o_gpu(n_heads * head_dim);
  LECHATON_CUDA_CHECK(cudaMemcpy(topk_gpu.data(), d_topk, topk * sizeof(int), cudaMemcpyDeviceToHost));
  LECHATON_CUDA_CHECK(cudaMemcpy(scores_gpu.data(), d_sc, seq_len * sizeof(float), cudaMemcpyDeviceToHost));
  LECHATON_CUDA_CHECK(cudaMemcpy(o_gpu.data(), d_o, n_heads * head_dim * sizeof(float), cudaMemcpyDeviceToHost));

  // Verify selected top-2048 indices are all >= 2048th largest score (exact top-K!)
  std::vector<float> sorted_sc = scores_gpu;
  std::sort(sorted_sc.begin(), sorted_sc.end(), std::greater<float>());
  const float kth_val = sorted_sc[topk - 1];
  for (int idx : topk_gpu) {
    LECHATON_TEST_CHECK(idx >= 0 && idx < seq_len);
    LECHATON_TEST_CHECK(scores_gpu[idx] >= kth_val - 1e-6f);
  }

  // Verify Sparse MQA attention output against FP64 CPU oracle over the exact selected topk_gpu indices
  std::vector<double> o_ref(n_heads * head_dim, 0.0);
  const double scale = 1.0 / std::sqrt(static_cast<double>(head_dim));
  for (int h = 0; h < n_heads; ++h) {
    std::vector<double> logits(topk);
    double mx = -1e30;
    for (int j = 0; j < topk; ++j) {
      const int pos = topk_gpu[j];
      double dot = 0.0;
      for (int c = 0; c < head_dim; ++c) dot += q[h * head_dim + c] * k_all[pos * head_dim + c];
      logits[j] = dot * scale;
      mx = std::max(mx, logits[j]);
    }
    double lsum = 0.0;
    for (int j = 0; j < topk; ++j) {
      logits[j] = std::exp(logits[j] - mx);
      lsum += logits[j];
    }
    for (int j = 0; j < topk; ++j) {
      const double w = logits[j] / lsum;
      const int pos = topk_gpu[j];
      for (int c = 0; c < head_dim; ++c) o_ref[h * head_dim + c] += w * v_all[pos * head_dim + c];
    }
  }
  const double rr = rel_rms(o_gpu, o_ref);
  std::cout << "[PASS] DSA Indexer(3000->2048) + FP8 Sparse MQA (16Q:1KV, D=256) rel_rms=" << rr << "\n";
  LECHATON_TEST_CHECK(rr < 0.03);

  cudaFree(d_k); cudaFree(d_v); cudaFree(d_q); cudaFree(d_o);
  cudaFree(d_ik); cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_sc);
  cudaFree(d_knw); cudaFree(d_knb); cudaFree(d_kv_fp8); cudaFree(d_ik_fp8); cudaFree(d_topk);
}

void test_router_and_lossless_spec_verify() {
  const int E = 512, K = 10;
  const float rscale = 3.16f;
  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 1.5f);

  std::vector<float> logits(E), bias(E);
  for (int i = 0; i < E; ++i) {
    logits[i] = nd(rng);
    bias[i] = nd(rng) * 0.1f;
  }

  // CPU FP64 oracle for Score-space NORMALIZED_SIGMOID
  std::vector<std::pair<double, int>> keys(E);
  std::vector<double> scores(E);
  for (int i = 0; i < E; ++i) {
    scores[i] = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[i])));
    keys[i] = {scores[i] + static_cast<double>(bias[i]), i};
  }
  std::sort(keys.begin(), keys.end(), [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second < b.second;
  });
  double sum_s = 0.0;
  for (int k = 0; k < K; ++k) sum_s += scores[keys[k].second];

  float *d_l = nullptr, *d_b = nullptr, *d_tw = nullptr;
  int* d_ti = nullptr;
  LECHATON_CUDA_CHECK(cudaMalloc(&d_l, E * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_b, E * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_ti, K * sizeof(int)));
  LECHATON_CUDA_CHECK(cudaMalloc(&d_tw, K * sizeof(float)));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_l, logits.data(), E * sizeof(float), cudaMemcpyHostToDevice));
  LECHATON_CUDA_CHECK(cudaMemcpy(d_b, bias.data(), E * sizeof(float), cudaMemcpyHostToDevice));

  lechaton::kernels::launch_moe_sigmoid_bias_topk_f32(
      d_l, d_b, nullptr, d_ti, d_tw, 1, E, K, rscale, lechaton::RouterBiasSpace::Score);
  LECHATON_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<int> ti_gpu(K);
  std::vector<float> tw_gpu(K);
  LECHATON_CUDA_CHECK(cudaMemcpy(ti_gpu.data(), d_ti, K * sizeof(int), cudaMemcpyDeviceToHost));
  LECHATON_CUDA_CHECK(cudaMemcpy(tw_gpu.data(), d_tw, K * sizeof(float), cudaMemcpyDeviceToHost));

  for (int k = 0; k < K; ++k) {
    LECHATON_TEST_CHECK(ti_gpu[k] == keys[k].second);
    const double exp_w = (scores[keys[k].second] / sum_s) * rscale;
    LECHATON_TEST_CHECK(std::abs(static_cast<double>(tw_gpu[k]) - exp_w) < 1e-5);
  }
  cudaFree(d_l); cudaFree(d_b); cudaFree(d_ti); cudaFree(d_tw);

  // Verify lossless point-mass speculative sampling distribution invariance over 100k draws
  const int V = 4;
  const float t_logits[8] = {1.2f, 0.3f, -0.5f, 0.7f, 0.0f, 0.0f, 0.0f, 0.0f};
  double p_true[V], z = 0.0;
  for (int i = 0; i < V; ++i) { p_true[i] = std::exp(t_logits[i]); z += p_true[i]; }
  for (int i = 0; i < V; ++i) p_true[i] /= z;

  lechaton::kernels::SamplingParams sp;
  sp.temperature = 1.0f;
  sp.top_p = 1.0f;
  sp.min_p = 0.0f;
  std::mt19937_64 vrng(1337);
  int counts[V] = {0, 0, 0, 0};
  const int N = 100000;
  const std::int32_t draft_tok[1] = {2};  // Intentionally low-prob draft token!
  for (int i = 0; i < N; ++i) {
    auto acc = lechaton::kernels::verify_speculative_lossless_f32(draft_tok, nullptr, t_logits, 1, V, sp, vrng);
    counts[acc[0]]++;
  }
  double max_tv = 0.0;
  for (int i = 0; i < V; ++i) {
    max_tv = std::max(max_tv, std::abs(static_cast<double>(counts[i]) / N - p_true[i]));
  }
  std::cout << "[PASS] NORMALIZED_SIGMOID Router (512->10) & Lossless T=1.0 SpecVerify max_err=" << max_tv << "\n";
  LECHATON_TEST_CHECK(max_tv < 0.01);
}

}  // namespace

int main() {
  // Select largest GPU automatically
  int count = 0;
  LECHATON_CUDA_CHECK(cudaGetDeviceCount(&count));
  int best = 0;
  std::size_t best_m = 0;
  for (int d = 0; d < count; ++d) {
    cudaDeviceProp p{};
    cudaGetDeviceProperties(&p, d);
    if (p.totalGlobalMem > best_m) { best_m = p.totalGlobalMem; best = d; }
  }
  LECHATON_CUDA_CHECK(cudaSetDevice(best));

  test_mxfp4_latent_expert_oracle();
  test_mxfp8_1x32_oracle();
  test_wide_residual_oracle();
  test_gdp_deltaproduct_oracle();
  test_dsa_sparse_mqa_and_indexer_oracle();
  test_router_and_lossless_spec_verify();
  std::cout << "\nALL FP64 ORACLE KERNEL TESTS PASSED!\n";
  return 0;
}
