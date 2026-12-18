#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>

#include "cache/expert_cache.h"
#include "core/cuda_check.h"
#include "lechaton/config.h"

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

int main() {
  // Build a small synthetic contiguous MXFP4 expert backing file with unaligned offsets to stress
  // 4 KiB-aligned O_DIRECT leading offset handling + L3 -> L2 -> L1 -> Staging transitions!
  const std::string tmp_file = "/tmp/lechaton_test_experts.bin";
  lechaton::CheckpointManifest m;
  m.config = lechaton::ModelConfig::nemo_chonk_nano_default();
  m.config.num_moe_layers = 2;
  m.config.moe.num_experts = 8;
  m.config.moe.expert_latent_dim = 64;
  m.config.moe.expert_hidden_dim = 128;  // small expert size = 9216 B for fast test
  const std::size_t esz = m.config.moe.expert_mxfp4_bytes();
  CHECK(esz == 128 * 32 + 128 * 2 + 64 * 64 + 64 * 4);

  m.total_moe_layers_with_mtp = 2;
  m.backing_files = {tmp_file};
  m.backing_files_exist = {true};
  m.weights_present_on_disk = true;

  const std::size_t lead_pad = 317;  // Deliberately non-4K-aligned start offset!
  std::vector<std::uint8_t> file_bytes(lead_pad + 16 * esz, 0);
  m.experts.resize(16);
  for (int l = 0; l < 2; ++l) {
    for (int e = 0; e < 8; ++e) {
      const int key = l * 8 + e;
      const std::uint64_t off = lead_pad + static_cast<std::uint64_t>(key) * esz;
      for (std::size_t b = 0; b < esz; ++b) {
        file_bytes[off + b] = static_cast<std::uint8_t>((key * 37 + b * 13) & 0xFFu);
      }
      lechaton::ExpertDiskEntry ent;
      ent.moe_layer_idx = l;
      ent.expert_id = e;
      ent.file_id = 0;
      ent.byte_offset = off;
      ent.byte_size = esz;
      ent.is_contiguous = true;
      m.experts[key] = ent;
    }
  }
  {
    std::ofstream ofs(tmp_file, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(file_bytes.data()),
              static_cast<std::streamsize>(file_bytes.size()));
  }

  lechaton::ExpertCacheConfig cfg;
  cfg.l1_vram_bytes = 20 * ((esz + 255) & ~255ULL);  // 4 cache slots + 16 staging slots
  cfg.l1_staging_slots = 16;
  cfg.l2_ram_bytes = 8 * (((esz + 4096 + 4095) / 4096) * 4096);  // 8 L2 slots
  cfg.use_o_direct = true;
  cfg.io_threads = 4;
  cfg.admit_on_second_hit = false;

  {
    lechaton::Mxfp4ExpertCache cache(m, cfg);
    cudaStream_t stream = nullptr;
    LECHATON_CUDA_CHECK(cudaStreamCreate(&stream));

    std::vector<std::pair<int, int>> batch1 = {{0, 1}, {0, 5}, {1, 2}, {1, 7}};
    lechaton::BatchAcquirePlan plan;
    cache.begin_acquire_batch(batch1, plan, stream, /*launch_l3_async=*/true);
    cache.finish_acquire_batch(plan, stream);
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(stream));

    CHECK(cache.stats().l3_misses == 4);
    CHECK(plan.handles.size() == 4);

    // Verify bit-exact GPU bytes for every acquired expert
    std::vector<std::uint8_t> gpu_copy(esz);
    for (std::size_t i = 0; i < batch1.size(); ++i) {
      LECHATON_CUDA_CHECK(cudaMemcpy(gpu_copy.data(), plan.handles[i].device_ptr, esz, cudaMemcpyDeviceToHost));
      const int key = batch1[i].first * 8 + batch1[i].second;
      const std::size_t off = lead_pad + static_cast<std::size_t>(key) * esz;
      for (std::size_t b = 0; b < esz; ++b) {
        CHECK(gpu_copy[b] == file_bytes[off + b]);
      }
    }

    // Second acquire of the same batch must be 100% L1 hits!
    cache.begin_acquire_batch(batch1, plan, stream, true);
    cache.finish_acquire_batch(plan, stream);
    CHECK(cache.stats().l1_hits == 4);
    CHECK(plan.hit_indices.size() == 4);
    CHECK(plan.miss_indices.empty());

    cudaStreamDestroy(stream);
  }

  // Test chunked L1 shrink_l1_bytes() (used by elastic 32K -> 1M KV growth)
  {
    lechaton::CheckpointManifest m2 = m;
    m2.config.num_moe_layers = 4;
    m2.config.moe.num_experts = 64;  // 256 experts total so L1 allocates > 2 chunks of 64 slots
    m2.total_moe_layers_with_mtp = 4;
    m2.experts.resize(256);
    for (int k = 0; k < 256; ++k) {
      m2.experts[k] = m.experts[k % 16];
      m2.experts[k].moe_layer_idx = k / 64;
      m2.experts[k].expert_id = k % 64;
    }
    const std::size_t stride = (esz + 255) & ~255ULL;
    lechaton::ExpertCacheConfig cfg2 = cfg;
    cfg2.l1_vram_bytes = (192 + 16) * stride;  // 160 active + 32 swap = 192 phys (3 chunks) + 16 staging
    cfg2.l1_staging_slots = 16;
    cfg2.l2_ram_bytes = 64 * (((esz + 4096 + 4095) / 4096) * 4096);

    lechaton::Mxfp4ExpertCache cache2(m2, cfg2);
    cudaStream_t stream = nullptr;
    LECHATON_CUDA_CHECK(cudaStreamCreate(&stream));

    CHECK(cache2.stats().l1_slots == 160);
    std::vector<std::pair<int, int>> b_fill;
    for (int i = 0; i < 16; ++i) b_fill.push_back({i / 64, i % 64});
    lechaton::BatchAcquirePlan plan;
    cache2.begin_acquire_batch(b_fill, plan, stream, true);
    cache2.finish_acquire_batch(plan, stream);
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(stream));

    // Shrink by > 1 chunk (frees 2 chunks = 128 slots -> leaves 1 chunk = 64 phys = 32 active + 32 swap)
    const std::size_t freed = cache2.shrink_l1_bytes(70 * stride);
    CHECK(freed == 128 * stride);
    CHECK(cache2.stats().l1_slots == 32);

    // Re-acquiring after shrink must still return bit-exact GPU bytes!
    cache2.begin_acquire_batch(b_fill, plan, stream, true);
    cache2.finish_acquire_batch(plan, stream);
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint8_t> gpu_copy(esz);
    for (std::size_t i = 0; i < b_fill.size(); ++i) {
      LECHATON_CUDA_CHECK(cudaMemcpy(gpu_copy.data(), plan.handles[i].device_ptr, esz, cudaMemcpyDeviceToHost));
      const int orig_key = static_cast<int>(i) % 16;
      const std::size_t off = lead_pad + static_cast<std::size_t>(orig_key) * esz;
      for (std::size_t b = 0; b < esz; ++b) {
        CHECK(gpu_copy[b] == file_bytes[off + b]);
      }
    }
    cudaStreamDestroy(stream);
  }

  std::filesystem::remove(tmp_file);
  std::cout << "[PASS] test_expert_cache (O_DIRECT unaligned + L3->L2->L1 + elastic chunked shrink)\n";
  return 0;
}
