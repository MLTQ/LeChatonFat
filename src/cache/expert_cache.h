#pragma once

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cache/io_uring_store.h"
#include "lechaton/cache.h"
#include "lechaton/config.h"

namespace lechaton {

// 2-phase overlapped acquisition plan tailored to NemoChonk's Shortcut MoE:
//   Phase 1 (`begin_acquire_batch`, called BEFORE GDP/DSA mixer runs!):
//     - Resolves all L1A hits (primary GPU) & L1B hits (secondary GPU) immediately
//     - Immediately starts async PCIe 4.0 x16 H2D DMAs on `copy_stream` for all L2 RAM hits
//     - Optionally spawns async O_DIRECT NVMe reads for L3 misses on a background thread
//   Phase 2 (`finish_acquire_batch`, called after mixer / shared expert):
//     - Waits for any L3 O_DIRECT NVMe reads (if not already finished behind the mixer!)
//     - Queues H2D DMAs for L3 misses onto `copy_stream`
//   Caller records one cudaEvent on `copy_stream`, waits on `compute_stream`, and runs all experts!
struct BatchAcquirePlan {
  std::vector<ExpertSlotHandle> handles;
  std::vector<std::size_t> hit_indices;          // Ready immediately on primary GPU
  std::vector<std::size_t> remote_hit_indices;   // Ready immediately on secondary GPU (L1B)
  std::vector<std::size_t> miss_indices;         // Ready on primary GPU after copy_stream completes

  struct PendingL3 {
    std::size_t out_idx = 0;
    int key = -1;
    int l2_slot = -1;
    bool is_bounce_for_l1 = false;  // True when L1 has free slots -> bypass L2 (strictly exclusive!)
    bool allow_l1_admit = true;
    std::size_t lead_bytes = 0;
    const ExpertDiskEntry* entry = nullptr;
  };
  std::vector<PendingL3> pending_l3;
  std::vector<DirectReadRequest> nvme_reqs;
  bool async_l3_launched = false;
  std::size_t staging_cursor = 0;
  bool any_h2d_queued = false;
};

// Uniform-slab 3-tier Zero-Thrash MXFP4 Expert Cache for Mistral 5 ("NemoChonk"):
//   - Every routed expert is an exact fixed-size MXFP4 blob (3,342,336 B = 3.1875 MiB on Nano)
//   - L1A: Primary GPU VRAM (TinyLFU + zero-thrash staging ring)
//   - L1B: Optional secondary GPU VRAM (zero-stall async shadow copy)
//   - L2:  4 KiB-aligned Pinned Host RAM (THP mmap + cudaHostRegister)
//   - L3:  Stock HF consolidated-*.safetensors via 4 KiB-aligned O_DIRECT / io_uring
class Mxfp4ExpertCache {
 public:
  Mxfp4ExpertCache(const CheckpointManifest& manifest, const ExpertCacheConfig& cfg);
  ~Mxfp4ExpertCache();

  Mxfp4ExpertCache(const Mxfp4ExpertCache&) = delete;
  Mxfp4ExpertCache& operator=(const Mxfp4ExpertCache&) = delete;

  // Phase 1: called right after shortcut routing (BEFORE GDP/DSA mixer!).
  // If `launch_l3_async` is true, L3 NVMe reads run concurrently on a background thread while the
  // mixer executes on GPU!
  // Optional `allow_l1_admit` (same length as `moe_layer_and_expert_ids`): entries with 0 hit L1/L2
  // normally but stage misses into L1 staging without evicting hot L1 slots or polluting TinyLFU
  // (eliminates rejected-draft L1 pollution during MTP speculative verification!).
  void begin_acquire_batch(
      const std::vector<std::pair<int, int>>& moe_layer_and_expert_ids,
      BatchAcquirePlan& plan,
      cudaStream_t copy_stream = nullptr,
      bool launch_l3_async = true,
      bool allow_remote_l1 = true,
      const std::vector<std::uint8_t>* allow_l1_admit = nullptr);

  // Phase 2: joins any in-flight L3 reads and queues remaining H2D DMAs onto `copy_stream`.
  void finish_acquire_batch(BatchAcquirePlan& plan, cudaStream_t copy_stream = nullptr);

  // Convenience synchronous wrapper for tests and simple callers.
  void acquire_batch(
      const std::vector<std::pair<int, int>>& moe_layer_and_expert_ids,
      std::vector<ExpertSlotHandle>& out_handles,
      cudaStream_t copy_stream = nullptr);

  // Fill a `[num_experts]` byte mask (1 if resident in L1/L1B, or L2 when include_l2=true) for
  // optional `--sticky-bias` cache-aware routing.
  void fill_layer_residency_mask(int moe_layer_idx, std::uint8_t* out_mask,
                                 bool include_l2 = true) const noexcept;

  std::vector<HotExpertProfileEntry> top_hot_experts(std::size_t max_count) const;
  const ExpertCacheStats& stats() const noexcept { return stats_; }
  void reset_stats() noexcept;
  std::size_t expert_bytes() const noexcept { return expert_bytes_; }

  // Release tail L1 VRAM chunks (evicting any experts stored in those tail slots) so the runtime
  // can dynamically grow DSA KV caches up to 1M tokens without sacrificing short-context L1 hits.
  // Caller must synchronize compute/copy streams before invoking. Returns bytes freed.
  std::size_t shrink_l1_bytes(std::size_t min_bytes_to_free);

 private:
  struct L1Chunk {
    std::uint8_t* ptr = nullptr;
    std::size_t first_slot = 0;
    std::size_t num_slots = 0;
  };

  struct Slot {
    int key = -1;
    std::uint8_t* base_ptr = nullptr;
    std::size_t data_offset = 0;  // For L2: byte_offset & 4095 (0 for L1)
    std::uint64_t last_epoch = 0;
    bool d2h_pending = false;     // For L2: true while full-duplex d2h_stream_ is writing this slot
    bool in_lru = false;          // For L1: true when slot resides in l1_lru_ (vs l1_free_/retiring)
    std::list<int>::iterator lru_it;
  };

  int make_key(int moe_layer_idx, int expert_id) const noexcept {
    return moe_layer_idx * n_experts_per_layer_ + expert_id;
  }
  void allocate_pools();
  void free_pools();
  void start_l3_worker();
  void stop_l3_worker();
  void submit_l3_async(const std::vector<DirectReadRequest>& reqs);
  std::size_t wait_l3_async();
  void record_access_and_age(int key) noexcept;
  void reclaim_retired_l2_slots() noexcept;
  void reclaim_completed_d2h_slots() noexcept;
  int pop_free_l2_slot();
  int allocate_l2_cache_slot(int key, std::size_t lead_bytes, bool insert_map);
  void* stage_to_l1(const void* host_src, std::size_t& staging_cursor,
                    cudaStream_t copy_stream, ExpertResidence& out_res);
  void* admit_to_free_l1_or_stage(int key, const void* host_src, std::size_t& staging_cursor,
                                  cudaStream_t copy_stream, ExpertResidence& out_res);
  void* promote_l2_to_l1_exclusive(int key, int l2_slot, std::size_t& staging_cursor,
                                   cudaStream_t copy_stream, ExpertResidence& out_res,
                                   bool& batch_queued_d2h);

  const CheckpointManifest& manifest_;
  ExpertCacheConfig cfg_;
  IoUringStore store_;
  int n_moe_layers_ = 0;
  int n_experts_per_layer_ = 512;
  std::size_t expert_bytes_ = 0;
  std::size_t l1_stride_ = 0;
  std::size_t l2_stride_ = 0;

  // L1A primary GPU chunked pool + full-duplex swap pool + dedicated staging ring
  std::vector<L1Chunk> l1_chunks_;
  std::uint8_t* l1_staging_ = nullptr;
  std::size_t l1_staging_bytes_ = 0;
  std::size_t l1_cap_ = 0;
  std::size_t l1_swap_cap_ = 0;
  std::vector<Slot> l1_slots_;
  std::list<int> l1_lru_;
  std::unordered_map<int, int> l1_map_;
  std::deque<int> l1_free_;
  std::vector<int> l1_retiring_;
  std::vector<int> l2_d2h_targets_;
  cudaStream_t d2h_stream_ = nullptr;
  cudaEvent_t d2h_done_ev_ = nullptr;
  cudaEvent_t h2d_prev_ev_ = nullptr;
  bool d2h_in_flight_ = false;
  bool h2d_prev_recorded_ = false;

  // Optional L1B secondary GPU slab
  std::uint8_t* r1_slab_ = nullptr;
  std::size_t r1_slab_bytes_ = 0;
  std::size_t r1_cap_ = 0;
  std::vector<Slot> r1_slots_;
  std::list<int> r1_lru_;
  std::unordered_map<int, int> r1_map_;

  // L2 pinned host RAM slab (strictly exclusive with L1A! Includes extra bounce slots for
  // lock-free D2H/H2D swaps and direct L3->L1 bypass fills.)
  std::uint8_t* l2_slab_ = nullptr;
  std::size_t l2_slab_bytes_ = 0;
  bool l2_used_mmap_ = false;
  std::size_t l2_cap_ = 0;
  std::size_t l2_bounce_cap_ = 0;
  std::vector<Slot> l2_slots_;
  std::list<int> l2_lru_;
  std::unordered_map<int, int> l2_map_;
  std::deque<int> l2_free_;
  std::vector<int> l2_retiring_cur_;
  std::vector<int> l2_retiring_prev_;

  // Persistent background L3 dispatcher thread (eliminates per-layer pthread_create overhead!)
  std::thread l3_thread_;
  std::mutex l3_mu_;
  std::condition_variable l3_cv_;
  bool l3_stop_ = false;
  bool l3_has_job_ = false;
  bool l3_job_done_ = true;
  std::vector<DirectReadRequest> l3_job_reqs_;
  std::size_t l3_job_bytes_ = 0;
  std::exception_ptr l3_job_exc_;

  // Aging TinyLFU frequency table + exact lifetime profiler hit counts
  std::vector<std::uint16_t> freq_;
  std::vector<std::uint64_t> hit_counts_;
  std::uint64_t total_accesses_ = 0;
  std::uint64_t batch_epoch_ = 0;
  ExpertCacheStats stats_{};
};

}  // namespace lechaton
