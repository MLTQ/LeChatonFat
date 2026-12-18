#include "cache/expert_cache.h"

#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "core/cuda_check.h"

namespace lechaton {

namespace {

constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
  return (v + a - 1ULL) & ~(a - 1ULL);
}

}  // namespace

Mxfp4ExpertCache::Mxfp4ExpertCache(const CheckpointManifest& manifest, const ExpertCacheConfig& cfg)
    : manifest_(manifest),
      cfg_(cfg),
      store_(cfg.io_queue_depth, cfg.use_o_direct, cfg.io_threads) {
  n_moe_layers_ = manifest.total_moe_layers_with_mtp;
  if (n_moe_layers_ <= 0) {
    n_moe_layers_ = manifest.config.num_moe_layers;
  }
  n_experts_per_layer_ = manifest.config.moe.num_experts;
  expert_bytes_ = manifest.config.moe.expert_mxfp4_bytes();
  l1_stride_ = align_up(expert_bytes_, 256ULL);
  // Extra 4096 B padding for zero-copy 4 KiB-aligned O_DIRECT leading offset
  l2_stride_ = align_up(expert_bytes_ + 4096ULL, 4096ULL);

  const std::size_t total_experts =
      static_cast<std::size_t>(n_moe_layers_) * static_cast<std::size_t>(n_experts_per_layer_);
  freq_.assign(total_experts, 0);
  hit_counts_.assign(total_experts, 0);

  if (manifest.weights_present_on_disk && !manifest.backing_files.empty()) {
    store_.open_files(manifest.backing_files);
  }
  allocate_pools();
  start_l3_worker();
}

Mxfp4ExpertCache::~Mxfp4ExpertCache() {
  stop_l3_worker();
  free_pools();
}

void Mxfp4ExpertCache::start_l3_worker() {
  l3_stop_ = false;
  l3_has_job_ = false;
  l3_job_done_ = true;
  l3_thread_ = std::thread([this]() {
    while (true) {
      std::vector<DirectReadRequest> reqs;
      {
        std::unique_lock<std::mutex> lk(l3_mu_);
        l3_cv_.wait(lk, [this]() { return l3_stop_ || l3_has_job_; });
        if (l3_stop_) return;
        reqs = std::move(l3_job_reqs_);
        l3_has_job_ = false;
      }
      std::size_t bytes = 0;
      std::exception_ptr exc;
      try {
        bytes = store_.read_batch_direct(reqs);
      } catch (...) {
        exc = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lk(l3_mu_);
        l3_job_bytes_ = bytes;
        l3_job_exc_ = exc;
        l3_job_done_ = true;
      }
      l3_cv_.notify_all();
    }
  });
}

void Mxfp4ExpertCache::stop_l3_worker() {
  if (l3_thread_.joinable()) {
    {
      std::lock_guard<std::mutex> lk(l3_mu_);
      l3_stop_ = true;
    }
    l3_cv_.notify_all();
    l3_thread_.join();
  }
}

void Mxfp4ExpertCache::submit_l3_async(const std::vector<DirectReadRequest>& reqs) {
  {
    std::lock_guard<std::mutex> lk(l3_mu_);
    l3_job_reqs_ = reqs;
    l3_job_bytes_ = 0;
    l3_job_exc_ = nullptr;
    l3_job_done_ = false;
    l3_has_job_ = true;
  }
  l3_cv_.notify_one();
}

std::size_t Mxfp4ExpertCache::wait_l3_async() {
  std::unique_lock<std::mutex> lk(l3_mu_);
  l3_cv_.wait(lk, [this]() { return l3_job_done_; });
  if (l3_job_exc_) {
    auto ex = l3_job_exc_;
    l3_job_exc_ = nullptr;
    std::rethrow_exception(ex);
  }
  return l3_job_bytes_;
}

void Mxfp4ExpertCache::allocate_pools() {
  LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));

  const std::size_t total_experts =
      static_cast<std::size_t>(n_moe_layers_) * static_cast<std::size_t>(n_experts_per_layer_);
  const std::size_t staging_slots = std::max<std::size_t>(16, cfg_.l1_staging_slots);
  const std::size_t staging_bytes = staging_slots * l1_stride_;

  if (cfg_.l1_vram_bytes > staging_bytes) {
    const std::size_t raw_l1 = (cfg_.l1_vram_bytes - staging_bytes) / l1_stride_;
    // Reserve 32 swap slots when L1 is large enough so H2D & D2H run full-duplex on PCIe 4.0 x16!
    if (raw_l1 >= 128 && raw_l1 < total_experts) {
      l1_swap_cap_ = 32;
      l1_cap_ = std::min(total_experts, raw_l1 - l1_swap_cap_);
    } else {
      l1_swap_cap_ = 0;
      l1_cap_ = std::min(total_experts, raw_l1);
    }
  } else {
    l1_cap_ = 0;
    l1_swap_cap_ = 0;
  }
  const std::size_t total_l1_phys = l1_cap_ + l1_swap_cap_;
  l1_staging_bytes_ = staging_slots * l1_stride_;
  LECHATON_CUDA_CHECK(cudaMalloc(&l1_staging_, l1_staging_bytes_));

  // Allocate L1A in 64-slot (~204 MiB) chunks so tail chunks can be returned to CUDA dynamically
  // if the DSA KV cache expands toward 1M tokens.
  constexpr std::size_t kL1ChunkSlots = 64;
  l1_chunks_.clear();
  l1_slots_.resize(total_l1_phys);
  for (std::size_t first = 0; first < total_l1_phys; first += kL1ChunkSlots) {
    const std::size_t n = std::min(kL1ChunkSlots, total_l1_phys - first);
    std::uint8_t* ptr = nullptr;
    LECHATON_CUDA_CHECK(cudaMalloc(&ptr, n * l1_stride_));
    l1_chunks_.push_back(L1Chunk{ptr, first, n});
    for (std::size_t j = 0; j < n; ++j) {
      const std::size_t i = first + j;
      l1_slots_[i].key = -1;
      l1_slots_[i].base_ptr = ptr + j * l1_stride_;
      if (i < l1_cap_) {
        l1_lru_.push_back(static_cast<int>(i));
        l1_slots_[i].lru_it = std::prev(l1_lru_.end());
        l1_slots_[i].in_lru = true;
      } else {
        l1_slots_[i].in_lru = false;
        l1_free_.push_back(static_cast<int>(i));
      }
    }
  }

  LECHATON_CUDA_CHECK(cudaStreamCreateWithFlags(&d2h_stream_, cudaStreamNonBlocking));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&d2h_done_ev_, cudaEventDisableTiming));
  LECHATON_CUDA_CHECK(cudaEventCreateWithFlags(&h2d_prev_ev_, cudaEventDisableTiming));
  d2h_in_flight_ = false;
  h2d_prev_recorded_ = false;

  // Optional secondary GPU L1B pool
  if (cfg_.sidecar_device >= 0 && cfg_.sidecar_device != cfg_.primary_device &&
      cfg_.sidecar_l1_bytes >= l1_stride_) {
    LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.sidecar_device));
    r1_cap_ = std::min(total_experts, cfg_.sidecar_l1_bytes / l1_stride_);
    r1_slab_bytes_ = r1_cap_ * l1_stride_;
    LECHATON_CUDA_CHECK(cudaMalloc(&r1_slab_, r1_slab_bytes_));
    r1_slots_.resize(r1_cap_);
    for (std::size_t i = 0; i < r1_cap_; ++i) {
      r1_slots_[i].key = -1;
      r1_slots_[i].base_ptr = r1_slab_ + i * l1_stride_;
      r1_lru_.push_back(static_cast<int>(i));
      r1_slots_[i].lru_it = std::prev(r1_lru_.end());
    }
    LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));
  }

  // L2 Pinned Host RAM (strictly exclusive with L1A! Plus 64 bounce slots for lock-free
  // exclusive L1<->L2 swaps and direct L3->L1 bypass fills. Avoid MADV_HUGEPAGE because Linux
  // THP defrag=madvise stalls on fragmented RAM.)
  const std::size_t max_l2_needed = (total_experts > l1_cap_) ? (total_experts - l1_cap_) : 0;
  l2_cap_ = std::min(max_l2_needed, cfg_.l2_ram_bytes / l2_stride_);
  l2_bounce_cap_ = 96;
  const std::size_t total_l2_phys = l2_cap_ + l2_bounce_cap_;
  if (total_l2_phys > 0) {
    l2_slab_bytes_ = total_l2_phys * l2_stride_;
    void* mem = ::mmap(nullptr, l2_slab_bytes_, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem != MAP_FAILED) {
      if (cudaHostRegister(mem, l2_slab_bytes_, cudaHostRegisterPortable) == cudaSuccess) {
        l2_slab_ = static_cast<std::uint8_t*>(mem);
        l2_used_mmap_ = true;
      } else {
        cudaGetLastError();
        ::munmap(mem, l2_slab_bytes_);
      }
    }
    if (!l2_slab_) {
      void* p = nullptr;
      if (::posix_memalign(&p, 4096, l2_slab_bytes_) != 0 || !p) {
        throw std::runtime_error("Mxfp4ExpertCache: failed to allocate L2 host RAM");
      }
      l2_slab_ = static_cast<std::uint8_t*>(p);
      l2_used_mmap_ = false;
    }
    l2_slots_.resize(total_l2_phys);
    for (std::size_t i = 0; i < total_l2_phys; ++i) {
      l2_slots_[i].key = -1;
      l2_slots_[i].base_ptr = l2_slab_ + i * l2_stride_;
      if (i < l2_cap_) {
        l2_lru_.push_back(static_cast<int>(i));
        l2_slots_[i].lru_it = std::prev(l2_lru_.end());
      } else {
        l2_free_.push_back(static_cast<int>(i));
      }
    }
  }

  stats_.l1_slots = l1_cap_;
  stats_.l1_remote_slots = r1_cap_;
  stats_.l2_slots = l2_cap_;
  stats_.staging_slots = staging_slots;
}

void Mxfp4ExpertCache::free_pools() {
  if (d2h_stream_) {
    cudaSetDevice(cfg_.primary_device);
    cudaStreamSynchronize(d2h_stream_);
    cudaStreamDestroy(d2h_stream_);
    d2h_stream_ = nullptr;
  }
  if (d2h_done_ev_) {
    cudaEventDestroy(d2h_done_ev_);
    d2h_done_ev_ = nullptr;
  }
  if (h2d_prev_ev_) {
    cudaEventDestroy(h2d_prev_ev_);
    h2d_prev_ev_ = nullptr;
  }
  if (!l1_chunks_.empty() || l1_staging_) {
    cudaSetDevice(cfg_.primary_device);
    for (auto& c : l1_chunks_) {
      if (c.ptr) cudaFree(c.ptr);
    }
    l1_chunks_.clear();
    if (l1_staging_) {
      cudaFree(l1_staging_);
      l1_staging_ = nullptr;
      l1_staging_bytes_ = 0;
    }
  }
  if (r1_slab_) {
    cudaSetDevice(cfg_.sidecar_device);
    cudaFree(r1_slab_);
    r1_slab_ = nullptr;
    cudaSetDevice(cfg_.primary_device);
  }
  if (l2_slab_) {
    if (l2_used_mmap_) {
      cudaHostUnregister(l2_slab_);
      ::munmap(l2_slab_, l2_slab_bytes_);
    } else {
      std::free(l2_slab_);
    }
    l2_slab_ = nullptr;
  }
}

void Mxfp4ExpertCache::record_access_and_age(int key) noexcept {
  if (key < 0 || static_cast<std::size_t>(key) >= freq_.size()) return;
  if (freq_[static_cast<std::size_t>(key)] < 65535u) {
    ++freq_[static_cast<std::size_t>(key)];
  }
  ++hit_counts_[static_cast<std::size_t>(key)];
  if ((++total_accesses_ & 65535ULL) == 0) {
    for (auto& f : freq_) f >>= 1;
  }
}

void Mxfp4ExpertCache::reclaim_retired_l2_slots() noexcept {
  for (int s : l2_retiring_prev_) {
    l2_slots_[static_cast<std::size_t>(s)].key = -1;
    l2_slots_[static_cast<std::size_t>(s)].d2h_pending = false;
    l2_free_.push_back(s);
  }
  l2_retiring_prev_.clear();
  l2_retiring_prev_.swap(l2_retiring_cur_);
}

void Mxfp4ExpertCache::reclaim_completed_d2h_slots() noexcept {
  if (!d2h_in_flight_) return;
  if (cudaEventQuery(d2h_done_ev_) == cudaSuccess) {
    for (int s : l1_retiring_) {
      l1_slots_[static_cast<std::size_t>(s)].key = -1;
      l1_slots_[static_cast<std::size_t>(s)].in_lru = false;
      l1_free_.push_back(s);
    }
    l1_retiring_.clear();
    for (int ls : l2_d2h_targets_) {
      l2_slots_[static_cast<std::size_t>(ls)].d2h_pending = false;
    }
    l2_d2h_targets_.clear();
    d2h_in_flight_ = false;
  }
}

int Mxfp4ExpertCache::pop_free_l2_slot() {
  if (l2_free_.empty()) return -1;
  const int s = l2_free_.front();
  l2_free_.pop_front();
  return s;
}

int Mxfp4ExpertCache::allocate_l2_cache_slot(int key, std::size_t lead_bytes, bool insert_map) {
  if (l2_cap_ == 0 || l2_lru_.empty()) return -1;
  int chosen = -1;
  for (auto it = l2_lru_.rbegin(); it != l2_lru_.rend(); ++it) {
    const auto& s = l2_slots_[static_cast<std::size_t>(*it)];
    if (s.last_epoch != batch_epoch_ && !s.d2h_pending) {
      chosen = *it;
      break;
    }
  }
  if (chosen < 0) chosen = l2_lru_.back();
  auto& slot = l2_slots_[static_cast<std::size_t>(chosen)];
  if (slot.d2h_pending) {
    LECHATON_CUDA_CHECK(cudaEventSynchronize(d2h_done_ev_));
    reclaim_completed_d2h_slots();
  }
  if (slot.key >= 0) {
    l2_map_.erase(slot.key);
  }
  slot.key = key;
  slot.data_offset = lead_bytes;
  slot.last_epoch = batch_epoch_;
  slot.d2h_pending = false;
  l2_lru_.splice(l2_lru_.begin(), l2_lru_, slot.lru_it);
  if (insert_map) {
    l2_map_[key] = chosen;
  }
  return chosen;
}

void* Mxfp4ExpertCache::stage_to_l1(
    const void* host_src, std::size_t& staging_cursor,
    cudaStream_t copy_stream, ExpertResidence& out_res) {
  const std::size_t sidx = staging_cursor++ % stats_.staging_slots;
  void* dst = l1_staging_ + sidx * l1_stride_;
  out_res = ExpertResidence::L1_Staging;
  LECHATON_CUDA_CHECK(
      cudaMemcpyAsync(dst, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
  stats_.bytes_h2d += expert_bytes_;
  return dst;
}

void* Mxfp4ExpertCache::admit_to_free_l1_or_stage(
    int key, const void* host_src, std::size_t& staging_cursor,
    cudaStream_t copy_stream, ExpertResidence& out_res) {
  if (l1_cap_ > 0 && l1_map_.size() < l1_cap_) {
    const int chosen = l1_lru_.back();
    auto& slot = l1_slots_[static_cast<std::size_t>(chosen)];
    if (slot.key < 0) {
      slot.key = key;
      slot.last_epoch = batch_epoch_;
      l1_lru_.splice(l1_lru_.begin(), l1_lru_, slot.lru_it);
      l1_map_[key] = chosen;
      out_res = ExpertResidence::L1_Cache;
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          slot.base_ptr, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
      stats_.bytes_h2d += expert_bytes_;
      return slot.base_ptr;
    }
  }
  return stage_to_l1(host_src, staging_cursor, copy_stream, out_res);
}

void* Mxfp4ExpertCache::promote_l2_to_l1_exclusive(
    int key, int l2_slot_idx, std::size_t& staging_cursor,
    cudaStream_t copy_stream, ExpertResidence& out_res,
    bool& batch_queued_d2h) {
  auto& src_l2 = l2_slots_[static_cast<std::size_t>(l2_slot_idx)];
  const void* host_src = src_l2.base_ptr + src_l2.data_offset;

  if (l1_cap_ == 0) {
    src_l2.last_epoch = batch_epoch_;
    l2_lru_.splice(l2_lru_.begin(), l2_lru_, src_l2.lru_it);
    return stage_to_l1(host_src, staging_cursor, copy_stream, out_res);
  }

  // Case 1: L1 still has empty slots -> move key out of L2 into L1 and recycle L2 slot!
  if (l1_map_.size() < l1_cap_ && !l2_free_.empty()) {
    const int l1_idx = l1_lru_.back();
    auto& l1_s = l1_slots_[static_cast<std::size_t>(l1_idx)];
    if (l1_s.key < 0) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          l1_s.base_ptr, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
      stats_.bytes_h2d += expert_bytes_;
      l1_s.key = key;
      l1_s.last_epoch = batch_epoch_;
      l1_lru_.splice(l1_lru_.begin(), l1_lru_, l1_s.lru_it);
      l1_map_[key] = l1_idx;
      out_res = ExpertResidence::L1_Cache;

      // Remove `l2_slot_idx` from L2 cache (retire after H2D) and push a fresh free slot onto L2 LRU
      l2_map_.erase(key);
      l2_lru_.erase(src_l2.lru_it);
      src_l2.key = -1;
      l2_retiring_cur_.push_back(l2_slot_idx);
      const int fresh = pop_free_l2_slot();
      l2_slots_[static_cast<std::size_t>(fresh)].key = -1;
      l2_slots_[static_cast<std::size_t>(fresh)].last_epoch = 0;
      l2_slots_[static_cast<std::size_t>(fresh)].d2h_pending = false;
      l2_lru_.push_back(fresh);
      l2_slots_[static_cast<std::size_t>(fresh)].lru_it = std::prev(l2_lru_.end());
      return l1_s.base_ptr;
    }
  }

  // Case 2: L1 is full -> TinyLFU exclusive swap (D2H victim -> fresh L2 slot, H2D key -> L1)!
  int vic_idx = -1;
  for (auto it = l1_lru_.rbegin(); it != l1_lru_.rend(); ++it) {
    if (l1_slots_[static_cast<std::size_t>(*it)].last_epoch != batch_epoch_) {
      vic_idx = *it;
      break;
    }
  }
  bool should_swap = (vic_idx >= 0 && !l2_free_.empty());
  if (should_swap && cfg_.admit_on_second_hit) {
    const std::uint16_t cand_f = freq_[static_cast<std::size_t>(key)];
    const int vic_key = l1_slots_[static_cast<std::size_t>(vic_idx)].key;
    const std::uint16_t vic_f =
        (vic_key >= 0) ? freq_[static_cast<std::size_t>(vic_key)] : 0u;
    if (cand_f <= vic_f) {
      should_swap = false;
    }
  }

  if (should_swap) {
    auto& vic_l1 = l1_slots_[static_cast<std::size_t>(vic_idx)];
    const int vic_key = vic_l1.key;
    const int dst_l2_idx = pop_free_l2_slot();
    auto& dst_l2 = l2_slots_[static_cast<std::size_t>(dst_l2_idx)];

    // FULL-DUPLEX PATH: pop a fresh free L1 slot so H2D (`copy_stream`) and D2H (`d2h_stream_`)
    // execute SIMULTANEOUSLY over PCIe 4.0 x16 (~48 GB/s aggregate instead of 24 GB/s half-duplex!)
    if (vic_key >= 0 && !l1_free_.empty() && d2h_stream_ != nullptr) {
      const int dst_l1_idx = l1_free_.front();
      l1_free_.pop_front();
      auto& dst_l1 = l1_slots_[static_cast<std::size_t>(dst_l1_idx)];

      if (!batch_queued_d2h && h2d_prev_recorded_) {
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(d2h_stream_, h2d_prev_ev_, 0));
      }
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          dst_l1.base_ptr, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          dst_l2.base_ptr, vic_l1.base_ptr, expert_bytes_, cudaMemcpyDeviceToHost, d2h_stream_));
      stats_.bytes_h2d += expert_bytes_;
      batch_queued_d2h = true;

      // Update L2: retire `l2_slot_idx`, insert demoted `vic_key` in `dst_l2_idx` (tagged d2h_pending)
      l2_map_.erase(key);
      l2_lru_.erase(src_l2.lru_it);
      src_l2.key = -1;
      l2_retiring_cur_.push_back(l2_slot_idx);

      dst_l2.key = vic_key;
      dst_l2.data_offset = 0;
      dst_l2.last_epoch = batch_epoch_;
      dst_l2.d2h_pending = true;
      l2_d2h_targets_.push_back(dst_l2_idx);
      l2_lru_.push_front(dst_l2_idx);
      dst_l2.lru_it = l2_lru_.begin();
      l2_map_[vic_key] = dst_l2_idx;

      // Update L1: retire `vic_idx` until d2h_done_ev_, insert `dst_l1_idx` at MRU!
      l1_map_.erase(vic_key);
      l1_lru_.erase(vic_l1.lru_it);
      vic_l1.in_lru = false;
      vic_l1.key = -1;
      l1_retiring_.push_back(vic_idx);

      dst_l1.key = key;
      dst_l1.last_epoch = batch_epoch_;
      l1_lru_.push_front(dst_l1_idx);
      dst_l1.lru_it = l1_lru_.begin();
      dst_l1.in_lru = true;
      l1_map_[key] = dst_l1_idx;
      out_res = ExpertResidence::L1_Cache;
      return dst_l1.base_ptr;
    }

    // Fallback in-place FIFO on copy_stream (when swap pool is empty or tiny unit-test L1)
    if (vic_key >= 0) {
      LECHATON_CUDA_CHECK(cudaMemcpyAsync(
          dst_l2.base_ptr, vic_l1.base_ptr, expert_bytes_, cudaMemcpyDeviceToHost, copy_stream));
    }
    LECHATON_CUDA_CHECK(cudaMemcpyAsync(
        vic_l1.base_ptr, host_src, expert_bytes_, cudaMemcpyHostToDevice, copy_stream));
    stats_.bytes_h2d += expert_bytes_;

    l2_map_.erase(key);
    l2_lru_.erase(src_l2.lru_it);
    src_l2.key = -1;
    l2_retiring_cur_.push_back(l2_slot_idx);

    dst_l2.key = vic_key;
    dst_l2.data_offset = 0;
    dst_l2.last_epoch = batch_epoch_;
    dst_l2.d2h_pending = false;
    if (vic_key >= 0) {
      l2_lru_.push_front(dst_l2_idx);
      dst_l2.lru_it = l2_lru_.begin();
      l2_map_[vic_key] = dst_l2_idx;
    } else {
      l2_lru_.push_back(dst_l2_idx);
      dst_l2.lru_it = std::prev(l2_lru_.end());
    }

    if (vic_key >= 0) l1_map_.erase(vic_key);
    vic_l1.key = key;
    vic_l1.last_epoch = batch_epoch_;
    l1_lru_.splice(l1_lru_.begin(), l1_lru_, vic_l1.lru_it);
    l1_map_[key] = vic_idx;
    out_res = ExpertResidence::L1_Cache;
    return vic_l1.base_ptr;
  }

  // Case 3: Not hot enough to evict L1 LRU -> zero-thrash stage into L1 staging ring!
  src_l2.last_epoch = batch_epoch_;
  l2_lru_.splice(l2_lru_.begin(), l2_lru_, src_l2.lru_it);
  return stage_to_l1(host_src, staging_cursor, copy_stream, out_res);
}

void Mxfp4ExpertCache::begin_acquire_batch(
    const std::vector<std::pair<int, int>>& moe_layer_and_expert_ids,
    BatchAcquirePlan& plan,
    cudaStream_t copy_stream,
    bool launch_l3_async,
    bool allow_remote_l1,
    const std::vector<std::uint8_t>* allow_l1_admit) {
  ++batch_epoch_;
  reclaim_retired_l2_slots();
  reclaim_completed_d2h_slots();

  const std::size_t n = moe_layer_and_expert_ids.size();
  plan.handles.assign(n, ExpertSlotHandle{});
  plan.hit_indices.clear();
  plan.remote_hit_indices.clear();
  plan.miss_indices.clear();
  plan.pending_l3.clear();
  plan.nvme_reqs.clear();
  plan.async_l3_launched = false;
  plan.staging_cursor = 0;
  plan.any_h2d_queued = false;

  std::size_t planned_l1_fills = 0;
  bool batch_queued_d2h = false;
  bool copy_waited_d2h = false;

  for (std::size_t i = 0; i < n; ++i) {
    const int moe_l = moe_layer_and_expert_ids[i].first;
    const int eid = moe_layer_and_expert_ids[i].second;
    const int key = make_key(moe_l, eid);
    const bool admit_l1 = (!allow_l1_admit || i >= allow_l1_admit->size() || (*allow_l1_admit)[i] != 0u);
    ++stats_.total_requests;
    if (admit_l1) {
      record_access_and_age(key);
    }

    ExpertSlotHandle& h = plan.handles[i];
    h.moe_layer_idx = moe_l;
    h.expert_id = eid;

    // 1. Check L1A (Primary GPU)
    if (auto it = l1_map_.find(key); it != l1_map_.end()) {
      auto& slot = l1_slots_[static_cast<std::size_t>(it->second)];
      slot.last_epoch = batch_epoch_;
      if (admit_l1) {
        l1_lru_.splice(l1_lru_.begin(), l1_lru_, slot.lru_it);
      }
      h.device_ptr = slot.base_ptr;
      h.device_id = cfg_.primary_device;
      h.residence = ExpertResidence::L1_Cache;
      h.from_l1_hit = true;
      plan.hit_indices.push_back(i);
      ++stats_.l1_hits;
      continue;
    }

    // 2. Check L1B (Optional Secondary GPU)
    if (allow_remote_l1 && r1_cap_ > 0) {
      if (auto it = r1_map_.find(key); it != r1_map_.end()) {
        auto& slot = r1_slots_[static_cast<std::size_t>(it->second)];
        slot.last_epoch = batch_epoch_;
        r1_lru_.splice(r1_lru_.begin(), r1_lru_, slot.lru_it);
        h.device_ptr = slot.base_ptr;
        h.device_id = cfg_.sidecar_device;
        h.residence = ExpertResidence::L1B_Remote;
        h.from_l1_hit = true;
        plan.remote_hit_indices.push_back(i);
        ++stats_.l1_remote_hits;
        continue;
      }
    }

    // 3. Check L2 (Pinned Host RAM) -> Strictly exclusive promotion/swap or zero-thrash stage!
    if (auto it = l2_map_.find(key); it != l2_map_.end()) {
      auto& l2_s = l2_slots_[static_cast<std::size_t>(it->second)];
      if (l2_s.d2h_pending && !copy_waited_d2h) {
        LECHATON_CUDA_CHECK(cudaStreamWaitEvent(copy_stream, d2h_done_ev_, 0));
        copy_waited_d2h = true;
      }
      if (admit_l1) {
        h.device_ptr = promote_l2_to_l1_exclusive(
            key, it->second, plan.staging_cursor, copy_stream, h.residence, batch_queued_d2h);
      } else {
        // Speculative draft-only expert: stage cleanly into L1 staging with ZERO L1 eviction/D2H!
        l2_s.last_epoch = batch_epoch_;
        h.device_ptr = stage_to_l1(
            l2_s.base_ptr + l2_s.data_offset, plan.staging_cursor, copy_stream, h.residence);
      }
      h.device_id = cfg_.primary_device;
      h.from_l2_hit = true;
      plan.miss_indices.push_back(i);
      plan.any_h2d_queued = true;
      ++stats_.l2_hits;
      continue;
    }

    // 4. L3 Miss (NVMe O_DIRECT read directly from stock consolidated safetensors!)
    ++stats_.l3_misses;
    if (manifest_.experts.empty()) {
      throw std::runtime_error("Mxfp4ExpertCache: L3 miss but manifest has no on-disk experts");
    }
    const ExpertDiskEntry& ent = manifest_.expert(moe_l, eid);
    const std::size_t lead = ent.is_contiguous ? static_cast<std::size_t>(ent.byte_offset & 4095ULL) : 0ULL;

    // Strictly exclusive: if L1 still has empty slots (and admit_l1), bypass L2 into L1!
    int l2_slot = -1;
    bool is_bounce = false;
    if (admit_l1 && l1_map_.size() + planned_l1_fills < l1_cap_ && !l2_free_.empty()) {
      l2_slot = pop_free_l2_slot();
      is_bounce = true;
      ++planned_l1_fills;
    } else if (l2_cap_ > 0) {
      l2_slot = allocate_l2_cache_slot(key, lead, /*insert_map=*/false);
      is_bounce = false;
    } else if (!l2_free_.empty()) {
      l2_slot = pop_free_l2_slot();
      is_bounce = true;
    }
    if (l2_slot < 0) {
      throw std::runtime_error("Mxfp4ExpertCache: out of L2/bounce slots for L3 read");
    }

    BatchAcquirePlan::PendingL3 pend;
    pend.out_idx = i;
    pend.key = key;
    pend.l2_slot = l2_slot;
    pend.is_bounce_for_l1 = is_bounce;
    pend.allow_l1_admit = admit_l1;
    pend.lead_bytes = lead;
    pend.entry = &ent;
    plan.pending_l3.push_back(pend);

    if (ent.is_contiguous) {
      DirectReadRequest req;
      req.file_id = ent.file_id;
      req.byte_offset = ent.byte_offset;
      req.byte_size = ent.byte_size;
      req.dst_4k_base = l2_slots_[static_cast<std::size_t>(l2_slot)].base_ptr;
      plan.nvme_reqs.push_back(req);
    }
  }

  if (batch_queued_d2h) {
    LECHATON_CUDA_CHECK(cudaEventRecord(d2h_done_ev_, d2h_stream_));
    d2h_in_flight_ = true;
  }
  if (plan.any_h2d_queued && plan.pending_l3.empty()) {
    LECHATON_CUDA_CHECK(cudaEventRecord(h2d_prev_ev_, copy_stream));
    h2d_prev_recorded_ = true;
  }

  // Dispatch L3 reads on our persistent background thread (zero pthread_create overhead!)
  if (launch_l3_async && !plan.nvme_reqs.empty()) {
    plan.async_l3_launched = true;
    submit_l3_async(plan.nvme_reqs);
  }
}

void Mxfp4ExpertCache::finish_acquire_batch(BatchAcquirePlan& plan, cudaStream_t copy_stream) {
  if (plan.pending_l3.empty()) return;

  if (plan.async_l3_launched) {
    stats_.bytes_nvme += wait_l3_async();
    plan.async_l3_launched = false;
  } else if (!plan.nvme_reqs.empty()) {
    stats_.bytes_nvme += store_.read_batch_direct(plan.nvme_reqs);
  }

  std::vector<ReadRequest> piece_reqs;
  for (const auto& pend : plan.pending_l3) {
    if (!pend.entry->is_contiguous) {
      std::uint8_t* dst = l2_slots_[static_cast<std::size_t>(pend.l2_slot)].base_ptr;
      std::size_t cur = 0;
      for (int p = 0; p < 4; ++p) {
        ReadRequest rr;
        rr.file_id = pend.entry->piece_file_id[p];
        rr.offset = pend.entry->piece_offset[p];
        rr.length = pend.entry->piece_size[p];
        rr.dst = dst + cur;
        piece_reqs.push_back(rr);
        cur += rr.length;
      }
    }
  }
  if (!piece_reqs.empty()) {
    stats_.bytes_nvme += store_.read_batch(piece_reqs);
  }

  for (const auto& pend : plan.pending_l3) {
    const void* host_src =
        l2_slots_[static_cast<std::size_t>(pend.l2_slot)].base_ptr + pend.lead_bytes;
    ExpertSlotHandle& h = plan.handles[pend.out_idx];
    if (pend.is_bounce_for_l1) {
      if (pend.allow_l1_admit) {
        // Strictly exclusive L3 -> L1 direct fill (does NOT consume L2 capacity!)
        h.device_ptr = admit_to_free_l1_or_stage(
            pend.key, host_src, plan.staging_cursor, copy_stream, h.residence);
      } else {
        h.device_ptr = stage_to_l1(host_src, plan.staging_cursor, copy_stream, h.residence);
      }
      l2_retiring_cur_.push_back(pend.l2_slot);
    } else {
      // L1 is full (or draft-only) -> keep newly read expert in L2 and zero-thrash stage to L1 staging!
      l2_map_[pend.key] = pend.l2_slot;
      h.device_ptr = stage_to_l1(host_src, plan.staging_cursor, copy_stream, h.residence);
    }
    h.device_id = cfg_.primary_device;
    plan.miss_indices.push_back(pend.out_idx);
    plan.any_h2d_queued = true;
  }
  plan.pending_l3.clear();
  LECHATON_CUDA_CHECK(cudaEventRecord(h2d_prev_ev_, copy_stream));
  h2d_prev_recorded_ = true;
}

void Mxfp4ExpertCache::acquire_batch(
    const std::vector<std::pair<int, int>>& moe_layer_and_expert_ids,
    std::vector<ExpertSlotHandle>& out_handles,
    cudaStream_t copy_stream) {
  BatchAcquirePlan plan;
  begin_acquire_batch(moe_layer_and_expert_ids, plan, copy_stream, /*launch_l3_async=*/false);
  finish_acquire_batch(plan, copy_stream);
  out_handles = std::move(plan.handles);
}

void Mxfp4ExpertCache::fill_layer_residency_mask(int moe_layer_idx, std::uint8_t* out_mask,
                                                 bool include_l2) const noexcept {
  const int base = moe_layer_idx * n_experts_per_layer_;
  for (int e = 0; e < n_experts_per_layer_; ++e) {
    const int key = base + e;
    bool present = (l1_map_.find(key) != l1_map_.end()) ||
                   (r1_cap_ > 0 && r1_map_.find(key) != r1_map_.end()) ||
                   (include_l2 && l2_map_.find(key) != l2_map_.end());
    out_mask[e] = present ? 1u : 0u;
  }
}

std::vector<HotExpertProfileEntry> Mxfp4ExpertCache::top_hot_experts(std::size_t max_count) const {
  std::vector<HotExpertProfileEntry> out;
  out.reserve(hit_counts_.size());
  for (std::size_t k = 0; k < hit_counts_.size(); ++k) {
    if (hit_counts_[k] == 0) continue;
    HotExpertProfileEntry e;
    e.moe_layer_idx = static_cast<int>(k / static_cast<std::size_t>(n_experts_per_layer_));
    e.expert_id = static_cast<int>(k % static_cast<std::size_t>(n_experts_per_layer_));
    e.hits = hit_counts_[k];
    out.push_back(e);
  }
  std::sort(out.begin(), out.end(),
            [](const HotExpertProfileEntry& a, const HotExpertProfileEntry& b) {
              return a.hits > b.hits;
            });
  if (out.size() > max_count) out.resize(max_count);
  return out;
}

void Mxfp4ExpertCache::reset_stats() noexcept {
  const std::size_t l1 = stats_.l1_slots;
  const std::size_t r1 = stats_.l1_remote_slots;
  const std::size_t l2 = stats_.l2_slots;
  const std::size_t st = stats_.staging_slots;
  stats_ = ExpertCacheStats{};
  stats_.l1_slots = l1;
  stats_.l1_remote_slots = r1;
  stats_.l2_slots = l2;
  stats_.staging_slots = st;
}

std::size_t Mxfp4ExpertCache::shrink_l1_bytes(std::size_t min_bytes_to_free) {
  if (min_bytes_to_free == 0 || l1_chunks_.size() <= 1) return 0;
  LECHATON_CUDA_CHECK(cudaSetDevice(cfg_.primary_device));
  if (d2h_stream_) {
    LECHATON_CUDA_CHECK(cudaStreamSynchronize(d2h_stream_));
  }
  reclaim_completed_d2h_slots();
  reclaim_retired_l2_slots();
  reclaim_retired_l2_slots();  // Flush both retiring generations cleanly

  std::size_t freed = 0;
  while (freed < min_bytes_to_free && l1_chunks_.size() > 1) {
    const L1Chunk c = l1_chunks_.back();
    l1_chunks_.pop_back();

    for (std::size_t s = c.first_slot; s < c.first_slot + c.num_slots; ++s) {
      auto& slot = l1_slots_[s];
      if (slot.key >= 0) {
        l1_map_.erase(slot.key);
        slot.key = -1;
      }
      if (slot.in_lru) {
        l1_lru_.erase(slot.lru_it);
        slot.in_lru = false;
      }
    }

    // Purge any freed-chunk indices from l1_free_, then rebalance swap pool from coldest LRU slots
    std::deque<int> kept_free;
    for (int idx : l1_free_) {
      if (static_cast<std::size_t>(idx) < c.first_slot) {
        kept_free.push_back(idx);
      }
    }
    l1_free_.swap(kept_free);

    while (l1_free_.size() < l1_swap_cap_ && l1_lru_.size() > 1) {
      const int cold = l1_lru_.back();
      l1_lru_.pop_back();
      auto& slot = l1_slots_[static_cast<std::size_t>(cold)];
      if (slot.key >= 0) {
        l1_map_.erase(slot.key);
        slot.key = -1;
      }
      slot.in_lru = false;
      l1_free_.push_back(cold);
    }

    l1_slots_.resize(c.first_slot);
    l1_cap_ = l1_lru_.size();
    l1_swap_cap_ = l1_free_.size();
    stats_.l1_slots = l1_cap_;

    if (c.ptr) {
      LECHATON_CUDA_CHECK(cudaFree(c.ptr));
    }
    freed += c.num_slots * l1_stride_;
  }
  return freed;
}

}  // namespace lechaton
