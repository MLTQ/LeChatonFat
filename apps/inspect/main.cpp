#include <cuda_runtime.h>

#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "lechaton/config.h"
#include "model/budget.h"

namespace {

std::size_t detect_ram_bytes() {
  std::ifstream ifs("/proc/meminfo");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.rfind("MemTotal:", 0) == 0) {
      std::istringstream iss(line.substr(9));
      std::size_t kb = 0;
      iss >> kb;
      return kb * 1024ULL;
    }
  }
  return 54ULL * 1024 * 1024 * 1024;
}

void print_usage() {
  std::cout << "Usage: lechaton-inspect [--model-dir <dir> | --builtin-nano] [options]\n"
            << "  --spine-fp8 / --spine-bf16    MXFP8 (default) or full BF16 spine\n"
            << "  --fp8-kv / --bf16-kv          FP8 528B KV (default) or BF16 KV\n"
            << "  --max-ctx <N>                 Context length (default 1048576)\n"
            << "  --kv-sidecar                  Plan DSA KV cache on secondary GPU\n"
            << "  --vision                      Include 30L Pixtral vision encoder (~3.34 GB)\n"
            << "  --no-mtp                      Disable native 3-step MTP drafter\n"
            << "  --vram-gb <G>                 Override primary GPU VRAM (GiB)\n"
            << "  --sidecar-gb <G>              Override secondary GPU VRAM (GiB)\n"
            << "  --ram-gb <G>                  Override host RAM (GiB)\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  bool builtin_nano = false;
  lechaton::HardwareBudget hw;
  hw.ram_total_bytes = detect_ram_bytes();

  // Auto-detect NVIDIA GPUs (pick largest VRAM as primary, next as optional sidecar)
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
    std::size_t best_mem = 0, second_mem = 0;
    std::cout << "Detected CUDA devices (" << dev_count << "):\n";
    for (int d = 0; d < dev_count; ++d) {
      cudaDeviceProp p{};
      if (cudaGetDeviceProperties(&p, d) == cudaSuccess) {
        std::cout << "  [" << d << "] " << p.name << " — "
                  << (static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0))
                  << " GiB (sm_" << p.major << p.minor << ")\n";
        if (p.totalGlobalMem > best_mem) {
          second_mem = best_mem;
          best_mem = p.totalGlobalMem;
        } else if (p.totalGlobalMem > second_mem) {
          second_mem = p.totalGlobalMem;
        }
      }
    }
    if (best_mem > 0) hw.vram_total_bytes = best_mem;
    if (second_mem > 0) hw.sidecar_vram_bytes = second_mem;
    std::cout << "\n";
  }

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    } else if (a == "--model-dir" && i + 1 < argc) {
      model_dir = argv[++i];
    } else if (a == "--builtin-nano") {
      builtin_nano = true;
    } else if (a == "--spine-fp8") {
      hw.spine_fp8 = true;
    } else if (a == "--spine-bf16") {
      hw.spine_fp8 = false;
    } else if (a == "--fp8-kv") {
      hw.fp8_kv = true;
    } else if (a == "--bf16-kv") {
      hw.fp8_kv = false;
    } else if (a == "--kv-sidecar") {
      hw.kv_on_sidecar = true;
    } else if (a == "--vision") {
      hw.use_vision = true;
    } else if (a == "--no-mtp") {
      hw.use_mtp = false;
    } else if (a == "--max-ctx" && i + 1 < argc) {
      hw.max_ctx = std::stoull(argv[++i]);
    } else if (a == "--vram-gb" && i + 1 < argc) {
      hw.vram_total_bytes = static_cast<std::size_t>(std::stod(argv[++i]) * 1024.0 * 1024.0 * 1024.0);
    } else if (a == "--sidecar-gb" && i + 1 < argc) {
      hw.sidecar_vram_bytes = static_cast<std::size_t>(std::stod(argv[++i]) * 1024.0 * 1024.0 * 1024.0);
    } else if (a == "--ram-gb" && i + 1 < argc) {
      hw.ram_total_bytes = static_cast<std::size_t>(std::stod(argv[++i]) * 1024.0 * 1024.0 * 1024.0);
    } else if (!a.empty() && a[0] != '-' && model_dir.empty()) {
      model_dir = a;
    }
  }

  try {
    lechaton::CheckpointManifest m;
    if (!model_dir.empty()) {
      m = lechaton::load_checkpoint_manifest(model_dir);
    } else {
      (void)builtin_nano;
      m.config = lechaton::ModelConfig::nemo_chonk_nano_default();
      m.model_dir = "<builtin NemoChonk-Nano-95B-A7B-Preview>";
      // Use verified exact checkpoint sizes from HF headers
      m.routed_experts_bytes = 47915728896ULL;
      m.mtp_experts_bytes = 1711276032ULL;
      m.spine_gdp_bytes = 3425239040ULL;
      m.spine_dsa_bytes = 1072803328ULL;
      m.spine_shared_bytes = 1550843904ULL;
      m.spine_dense_ffn_bytes = 641728512ULL;
      m.spine_misc_bytes = 353000000ULL;
      m.embed_bytes = 1610612736ULL;
      m.lm_head_bytes = 1610612736ULL;
      m.mtp_spine_bytes = 148000000ULL;
      m.vision_bytes = 3339227136ULL;
      m.total_checkpoint_bytes = 63283851710ULL;
    }

    const auto report = lechaton::estimate_budget(m, hw);
    std::cout << lechaton::format_budget_report(report, m, hw);
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
