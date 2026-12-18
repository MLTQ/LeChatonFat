#include <iostream>
#include <string>
#include <vector>

#include "kernels/head/head.h"
#include "lechaton/config.h"
#include "model/runtime.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

namespace {

void print_usage() {
  std::cout << "Usage: lechaton-gen --model-dir <dir> --prompt <text> [options]\n"
            << "  --system <text>             Optional system prompt\n"
            << "  --reasoning-effort <e>      low | high (default) | max | none\n"
            << "  --max-tokens <N>            Max generated tokens (default 512)\n"
            << "  --temperature <T>           Sampling temperature (default 1.0)\n"
            << "  --top-p <P>                 Nucleus top-p (default 1.0)\n"
            << "  --min-p <P>                 Min-p threshold (default 0.005)\n"
            << "  --seed <S>                  RNG seed (default 42)\n"
            << "  --device <D>                Primary CUDA device (default: auto largest VRAM GPU)\n"
            << "  --spine-fp8 / --spine-bf16  Online MXFP8 spine (default) or BF16\n"
            << "  --gdp-fp8 / --gdp-bf16      Optional MXFP8 GDP linears (-1.7 GiB VRAM) or stock BF16 (default)\n"
            << "  --lm-head-fp8 / --lm-head-bf16 Optional MXFP8 LM head (-0.73 GiB VRAM, 2x faster) or BF16 (default)\n"
            << "  --spec-mtp / --no-spec-mtp  Lossless MTP speculative decode (default ON)\n"
            << "  --mtp-steps <1..3>          MTP draft depth (default 1)\n"
            << "  --max-ctx <N>               Max context length (default 1048576)\n"
            << "  --l1-gb <G>                 Override L1 GPU expert pool size in GiB (0=auto)\n"
            << "  --l2-gb <G>                 Override L2 pinned RAM expert pool size in GiB (0=auto)\n"
            << "  --repeat <N>                Run generation N times in-process (to benchmark warm cache)\n"
            << "  --sticky-bias <B>           Optional cache-aware routing bias (default 0.0)\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string prompt;
  std::string system_prompt;
  std::string reasoning_effort = "high";
  int max_tokens = 512;
  int repeat = 1;
  lechaton::RuntimeOptions ropts;
  lechaton::kernels::SamplingParams sparams;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    } else if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--prompt" && i + 1 < argc) prompt = argv[++i];
    else if (a == "--system" && i + 1 < argc) system_prompt = argv[++i];
    else if (a == "--reasoning-effort" && i + 1 < argc) reasoning_effort = argv[++i];
    else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
    else if (a == "--temperature" && i + 1 < argc) sparams.temperature = std::stof(argv[++i]);
    else if (a == "--top-p" && i + 1 < argc) sparams.top_p = std::stof(argv[++i]);
    else if (a == "--min-p" && i + 1 < argc) sparams.min_p = std::stof(argv[++i]);
    else if (a == "--seed" && i + 1 < argc) sparams.seed = std::stoull(argv[++i]);
    else if (a == "--device" && i + 1 < argc) ropts.primary_device = std::stoi(argv[++i]);
    else if (a == "--spine-fp8") ropts.spine_fp8 = true;
    else if (a == "--spine-bf16") ropts.spine_fp8 = false;
    else if (a == "--gdp-fp8") ropts.gdp_fp8 = true;
    else if (a == "--gdp-bf16") ropts.gdp_fp8 = false;
    else if (a == "--lm-head-fp8") ropts.lm_head_fp8 = true;
    else if (a == "--lm-head-bf16") ropts.lm_head_fp8 = false;
    else if (a == "--spec-mtp") ropts.spec_mtp = true;
    else if (a == "--no-spec-mtp") ropts.spec_mtp = false;
    else if (a == "--mtp-steps" && i + 1 < argc) ropts.mtp_steps = std::stoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) ropts.max_ctx = std::stoull(argv[++i]);
    else if (a == "--l1-gb" && i + 1 < argc)
      ropts.l1_vram_override_bytes =
          static_cast<std::size_t>(std::stod(argv[++i]) * 1024.0 * 1024.0 * 1024.0);
    else if (a == "--l2-gb" && i + 1 < argc)
      ropts.l2_ram_override_bytes =
          static_cast<std::size_t>(std::stod(argv[++i]) * 1024.0 * 1024.0 * 1024.0);
    else if (a == "--repeat" && i + 1 < argc) repeat = std::max(1, std::stoi(argv[++i]));
    else if (a == "--sticky-bias" && i + 1 < argc) ropts.sticky_bias = std::stof(argv[++i]);
  }

  if (model_dir.empty() || prompt.empty()) {
    print_usage();
    return 1;
  }

  try {
    auto manifest = lechaton::load_checkpoint_manifest(model_dir);
    auto tok = lechaton::text::TekkenTokenizer::load_from_dir(model_dir);

    std::vector<lechaton::text::ChatMessage> msgs;
    if (!system_prompt.empty()) msgs.push_back({"system", system_prompt, "", "", "", {}});
    msgs.push_back({"user", prompt, "", "", "", {}});

    lechaton::text::ChatFormatOptions fopts;
    fopts.reasoning_effort = (reasoning_effort == "none") ? "" : reasoning_effort;
    const auto prompt_ids = lechaton::text::format_mistral_v15_chat(tok, msgs, fopts);

    std::cerr << "[LeChatonFat] Loading spine + initializing 3-tier MXFP4 cache...\n";
    lechaton::NemoChonkRuntime runtime(manifest, ropts);
    std::cerr << "[LeChatonFat] Ready. Prompt tokens: " << prompt_ids.size()
              << " | L1 slots: " << runtime.cache().stats().l1_slots
              << " | L2 slots: " << runtime.cache().stats().l2_slots << "\n\n";

    for (int rep = 0; rep < repeat; ++rep) {
      lechaton::text::MistralStreamParser parser(tok);
      bool printed_think_hdr = false;
      bool printed_ans_hdr = false;
      lechaton::GenerateStats stats;
      const bool print_text = (rep + 1 == repeat);

      runtime.generate(
          prompt_ids, max_tokens, sparams, tok.eos_id(),
          [&](std::int32_t tid) -> bool {
            const auto d = parser.push_token(tid);
            if (!print_text) return true;
            if (!d.reasoning_delta.empty()) {
              if (!printed_think_hdr) {
                std::cout << "\033[2m<think>\n";
                printed_think_hdr = true;
              }
              std::cout << d.reasoning_delta << std::flush;
            }
            if (!d.content_delta.empty()) {
              if (printed_think_hdr && !printed_ans_hdr) {
                std::cout << "\n</think>\033[0m\n\n";
                printed_ans_hdr = true;
              }
              std::cout << d.content_delta << std::flush;
            }
            return true;
          },
          &stats);

      if (print_text) {
        if (printed_think_hdr && !printed_ans_hdr) std::cout << "\033[0m";
        std::cout << "\n\n";
      }

      const double prefill_tps =
          stats.prefill_ms > 0 ? (stats.prompt_tokens * 1000.0 / stats.prefill_ms) : 0.0;
      const double decode_tps =
          stats.decode_ms > 0 ? (stats.generated_tokens * 1000.0 / stats.decode_ms) : 0.0;
      const double tot_req = std::max<double>(1.0, static_cast<double>(stats.cache_stats.total_requests));
      const double l1_pct = 100.0 * stats.cache_stats.l1_hits / tot_req;
      const double l2_pct = 100.0 * stats.cache_stats.l2_hits / tot_req;
      const double l3_pct = 100.0 * stats.cache_stats.l3_misses / tot_req;
      const double total_tok = std::max<double>(1.0, stats.prompt_tokens + stats.generated_tokens);
      const double h2d_mb_tok = (stats.cache_stats.bytes_h2d / (1024.0 * 1024.0)) / total_tok;
      const double nvme_mb_tok = (stats.cache_stats.bytes_nvme / (1024.0 * 1024.0)) / total_tok;
      std::cerr << "[Run " << (rep + 1) << "/" << repeat << "] Prefill: " << stats.prompt_tokens
                << " tok (" << prefill_tps << " tok/s) | Decode: " << stats.generated_tokens
                << " tok (" << decode_tps << " tok/s, "
                << (stats.decode_ms / std::max(1, stats.generated_tokens)) << " ms/tok) | L1="
                << l1_pct << "% L2=" << l2_pct << "% L3=" << l3_pct << "% | H2D=" << h2d_mb_tok
                << " MB/tok NVMe=" << nvme_mb_tok << " MB/tok";
      if (stats.mtp_drafted > 0) {
        const double acc_pct = 100.0 * stats.mtp_accepted / stats.mtp_drafted;
        const double steps = static_cast<double>(stats.mtp_drafted) / std::max(1, ropts.mtp_steps);
        const double tok_per_step = static_cast<double>(stats.generated_tokens - 1) / std::max(1.0, steps);
        std::cerr << " | MTP=" << stats.mtp_accepted << "/" << stats.mtp_drafted
                  << " (" << acc_pct << "%, " << tok_per_step << " tok/step)";
      }
      std::cerr << "\n";
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }
}
