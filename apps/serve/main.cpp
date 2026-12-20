#include <httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "decision_api.h"
#include "kernels/head/head.h"
#include "lechaton/config.h"
#include "model/runtime.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

namespace {

using json = nlohmann::json;

std::atomic<bool> g_shutting_down{false};
httplib::Server* g_server_ptr = nullptr;

void handle_signal(int) {
  g_shutting_down.store(true, std::memory_order_release);
  if (g_server_ptr) g_server_ptr->stop();
}

std::string base64_encode(const std::uint8_t* data, std::size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);
  for (std::size_t i = 0; i < len; i += 3) {
    const std::uint32_t b0 = data[i];
    const std::uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
    const std::uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
    const std::uint32_t v = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(v >> 18) & 63u]);
    out.push_back(kTab[(v >> 12) & 63u]);
    out.push_back((i + 1 < len) ? kTab[(v >> 6) & 63u] : '=');
    out.push_back((i + 2 < len) ? kTab[v & 63u] : '=');
  }
  return out;
}

std::uint16_t f32_to_f16_bits(float f) noexcept {
  std::uint32_t x = 0;
  std::memcpy(&x, &f, sizeof(float));
  const std::uint32_t sign = (x >> 16) & 0x8000u;
  int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
  std::uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<std::uint16_t>(sign);
    mant |= 0x800000u;
    return static_cast<std::uint16_t>(sign | (mant >> (14 - exp)));
  }
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFu);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13));
}

float f16_bits_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      float f = std::ldexp(static_cast<float>(mant), -24);
      return (sign != 0) ? -f : f;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(float));
  return out;
}

std::vector<std::uint8_t> base64_decode(const std::string& in) {
  static constexpr int kDec[256] = {
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
      -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
      -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
      -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
  };
  std::vector<std::uint8_t> out;
  out.reserve((in.size() * 3) / 4);
  int val = 0, valb = -8;
  for (unsigned char c : in) {
    if (c == '=') break;
    const int d = kDec[c];
    if (d < 0) continue;
    val = (val << 6) | d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<std::uint8_t>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

// ── Always-On Live Output Monitor Hub (SSE /v1/live + /v1/live/snapshot) ─────────────────────────
class LiveOutputHub {
 public:
  struct RunRecord {
    int req_id = 0;
    std::string endpoint;
    std::string model;
    std::string status = "prefill";
    std::string prompt_preview;
    int prompt_tokens = 0;
    int prompt_done = 0;
    int gen_tokens = 0;
    double prefill_tps = 0.0;
    double decode_tps = 0.0;
    std::string reasoning;
    std::string content;
    json tool_calls = json::array();
    std::string finish_reason;
  };

  struct Frame {
    std::uint64_t seq = 0;
    std::string event;
    json data;
  };

  int begin_run(const std::string& endpoint, const std::string& model,
                const std::string& prompt_preview, int prompt_tokens) {
    std::lock_guard<std::mutex> lk(mu_);
    const int id = ++next_req_id_;
    RunRecord r;
    r.req_id = id;
    r.endpoint = endpoint;
    r.model = model;
    r.status = "prefill";
    r.prompt_preview = prompt_preview.substr(0, 180);
    r.prompt_tokens = prompt_tokens;
    runs_.push_front(r);
    if (runs_.size() > 24) runs_.pop_back();
    push_frame_locked("start", run_to_json(r));
    return id;
  }

  void update_prefill(int req_id, int done, int total) {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto* r = find_run_locked(req_id)) {
      r->prompt_done = done;
      r->prompt_tokens = total;
    }
    push_frame_locked("prefill", {{"req_id", req_id}, {"prompt_done", done}, {"prompt_tokens", total}});
  }

  void append_delta(int req_id, const std::string& reasoning_delta,
                    const std::string& content_delta, int gen_tokens, double decode_tps) {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto* r = find_run_locked(req_id)) {
      r->status = "generating";
      r->reasoning.append(reasoning_delta);
      r->content.append(content_delta);
      r->gen_tokens = gen_tokens;
      r->decode_tps = decode_tps;
    }
    push_frame_locked("delta", {{"req_id", req_id},
                                {"status", "generating"},
                                {"reasoning", reasoning_delta},
                                {"content", content_delta},
                                {"gen_tokens", gen_tokens},
                                {"decode_tps", decode_tps}});
  }

  void append_tool_call(int req_id, const std::string& name, const std::string& args) {
    std::lock_guard<std::mutex> lk(mu_);
    json tc = {{"name", name}, {"arguments", args}};
    if (auto* r = find_run_locked(req_id)) {
      r->tool_calls.push_back(tc);
    }
    push_frame_locked("tool_call", {{"req_id", req_id}, {"name", name}, {"arguments", args}});
  }

  void finish_run(int req_id, const std::string& status, const std::string& finish_reason,
                  int gen_tokens, double prefill_tps, double decode_tps) {
    std::lock_guard<std::mutex> lk(mu_);
    if (auto* r = find_run_locked(req_id)) {
      r->status = status;
      r->finish_reason = finish_reason;
      r->gen_tokens = gen_tokens;
      r->prefill_tps = prefill_tps;
      r->decode_tps = decode_tps;
    }
    push_frame_locked("finish", {{"req_id", req_id},
                                 {"status", status},
                                 {"finish_reason", finish_reason},
                                 {"gen_tokens", gen_tokens},
                                 {"prefill_tps", prefill_tps},
                                 {"decode_tps", decode_tps}});
  }

  json snapshot_json(std::uint64_t* out_seq = nullptr) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (out_seq) *out_seq = seq_;
    json arr = json::array();
    for (const auto& r : runs_) arr.push_back(run_to_json(r));
    return json{{"runs", arr}};
  }

  std::vector<Frame> wait_frames(std::uint64_t& last_seq, const std::atomic<bool>& stop_flag,
                                 int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
      return stop_flag.load(std::memory_order_acquire) || seq_ > last_seq;
    });
    std::vector<Frame> out;
    for (const auto& f : frames_) {
      if (f.seq > last_seq) {
        out.push_back(f);
        last_seq = f.seq;
      }
    }
    return out;
  }

  void wake_all() { cv_.notify_all(); }

 private:
  static json run_to_json(const RunRecord& r) {
    return json{
        {"req_id", r.req_id},
        {"endpoint", r.endpoint},
        {"model", r.model},
        {"status", r.status},
        {"prompt_preview", r.prompt_preview},
        {"prompt_tokens", r.prompt_tokens},
        {"prompt_done", r.prompt_done},
        {"gen_tokens", r.gen_tokens},
        {"prefill_tps", r.prefill_tps},
        {"decode_tps", r.decode_tps},
        {"reasoning", r.reasoning},
        {"content", r.content},
        {"tool_calls", r.tool_calls},
        {"finish_reason", r.finish_reason},
    };
  }

  RunRecord* find_run_locked(int req_id) {
    for (auto& r : runs_) {
      if (r.req_id == req_id) return &r;
    }
    return nullptr;
  }

  void push_frame_locked(const std::string& ev, json data) {
    frames_.push_back(Frame{++seq_, ev, std::move(data)});
    if (frames_.size() > 2048) frames_.pop_front();
    cv_.notify_all();
  }

  mutable std::mutex mu_;
  std::condition_variable cv_;
  int next_req_id_ = 0;
  std::uint64_t seq_ = 0;
  std::deque<RunRecord> runs_;
  std::deque<Frame> frames_;
};

// ── Affect Lab Steering JSON Persistence ─────────────────────────────────────────────────────────
void save_steering_json(const std::filesystem::path& dir, const lechaton::SteeringSpec& sp) {
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  json j = {
      {"slug", sp.slug},
      {"label", sp.label},
      {"opposite", sp.opposite},
      {"description", sp.description},
      {"snr", sp.snr},
      {"strength", sp.strength},
      {"layer_start", sp.layer_start},
      {"layer_end", sp.layer_end},
      {"stream_mask", sp.stream_mask},
      {"rms_distributed", sp.rms_distributed},
      {"vector", sp.vector},
  };
  const auto p = dir / (sp.slug + ".json");
  std::ofstream ofs(p);
  if (ofs) ofs << j.dump(2);
}

std::vector<lechaton::SteeringSpec> load_steering_dir(const std::filesystem::path& dir) {
  std::vector<lechaton::SteeringSpec> out;
  std::error_code ec;
  if (!std::filesystem::exists(dir, ec)) return out;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (entry.path().extension() != ".json") continue;
    std::ifstream ifs(entry.path());
    if (!ifs) continue;
    try {
      const auto j = json::parse(ifs);
      lechaton::SteeringSpec sp;
      sp.slug = j.value("slug", entry.path().stem().string());
      sp.label = j.value("label", sp.slug);
      sp.opposite = j.value("opposite", "Opposite");
      sp.description = j.value("description", "");
      sp.snr = j.value("snr", 0.0f);
      sp.strength = 0.0f;  // Always boot with 0.0 strength until dialed!
      sp.layer_start = j.value("layer_start", 16);
      sp.layer_end = j.value("layer_end", 28);
      sp.stream_mask = j.value("stream_mask", 0x7u);
      sp.rms_distributed = j.value("rms_distributed", false);
      if (j.contains("vector") && j["vector"].is_array()) {
        sp.vector = j["vector"].get<std::vector<float>>();
      }
      if (!sp.vector.empty()) out.push_back(std::move(sp));
    } catch (...) {
    }
  }
  std::sort(out.begin(), out.end(),
            [](const auto& a, const auto& b) { return a.label < b.label; });
  return out;
}

struct ServerState {
  std::string model_dir;
  std::string model_name = "mistralai/NemoChonk-Nano-95B-A7B-Preview";
  std::filesystem::path vectors_dir = "results/steering";
  lechaton::RuntimeOptions ropts;
  bool auto_load = true;

  std::mutex mu;
  std::atomic<int> state_code{0};  // 0=unloaded, 1=loading, 2=loaded, 3=unloading
  std::unique_ptr<lechaton::CheckpointManifest> manifest;
  std::unique_ptr<lechaton::text::TekkenTokenizer> tokenizer;
  std::unique_ptr<lechaton::NemoChonkRuntime> runtime;

  std::vector<lechaton::SteeringSpec> steering_specs;
  std::vector<lechaton::SteeringSpec> sculpt_lock_specs;
  double last_steer_ms = -1.0;

  // Last completed / active run token history for counterfactual Xenobrane branch-and-steer!
  struct LastRunHistory {
    std::mutex mu;
    std::vector<std::int32_t> prompt_ids;
    std::vector<std::int32_t> generated_ids;
    std::string prompt_preview;
    bool start_in_thinking = false;
    lechaton::kernels::SamplingParams sampling{};
    int max_tokens = 1024;
  };
  LastRunHistory last_run;

  std::vector<lechaton::SteeringSpec> combined_steering_specs() const {
    std::vector<lechaton::SteeringSpec> out = steering_specs;
    out.insert(out.end(), sculpt_lock_specs.begin(), sculpt_lock_specs.end());
    return out;
  }

  void apply_combined_steering_locked() {
    if (!runtime) return;
    const auto ts0 = std::chrono::steady_clock::now();
    runtime->set_steering(combined_steering_specs());
    last_steer_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ts0).count();
  }

  void record_last_run(const std::vector<std::int32_t>& prompt_ids,
                       const std::vector<std::int32_t>& generated_ids,
                       const std::string& preview,
                       bool start_in_thinking,
                       const lechaton::kernels::SamplingParams& sp,
                       int max_tokens) {
    std::lock_guard<std::mutex> lk(last_run.mu);
    last_run.prompt_ids = prompt_ids;
    last_run.generated_ids = generated_ids;
    last_run.prompt_preview = preview;
    last_run.start_in_thinking = start_in_thinking;
    last_run.sampling = sp;
    last_run.max_tokens = max_tokens;
  }

  std::mutex auto_think_mu;
  decision_api::AutoThinkConfig default_auto_think;
  decision_api::PmiNullCache pmi_cache;
  bool auto_think_toks_ready = false;
  decision_api::ParsedQuestion auto_think_q;
  std::vector<std::int32_t> auto_think_suffix;
  std::vector<std::int32_t> auto_think_null_prefix;
  std::atomic<std::uint64_t> req_counter{0};

  LiveOutputHub live_hub;

  void ensure_auto_think_tokens_locked() {
    if (auto_think_toks_ready || !tokenizer) return;
    auto& tok = *tokenizer;
    auto_think_q = decision_api::build_auto_think_question(
        [&](const std::string& s) {
          return tok.encode(s, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
        },
        /*pool_variants=*/true);
    auto_think_suffix.clear();
    auto_think_suffix.push_back(tok.inst_start_id());
    {
      const auto q = tok.encode(auto_think_q.suffix_text, /*add_bos=*/false, /*add_eos=*/false,
                                /*allow_special=*/false);
      auto_think_suffix.insert(auto_think_suffix.end(), q.begin(), q.end());
    }
    auto_think_suffix.push_back(tok.inst_end_id());
    auto_think_suffix.push_back(tok.think_start_id());
    auto_think_suffix.push_back(tok.think_end_id());

    auto_think_null_prefix.clear();
    auto_think_null_prefix.push_back(tok.bos_id());
    auto_think_null_prefix.push_back(tok.sys_start_id());
    {
      const auto sys = tok.encode(decision_api::kDefaultSystemPrompt, /*add_bos=*/false,
                                  /*add_eos=*/false, /*allow_special=*/false);
      auto_think_null_prefix.insert(auto_think_null_prefix.end(), sys.begin(), sys.end());
    }
    auto_think_null_prefix.push_back(tok.sys_end_id());
    auto_think_null_prefix.push_back(tok.inst_start_id());
    {
      const auto ctx = tok.encode(
          std::string("Context:\n") + decision_api::kNullContextPlaceholder + "\n\n",
          /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
      auto_think_null_prefix.insert(auto_think_null_prefix.end(), ctx.begin(), ctx.end());
    }
    auto_think_null_prefix.push_back(tok.inst_end_id());
    auto_think_toks_ready = true;
  }

  const char* state_str() const noexcept {
    switch (state_code.load(std::memory_order_acquire)) {
      case 1: return "loading";
      case 2: return "loaded";
      case 3: return "unloading";
      default: return "unloaded";
    }
  }

  void ensure_loaded() {
    if (runtime) return;
    state_code.store(1, std::memory_order_release);
    try {
      if (!manifest) {
        manifest = std::make_unique<lechaton::CheckpointManifest>(
            lechaton::load_checkpoint_manifest(model_dir));
      }
      if (!tokenizer) {
        tokenizer = std::make_unique<lechaton::text::TekkenTokenizer>(
            lechaton::text::TekkenTokenizer::load_from_dir(model_dir));
      }
      runtime = std::make_unique<lechaton::NemoChonkRuntime>(*manifest, ropts);
      ensure_auto_think_tokens_locked();
      if (!steering_specs.empty() || !sculpt_lock_specs.empty()) {
        apply_combined_steering_locked();
      }
      state_code.store(2, std::memory_order_release);
    } catch (...) {
      state_code.store(0, std::memory_order_release);
      throw;
    }
  }

  void unload() {
    if (!runtime) {
      state_code.store(0, std::memory_order_release);
      return;
    }
    state_code.store(3, std::memory_order_release);
    runtime.reset();
    state_code.store(0, std::memory_order_release);
  }

  json steering_to_json() const {
    const int n_layers = manifest ? static_cast<int>(manifest->config.blocks.size()) : 40;
    const int n_streams = manifest ? manifest->config.wide_residual.num_residuals : 3;
    json arr = json::array();
    int active = 0;
    for (const auto& sp : steering_specs) {
      if (std::abs(sp.strength) >= 0.01f) ++active;
      arr.push_back({
          {"slug", sp.slug},
          {"label", sp.label},
          {"opposite", sp.opposite},
          {"description", sp.description},
          {"snr", sp.snr},
          {"strength", sp.strength},
          {"layer_start", sp.layer_start},
          {"layer_end", sp.layer_end},
          {"stream_mask", sp.stream_mask},
          {"rms_distributed", sp.rms_distributed},
          {"dim", static_cast<int>(sp.vector.size())},
      });
    }
    return json{
        {"layers", n_layers},
        {"streams", n_streams},
        {"apply_ms", last_steer_ms},
        {"active_count", active},
        {"vectors", arr},
    };
  }
};

std::vector<lechaton::text::ChatMessage> parse_openai_messages(const json& jmsgs) {
  std::vector<lechaton::text::ChatMessage> out;
  for (const auto& jm : jmsgs) {
    lechaton::text::ChatMessage m;
    m.role = jm.value("role", "user");
    m.name = jm.value("name", "");
    m.tool_call_id = jm.value("tool_call_id", "");
    m.reasoning = jm.value("reasoning", jm.value("reasoning_content", ""));
    if (jm.contains("content")) {
      if (jm["content"].is_string()) {
        m.content = jm["content"].get<std::string>();
      } else if (jm["content"].is_array()) {
        for (const auto& part : jm["content"]) {
          if (part.value("type", "") == "text") {
            m.content.append(part.value("text", ""));
          }
        }
      }
    }
    if (jm.contains("tool_calls") && jm["tool_calls"].is_array()) {
      for (const auto& jtc : jm["tool_calls"]) {
        lechaton::text::ToolCall tc;
        tc.id = jtc.value("id", "");
        if (jtc.contains("function")) {
          tc.name = jtc["function"].value("name", "");
          tc.arguments_json = jtc["function"].value("arguments", "{}");
        }
        m.tool_calls.push_back(std::move(tc));
      }
    }
    out.push_back(std::move(m));
  }
  return out;
}

std::string preview_from_messages(const std::vector<lechaton::text::ChatMessage>& msgs) {
  for (auto it = msgs.rbegin(); it != msgs.rend(); ++it) {
    if (it->role == "user" && !it->content.empty()) {
      std::string s = it->content;
      std::replace(s.begin(), s.end(), '\n', ' ');
      return s.substr(0, 160);
    }
  }
  return "";
}

void print_usage() {
  std::cout << "Usage: lechaton-serve --model-dir <dir> [options]\n"
            << "  --host <H>            Bind address (default 127.0.0.1)\n"
            << "  --port <P>            HTTP port (default 8007)\n"
            << "  --device <D>          Primary CUDA device (default: auto largest VRAM GPU)\n"
            << "  --spine-fp8 / --spine-bf16\n"
            << "  --gdp-fp8 / --gdp-bf16\n"
            << "  --lm-head-fp8 / --lm-head-bf16\n"
            << "  --spec-mtp / --no-spec-mtp\n"
            << "  --mtp-steps <1..3>    MTP draft depth (default 1)\n"
            << "  --max-ctx <N>         Max context (default 1048576)\n"
            << "  --l1-gb <G>           Override L1 GPU expert pool size in GiB (0=auto)\n"
            << "  --l2-gb <G>           Override L2 pinned RAM expert pool size in GiB (0=auto)\n"
            << "  --sticky-bias <B>     Optional cache-aware routing bias (default 0.0)\n"
            << "  --tap-socket <path>   AF_UNIX SOCK_DGRAM ITAP/ITOK socket (default /tmp/lechaton-taps.sock)\n"
            << "  --tap-blocks <list>   Comma-separated block indices or 'all' (default 8-layer: 4,9,14,19,24,29,34,39)\n"
            << "  --vectors-dir <dir>   Affect Lab steering JSON directory (default results/steering)\n"
            << "  --start-unloaded      Start in 0 B VRAM standby\n"
            << "  --auto-load / --no-auto-load\n"
            << "  --auto-think / --no-auto-think\n"
            << "  --auto-think-off <F>        Effort threshold below which thinking turns OFF (default 0.15)\n"
            << "  --auto-think-unlimited <F>  Effort threshold above which thinking is unlimited (default 0.85)\n"
            << "  --auto-think-min <N>        Minimum finite thinking token budget (default 128)\n"
            << "  --auto-think-max <N>        Maximum finite thinking token budget (default 4096)\n"
            << "  --auto-think-debias <M>     none or pmi (default none)\n";
}

}  // namespace

int main(int argc, char** argv) {
  ServerState st;
  st.ropts.max_ctx = 1048576;
  st.ropts.tap_socket = "/tmp/lechaton-taps.sock";
  std::string host = "127.0.0.1";
  int port = 8007;
  bool start_unloaded = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    } else if (a == "--model-dir" && i + 1 < argc) st.model_dir = argv[++i];
    else if (a == "--host" && i + 1 < argc) host = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
    else if (a == "--device" && i + 1 < argc) st.ropts.primary_device = std::stoi(argv[++i]);
    else if (a == "--spine-fp8") st.ropts.spine_fp8 = true;
    else if (a == "--spine-bf16") st.ropts.spine_fp8 = false;
    else if (a == "--gdp-fp8") st.ropts.gdp_fp8 = true;
    else if (a == "--gdp-bf16") st.ropts.gdp_fp8 = false;
    else if (a == "--lm-head-fp8") st.ropts.lm_head_fp8 = true;
    else if (a == "--lm-head-bf16") st.ropts.lm_head_fp8 = false;
    else if (a == "--spec-mtp") st.ropts.spec_mtp = true;
    else if (a == "--no-spec-mtp") st.ropts.spec_mtp = false;
    else if (a == "--mtp-steps" && i + 1 < argc) st.ropts.mtp_steps = std::stoi(argv[++i]);
    else if (a == "--max-ctx" && i + 1 < argc) st.ropts.max_ctx = std::stoull(argv[++i]);
    else if (a == "--l1-gb" && i + 1 < argc)
      st.ropts.l1_vram_override_bytes =
          static_cast<std::size_t>(std::stod(argv[++i]) * 1024.0 * 1024.0 * 1024.0);
    else if (a == "--l2-gb" && i + 1 < argc)
      st.ropts.l2_ram_override_bytes =
          static_cast<std::size_t>(std::stod(argv[++i]) * 1024.0 * 1024.0 * 1024.0);
    else if (a == "--sticky-bias" && i + 1 < argc) st.ropts.sticky_bias = std::stof(argv[++i]);
    else if (a == "--tap-socket" && i + 1 < argc) st.ropts.tap_socket = argv[++i];
    else if (a == "--tap-blocks" && i + 1 < argc) {
      const std::string spec = argv[++i];
      st.ropts.tap_blocks.clear();
      if (spec == "all" || spec == "ALL") {
        for (int b = 0; b < 40; ++b) st.ropts.tap_blocks.push_back(b);
      } else {
        std::size_t pos = 0;
        while (pos < spec.size()) {
          std::size_t comma = spec.find(',', pos);
          const std::string tok = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
          if (!tok.empty()) st.ropts.tap_blocks.push_back(std::stoi(tok));
          if (comma == std::string::npos) break;
          pos = comma + 1;
        }
      }
    }
    else if (a == "--no-tap") st.ropts.tap_socket.clear();
    else if (a == "--vectors-dir" && i + 1 < argc) st.vectors_dir = argv[++i];
    else if (a == "--start-unloaded") start_unloaded = true;
    else if (a == "--auto-load") st.auto_load = true;
    else if (a == "--no-auto-load") st.auto_load = false;
    else if (a == "--auto-think") st.default_auto_think.enabled = true;
    else if (a == "--no-auto-think") st.default_auto_think.enabled = false;
    else if (a == "--auto-think-off" && i + 1 < argc)
      st.default_auto_think.off_threshold = std::clamp(std::stod(argv[++i]), 0.0, 0.95);
    else if (a == "--auto-think-unlimited" && i + 1 < argc)
      st.default_auto_think.unlimited_threshold = std::clamp(std::stod(argv[++i]), 0.05, 1.01);
    else if (a == "--auto-think-min" && i + 1 < argc)
      st.default_auto_think.min_budget = std::clamp(std::stoi(argv[++i]), 16, 32768);
    else if (a == "--auto-think-max" && i + 1 < argc)
      st.default_auto_think.max_budget = std::clamp(std::stoi(argv[++i]), 16, 65536);
    else if (a == "--auto-think-debias" && i + 1 < argc)
      st.default_auto_think.debias = decision_api::to_lower_ascii(argv[++i]);
  }

  if (st.model_dir.empty()) {
    print_usage();
    return 1;
  }

  st.steering_specs = load_steering_dir(st.vectors_dir);

  try {
    if (!start_unloaded) {
      std::lock_guard<std::mutex> lk(st.mu);
      st.ensure_loaded();
    }
  } catch (const std::exception& ex) {
    std::cerr << "[lechaton-serve] Startup error: " << ex.what() << "\n";
    return 1;
  }

  httplib::Server svr;
  svr.set_read_timeout(300, 0);
  svr.set_write_timeout(300, 0);
  svr.set_idle_interval(0, 100000);
  g_server_ptr = &svr;
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  svr.Get("/health", [&](const httplib::Request&, httplib::Response& res) {
    const int sc = st.state_code.load(std::memory_order_acquire);
    json j = {
        {"status", "ok"},
        {"loaded", sc == 2},
        {"state", st.state_str()},
        {"model", st.model_name},
        {"model_layers", 40},
        {"model_streams", 3},
        {"hidden_dim", 3072},
        {"tap_socket", st.ropts.tap_socket},
        {"tap_blocks", st.ropts.tap_blocks.empty() ? std::vector<int>{4, 9, 14, 19, 24, 29, 34, 39} : st.ropts.tap_blocks},
    };
    if (st.mu.try_lock()) {
      if (st.runtime) {
        j["l1_slots"] = st.runtime->cache().stats().l1_slots;
        j["l2_slots"] = st.runtime->cache().stats().l2_slots;
        j["tap_blocks"] = st.runtime->tap_blocks();
        j["max_ctx"] = st.ropts.max_ctx;
        j["kv_cap"] = st.runtime->kv_capacity();
        j["active_steering"] = st.runtime->active_steering_count();
      }
      st.mu.unlock();
    }
    res.set_content(j.dump(), "application/json");
  });

  svr.Get("/v1/models", [&](const httplib::Request&, httplib::Response& res) {
    const int sc = st.state_code.load(std::memory_order_acquire);
    json j = {
        {"object", "list"},
        {"data", {{{"id", st.model_name},
                   {"object", "model"},
                   {"loaded", sc == 2},
                   {"state", st.state_str()},
                   {"max_model_len", st.ropts.max_ctx},
                   {"owned_by", "mistralai"}}}},
    };
    res.set_content(j.dump(), "application/json");
  });

  // ── Live Output Monitor SSE & Snapshot ────────────────────────────────────────────────────────
  svr.Get("/v1/live/snapshot", [&](const httplib::Request&, httplib::Response& res) {
    res.set_header("Cache-Control", "no-cache");
    res.set_content(
        st.live_hub.snapshot_json().dump(-1, ' ', false, json::error_handler_t::replace),
        "application/json");
  });

  svr.Get("/v1/live", [&](const httplib::Request&, httplib::Response& res) {
    auto started = std::make_shared<std::atomic<bool>>(false);
    res.set_header("Cache-Control", "no-cache");
    res.set_header("X-Accel-Buffering", "no");
    res.set_header("Connection", "close");
    res.set_chunked_content_provider(
        "text/event-stream",
        [&st, started](std::size_t, httplib::DataSink& sink) mutable -> bool {
          if (started->exchange(true, std::memory_order_acq_rel)) {
            sink.done();
            return true;
          }
          auto send_frame = [&](const std::string& ev, const json& data) -> bool {
            std::string frame = "event: " + ev + "\ndata: " +
                                data.dump(-1, ' ', false, json::error_handler_t::replace) +
                                "\n\n";
            return sink.write(frame.data(), frame.size());
          };
          std::uint64_t last_seq = 0;
          if (!send_frame("snapshot", st.live_hub.snapshot_json(&last_seq))) {
            sink.done();
            return false;
          }
          auto last_ping = std::chrono::steady_clock::now();
          while (!g_shutting_down.load(std::memory_order_acquire) && sink.is_writable()) {
            auto frames = st.live_hub.wait_frames(last_seq, g_shutting_down, 150);
            if (g_shutting_down.load(std::memory_order_acquire)) break;
            if (!frames.empty()) {
              for (const auto& f : frames) {
                if (!send_frame(f.event, f.data)) {
                  sink.done();
                  return false;
                }
              }
              last_ping = std::chrono::steady_clock::now();
            } else {
              const auto now = std::chrono::steady_clock::now();
              if (std::chrono::duration<double>(now - last_ping).count() >= 2.0) {
                static constexpr char kPing[] = ": ping\n\n";
                if (!sink.write(kPing, sizeof(kPing) - 1)) {
                  sink.done();
                  return false;
                }
                last_ping = now;
              }
            }
          }
          sink.done();
          return true;
        });
  });

  // ── VRAM Lifecycle Control Plane ──────────────────────────────────────────────────────────────
  svr.Post("/v1/load", [&](const httplib::Request&, httplib::Response& res) {
    try {
      const auto t0 = std::chrono::steady_clock::now();
      std::lock_guard<std::mutex> lk(st.mu);
      const bool already = (st.runtime != nullptr);
      st.ensure_loaded();
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
      res.set_content(json({{"ok", true}, {"loaded", true}, {"already_loaded", already}, {"load_ms", ms}}).dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 500;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
  });

  svr.Post("/v1/unload", [&](const httplib::Request&, httplib::Response& res) {
    const auto t0 = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(st.mu);
    const bool already = (st.runtime == nullptr);
    st.unload();
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0).count();
    res.set_content(json({{"ok", true}, {"loaded", false}, {"already_unloaded", already}, {"unload_ms", ms}}).dump(),
                    "application/json");
  });

  // ── Affect Lab 3-Stream Wide Residual Steering Control Plane ──────────────────────────────────
  svr.Get("/v1/steering", [&](const httplib::Request&, httplib::Response& res) {
    std::lock_guard<std::mutex> lk(st.mu);
    res.set_content(st.steering_to_json().dump(), "application/json");
  });

  svr.Post("/v1/steering", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const auto body = json::parse(req.body);
      std::lock_guard<std::mutex> lk(st.mu);
      if (body.value("reset", false)) {
        for (auto& sp : st.steering_specs) sp.strength = 0.0f;
      }
      if (body.contains("delete") && body["delete"].is_string()) {
        const std::string del = body["delete"].get<std::string>();
        st.steering_specs.erase(
            std::remove_if(st.steering_specs.begin(), st.steering_specs.end(),
                           [&](const auto& s) { return s.slug == del; }),
            st.steering_specs.end());
        std::error_code ec;
        std::filesystem::remove(st.vectors_dir / (del + ".json"), ec);
      }
      if (body.contains("slug") && body["slug"].is_string()) {
        const std::string slug = body["slug"].get<std::string>();
        auto it = std::find_if(st.steering_specs.begin(), st.steering_specs.end(),
                               [&](const auto& s) { return s.slug == slug; });
        if (it == st.steering_specs.end() && body.contains("vector") && body["vector"].is_array()) {
          lechaton::SteeringSpec sp;
          sp.slug = slug;
          sp.label = body.value("label", slug);
          sp.opposite = body.value("opposite", "Opposite");
          sp.description = body.value("description", "");
          sp.snr = body.value("snr", 0.0f);
          sp.vector = body["vector"].get<std::vector<float>>();
          sp.layer_start = body.value("layer_start", 16);
          sp.layer_end = body.value("layer_end", 28);
          sp.stream_mask = body.value("stream_mask", 0x7u);
          sp.rms_distributed = body.value("rms_distributed", false);
          sp.strength = body.value("strength", 0.0f);
          st.steering_specs.push_back(sp);
          if (body.value("save", true)) save_steering_json(st.vectors_dir, sp);
        } else if (it != st.steering_specs.end()) {
          if (body.contains("strength")) it->strength = body["strength"].get<float>();
          if (body.contains("layer_start")) it->layer_start = body["layer_start"].get<int>();
          if (body.contains("layer_end")) it->layer_end = body["layer_end"].get<int>();
          if (body.contains("stream_mask")) it->stream_mask = body["stream_mask"].get<std::uint32_t>();
          if (body.contains("rms_distributed")) it->rms_distributed = body["rms_distributed"].get<bool>();
          if (body.contains("label")) it->label = body["label"].get<std::string>();
        }
      }
      if (st.runtime) {
        st.apply_combined_steering_locked();
      }
      res.set_content(st.steering_to_json().dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", ex.what()}}).dump(), "application/json");
    }
  });

  svr.Post("/v1/steering/extract", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const auto body = json::parse(req.body);
      const std::string slug = body.value("slug", "concept");
      const std::string label = body.value("label", slug);
      const std::string opposite = body.value("opposite", "Neutral");
      const std::string description = body.value("description", "");
      const auto pos_list = body.value("positive", std::vector<std::string>{});
      const auto neg_list = body.value("negative", std::vector<std::string>{});
      if (pos_list.empty() || neg_list.empty()) {
        res.status = 400;
        res.set_content(json({{"error", "positive and negative prompt arrays are required"}}).dump(),
                        "application/json");
        return;
      }

      std::lock_guard<std::mutex> lk(st.mu);
      if (st.auto_load) st.ensure_loaded();
      if (!st.runtime) {
        res.status = 503;
        res.set_content(json({{"error", "model is unloaded; POST /v1/load first"}}).dump(),
                        "application/json");
        return;
      }

      const int nb = static_cast<int>(st.runtime->config().blocks.size());
      const int H = st.runtime->config().dim;
      const int layer = std::clamp(body.value("layer", 23), 0, nb - 1);
      const int l0 = std::clamp(body.value("layer_start", 16), 0, nb - 1);
      const int l1 = std::clamp(body.value("layer_end", 28), l0, nb - 1);

      lechaton::text::ChatFormatOptions fopts;
      fopts.reasoning_effort = "";
      std::vector<std::vector<float>> pvs, nvs;
      std::vector<double> mean_p(static_cast<std::size_t>(H), 0.0);
      std::vector<double> mean_n(static_cast<std::size_t>(H), 0.0);

      for (const auto& p : pos_list) {
        const auto ids = lechaton::text::format_mistral_v15_chat(
            *st.tokenizer, {{"user", p, "", "", "", {}}}, fopts);
        if (ids.empty()) continue;
        auto v = st.runtime->extract_residual(ids, layer);
        for (int i = 0; i < H; ++i) mean_p[static_cast<std::size_t>(i)] += v[static_cast<std::size_t>(i)];
        pvs.push_back(std::move(v));
      }
      for (const auto& p : neg_list) {
        const auto ids = lechaton::text::format_mistral_v15_chat(
            *st.tokenizer, {{"user", p, "", "", "", {}}}, fopts);
        if (ids.empty()) continue;
        auto v = st.runtime->extract_residual(ids, layer);
        for (int i = 0; i < H; ++i) mean_n[static_cast<std::size_t>(i)] += v[static_cast<std::size_t>(i)];
        nvs.push_back(std::move(v));
      }
      const double inv_p = 1.0 / std::max<std::size_t>(1, pvs.size());
      const double inv_n = 1.0 / std::max<std::size_t>(1, nvs.size());
      for (int i = 0; i < H; ++i) {
        mean_p[static_cast<std::size_t>(i)] *= inv_p;
        mean_n[static_cast<std::size_t>(i)] *= inv_n;
      }

      std::vector<float> diff(static_cast<std::size_t>(H));
      double n2 = 0.0;
      for (int i = 0; i < H; ++i) {
        const double d = mean_p[static_cast<std::size_t>(i)] - mean_n[static_cast<std::size_t>(i)];
        diff[static_cast<std::size_t>(i)] = static_cast<float>(d);
        n2 += d * d;
      }
      double scatter = 0.0;
      for (const auto& v : pvs) {
        for (int i = 0; i < H; ++i) {
          const double e = v[static_cast<std::size_t>(i)] - mean_p[static_cast<std::size_t>(i)];
          scatter += e * e;
        }
      }
      for (const auto& v : nvs) {
        for (int i = 0; i < H; ++i) {
          const double e = v[static_cast<std::size_t>(i)] - mean_n[static_cast<std::size_t>(i)];
          scatter += e * e;
        }
      }
      const double raw_norm = std::sqrt(std::max(n2, 1e-12));
      const double snr = raw_norm / std::sqrt(std::max(scatter / std::max<std::size_t>(1, pvs.size() + nvs.size()), 1e-6));
      const float scale = static_cast<float>(std::sqrt(static_cast<double>(H)) / raw_norm);
      for (auto& x : diff) x *= scale;

      lechaton::SteeringSpec sp;
      sp.slug = slug;
      sp.label = label;
      sp.opposite = opposite;
      sp.description = description;
      sp.snr = static_cast<float>(snr);
      sp.strength = body.value("strength", 0.0f);
      sp.layer_start = l0;
      sp.layer_end = l1;
      sp.stream_mask = body.value("stream_mask", 0x7u);
      sp.rms_distributed = body.value("rms_distributed", true);
      sp.vector = std::move(diff);

      auto it = std::find_if(st.steering_specs.begin(), st.steering_specs.end(),
                             [&](const auto& s) { return s.slug == slug; });
      if (it != st.steering_specs.end()) *it = sp;
      else st.steering_specs.push_back(sp);
      save_steering_json(st.vectors_dir, sp);

      st.apply_combined_steering_locked();
      res.set_content(st.steering_to_json().dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", ex.what()}}).dump(), "application/json");
    }
  });

  // ── Xenobrane Closed-Form Plato's Key Residual Extractor (Last / Mean / Mean-No-BOS, Any Blocks)
  auto parse_pool_mode = [](const std::string& s, lechaton::TapPoolMode& out) -> bool {
    if (s == "last") { out = lechaton::TapPoolMode::Last; return true; }
    if (s == "mean" || s == "mean_all") { out = lechaton::TapPoolMode::Mean; return true; }
    if (s == "mean_no_bos" || s == "mean_nobos") { out = lechaton::TapPoolMode::MeanNoBos; return true; }
    return false;
  };
  auto parse_readout_mode = [](const std::string& s, lechaton::TapReadoutMode& out) -> bool {
    if (s == "final" || s == "wide_readout") { out = lechaton::TapReadoutMode::Final; return true; }
    if (s == "next" || s == "next_block") { out = lechaton::TapReadoutMode::NextBlock; return true; }
    if (s == "mean_streams" || s == "streams_mean") { out = lechaton::TapReadoutMode::MeanStreams; return true; }
    return false;
  };

  svr.Post("/v1/xenobrane/extract", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const auto body = json::parse(req.body);
      const auto prompts = body.value("prompts", std::vector<std::string>{});
      if (prompts.empty()) {
        res.status = 400;
        res.set_content(json({{"error", "prompts array is required"}}).dump(), "application/json");
        return;
      }

      const std::string pool_str = body.value("pool", std::string("last"));
      lechaton::TapPoolMode pool_mode = lechaton::TapPoolMode::Last;
      if (!parse_pool_mode(pool_str, pool_mode)) {
        res.status = 400;
        res.set_content(json({{"error", "invalid pool; expected 'last', 'mean', or 'mean_no_bos'"}}).dump(),
                        "application/json");
        return;
      }

      const std::string readout_str = body.value("readout", std::string("final"));
      lechaton::TapReadoutMode readout_mode = lechaton::TapReadoutMode::Final;
      if (!parse_readout_mode(readout_str, readout_mode)) {
        res.status = 400;
        res.set_content(json({{"error", "invalid readout; expected 'final', 'next', or 'mean_streams'"}}).dump(),
                        "application/json");
        return;
      }

      const bool add_bos = body.value("add_bos", true);
      std::vector<int> req_blocks;
      if (body.contains("blocks") && body["blocks"].is_array() && !body["blocks"].empty()) {
        req_blocks = body["blocks"].get<std::vector<int>>();
      } else if (body.contains("layers") && body["layers"].is_array() && !body["layers"].empty()) {
        req_blocks = body["layers"].get<std::vector<int>>();
      }

      std::lock_guard<std::mutex> lk(st.mu);
      if (st.auto_load) st.ensure_loaded();
      if (!st.runtime) {
        res.status = 503;
        res.set_content(json({{"error", "model is unloaded; POST /v1/load first"}}).dump(),
                        "application/json");
        return;
      }
      if (req_blocks.empty()) {
        req_blocks = st.runtime->tap_blocks();
      }

      const int nb = static_cast<int>(st.runtime->spine().blocks().size());
      for (int& b : req_blocks) b = std::clamp(b, 0, nb - 1);
      const std::size_t nt = req_blocks.size();
      const int H = st.runtime->config().dim;
      const std::size_t n = prompts.size();
      std::vector<std::uint16_t> fp16_all(n * nt * static_cast<std::size_t>(H), 0);

      for (std::size_t i = 0; i < n; ++i) {
        auto ids = st.tokenizer->encode(prompts[i], /*add_bos=*/add_bos, /*add_eos=*/false, /*allow_special=*/false);
        if (ids.empty()) ids.push_back(st.tokenizer->bos_id());
        auto taps = st.runtime->extract_taps(ids, req_blocks, pool_mode, readout_mode);
        const std::size_t base = i * nt * static_cast<std::size_t>(H);
        for (std::size_t k = 0; k < taps.size(); ++k) {
          fp16_all[base + k] = f32_to_f16_bits(taps[k]);
        }
      }

      json out = {
          {"count", n},
          {"num_taps", nt},
          {"hidden_dim", H},
          {"tap_blocks", req_blocks},
          {"pool", pool_str},
          {"readout", readout_str},
          {"add_bos", add_bos},
          {"taps_f16_b64", base64_encode(reinterpret_cast<const std::uint8_t*>(fp16_all.data()),
                                         fp16_all.size() * sizeof(std::uint16_t))},
      };
      res.set_content(out.dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", ex.what()}}).dump(), "application/json");
    }
  });

  // ── Patchscopes / SelfIE Live Peak Concept Decoder (`POST /v1/xenobrane/decode_peak`) ────────
  // Injects a live residual vector [H] (unit-RMS matched per wide stream) at a placeholder token
  // inside a cached few-shot SelfIE prompt so the model itself verbalizes the exact active concept!
  // Uses `try_to_lock` by default so hover queries NEVER block active chat generation!
  svr.Post("/v1/xenobrane/decode_peak", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const auto body = json::parse(req.body);
      const bool wait_lock = body.value("wait", false);
      const int inject_block = body.value("inject_block", 8);
      const int max_tokens = std::clamp(body.value("max_tokens", 8), 2, 24);
      const float patch_scale = body.value("patch_scale", 1.0f);
      const float patch_blend = body.value("patch_blend", 1.0f);
      const std::string style = body.value("style", std::string("identity"));

      std::unique_lock<std::mutex> lk(st.mu, std::defer_lock);
      if (wait_lock) {
        lk.lock();
      } else if (!lk.try_lock()) {
        res.set_content(json({{"ok", false}, {"busy", true}}).dump(), "application/json");
        return;
      }
      if (!st.runtime || !st.tokenizer) {
        res.status = 503;
        res.set_content(json({{"ok", false}, {"error", "model is unloaded"}}).dump(), "application/json");
        return;
      }

      const int H = st.runtime->config().dim;
      std::vector<float> vec;
      if (body.contains("vec_f16_b64") && body["vec_f16_b64"].is_string()) {
        const auto bytes = base64_decode(body["vec_f16_b64"].get<std::string>());
        if (bytes.size() != static_cast<std::size_t>(H) * sizeof(std::uint16_t)) {
          res.status = 400;
          res.set_content(json({{"ok", false}, {"error", "vec_f16_b64 length mismatch"}}).dump(),
                          "application/json");
          return;
        }
        vec.resize(static_cast<std::size_t>(H));
        for (int i = 0; i < H; ++i) {
          std::uint16_t bits = 0;
          std::memcpy(&bits, bytes.data() + static_cast<std::size_t>(i) * 2, 2);
          vec[static_cast<std::size_t>(i)] = f16_bits_to_f32(bits);
        }
      } else if (body.contains("vec_f32") && body["vec_f32"].is_array()) {
        vec = body["vec_f32"].get<std::vector<float>>();
        if (static_cast<int>(vec.size()) != H) {
          res.status = 400;
          res.set_content(json({{"ok", false}, {"error", "vec_f32 length mismatch"}}).dump(),
                          "application/json");
          return;
        }
      } else {
        res.status = 400;
        res.set_content(json({{"ok", false}, {"error", "vec_f16_b64 or vec_f32 is required"}}).dump(),
                        "application/json");
        return;
      }

      const auto& tok = *st.tokenizer;
      // Construct SelfIE / Patchscopes few-shot prompt cleanly split around single placeholder token `X`
      std::string prefix_txt, suffix_txt;
      bool use_chat_wrap = false;
      if (style == "chat") {
        use_chat_wrap = true;
        prefix_txt =
            "Name the exact concept, topic, or thought represented by the token inside brackets in 2 to 6 words. Output ONLY the short label.\n"
            "[cat] -> Domestic feline\n"
            "[photosynthesis] -> Plant light energy conversion\n"
            "[gravity] -> Gravitational attraction of mass\n"
            "[";
        suffix_txt = "] ->";
      } else {
        // Classic raw Patchscopes identity/concept completion (few-shot, zero chat-wrapper drift!)
        prefix_txt =
            "cat -> Domestic feline\n"
            "photosynthesis -> Plant light energy conversion\n"
            "Westphalia -> Early modern European sovereignty\n"
            "qualia -> Subjective conscious experience\n";
        suffix_txt = " ->";
      }

      std::vector<std::int32_t> prefix_ids;
      std::vector<std::int32_t> suffix_ids;
      if (use_chat_wrap) {
        prefix_ids.push_back(tok.bos_id());
        prefix_ids.push_back(tok.inst_start_id());
        auto p = tok.encode(prefix_txt, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
        prefix_ids.insert(prefix_ids.end(), p.begin(), p.end());
        auto s = tok.encode(suffix_txt, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
        suffix_ids.insert(suffix_ids.end(), s.begin(), s.end());
        suffix_ids.push_back(tok.inst_end_id());
        if (tok.think_start_id() >= 0 && tok.think_end_id() >= 0) {
          suffix_ids.push_back(tok.think_start_id());
          suffix_ids.push_back(tok.think_end_id());
        }
      } else {
        prefix_ids = tok.encode(prefix_txt, /*add_bos=*/true, /*add_eos=*/false, /*allow_special=*/false);
        suffix_ids = tok.encode(suffix_txt, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
      }

      auto ph_toks = tok.encode("X", /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
      const std::int32_t placeholder_id = ph_toks.empty() ? 1 : ph_toks[0];
      auto nl_toks = tok.encode("\n", /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
      const std::int32_t nl_id = nl_toks.empty() ? -1 : nl_toks[0];

      const auto dec = st.runtime->decode_patchscope(
          prefix_ids, placeholder_id, suffix_ids, vec,
          inject_block, max_tokens, patch_scale, patch_blend,
          tok.eos_id(), nl_id, tok.think_start_id());

      std::string raw_txt = tok.decode(dec.token_ids, /*skip_special_tokens=*/true);
      std::string clean = raw_txt;
      // Truncate at first newline or arrow artifact and trim leading/trailing whitespace & quotes
      if (const auto p_nl = clean.find('\n'); p_nl != std::string::npos) clean.resize(p_nl);
      if (const auto p_ar = clean.find("->"); p_ar != std::string::npos && p_ar > 0) clean.resize(p_ar);
      auto is_trim = [](unsigned char ch) {
        return ch == ' ' || ch == '\t' || ch == '\r' || ch == '"' || ch == '\'' || ch == '`';
      };
      while (!clean.empty() && is_trim(static_cast<unsigned char>(clean.front()))) clean.erase(clean.begin());
      while (!clean.empty() && (is_trim(static_cast<unsigned char>(clean.back())) || clean.back() == '.')) clean.pop_back();

      json out = {
          {"ok", true},
          {"concept", clean},
          {"raw", raw_txt},
          {"inject_block", inject_block},
          {"patch_scale", patch_scale},
          {"style", style},
          {"prefill_ms", dec.prefill_ms},
          {"decode_ms", dec.decode_ms},
          {"reused_prefix", dec.reused_prefix},
      };
      res.set_content(out.dump(), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
  });

  // ── Xenobrane Interactive Concept Sculpting: Persistent Locked Excitations/Ablations & Branch-Steer
  auto parse_sculpt_pins = [&](const json& pins_arr, int H) -> std::vector<lechaton::SteeringSpec> {
    std::vector<lechaton::SteeringSpec> specs;
    if (!pins_arr.is_array()) return specs;
    for (std::size_t idx = 0; idx < pins_arr.size(); ++idx) {
      const auto& jp = pins_arr[idx];
      if (!jp.is_object()) continue;
      const float strength = jp.value("strength", 0.0f);
      if (std::abs(strength) < 1e-4f) continue;

      std::vector<float> vec;
      if (jp.contains("vec_f16_b64") && jp["vec_f16_b64"].is_string()) {
        const auto bytes = base64_decode(jp["vec_f16_b64"].get<std::string>());
        if (bytes.size() != static_cast<std::size_t>(H) * sizeof(std::uint16_t)) continue;
        vec.resize(static_cast<std::size_t>(H));
        for (int i = 0; i < H; ++i) {
          std::uint16_t bits = 0;
          std::memcpy(&bits, bytes.data() + static_cast<std::size_t>(i) * 2, 2);
          vec[static_cast<std::size_t>(i)] = f16_bits_to_f32(bits);
        }
      } else if (jp.contains("vec_f32") && jp["vec_f32"].is_array()) {
        vec = jp["vec_f32"].get<std::vector<float>>();
        if (static_cast<int>(vec.size()) != H) continue;
      } else {
        continue;
      }

      // Normalize to exact unit-RMS for additive steering (ablation path re-normalizes to unit-L2 internally)
      double sq = 0.0;
      for (int i = 0; i < H; ++i) {
        const float v = std::isfinite(vec[static_cast<std::size_t>(i)]) ? vec[static_cast<std::size_t>(i)] : 0.0f;
        vec[static_cast<std::size_t>(i)] = v;
        sq += static_cast<double>(v) * static_cast<double>(v);
      }
      const double rms = std::sqrt(sq / static_cast<double>(H) + 1e-12);
      if (rms < 1e-7) continue;
      const float inv_rms = static_cast<float>(1.0 / rms);
      for (float& v : vec) v *= inv_rms;

      // Calibrated Xenobrane Sculpt gain (empirically measured on NemoChonk-95B L16..28, resid RMS ~0.40):
      //   UI +1.0 -> +0.14 raw rms_distributed (coherent obsession, 0% collapse)
      //   UI +1.4 -> +0.20 raw (strong mid-stream counterfactual branch hijack)
      //   UI -1.0 -> -0.14 repulsion + 0.65 orthogonal directional ablation (coherent concept blindness, 0 side-effects!)
      const bool raw_scale = jp.value("raw_scale", false);
      const float ui_str = std::clamp(strength, -2.5f, 2.5f);
      constexpr float kCalibratedGain = 0.14f;

      lechaton::SteeringSpec sp;
      sp.slug = jp.value("id", std::string("sculpt_") + std::to_string(idx));
      sp.label = jp.value("label", sp.slug);
      sp.strength = raw_scale ? std::clamp(strength, -3.5f, 3.5f) : (ui_str * kCalibratedGain);
      sp.layer_start = jp.value("layer_start", 16);
      sp.layer_end = jp.value("layer_end", 28);
      sp.stream_mask = jp.value("stream_mask", 0x7u);
      sp.rms_distributed = jp.value("rms_distributed", true);
      // Negative pins pair surgical orthogonal projection ablation with calibrated negative repulsion
      const bool do_ablate = (ui_str < 0.0f) && jp.value("ablate_negative", true);
      sp.directional_ablate = do_ablate;
      sp.ablate_beta = do_ablate ? (raw_scale ? 0.0f : std::clamp(-ui_str * 0.65f, 0.15f, 1.35f)) : 0.0f;
      sp.vector = std::move(vec);
      specs.push_back(std::move(sp));
    }
    return specs;
  };

  svr.Get("/v1/xenobrane/last_run", [&](const httplib::Request&, httplib::Response& res) {
    std::lock_guard<std::mutex> lk(st.last_run.mu);
    const std::size_t p_len = st.last_run.prompt_ids.size();
    const std::size_t g_len = st.last_run.generated_ids.size();
    json out = {
        {"ok", true},
        {"has_run", p_len > 0},
        {"prompt_tokens", p_len},
        {"generated_tokens", g_len},
        {"total_tokens", p_len + g_len},
        {"prompt_preview", st.last_run.prompt_preview},
    };
    res.set_content(out.dump(), "application/json");
  });

  svr.Get("/v1/xenobrane/sculpt_locks", [&](const httplib::Request&, httplib::Response& res) {
    std::lock_guard<std::mutex> lk(st.mu);
    json arr = json::array();
    for (const auto& sp : st.sculpt_lock_specs) {
      arr.push_back({
          {"id", sp.slug},
          {"label", sp.label},
          {"strength", sp.strength},
          {"layer_start", sp.layer_start},
          {"layer_end", sp.layer_end},
          {"directional_ablate", sp.directional_ablate},
      });
    }
    res.set_content(json({{"ok", true}, {"count", arr.size()}, {"locks", arr}}).dump(),
                    "application/json");
  });

  svr.Post("/v1/xenobrane/sculpt_locks", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const auto body = json::parse(req.body);
      std::lock_guard<std::mutex> lk(st.mu);
      const int H = st.runtime ? st.runtime->config().dim : 3072;
      if (body.value("clear", false)) {
        st.sculpt_lock_specs.clear();
      } else {
        st.sculpt_lock_specs = parse_sculpt_pins(body.value("pins", json::array()), H);
      }
      if (st.runtime) {
        st.apply_combined_steering_locked();
      }
      json arr = json::array();
      for (const auto& sp : st.sculpt_lock_specs) {
        arr.push_back({
            {"id", sp.slug},
            {"label", sp.label},
            {"strength", sp.strength},
            {"layer_start", sp.layer_start},
            {"layer_end", sp.layer_end},
            {"directional_ablate", sp.directional_ablate},
        });
      }
      std::cerr << "[lechaton-serve] POST /v1/xenobrane/sculpt_locks -> " << arr.size()
                << " locked concept pin(s) active (apply=" << std::fixed << std::setprecision(2)
                << st.last_steer_ms << "ms)\n" << std::flush;
      res.set_content(json({{"ok", true}, {"count", arr.size()}, {"locks", arr}, {"apply_ms", st.last_steer_ms}}).dump(),
                      "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
  });

  svr.Post("/v1/xenobrane/branch_steer", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const auto body = json::parse(req.body);
      const std::string mode = body.value("mode", std::string("sustained"));
      const bool impulse_only = (mode == "impulse");
      const int max_tokens_req = std::clamp(body.value("max_tokens", 512), 1, 4096);

      // Snapshot last run history cleanly before locking inference mutex
      std::vector<std::int32_t> prompt_ids_orig;
      std::vector<std::int32_t> gen_ids_orig;
      std::string orig_preview;
      bool orig_start_think = false;
      lechaton::kernels::SamplingParams sp{};
      {
        std::lock_guard<std::mutex> hlk(st.last_run.mu);
        prompt_ids_orig = st.last_run.prompt_ids;
        gen_ids_orig = st.last_run.generated_ids;
        orig_preview = st.last_run.prompt_preview;
        orig_start_think = st.last_run.start_in_thinking;
        sp = st.last_run.sampling;
      }

      if (prompt_ids_orig.empty()) {
        res.status = 400;
        res.set_content(json({{"ok", false}, {"error", "no previous generation run recorded yet"}}).dump(),
                        "application/json");
        return;
      }

      std::lock_guard<std::mutex> lk(st.mu);
      if (st.auto_load) st.ensure_loaded();
      if (!st.runtime || !st.tokenizer) {
        res.status = 503;
        res.set_content(json({{"ok", false}, {"error", "model is unloaded"}}).dump(), "application/json");
        return;
      }

      const int H = st.runtime->config().dim;
      auto pin_specs = parse_sculpt_pins(body.value("pins", json::array()), H);
      if (body.contains("temperature") && body["temperature"].is_number()) {
        sp.temperature = body["temperature"].get<float>();
      }
      if (body.contains("seed") && body["seed"].is_number_unsigned()) {
        sp.seed = body["seed"].get<std::uint64_t>();
      } else {
        sp.seed = static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
      }
      sp.think_open_id = st.tokenizer->think_start_id();
      sp.think_close_id = st.tokenizer->think_end_id();

      std::vector<std::int32_t> full_ids = prompt_ids_orig;
      full_ids.insert(full_ids.end(), gen_ids_orig.begin(), gen_ids_orig.end());
      const int total_n = static_cast<int>(full_ids.size());
      const int p_len = static_cast<int>(prompt_ids_orig.size());
      const int default_pos = std::max(0, total_n - 1);
      const int branch_pos = std::clamp(body.value("branch_at_pos", default_pos), 0, total_n - 1);
      const int keep_len = branch_pos + 1;

      std::vector<std::int32_t> branch_prefix(full_ids.begin(), full_ids.begin() + keep_len);

      // Reconstruct exact thinking state and kept prefix text at `branch_pos`
      lechaton::text::MistralStreamParser parser(*st.tokenizer);
      parser.set_thinking(orig_start_think);
      bool think_at_branch = orig_start_think;
      std::vector<std::int32_t> kept_gen;
      if (keep_len > p_len) {
        kept_gen.assign(full_ids.begin() + p_len, full_ids.begin() + keep_len);
        for (std::int32_t tid : kept_gen) {
          parser.push_token(tid);
          if (tid == sp.think_open_id) think_at_branch = true;
          else if (tid == sp.think_close_id) think_at_branch = false;
        }
      }
      const std::string kept_reasoning = parser.full_reasoning();
      const std::string kept_content = parser.full_content();
      sp.start_in_thinking = think_at_branch;
      if (sp.max_think_tokens > 0) {
        sp.max_think_tokens = std::max(sp.max_think_tokens, 512);
      }

      // Build descriptive banner for Live Output Monitor
      std::ostringstream pin_desc;
      for (std::size_t i = 0; i < pin_specs.size(); ++i) {
        if (i > 0) pin_desc << ", ";
        if (pin_specs[i].directional_ablate && pin_specs[i].strength < 0.0f) {
          pin_desc << "ABLATE " << pin_specs[i].label << " (" << std::fixed << std::setprecision(1)
                   << pin_specs[i].strength << ")";
        } else {
          pin_desc << (pin_specs[i].strength >= 0.0f ? "+" : "") << std::fixed << std::setprecision(1)
                   << pin_specs[i].strength << " " << pin_specs[i].label;
        }
      }
      const std::string pin_summary = pin_desc.str().empty() ? "unsteered resample" : pin_desc.str();
      const std::string branch_preview =
          "[BRANCH @" + std::to_string(branch_pos) + " · " + mode + ": " + pin_summary + "] " + orig_preview;

      const int live_id = st.live_hub.begin_run(
          "/v1/xenobrane/branch_steer", st.model_name, branch_preview, keep_len);
      const std::string marker = "\n⟪BRANCH @" + std::to_string(branch_pos) + " · " + pin_summary + "⟫\n";
      if (!kept_reasoning.empty() || !kept_content.empty()) {
        st.live_hub.append_delta(
            live_id,
            kept_reasoning + (think_at_branch ? marker : std::string()),
            kept_content + (think_at_branch ? std::string() : marker),
            0, 0.0);
      } else {
        st.live_hub.append_delta(
            live_id,
            think_at_branch ? marker : std::string(),
            think_at_branch ? std::string() : marker,
            0, 0.0);
      }

      lechaton::BranchSteerOptions bopts;
      bopts.base_specs = st.combined_steering_specs();
      bopts.branch_specs = bopts.base_specs;
      bopts.branch_specs.insert(bopts.branch_specs.end(), pin_specs.begin(), pin_specs.end());
      bopts.impulse_only = impulse_only;
      bopts.suppress_prefill_taps = body.value("suppress_prefill_taps", true);

      lechaton::text::MistralStreamParser new_parser(*st.tokenizer);
      new_parser.set_thinking(think_at_branch);
      lechaton::GenerateStats gstats;
      int gen_toks = 0;
      auto t_first = std::chrono::steady_clock::now();

      auto new_gen = st.runtime->generate(
          branch_prefix, max_tokens_req, sp, st.tokenizer->eos_id(),
          [&](std::int32_t tid) {
            if (gen_toks == 0) t_first = std::chrono::steady_clock::now();
            ++gen_toks;
            const auto d = new_parser.push_token(tid);
            const double sec = std::max(1e-4, std::chrono::duration<double>(
                                                  std::chrono::steady_clock::now() - t_first).count());
            if (!d.reasoning_delta.empty() || !d.content_delta.empty()) {
              st.live_hub.append_delta(live_id, d.reasoning_delta, d.content_delta, gen_toks, gen_toks / sec);
            }
            return !g_shutting_down.load(std::memory_order_acquire);
          },
          &gstats,
          [&](int done, int total) { st.live_hub.update_prefill(live_id, done, total); },
          &bopts);

      const double pf_tps = gstats.prefill_ms > 0 ? (gstats.prompt_tokens * 1000.0 / gstats.prefill_ms) : 0.0;
      const double dc_tps = gstats.decode_ms > 0 ? (gstats.generated_tokens * 1000.0 / gstats.decode_ms) : 0.0;
      st.live_hub.finish_run(live_id, "done", "stop", gstats.generated_tokens, pf_tps, dc_tps);

      // Update last_run so recursive branching from the newly forked trajectory works seamlessly!
      std::vector<std::int32_t> merged_gen = kept_gen;
      merged_gen.insert(merged_gen.end(), new_gen.begin(), new_gen.end());
      st.record_last_run(prompt_ids_orig, merged_gen, orig_preview, orig_start_think, sp, max_tokens_req);

      json out = {
          {"ok", true},
          {"branch_at_pos", branch_pos},
          {"mode", mode},
          {"pins_applied", pin_specs.size()},
          {"pin_summary", pin_summary},
          {"kept_reasoning", kept_reasoning},
          {"kept_content", kept_content},
          {"new_reasoning", new_parser.full_reasoning()},
          {"new_content", new_parser.full_content()},
          {"generated_tokens", gstats.generated_tokens},
          {"prefill_ms", gstats.prefill_ms},
          {"decode_ms", gstats.decode_ms},
          {"decode_tps", dc_tps},
      };
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"ok", false}, {"error", ex.what()}}).dump(), "application/json");
    }
  });

  // ── Full Per-Token Trajectory Extractor (`POST /v1/state/extract_trajectory`) ─────────────────
  // Binary [L, T, H] BF16 protocol matching Qwunner/Whalord for all-token mean-pool & flight studies!
  svr.Post("/v1/state/extract_trajectory", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const auto body = json::parse(req.body);
      const std::string prompt = body.value("prompt", std::string(""));
      if (prompt.empty()) {
        res.status = 400;
        res.set_content(json({{"error", "prompt string is required"}}).dump(), "application/json");
        return;
      }

      const std::string readout_str = body.value("readout", std::string("final"));
      lechaton::TapReadoutMode readout_mode = lechaton::TapReadoutMode::Final;
      if (!parse_readout_mode(readout_str, readout_mode)) {
        res.status = 400;
        res.set_content(json({{"error", "invalid readout; expected 'final', 'next', or 'mean_streams'"}}).dump(),
                        "application/json");
        return;
      }

      const bool add_bos = body.value("add_bos", true);
      const int max_tokens = std::max(1, body.value("max_tokens", 512));

      std::lock_guard<std::mutex> lk(st.mu);
      if (st.auto_load) st.ensure_loaded();
      if (!st.runtime) {
        res.status = 503;
        res.set_content(json({{"error", "model is unloaded; POST /v1/load first"}}).dump(),
                        "application/json");
        return;
      }

      const int nb = static_cast<int>(st.runtime->spine().blocks().size());
      std::vector<int> req_blocks;
      if (body.contains("layers") && body["layers"].is_array() && !body["layers"].empty()) {
        req_blocks = body["layers"].get<std::vector<int>>();
      } else if (body.contains("blocks") && body["blocks"].is_array() && !body["blocks"].empty()) {
        req_blocks = body["blocks"].get<std::vector<int>>();
      } else {
        req_blocks.resize(static_cast<std::size_t>(nb));
        for (int b = 0; b < nb; ++b) req_blocks[static_cast<std::size_t>(b)] = b;
      }
      for (int& b : req_blocks) b = std::clamp(b, 0, nb - 1);

      auto ids = st.tokenizer->encode(prompt, /*add_bos=*/add_bos, /*add_eos=*/false, /*allow_special=*/false);
      if (ids.empty()) ids.push_back(st.tokenizer->bos_id());
      const std::size_t cap_toks =
          std::min<std::size_t>(static_cast<std::size_t>(max_tokens), st.ropts.max_ctx);
      if (ids.size() > cap_toks) ids.resize(cap_toks);

      const int H = st.runtime->config().dim;
      auto traj = st.runtime->extract_trajectory_bf16(ids, req_blocks, readout_mode);

      std::ostringstream blk_hdr;
      for (std::size_t i = 0; i < req_blocks.size(); ++i) {
        if (i) blk_hdr << ',';
        blk_hdr << req_blocks[i];
      }
      res.set_header("X-LeChaton-Layers", std::to_string(req_blocks.size()));
      res.set_header("X-LeChaton-Tokens", std::to_string(ids.size()));
      res.set_header("X-LeChaton-Hidden", std::to_string(H));
      res.set_header("X-LeChaton-DType", "bf16");
      res.set_header("X-LeChaton-Blocks", blk_hdr.str());
      res.set_content(
          reinterpret_cast<const char*>(traj.data()),
          traj.size() * sizeof(std::uint16_t),
          "application/octet-stream");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", ex.what()}}).dump(), "application/json");
    }
  });

  // ── Auto-Think Helper + Live Control (`GET/POST /v1/auto_think`) + `POST /v1/decisions` ───────
  auto attach_auto_think_headers = [](httplib::Response& res, const decision_api::AutoThinkDecision& dec) {
    auto fmt_d = [](double v, int prec) {
      std::ostringstream oss;
      oss << std::fixed << std::setprecision(prec) << v;
      return oss.str();
    };
    res.set_header("X-Auto-Think-Tier", dec.tier);
    res.set_header("X-Auto-Think-Effort", fmt_d(dec.effort, 3));
    res.set_header("X-Auto-Think-Budget", std::to_string(dec.think_budget));
    res.set_header("X-Auto-Think-Confidence", fmt_d(dec.confidence, 3));
    res.set_header("X-Auto-Think-Ms", fmt_d(dec.decision_ms, 1));
  };

  auto run_auto_think_locked =
      [&](std::uint64_t req_id, std::vector<std::int32_t>& prompt_ids,
          lechaton::kernels::SamplingParams& sp,
          const decision_api::AutoThinkConfig& at_cfg) -> decision_api::AutoThinkDecision {
    decision_api::AutoThinkDecision dec;
    st.ensure_auto_think_tokens_locked();
    if (prompt_ids.empty() || !st.runtime || !st.tokenizer ||
        prompt_ids.size() + st.auto_think_suffix.size() + 2 > st.ropts.max_ctx) {
      return dec;
    }
    const auto t0 = std::chrono::steady_clock::now();
    lechaton::DecisionQuestionTokens qt;
    qt.suffix_tokens = st.auto_think_suffix;
    qt.option_token_ids = st.auto_think_q.option_token_ids;

    std::vector<float> null_logits;
    const std::vector<float>* null_ptr = nullptr;
    if (at_cfg.debias == "pmi") {
      if (!st.pmi_cache.lookup(st.auto_think_q.pmi_cache_key, null_logits)) {
        const auto nres = st.runtime->score_decision_batch(
            st.auto_think_null_prefix, {qt}, /*reuse_prefix=*/true);
        if (!nres.cancelled && !nres.questions.empty()) {
          null_logits = nres.questions[0].option_logits;
          st.pmi_cache.store(st.auto_think_q.pmi_cache_key, null_logits);
        }
      }
      if (!null_logits.empty()) null_ptr = &null_logits;
    }

    const auto bres = st.runtime->score_decision_batch(prompt_ids, {qt}, /*reuse_prefix=*/true);
    const double dt_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    decision_api::RawQuestionScore raw;
    raw.option_logits = bres.questions[0].option_logits;
    raw.full_logsumexp = bres.questions[0].full_logsumexp;
    dec = decision_api::evaluate_auto_think(st.auto_think_q, raw, null_ptr, at_cfg, dt_ms);

    sp.think_open_id = st.tokenizer->think_start_id();
    sp.think_close_id = st.tokenizer->think_end_id();
    if (dec.enable_thinking) {
      prompt_ids.push_back(st.tokenizer->think_start_id());
      sp.start_in_thinking = true;
      sp.max_think_tokens = dec.think_budget;
    } else {
      prompt_ids.push_back(st.tokenizer->think_start_id());
      prompt_ids.push_back(st.tokenizer->think_end_id());
      sp.start_in_thinking = false;
      sp.max_think_tokens = 0;
    }

    std::cerr << "[lechaton-serve] [req #" << req_id << "] auto-think -> tier=" << dec.tier
              << " effort=" << std::fixed << std::setprecision(3) << dec.effort
              << " budget=" << dec.think_budget << " (conf=" << std::setprecision(2) << dec.confidence
              << ", valid_mass=" << std::setprecision(3) << dec.valid_mass
              << ", reused=" << bres.reused_prefix_tokens << "/" << bres.prefix_tokens
              << ", q=" << std::setprecision(1) << bres.questions_ms
              << "ms, total=" << dec.decision_ms << "ms)\n" << std::flush;
    return dec;
  };

  svr.Get("/v1/auto_think", [&](const httplib::Request&, httplib::Response& res) {
    decision_api::AutoThinkConfig snap;
    {
      std::lock_guard<std::mutex> lk(st.auto_think_mu);
      snap = st.default_auto_think;
    }
    json out = decision_api::auto_think_config_to_json(snap);
    out["ok"] = true;
    res.set_content(out.dump(), "application/json");
  });

  svr.Post("/v1/auto_think", [&](const httplib::Request& req, httplib::Response& res) {
    json body;
    try {
      body = json::parse(req.body);
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", {{"message", ex.what()}}}}).dump(), "application/json");
      return;
    }
    decision_api::AutoThinkConfig snap;
    try {
      std::lock_guard<std::mutex> lk(st.auto_think_mu);
      decision_api::AutoThinkConfig next = st.default_auto_think;
      decision_api::apply_auto_think_config_patch(next, body);
      st.default_auto_think = next;
      snap = st.default_auto_think;
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", {{"message", ex.what()}}}}).dump(), "application/json");
      return;
    }
    std::cerr << "[lechaton-serve] POST /v1/auto_think -> enabled="
              << (snap.enabled ? "true" : "false") << " off=" << snap.off_threshold
              << " unlimited=" << snap.unlimited_threshold << " budget=" << snap.min_budget << ".."
              << snap.max_budget << " debias=" << snap.debias << "\n" << std::flush;
    json out = decision_api::auto_think_config_to_json(snap);
    out["ok"] = true;
    res.set_content(out.dump(), "application/json");
  });

  svr.Post("/v1/decisions", [&](const httplib::Request& req, httplib::Response& res) {
    json body;
    try {
      body = json::parse(req.body);
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", {{"message", ex.what()}}}}).dump(), "application/json");
      return;
    }

    const bool allow_load = body.value("load", st.auto_load);
    const bool unload_after = body.value("unload", false);
    const std::uint64_t req_id = ++st.req_counter;

    std::unique_lock<std::mutex> lk(st.mu);
    try {
      if (!st.runtime && allow_load) st.ensure_loaded();
    } catch (const std::exception& ex) {
      res.status = 503;
      res.set_content(json({{"error", {{"message", std::string("model load failed: ") + ex.what()}}}}).dump(),
                      "application/json");
      return;
    }
    if (!st.runtime || !st.tokenizer) {
      res.status = 503;
      res.set_content(json({{"error", {{"message", "model is unloaded; POST /v1/load or pass \"load\": true"}}}}).dump(),
                      "application/json");
      return;
    }

    const auto& tok = *st.tokenizer;
    auto enc_plain = [&](const std::string& s) {
      return tok.encode(s, /*add_bos=*/false, /*add_eos=*/false, /*allow_special=*/false);
    };
    auto append_enc = [&](std::vector<std::int32_t>& dst, const std::string& s) {
      if (s.empty()) return;
      const auto t = enc_plain(s);
      dst.insert(dst.end(), t.begin(), t.end());
    };

    decision_api::ParsedDecisionRequest dreq;
    try {
      dreq = decision_api::parse_request(body, enc_plain);
    } catch (const std::exception& ex) {
      if (unload_after) st.unload();
      res.status = 400;
      res.set_content(json({{"error", {{"message", ex.what()}}}}).dump(), "application/json");
      return;
    }

    auto build_prefix = [&](bool null_mode) -> std::vector<std::int32_t> {
      std::vector<std::int32_t> ids;
      if (!null_mode && dreq.has_messages) {
        auto msgs = parse_openai_messages(dreq.messages);
        bool has_sys = false;
        for (const auto& m : msgs) {
          if (m.role == "system" || m.role == "developer") {
            has_sys = true;
            break;
          }
        }
        if (!has_sys && !dreq.system_prompt.empty()) {
          msgs.insert(msgs.begin(), {"system", dreq.system_prompt, "", "", "", {}});
        }
        lechaton::text::ChatFormatOptions cf;
        cf.reasoning_effort = "";
        ids = lechaton::text::format_mistral_v15_chat(tok, msgs, cf);
        ids.push_back(tok.inst_start_id());
      } else {
        ids.push_back(tok.bos_id());
        if (!dreq.system_prompt.empty()) {
          ids.push_back(tok.sys_start_id());
          append_enc(ids, dreq.system_prompt);
          ids.push_back(tok.sys_end_id());
        }
        ids.push_back(tok.inst_start_id());
        append_enc(ids, std::string("Context:\n") +
                            (null_mode ? std::string(decision_api::kNullContextPlaceholder)
                                       : dreq.input_text) +
                            "\n\n");
      }
      return ids;
    };

    auto build_suffix = [&](const decision_api::ParsedQuestion& q) -> std::vector<std::int32_t> {
      std::vector<std::int32_t> ids;
      append_enc(ids, q.suffix_text);
      ids.push_back(tok.inst_end_id());
      ids.push_back(tok.think_start_id());
      if (dreq.enable_thinking) {
        append_enc(ids, "\n");
      } else {
        ids.push_back(tok.think_end_id());
      }
      if (!dreq.answer_prefix.empty()) append_enc(ids, dreq.answer_prefix);
      return ids;
    };

    const std::vector<std::int32_t> prefix_ids = build_prefix(/*null_mode=*/false);
    std::vector<lechaton::DecisionQuestionTokens> qtoks;
    qtoks.reserve(dreq.questions.size());
    for (const auto& q : dreq.questions) {
      lechaton::DecisionQuestionTokens qt;
      qt.suffix_tokens = build_suffix(q);
      qt.option_token_ids = q.option_token_ids;
      if (prefix_ids.size() + qt.suffix_tokens.size() > st.ropts.max_ctx) {
        if (unload_after) st.unload();
        res.status = 400;
        res.set_content(
            json({{"error",
                   {{"message", "question '" + q.id + "' prompt (" +
                                    std::to_string(prefix_ids.size() + qt.suffix_tokens.size()) +
                                    " tokens) exceeds max_ctx=" + std::to_string(st.ropts.max_ctx)}}}})
                .dump(),
            "application/json");
        return;
      }
      qtoks.push_back(std::move(qt));
    }

    auto on_dec_progress = [&](int, int) -> bool {
      return !g_shutting_down.load(std::memory_order_acquire) && !req.is_connection_closed();
    };
    const auto t_total0 = std::chrono::steady_clock::now();
    lechaton::DecisionBatchResult batch_res;
    double debias_ms = 0.0;
    std::vector<std::vector<float>> null_logits_vec;
    const bool use_pmi = (dreq.debias == "pmi");

    try {
      if (use_pmi) {
        const auto td0 = std::chrono::steady_clock::now();
        null_logits_vec.resize(dreq.questions.size());
        std::vector<std::size_t> missing_idx;
        std::vector<lechaton::DecisionQuestionTokens> missing_q;
        for (std::size_t i = 0; i < dreq.questions.size(); ++i) {
          if (!st.pmi_cache.lookup(dreq.questions[i].pmi_cache_key, null_logits_vec[i])) {
            missing_idx.push_back(i);
            missing_q.push_back(qtoks[i]);
          }
        }
        if (!missing_q.empty()) {
          const auto null_prefix = build_prefix(/*null_mode=*/true);
          const auto null_res = st.runtime->score_decision_batch(
              null_prefix, missing_q, /*reuse_prefix=*/true, on_dec_progress);
          if (null_res.cancelled) {
            if (unload_after) st.unload();
            res.status = 503;
            res.set_content(json({{"error", {{"message", "decision scoring cancelled"}}}}).dump(),
                            "application/json");
            return;
          }
          for (std::size_t m = 0; m < missing_idx.size(); ++m) {
            const std::size_t qi = missing_idx[m];
            null_logits_vec[qi] = null_res.questions[m].option_logits;
            st.pmi_cache.store(dreq.questions[qi].pmi_cache_key, null_logits_vec[qi]);
          }
        }
        debias_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
      }
      batch_res = st.runtime->score_decision_batch(prefix_ids, qtoks, dreq.reuse_prefix, on_dec_progress);
      if (batch_res.cancelled) {
        if (unload_after) st.unload();
        res.status = 503;
        res.set_content(json({{"error", {{"message", "decision scoring cancelled"}}}}).dump(),
                        "application/json");
        return;
      }
    } catch (const std::exception& ex) {
      if (unload_after) st.unload();
      res.status = 500;
      res.set_content(json({{"error", {{"message", std::string("decision scoring failed: ") + ex.what()}}}}).dump(),
                      "application/json");
      return;
    }

    if (unload_after) st.unload();
    lk.unlock();

    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total0).count();

    json results_arr = json::array();
    int total_q_toks = 0;
    for (std::size_t i = 0; i < dreq.questions.size(); ++i) {
      decision_api::RawQuestionScore raw;
      raw.option_logits = batch_res.questions[i].option_logits;
      raw.full_logsumexp = batch_res.questions[i].full_logsumexp;
      total_q_toks += batch_res.questions[i].suffix_tokens;
      const std::vector<float>* null_ptr = use_pmi ? &null_logits_vec[i] : nullptr;
      results_arr.push_back(decision_api::build_question_result_json(
          dreq.questions[i], raw, null_ptr, dreq.temperature, dreq.return_logits));
    }

    std::cerr << "[lechaton-serve] [dec #" << req_id << "] POST /v1/decisions (prefix="
              << batch_res.prefix_tokens << " tok, reused=" << batch_res.reused_prefix_tokens
              << " tok, questions=" << dreq.questions.size() << ", q_toks=" << total_q_toks
              << ", output_tokens=0, total=" << std::fixed << std::setprecision(1) << total_ms
              << "ms)\n" << std::flush;

    json out = {
        {"id", "dec-" + std::to_string(req_id)},
        {"object", "decision.batch"},
        {"created", static_cast<std::int64_t>(std::time(nullptr))},
        {"model", st.model_name},
        {"debias", dreq.debias},
        {"results", std::move(results_arr)},
        {"usage",
         {{"prefix_tokens", batch_res.prefix_tokens},
          {"reused_prefix_tokens", batch_res.reused_prefix_tokens},
          {"question_tokens", total_q_toks},
          {"output_tokens", 0},
          {"total_tokens", batch_res.prefix_tokens + total_q_toks}}},
        {"timings",
         {{"prefix_ms", batch_res.prefix_ms},
          {"questions_ms", batch_res.questions_ms},
          {"debias_ms", debias_ms},
          {"total_ms", total_ms}}},
    };
    res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
  });

  // ── OpenAI-Compatible /v1/chat/completions (Streaming SSE + Non-Streaming + Live Hub) ─────────
  svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const auto body = json::parse(req.body);
      const bool stream = body.value("stream", false);
      const int max_tokens = body.value("max_tokens", body.value("max_completion_tokens", 1024));
      const std::uint64_t req_id = ++st.req_counter;

      lechaton::kernels::SamplingParams sp;
      sp.temperature = body.value("temperature", 1.0f);
      sp.top_p = body.value("top_p", 1.0f);
      sp.min_p = body.value("min_p", 0.005f);
      sp.top_k = body.value("top_k", 0);
      sp.seed = body.value("seed", static_cast<std::uint64_t>(std::time(nullptr)));
      if (body.contains("max_think_tokens") && body["max_think_tokens"].is_number_integer()) {
        sp.max_think_tokens = body["max_think_tokens"].get<int>();
      }

      decision_api::AutoThinkConfig at_defaults_snap;
      {
        std::lock_guard<std::mutex> lk(st.auto_think_mu);
        at_defaults_snap = st.default_auto_think;
      }
      decision_api::AutoThinkConfig at_cfg;
      const bool use_auto_think =
          decision_api::resolve_auto_think_request(body, at_defaults_snap, at_cfg);

      lechaton::text::ChatFormatOptions fopts;
      std::string reff = body.value("reasoning_effort", std::string("high"));
      bool explicit_disable_thinking = false;
      if (use_auto_think) {
        // Keep [MODEL_SETTINGS] immutable across turns so shared prefixes stay consistent;
        // auto-think decides [THINK] vs [THINK][/THINK] at the tail + continuous token budget.
        fopts.reasoning_effort = "high";
      } else {
        if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean() &&
            !body["enable_thinking"].get<bool>()) {
          explicit_disable_thinking = true;
          reff.clear();
        }
        const std::string rl = decision_api::to_lower_ascii(reff);
        if (rl == "none" || rl == "off" || rl == "0") {
          explicit_disable_thinking = true;
          reff.clear();
        }
        fopts.reasoning_effort = reff;
      }
      if (body.contains("tools") && body["tools"].is_array() && !body["tools"].empty()) {
        fopts.tools_json = body["tools"].dump();
      }
      const auto msgs = parse_openai_messages(body.at("messages"));
      const std::string preview = preview_from_messages(msgs);

      if (!stream) {
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.auto_load) st.ensure_loaded();
        if (!st.runtime) {
          res.status = 503;
          res.set_content(json({{"error", {{"message", "model is unloaded; POST /v1/load first"}}}}).dump(),
                          "application/json");
          return;
        }
        auto prompt_ids = lechaton::text::format_mistral_v15_chat(*st.tokenizer, msgs, fopts);
        sp.think_open_id = st.tokenizer->think_start_id();
        sp.think_close_id = st.tokenizer->think_end_id();
        decision_api::AutoThinkDecision at_dec;
        bool has_at_dec = false;
        if (use_auto_think) {
          at_dec = run_auto_think_locked(req_id, prompt_ids, sp, at_cfg);
          has_at_dec = true;
          attach_auto_think_headers(res, at_dec);
        } else if (explicit_disable_thinking) {
          prompt_ids.push_back(st.tokenizer->think_start_id());
          prompt_ids.push_back(st.tokenizer->think_end_id());
          sp.start_in_thinking = false;
          sp.max_think_tokens = 0;
        }

        const int live_id = st.live_hub.begin_run(
            "/v1/chat/completions", st.model_name, preview, static_cast<int>(prompt_ids.size()));

        lechaton::text::MistralStreamParser parser(*st.tokenizer);
        parser.set_thinking(sp.start_in_thinking);
        lechaton::GenerateStats gstats;
        int gen_toks = 0;
        const auto t_dec0 = std::chrono::steady_clock::now();
        auto t_first = t_dec0;

        auto gen_ids = st.runtime->generate(
            prompt_ids, max_tokens, sp, st.tokenizer->eos_id(),
            [&](std::int32_t tid) {
              if (gen_toks == 0) t_first = std::chrono::steady_clock::now();
              ++gen_toks;
              const auto d = parser.push_token(tid);
              const double sec = std::max(1e-4, std::chrono::duration<double>(
                                                    std::chrono::steady_clock::now() - t_first).count());
              if (!d.reasoning_delta.empty() || !d.content_delta.empty()) {
                st.live_hub.append_delta(live_id, d.reasoning_delta, d.content_delta, gen_toks,
                                         gen_toks / sec);
              }
              if (d.finished_tool_call) {
                st.live_hub.append_tool_call(live_id, d.completed_tool_call.name,
                                             d.completed_tool_call.arguments_json);
              }
              return !g_shutting_down.load(std::memory_order_acquire);
            },
            &gstats,
            [&](int done, int total) { st.live_hub.update_prefill(live_id, done, total); });

        st.record_last_run(prompt_ids, gen_ids, preview, sp.start_in_thinking, sp, max_tokens);

        const auto tcs = parser.flush_pending_tool_calls();
        const double pf_tps = gstats.prefill_ms > 0 ? (gstats.prompt_tokens * 1000.0 / gstats.prefill_ms) : 0.0;
        const double dc_tps = gstats.decode_ms > 0 ? (gstats.generated_tokens * 1000.0 / gstats.decode_ms) : 0.0;
        const std::string fin = tcs.empty() ? "stop" : "tool_calls";
        st.live_hub.finish_run(live_id, "done", fin, gstats.generated_tokens, pf_tps, dc_tps);

        json msg_obj = {{"role", "assistant"}, {"content", parser.full_content()}};
        if (!parser.full_reasoning().empty()) {
          msg_obj["reasoning"] = parser.full_reasoning();
          msg_obj["reasoning_content"] = parser.full_reasoning();
        }
        if (!tcs.empty()) {
          json jtc = json::array();
          for (const auto& tc : tcs) {
            jtc.push_back({{"id", tc.id},
                           {"type", "function"},
                           {"function", {{"name", tc.name}, {"arguments", tc.arguments_json}}}});
          }
          msg_obj["tool_calls"] = jtc;
        }
        json out = {
            {"id", "chatcmpl-lechaton"},
            {"object", "chat.completion"},
            {"created", static_cast<std::int64_t>(std::time(nullptr))},
            {"model", st.model_name},
            {"choices", {{{"index", 0}, {"message", msg_obj}, {"finish_reason", fin}}}},
            {"usage", {{"prompt_tokens", gstats.prompt_tokens},
                       {"completion_tokens", gstats.generated_tokens},
                       {"total_tokens", gstats.prompt_tokens + gstats.generated_tokens}}},
        };
        if (has_at_dec) out["auto_think"] = decision_api::auto_think_to_json(at_dec);
        res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
      } else {
        // Prepare prompt + run zero-output-token auto-think BEFORE starting SSE so X-Auto-Think-* headers
        // are sent cleanly and the hot prefix snapshot carries directly into `generate()`!
        std::vector<std::int32_t> prompt_ids;
        decision_api::AutoThinkDecision at_dec;
        bool has_at_dec = false;
        {
          std::lock_guard<std::mutex> lk(st.mu);
          if (st.auto_load) st.ensure_loaded();
          if (!st.runtime) {
            res.status = 503;
            res.set_content(json({{"error", {{"message", "model is unloaded; POST /v1/load first"}}}}).dump(),
                            "application/json");
            return;
          }
          prompt_ids = lechaton::text::format_mistral_v15_chat(*st.tokenizer, msgs, fopts);
          sp.think_open_id = st.tokenizer->think_start_id();
          sp.think_close_id = st.tokenizer->think_end_id();
          if (use_auto_think) {
            at_dec = run_auto_think_locked(req_id, prompt_ids, sp, at_cfg);
            has_at_dec = true;
            attach_auto_think_headers(res, at_dec);
          } else if (explicit_disable_thinking) {
            prompt_ids.push_back(st.tokenizer->think_start_id());
            prompt_ids.push_back(st.tokenizer->think_end_id());
            sp.start_in_thinking = false;
            sp.max_think_tokens = 0;
          }
        }

        auto started = std::make_shared<std::atomic<bool>>(false);
        res.set_header("Cache-Control", "no-cache");
        res.set_header("X-Accel-Buffering", "no");
        res.set_header("Connection", "close");
        res.set_chunked_content_provider(
            "text/event-stream",
            [&st, started, prompt_ids = std::move(prompt_ids), sp, max_tokens, preview,
             at_dec, has_at_dec](std::size_t, httplib::DataSink& sink) -> bool {
              if (started->exchange(true, std::memory_order_acq_rel)) {
                sink.done();
                return true;
              }
              int live_id = 0;
              try {
                std::lock_guard<std::mutex> lk(st.mu);
                if (st.auto_load) st.ensure_loaded();
                if (!st.runtime) {
                  const std::string err = "data: {\"error\":\"model unloaded\"}\n\ndata: [DONE]\n\n";
                  sink.write(err.data(), err.size());
                  sink.done();
                  return true;
                }
                live_id = st.live_hub.begin_run(
                    "/v1/chat/completions", st.model_name, preview, static_cast<int>(prompt_ids.size()));

                lechaton::text::MistralStreamParser parser(*st.tokenizer);
                parser.set_thinking(sp.start_in_thinking);
                const std::int64_t created = static_cast<std::int64_t>(std::time(nullptr));
                lechaton::GenerateStats gstats;
                int gen_toks = 0;
                auto t_first = std::chrono::steady_clock::now();
                bool cancelled = false;

                auto gen_ids = st.runtime->generate(
                    prompt_ids, max_tokens, sp, st.tokenizer->eos_id(),
                    [&](std::int32_t tid) -> bool {
                      if (gen_toks == 0) t_first = std::chrono::steady_clock::now();
                      ++gen_toks;
                      const auto d = parser.push_token(tid);
                      const double sec = std::max(1e-4, std::chrono::duration<double>(
                                                            std::chrono::steady_clock::now() - t_first).count());
                      json delta = json::object();
                      if (!d.reasoning_delta.empty()) {
                        delta["reasoning"] = d.reasoning_delta;
                        delta["reasoning_content"] = d.reasoning_delta;
                      }
                      if (!d.content_delta.empty()) {
                        delta["content"] = d.content_delta;
                      }
                      if (!d.reasoning_delta.empty() || !d.content_delta.empty()) {
                        st.live_hub.append_delta(live_id, d.reasoning_delta, d.content_delta,
                                                 gen_toks, gen_toks / sec);
                      }
                      if (d.finished_tool_call) {
                        st.live_hub.append_tool_call(live_id, d.completed_tool_call.name,
                                                     d.completed_tool_call.arguments_json);
                        delta["tool_calls"] = json::array({{
                            {"index", static_cast<int>(parser.tool_calls().size()) - 1},
                            {"id", d.completed_tool_call.id},
                            {"type", "function"},
                            {"function", {{"name", d.completed_tool_call.name},
                                          {"arguments", d.completed_tool_call.arguments_json}}},
                        }});
                      }
                      if (!delta.empty()) {
                        json chunk = {
                            {"id", "chatcmpl-lechaton"},
                            {"object", "chat.completion.chunk"},
                            {"created", created},
                            {"model", st.model_name},
                            {"choices", {{{"index", 0}, {"delta", delta}, {"finish_reason", nullptr}}}},
                        };
                        const std::string line =
                            "data: " + chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                        if (!sink.write(line.data(), line.size())) {
                          cancelled = true;
                          return false;
                        }
                      }
                      return !g_shutting_down.load(std::memory_order_acquire);
                    },
                    &gstats,
                    [&](int done, int total) { st.live_hub.update_prefill(live_id, done, total); });

                st.record_last_run(prompt_ids, gen_ids, preview, sp.start_in_thinking, sp, max_tokens);

                const auto tcs = parser.flush_pending_tool_calls();
                const std::string fin = cancelled ? "cancelled" : (tcs.empty() ? "stop" : "tool_calls");
                const double pf_tps = gstats.prefill_ms > 0 ? (gstats.prompt_tokens * 1000.0 / gstats.prefill_ms) : 0.0;
                const double dc_tps = gstats.decode_ms > 0 ? (gstats.generated_tokens * 1000.0 / gstats.decode_ms) : 0.0;
                st.live_hub.finish_run(live_id, cancelled ? "cancelled" : "done",
                                       fin, gstats.generated_tokens, pf_tps, dc_tps);

                if (!cancelled) {
                  json final_chunk = {
                      {"id", "chatcmpl-lechaton"},
                      {"object", "chat.completion.chunk"},
                      {"created", created},
                      {"model", st.model_name},
                      {"choices", {{{"index", 0}, {"delta", json::object()}, {"finish_reason", fin}}}},
                  };
                  if (has_at_dec) final_chunk["auto_think"] = decision_api::auto_think_to_json(at_dec);
                  const std::string fline =
                      "data: " + final_chunk.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
                  sink.write(fline.data(), fline.size());
                }
                const std::string done = "data: [DONE]\n\n";
                sink.write(done.data(), done.size());
                sink.done();
                return true;
              } catch (const std::exception& ex) {
                std::cerr << "[lechaton-serve] Stream error: " << ex.what() << "\n" << std::flush;
                if (live_id > 0) {
                  st.live_hub.finish_run(live_id, "error", ex.what(), 0, 0.0, 0.0);
                }
                const json err_j = {{"error", {{"message", ex.what()}}}};
                const std::string line = "data: " + err_j.dump() + "\n\ndata: [DONE]\n\n";
                sink.write(line.data(), line.size());
                sink.done();
                return true;
              }
            });
      }
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"error", {{"message", ex.what()}}}}).dump(), "application/json");
    }
  });

  // ── Anthropic Messages API (/v1/messages) ─────────────────────────────────────────────────────
  svr.Post("/v1/messages", [&](const httplib::Request& req, httplib::Response& res) {
    try {
      const auto body = json::parse(req.body);
      const int max_tokens = body.value("max_tokens", 1024);
      const std::uint64_t req_id = ++st.req_counter;
      std::vector<lechaton::text::ChatMessage> msgs;
      if (body.contains("system") && body["system"].is_string()) {
        msgs.push_back({"system", body["system"].get<std::string>(), "", "", "", {}});
      }
      const auto body_msgs = parse_openai_messages(body.at("messages"));
      msgs.insert(msgs.end(), body_msgs.begin(), body_msgs.end());

      lechaton::kernels::SamplingParams sp;
      sp.temperature = body.value("temperature", 1.0f);
      sp.top_p = body.value("top_p", 1.0f);
      sp.min_p = 0.005f;
      sp.seed = static_cast<std::uint64_t>(std::time(nullptr));
      if (body.contains("max_think_tokens") && body["max_think_tokens"].is_number_integer()) {
        sp.max_think_tokens = body["max_think_tokens"].get<int>();
      }

      decision_api::AutoThinkConfig at_defaults_snap;
      {
        std::lock_guard<std::mutex> lk(st.auto_think_mu);
        at_defaults_snap = st.default_auto_think;
      }
      decision_api::AutoThinkConfig at_cfg;
      const bool use_auto_think =
          decision_api::resolve_auto_think_request(body, at_defaults_snap, at_cfg);

      lechaton::text::ChatFormatOptions fopts;
      fopts.reasoning_effort = "high";

      std::lock_guard<std::mutex> lk(st.mu);
      if (st.auto_load) st.ensure_loaded();
      if (!st.runtime) {
        res.status = 503;
        res.set_content(json({{"type", "error"}, {"error", {{"message", "model unloaded"}}}}).dump(),
                        "application/json");
        return;
      }
      auto prompt_ids = lechaton::text::format_mistral_v15_chat(*st.tokenizer, msgs, fopts);
      sp.think_open_id = st.tokenizer->think_start_id();
      sp.think_close_id = st.tokenizer->think_end_id();
      decision_api::AutoThinkDecision at_dec;
      bool has_at_dec = false;
      if (use_auto_think) {
        at_dec = run_auto_think_locked(req_id, prompt_ids, sp, at_cfg);
        has_at_dec = true;
        attach_auto_think_headers(res, at_dec);
      }
      const int live_id = st.live_hub.begin_run(
          "/v1/messages", st.model_name, preview_from_messages(msgs), static_cast<int>(prompt_ids.size()));

      lechaton::text::MistralStreamParser parser(*st.tokenizer);
      parser.set_thinking(sp.start_in_thinking);
      lechaton::GenerateStats gstats;
      int gen_toks = 0;
      auto t_first = std::chrono::steady_clock::now();
      auto gen_ids = st.runtime->generate(
          prompt_ids, max_tokens, sp, st.tokenizer->eos_id(),
          [&](std::int32_t tid) {
            if (gen_toks == 0) t_first = std::chrono::steady_clock::now();
            ++gen_toks;
            const auto d = parser.push_token(tid);
            const double sec = std::max(1e-4, std::chrono::duration<double>(
                                                  std::chrono::steady_clock::now() - t_first).count());
            if (!d.reasoning_delta.empty() || !d.content_delta.empty()) {
              st.live_hub.append_delta(live_id, d.reasoning_delta, d.content_delta, gen_toks, gen_toks / sec);
            }
            return !g_shutting_down.load(std::memory_order_acquire);
          },
          &gstats,
          [&](int done, int total) { st.live_hub.update_prefill(live_id, done, total); });

      st.record_last_run(prompt_ids, gen_ids, preview_from_messages(msgs), sp.start_in_thinking, sp, max_tokens);

      const double pf_tps = gstats.prefill_ms > 0 ? (gstats.prompt_tokens * 1000.0 / gstats.prefill_ms) : 0.0;
      const double dc_tps = gstats.decode_ms > 0 ? (gstats.generated_tokens * 1000.0 / gstats.decode_ms) : 0.0;
      st.live_hub.finish_run(live_id, "done", "end_turn", gstats.generated_tokens, pf_tps, dc_tps);

      json content = json::array();
      if (!parser.full_reasoning().empty()) {
        content.push_back({{"type", "thinking"}, {"thinking", parser.full_reasoning()}});
      }
      content.push_back({{"type", "text"}, {"text", parser.full_content()}});
      json out = {
          {"id", "msg_lechaton"},
          {"type", "message"},
          {"role", "assistant"},
          {"model", st.model_name},
          {"content", content},
          {"stop_reason", "end_turn"},
          {"usage", {{"input_tokens", gstats.prompt_tokens}, {"output_tokens", gstats.generated_tokens}}},
      };
      if (has_at_dec) out["auto_think"] = decision_api::auto_think_to_json(at_dec);
      res.set_content(out.dump(-1, ' ', false, json::error_handler_t::replace), "application/json");
    } catch (const std::exception& ex) {
      res.status = 400;
      res.set_content(json({{"type", "error"}, {"error", {{"message", ex.what()}}}}).dump(),
                      "application/json");
    }
  });

  std::cout << "[lechaton-serve] Listening on http://" << host << ":" << port
            << " (" << (start_unloaded ? "0 B VRAM standby" : "model loaded") << ")"
            << " | auto-think=" << (st.default_auto_think.enabled ? "on" : "off")
            << " | tap=" << (st.ropts.tap_socket.empty() ? "off" : st.ropts.tap_socket) << "\n"
            << std::flush;
  svr.listen(host, port);
  st.live_hub.wake_all();
  return 0;
}
