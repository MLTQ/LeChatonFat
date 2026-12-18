#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "lechaton/config.h"
#include "model/budget.h"
#include "text/chat_template.h"
#include "text/tokenizer.h"

#define CHECK(cond)                                                                      \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " #cond "\n"; \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

namespace {

void test_nano_config() {
  const auto c = lechaton::ModelConfig::nemo_chonk_nano_default();
  CHECK(c.dim == 3072);
  CHECK(c.n_sublayers == 72);
  CHECK(c.blocks.size() == 40);
  CHECK(c.num_gdp_layers == 32);
  CHECK(c.num_dsa_layers == 8);
  CHECK(c.num_moe_layers == 28);
  CHECK(c.num_dense_ffn_layers == 4);
  CHECK(c.moe.num_experts == 512);
  CHECK(c.moe.num_experts_per_tok == 10);
  CHECK(c.moe.expert_latent_dim == 768);
  CHECK(c.moe.expert_hidden_dim == 4096);
  CHECK(c.moe.expert_mxfp4_bytes() == 3342336ULL);
  CHECK(c.gdp.conv_dim() == 3072 + 9216 + 4608);
  CHECK(c.gdp.num_householder == 3);
  CHECK(c.wide_residual.num_residuals == 3);

  // Verify exact block-to-sublayer mappings for key layers
  CHECK(c.blocks[0].mixer == lechaton::MixerType::GDP && c.blocks[0].mixer_sublayer == 0);
  CHECK(c.blocks[0].ffn == lechaton::FfnType::Dense && c.blocks[0].ffn_sublayer == 1);
  CHECK(c.blocks[2].mixer == lechaton::MixerType::GDP && c.blocks[2].ffn == lechaton::FfnType::None);
  CHECK(c.blocks[3].mixer == lechaton::MixerType::SparseMQA && c.blocks[3].mixer_sublayer == 5);
  CHECK(c.blocks[3].ffn == lechaton::FfnType::MoE && c.blocks[3].ffn_sublayer == 5);
  CHECK(c.blocks[3].has_indexer && c.blocks[3].use_sparse);
  std::cout << "[PASS] test_nano_config\n";
}

void test_tekken_splitter_and_bpe() {
  // Verify right-aligned 3-digit number splitting (signature Tekken v15 rule!)
  auto parts = lechaton::text::TekkenTokenizer::split_tekken_v15("1234567");
  CHECK(parts.size() == 3);
  CHECK(parts[0] == "1" && parts[1] == "234" && parts[2] == "567");

  auto p2 = lechaton::text::TekkenTokenizer::split_tekken_v15("Hello, world! 42");
  CHECK(!p2.empty());
  std::string joined;
  for (auto sv : p2) joined.append(sv);
  CHECK(joined == "Hello, world! 42");

  // Build a minimal valid Tekken v15 JSON with 40 special tokens + 256 raw bytes + merged tokens
  std::string j = R"({
    "config": { "num_vocab_tokens": 300, "default_vocab_size": 300, "default_num_special_tokens": 40, "version": "v15" },
    "special_tokens": [
      {"rank": 0, "token_str": "<unk>", "is_control": true},
      {"rank": 1, "token_str": "<s>", "is_control": true},
      {"rank": 2, "token_str": "</s>", "is_control": true},
      {"rank": 3, "token_str": "[INST]", "is_control": true},
      {"rank": 4, "token_str": "[/INST]", "is_control": true},
      {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": true},
      {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": true},
      {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": true},
      {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": true},
      {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": true},
      {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": true},
      {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": true},
      {"rank": 32, "token_str": "[ARGS]", "is_control": true},
      {"rank": 34, "token_str": "[THINK]", "is_control": false},
      {"rank": 35, "token_str": "[/THINK]", "is_control": false},
      {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": true},
      {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": true}
    ],
    "vocab": [
  )";
  // Add all 256 byte tokens (base64 of single byte)
  static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  for (int b = 0; b < 256; ++b) {
    char buf[5];
    buf[0] = kB64[(b >> 2) & 0x3F];
    buf[1] = kB64[(b & 0x3) << 4];
    buf[2] = '=';
    buf[3] = '=';
    buf[4] = '\0';
    j += "{\"rank\":" + std::to_string(b) + ",\"token_bytes\":\"" + std::string(buf) + "\"}";
    if (b < 255) j += ",";
  }
  // Add merged token rank 256 = "he" ("aGU="), rank 257 = "ll" ("bGw="), rank 258 = "hello" ("aGVsbG8=")
  j += R"raw(,{"rank":256,"token_bytes":"aGU="},{"rank":257,"token_bytes":"bGw="},{"rank":258,"token_bytes":"aGVsbG8="}]})raw";

  auto tok = lechaton::text::TekkenTokenizer::from_json_string(j);
  auto ids = tok.encode("hello", true, true);
  CHECK(ids.size() == 3);
  CHECK(ids[0] == 1);          // <s>
  CHECK(ids[1] == 40 + 258);   // "hello" = num_special + rank
  CHECK(ids[2] == 2);          // </s>
  CHECK(tok.decode(ids, /*skip_special_tokens=*/true) == "hello");

  // Verify Mistral v15 Chat Formatting & Stream Parser
  std::vector<lechaton::text::ChatMessage> msgs = {
      {"system", "Be concise.", "", "", "", {}},
      {"user", "Weather in Paris?", "", "", "", {}},
  };
  lechaton::text::ChatFormatOptions fopts;
  fopts.reasoning_effort = "high";
  fopts.tools_json = R"([{"type":"function","function":{"name":"get_weather"}}])";
  const auto prompt_ids = lechaton::text::format_mistral_v15_chat(tok, msgs, fopts);
  const std::string rendered = tok.decode(prompt_ids, /*skip_special_tokens=*/false);
  CHECK(rendered.find("<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]") == 0);
  CHECK(rendered.find("[AVAILABLE_TOOLS]") != std::string::npos);
  CHECK(rendered.find("[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]") != std::string::npos);
  CHECK(rendered.find("[INST]Weather in Paris?[/INST]") != std::string::npos);

  // Verify streaming parser handles [THINK]...[/THINK] + text + [TOOL_CALLS]fn[ARGS]{...}
  const auto gen_ids = tok.encode(
      "[THINK]Checking Paris[/THINK]Sure![TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>",
      false, false, true);
  lechaton::text::MistralStreamParser parser(tok);
  for (auto id : gen_ids) parser.push_token(id);
  const auto tcs = parser.flush_pending_tool_calls();
  CHECK(parser.full_reasoning() == "Checking Paris");
  CHECK(parser.full_content() == "Sure!");
  CHECK(tcs.size() == 1);
  CHECK(tcs[0].name == "get_weather");
  CHECK(tcs[0].arguments_json == "{\"city\":\"Paris\"}");
  std::cout << "[PASS] test_tekken_splitter_and_bpe & mistral_v15_chat\n";
}

void test_real_metadata_if_available() {
  const char* meta_dir = std::getenv("LECHATON_META_DIR");
  if (!meta_dir || !*meta_dir) return;
  auto m = lechaton::load_checkpoint_manifest(meta_dir);
  CHECK(m.config.dim == 3072);
  CHECK(m.config.blocks.size() == 40);
  CHECK(m.config.num_gdp_layers == 32);
  CHECK(m.config.num_dsa_layers == 8);
  CHECK(m.config.num_moe_layers == 28);
  CHECK(m.config.num_dense_ffn_layers == 4);

  auto tok = lechaton::text::TekkenTokenizer::load_from_dir(meta_dir);
  CHECK(tok.vocab_size() == 262144);
  CHECK(tok.num_special_tokens() == 1000);
  CHECK(tok.version() == "v15");
  CHECK(tok.think_start_id() == 34);
  CHECK(tok.think_end_id() == 35);
  CHECK(tok.model_settings_start_id() == 36);
  CHECK(tok.model_settings_end_id() == 37);

  const std::string sample =
      "Bonjour! How many primes are below 1000000? Let's test UTF-8: café, 日本語, λx.x².";
  const auto ids = tok.encode(sample, true, true);
  CHECK(ids.front() == 1 && ids.back() == 2);
  CHECK(ids.size() < sample.size());  // BPE actually compressed the text!
  const std::string dec = tok.decode(ids, /*skip_special_tokens=*/true);
  CHECK(dec == sample);

  // Exact bit-for-bit token-ID parity against official tiktoken + tekken.json v15 regex
  struct ParityCase {
    std::string text;
    std::vector<std::int32_t> expected;
  };
  const std::vector<ParityCase> cases = {
      {"Hello, NemoChonk-Nano-95B! 1234567890 -> 42.5% café 日本語\n\n    def foo(x):\n        return x**2",
       {21424, 1044, 1489, 10255, 2914, 38551, 12667, 2920, 1045, 2882, 1066, 1033, 1032, 1049,
        16557, 28299, 22756, 5130, 1032, 4100, 1046, 1053, 1037, 37862, 72127, 54456, 1266, 1284,
        2348, 54714, 3978, 3620, 1358, 1919, 1875, 1468, 1050}},
      {"1 12 123 1234 12345 123456 1234567",
       {1049, 1032, 1690, 1032, 9768, 1032, 1049, 16557, 1032, 1690, 20500, 1032, 9768, 17635,
        1032, 1049, 16557, 28299}},
      {"I'm, you're, we've, they'll, it's, don't, O'Connor, 'single'",
       {1073, 6466, 1044, 2072, 9730, 1044, 1793, 11117, 1044, 3374, 9420, 1044, 1732, 2083, 1044,
        3078, 3218, 1044, 1594, 1039, 217656, 1044, 1558, 48263, 1039}},
      {"   multiple   spaces\t\tand\r\nnewlines\n\n  trailing   ",
       {1256, 10225, 1256, 32052, 1009, 1009, 1445, 1013, 1010, 3460, 18938, 1266, 1032, 103715,
        1284}},
      {"🚀🔥 emoji + C++20 `std::vector<int>` && != == >= <=",
       {9895, 1154, 1128, 105736, 1165, 119172, 1677, 1366, 1633, 1806, 2250, 7182, 2234, 10364,
        13850, 34919, 3996, 4099, 2576, 8936, 9076}},
      {"Bonjour l'été! ¿Cómo estás? Привет мир! مرحبا",
       {78892, 1306, 103877, 1033, 9942, 49700, 74758, 1063, 161244, 1891, 41964, 1033, 43901,
        19734}},
  };
  for (std::size_t ci = 0; ci < cases.size(); ++ci) {
    const auto got = tok.encode(cases[ci].text, false, false, false);
    if (got != cases[ci].expected) {
      std::cerr << "Tekken parity mismatch on case " << ci << "!\n  got (" << got.size() << "):";
      for (auto id : got) std::cerr << " " << id;
      std::cerr << "\n  exp (" << cases[ci].expected.size() << "):";
      for (auto id : cases[ci].expected) std::cerr << " " << id;
      std::cerr << "\n";
      std::exit(1);
    }
    CHECK(tok.decode(got, false) == cases[ci].text);
  }
  std::cout << "[PASS] Real NemoChonk params.json + 262K tekken.json tiktoken-exact parity (6/6 vectors)\n";
}

}  // namespace

int main() {
  test_nano_config();
  test_tekken_splitter_and_bpe();
  test_real_metadata_if_available();
  return 0;
}
