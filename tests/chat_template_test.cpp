#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "chat_template.hpp"
#include "runtime/mtp_cost.hpp"
#include "runtime/attention_options.hpp"
#include "runtime/tokenizer.hpp"
#include "text_contract.hpp"
#include "tool_calls.hpp"

using namespace gufo::models::nemochonk;

namespace {

void CheckEq(std::string_view actual, std::string_view expected,
             const char* name) {
  if (actual != expected) {
    std::cerr << "FAIL [" << name << "]\n  expected: [" << expected
              << "]\n  actual:   [" << actual << "]\n";
    std::exit(1);
  }
}

void CheckVecEq(const std::vector<std::string_view>& actual,
                const std::vector<std::string_view>& expected,
                const char* name) {
  if (actual != expected) {
    std::cerr << "FAIL [" << name << "]\n  expected:";
    for (auto s : expected) std::cerr << " [" << s << "]";
    std::cerr << "\n  actual:  ";
    for (auto s : actual) std::cerr << " [" << s << "]";
    std::cerr << "\n";
    std::exit(1);
  }
}

void TestBasicChat() {
  gufo::ext::ChatRequest req;
  req.messages.emplace_back(gufo::ext::ChatRole::kSystem, "You are concise.");
  req.messages.emplace_back(gufo::ext::ChatRole::kUser, "Hello");
  const auto rendered = RenderChatPrompt(req);
  CheckEq(rendered.prompt,
          "<s>[SYSTEM_PROMPT]You are concise.[/SYSTEM_PROMPT]"
          "[MODEL_SETTINGS]{\"reasoning_effort\":\"high\"}[/MODEL_SETTINGS]"
          "[INST]Hello[/INST]",
          "basic_chat");
  assert(rendered.initial_output_state == gufo::ext::InitialOutputState::kAuto);
}

void TestReasoningOffAndEffort() {
  gufo::ext::ChatRequest req;
  req.messages.emplace_back(gufo::ext::ChatRole::kUser, "2+2?");
  req.reasoning.enabled = false;
  const auto off = RenderChatPrompt(req);
  CheckEq(off.prompt,
          "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"low\"}[/MODEL_SETTINGS]"
          "[INST]2+2?[/INST][THINK][/THINK]",
          "think_off");
  assert(off.initial_output_state ==
         gufo::ext::InitialOutputState::kTextAfterThought);

  req.reasoning.enabled = true;
  req.reasoning.effort = gufo::ReasoningEffort::kMax;
  const auto max_r = RenderChatPrompt(req);
  CheckEq(max_r.prompt,
          "<s>[MODEL_SETTINGS]{\"reasoning_effort\":\"max\"}[/MODEL_SETTINGS]"
          "[INST]2+2?[/INST]",
          "effort_max");
}

void TestToolsAndMultiTurn() {
  gufo::ext::ChatRequest req;
  gufo::ext::ChatTool tool;
  tool.name = "get_weather";
  tool.description = "Get weather";
  tool.parameters_json = R"({"type":"object","properties":{"city":{"type":"string"}}})";
  req.tools.push_back(tool);

  req.messages.emplace_back(gufo::ext::ChatRole::kUser, "Weather in Berlin?");
  gufo::ext::ChatMessage asst(gufo::ext::ChatRole::kAssistant, "", "",
                              "Need weather.");
  gufo::ext::ChatMessage::ToolCall tc;
  tc.id = "call_1";
  tc.name = "get_weather";
  tc.arguments.push_back({"city", "Berlin", true});
  asst.tool_calls.push_back(tc);
  req.messages.push_back(asst);

  gufo::ext::ChatMessage tr(gufo::ext::ChatRole::kTool, R"({"temp":18})");
  tr.tool_call_id = "call_1";
  req.messages.push_back(tr);

  const auto rendered = RenderChatPrompt(req);
  assert(rendered.prompt.find("[AVAILABLE_TOOLS][") != std::string::npos);
  assert(rendered.prompt.find("[THINK]Need weather.[/THINK]"
                              "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Berlin\"}</s>"
                              "[TOOL_RESULTS]{\"temp\":18}[/TOOL_RESULTS]") !=
         std::string::npos);
}

void TestToolCallScanner() {
  const auto dialect = ToolDialect();
  const std::string m(kWireToolCallOpen);
  std::vector<gufo::ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  const std::string text =
      "Let me check." + m + "get_weather[ARGS]{\"city\":\"Berlin\",\"unit\":\"C\"}" +
      m + "clock[ARGS]{}";
  ScanNemoChonkToolCalls(text, dialect.markers, &calls, &spans, false);
  assert(calls.size() == 2);
  assert(calls[0].valid && calls[0].complete);
  CheckEq(calls[0].name, "get_weather", "tc0_name");
  assert(calls[0].arguments.size() == 2);
  assert(calls[1].valid && calls[1].complete);
  CheckEq(calls[1].name, "clock", "tc1_name");
  assert(calls[1].arguments.empty());
  assert(spans.size() == 2);

  // Partial streaming call
  calls.clear();
  spans.clear();
  ScanNemoChonkToolCalls(m + "search[ARGS]{\"q\":\"hel",
                         dialect.markers, &calls, &spans, true);
  assert(calls.size() == 1);
  assert(!calls[0].complete);
  CheckEq(calls[0].name, "search", "tc_partial_name");

  // Malformed call without [ARGS] before a valid call must NOT swallow the valid call!
  calls.clear();
  spans.clear();
  ScanNemoChonkToolCalls(m + "broken" + m + "good[ARGS]{\"x\":1}",
                         dialect.markers, &calls, &spans, false);
  assert(calls.size() == 1);
  assert(calls[0].valid && calls[0].complete);
  CheckEq(calls[0].name, "good", "tc_recover_after_broken");
  assert(calls[0].arguments.size() == 1);
  CheckEq(calls[0].arguments[0].value, "1", "tc_recover_arg");

  // Literal prose mentioning <|tool_call|> or [TOOL_CALLS] must NOT match dialect markers!
  calls.clear();
  spans.clear();
  ScanNemoChonkToolCalls(
      "Example: <|tool_call|>bash[ARGS]{\"command\":\"x\"} and [TOOL_CALLS]foo[ARGS]{}",
      dialect.markers, &calls, &spans, false);
  assert(calls.empty());
}

void TestStructuredOutput() {
  using Role = gufo::ext::ChatRole;
  gufo::ext::ChatRequest req;
  req.messages.emplace_back(Role::kSystem, "");
  req.messages.front().framing_suffix = "Return JSON.";
  req.messages.emplace_back(Role::kUser, "List cities.");
  req.response_format_json =
      R"({"type":"json_schema","json_schema":{"schema":{"type":"object"}}})";
  const auto rendered = RenderChatPrompt(req);
  CheckEq(rendered.prompt,
          R"(<s>[SYSTEM_PROMPT]Return JSON.[/SYSTEM_PROMPT])"
          R"([MODEL_SETTINGS]{"json_schema":{"type":"object"},"reasoning_effort":"high"}[/MODEL_SETTINGS])"
          "[INST]List cities.[/INST]", "suffix_only");
  req.messages.front().role = Role::kDeveloper;
  req.messages.front().content = "Rules";
  req.messages.front().framing_suffix = "\n\nReturn JSON.";
  req.messages.back().framing_suffix = " In German.";
  const auto with_content = RenderChatPrompt(req);
  assert(with_content.prompt.starts_with(
      "<s>[SYSTEM_PROMPT]Rules\n\nReturn JSON.[/SYSTEM_PROMPT]"));
  assert(with_content.prompt.ends_with("[INST]List cities. In German.[/INST]"));
}

void TestToolSchemaAndArgumentReplay() {
  gufo::ext::ChatRequest req;
  auto& tool = req.tools.emplace_back();
  tool.name = "lookup";
  tool.parameters_json = R"({"type":"object"})";
  tool.definition_json =
      R"({"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object"}}})";
  req.messages.emplace_back(gufo::ext::ChatRole::kUser, "Find it");
  const auto rendered = RenderChatPrompt(req);
  assert(rendered.prompt.starts_with(
      R"(<s>[AVAILABLE_TOOLS][{"type":"function","function":{"name":"lookup","description":"","parameters":{"type":"object"}}}][/AVAILABLE_TOOLS])"));
  assert(tool.definition_json.find("strict") != std::string::npos);

  std::vector<gufo::ext::ScannedToolCall> calls;
  const auto dialect = ToolDialect();
  ScanNemoChonkToolCalls(
      std::string(kWireToolCallOpen) +
          R"(lookup[ARGS]{"id":9007199254740993,"nested":{"s":"}"}})",
      dialect.markers, &calls, nullptr, false);
  assert(calls.size() == 1 && calls.front().valid);
  auto& msg = req.messages.emplace_back(gufo::ext::ChatRole::kAssistant, "");
  auto& call = msg.tool_calls.emplace_back();
  call.name = "lookup";
  for (const auto& arg : calls.front().arguments)
    call.arguments.push_back({arg.name, arg.value, arg.is_string});
  assert(RenderChatPrompt(req).prompt.ends_with(
      R"([TOOL_CALLS]lookup[ARGS]{"id":9007199254740993,"nested":{"s":"}"}}</s>)"));
}

void TestCacheBoundaries() {
  using Role = gufo::ext::ChatRole;
  gufo::ext::ChatRequest req;
  req.messages.emplace_back(Role::kUser, "First");
  assert(RenderChatPrompt(req).cache_prefix_bytes == 0);
  req.reasoning.enabled = false;
  auto off = RenderChatPrompt(req);
  CheckEq(off.prompt.substr(off.cache_prefix_bytes), "[THINK][/THINK]",
          "generation_framing");
  req.messages.emplace_back(Role::kAssistant, "Answer");
  req.messages.emplace_back(Role::kUser, "Another");
  const auto turn = RenderChatPrompt(req);
  assert(turn.cache_prefix_bytes > turn.shared_prefix_bytes);
  CheckEq(turn.prompt.substr(turn.cache_prefix_bytes),
          "[INST]Another[/INST][THINK][/THINK]", "replaceable_question");
  req.reasoning.enabled = true;
  req.messages.back().images.emplace_back();
  assert(RenderChatPrompt(req).cache_prefix_bytes == 0);
  req.messages.back().images.clear();
  req.messages.emplace_back(Role::kUser, "Grouped");
  assert(RenderChatPrompt(req).cache_prefix_bytes == 0);
}

// Optional CPU-only integration test using the real tokenizer, no GPU weights.
void TestGgufTokenizer(const char* path) {
  gufo::core::GgufOpenOptions opts{};
  opts.allow_unsized_tensors = true;
  std::string error;
  auto reader = gufo::core::GgufReader::OpenFile(path, &error, opts);
  if (!reader) throw std::runtime_error(error);
  auto tokenizer = Tokenizer::Load(*reader, &error);
  if (!tokenizer) throw std::runtime_error(error);
  using Role = gufo::ext::ChatRole;
  gufo::ext::ChatRequest req;
  req.messages.emplace_back(Role::kSystem, "Grüezi");
  req.messages.front().framing_suffix = "\n\nMention [IMG].";
  auto& tool = req.tools.emplace_back();
  tool.name = "lookup";
  tool.description = "Literal [TOOL_CALLS]";
  req.messages.emplace_back(Role::kUser, "First");
  auto& assistant = req.messages.emplace_back(Role::kAssistant, "");
  auto& call = assistant.tool_calls.emplace_back();
  call.name = tool.name;
  call.id = "call_1";
  auto& data = req.messages.emplace_back(Role::kTool, "Data [INST]");
  data.tool_call_id = "call_1";
  for (int i = 0; i < 10000; ++i)
    data.content += " The quick brown fox jumps over the lazy dog.";

  req.messages.emplace_back(Role::kUser, "Next");
  const auto r = RenderChatPrompt(req);
  gufo::ext::TextPreparedPrompt p;
  AppendPromptSegment(r, *tokenizer, 0, r.prompt.size(), p);
  const auto encode = [&](std::size_t end) {
    return tokenizer->EncodeWithSpecials(
        std::string_view(r.prompt).substr(0, end), r.literal_spans);
  };
  const auto full = encode(r.prompt.size());
  assert(std::ranges::equal(p.tokens, full));
  assert(p.shared_prefix_tokens == encode(r.shared_prefix_bytes).size());
  assert(p.cache_prefix_tokens == encode(r.cache_prefix_bytes).size());
  assert(p.cache_prefix_tokens > p.shared_prefix_tokens);
  std::printf("Token counts: prompt=%zu shared=%zu stable=%zu\n",
              p.tokens.size(), p.shared_prefix_tokens, p.cache_prefix_tokens);
  assert(std::ranges::count(full, tokenizer->Find("[IMG]")) == 0);
  // Only the assistant call is a control token, even with the same text
  // in the tool description.
  assert(std::ranges::count(full, tokenizer->Find("[TOOL_CALLS]")) == 1);
  assert(std::ranges::count(full, tokenizer->Find("[INST]")) == 2);
  req.messages.back().content = "Changed";
  auto changed = RenderChatPrompt(req);
  gufo::ext::TextPreparedPrompt next;
  AppendPromptSegment(changed, *tokenizer, 0, changed.prompt.size(), next);
  assert(next.cache_prefix_tokens == p.cache_prefix_tokens);
  assert(std::equal(p.tokens.begin(), p.tokens.begin() + p.cache_prefix_tokens,
                    next.tokens.begin()));

  // Simulate the runner's expanded vision rows before the stable boundary.
  req.messages[1].images.emplace_back().offset = 2;
  const auto image = RenderChatPrompt(req);
  gufo::ext::TextPreparedPrompt vision;
  const auto at = image.images.front().prompt_offset;
  AppendPromptSegment(image, *tokenizer, 0, at, vision);
  vision.tokens.insert(vision.tokens.end(), 5, tokenizer->Find("[IMG]"));
  vision.tokens.push_back(tokenizer->Find("[IMG_END]"));
  AppendPromptSegment(image, *tokenizer, at + NemoChonkTokens::kImg.size(),
                      image.prompt.size(), vision);
  assert(vision.shared_prefix_tokens == p.shared_prefix_tokens);
  const auto before = tokenizer->EncodeWithSpecials(
      image.prompt.substr(0, image.cache_prefix_bytes), image.literal_spans);
  assert(vision.cache_prefix_tokens == before.size() + 5);
  std::puts("PASS: NemoChonk GGUF token and checkpoint parity");

  // Performance + exact naive O(L^2) BPE parity tests for long runs.
  const auto tokens_arr = reader->GetMetadataStringArray("tokenizer.ggml.tokens");
  const auto merges_arr = reader->GetMetadataStringArray("tokenizer.ggml.merges");
  std::unordered_map<std::string, std::int32_t> tok_id;
  tok_id.reserve(tokens_arr.size());
  for (std::size_t i = 0; i < tokens_arr.size(); ++i)
    tok_id.emplace(std::string(tokens_arr[i]), static_cast<std::int32_t>(i));
  std::unordered_map<std::string, std::int32_t> merge_rank;
  merge_rank.reserve(merges_arr.size());
  for (std::size_t i = 0; i < merges_arr.size(); ++i)
    merge_rank.emplace(std::string(merges_arr[i]), static_cast<std::int32_t>(i));

  auto gpt_printable = [](std::uint32_t b) {
    return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
           (b >= 174 && b <= 255);
  };
  std::array<std::uint32_t, 256> b2cp{};
  {
    std::uint32_t next_cp = 0;
    for (std::uint32_t x = 0; x < 256; ++x)
      b2cp[x] = gpt_printable(x) ? x : (256u + next_cp++);
  }
  auto utf8_put = [](std::string* out, std::uint32_t cp) {
    if (cp <= 0x7f) {
      out->push_back(static_cast<char>(cp));
    } else if (cp <= 0x7ff) {
      out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
      out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
      out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
      out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
  };
  auto naive_encode = [&](std::string_view text) {
    std::vector<std::int32_t> out;
    for (const std::string_view piece : SplitTekkenNum3(text)) {
      std::vector<std::string> sym;
      sym.reserve(piece.size());
      for (const char c : piece) {
        std::string s;
        utf8_put(&s, b2cp[static_cast<std::uint8_t>(c)]);
        sym.push_back(std::move(s));
      }
      std::string key;
      while (sym.size() >= 2) {
        int best = -1;
        std::int32_t best_rank = INT32_MAX;
        for (std::size_t i = 0; i + 1 < sym.size(); ++i) {
          key.assign(sym[i]).append(" ").append(sym[i + 1]);
          const auto it = merge_rank.find(key);
          if (it != merge_rank.end() && it->second < best_rank) {
            best_rank = it->second;
            best = static_cast<int>(i);
          }
        }
        if (best < 0) break;
        sym[static_cast<std::size_t>(best)] +=
            sym[static_cast<std::size_t>(best) + 1];
        sym.erase(sym.begin() + best + 1);
      }
      for (const auto& s : sym) {
        const auto it = tok_id.find(s);
        assert(it != tok_id.end());
        out.push_back(it->second);
      }
    }
    return out;
  };

  // Exact parity vs naive O(L^2) BPE reference merge.
  std::string mixed;
  while (mixed.size() < 512)
    mixed += "Grüezi! Hello_world_1234567890 — café/東京\n";
  mixed.resize(512);
  while (!mixed.empty() && (static_cast<unsigned char>(mixed.back()) & 0xc0) == 0x80)
    mixed.pop_back();
  if (!mixed.empty() && static_cast<unsigned char>(mixed.back()) >= 0xc0)
    mixed.pop_back();
  const std::vector<std::pair<const char*, std::string>> parity_cases = {
      {"a64", std::string(64, 'a')},
      {"a256", std::string(256, 'a')},
      {"a1024", std::string(1024, 'a')},
      {"mixed512", mixed},
      {"d1024", std::string(1024, '1')},
  };
  for (const auto& [name, s] : parity_cases) {
    const auto got = tokenizer->Encode(s);
    const auto exp = naive_encode(s);
    if (got != exp) {
      std::cerr << "FAIL [bpe_parity:" << name << "] got=" << got.size()
                << " exp=" << exp.size() << "\n";
      std::exit(1);
    }
    assert(tokenizer->Decode(got) == s);
  }
  std::puts("PASS: BPE heap vs naive O(L^2) parity");

  // 16 KiB single-run roundtrip and latency checks.
  for (const char ch : {'a', '1'}) {
    const std::string input(16384, ch);
    const auto t0 = std::chrono::steady_clock::now();
    const auto ids = tokenizer->Encode(input);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::printf("Encode 16KiB '%c': %zu tokens in %.2f ms\n", ch, ids.size(), ms);
    assert(tokenizer->Decode(ids) == input);
    assert(ms < 150.0);
  }
  std::puts("PASS: 16 KiB tokenizer latency and roundtrip");
}

void TestMtpCostPolicy() {
  using namespace gufo::models::nemochonk;
  const MtpCostParams cfg{0.20f, 0.065f, 1.3f};

  // Fail closed on NaN, negative, and > 1.
  for (float bad : {NAN, INFINITY, -0.1f, 1.05f}) {
    MtpCostState st{};
    assert(!MtpCostKeep(cfg, bad, &st));
    assert(!MtpCostMore(cfg, bad, st));
  }

  // Very low confidence (0.15): skip drafting at step 0.
  {
    MtpCostState st{};
    assert(!MtpCostKeep(cfg, 0.15f, &st));
  }

  // Medium confidence (0.65): accept 1 draft, stop before stepping again.
  {
    MtpCostState st{};
    assert(MtpCostKeep(cfg, 0.65f, &st));
    assert(!MtpCostMore(cfg, 0.65f, st));
  }

  // High confidence (0.98): keep a chain of 5-6 drafts.
  {
    MtpCostState st{};
    int kept = 0;
    for (int s = 0; s < 6; ++s) {
      if (!MtpCostKeep(cfg, 0.98f, &st)) break;
      ++kept;
      if (!MtpCostMore(cfg, 0.98f, st)) break;
    }
    assert(kept >= 5);
  }
  std::puts("PASS: MTP cost policy tests");
}

void TestTekkenNum3() {
  CheckVecEq(SplitTekkenNum3("1234567"), {"1", "234", "567"}, "num3_7digits");
  CheckVecEq(SplitTekkenNum3("12345"), {"12", "345"}, "num3_5digits");
  CheckVecEq(SplitTekkenNum3("123456"), {"123", "456"}, "num3_6digits");
  CheckVecEq(SplitTekkenNum3("Hello world! 42"),
             {"Hello", " world", "!", " ", "42"}, "basic_sentence");
  CheckVecEq(SplitTekkenNum3("HTMLParser ABCdef AbcDEF"),
             {"HTMLParser", " ABCdef", " Abc", "DEF"}, "camel_upper");
  CheckVecEq(SplitTekkenNum3("foo   \n\nbar"),
             {"foo", "   \n\n", "bar"}, "ws_newlines");

  for (const std::size_t n : {4096u, 8192u, 16384u}) {
    const std::string digits(n, '1');
    const auto t0 = std::chrono::steady_clock::now();
    const auto pieces = SplitTekkenNum3(digits);
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::printf("SplitTekkenNum3 %zu digits: %zu pieces in %.2f ms\n", n,
                pieces.size(), ms);
    const std::size_t expected_pieces = (n + 2) / 3;
    const std::size_t head_len = (n % 3 == 0) ? 3 : (n % 3);
    assert(pieces.size() == expected_pieces);
    assert(pieces.front().size() == head_len);
    for (std::size_t i = 1; i < pieces.size(); ++i)
      assert(pieces[i].size() == 3);
    assert(ms < 50.0);
  }
}

}  // namespace

int main() {
  const auto baseline = ParseAttention("baseline").value();
  assert(!baseline.parallel_topk && !baseline.tiled_scores && !baseline.paired_mqa);
  const auto all = ParseAttention("all").value();
  assert(all.parallel_topk && all.tiled_scores && all.paired_mqa);
  assert(ParseAttention("topk")->parallel_topk);
  assert(ParseAttention("tiled")->tiled_scores);
  assert(ParseAttention("paired")->paired_mqa);
  assert(!ParseAttention("typo"));
  TestBasicChat();
  TestReasoningOffAndEffort();
  TestToolsAndMultiTurn();
  TestToolCallScanner();
  TestStructuredOutput();
  TestToolSchemaAndArgumentReplay();
  TestCacheBoundaries();
  if (const auto* path = std::getenv("NEMOCHONK_TEST_GGUF"))
    TestGgufTokenizer(path);
  TestTekkenNum3();
  TestMtpCostPolicy();
  std::printf("PASS: nemochonk_chat_template_test\n");
  return 0;
}
