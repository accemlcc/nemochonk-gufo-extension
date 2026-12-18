#include <cassert>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "chat_template.hpp"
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
  std::vector<gufo::ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  const std::string text =
      "Let me check.<|tool_call|>get_weather[ARGS]{\"city\":\"Berlin\",\"unit\":\"C\"}"
      "<|tool_call|>clock[ARGS]{}";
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
  ScanNemoChonkToolCalls("<|tool_call|>search[ARGS]{\"q\":\"hel",
                         dialect.markers, &calls, &spans, true);
  assert(calls.size() == 1);
  assert(!calls[0].complete);
  CheckEq(calls[0].name, "search", "tc_partial_name");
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
}

}  // namespace

int main() {
  TestBasicChat();
  TestReasoningOffAndEffort();
  TestToolsAndMultiTurn();
  TestToolCallScanner();
  TestTekkenNum3();
  std::printf("PASS: nemochonk_chat_template_test\n");
  return 0;
}
