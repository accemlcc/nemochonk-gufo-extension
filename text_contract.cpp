#include "text_contract.hpp"

#include <string>

#include "chat_template.hpp"
#include "tool_calls.hpp"

namespace gufo::models::nemochonk {

// Gufo's host streaming tool parser requires every dialect marker to contain '<'.
// NemoChonkTextRunner maps the atomic `[TOOL_CALLS]` control token ID to
// `<|tool_call|>` in DecodeToken / ConstraintVocabulary so both streaming
// extraction and grammar constraints work natively against unmodified Gufo.
inline constexpr std::string_view kWireToolCallOpen = "<|tool_call|>";

const sampling::JsonConstraint::ToolSyntax& ToolGrammarSyntax() {
  using T = NemoChonkTokens;
  static const sampling::JsonConstraint::ToolSyntax syntax{
      .open = std::string(kWireToolCallOpen),
      .name_prefix = "",
      .name_suffix = std::string(T::kToolArgs),
      .repeat_prefix = "",
      .repeat_suffix = "",
      .close = "\n",
      .call_separator = std::string(kWireToolCallOpen),
      .block_close = "\n",
      .name_delimiters = "[\r\n",
      .values = {},
      .tagged = std::nullopt,
      .reasoning_header = true,
  };
  return syntax;
}

ext::ToolDialect ToolDialect() {
  return {
      .markers = {kWireToolCallOpen},
      .reasoning_markers = {kWireToolCallOpen},
      .closers = {"\n"},
      .scan_tool_calls = &ScanNemoChonkToolCalls,
      .id = std::string(kToolDialectId),
      .syntax = ToolGrammarSyntax(),
  };
}

sampling::TextSamplingDefaults SamplingDefaults() {
  // Official mistralai/NemoChonk-Nano-95B-A7B-Preview HuggingFace card defaults.
  sampling::TextSamplingValues values;
  values.temperature = 1.0F;
  values.top_p = 1.0F;
  values.min_p = 0.005F;
  return {values, values, values};
}

std::optional<sampling::TextSamplingDefaults> ProbeSamplingDefaults(
    const core::GgufReader&) {
  return SamplingDefaults();
}

}  // namespace gufo::models::nemochonk
