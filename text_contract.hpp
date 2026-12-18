#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/text.hpp>

#include <optional>
#include <string_view>

namespace gufo::models::nemochonk {

inline constexpr std::string_view kToolDialectId = "nemochonk";

// Internal UTF-8 PUA wire marker mapped strictly from the atomic `[TOOL_CALLS]`
// control token ID in DecodeToken / ConstraintVocabulary. Contains '<' as
// required by Gufo's host streaming tool parser, while U+E000 / U+E001 prevent
// any prose, Markdown, or source-code mention of `<|tool_call|>` from tripping
// tool-call grammar or holding back ordinary '<' characters during streaming.
inline constexpr std::string_view kWireToolCallOpen = "\xee\x80\x80<\xee\x80\x81";

[[nodiscard]] const sampling::JsonConstraint::ToolSyntax& ToolGrammarSyntax();
[[nodiscard]] ext::ToolDialect ToolDialect();
[[nodiscard]] sampling::TextSamplingDefaults SamplingDefaults();
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
ProbeSamplingDefaults(const core::GgufReader& reader);

}  // namespace gufo::models::nemochonk
