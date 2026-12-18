#pragma once

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/text.hpp>

#include <optional>
#include <string_view>

namespace gufo::models::nemochonk {

inline constexpr std::string_view kToolDialectId = "nemochonk";

[[nodiscard]] const sampling::JsonConstraint::ToolSyntax& ToolGrammarSyntax();
[[nodiscard]] ext::ToolDialect ToolDialect();
[[nodiscard]] sampling::TextSamplingDefaults SamplingDefaults();
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
ProbeSamplingDefaults(const core::GgufReader& reader);

}  // namespace gufo::models::nemochonk
