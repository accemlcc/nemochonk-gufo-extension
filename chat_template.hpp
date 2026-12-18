#pragma once

#include <gufo/ext/text.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "runtime/tokenizer.hpp"

namespace gufo::models::nemochonk {

struct NemoChonkTokens {
  static constexpr std::string_view kBos = "<s>";
  static constexpr std::string_view kEos = "</s>";
  static constexpr std::string_view kInstOpen = "[INST]";
  static constexpr std::string_view kInstClose = "[/INST]";
  static constexpr std::string_view kSystemOpen = "[SYSTEM_PROMPT]";
  static constexpr std::string_view kSystemClose = "[/SYSTEM_PROMPT]";
  static constexpr std::string_view kToolsOpen = "[AVAILABLE_TOOLS]";
  static constexpr std::string_view kToolsClose = "[/AVAILABLE_TOOLS]";
  static constexpr std::string_view kSettingsOpen = "[MODEL_SETTINGS]";
  static constexpr std::string_view kSettingsClose = "[/MODEL_SETTINGS]";
  static constexpr std::string_view kThinkOpen = "[THINK]";
  static constexpr std::string_view kThinkClose = "[/THINK]";
  static constexpr std::string_view kToolCallOpen = "[TOOL_CALLS]";
  static constexpr std::string_view kToolArgs = "[ARGS]";
  static constexpr std::string_view kToolResultsOpen = "[TOOL_RESULTS]";
  static constexpr std::string_view kToolResultsClose = "[/TOOL_RESULTS]";
  static constexpr std::string_view kImg = "[IMG]";
  static constexpr std::string_view kImgBreak = "[IMG_BREAK]";
  static constexpr std::string_view kImgEnd = "[IMG_END]";
};

struct RenderedImageRef {
  /// Byte offset of the "[IMG]" placeholder in RenderedChatPrompt::prompt.
  std::size_t prompt_offset{0};
  std::shared_ptr<const std::vector<std::uint8_t>> bytes;
  ext::ChatMessage::ImageDetail detail{ext::ChatMessage::ImageDetail::kAuto};
};

struct RenderedChatPrompt {
  std::string prompt;
  ext::InitialOutputState initial_output_state{ext::InitialOutputState::kAuto};
  /// Byte offset up to the end of the leading system/tools/settings prefix
  /// (shared across conversations with the same preamble).
  std::size_t shared_prefix_bytes{0};
  /// Stable history before a replaceable turn or generation-only suffix.
  std::size_t cache_prefix_bytes{0};
  /// Literal text spans (user/system/assistant/tool payload bytes) that must
  /// not be matched as special control tokens during tokenization.
  std::vector<ContentSpan> literal_spans;
  /// Images in exact ascending prompt_offset order matching "[IMG]" markers.
  std::vector<RenderedImageRef> images;
};

[[nodiscard]] RenderedChatPrompt RenderChatPrompt(
    const ext::ChatRequest& request,
    std::string_view default_reasoning_effort = "high");

/// Append the text between image placeholders, recording cache boundaries.
void AppendPromptSegment(const RenderedChatPrompt& rendered,
                         const Tokenizer& tokenizer, std::size_t begin,
                         std::size_t end, ext::TextPreparedPrompt& prepared);

}  // namespace gufo::models::nemochonk
