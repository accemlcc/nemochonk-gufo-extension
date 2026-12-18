#include "chat_template.hpp"

#include <gufo/ext/json.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::nemochonk {
namespace {

using T = NemoChonkTokens;

std::string NormalizeEffort(const ext::ChatRequest& request,
                            std::string_view default_effort) {
  if (request.reasoning.enabled.has_value() && !*request.reasoning.enabled) {
    return "low";
  }
  if (request.reasoning.effort.has_value()) {
    switch (*request.reasoning.effort) {
      case ReasoningEffort::kMinimal:
      case ReasoningEffort::kLow:
        return "low";
      case ReasoningEffort::kMedium:
      case ReasoningEffort::kHigh:
        return "high";
      case ReasoningEffort::kXHigh:
      case ReasoningEffort::kMax:
        return "max";
    }
  }
  if (default_effort == "low" || default_effort == "high" ||
      default_effort == "max") {
    return std::string(default_effort);
  }
  return "high";
}

// Reconstructs JSON string for a tool call's arguments.
std::string RenderToolCallArguments(const ext::ChatMessage::ToolCall& call) {
  if (call.partial_arguments.has_value()) {
    return *call.partial_arguments;
  }
  if (call.arguments.empty()) {
    return "{}";
  }
  json::Value obj = json::Value::object();
  for (const auto& arg : call.arguments) {
    if (arg.is_string) {
      obj[arg.name] = arg.value;
    } else {
      try {
        obj[arg.name] = json::parse(arg.value);
      } catch (...) {
        obj[arg.name] = arg.value;
      }
    }
  }
  return obj.dump(json::Value::Numbers::kAsParsed);
}

void AppendLiteral(std::string_view text, RenderedChatPrompt* result) {
  if (text.empty()) return;
  const std::size_t start = result->prompt.size();
  result->prompt.append(text);
  result->literal_spans.push_back({start, text.size()});
}

// Appends message content (with interleaved [IMG] tokens when present).
void AppendMessageContent(const ext::ChatMessage& message, bool* prev_text,
                          RenderedChatPrompt* result) {
  std::string* out = &result->prompt;
  auto append_sep = [&]() {
    if (*prev_text) {
      out->append("\n\n");
    }
  };

  if (message.images.empty()) {
    if (!message.content.empty()) {
      append_sep();
      AppendLiteral(message.content, result);
      *prev_text = true;
    }
    return;
  }

  // Interleave text slices with [IMG] at image offsets (stable sort preserves
  // client image order when multiple images share the same offset).
  std::vector<std::size_t> order(message.images.size());
  for (std::size_t i = 0; i < order.size(); ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return std::min(message.images[a].offset, message.content.size()) <
           std::min(message.images[b].offset, message.content.size());
  });

  std::size_t cursor = 0;
  bool need_sep = *prev_text;
  for (const std::size_t idx : order) {
    const auto& img = message.images[idx];
    const std::size_t pos = std::min(img.offset, message.content.size());
    if (pos > cursor) {
      if (need_sep) {
        out->append("\n\n");
        need_sep = false;
      }
      AppendLiteral(std::string_view(message.content).substr(cursor, pos - cursor),
                    result);
      *prev_text = true;
    }
    result->images.push_back(
        {.prompt_offset = out->size(), .bytes = img.bytes, .detail = img.detail});
    out->append(T::kImg);
    need_sep = false;
    *prev_text = false;
    cursor = pos;
  }
  if (cursor < message.content.size()) {
    if (need_sep) {
      out->append("\n\n");
    }
    AppendLiteral(std::string_view(message.content).substr(cursor), result);
    *prev_text = true;
  }
}

void AppendToolsBlock(const std::vector<ext::ChatTool>& tools,
                      RenderedChatPrompt* result) {
  auto* out = &result->prompt;
  out->append(T::kToolsOpen);
  out->push_back('[');
  for (std::size_t i = 0; i < tools.size(); ++i) {
    if (i > 0) out->append(", ");
    const auto& tool = tools[i];
    // The GGUF template rebuilds each function from these three fields.
    // Gufo still uses definition_json (including strict) for the grammar.
    json::Value params = json::Value::object();
    if (!tool.parameters_json.empty()) {
      try {
        auto parsed = json::parse(tool.parameters_json);
        if (parsed.is_object()) params = std::move(parsed);
      } catch (...) {
        params = json::Value::object();
      }
    }
    json::Value fn = json::Value::object();
    fn["name"] = tool.name;
    fn["description"] = tool.description;
    fn["parameters"] = std::move(params);
    json::Value wrapper = json::Value::object();
    wrapper["type"] = "function";
    wrapper["function"] = std::move(fn);
    AppendLiteral(wrapper.dump(json::Value::Numbers::kAsParsed), result);
  }
  out->push_back(']');
  out->append(T::kToolsClose);
}

void AppendModelSettings(const ext::ChatRequest& request,
                         std::string_view effort, RenderedChatPrompt* result) {
  auto* out = &result->prompt;
  json::Value settings = json::Value::object();
  if (!request.response_format_json.empty()) {
    try {
      const json::Value rf = json::parse(request.response_format_json);
      if (rf.is_object()) {
        if (const auto* js = rf.find("json_schema");
            js != nullptr && js->is_object()) {
          if (const auto* sc = js->find("schema"); sc != nullptr) {
            settings["json_schema"] = *sc;
          }
        } else if (const auto* sc = rf.find("schema"); sc != nullptr) {
          settings["json_schema"] = *sc;
        }
      }
    } catch (...) {
    }
  }
  settings["reasoning_effort"] = std::string(effort);
  out->append(T::kSettingsOpen);
  AppendLiteral(settings.dump(json::Value::Numbers::kAsParsed), result);
  out->append(T::kSettingsClose);
}

bool IsSystemRole(ext::ChatRole role) noexcept {
  return role == ext::ChatRole::kSystem || role == ext::ChatRole::kDeveloper;
}

}  // namespace

RenderedChatPrompt RenderChatPrompt(const ext::ChatRequest& request,
                                    std::string_view default_reasoning_effort) {
  RenderedChatPrompt result;
  std::string& out = result.prompt;
  out.append(T::kBos);

  const std::string effort =
      NormalizeEffort(request, default_reasoning_effort);
  const bool emit_tools =
      !request.tools.empty() &&
      request.tool_choice != ext::ChatRequest::ToolChoice::kNone;

  bool first_user = true;
  bool text_state = false;
  std::vector<ext::ChatMessage::ToolCall> pending_calls;
  std::vector<const ext::ChatMessage*> pending_results;

  const auto& msgs = request.messages;
  for (std::size_t i = 0; i < msgs.size(); ++i) {
    const auto& msg = msgs[i];
    const auto norm_role =
        IsSystemRole(msg.role) ? ext::ChatRole::kSystem : msg.role;
    const auto prev_role =
        i > 0 ? (IsSystemRole(msgs[i - 1].role) ? ext::ChatRole::kSystem
                                                : msgs[i - 1].role)
              : ext::ChatRole::kTool;
    const auto next_role =
        i + 1 < msgs.size()
            ? (IsSystemRole(msgs[i + 1].role) ? ext::ChatRole::kSystem
                                              : msgs[i + 1].role)
            : ext::ChatRole::kTool;
    const bool first = (i == 0) || (prev_role != norm_role);
    const bool last = (i + 1 == msgs.size()) || (next_role != norm_role);

    if (first || norm_role == ext::ChatRole::kSystem) {
      text_state = false;
    }

    if (norm_role == ext::ChatRole::kSystem) {
      out.append(T::kSystemOpen);
      AppendMessageContent(msg, &text_state, &result);
      // Gufo may supply only a suffix for structured output instructions.
      AppendLiteral(msg.framing_suffix, &result);
      out.append(T::kSystemClose);
    } else if (norm_role == ext::ChatRole::kUser) {
      if (first_user) {
        first_user = false;
        if (emit_tools) {
          AppendToolsBlock(request.tools, &result);
        }
        AppendModelSettings(request, effort, &result);
        result.shared_prefix_bytes = out.size();
      }
      // Agent clients can replace a trailing text question while retaining
      // the entire conversation. Never split a grouped user turn or an image.
      if (first && last && i > 0 && i + 1 == msgs.size() &&
          (prev_role == ext::ChatRole::kAssistant ||
           prev_role == ext::ChatRole::kTool) && msg.images.empty()) {
        result.cache_prefix_bytes = out.size();
      }
      if (first) {
        out.append(T::kInstOpen);
      }
      AppendMessageContent(msg, &text_state, &result);
      AppendLiteral(msg.framing_suffix, &result);
      if (last) {
        out.append(T::kInstClose);
      }
    } else if (norm_role == ext::ChatRole::kAssistant) {
      if (!msg.thought.empty()) {
        out.append(T::kThinkOpen);
        AppendLiteral(msg.thought, &result);
        out.append(T::kThinkClose);
        text_state = false;
      }
      AppendMessageContent(msg, &text_state, &result);
      if (first) {
        pending_calls.clear();
      }
      for (const auto& c : msg.tool_calls) {
        pending_calls.push_back(c);
      }
      if (last) {
        for (const auto& c : pending_calls) {
          out.append(T::kToolCallOpen);
          AppendLiteral(c.name, &result);
          out.append(T::kToolArgs);
          AppendLiteral(RenderToolCallArguments(c), &result);
        }
        // Prefix continuation (partial assistant message at end) omits </s>.
        const bool is_prefix = (i + 1 == msgs.size()) &&
                               msg.tool_calls.empty() &&
                               !msg.framing_suffix.empty();
        if (!is_prefix) {
          out.append(T::kEos);
        }
      }
    } else if (norm_role == ext::ChatRole::kTool) {
      pending_results.push_back(&msg);
      if (last) {
        // Emit results matching pending call IDs in call order first, then
        // unmatched results (exact match to mistralai-NemoChonk.jinja).
        std::vector<std::string_view> matched_ids;
        for (const auto& c : pending_calls) {
          if (!c.id.empty()) matched_ids.push_back(c.id);
        }
        for (const std::string_view id : matched_ids) {
          for (const ext::ChatMessage* r : pending_results) {
            if (r->tool_call_id == id) {
              out.append(T::kToolResultsOpen);
              bool local_text = false;
              AppendMessageContent(*r, &local_text, &result);
              out.append(T::kToolResultsClose);
            }
          }
        }
        for (const ext::ChatMessage* r : pending_results) {
          const bool in_ids =
              !r->tool_call_id.empty() &&
              std::find(matched_ids.begin(), matched_ids.end(),
                        r->tool_call_id) != matched_ids.end();
          if (!in_ids) {
            out.append(T::kToolResultsOpen);
            bool local_text = false;
            AppendMessageContent(*r, &local_text, &result);
            out.append(T::kToolResultsClose);
          }
        }
        pending_results.clear();
        pending_calls.clear();
      }
    }
  }

  // If no user message existed yet, emit tools/settings before generation.
  if (first_user) {
    if (emit_tools) {
      AppendToolsBlock(request.tools, &result);
    }
    AppendModelSettings(request, effort, &result);
    result.shared_prefix_bytes = out.size();
  }

  if (request.reasoning.enabled.has_value() && !*request.reasoning.enabled) {
    // The empty thought is generation framing, absent on replay.
    if (!result.cache_prefix_bytes) result.cache_prefix_bytes = out.size();
    out.append(T::kThinkOpen);
    out.append(T::kThinkClose);
    result.initial_output_state = ext::InitialOutputState::kTextAfterThought;
  } else {
    result.initial_output_state = ext::InitialOutputState::kAuto;
  }

  return result;
}

void AppendPromptSegment(const RenderedChatPrompt& rendered,
                         const Tokenizer& tokenizer, std::size_t begin,
                         std::size_t end, ext::TextPreparedPrompt& prepared) {
  const std::string_view full(rendered.prompt);
  const auto append = [&](std::size_t until) {
    if (until == begin) return;
    const auto ids = tokenizer.EncodeWithSpecials(
        full.substr(begin, until - begin), rendered.literal_spans, begin);
    for (const auto token : ids) {
      if (token < 0) throw std::invalid_argument("nemochonk token ID is negative");
      prepared.tokens.push_back(static_cast<ext::TextRunnerToken>(token));
    }
    begin = until;
  };
  // Both offsets follow atomic control tokens. Encode each byte once and
  // include any image rows already appended by the runner in both counts.
  const auto boundary = [&](std::size_t offset, std::size_t& count) {
    if (offset && begin <= offset && offset <= end) {
      append(offset);
      count = prepared.tokens.size();
    }
  };
  boundary(rendered.shared_prefix_bytes, prepared.shared_prefix_tokens);
  boundary(rendered.cache_prefix_bytes, prepared.cache_prefix_tokens);
  append(end);
}

}  // namespace gufo::models::nemochonk
