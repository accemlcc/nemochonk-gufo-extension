#include "tool_calls.hpp"

#include <gufo/ext/json.hpp>

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>

#include "chat_template.hpp"

namespace gufo::models::nemochonk {
namespace {

using T = NemoChonkTokens;

bool IsSpace(char c) noexcept {
  return std::isspace(static_cast<unsigned char>(c)) != 0;
}

std::string_view Trim(std::string_view v) noexcept {
  while (!v.empty() && IsSpace(v.front())) v.remove_prefix(1);
  while (!v.empty() && IsSpace(v.back())) v.remove_suffix(1);
  return v;
}

std::size_t SkipSpace(std::string_view s, std::size_t pos) noexcept {
  while (pos < s.size() && IsSpace(s[pos])) ++pos;
  return pos;
}

// Finds the balanced end of a JSON object starting at s[start] == '{'.
// Returns npos if incomplete (still streaming).
std::size_t FindJsonObjectEnd(std::string_view s, std::size_t start) noexcept {
  if (start >= s.size() || s[start] != '{') return std::string_view::npos;
  int depth = 0;
  bool in_string = false;
  bool escaped = false;
  for (std::size_t i = start; i < s.size(); ++i) {
    const char c = s[i];
    if (in_string) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_string = false;
      }
      continue;
    }
    if (c == '"') {
      in_string = true;
    } else if (c == '{') {
      ++depth;
    } else if (c == '}') {
      --depth;
      if (depth == 0) return i + 1;
    }
  }
  return std::string_view::npos;
}

bool PopulateArgumentsFromJson(std::string_view json_text,
                               ext::ScannedToolCall* call) {
  try {
    const json::Value parsed = json::parse(json_text);
    if (!parsed.is_object()) return false;
    for (const auto& [k, v] : parsed.members()) {
      if (v.is_string()) {
        call->arguments.push_back({k, v.str(), true});
      } else {
        call->arguments.push_back({k, v.dump(json::Value::Numbers::kAsParsed), false});
      }
    }
    return true;
  } catch (...) {
    return false;
  }
}

}  // namespace

void ScanNemoChonkToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial) {
  std::size_t cursor = 0;
  while (cursor < text.size()) {
    std::size_t begin = std::string_view::npos;
    std::size_t marker_size = 0;
    for (const std::string_view marker : markers) {
      const std::size_t at = text.find(marker, cursor);
      if (at < begin) {
        begin = at;
        marker_size = marker.size();
      }
    }
    if (begin == std::string_view::npos) return;

    const std::size_t name_begin = begin + marker_size;
    std::size_t next_marker = std::string_view::npos;
    for (const std::string_view marker : markers) {
      const std::size_t at = text.find(marker, name_begin);
      if (at < next_marker) next_marker = at;
    }
    const std::size_t args_tag = text.find(T::kToolArgs, name_begin);
    if (args_tag == std::string_view::npos || args_tag >= next_marker) {
      if (next_marker != std::string_view::npos) {
        cursor = next_marker;
        continue;
      }
      return;
    }

    ext::ScannedToolCall call;
    call.name =
        std::string(Trim(text.substr(name_begin, args_tag - name_begin)));
    const std::size_t json_begin =
        SkipSpace(text, args_tag + T::kToolArgs.size());
    if (json_begin >= text.size()) {
      if (partial && !call.name.empty()) {
        calls->push_back(std::move(call));
      }
      return;
    }

    if (text[json_begin] != '{') {
      call.complete = true;  // malformed
      calls->push_back(std::move(call));
      return;
    }

    const std::size_t json_end = FindJsonObjectEnd(text, json_begin);
    if (json_end == std::string_view::npos) {
      if (partial && !call.name.empty()) {
        calls->push_back(std::move(call));
      }
      return;
    }

    const std::string_view json_slice =
        text.substr(json_begin, json_end - json_begin);
    call.complete = true;
    call.valid = !call.name.empty() &&
                 PopulateArgumentsFromJson(json_slice, &call);
    if (call.valid && spans != nullptr) {
      spans->emplace_back(begin, json_end);
    }
    calls->push_back(std::move(call));
    cursor = json_end;
  }
}

}  // namespace gufo::models::nemochonk
