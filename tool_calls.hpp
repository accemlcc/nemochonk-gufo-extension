#pragma once

#include <gufo/ext/text.hpp>

#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::nemochonk {

void ScanNemoChonkToolCalls(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ext::ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial);

}  // namespace gufo::models::nemochonk
