#pragma once

#include <optional>
#include <string_view>

namespace gufo::models::nemochonk {

struct AttentionOptions {
  bool parallel_topk{false};
  bool tiled_scores{false};
  bool paired_mqa{false};
  // Paired heads lose occupancy on a single token. Keep the standalone
  // experiment available but use it only during prefill in the combined mode.
  bool paired_prefill_only{false};
  bool wmma_mqa{false};
};

inline std::optional<AttentionOptions> ParseAttention(std::string_view name) {
  if (name == "baseline")
    return AttentionOptions{};
  if (name == "topk")
    return AttentionOptions{.parallel_topk = true};
  if (name == "tiled")
    return AttentionOptions{.tiled_scores = true};
  if (name == "paired")
    return AttentionOptions{.paired_mqa = true};
  if (name == "wmma")
    return AttentionOptions{.wmma_mqa = true};
  if (name == "all")
    return AttentionOptions{true, true, true, true, true};
  return std::nullopt;
}

}  // namespace gufo::models::nemochonk
