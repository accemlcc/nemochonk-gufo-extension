#pragma once

#include <gufo/ext/gguf_reader.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::models::nemochonk {

struct ContentSpan {
  std::size_t offset{0};
  std::size_t size{0};
};

/// Exposed for unit testing of the Tekken `tekken-num3` Unicode pre-tokenizer.
[[nodiscard]] std::vector<std::string_view> SplitTekkenNum3(
    std::string_view text);

class Tokenizer {
public:
  [[nodiscard]] static std::unique_ptr<Tokenizer> Load(
      const core::GgufReader& reader, std::string* error);

  [[nodiscard]] std::int32_t size() const noexcept {
    return static_cast<std::int32_t>(tokens_.size());
  }
  [[nodiscard]] std::int32_t bos() const noexcept { return bos_; }
  [[nodiscard]] std::int32_t eos() const noexcept { return eos_; }
  [[nodiscard]] std::int32_t pad() const noexcept { return pad_; }

  [[nodiscard]] std::int32_t Find(std::string_view spelling) const;
  [[nodiscard]] bool IsSpecial(std::int32_t token) const;
  [[nodiscard]] std::string Decode(std::int32_t token) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;

  [[nodiscard]] std::vector<std::int32_t> Encode(std::string_view text) const;
  [[nodiscard]] std::vector<std::int32_t> EncodeWithSpecials(
      std::string_view text, std::span<const ContentSpan> literal = {},
      std::size_t base = 0) const;

private:
  struct TransparentHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view v) const noexcept {
      return std::hash<std::string_view>{}(v);
    }
    std::size_t operator()(const std::string& v) const noexcept {
      return std::hash<std::string_view>{}(v);
    }
  };
  struct TransparentEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept {
      return a == b;
    }
  };

  void EmitPiece(std::string_view piece, std::vector<std::int32_t>* out) const;
  void EncodePlain(std::string_view text, std::vector<std::int32_t>* out) const;

  std::vector<std::string> tokens_;
  std::vector<bool> special_;
  std::array<std::vector<std::int32_t>, 256> specials_by_byte_;
  std::unordered_map<std::string, std::int32_t, TransparentHash, TransparentEq>
      token_to_id_;
  std::unordered_map<std::string, std::int32_t, TransparentHash, TransparentEq>
      merge_rank_;
  std::int32_t bos_{1};
  std::int32_t eos_{2};
  std::int32_t pad_{11};
};

}  // namespace gufo::models::nemochonk
