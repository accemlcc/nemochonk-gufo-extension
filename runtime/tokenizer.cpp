#include "runtime/tokenizer.hpp"

#include <unicode/uchar.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <functional>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace gufo::models::nemochonk {
namespace {

constexpr std::int64_t kTypeControl = 3;
constexpr std::int64_t kTypeUserDefined = 4;

bool GptPrintable(std::uint32_t b) noexcept {
  return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
         (b >= 174 && b <= 255);
}

std::uint32_t ByteToCodepoint(std::uint8_t b) noexcept {
  static const auto kTable = [] {
    std::array<std::uint32_t, 256> t{};
    std::uint32_t n = 0;
    for (std::uint32_t x = 0; x < 256; ++x) {
      if (GptPrintable(x)) {
        t[x] = x;
      } else {
        t[x] = 256 + n++;
      }
    }
    return t;
  }();
  return kTable[b];
}

int CodepointToByte(std::uint32_t cp) noexcept {
  if (cp < 256 && GptPrintable(cp)) return static_cast<int>(cp);
  if (cp >= 256 && cp < 512) {
    static const auto kRev = [] {
      std::array<int, 256> r{};
      r.fill(-1);
      std::uint32_t n = 0;
      for (std::uint32_t b = 0; b < 256; ++b) {
        if (!GptPrintable(b)) r[n++] = static_cast<int>(b);
      }
      return r;
    }();
    return kRev[cp - 256];
  }
  return -1;
}

void Utf8Put(std::string* out, std::uint32_t cp) {
  if (cp <= 0x7f) {
    out->push_back(static_cast<char>(cp));
  } else if (cp <= 0x7ff) {
    out->push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else if (cp <= 0xffff) {
    out->push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out->push_back(static_cast<char>(0xf0 | (cp >> 18)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out->push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
}

struct Utf8Cp {
  UChar32 cp{0};
  std::size_t len{1};
};

Utf8Cp DecodeUtf8(std::string_view s, std::size_t pos) noexcept {
  const auto c0 = static_cast<std::uint8_t>(s[pos]);
  if (c0 < 0x80U) return {static_cast<UChar32>(c0), 1};
  std::size_t n = 1;
  UChar32 cp = c0;
  if ((c0 & 0xe0U) == 0xc0U) {
    n = 2;
    cp = static_cast<UChar32>(c0 & 0x1fU);
  } else if ((c0 & 0xf0U) == 0xe0U) {
    n = 3;
    cp = static_cast<UChar32>(c0 & 0x0fU);
  } else if ((c0 & 0xf8U) == 0xf0U) {
    n = 4;
    cp = static_cast<UChar32>(c0 & 0x07U);
  } else {
    return {static_cast<UChar32>(c0), 1};
  }
  if (pos + n > s.size()) return {static_cast<UChar32>(c0), 1};
  for (std::size_t i = 1; i < n; ++i) {
    const auto b = static_cast<std::uint8_t>(s[pos + i]);
    if ((b & 0xc0U) != 0x80U) return {static_cast<UChar32>(c0), 1};
    cp = static_cast<UChar32>((cp << 6U) | (b & 0x3fU));
  }
  return {cp, n};
}

bool IsNewline(UChar32 cp) noexcept { return cp == '\r' || cp == '\n'; }
bool IsWhitespace(UChar32 cp) noexcept { return u_isUWhiteSpace(cp) != 0; }
bool IsLetter(UChar32 cp) noexcept {
  return (U_GET_GC_MASK(cp) & U_GC_L_MASK) != 0;
}
bool IsNumber(UChar32 cp) noexcept {
  return (U_GET_GC_MASK(cp) & U_GC_N_MASK) != 0;
}
bool IsMark(UChar32 cp) noexcept {
  return (U_GET_GC_MASK(cp) & U_GC_M_MASK) != 0;
}
// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
bool IsTekkenUpperOrMark(UChar32 cp) noexcept {
  const auto m = U_GET_GC_MASK(cp);
  return (m & (U_GC_LU_MASK | U_GC_LT_MASK | U_GC_LM_MASK | U_GC_LO_MASK |
               U_GC_M_MASK)) != 0;
}
// [\p{Ll}\p{Lm}\p{Lo}\p{M}]
bool IsTekkenLowerOrMark(UChar32 cp) noexcept {
  const auto m = U_GET_GC_MASK(cp);
  return (m & (U_GC_LL_MASK | U_GC_LM_MASK | U_GC_LO_MASK | U_GC_M_MASK)) != 0;
}
// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}]
bool IsTekkenUpperLetter(UChar32 cp) noexcept {
  const auto m = U_GET_GC_MASK(cp);
  return (m & (U_GC_LU_MASK | U_GC_LT_MASK | U_GC_LM_MASK | U_GC_LO_MASK)) != 0;
}

// Branch 1 body: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
std::size_t MatchBranch1Body(std::string_view text, std::size_t p) noexcept {
  std::size_t i = p;
  std::size_t last_b_end = p;
  while (i < text.size()) {
    const Utf8Cp c = DecodeUtf8(text, i);
    if (!IsTekkenUpperOrMark(c.cp)) break;
    i += c.len;
    if (IsTekkenLowerOrMark(c.cp)) last_b_end = i;
  }
  std::size_t j = i;
  while (j < text.size()) {
    const Utf8Cp c = DecodeUtf8(text, j);
    if (!IsTekkenLowerOrMark(c.cp)) break;
    j += c.len;
  }
  if (j > i) return j;
  if (last_b_end > p) return last_b_end;
  return p;
}

// Branch 2 body: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Lu}\p{Lt}\p{Lm}\p{Lo}]+\p{M}*
std::size_t MatchBranch2Body(std::string_view text, std::size_t p) noexcept {
  std::size_t i = p;
  std::size_t last_upper_end = p;
  while (i < text.size()) {
    const Utf8Cp c = DecodeUtf8(text, i);
    if (!IsTekkenUpperOrMark(c.cp)) break;
    i += c.len;
    if (IsTekkenUpperLetter(c.cp)) last_upper_end = i;
  }
  if (last_upper_end == p) return p;
  std::size_t end = last_upper_end;
  while (end < text.size()) {
    const Utf8Cp c = DecodeUtf8(text, end);
    if (!IsMark(c.cp)) break;
    end += c.len;
  }
  return end;
}

struct DigitRunState {
  std::size_t end{0};
  std::size_t rem{0};
};

// Tekken `tekken-num3` pretokenizer regex:
//   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
// | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Lu}\p{Lt}\p{Lm}\p{Lo}]+\p{M}*
// | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
// |  ?[^\s\p{L}\p{N}]+[\r\n]*
// | \s*?[\r\n]+
// | \s+(?!\S)
// | \s+
std::size_t TekkenNum3PieceEnd(std::string_view text, std::size_t offset,
                               DigitRunState* digits = nullptr) noexcept {
  const Utf8Cp first = DecodeUtf8(text, offset);
  const bool opt_prefix =
      !IsNewline(first.cp) && !IsLetter(first.cp) && !IsNumber(first.cp);

  // Branch 1: optional non-(\r\n L N) prefix + Branch1Body
  if (opt_prefix && offset + first.len < text.size()) {
    const std::size_t end = MatchBranch1Body(text, offset + first.len);
    if (end > offset + first.len) return end;
  }
  if (const std::size_t end = MatchBranch1Body(text, offset); end > offset) {
    return end;
  }

  // Branch 2: optional non-(\r\n L N) prefix + Branch2Body
  if (opt_prefix && offset + first.len < text.size()) {
    const std::size_t end = MatchBranch2Body(text, offset + first.len);
    if (end > offset + first.len) return end;
  }
  if (const std::size_t end = MatchBranch2Body(text, offset); end > offset) {
    return end;
  }

  // Branch 3: right-aligned groups of 1..3 digits: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))
  if (IsNumber(first.cp)) {
    std::size_t count = 0;
    if (digits != nullptr && offset < digits->end) {
      count = digits->rem;
    } else {
      std::size_t scan = offset;
      while (scan < text.size()) {
        const Utf8Cp c = DecodeUtf8(text, scan);
        if (!IsNumber(c.cp)) break;
        ++count;
        scan += c.len;
      }
      if (digits != nullptr) {
        digits->end = scan;
        digits->rem = count;
      }
    }
    const std::size_t take = (count % 3 == 0) ? 3 : (count % 3);
    std::size_t end = offset;
    for (std::size_t k = 0; k < take; ++k) {
      end += DecodeUtf8(text, end).len;
    }
    if (digits != nullptr) digits->rem = (count > take) ? (count - take) : 0;
    return end;
  }

  // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n]*
  {
    std::size_t p = offset;
    if (first.cp == ' ') p += first.len;
    std::size_t q = p;
    while (q < text.size()) {
      const Utf8Cp c = DecodeUtf8(text, q);
      if (IsWhitespace(c.cp) || IsLetter(c.cp) || IsNumber(c.cp)) break;
      q += c.len;
    }
    if (q > p) {
      while (q < text.size()) {
        const Utf8Cp c = DecodeUtf8(text, q);
        if (!IsNewline(c.cp)) break;
        q += c.len;
      }
      return q;
    }
  }

  // Branch 5: \s*?[\r\n]+
  if (IsWhitespace(first.cp)) {
    std::size_t p = offset;
    while (p < text.size()) {
      const Utf8Cp c = DecodeUtf8(text, p);
      if (IsNewline(c.cp)) {
        std::size_t end = p + c.len;
        while (end < text.size()) {
          const Utf8Cp n = DecodeUtf8(text, end);
          if (!IsNewline(n.cp)) break;
          end += n.len;
        }
        return end;
      }
      if (!IsWhitespace(c.cp)) break;
      p += c.len;
    }
    // Branch 6: \s+(?!\S)
    std::size_t last_ws_start = offset;
    std::size_t q = offset;
    while (q < text.size()) {
      const Utf8Cp c = DecodeUtf8(text, q);
      if (!IsWhitespace(c.cp)) break;
      last_ws_start = q;
      q += c.len;
    }
    if (q == text.size()) return q;
    if (last_ws_start > offset) return last_ws_start;
    // Branch 7: \s+
    return q;
  }

  return offset + first.len;
}

}  // namespace

std::vector<std::string_view> SplitTekkenNum3(std::string_view text) {
  std::vector<std::string_view> pieces;
  DigitRunState digits;
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t end = TekkenNum3PieceEnd(text, pos, &digits);
    if (end <= pos) end = pos + DecodeUtf8(text, pos).len;
    pieces.push_back(text.substr(pos, end - pos));
    pos = end;
  }
  return pieces;
}

std::unique_ptr<Tokenizer> Tokenizer::Load(const core::GgufReader& reader,
                                           std::string* error) {
  const auto tok_views = reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  if (tok_views.empty()) {
    if (error) *error = "nemochonk: missing or empty tokenizer.ggml.tokens";
    return nullptr;
  }

  auto t = std::make_unique<Tokenizer>();
  const std::size_t n = tok_views.size();
  t->tokens_.reserve(n);
  for (const auto sv : tok_views) t->tokens_.emplace_back(sv);
  t->special_.assign(n, false);
  t->token_to_id_.reserve(n);

  std::vector<std::int64_t> types(n, 1);
  if (const auto* type_mv = reader.FindMetadata("tokenizer.ggml.token_type")) {
    if (const auto* i64 = std::get_if<std::vector<std::int64_t>>(&type_mv->value)) {
      for (std::size_t i = 0; i < std::min(n, i64->size()); ++i)
        types[i] = (*i64)[i];
    } else if (const auto* u64 =
                   std::get_if<std::vector<std::uint64_t>>(&type_mv->value)) {
      for (std::size_t i = 0; i < std::min(n, u64->size()); ++i)
        types[i] = static_cast<std::int64_t>((*u64)[i]);
    }
  }

  for (std::size_t i = 0; i < n; ++i) {
    const auto id = static_cast<std::int32_t>(i);
    t->token_to_id_.emplace(t->tokens_[i], id);
    if ((types[i] == kTypeControl || types[i] == kTypeUserDefined) &&
        !t->tokens_[i].empty()) {
      t->special_[i] = true;
      t->specials_by_byte_[static_cast<std::uint8_t>(t->tokens_[i][0])]
          .push_back(id);
    }
  }
  for (auto& list : t->specials_by_byte_) {
    std::stable_sort(list.begin(), list.end(),
                     [&](std::int32_t a, std::int32_t b) {
                       return t->tokens_[a].size() > t->tokens_[b].size();
                     });
  }

  const auto merges = reader.GetMetadataStringArray("tokenizer.ggml.merges");
  t->merge_rank_.reserve(merges.size());
  std::int32_t rank = 0;
  for (const auto m : merges) t->merge_rank_.emplace(std::string(m), rank++);

  t->bos_ = static_cast<std::int32_t>(
      reader.GetMetadataUint32("tokenizer.ggml.bos_token_id").value_or(1));
  t->eos_ = static_cast<std::int32_t>(
      reader.GetMetadataUint32("tokenizer.ggml.eos_token_id").value_or(2));
  t->pad_ = static_cast<std::int32_t>(
      reader.GetMetadataUint32("tokenizer.ggml.padding_token_id").value_or(11));
  return t;
}

std::int32_t Tokenizer::Find(std::string_view spelling) const {
  const auto it = token_to_id_.find(spelling);
  return it == token_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::IsSpecial(std::int32_t token) const {
  return token >= 0 && token < size() &&
         special_[static_cast<std::size_t>(token)];
}

std::string Tokenizer::Decode(std::int32_t token) const {
  if (token < 0 || token >= size()) return {};
  const std::string& s = tokens_[static_cast<std::size_t>(token)];
  if (special_[static_cast<std::size_t>(token)]) return s;
  std::string out;
  out.reserve(s.size());
  std::size_t pos = 0;
  while (pos < s.size()) {
    const Utf8Cp cp = DecodeUtf8(s, pos);
    pos += cp.len;
    const int b = CodepointToByte(static_cast<std::uint32_t>(cp.cp));
    if (b >= 0) out.push_back(static_cast<char>(b));
  }
  return out;
}

std::string Tokenizer::Decode(std::span<const std::int32_t> tokens) const {
  std::string out;
  for (const std::int32_t id : tokens) out += Decode(id);
  return out;
}

void Tokenizer::EmitPiece(std::string_view piece,
                          std::vector<std::int32_t>* out) const {
  std::string encoded;
  encoded.reserve(piece.size() * 2);
  for (const char c : piece) {
    Utf8Put(&encoded, ByteToCodepoint(static_cast<std::uint8_t>(c)));
  }
  std::vector<std::string> sym;
  sym.reserve(piece.size());
  for (std::size_t off = 0; off < encoded.size();) {
    const Utf8Cp cp = DecodeUtf8(encoded, off);
    sym.emplace_back(encoded.substr(off, cp.len));
    off += cp.len;
  }
  std::string key;
  if (sym.size() <= 16) {
    while (sym.size() >= 2) {
      int best = -1;
      std::int32_t best_rank = INT32_MAX;
      for (std::size_t i = 0; i + 1 < sym.size(); ++i) {
        key.assign(sym[i]).append(" ").append(sym[i + 1]);
        const auto it = merge_rank_.find(key);
        if (it != merge_rank_.end() && it->second < best_rank) {
          best_rank = it->second;
          best = static_cast<int>(i);
        }
      }
      if (best < 0) break;
      sym[static_cast<std::size_t>(best)] +=
          sym[static_cast<std::size_t>(best) + 1];
      sym.erase(sym.begin() + best + 1);
    }
  } else {
    const std::size_t n = sym.size();
    std::vector<std::int32_t> prev(n, -1);
    std::vector<std::int32_t> next(n, -1);
    std::vector<bool> alive(n, true);
    std::vector<std::uint32_t> ver(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
      prev[i] = (i > 0) ? static_cast<std::int32_t>(i - 1) : -1;
      next[i] = (i + 1 < n) ? static_cast<std::int32_t>(i + 1) : -1;
    }
    struct HeapEntry {
      std::int32_t rank;
      std::int32_t left;
      std::int32_t right;
      std::uint32_t left_ver;
      std::uint32_t right_ver;
      bool operator>(const HeapEntry& o) const noexcept {
        return (rank != o.rank) ? (rank > o.rank) : (left > o.left);
      }
    };
    std::priority_queue<HeapEntry, std::vector<HeapEntry>,
                        std::greater<HeapEntry>>
        pq;
    const auto push_pair = [&](std::int32_t l, std::int32_t r) {
      if (l < 0 || r < 0) return;
      key.assign(sym[static_cast<std::size_t>(l)])
          .append(" ")
          .append(sym[static_cast<std::size_t>(r)]);
      const auto it = merge_rank_.find(key);
      if (it != merge_rank_.end()) {
        pq.push({it->second, l, r, ver[static_cast<std::size_t>(l)],
                 ver[static_cast<std::size_t>(r)]});
      }
    };
    for (std::size_t i = 0; i + 1 < n; ++i) {
      push_pair(static_cast<std::int32_t>(i), static_cast<std::int32_t>(i + 1));
    }
    while (!pq.empty()) {
      const HeapEntry e = pq.top();
      pq.pop();
      const auto l = static_cast<std::size_t>(e.left);
      const auto r = static_cast<std::size_t>(e.right);
      if (!alive[l] || !alive[r] || next[l] != e.right ||
          ver[l] != e.left_ver || ver[r] != e.right_ver) {
        continue;
      }
      sym[l] += sym[r];
      alive[r] = false;
      ++ver[l];
      ++ver[r];
      const std::int32_t nr = next[r];
      next[l] = nr;
      if (nr >= 0) prev[static_cast<std::size_t>(nr)] = e.left;
      push_pair(prev[l], e.left);
      push_pair(e.left, nr);
    }
    std::size_t write = 0;
    for (std::int32_t cur = 0; cur >= 0;
         cur = next[static_cast<std::size_t>(cur)]) {
      const auto ci = static_cast<std::size_t>(cur);
      if (write != ci) sym[write] = std::move(sym[ci]);
      ++write;
    }
    sym.resize(write);
  }
  for (const auto& s : sym) {
    const auto it = token_to_id_.find(s);
    if (it != token_to_id_.end()) {
      out->push_back(it->second);
      continue;
    }
    for (std::size_t off = 0; off < s.size();) {
      const Utf8Cp cp = DecodeUtf8(s, off);
      const auto byte_it =
          token_to_id_.find(std::string_view(s).substr(off, cp.len));
      if (byte_it != token_to_id_.end()) out->push_back(byte_it->second);
      off += cp.len;
    }
  }
}

void Tokenizer::EncodePlain(std::string_view text,
                            std::vector<std::int32_t>* out) const {
  DigitRunState digits;
  std::size_t pos = 0;
  std::unordered_map<std::string_view, std::vector<std::int32_t>> memo;
  while (pos < text.size()) {
    std::size_t end = TekkenNum3PieceEnd(text, pos, &digits);
    if (end <= pos) end = pos + DecodeUtf8(text, pos).len;
    const std::string_view piece = text.substr(pos, end - pos);
    pos = end;
    const bool memoize = piece.size() > 1 && piece.size() <= 64;
    if (memoize) {
      const auto found = memo.find(piece);
      if (found != memo.end()) {
        out->insert(out->end(), found->second.begin(), found->second.end());
        continue;
      }
    }
    const std::size_t first = out->size();
    EmitPiece(piece, out);
    if (memoize && memo.size() < 4096) {
      memo.emplace(piece, std::vector<std::int32_t>(out->begin() + first,
                                                    out->end()));
    }
  }
}

std::vector<std::int32_t> Tokenizer::Encode(std::string_view text) const {
  std::vector<std::int32_t> out;
  EncodePlain(text, &out);
  return out;
}

std::vector<std::int32_t> Tokenizer::EncodeWithSpecials(
    std::string_view text, std::span<const ContentSpan> literal,
    std::size_t base) const {
  std::vector<std::int32_t> out;
  std::size_t span = 0;
  std::size_t p = 0;
  std::size_t next = 0;
  while (p < text.size()) {
    std::int32_t hit = -1;
    for (const std::int32_t id :
         specials_by_byte_[static_cast<std::uint8_t>(text[p])]) {
      const std::string& s = tokens_[static_cast<std::size_t>(id)];
      if (text.compare(p, s.size(), s) == 0) {
        hit = id;
        break;
      }
    }
    if (hit >= 0) {
      const std::size_t at = base + p;
      while (next < literal.size() &&
             literal[next].offset + literal[next].size <= at) {
        ++next;
      }
      if (next < literal.size() &&
          literal[next].offset <
              at + tokens_[static_cast<std::size_t>(hit)].size()) {
        hit = -1;
      }
    }
    if (hit < 0) {
      ++p;
      continue;
    }
    EncodePlain(text.substr(span, p - span), &out);
    out.push_back(hit);
    p += tokens_[static_cast<std::size_t>(hit)].size();
    span = p;
  }
  EncodePlain(text.substr(span), &out);
  return out;
}

}  // namespace gufo::models::nemochonk
