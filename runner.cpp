#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/text.hpp>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "continuation_adapter.hpp"
#include "runtime/nemochonk_runtime.hpp"
#include "runtime/nemochonk_vision.hpp"
#include "text_contract.hpp"

namespace gufo::models::nemochonk {
namespace {

using namespace gufo::ext;

constexpr std::string_view kStateAbi = "nemochonk-gfx1151-state-v1";
constexpr std::uint32_t kDefaultContext = 32768;
constexpr std::size_t kBatchTransferStreams = 8;
constexpr std::uint32_t kDefaultMtpDrafts = 3;

std::size_t CacheCeilingBytes() {
  return std::max(HostSnapshotCeilingBytes(), HostSnapshotBudgetBytes());
}

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

constexpr const char* DenseQuantName(DenseQuantMode mode) noexcept {
  switch (mode) {
    case DenseQuantMode::kQ8:
      return "q8";
    case DenseQuantMode::kQ4:
      return "q4";
    case DenseQuantMode::kBf16:
    default:
      return "bf16";
  }
}

std::vector<std::uint8_t> CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::uint32_t max_context,
    DenseQuantMode dense_quant, std::string_view attention, bool use_mtp,
    KvCacheMode kv_cache) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "nemochonk disk cache requires an artifact fingerprint");
  }
  std::ostringstream id;
  id << "schema=gufo-text-continuation-v2\n"
     << "model_kind=nemochonk\n"
     << "artifact_id=" << ext::kGgufIdentityScheme << ':'
     << artifact_fingerprint << '\n'
     << "tokenizer=tekken-num3-v1\n"
     << "chat_template=mistral5-nemochonk-v1\n"
     << "state_abi=" << kStateAbi << '\n'
     << "payload_layout="
     << (kv_cache == KvCacheMode::kFp8
             ? "nemochonk-rocm-v3-fp8-mqa-idx-f32-gdp"
             : "nemochonk-rocm-v2-f16-mqa-idx-f32-gdp")
     << '\n'
     << "context_tokens=" << max_context << '\n';
  // Changed reduction order or equal-score selection can affect saved state.
  if (attention == "all" || attention == "wmma") {
    id << "attention_v3=" << attention << '\n';
  } else if (attention != "baseline") {
    id << "attention_v2=" << attention << '\n';
  }
  if (dense_quant != DenseQuantMode::kBf16) {
    id << "dense_quant=" << DenseQuantName(dense_quant) << '\n';
  }
  if (!use_mtp) id << "mtp=off\n";
  const std::string s = id.str();
  return {s.begin(), s.end()};
}

std::vector<std::uint8_t> ProcessIdentity(const void* model,
                                          std::uint32_t max_context) {
  std::ostringstream id;
  id << "schema=gufo-process-text-continuation-v1\n"
     << "model_instance=" << model << '\n'
     << "context_tokens=" << max_context << '\n';
  const std::string s = id.str();
  return {s.begin(), s.end()};
}

std::vector<TextRunnerToken> RunnerTokens(
    std::span<const std::int32_t> tokens) {
  std::vector<TextRunnerToken> out;
  out.reserve(tokens.size());
  for (const std::int32_t t : tokens) {
    if (t < 0) throw std::invalid_argument("nemochonk token ID is negative");
    out.push_back(static_cast<TextRunnerToken>(t));
  }
  return out;
}

std::vector<std::int32_t> EngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> out;
  out.reserve(tokens.size());
  for (const TextRunnerToken t : tokens) {
    if (t > static_cast<TextRunnerToken>(
                std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("nemochonk token ID exceeds int32 range");
    }
    out.push_back(static_cast<std::int32_t>(t));
  }
  return out;
}

std::string HexDigest(const std::array<std::uint8_t, 32>& digest) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(64, '0');
  for (std::size_t i = 0; i < 32; ++i) {
    out[2 * i] = kHex[digest[i] >> 4];
    out[2 * i + 1] = kHex[digest[i] & 0x0f];
  }
  return out;
}

class VisionCache {
public:
  static constexpr std::size_t kMaxEntries = 8;

  std::shared_ptr<const DeviceVisionRows> GetOrEncode(
      VisionEncoder& encoder, const std::string& key,
      const PreprocessedImage& img, std::string* error) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (auto it = map_.find(key); it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->second;
      }
    }
    std::shared_ptr<const DeviceVisionRows> encoded;
    {
      std::lock_guard<std::mutex> enc_lk(encode_mu_);
      encoded = encoder.Encode(img, error);
    }
    if (!encoded) return nullptr;
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (auto it = map_.find(key); it != map_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        return it->second->second;
      }
      lru_.emplace_front(key, encoded);
      map_[key] = lru_.begin();
      while (lru_.size() > kMaxEntries) {
        map_.erase(lru_.back().first);
        lru_.pop_back();
      }
    }
    return encoded;
  }

private:
  using Entry = std::pair<std::string, std::shared_ptr<const DeviceVisionRows>>;
  std::mutex mu_;
  std::mutex encode_mu_;
  std::list<Entry> lru_;
  std::unordered_map<std::string, std::list<Entry>::iterator> map_;
};

struct PreparedImageEntry {
  ImageSpan span;
  std::shared_ptr<const PreprocessedImage> pre;
  std::string digest_hex;
};

std::vector<std::uint8_t> BuildVisionIdentity(
    std::string_view vision_id,
    std::span<const PreparedImageEntry> entries) {
  std::ostringstream os;
  os << "vision=pixtral-v1\n"
     << "mmproj=" << vision_id << '\n';
  for (const auto& e : entries) {
    os << "img@" << e.span.first << "+" << e.span.count << "=" << e.digest_hex
       << '\n';
  }
  const std::string s = os.str();
  return {s.begin(), s.end()};
}

struct NemoChonkImageContext final : public TextPromptContext {
  std::string vision_identity;
  TextRunnerToken placeholder_id{0};
  std::vector<PreparedImageEntry> entries;

  void RebuildCacheIdentity() {
    cache_prefixes.clear();
    if (entries.empty()) {
      cache_identity.clear();
      return;
    }
    // Tokens before the first image have no vision identity, so pure-text
    // prefixes before an image still share checkpoints with text requests.
    cache_prefixes.push_back({entries.front().span.first, {}});
    for (std::size_t i = 0; i + 1 < entries.size(); ++i) {
      cache_prefixes.push_back(
          {entries[i + 1].span.first,
           BuildVisionIdentity(
               vision_identity,
               std::span<const PreparedImageEntry>(entries.data(), i + 1))});
    }
    cache_identity = BuildVisionIdentity(vision_identity, entries);
  }

  [[nodiscard]] std::shared_ptr<const TextPromptContext> Realigned(
      std::span<const TextRunnerToken> tokens, std::size_t common,
      std::size_t seam, std::size_t aligned_seam) const override {
    auto out = std::make_shared<NemoChonkImageContext>();
    out->vision_identity = vision_identity;
    out->placeholder_id = placeholder_id;
    out->entries.reserve(entries.size());

    std::size_t search_from = common;
    for (const auto& e : entries) {
      PreparedImageEntry moved = e;
      if (e.span.End() <= common) {
        // Before common: unchanged.
      } else if (e.span.first < common) {
        return nullptr;  // straddles common
      } else if (e.span.End() <= seam) {
        const auto pos = FindPlaceholderRun(tokens, search_from, placeholder_id,
                                            e.span.count);
        if (!pos.has_value() || *pos + e.span.count > aligned_seam) {
          return nullptr;
        }
        moved.span.first = *pos;
        search_from = *pos + e.span.count;
      } else if (e.span.first < seam) {
        return nullptr;  // straddles seam
      } else {
        moved.span.first = e.span.first - seam + aligned_seam;
      }
      out->entries.push_back(std::move(moved));
    }
    out->RebuildCacheIdentity();
    return out;
  }

  [[nodiscard]] std::size_t PrefillStop(std::size_t position,
                                        bool up) const override {
    for (const auto& e : entries) {
      if (e.span.first < position && position < e.span.End()) {
        return up ? e.span.End() : e.span.first;
      }
    }
    return position;
  }
};

class NemoChonkImageSource final : public ImageInputs {
public:
  NemoChonkImageSource(std::shared_ptr<VisionEncoder> vision,
                       std::shared_ptr<VisionCache> cache,
                       std::shared_ptr<const NemoChonkImageContext> ctx)
      : vision_(std::move(vision)),
        cache_(std::move(cache)),
        ctx_(std::move(ctx)),
        pinned_(ctx_->entries.size()) {
    spans_.reserve(ctx_->entries.size());
    for (const auto& e : ctx_->entries) spans_.push_back(e.span);
  }

  [[nodiscard]] std::span<const ImageSpan> Spans() const override {
    return spans_;
  }

  [[nodiscard]] const float* Embeddings(std::size_t index,
                                        std::string* error) override {
    if (index >= ctx_->entries.size()) {
      if (error) *error = "nemochonk vision: image span index out of range";
      return nullptr;
    }
    if (!pinned_[index]) {
      const auto& e = ctx_->entries[index];
      pinned_[index] =
          cache_->GetOrEncode(*vision_, e.digest_hex, *e.pre, error);
      if (!pinned_[index]) return nullptr;
    }
    return pinned_[index]->d_ptr;
  }

private:
  std::shared_ptr<VisionEncoder> vision_;
  std::shared_ptr<VisionCache> cache_;
  std::shared_ptr<const NemoChonkImageContext> ctx_;
  std::vector<ImageSpan> spans_;
  std::vector<std::shared_ptr<const DeviceVisionRows>> pinned_;
};

std::optional<std::filesystem::path> DiscoverMmproj(
    const std::filesystem::path& model_path) {
  std::error_code ec;
  const auto dir = model_path.parent_path();
  if (dir.empty() || !std::filesystem::is_directory(dir, ec)) {
    return std::nullopt;
  }
  std::vector<std::filesystem::path> matches;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    if (!entry.is_regular_file(ec)) continue;
    const std::string name = entry.path().filename().string();
    if (name.rfind("mmproj", 0) == 0 && name.size() > 5 &&
        name.compare(name.size() - 5, 5, ".gguf") == 0) {
      matches.push_back(entry.path());
    }
  }
  if (matches.size() == 1) return matches.front();
  return std::nullopt;
}

class NemoChonkRunnerState final : public TextRunnerState {
public:
  NemoChonkRunnerState(Session& session, cache::Adapter& adapter,
                       cache::Slot& slot)
      : session_(&session), adapter_(&adapter), slot_(&slot) {}

  void Invalidate() noexcept override {
    session_->SetImages(nullptr);
    image_ctx_.reset();
    const bool ok = adapter_->Invalidate(*slot_);
    position_ = ok ? 0 : session_->position();
    mtp_streak_ = 0;
  }

  [[nodiscard]] Session& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t pos) noexcept { position_ = pos; }
  [[nodiscard]] const std::shared_ptr<const NemoChonkImageContext>& image_ctx()
      const noexcept {
    return image_ctx_;
  }
  void set_image_ctx(std::shared_ptr<const NemoChonkImageContext> ctx) {
    image_ctx_ = std::move(ctx);
  }

  [[nodiscard]] std::uint32_t mtp_streak() const noexcept {
    return mtp_streak_;
  }
  void ObserveMtp(std::size_t proposed, std::size_t accepted) noexcept {
    if (proposed > 0 && accepted == proposed) {
      ++mtp_streak_;
    } else {
      mtp_streak_ = 0;
    }
  }

private:
  Session* session_{nullptr};
  cache::Adapter* adapter_{nullptr};
  cache::Slot* slot_{nullptr};
  std::shared_ptr<const NemoChonkImageContext> image_ctx_;
  std::size_t position_{0};
  std::uint32_t mtp_streak_{0};
};

NemoChonkRunnerState& RequireState(TextRunnerState& state) {
  auto* s = dynamic_cast<NemoChonkRunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not nemochonk");
  }
  return *s;
}

const NemoChonkRunnerState& RequireState(const TextRunnerState& state) {
  return RequireState(const_cast<TextRunnerState&>(state));
}

class NemoChonkTextRunner final : public HipTextModelRunner {
public:
  NemoChonkTextRunner(std::shared_ptr<Model> model,
                      std::shared_ptr<ForwardEngine> engine,
                      std::shared_ptr<VisionEncoder> vision,
                      std::string model_name, std::uint32_t max_context,
                      std::string artifact_fingerprint, std::size_t sessions,
                      bool use_mtp, std::uint32_t mtp_drafts, MtpPolicy mtp_policy,
                      std::string default_reasoning_effort,
                      std::string_view attention, KvCacheMode kv_cache_mode)
      : model_(std::move(model)),
        engine_(std::move(engine)),
        vision_(std::move(vision)),
        vision_cache_(std::make_shared<VisionCache>()),
        model_name_(std::move(model_name)),
        max_context_(max_context),
        sessions_(sessions),
        use_mtp_(use_mtp),
        mtp_drafts_(mtp_drafts),
        mtp_policy_(mtp_policy),
        kv_cache_mode_(kv_cache_mode),
        default_reasoning_effort_(std::move(default_reasoning_effort)),
        eos_id_(model_->tokenizer().eos()),
        tool_call_id_(model_->tokenizer().Find(NemoChonkTokens::kToolCallOpen)),
        img_id_(model_->tokenizer().Find(NemoChonkTokens::kImg)),
        img_end_id_(model_->tokenizer().Find(NemoChonkTokens::kImgEnd)) {
    const auto& tok = model_->tokenizer();
    for (std::int32_t id = 0; id < tok.size(); ++id) {
      if (tok.IsSpecial(id)) continue;
      const std::string s = tok.Decode(id);
      if (nl_id_ < 0 && s == "\n") nl_id_ = id;
      if (probe_alpha_id_ < 0 && s == "a") probe_alpha_id_ = id;
      if (nl_id_ >= 0 && probe_alpha_id_ >= 0) break;
    }
    component_identity_ =
        artifact_fingerprint.empty()
            ? ProcessIdentity(model_.get(), max_context_)
            : CompatibilityIdentity(artifact_fingerprint, max_context_,
                                    model_->dense_quant(), attention, use_mtp_,
                                    kv_cache_mode_);
  }

  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(kToolDialectId);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {NemoChonkTokens::kThinkOpen,
            NemoChonkTokens::kThinkClose,
            {NemoChonkTokens::kThinkClose}};
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t /*ram*/) const override {
    auto adapter = std::make_unique<ContinuationAdapter>(
        model_, engine_, max_context_, component_identity_, use_mtp_,
        kv_cache_mode_);
    return hip::CreateHipComponentCacheResources(
        std::move(adapter), ledger,
        {[] { return CacheCeilingBytes(); },
         [](std::string_view msg) { server::Logger::Warn("cache", msg); },
         [](std::string_view msg) { server::Logger::Info("cache", msg); },
         kBatchTransferStreams + sessions_});
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& nc = dynamic_cast<ContinuationAdapter&>(adapter);
    return std::make_unique<NemoChonkRunnerState>(nc.GetSession(slot), adapter,
                                                  slot);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& nc = RequireState(state);
    if (nc.session().position() != position) {
      throw std::logic_error("nemochonk component state position differs");
    }
    nc.set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_name_,
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = (vision_ != nullptr),
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_mtp_,
                .batched_multi_token_decode = false,
                .batched_multi_token_decode_max_width = 1,
                .prefix_reuse = true,
                .in_pass_checkpoint = false,
                .max_in_pass_checkpoints = 0,
            },
        .sampling_defaults = SamplingDefaults(),
        .scheduling = {.pass_tokens = Session::kPrefillMax,
                       .max_layer_groups = 1,
                       .max_yield_decode_width = 1},
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    const std::size_t total_weights =
        model_->weight_bytes() + (vision_ ? vision_->resident_bytes() : 0u);
    return {
        .resident_weights_bytes = total_weights,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = engine_->scratch_bytes(),
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = CacheCeilingBytes(),
        .requires_device_runtime_lock = true,
        .prompt_state_bytes_per_token = std::nullopt,
        .prompt_admission_budget_bytes = std::nullopt,
        .prompt_admission_available_bytes = {},
        .demand_mapped_state_bytes = std::nullopt,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->config().vocab_size, [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              DecodeToken(static_cast<std::int32_t>(id)),
              IsStopToken(static_cast<std::int32_t>(id))};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->config().vocab_size;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return RunnerTokens(model_->tokenizer().EncodeWithSpecials(text));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    auto prepared = PreparePrompt(request);
    if (!prepared) return std::nullopt;
    return std::move(prepared->tokens);
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    auto prepared = PreparePrompt(request);
    if (!prepared) return std::nullopt;
    return prepared->tokens.size();
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderChatPrompt(request, default_reasoning_effort_).prompt;
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return RenderChatPrompt(request, default_reasoning_effort_)
        .initial_output_state;
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& nc = RequireState(state);
    if (context == nullptr) {
      nc.set_image_ctx(nullptr);
      nc.session().SetImages(nullptr);
      return;
    }
    auto img_ctx =
        std::dynamic_pointer_cast<const NemoChonkImageContext>(context);
    if (!img_ctx || !vision_) {
      throw std::invalid_argument(
          "nemochonk: unsupported prompt context or vision encoder not loaded");
    }
    nc.set_image_ctx(img_ctx);
    nc.session().SetImages(std::make_shared<NemoChonkImageSource>(
        vision_, vision_cache_, std::move(img_ctx)));
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    const auto rendered = RenderChatPrompt(request, default_reasoning_effort_);
    ext::TextPreparedPrompt prepared;
    auto& tokens = prepared.tokens;
    const auto& tokenizer = model_->tokenizer();
    if (rendered.images.empty()) {
      AppendPromptSegment(rendered, tokenizer, 0, rendered.prompt.size(),
                          prepared);
      if (tokens.empty()) return std::nullopt;
      return prepared;
    }

    if (!vision_) {
      throw std::invalid_argument(
          "nemochonk: image input requires mmproj vision weights (--mmproj)");
    }
    if (img_id_ < 0 || img_end_id_ < 0) {
      throw std::runtime_error(
          "nemochonk: tokenizer missing [IMG] or [IMG_END] control tokens");
    }

    auto ctx = std::make_shared<NemoChonkImageContext>();
    ctx->vision_identity = vision_->identity();
    ctx->placeholder_id = static_cast<TextRunnerToken>(img_id_);

    std::size_t cursor = 0;
    for (const auto& img : rendered.images) {
      AppendPromptSegment(rendered, tokenizer, cursor, img.prompt_offset,
                          prepared);
      if (!img.bytes || img.bytes->empty()) {
        throw std::invalid_argument("nemochonk: empty image payload");
      }
      const bool low_detail =
          (img.detail == ChatMessage::ImageDetail::kLow);
      auto pre = std::make_shared<PreprocessedImage>(
          vision_->Preprocess(*img.bytes, low_detail));
      const std::size_t span_first = tokens.size();
      tokens.insert(tokens.end(), pre->token_count,
                    static_cast<TextRunnerToken>(img_id_));
      tokens.push_back(static_cast<TextRunnerToken>(img_end_id_));
      ctx->entries.push_back({.span = {span_first, pre->token_count},
                              .pre = pre,
                              .digest_hex = HexDigest(pre->digest)});
      cursor = img.prompt_offset + NemoChonkTokens::kImg.size();
    }
    AppendPromptSegment(rendered, tokenizer, cursor, rendered.prompt.size(),
                        prepared);
    if (tokens.empty()) return std::nullopt;
    ctx->RebuildCacheIdentity();
    prepared.context = std::move(ctx);
    return prepared;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const std::int32_t t : EngineTokens(tokens)) text += DecodeToken(t);
    return text;
  }

  void PreparePrefixReuse(TextRunnerState& state,
                          std::span<const TextRunnerToken> prefix)
      const override {
    auto& nc = RequireState(state);
    if (nc.position() != prefix.size()) {
      throw std::logic_error(
          "nemochonk reused prefix does not match checkpoint");
    }
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& nc = RequireState(state);
    if (offset != nc.position() || offset != nc.session().position()) {
      throw std::logic_error(
          "nemochonk prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("nemochonk prefill has no remaining input");
    }
    std::size_t end = offset + std::min<std::size_t>(
        {max_input_tokens, prompt.size() - offset, Session::kPrefillMax});
    if (const auto& img_ctx = nc.image_ctx()) {
      const std::size_t down = img_ctx->PrefillStop(end, false);
      if (down != end) {
        if (down > offset) {
          end = down;
        } else {
          end = std::min(prompt.size(), img_ctx->PrefillStop(end, true));
        }
      }
    }
    const std::size_t consumed = end - offset;
    const auto tokens = EngineTokens(prompt.subspan(offset, consumed));
    std::string error;
    if (!nc.session().Prompt(tokens, &error)) {
      throw std::runtime_error("nemochonk prefill failed: " + error);
    }
    nc.set_position(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = (offset + consumed == prompt.size())};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& nc = RequireState(state);
    if (nc.position() >= max_context_) return Stop();
    return Select(nc, sampler);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& nc = RequireState(state);
    if (nc.position() >= max_context_) return Stop();
    return Select(nc, sampler);
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& nc = RequireState(state);
    const std::int32_t tok = EngineTokens(std::span(&token, 1)).front();
    std::string error;
    if (!nc.session().Step(tok, &error)) {
      throw std::runtime_error("nemochonk decode failed: " + error);
    }
    nc.set_position(nc.session().position());
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& nc = RequireState(state);
    Session& session = nc.session();
    TextDecodeStep step;
    if (max_tokens == 0) return step;
    if (nc.position() >= max_context_) {
      step.stop = true;
      return step;
    }

    sampling::SamplerState work = sampler;
    bool anchor_vnl = false;
    TextDecodeSelection anchor = Select(nc, work, &anchor_vnl);
    if (anchor_vnl && nl_id_ >= 0) {
      sampler.Accept(static_cast<sampling::TokenId>(nl_id_));
    }
    const std::size_t room = std::min<std::size_t>(
        {max_tokens - 1, max_context_ - nc.position() - 1,
         Session::kVerifyMax - 1});

    std::vector<std::int32_t> proposals;
    if (!anchor.stop && room > 0 && use_mtp_ && mtp_drafts_ > 0 &&
        model_->has_mtp()) {
      std::string error;
      const std::uint32_t want =
          static_cast<std::uint32_t>(std::min<std::size_t>(mtp_drafts_, room));
      if (!session.DraftMtp(static_cast<std::int32_t>(anchor.token), want,
                            &proposals, &error, 0.50f, mtp_policy_)) {
        throw std::runtime_error("nemochonk MTP draft failed: " + error);
      }
    }

    if (anchor.stop || proposals.empty()) {
      step.stop = anchor.stop;
      if (anchor.stop) {
        step.terminal_logprobs = std::move(anchor.logprobs);
      } else {
        const auto tok = static_cast<std::int32_t>(anchor.token);
        step.selections.push_back(std::move(anchor));
        std::string error;
        if (!session.Step(tok, &error)) {
          throw std::runtime_error("nemochonk decode failed: " + error);
        }
        nc.set_position(session.position());
      }
      sampler.CopyDrawStateFrom(work);
      return step;
    }

    const auto anchor_tok = static_cast<std::int32_t>(anchor.token);
    work.Accept(anchor.token);
    step.selections.push_back(std::move(anchor));

    std::vector<std::int32_t> verify_tokens;
    verify_tokens.reserve(1 + proposals.size());
    verify_tokens.push_back(anchor_tok);
    verify_tokens.insert(verify_tokens.end(), proposals.begin(),
                         proposals.end());

    std::string error;
    if (!session.VerifyTokens(verify_tokens, &error)) {
      throw std::runtime_error("nemochonk verify failed: " + error);
    }

    std::uint32_t kept = 1;
    for (std::uint32_t i = 0; i < proposals.size(); ++i) {
      const auto logits = session.PassLogits(i);
      bool step_vnl = false;
      const auto token = SampleToken(work, logits, &step_vnl);
      if (step_vnl) {
        // Defer parallel `[TOOL_CALLS]` boundary across the synthetic `\n`
        // close to the next DecodeStep anchor so host `sampler` stays in sync.
        break;
      }
      if (nc.stop_at_eos() && IsStopToken(token)) {
        step.stop = true;
        step.terminal_logprobs = sampling::CollectLogprobs(
            logits, static_cast<TextRunnerToken>(token),
            sampler.config().logprobs);
        break;
      }
      if (token != proposals[i]) {
        work.DeferSample(static_cast<sampling::TokenId>(token));
        break;
      }
      auto logprobs = sampling::CollectLogprobs(
          logits, static_cast<TextRunnerToken>(token),
          sampler.config().logprobs);
      work.Accept(static_cast<sampling::TokenId>(token));
      ++kept;
      step.selections.push_back({.stop = false,
                                 .token = static_cast<TextRunnerToken>(token),
                                 .piece = DecodeToken(token),
                                 .logprobs = std::move(logprobs)});
    }

    if (!session.Keep(kept, &error)) {
      throw std::runtime_error("nemochonk Keep failed: " + error);
    }
    nc.set_position(session.position());
    nc.ObserveMtp(proposals.size(), kept - 1);
    sampler.CopyDrawStateFrom(work);
    step.draft_rounds = 1;
    step.draft_tokens = proposals.size();
    step.draft_accepted_tokens = kept - 1;
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireState(state).position();
  }

private:
  [[nodiscard]] std::string DecodeToken(std::int32_t token) const {
    if (tool_call_id_ >= 0 && token == tool_call_id_) {
      return std::string(kWireToolCallOpen);
    }
    return model_->tokenizer().Decode(token);
  }
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept {
    return token == eos_id_;
  }
  static TextDecodeSelection Stop() {
    TextDecodeSelection s;
    s.stop = true;
    return s;
  }
  // Mistral 5's native tool syntax (`[TOOL_CALLS]name[ARGS]{...}`) has no
  // closing delimiter after `}`, whereas Gufo's JsonConstraint::WithTools
  // requires non-empty `close` ("\n") and `block_close` ("\n") (with
  // `ends_output = true`). Right after a complete JSON arguments object,
  // detect the synthetic `\n` close boundary and let the model emit `</s>`
  // or a parallel `[TOOL_CALLS]` directly without ever forcing an OOD `\n`
  // into the GPU state!
  std::int32_t SampleToken(sampling::SamplerState& work,
                           std::span<const float> logits,
                           bool* consumed_virtual_nl = nullptr) const {
    if (consumed_virtual_nl) *consumed_virtual_nl = false;
    if (work.config().constraint != nullptr && nl_id_ >= 0 && eos_id_ >= 0 &&
        probe_alpha_id_ >= 0 &&
        !work.AllowsToken(static_cast<sampling::TokenId>(eos_id_)) &&
        work.AllowsToken(static_cast<sampling::TokenId>(nl_id_)) &&
        !work.AllowsToken(static_cast<sampling::TokenId>(probe_alpha_id_))) {
      const bool can_parallel_now =
          tool_call_id_ >= 0 &&
          work.AllowsToken(static_cast<sampling::TokenId>(tool_call_id_));
      sampling::SamplerState p1 = work;
      p1.Accept(static_cast<sampling::TokenId>(nl_id_));
      const bool can_stop_after_1 =
          p1.AllowsToken(static_cast<sampling::TokenId>(eos_id_));
      const bool can_parallel_after_1 =
          !can_parallel_now && tool_call_id_ >= 0 &&
          p1.AllowsToken(static_cast<sampling::TokenId>(tool_call_id_));
      bool can_stop_after_2 = false;
      if (!can_stop_after_1 &&
          p1.AllowsToken(static_cast<sampling::TokenId>(nl_id_))) {
        sampling::SamplerState p2 = p1;
        p2.Accept(static_cast<sampling::TokenId>(nl_id_));
        can_stop_after_2 =
            p2.AllowsToken(static_cast<sampling::TokenId>(eos_id_));
      }
      if (can_stop_after_1 || can_stop_after_2) {
        if (can_parallel_now &&
            logits[static_cast<std::size_t>(tool_call_id_)] >
                logits[static_cast<std::size_t>(eos_id_)]) {
          return tool_call_id_;
        }
        if (can_parallel_after_1 &&
            logits[static_cast<std::size_t>(tool_call_id_)] >
                logits[static_cast<std::size_t>(eos_id_)]) {
          work = std::move(p1);
          if (consumed_virtual_nl) *consumed_virtual_nl = true;
          return tool_call_id_;
        }
        return eos_id_;
      }
    }
    return static_cast<std::int32_t>(work.Sample(logits));
  }

  TextDecodeSelection Select(NemoChonkRunnerState& nc,
                             sampling::SamplerState& sampler,
                             bool* consumed_virtual_nl = nullptr) const {
    const auto& logits = nc.session().LastLogits();
    if (logits.size() != model_->config().vocab_size) {
      throw std::runtime_error("nemochonk token selection has no logits");
    }
    const auto token = SampleToken(sampler, logits, consumed_virtual_nl);
    const bool stop = nc.stop_at_eos() && IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : DecodeToken(token),
            .logprobs = sampling::CollectLogprobs(
                logits, static_cast<TextRunnerToken>(token),
                sampler.config().logprobs)};
  }

  std::shared_ptr<Model> model_;
  std::shared_ptr<ForwardEngine> engine_;
  std::shared_ptr<VisionEncoder> vision_;
  std::shared_ptr<VisionCache> vision_cache_;
  std::string model_name_;
  std::uint32_t max_context_;
  std::size_t sessions_;
  bool use_mtp_;
  std::uint32_t mtp_drafts_;
  MtpPolicy mtp_policy_;
  KvCacheMode kv_cache_mode_{KvCacheMode::kFp8};
  std::string default_reasoning_effort_;
  std::int32_t eos_id_;
  std::int32_t tool_call_id_{-1};
  std::int32_t img_id_{-1};
  std::int32_t img_end_id_{-1};
  std::int32_t nl_id_{-1};
  std::int32_t probe_alpha_id_{-1};
  cache::Identity component_identity_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateNemoChonkTextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto set_error = [&](std::string msg) {
    if (error != nullptr) *error = std::move(msg);
  };
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      options.speculative.backend != ext::TextSpeculativeBackend::kMtp) {
    set_error(
        "nemochonk uses its embedded MTP layer (blk.40): pass --speculative "
        "mtp");
    return nullptr;
  }
  if (options.session_count == 0) {
    set_error("HTTP session count must be at least one");
    return nullptr;
  }

  std::int64_t mtp_drafts_opt = kDefaultMtpDrafts;
  if (const auto* val = ext::FindOption<std::int64_t>(
          options.provider_options, "--mtp-drafts")) {
    mtp_drafts_opt = *val;
  }
  if (mtp_drafts_opt < 1 ||
      mtp_drafts_opt >= static_cast<std::int64_t>(Session::kVerifyMax)) {
    set_error("--mtp-drafts must be 1 to 7");
    return nullptr;
  }

  MtpPolicy mtp_policy = MtpPolicy::kClassic;
  if (const auto* val = ext::FindOption<std::string>(options.provider_options,
                                                     "--mtp-policy")) {
    if (*val == "conservative") {
      mtp_policy = MtpPolicy::kConservative;
    } else if (*val == "cost") {
      mtp_policy = MtpPolicy::kCost;
    } else if (*val != "classic") {
      set_error("--mtp-policy must be classic, conservative, or cost");
      return nullptr;
    }
  }

  std::string effort_opt = "high";
  if (const auto* val = ext::FindOption<std::string>(options.provider_options,
                                                     "--reasoning-effort")) {
    if (*val != "low" && *val != "high" && *val != "max") {
      set_error("--reasoning-effort must be low, high, or max");
      return nullptr;
    }
    effort_opt = *val;
  }

  std::string attention_name = "baseline";
  if (const auto* val = ext::FindOption<std::string>(options.provider_options,
                                                     "--nemochonk-attention"))
    attention_name = *val;
  const auto attention = ParseAttention(attention_name);
  if (!attention) {
    set_error("--nemochonk-attention must be baseline, topk, tiled, paired, wmma, or all");
    return nullptr;
  }

  KvCacheMode kv_cache_opt = KvCacheMode::kFp8;
  if (const auto* val = ext::FindOption<std::string>(options.provider_options,
                                                     "--kv-cache")) {
    if (*val == "fp8") {
      kv_cache_opt = KvCacheMode::kFp8;
    } else if (*val == "fp16") {
      kv_cache_opt = KvCacheMode::kFp16;
    } else {
      set_error("--kv-cache must be fp8 or fp16");
      return nullptr;
    }
  }

  DenseQuantMode dense_quant_opt = DenseQuantMode::kBf16;
  if (const auto* val = ext::FindOption<std::string>(options.provider_options,
                                                     "--dense-quant")) {
    if (*val == "bf16") {
      dense_quant_opt = DenseQuantMode::kBf16;
    } else if (*val == "q8") {
      dense_quant_opt = DenseQuantMode::kQ8;
    } else if (*val == "q4") {
      dense_quant_opt = DenseQuantMode::kQ4;
    } else {
      set_error("--dense-quant must be bf16, q8, or q4");
      return nullptr;
    }
  }

  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string open_err;
    core::GgufOpenOptions opts{};
    opts.allow_unsized_tensors = true;
    auto owner = core::GgufReader::OpenFile(options.model_path, &open_err, opts);
    if (!owner) {
      set_error("Failed to open GGUF: " + open_err);
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(owner));
  }

  const bool use_mtp =
      options.speculative.backend == ext::TextSpeculativeBackend::kMtp;

  std::string load_err;
  auto loaded = Model::Load(options.model_path, &load_err, dense_quant_opt,
                            Model::kDefaultMtpDraftVocab, use_mtp);
  if (!loaded) {
    set_error("Failed to load nemochonk: " + load_err);
    return nullptr;
  }
  std::shared_ptr<Model> model(std::move(loaded));

  if (use_mtp && !model->has_mtp()) {
    set_error(
        "nemochonk: --speculative mtp requested, but GGUF has no blk.40 MTP "
        "weights");
    return nullptr;
  }

  std::uint32_t max_context = options.max_context;
  if (max_context == 0) {
    max_context = std::min<std::uint32_t>(model->config().context_length,
                                          kDefaultContext);
  }
  if (max_context < 2 || max_context > model->config().context_length) {
    set_error("nemochonk context out of range");
    return nullptr;
  }

  auto engine_unique = ForwardEngine::Create(*model, max_context, &load_err, *attention);
  if (!engine_unique) {
    set_error("Failed to initialize nemochonk engine: " + load_err);
    return nullptr;
  }
  std::shared_ptr<ForwardEngine> engine(std::move(engine_unique));

  std::shared_ptr<VisionEncoder> vision;
  if (!options.vision_model_path.empty()) {
    std::string vis_err;
    auto enc = VisionEncoder::Load(options.vision_model_path,
                                   model->config().d_model, &vis_err);
    if (!enc) {
      set_error("Failed to load nemochonk mmproj: " + vis_err);
      return nullptr;
    }
    vision = std::shared_ptr<VisionEncoder>(std::move(enc));
  } else if (auto auto_mmproj = DiscoverMmproj(options.model_path)) {
    std::string vis_err;
    auto enc =
        VisionEncoder::Load(*auto_mmproj, model->config().d_model, &vis_err);
    if (enc) {
      vision = std::shared_ptr<VisionEncoder>(std::move(enc));
    } else {
      server::Logger::Warn("loader", "event=nemochonk_mmproj_skipped path=" +
                                         auto_mmproj->string() +
                                         " reason=" + vis_err);
    }
  }

  std::string model_fingerprint = options.disk_cache.model_artifact_fingerprint;
  try {
    if (!options.disk_cache.directory.empty() && model_fingerprint.empty()) {
      model_fingerprint = core::GgufIdentityHex(*reader);
    }
    const std::string name(
        reader->GetMetadataString("general.name")
            .value_or("NemoChonk-Nano-95B-A7B-Preview"));
    server::Logger::Info(
        "loader", "event=nemochonk_loaded resident_bytes=" +
                      std::to_string(model->weight_bytes() +
                                     (vision ? vision->resident_bytes() : 0u)) +
                      " dense_quant=" + DenseQuantName(model->dense_quant()) +
                      " attention=" + attention_name +
                      " kv_cache=" + KvCacheModeName(kv_cache_opt) +
                      " context=" + std::to_string(max_context) +
                      " mtp=" + (use_mtp ? "on" : "off") +
                      " mtp_drafts=" +
                      std::to_string(use_mtp ? mtp_drafts_opt : 0) +
                      " mtp_policy=" +
                      (mtp_policy == MtpPolicy::kClassic
                           ? "classic"
                           : (mtp_policy == MtpPolicy::kConservative
                                  ? "conservative"
                                  : "cost")) +
                      " vision=" + (vision ? "on" : "off") +
                      " vision_bytes=" +
                      std::to_string(vision ? vision->resident_bytes() : 0u));
    return std::make_shared<NemoChonkTextRunner>(
        std::move(model), std::move(engine), std::move(vision), name,
        max_context, std::move(model_fingerprint), options.session_count,
        use_mtp, static_cast<std::uint32_t>(mtp_drafts_opt), mtp_policy,
        std::move(effort_opt), attention_name, kv_cache_opt);
  } catch (const std::exception& e) {
    set_error(std::string("nemochonk runner init failed: ") + e.what());
    return nullptr;
  }
}

}  // namespace gufo::models::nemochonk
