#include "continuation_adapter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <gufo/ext/snapshot_copy.hpp>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace gufo::models::nemochonk {
namespace {

using cache::Rows;
using cache::TransferResult;

void Check(hipError_t result) {
  if (result != hipSuccess) throw std::runtime_error(hipGetErrorString(result));
}

constexpr Rows kTokenChunkRows = 2048;
constexpr Rows kKvChunkRows = 256;

struct Metadata {
  std::uint32_t version{2};
  std::uint32_t position{0};
  std::uint32_t mtp_position{0};
};
static_assert(std::is_trivially_copyable_v<Metadata>);

bool IsMtpPart(ContinuationPart part) noexcept {
  return part == ContinuationPart::kMtpKRows ||
         part == ContinuationPart::kMtpVRows ||
         part == ContinuationPart::kMtpKvRows ||
         part == ContinuationPart::kMtpIdxKRows;
}

using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;

bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier) return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}

std::size_t Align256(std::size_t n) noexcept {
  return (n + 255u) & ~std::size_t{255u};
}

}  // namespace

class ContinuationAdapter::State final : public cache::Slot {
public:
  State(ContinuationAdapter& adapter, cache::MutationGuard& guard,
        std::unique_ptr<Session> session)
      : adapter(adapter), guard(guard), session(std::move(session)) {
    this->session->SetWriteHook(&State::OnWrite, this);
  }

  ~State() override {
    for (const auto& job : jobs) (void)job->Wait();
    BeforeRelease();
    session->SetWriteHook(nullptr, nullptr);
  }

  [[nodiscard]] Rows Tokens() const { return session->position(); }
  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring && !failed;
  }

  void RequireIdle() const {
    if (!IsValid() || pending) {
      throw std::logic_error("nemochonk slot is not ready for execution");
    }
  }

  static void OnWrite(void* data, bool is_mtp, std::uint32_t first,
                      std::uint32_t end) {
    static_cast<State*>(data)->BeforeWrite(is_mtp, first, end);
  }

  void BeforeWrite(bool is_mtp, Rows first, Rows end) {
    if (restoring || failed || pending) {
      throw std::logic_error("nemochonk slot is not ready for mutation");
    }
    if (first >= end) return;
    for (const auto& c : adapter.components_) {
      if (cache::HasRows(c.descriptor.kind) && IsMtpPart(c.part) == is_mtp) {
        guard.BeforeOverwrite(c.descriptor.id, first, end);
      }
    }
  }

  void GuardAll() {
    for (const auto& c : adapter.components_) {
      if (cache::HasRows(c.descriptor.kind)) {
        guard.BeforeOverwrite(c.descriptor.id, 0, adapter.context_ + 1);
      }
    }
  }

  void BeforeRelease() noexcept {
    for (const auto& c : adapter.components_) {
      if (cache::HasRows(c.descriptor.kind)) {
        guard.BeforeRelease(c.descriptor.id, 0, adapter.context_ + 1);
      }
    }
  }

  struct Job {
    State* owner;
    bool load;
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;

    bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result || completion->Ready();
    }
    TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed) owner->failed = true;
        --owner->pending;
      }
      return *result;
    }
  };

  class Signal final : public cache::CompletionSignal {
  public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }

  private:
    std::shared_ptr<Job> job_;
  };

  ContinuationAdapter& adapter;
  cache::MutationGuard& guard;
  std::unique_ptr<Session> session;
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;

  std::int32_t* restore_tokens{nullptr};
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
  Metadata metadata{};
};

ContinuationAdapter::ContinuationAdapter(std::shared_ptr<Model> model,
                                         std::shared_ptr<ForwardEngine> engine,
                                         std::uint32_t context,
                                         cache::Identity identity,
                                         bool enable_mtp,
                                         KvCacheMode kv_cache_mode)
    : model_(std::move(model)),
      engine_(std::move(engine)),
      context_(context),
      enable_mtp_(enable_mtp && model_ && model_->has_mtp()),
      kv_cache_mode_(kv_cache_mode),
      identity_(std::move(identity)) {
  if (!model_ || !engine_ || identity_.empty() || context < 2) {
    throw std::invalid_argument("invalid nemochonk adapter configuration");
  }

  const Config& cfg = model_->config();
  const auto add = [&](ContinuationPart part, std::uint32_t mqa_idx,
                       cache::ComponentDescriptor d) {
    d.id = {static_cast<std::uint32_t>(components_.size() + 1)};
    d.layout_version = (kv_cache_mode_ == KvCacheMode::kFp8) ? 4u : 3u;
    components_.push_back({d, part, mqa_idx});
  };

  add(ContinuationPart::kTokens, 0,
      {.id = {},
       .kind = cache::ComponentKind::kAppendRows,
       .row_bytes = sizeof(std::int32_t),
       .rows_per_chunk = kTokenChunkRows});

  if (kv_cache_mode_ == KvCacheMode::kFp8) {
    for (std::uint32_t m = 0; m < cfg.n_mqa_layers; ++m) {
      add(ContinuationPart::kMqaKvRows, m,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = kernels::kFp8KvRowBytes,
           .rows_per_chunk = kKvChunkRows});
      add(ContinuationPart::kMqaIdxKRows, m,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = kernels::kFp8IdxRowBytes,
           .rows_per_chunk = kKvChunkRows});
    }
    if (enable_mtp_) {
      add(ContinuationPart::kMtpKvRows, 0,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = kernels::kFp8KvRowBytes,
           .rows_per_chunk = kKvChunkRows});
      add(ContinuationPart::kMtpIdxKRows, 0,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = kernels::kFp8IdxRowBytes,
           .rows_per_chunk = kKvChunkRows});
    }
  } else {
    const std::size_t kv_row_bytes =
        static_cast<std::size_t>(cfg.head_dim) * sizeof(std::uint16_t);
    const std::size_t idx_row_bytes =
        static_cast<std::size_t>(cfg.indexer_head_size) * sizeof(std::uint16_t);

    for (std::uint32_t m = 0; m < cfg.n_mqa_layers; ++m) {
      add(ContinuationPart::kMqaKRows, m,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = kv_row_bytes,
           .rows_per_chunk = kKvChunkRows});
      add(ContinuationPart::kMqaVRows, m,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = kv_row_bytes,
           .rows_per_chunk = kKvChunkRows});
      add(ContinuationPart::kMqaIdxKRows, m,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = idx_row_bytes,
           .rows_per_chunk = kKvChunkRows});
    }

    if (enable_mtp_) {
      add(ContinuationPart::kMtpKRows, 0,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = kv_row_bytes,
           .rows_per_chunk = kKvChunkRows});
      add(ContinuationPart::kMtpVRows, 0,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = kv_row_bytes,
           .rows_per_chunk = kKvChunkRows});
      add(ContinuationPart::kMtpIdxKRows, 0,
          {.id = {},
           .kind = cache::ComponentKind::kAppendRows,
           .row_bytes = idx_row_bytes,
           .rows_per_chunk = kKvChunkRows});
    }
  }

  const std::size_t conv_bytes = Align256(
      static_cast<std::size_t>(cfg.ssm_conv_kernel - 1) * cfg.GdpChannels() *
      sizeof(float));
  const std::size_t ssm_bytes = Align256(
      static_cast<std::size_t>(cfg.ssm_n_group) * cfg.ssm_d_state *
      cfg.ssm_v_head_dim * sizeof(float));
  const std::size_t gdp_arena_bytes = cfg.n_gdp_layers * (conv_bytes + ssm_bytes);
  const std::size_t last_h_bytes =
      static_cast<std::size_t>(cfg.d_model) * sizeof(float);

  add(ContinuationPart::kGdpState, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = gdp_arena_bytes + last_h_bytes});
  add(ContinuationPart::kLogits, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = static_cast<std::size_t>(cfg.vocab_size) * sizeof(float)});
  add(ContinuationPart::kMetadata, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = sizeof(Metadata)});

  for (const auto& c : components_) descriptors_.push_back(c.descriptor);

  const auto put = [&](std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) {
      identity_.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
  };
  put(kv_cache_mode_ == KvCacheMode::kFp8 ? 4u : 3u);  // Component layout version
  put(enable_mtp_ ? 1u : 0u);
  put(context);
}

ContinuationAdapter::~ContinuationAdapter() = default;

ContinuationAdapter::State& ContinuationAdapter::As(cache::Slot& slot) const {
  auto& state = dynamic_cast<State&>(slot);
  if (&state.adapter != this) {
    throw std::invalid_argument("slot belongs to another nemochonk adapter");
  }
  return state;
}

const ContinuationAdapter::State& ContinuationAdapter::As(
    const cache::Slot& slot) const {
  return As(const_cast<cache::Slot&>(slot));
}

const ContinuationComponent& ContinuationAdapter::Component(
    cache::ComponentId id) const {
  if (!id.value || id.value > components_.size()) {
    throw std::invalid_argument("invalid nemochonk component ID");
  }
  return components_[id.value - 1];
}

Session& ContinuationAdapter::GetSession(cache::Slot& slot) {
  auto& state = As(slot);
  state.RequireIdle();
  return *state.session;
}

std::vector<cache::ComponentPosition> ContinuationAdapter::PositionsAt(
    Rows tokens) const {
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& c : components_) {
    const Rows valid =
        IsMtpPart(c.part) ? (tokens > 0 ? tokens - 1 : 0) : tokens;
    positions.push_back({c.descriptor.id, valid});
  }
  return positions;
}

Rows ContinuationAdapter::ComponentRows(const State& state,
                                        const ContinuationComponent& c) const {
  const Rows tokens = state.Tokens();
  if (IsMtpPart(c.part)) return tokens > 0 ? (tokens - 1) : 0;
  return tokens;
}

std::vector<cache::BackingClass> ContinuationAdapter::BackingPlan(
    std::size_t ram) const {
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header) return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks) return {};
  return {{page, blocks, header + blocks * per_block}};
}

cache::Capabilities ContinuationAdapter::GetCapabilities() const {
  return {.continuation = true, .persistent_encoding = true};
}

std::span<const cache::ComponentDescriptor> ContinuationAdapter::Components()
    const {
  return descriptors_;
}

cache::Identity ContinuationAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<cache::Slot> ContinuationAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::string error;
  auto session =
      Session::Create(*model_, engine_, context_, enable_mtp_, &error,
                      kv_cache_mode_);
  if (!session) throw std::runtime_error(error);
  return std::make_unique<State>(*this, guard, std::move(session));
}

std::vector<cache::ComponentPosition> ContinuationAdapter::Positions(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  if (!state.IsValid()) {
    throw std::logic_error("cannot query an invalid nemochonk slot");
  }
  const Rows tokens = state.Tokens();
  if (enable_mtp_ && tokens > 0 &&
      state.session->mtp_position() != tokens - 1) {
    throw std::logic_error("nemochonk MTP position out of sync with trunk");
  }
  return PositionsAt(tokens);
}

std::vector<Rows> ContinuationAdapter::PlanPrefill(const cache::Slot& slot,
                                                   Rows first, Rows end) const {
  const auto& state = As(slot);
  if (!state.IsValid() || first > end || end > context_) {
    throw std::invalid_argument("invalid nemochonk prefill plan");
  }
  constexpr Rows kPass = Session::kPrefillMax;
  std::vector<Rows> result;
  while (first < end) {
    first += std::min<Rows>(end - first, kPass);
    result.push_back(first);
  }
  return result;
}

void* ContinuationAdapter::RowBasePtr(State& state,
                                      const ContinuationComponent& c) const {
  auto& raw = state.session->raw_state();
  switch (c.part) {
    case ContinuationPart::kTokens:
      return state.restore_tokens;
    case ContinuationPart::kMqaKRows:
      return raw.k_cache[c.mqa_index];
    case ContinuationPart::kMqaVRows:
      return raw.v_cache[c.mqa_index];
    case ContinuationPart::kMqaKvRows:
      return raw.kv_cache_fp8[c.mqa_index];
    case ContinuationPart::kMqaIdxKRows:
      return (kv_cache_mode_ == KvCacheMode::kFp8)
                 ? static_cast<void*>(raw.idx_k_cache_fp8[c.mqa_index])
                 : static_cast<void*>(raw.idx_k_cache[c.mqa_index]);
    case ContinuationPart::kMtpKRows:
      return raw.mtp_k_cache;
    case ContinuationPart::kMtpVRows:
      return raw.mtp_v_cache;
    case ContinuationPart::kMtpKvRows:
      return raw.mtp_kv_cache_fp8;
    case ContinuationPart::kMtpIdxKRows:
      return (kv_cache_mode_ == KvCacheMode::kFp8)
                 ? static_cast<void*>(raw.mtp_idx_k_cache_fp8)
                 : static_cast<void*>(raw.mtp_idx_k_cache);
    default:
      return nullptr;
  }
}

const void* ContinuationAdapter::RowBasePtr(
    const State& state, const ContinuationComponent& c) const {
  const auto& raw = state.session->raw_state();
  switch (c.part) {
    case ContinuationPart::kTokens:
      return state.session->History().data();
    case ContinuationPart::kMqaKRows:
      return raw.k_cache[c.mqa_index];
    case ContinuationPart::kMqaVRows:
      return raw.v_cache[c.mqa_index];
    case ContinuationPart::kMqaKvRows:
      return raw.kv_cache_fp8[c.mqa_index];
    case ContinuationPart::kMqaIdxKRows:
      return (kv_cache_mode_ == KvCacheMode::kFp8)
                 ? static_cast<const void*>(raw.idx_k_cache_fp8[c.mqa_index])
                 : static_cast<const void*>(raw.idx_k_cache[c.mqa_index]);
    case ContinuationPart::kMtpKRows:
      return raw.mtp_k_cache;
    case ContinuationPart::kMtpVRows:
      return raw.mtp_v_cache;
    case ContinuationPart::kMtpKvRows:
      return raw.mtp_kv_cache_fp8;
    case ContinuationPart::kMtpIdxKRows:
      return (kv_cache_mode_ == KvCacheMode::kFp8)
                 ? static_cast<const void*>(raw.mtp_idx_k_cache_fp8)
                 : static_cast<const void*>(raw.mtp_idx_k_cache);
    default:
      return nullptr;
  }
}

std::vector<ContinuationAdapter::Piece> ContinuationAdapter::PrivateRegion(
    State& state, const ContinuationComponent& c) const {
  const Config& cfg = model_->config();
  const auto total = c.descriptor.state_bytes;
  std::vector<Piece> pieces;
  std::size_t offset = 0;
  const auto add = [&](void* pointer, std::size_t bytes, bool host = false) {
    pieces.push_back({pointer, offset, bytes, host});
    offset += bytes;
  };

  switch (c.part) {
    case ContinuationPart::kGdpState: {
      auto& raw = state.session->raw_state();
      add(raw.gdp_arena, raw.gdp_arena_bytes, false);
      add(raw.last_hidden,
          static_cast<std::size_t>(cfg.d_model) * sizeof(float), false);
      break;
    }
    case ContinuationPart::kLogits: {
      auto& logits = state.session->LastLogits();
      if (logits.size() != cfg.vocab_size) logits.assign(cfg.vocab_size, 0.0f);
      add(logits.data(), total, true);
      break;
    }
    case ContinuationPart::kMetadata:
      add(&state.metadata, total, true);
      break;
    default:
      throw std::invalid_argument("component is not private state");
  }
  if (offset != total) {
    throw std::logic_error("nemochonk private state differs from layout");
  }
  return pieces;
}

cache::Completion ContinuationAdapter::Transfer(
    State& state, bool load, cache::Stream& stream,
    const std::function<void(gufo::hip::TransferStream&)>& submit) {
  auto& hip_stream = dynamic_cast<gufo::hip::TransferStream&>(stream);
  if (!load) Check(hipStreamSynchronize(state.session->stream()));
  auto job = std::make_shared<State::Job>();
  job->owner = &state;
  job->load = load;
  auto signal = std::make_unique<State::Signal>(job);
  {
    const std::lock_guard lock(state.jobs_mutex);
    std::erase_if(state.jobs,
                  [](const auto& previous) { return previous->Settled(); });
    state.jobs.push_back(job);
  }
  ++state.pending;
  try {
    submit(hip_stream);
    job->completion.emplace(hip_stream.Complete());
  } catch (...) {
    (void)hip_stream.Synchronize();
    job->result = TransferResult::kFailed;
    --state.pending;
    if (load) state.failed = true;
    throw;
  }
  return cache::Completion(std::move(signal));
}

void ContinuationAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (state.restoring || state.failed || state.pending) {
    throw std::logic_error(
        "reset failed restores and settle transfers before BeginRestore");
  }
  if (positions.size() != descriptors_.size()) {
    throw std::invalid_argument("incomplete nemochonk restore positions");
  }
  std::vector<cache::ComponentPosition> ordered;
  ordered.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) !=
        1) {
      throw std::invalid_argument("missing or duplicate nemochonk frontier");
    }
    ordered.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const auto n = ordered.front().valid_rows;
  if (!n || n >= context_ || ordered != PositionsAt(n)) {
    throw std::invalid_argument("inconsistent nemochonk component frontiers");
  }
  Check(hipStreamSynchronize(state.session->stream()));
  state.GuardAll();
  state.restore_tokens =
      state.session->BeginRestore(static_cast<std::uint32_t>(n));
  state.expected = std::move(ordered);
  state.coverage.assign(descriptors_.size(), {});
  state.metadata = {};
  state.restoring = true;
}

cache::Completion ContinuationAdapter::CopyRowsOut(const cache::Slot& slot,
                                                   cache::ComponentId id,
                                                   Rows first, Rows end,
                                                   std::span<std::byte> bytes,
                                                   cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  const auto& c = Component(id);
  if (!state.IsValid()) {
    throw std::logic_error("cannot read an invalid nemochonk slot");
  }
  const auto row = c.descriptor.row_bytes;
  if (!cache::HasRows(c.descriptor.kind) || first > end ||
      end > ComponentRows(state, c) || bytes.size() != (end - first) * row) {
    throw std::invalid_argument("invalid nemochonk row capture");
  }
  const std::byte* source = nullptr;
  if (!bytes.empty()) {
    source = static_cast<const std::byte*>(
                 RowBasePtr(static_cast<const State&>(state), c)) +
             first * row;
  }
  return Transfer(state, false, stream,
                  [&](gufo::hip::TransferStream& transfer) {
                    if (bytes.empty()) return;
                    if (c.part == ContinuationPart::kTokens) {
                      std::memcpy(bytes.data(), source, bytes.size());
                    } else {
                      Check(hip::CopySnapshotToHost(
                          bytes.data(), source, bytes.size(),
                          transfer.Native()));
                    }
                  });
}

std::span<const std::byte> ContinuationAdapter::BorrowRowsView(
    const cache::Slot& slot, cache::ComponentId id, Rows first,
    Rows end) const {
  const auto& state = As(slot);
  const auto& c = Component(id);
  if (c.part == ContinuationPart::kTokens || !cache::HasRows(c.descriptor.kind))
    return {};
  if (!state.IsValid() || first >= end || end > ComponentRows(state, c)) {
    throw std::invalid_argument("invalid nemochonk borrowed range");
  }
  const auto row = c.descriptor.row_bytes;
  const void* base = RowBasePtr(state, c);
  return {static_cast<const std::byte*>(base) + first * row,
          (end - first) * row};
}

cache::Completion ContinuationAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("nemochonk load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    const auto row = c.descriptor.row_bytes;
    if (!cache::HasRows(c.descriptor.kind) || first > end ||
        end > state.expected[id.value - 1].valid_rows ||
        bytes.size() != (end - first) * row) {
      throw std::invalid_argument("invalid nemochonk row restore");
    }
    std::byte* destination = nullptr;
    if (!bytes.empty()) {
      destination =
          static_cast<std::byte*>(RowBasePtr(state, c)) + first * row;
    }
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(first * row, end * row);
    }
    return Transfer(state, true, stream,
                    [&](gufo::hip::TransferStream& transfer) {
                      if (bytes.empty()) return;
                      if (c.part == ContinuationPart::kTokens) {
                        std::memcpy(destination, bytes.data(), bytes.size());
                      } else {
                        Check(hip::CopySnapshotToDevice(
                            destination, bytes.data(), bytes.size(),
                            transfer.Native()));
                      }
                    });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion ContinuationAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    throw std::invalid_argument("incorrect nemochonk private buffer size");
  }
  return CapturePrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  if (!state.IsValid() || state.Tokens() == 0) {
    throw std::logic_error("cannot capture an empty or invalid nemochonk slot");
  }
  const auto& c = Component(id);
  const auto total = c.descriptor.state_bytes;
  if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
      offset > total || bytes.size() > total - offset) {
    throw std::invalid_argument("invalid nemochonk private piece");
  }
  Metadata metadata{.version = Metadata{}.version,
                    .position = static_cast<std::uint32_t>(state.Tokens()),
                    .mtp_position = state.session->mtp_position()};
  auto pieces = PrivateRegion(state, c);
  if (c.part == ContinuationPart::kMetadata) {
    pieces = {{&metadata, 0, total, true}};
  }
  return Transfer(
      state, false, stream, [&](gufo::hip::TransferStream& transfer) {
        for (const auto& piece : pieces) {
          const auto first = std::max(offset, piece.offset);
          const auto end =
              std::min(offset + bytes.size(), piece.offset + piece.bytes);
          if (first >= end) continue;
          const auto* source = static_cast<const std::byte*>(piece.pointer) +
                               first - piece.offset;
          auto* destination = bytes.data() + first - offset;
          if (piece.host) {
            std::memcpy(destination, source, end - first);
          } else {
            Check(hip::CopySnapshotToHost(destination, source, end - first,
                                          transfer.Native()));
          }
        }
      });
}

cache::Completion ContinuationAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    As(slot).failed = true;
    throw std::invalid_argument("incorrect nemochonk private buffer size");
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("nemochonk load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    const auto total = c.descriptor.state_bytes;
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
        offset > total || bytes.size() > total - offset) {
      throw std::invalid_argument("invalid nemochonk private piece");
    }
    const auto pieces = PrivateRegion(state, c);
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(offset, offset + bytes.size());
    }
    return Transfer(
        state, true, stream, [&](gufo::hip::TransferStream& transfer) {
          for (const auto& piece : pieces) {
            const auto first = std::max(offset, piece.offset);
            const auto end =
                std::min(offset + bytes.size(), piece.offset + piece.bytes);
            if (first >= end) continue;
            auto* destination = static_cast<std::byte*>(piece.pointer) + first -
                                piece.offset;
            const auto* source = bytes.data() + first - offset;
            if (piece.host) {
              std::memcpy(destination, source, end - first);
            } else {
              Check(hip::CopySnapshotToDevice(destination, source, end - first,
                                              transfer.Native()));
            }
          }
        });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

bool ContinuationAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (!state.restoring) {
    throw std::logic_error("nemochonk validation requires an active restore");
  }
  const auto refuse = [&] {
    state.failed = true;
    return false;
  };
  if (state.failed || state.pending ||
      positions.size() != state.expected.size()) {
    return refuse();
  }
  for (std::size_t i = 0; i < state.expected.size(); ++i) {
    const auto& exp = state.expected[i];
    if (std::ranges::count(positions, exp) != 1) return refuse();
    const auto& d = descriptors_[i];
    const auto total =
        d.row_bytes ? exp.valid_rows * d.row_bytes : d.state_bytes;
    if (!Covered(state.coverage[i], total)) return refuse();
  }
  const auto n = state.expected.front().valid_rows;
  const std::uint32_t expected_mtp =
      enable_mtp_ ? (n > 0 ? static_cast<std::uint32_t>(n - 1) : 0u) : 0u;
  if (state.metadata.version != Metadata{}.version ||
      state.metadata.position != n ||
      state.metadata.mtp_position != expected_mtp) {
    return refuse();
  }
  state.session->CommitRestore(state.metadata.position,
                               state.metadata.mtp_position);
  state.restoring = false;
  state.coverage.clear();
  state.expected.clear();
  return true;
}

bool ContinuationAdapter::Invalidate(cache::Slot& slot) noexcept {
  State* resetting = nullptr;
  try {
    auto& state = As(slot);
    if (state.pending) return false;
    resetting = &state;
    state.BeforeRelease();
    if (!state.session->Reset()) {
      state.failed = true;
      return false;
    }
    state.failed = false;
    state.restoring = false;
    state.restore_tokens = nullptr;
    state.expected.clear();
    state.coverage.clear();
    state.guard.AfterReset();
    return true;
  } catch (...) {
    if (resetting) resetting->failed = true;
    return false;
  }
}

}  // namespace gufo::models::nemochonk
