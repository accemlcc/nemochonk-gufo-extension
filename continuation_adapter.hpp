#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <memory>
#include <span>
#include <vector>

#include "runtime/nemochonk_runtime.hpp"

namespace gufo::models::nemochonk {

enum class ContinuationPart : std::uint8_t {
  kTokens,
  kMqaKRows,
  kMqaVRows,
  kMqaKvRows,
  kMqaIdxKRows,
  kMtpKRows,
  kMtpVRows,
  kMtpKvRows,
  kMtpIdxKRows,
  kGdpState,  // Contiguous gdp_arena (all 32 GDP conv+ssm states) + last_hidden
  kLogits,
  kMetadata,
};

struct ContinuationComponent {
  cache::ComponentDescriptor descriptor;
  ContinuationPart part;
  std::uint32_t mqa_index{0};
};

class ContinuationAdapter final : public cache::Adapter {
public:
  ContinuationAdapter(std::shared_ptr<Model> model,
                      std::shared_ptr<ForwardEngine> engine,
                      std::uint32_t context, cache::Identity identity,
                      bool enable_mtp = true,
                      KvCacheMode kv_cache_mode = KvCacheMode::kFp8);
  ~ContinuationAdapter() override;

  [[nodiscard]] Session& GetSession(cache::Slot& slot);

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot& slot, cache::Rows first,
      cache::Rows end) const override;
  void BeginRestore(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override;
  [[nodiscard]] cache::Completion CapturePrivate(cache::Slot const& slot,
                                                 cache::ComponentId id,
                                                 std::span<std::byte> bytes,
                                                 cache::Stream& stream) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(
      cache::Slot const& slot, cache::ComponentId id, std::size_t offset,
      std::span<std::byte> bytes, cache::Stream& stream) override;
  [[nodiscard]] cache::Completion LoadPrivate(
      cache::Slot& slot, cache::ComponentId id,
      std::span<const std::byte> bytes, cache::Stream& stream) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, cache::Stream& stream) override;
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot& slot,
                                              cache::ComponentId id,
                                              cache::Rows first,
                                              cache::Rows end,
                                              std::span<std::byte> bytes,
                                              cache::Stream& stream) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
      cache::Rows end) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot& slot,
                                             cache::ComponentId id,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte> bytes,
                                             cache::Stream& stream) override;
  [[nodiscard]] bool Validate(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override;
  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override;

private:
  class State;
  struct Piece {
    void* pointer;
    std::size_t offset;
    std::size_t bytes;
    bool host{false};
  };

  [[nodiscard]] State& As(cache::Slot& slot) const;
  [[nodiscard]] const State& As(const cache::Slot& slot) const;
  [[nodiscard]] const ContinuationComponent& Component(
      cache::ComponentId id) const;
  [[nodiscard]] std::vector<cache::ComponentPosition> PositionsAt(
      cache::Rows tokens) const;
  [[nodiscard]] cache::Rows ComponentRows(
      const State& state, const ContinuationComponent& c) const;
  [[nodiscard]] void* RowBasePtr(State& state,
                                 const ContinuationComponent& c) const;
  [[nodiscard]] const void* RowBasePtr(const State& state,
                                       const ContinuationComponent& c) const;
  [[nodiscard]] std::vector<Piece> PrivateRegion(
      State& state, const ContinuationComponent& c) const;
  [[nodiscard]] cache::Completion Transfer(
      State& state, bool load, cache::Stream& stream,
      const std::function<void(gufo::hip::TransferStream&)>& submit);

  std::shared_ptr<Model> model_;
  std::shared_ptr<ForwardEngine> engine_;
  std::uint32_t context_;
  bool enable_mtp_{true};
  KvCacheMode kv_cache_mode_{KvCacheMode::kFp8};
  std::vector<ContinuationComponent> components_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
};

}  // namespace gufo::models::nemochonk
