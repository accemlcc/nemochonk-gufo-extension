#include <hip/hip_runtime.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gufo/ext/transfer_pool.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "continuation_adapter.hpp"
#include "runtime/nemochonk_runtime.hpp"

using namespace gufo::models::nemochonk;
namespace cache = gufo::cache;

namespace {

struct RecordedWrite {
  cache::ComponentId id;
  cache::Rows first;
  cache::Rows end;
};

class RecordingGuard final : public cache::MutationGuard {
public:
  void BeforeOverwrite(cache::ComponentId id, cache::Rows first,
                       cache::Rows end) override {
    overwrites.push_back({id, first, end});
  }
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
  void AfterReset() noexcept override { ++resets; }

  std::vector<RecordedWrite> overwrites;
  std::size_t resets{0};
};

Config MakeSyntheticConfig() {
  Config cfg;
  cfg.block_count = 3;
  cfg.nextn_layers = 1;
  cfg.n_layer = 2;
  cfg.context_length = 1024;
  cfg.d_model = 64;
  cfg.vocab_size = 64;
  cfg.n_head = 16;
  cfg.head_dim = 256;
  cfg.indexer_n_head = 4;
  cfg.indexer_head_size = 128;
  cfg.indexer_top_k = 32;
  cfg.ssm_conv_kernel = 4;
  cfg.ssm_n_group = 1;
  cfg.ssm_d_state = 16;
  cfg.ssm_d_inner = 64;
  cfg.ssm_v_head_dim = 64;
  cfg.ssm_householder_count = 3;
  cfg.hc_mult = 3;
  cfg.n_expert = 16;
  cfg.n_expert_used = 2;
  cfg.n_expert_shared = 1;
  cfg.moe_latent_size = 32;
  cfg.n_head_kv = {0, 1, 1};
  cfg.n_ff = {64, 0, 0};
  cfg.n_ff_exp = {0, 64, 64};
  cfg.is_gdp.assign(3, false);
  cfg.is_gdp[0] = true;
  cfg.gdp_slot = {0, -1, -1};
  cfg.mqa_slot = {-1, 0, 1};
  cfg.n_gdp_layers = 1;
  cfg.n_mqa_layers = 1;
  return cfg;
}

std::vector<std::byte> MakePattern(std::size_t bytes, std::uint8_t tag,
                                   std::uint32_t salt = 0) {
  std::vector<std::byte> out(bytes);
  for (std::size_t i = 0; i < bytes; ++i) {
    out[i] = static_cast<std::byte>(
        (tag + static_cast<std::uint8_t>(i * 31u + salt * 17u)) & 0xffu);
  }
  return out;
}

void WriteDevice(void* dst, const std::vector<std::byte>& src) {
  const hipError_t e = hipMemcpy(dst, src.data(), src.size(), hipMemcpyHostToDevice);
  assert(e == hipSuccess);
}

std::vector<std::byte> ReadDevice(const void* src, std::size_t bytes) {
  std::vector<std::byte> out(bytes);
  const hipError_t e = hipMemcpy(out.data(), src, bytes, hipMemcpyDeviceToHost);
  assert(e == hipSuccess);
  return out;
}

void SetSessionPos(Session& s, std::uint32_t pos, std::uint32_t mtp_pos) {
  std::int32_t* h = s.BeginRestore(pos);
  for (std::uint32_t i = 0; i < pos; ++i) h[i] = static_cast<std::int32_t>(i % 64);
  s.CommitRestore(pos, mtp_pos);
}

void TestMtpOffAllocations(const std::shared_ptr<Model>& model,
                           const std::shared_ptr<ForwardEngine>& engine,
                           KvCacheMode mode) {
  std::string err;
  auto st_on = SessionState::Create(*model, 1024, &err, mode, /*enable_mtp=*/true);
  assert(st_on && err.empty());
  auto st_off =
      SessionState::Create(*model, 1024, &err, mode, /*enable_mtp=*/false);
  assert(st_off && err.empty());

  assert(st_off->kv_arena_bytes < st_on->kv_arena_bytes);
  if (mode == KvCacheMode::kFp8) {
    assert(st_on->mtp_kv_cache_fp8 != nullptr);
    assert(st_on->mtp_idx_k_cache_fp8 != nullptr);
    assert(st_off->mtp_kv_cache_fp8 == nullptr);
    assert(st_off->mtp_idx_k_cache_fp8 == nullptr);
  } else {
    assert(st_on->mtp_k_cache != nullptr);
    assert(st_on->mtp_v_cache != nullptr);
    assert(st_on->mtp_idx_k_cache != nullptr);
    assert(st_off->mtp_k_cache == nullptr);
    assert(st_off->mtp_v_cache == nullptr);
    assert(st_off->mtp_idx_k_cache == nullptr);
  }

  std::int32_t one[1] = {1};
  std::string mtp_err;
  assert(!engine->ForwardMtp(st_off.get(), one, st_off->last_hidden, false,
                             nullptr, nullptr, &mtp_err));
  assert(!mtp_err.empty());
  mtp_err.clear();
  std::int32_t out_tok = 0;
  float out_prob = 0.0f;
  assert(!engine->ForwardMtpGreedy(st_off.get(), 1, st_off->last_hidden, nullptr,
                                   &out_tok, &out_prob, &mtp_err));
  assert(!mtp_err.empty());
}

void RunAdapterSuite(const std::shared_ptr<Model>& model,
                     const std::shared_ptr<ForwardEngine>& engine,
                     KvCacheMode mode) {
  const char* mode_name = KvCacheModeName(mode);
  const std::uint32_t expected_layout_ver =
      (mode == KvCacheMode::kFp8) ? 4u : 3u;
  const cache::Identity id_on = {std::uint8_t{'n'}, std::uint8_t{'c'},
                                 static_cast<std::uint8_t>(mode)};
  ContinuationAdapter adapter(model, engine, 1024, id_on, /*enable_mtp=*/true,
                              mode);
  ContinuationAdapter adapter_nomtp(model, engine, 1024, id_on,
                                    /*enable_mtp=*/false, mode);
  assert(adapter.CompatibilityIdentity() !=
         adapter_nomtp.CompatibilityIdentity());

  const auto descs = adapter.Components();
  assert(!descs.empty());
  for (const auto& d : descs) assert(d.layout_version == expected_layout_ver);

  // Identify component IDs by descriptor shape & order:
  // [0] tokens, [1..trunk_end) trunk MQA, [trunk_end..priv_start) MTP MQA,
  // [priv_start..priv_start+3) gdp/logits/metadata.
  const std::size_t n_trunk = (mode == KvCacheMode::kFp8) ? 2u : 3u;
  const std::size_t n_mtp = (mode == KvCacheMode::kFp8) ? 2u : 3u;
  const std::size_t trunk_begin = 1u;
  const std::size_t mtp_begin = trunk_begin + n_trunk;
  const std::size_t priv_begin = mtp_begin + n_mtp;
  assert(descs.size() == priv_begin + 3u);

  const auto is_mtp_id = [&](cache::ComponentId id) {
    return id.value >= descs[mtp_begin].id.value &&
           id.value < descs[priv_begin].id.value;
  };
  const auto is_trunk_row_id = [&](cache::ComponentId id) {
    return id.value == descs[0].id.value ||
           (id.value >= descs[trunk_begin].id.value &&
            id.value < descs[mtp_begin].id.value);
  };

  RecordingGuard guard1;
  auto slot1 = adapter.CreateSlot(guard1);
  Session& s1 = adapter.GetSession(*slot1);

  // 1. Positions() reports tokens for trunk, tokens - 1 for MTP.
  for (const std::uint32_t pos : {1u, 255u, 256u, 257u, 512u}) {
    SetSessionPos(s1, pos, pos - 1u);
    const auto positions = adapter.Positions(*slot1);
    assert(positions.size() == descs.size());
    for (std::size_t i = 0; i < descs.size(); ++i) {
      const cache::Rows exp =
          is_mtp_id(descs[i].id) ? static_cast<cache::Rows>(pos - 1u) : pos;
      assert(positions[i].id == descs[i].id);
      assert(positions[i].valid_rows == exp);
    }
  }

  // Out-of-sync mtp_pos must fail Positions().
  SetSessionPos(s1, 256u, 256u);
  bool threw_sync = false;
  try {
    (void)adapter.Positions(*slot1);
  } catch (const std::logic_error&) {
    threw_sync = true;
  }
  assert(threw_sync);

  // 2. BorrowRowsView / CopyRowsOut bounds + guard scoping at pos=256.
  SetSessionPos(s1, 256u, 255u);
  gufo::hip::TransferPool pool(4);
  const auto mtp_desc = descs[mtp_begin];
  assert(adapter.BorrowRowsView(*slot1, mtp_desc.id, 0, 255).size() ==
         255u * mtp_desc.row_bytes);
  bool threw_borrow = false;
  try {
    (void)adapter.BorrowRowsView(*slot1, mtp_desc.id, 0, 256);
  } catch (const std::invalid_argument&) {
    threw_borrow = true;
  }
  assert(threw_borrow);

  {
    std::vector<std::byte> too_big(256u * mtp_desc.row_bytes);
    auto stream = pool.TryAcquire();
    assert(stream);
    bool threw_copy = false;
    try {
      (void)adapter.CopyRowsOut(*slot1, mtp_desc.id, 0, 256, too_big, *stream);
    } catch (const std::invalid_argument&) {
      threw_copy = true;
    }
    assert(threw_copy);
  }
  {
    std::vector<std::byte> exact_mtp(255u * mtp_desc.row_bytes);
    auto stream = pool.TryAcquire();
    assert(stream);
    auto done = adapter.CopyRowsOut(*slot1, mtp_desc.id, 0, 255, exact_mtp, *stream);
    assert(done.Wait() == cache::TransferResult::kSucceeded);
  }

  guard1.overwrites.clear();
  s1.NotifyWrite(true, 255u, 256u);
  assert(guard1.overwrites.size() == n_mtp);
  for (const auto& w : guard1.overwrites) {
    assert(is_mtp_id(w.id));
    assert(w.first == 255u && w.end == 256u);
  }

  guard1.overwrites.clear();
  s1.NotifyWrite(false, 256u, 257u);
  assert(guard1.overwrites.size() == 1u + n_trunk);
  for (const auto& w : guard1.overwrites) {
    assert(is_trunk_row_id(w.id));
    assert(w.first == 256u && w.end == 257u);
  }

  // 3. Cross-256 capture / branch-B overwrite / restore byte-for-byte into slot2.
  auto& raw1 = s1.raw_state();
  const auto fill_row = [&](void* base, std::size_t row_bytes, std::uint32_t row,
                            std::uint8_t tag) {
    const auto pat = MakePattern(row_bytes, tag, row);
    WriteDevice(static_cast<std::byte*>(base) + row * row_bytes, pat);
  };
  const auto get_row_ptr = [&](SessionState& raw, std::size_t idx) -> void* {
    if (mode == KvCacheMode::kFp8) {
      if (idx == 1) return raw.kv_cache_fp8[0];
      if (idx == 2) return raw.idx_k_cache_fp8[0];
      if (idx == 3) return raw.mtp_kv_cache_fp8;
      if (idx == 4) return raw.mtp_idx_k_cache_fp8;
    } else {
      if (idx == 1) return raw.k_cache[0];
      if (idx == 2) return raw.v_cache[0];
      if (idx == 3) return raw.idx_k_cache[0];
      if (idx == 4) return raw.mtp_k_cache;
      if (idx == 5) return raw.mtp_v_cache;
      if (idx == 6) return raw.mtp_idx_k_cache;
    }
    return nullptr;
  };

  // Initial branch A at pos=256 (MTP row 255 poisoned with 0xDE).
  for (std::size_t i = 1; i < priv_begin; ++i) {
    void* base = get_row_ptr(raw1, i);
    const std::uint32_t rows = is_mtp_id(descs[i].id) ? 255u : 256u;
    for (std::uint32_t r = 0; r < rows; ++r)
      fill_row(base, descs[i].row_bytes, r, static_cast<std::uint8_t>(0x10 + i));
    if (is_mtp_id(descs[i].id)) {
      std::vector<std::byte> sentinel(descs[i].row_bytes, std::byte{0xDE});
      WriteDevice(static_cast<std::byte*>(base) + 255u * descs[i].row_bytes,
                  sentinel);
    }
  }

  // Advance to branch B at pos=257 (overwrite MTP row 255 with branch-B bytes, != 0xDE).
  SetSessionPos(s1, 257u, 256u);
  std::vector<std::vector<std::byte>> branch_b_mtp255(n_mtp);
  for (std::size_t i = 1; i < priv_begin; ++i) {
    void* base = get_row_ptr(raw1, i);
    if (is_mtp_id(descs[i].id)) {
      auto pat = MakePattern(descs[i].row_bytes,
                             static_cast<std::uint8_t>(0x70 + i), 255u);
      assert(pat[0] != std::byte{0xDE});
      WriteDevice(static_cast<std::byte*>(base) + 255u * descs[i].row_bytes, pat);
      branch_b_mtp255[i - mtp_begin] = pat;
    } else {
      fill_row(base, descs[i].row_bytes, 256u,
               static_cast<std::uint8_t>(0x50 + i));
    }
  }
  const auto gdp_pat = MakePattern(raw1.gdp_arena_bytes, 0x33, 9);
  const auto last_h_pat = MakePattern(model->config().d_model * sizeof(float), 0x44, 7);
  WriteDevice(raw1.gdp_arena, gdp_pat);
  WriteDevice(raw1.last_hidden, last_h_pat);
  s1.LastLogits().assign(model->config().vocab_size, 1.25f);
  s1.LastLogits()[17] = -3.5f;

  // Capture complete pos=257 snapshot.
  const auto snap_pos = adapter.Positions(*slot1);
  std::vector<std::vector<std::byte>> blobs(descs.size());
  for (std::size_t i = 0; i < descs.size(); ++i) {
    const auto& d = descs[i];
    const std::size_t total =
        cache::HasRows(d.kind) ? snap_pos[i].valid_rows * d.row_bytes
                               : d.state_bytes;
    blobs[i].resize(total);
    auto stream = pool.TryAcquire();
    assert(stream);
    if (cache::HasRows(d.kind)) {
      auto done = adapter.CopyRowsOut(*slot1, d.id, 0, snap_pos[i].valid_rows,
                                      blobs[i], *stream);
      assert(done.Wait() == cache::TransferResult::kSucceeded);
    } else {
      // Capture in two pieces to exercise cross-piece offsets.
      const std::size_t half = total / 2;
      auto done1 = adapter.CapturePrivatePiece(
          *slot1, d.id, 0, std::span(blobs[i]).subspan(0, half), *stream);
      assert(done1.Wait() == cache::TransferResult::kSucceeded);
      auto stream2 = pool.TryAcquire();
      assert(stream2);
      auto done2 = adapter.CapturePrivatePiece(
          *slot1, d.id, half, std::span(blobs[i]).subspan(half), *stream2);
      assert(done2.Wait() == cache::TransferResult::kSucceeded);
    }
  }

  // Negative restore checks on slot2.
  RecordingGuard guard2;
  auto slot2 = adapter.CreateSlot(guard2);
  {
    auto bad_pos = snap_pos;
    bad_pos[mtp_begin].valid_rows = 257u;  // Old trunk-length MTP position!
    bool threw_bad = false;
    try {
      adapter.BeginRestore(*slot2, bad_pos);
    } catch (const std::invalid_argument&) {
      threw_bad = true;
    }
    assert(threw_bad);
  }
  {
    // Validate must reject metadata where mtp_position == position.
    adapter.BeginRestore(*slot2, snap_pos);
    for (std::size_t i = 0; i < descs.size(); ++i) {
      const auto& d = descs[i];
      std::vector<std::byte> buf = blobs[i];
      if (i == priv_begin + 2u) {
        std::uint32_t bad_mtp = 257u;
        std::memcpy(buf.data() + 2 * sizeof(std::uint32_t), &bad_mtp,
                    sizeof(std::uint32_t));
      }
      auto stream = pool.TryAcquire();
      assert(stream);
      auto done =
          cache::HasRows(d.kind)
              ? adapter.CopyRowsIn(*slot2, d.id, 0, snap_pos[i].valid_rows, buf,
                                   *stream)
              : adapter.LoadPrivate(*slot2, d.id, buf, *stream);
      assert(done.Wait() == cache::TransferResult::kSucceeded);
    }
    assert(!adapter.Validate(*slot2, snap_pos));
    assert(adapter.Invalidate(*slot2));
  }

  // Poison slot2 arenas, then perform valid cross-256 restore.
  Session& s2 = adapter.GetSession(*slot2);
  auto& raw2 = s2.raw_state();
  assert(hipMemset(raw2.kv_arena, 0xAB, raw2.kv_arena_bytes) == hipSuccess);
  assert(hipMemset(raw2.gdp_arena, 0xAB, raw2.gdp_arena_bytes) == hipSuccess);

  adapter.BeginRestore(*slot2, snap_pos);
  for (std::size_t i = 0; i < descs.size(); ++i) {
    const auto& d = descs[i];
    auto stream = pool.TryAcquire();
    assert(stream);
    if (cache::HasRows(d.kind)) {
      auto done = adapter.CopyRowsIn(*slot2, d.id, 0, snap_pos[i].valid_rows,
                                     blobs[i], *stream);
      assert(done.Wait() == cache::TransferResult::kSucceeded);
    } else {
      const std::size_t half = blobs[i].size() / 2;
      auto done1 = adapter.LoadPrivatePiece(
          *slot2, d.id, 0, std::span(blobs[i]).subspan(0, half), *stream);
      assert(done1.Wait() == cache::TransferResult::kSucceeded);
      auto stream2 = pool.TryAcquire();
      assert(stream2);
      auto done2 = adapter.LoadPrivatePiece(
          *slot2, d.id, half, std::span(blobs[i]).subspan(half), *stream2);
      assert(done2.Wait() == cache::TransferResult::kSucceeded);
    }
  }
  assert(adapter.Validate(*slot2, snap_pos));

  assert(s2.position() == 257u);
  assert(s2.mtp_position() == 256u);
  assert(s2.History() == s1.History());
  assert(s2.LastLogits() == s1.LastLogits());
  assert(ReadDevice(raw2.gdp_arena, raw2.gdp_arena_bytes) == gdp_pat);
  assert(ReadDevice(raw2.last_hidden, last_h_pat.size()) == last_h_pat);

  for (std::size_t i = 1; i < priv_begin; ++i) {
    const std::size_t rows = snap_pos[i].valid_rows;
    const std::size_t bytes = rows * descs[i].row_bytes;
    assert(ReadDevice(get_row_ptr(raw2, i), bytes) == blobs[i]);
    if (is_mtp_id(descs[i].id)) {
      const auto row255 = ReadDevice(
          static_cast<const std::byte*>(get_row_ptr(raw2, i)) +
              255u * descs[i].row_bytes,
          descs[i].row_bytes);
      assert(row255 == branch_b_mtp255[i - mtp_begin]);
    }
  }
  std::printf("PASS: ContinuationAdapter suite (%s)\n", mode_name);
}

}  // namespace

int main() {
  int dev_count = 0;
  if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count <= 0) {
    std::puts("SKIP: no HIP device available");
    return 77;
  }
  std::string err;
  auto model =
      std::shared_ptr<Model>(Model::CreateSyntheticForTest(MakeSyntheticConfig(), true));
  auto engine =
      std::shared_ptr<ForwardEngine>(ForwardEngine::Create(*model, 1024, &err));
  if (!engine) {
    std::cerr << "ForwardEngine::Create failed: " << err << "\n";
    return 1;
  }
  for (const KvCacheMode mode : {KvCacheMode::kFp8, KvCacheMode::kFp16}) {
    TestMtpOffAllocations(model, engine, mode);
    RunAdapterSuite(model, engine, mode);
  }
  std::puts("PASS: nemochonk_adapter_test");
  return 0;
}
