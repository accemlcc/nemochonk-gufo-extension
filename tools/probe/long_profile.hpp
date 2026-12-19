#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

#include "runtime/nemochonk_runtime.hpp"

namespace gufo::models::nemochonk::probe {

inline void CheckHip(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

// Reuse the event pool across samples. Resolve times only after the whole
// operation completes, never inside an indexer batch or between layers.
class Timeline final : public AttentionTrace {
public:
  ~Timeline() override {
    for (auto event : events_)
      (void)hipEventDestroy(event);
  }

  void Reserve(std::size_t n) {
    events_.reserve(n);
    marks_.reserve(n);
    while (events_.size() < n) {
      hipEvent_t event;
      CheckHip(hipEventCreate(&event));
      events_.push_back(event);
    }
  }

  void Record(Mark mark, hipStream_t stream) override {
    if (marks_.size() == events_.size())
      Reserve(events_.size() + 64);
    CheckHip(hipEventRecord(events_[marks_.size()], stream));
    marks_.push_back(mark);
  }

  void Collect(std::array<double, 3>& totals) {
    for (std::size_t i = 1; i < marks_.size(); ++i) {
      if (marks_[i] == Mark::kStart)
        continue;
      float elapsed;
      CheckHip(hipEventElapsedTime(&elapsed, events_[i - 1], events_[i]));
      totals[static_cast<unsigned>(marks_[i]) - 1] += elapsed;
    }
    marks_.clear();
  }

private:
  std::vector<hipEvent_t> events_;
  std::vector<Mark> marks_;
};

inline std::vector<std::int32_t> SyntheticIds(const Model& model,
                                              int capacity) {
  std::vector<std::int32_t> ids(capacity);
  ids[0] = model.tokenizer().bos();
  for (std::size_t i = 1; i < ids.size(); ++i)
    ids[i] = 1000 + (i * 73) % 20000;
  return ids;
}

// Private in-process comparison only. Match the entire recurrent state,
// including the MTP cache and last hidden vector, before changing kernels.
inline void ClonePrefix(const Session& source, Session& dest) {
  const auto& from = source.raw_state();
  auto& to = dest.raw_state();
  if (from.kv_cache_mode != to.kv_cache_mode || from.max_ctx != to.max_ctx ||
      from.kv_arena_bytes != to.kv_arena_bytes ||
      from.gdp_arena_bytes != to.gdp_arena_bytes)
    throw std::runtime_error("incompatible comparison states");
  CheckHip(hipStreamSynchronize(source.stream()));
  CheckHip(hipStreamSynchronize(dest.stream()));
  CheckHip(hipMemcpy(to.kv_arena, from.kv_arena, from.kv_arena_bytes,
                     hipMemcpyDeviceToDevice));
  CheckHip(hipMemcpy(to.gdp_arena, from.gdp_arena, from.gdp_arena_bytes,
                     hipMemcpyDeviceToDevice));
  auto* history = dest.BeginRestore(source.position());
  std::copy(source.History().begin(), source.History().end(), history);
  dest.LastLogits() = source.LastLogits();
  dest.CommitRestore(source.position(), source.mtp_position());
}

// The first warmup prompt leaves true trunk hidden rows in the prefill
// buffer. Replay those rows with and without requesting MTP output to
// check the cache-only path across both fused and separate projections.
inline void CheckMtpCache(const Model& model, ForwardEngine& engine,
                          SessionState& state, std::span<const std::int32_t> ids) {
  const auto& cfg = model.config();
  std::string error;
  const auto run = [&](int n, bool full) {
    state.mtp_pos = 0;
    std::vector<float> logits;
    if (!engine.ForwardMtp(&state, ids.subspan(1, n),
                           engine.d_prefill_hidden_buf(), false,
                           full ? &logits : nullptr, nullptr, &error))
      throw std::runtime_error(error);
    if (state.mtp_pos != static_cast<unsigned>(n))
      throw std::runtime_error("MTP position mismatch");
    if (state.kv_cache_mode == KvCacheMode::kFp8) {
      const std::size_t kv_bytes = static_cast<std::size_t>(n) * kernels::kFp8KvRowBytes;
      const std::size_t idx_bytes = static_cast<std::size_t>(n) * kernels::kFp8IdxRowBytes;
      std::vector<std::uint8_t> rows(kv_bytes + idx_bytes);
      CheckHip(hipMemcpy(rows.data(), state.mtp_kv_cache_fp8, kv_bytes,
                         hipMemcpyDeviceToHost));
      CheckHip(hipMemset(state.mtp_kv_cache_fp8, 0xff, kv_bytes));
      CheckHip(hipMemcpy(rows.data() + kv_bytes, state.mtp_idx_k_cache_fp8,
                         idx_bytes, hipMemcpyDeviceToHost));
      CheckHip(hipMemset(state.mtp_idx_k_cache_fp8, 0xff, idx_bytes));
      return rows;
    }
    const std::size_t stride = 2u * cfg.head_dim + cfg.indexer_head_size;
    std::vector<std::uint8_t> rows(n * stride * sizeof(std::uint16_t));
    auto* dst = reinterpret_cast<std::uint16_t*>(rows.data());
    const auto append = [&](std::uint16_t* src, std::size_t width) {
      CheckHip(hipMemcpy(dst, src, n * width * sizeof(*src),
                         hipMemcpyDeviceToHost));
      dst += n * width;
      CheckHip(hipMemset(src, 0xff, n * width * sizeof(*src)));
    };
    append(state.mtp_k_cache, cfg.head_dim);
    append(state.mtp_v_cache, cfg.head_dim);
    append(state.mtp_idx_k_cache, cfg.indexer_head_size);
    return rows;
  };
  for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 511}) {
    const auto reference = run(n, true);
    if (reference != run(n, false))
      throw std::runtime_error("MTP cache mismatch for batch " + std::to_string(n));
  }
}

inline int ProfileLong(const Model& model,
                       std::shared_ptr<ForwardEngine> engine,
                       const std::vector<int>& targets, const char* variant,
                       bool trace, const Session* prefix = nullptr,
                       KvCacheMode kv_mode = KvCacheMode::kFp8) {
  if (!model.has_mtp())
    throw std::runtime_error("embedded MTP required");
  std::string error;
  Timeline timeline;
  auto session = Session::Create(model, engine, targets.back() + 128, true,
                                 &error, kv_mode);
  if (!session)
    throw std::runtime_error(error);

  const auto require = [&](bool ok) {
    if (!ok)
      throw std::runtime_error(error);
  };
  const auto ids = SyntheticIds(model, targets.back() + 128);
  const auto input = [&](int n) {
    return std::span<const std::int32_t>(ids).subspan(session->position(), n);
  };
  const auto verify = [&] { require(session->VerifyTokens(input(4), &error)); };

  // Each sparse layer emits three events per score batch and two for MQA.
  if (trace)
    timeline.Reserve((model.config().n_mqa_layers + 1) *
                     (3 * (512 / ForwardEngine::kMaxIdxScoreBatch) + 2));
  struct ResetTrace {
    ForwardEngine& engine;
    ~ResetTrace() { engine.SetAttentionTrace(nullptr); }
  } reset{*engine};
  // Warm the projection plans before timing.
  require(session->Prompt(input(512), &error));
  CheckMtpCache(model, *engine, session->raw_state(), ids);
  session->Reset();
  require(session->Prompt(input(8), &error));
  verify();
  require(session->Keep(4, &error));
  require(session->Step(input(1)[0], &error));
  CheckHip(hipStreamSynchronize(engine->stream()));
  session->Reset();
  if (prefix)
    ClonePrefix(*prefix, *session);

  for (const int target : targets) {
    const int gap = target - static_cast<int>(session->position()) - 512;
    if (gap < 0)
      throw std::runtime_error("overlapping profile contexts");
    std::printf("fill target=%d tokens=%d\n", target, gap);
    if (gap)
      require(session->Prompt(input(gap), &error));

    const auto measure = [&](const char* phase, int repeats, auto run,
                             auto finish) {
      using Clock = std::chrono::steady_clock;
      std::array<double, 3> totals{};
      double wall_ms = 0;
      const auto pos = session->position();
      for (int i = 0; i < repeats; ++i) {
        CheckHip(hipStreamSynchronize(engine->stream()));
        if (trace)
          engine->SetAttentionTrace(&timeline);
        const auto start = Clock::now();
        run();
        CheckHip(hipStreamSynchronize(engine->stream()));
        wall_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - start)
                .count();
        engine->SetAttentionTrace(nullptr);
        timeline.Collect(totals);
        finish();
      }
      std::printf(
          "profile variant=%s target=%d pos=%u phase=%s runs=%d wall_ms=%.4f",
          variant, target, pos, phase, repeats, wall_ms / repeats);
      if (trace)
        std::printf(" score_ms=%.4f topk_ms=%.4f mqa_ms=%.4f",
                    totals[0] / repeats, totals[1] / repeats,
                    totals[2] / repeats);
      std::puts("");
    };

    const auto done = [] {};
    measure(
        "prefill512_sync", 1,
        [&] { require(session->Prompt(input(512), &error)); }, done);
    measure(
        "decode1_sync", 10,
        [&] { require(session->Step(input(1)[0], &error)); }, done);
    measure("verify4", 5, verify, [&] { require(session->Keep(4, &error)); });

    // Use a fixed anchor and rewind the draft state between samples. Keep
    // the synthetic history identical across variants even if argmax differs.
    std::vector<std::int32_t> proposals;
    const auto draft = [&] {
      require(session->DraftMtp(input(1)[0], 3, &proposals, &error, 0.f));
    };
    draft();
    int proposed = 0;
    measure(
        "mtp_draft", 5,
        [&] {
          draft();
          proposed += static_cast<int>(proposals.size());
        },
        done);
    std::printf("draft_tokens_per_run=%.1f\n", proposed / 5.);
  }
  // Only the final target generates freely, so preceding samples always
  // consume identical tokens. No tracing in this end-to-end timing.
  const auto suffix = model.tokenizer().EncodeWithSpecials(
      "[INST]Write a Python implementation of a least recently used "
      "cache.[/INST]"
      "[THINK][/THINK]");
  if (suffix.size() > 34)
    throw std::runtime_error("profile suffix too long");
  require(session->Prompt(suffix, &error));
  const auto argmax = [](std::span<const float> logits) {
    return static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
  };
  const int eos = model.tokenizer().eos();
  int rounds = 0, proposed = 0, accepted = 0;
  const auto start_pos = session->position();
  const auto start = std::chrono::steady_clock::now();
  std::vector<std::int32_t> drafts, verify_ids;
  while (rounds < 16) {
    const int anchor = argmax(session->LastLogits());
    if (anchor == eos)
      break;
    require(session->DraftMtp(anchor, 3, &drafts, &error, 0.50f));
    verify_ids.assign(1, anchor);
    verify_ids.insert(verify_ids.end(), drafts.begin(), drafts.end());
    require(session->VerifyTokens(verify_ids, &error));
    std::size_t keep = 1;
    bool stop = false;
    for (std::size_t i = 0; i < drafts.size(); ++i) {
      const int predicted = argmax(session->PassLogits(i));
      if (predicted == eos) {
        stop = true;
        break;
      }
      if (predicted != drafts[i])
        break;
      ++keep;
    }
    require(session->Keep(keep, &error));
    proposed += static_cast<int>(drafts.size());
    accepted += static_cast<int>(keep - 1);
    ++rounds;
    if (stop)
      break;
  }
  CheckHip(hipStreamSynchronize(engine->stream()));
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
  std::printf(
      "greedy variant=%s pos=%u rounds=%d proposed=%d accepted=%d "
      "tokens=%d ms_per_round=%.4f tok_s=%.2f\n",
      variant, start_pos, rounds, proposed, accepted, rounds + accepted,
      rounds ? ms / rounds : 0.,
      ms > 0 ? (rounds + accepted) * 1000. / ms : 0.);
  std::printf("greedy_ids variant=%s", variant);
  for (std::size_t i = start_pos; i < session->History().size(); ++i)
    std::printf(" %d", session->History()[i]);
  std::puts("");
  return 0;
}

inline int CompareLong(const Model& model,
                       std::shared_ptr<ForwardEngine> seed_engine, int target,
                       const std::string& seed, bool trace,
                       KvCacheMode kv_mode = KvCacheMode::kFp8) {
  std::string error;
  const int capacity = target + 128;
  auto prefix =
      Session::Create(model, seed_engine, capacity, true, &error, kv_mode);
  if (!prefix || !model.has_mtp())
    throw std::runtime_error("comparison requires MTP session: " + error);
  const auto ids = SyntheticIds(model, capacity);
  const int count = target - 512;
  std::printf("seed variant=%s tokens=%d\n", seed.c_str(), count);
  const auto start = std::chrono::steady_clock::now();
  if (count && !prefix->Prompt(std::span(ids).first(count), &error))
    throw std::runtime_error(error);
  CheckHip(hipStreamSynchronize(seed_engine->stream()));
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  std::printf("seed_seconds=%.3f seed_tok_s=%.2f\n", elapsed,
              count ? count / elapsed : 0.);
  std::array<const char*, 5> modes{"baseline", "topk", "tiled", "paired",
                                   "all"};
  for (int pass = 0; pass < 3; ++pass) {
    std::printf("pass=%d trace=%d\n", pass, trace && pass == 0);
    for (const char* name : modes) {
      auto engine = std::shared_ptr<ForwardEngine>(ForwardEngine::Create(
          model, capacity, &error, ParseAttention(name).value()));
      if (!engine)
        throw std::runtime_error(error);
      ProfileLong(model, engine, {target}, name, trace && pass == 0,
                  count ? prefix.get() : nullptr, kv_mode);
    }
    std::reverse(modes.begin(), modes.end());
  }
  return 0;
}

}  // namespace gufo::models::nemochonk::probe
