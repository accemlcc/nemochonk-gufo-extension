#pragma once

#include <charconv>
#include <iostream>
#include <string_view>

#include "long_profile.hpp"

namespace gufo::models::nemochonk::probe {

// Read one text-only prompt and its recorded continuation. Never render or
// print the transcript. The input is a flat array of little-endian int32 IDs.
struct Replay {
  int prompt = 0;
  std::vector<std::int32_t> ids;

  bool Read(std::string_view value) {
    const auto end = value.data() + value.size();
    const auto [ptr, ec] = std::from_chars(value.data(), end, prompt);
    constexpr int limit = 262144;
    if (ec != std::errc{} || ptr != end || prompt < 1 || prompt >= limit)
      return false;
    ids.resize(limit + 1);
    std::cin.read(reinterpret_cast<char*>(ids.data()), ids.size() * sizeof(ids[0]));
    const auto bytes = std::cin.gcount();
    if (!std::cin.eof() || std::cin.bad() || bytes % sizeof(ids[0])) return false;
    ids.resize(bytes / sizeof(ids[0]));
    return ids.size() > static_cast<std::size_t>(prompt) && ids.size() <= limit;
  }

  int Run(const Model& model, std::shared_ptr<ForwardEngine> engine,
          KvCacheMode kv_mode = KvCacheMode::kFp8) const {
    if (!model.has_mtp())
      throw std::runtime_error("embedded MTP required");
    for (const auto id : ids)
      if (id < 0 || static_cast<unsigned>(id) >= model.config().vocab_size)
        throw std::runtime_error("invalid replay token");

    std::string error;
    const auto check = [&](bool ok) {
      if (!ok) throw std::runtime_error(error);
    };
    auto seed =
        Session::Create(model, engine, ids.size(), true, &error, kv_mode);
    if (!seed) throw std::runtime_error(error);
    auto session =
        Session::Create(model, engine, ids.size(), true, &error, kv_mode);
    if (!session) throw std::runtime_error(error);
    check(seed->Prompt(std::span(ids).first(prompt), &error));

    using Clock = std::chrono::steady_clock;
    const auto ms = [](auto start) {
      return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    std::printf("replay prompt=%d continuation=%zu\n", prompt, ids.size() - prompt);
    using enum MtpPolicy;
    for (auto [depth, policy] : {std::pair{3, kClassic}, {1, kClassic},
                                 {2, kClassic}, {2, kConservative},
                                 {3, kConservative}, {3, kCost},
                                 {5, kCost}, {6, kCost}}) {
      ClonePrefix(*seed, *session);
      int rounds = 0, proposed = 0, accepted = 0;
      double draft_ms = 0., verify_ms = 0., keep_ms = 0.;
      std::vector<std::int32_t> tokens;
      const auto start = Clock::now();
      while (session->position() < ids.size()) {
        const auto pos = session->position();
        ++rounds;
        auto mark = Clock::now();
        check(session->DraftMtp(ids[pos], depth, &tokens, &error, 0.50f, policy));
        draft_ms += ms(mark);
        if (tokens.empty()) {
          check(session->Step(ids[pos], &error));
          continue;
        }
        proposed += tokens.size();
        tokens.insert(tokens.begin(), ids[pos]);
        mark = Clock::now();
        check(session->VerifyTokens(tokens, &error));
        verify_ms += ms(mark);
        // Use the recorded target draw even on mismatch. The next round
        // begins at the first unmatched token, as for a deferred sample.
        std::size_t kept = 1;
        while (kept < tokens.size() && tokens[kept] == ids[pos + kept])
          ++kept;
        mark = Clock::now();
        check(session->Keep(kept, &error));
        keep_ms += ms(mark);
        accepted += kept - 1;
      }
      const double elapsed = ms(start);
      if (session->History() != ids || session->mtp_position() + 1 != ids.size())
        throw std::runtime_error("replay state mismatch");
      std::printf("depth=%d policy=%s rounds=%d accepted=%d proposed=%d "
                  "ms_per_round draft=%.3f verify=%.3f keep=%.3f tok_s=%.2f\n",
                  depth,
                  policy == kClassic
                      ? "classic"
                      : (policy == kConservative ? "conservative" : "cost"),
                  rounds, accepted, proposed, draft_ms / rounds,
                  verify_ms / rounds, keep_ms / rounds,
                  1000. * (ids.size() - prompt) / elapsed);
    }
    return 0;
  }
};

}  // namespace gufo::models::nemochonk::probe
