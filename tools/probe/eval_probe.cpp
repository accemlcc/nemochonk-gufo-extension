#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "chat_template.hpp"
#include "long_profile.hpp"
#include "mtp_replay.hpp"
#include "runtime/nemochonk_runtime.hpp"

using namespace gufo::models::nemochonk;

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) {
    std::fprintf(
        stderr,
        "Usage: %s <model.gguf> [--quant bf16|q8|q4] [--kv-cache fp8|fp16] [--bench [--check-exact]|--profile|prompt] [max_new_tokens=64]\n"
        "  --profile-long [--context 512..262144] [--attention baseline|topk|tiled|paired|wmma|all] [--wall-only] [--compare]\n"
        "  --mtp-replay PROMPT_TOKENS [--attention MODE] < transcript.i32\n",
        argv[0]);
    return 2;
  }
  const std::string model_path = argv[1];
  DenseQuantMode quant_mode = DenseQuantMode::kBf16;
  const char* quant_name = "bf16";
  KvCacheMode kv_mode = KvCacheMode::kFp8;
  bool bench_mode = false;
  bool check_exact = false;
  bool profile_mode = false;
  bool profile_long = false;
  probe::Replay replay;
  std::string replay_prompt;
  bool wall_only = false;
  bool compare = false;
  std::string variant;
  std::vector<int> targets;
  std::vector<std::string> pos_args;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--quant" && i + 1 < argc) {
      const std::string q = argv[++i];
      if (q == "bf16") {
        quant_mode = DenseQuantMode::kBf16;
        quant_name = "bf16";
      } else if (q == "q8") {
        quant_mode = DenseQuantMode::kQ8;
        quant_name = "q8";
      } else if (q == "q4") {
        quant_mode = DenseQuantMode::kQ4;
        quant_name = "q4";
      } else {
        std::fprintf(stderr, "Unknown --quant: %s (expected bf16|q8|q4)\n",
                     q.c_str());
        return 2;
      }
    } else if (a == "--kv-cache" && i + 1 < argc) {
      const std::string kv = argv[++i];
      if (kv == "fp8") {
        kv_mode = KvCacheMode::kFp8;
      } else if (kv == "fp16") {
        kv_mode = KvCacheMode::kFp16;
      } else {
        std::fprintf(stderr, "Unknown --kv-cache: %s (expected fp8|fp16)\n",
                     kv.c_str());
        return 2;
      }
    } else if (a == "--mtp-replay") {
      if (++i == argc || !*argv[i] || !replay_prompt.empty()) return 2;
      replay_prompt = argv[i];
    } else if (a == "--profile-long") {
      profile_long = true;
    } else if (a == "--compare") {
      compare = true;
    } else if (a == "--wall-only") {
      wall_only = true;
    } else if (a == "--context") {
      if (++i == argc || !targets.empty()) return 2;
      const std::string value = argv[i];
      int context = 0;
      const auto end = value.data() + value.size();
      auto [ptr, ec] = std::from_chars(value.data(), end, context);
      if (ptr != end || ec != std::errc{} || context < 512 || context > 262144) {
        std::fprintf(stderr, "Expected --context 512..262144\n");
        return 2;
      }
      targets.push_back(context);
    } else if (a == "--attention") {
      if (++i == argc || !*argv[i]) return 2;
      variant = argv[i];
    } else if (a == "--bench") {
      bench_mode = true;
    } else if (a == "--check-exact") {
      check_exact = true;
    } else if (a == "--profile") {
      profile_mode = true;
    } else {
      pos_args.push_back(a);
    }
  }
  if (!replay_prompt.empty()) {
    if (bench_mode || profile_mode || profile_long || compare || wall_only ||
        !targets.empty() || !pos_args.empty() || !replay.Read(replay_prompt)) {
      std::fprintf(stderr, "Expected --mtp-replay PROMPT_TOKENS < transcript.i32\n");
      return 2;
    }
  } else if ((profile_long && (bench_mode || profile_mode || !pos_args.empty())) ||
             (!profile_long && (wall_only || !targets.empty()))) {
    std::fprintf(stderr, "Use --profile-long alone with its profiling options\n");
    return 2;
  }
  if (compare && (!profile_long || targets.size() != 1)) {
    std::fprintf(stderr, "--compare requires --profile-long and one --context\n");
    return 2;
  }
  if (variant.empty()) variant = "baseline";
  const auto attention = ParseAttention(variant);
  if (!attention) {
    std::fprintf(stderr, "Unknown --attention variant: %s\n", variant.c_str());
    return 2;
  }
  if (targets.empty()) targets = {512, 8192, 32768, 65536, 98304, 131072, 262144};
  const int capacity = replay.prompt ? static_cast<int>(replay.ids.size())
                                     : (profile_long ? targets.back() + 128 : 4096);
  std::string user_prompt =
      "Write a complete, well-commented C++20 implementation of an LRU cache using std::list and std::unordered_map with get, put, and erase methods.";
  int max_new = bench_mode ? 128 : 64;
  if (!bench_mode && !profile_mode) {
    if (!pos_args.empty()) user_prompt = pos_args[0];
    if (pos_args.size() >= 2) max_new = std::atoi(pos_args[1].c_str());
  } else {
    if (!pos_args.empty()) max_new = std::atoi(pos_args[0].c_str());
  }

  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  const std::uint32_t load_draft_vocab =
      (bench_mode || profile_mode) ? 0u : Model::kDefaultMtpDraftVocab;
  auto model = Model::Load(model_path, &err, quant_mode, load_draft_vocab);
  if (!model) {
    std::fprintf(stderr, "Model::Load failed: %s\n", err.c_str());
    return 1;
  }
  const auto t1 = std::chrono::steady_clock::now();
  std::printf(
      "Loaded %s (%.2f GiB, dense_quant=%s, kv_cache=%s) in %.2f s | layers=%u (GDP=%u MQA=%u) mtp=%d\n",
      model_path.c_str(),
      double(model->weight_bytes()) / (1024.0 * 1024.0 * 1024.0), quant_name,
      KvCacheModeName(kv_mode),
      std::chrono::duration<double>(t1 - t0).count(), model->config().n_layer,
      model->config().n_gdp_layers, model->config().n_mqa_layers,
      model->has_mtp() ? 1 : 0);

  auto engine = std::shared_ptr<ForwardEngine>(
      ForwardEngine::Create(*model, capacity, &err, *attention));
  if (!engine) {
    std::fprintf(stderr, "ForwardEngine::Create failed: %s\n", err.c_str());
    return 1;
  }

  if (profile_long || replay.prompt) {
    try {
      if (replay.prompt) return replay.Run(*model, engine, kv_mode);
      if (compare)
        return probe::CompareLong(*model, engine, targets.front(), variant,
                                  !wall_only, kv_mode);
      return probe::ProfileLong(*model, engine, targets, variant.c_str(),
                                !wall_only, nullptr, kv_mode);
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "Profile failed: %s\n", ex.what());
      return 1;
    }
  }

  auto argmax = [](std::span<const float> v) -> std::int32_t {
    return static_cast<std::int32_t>(
        std::distance(v.begin(), std::max_element(v.begin(), v.end())));
  };

  if (profile_mode) {
    auto state = SessionState::Create(*model, 4096, &err, kv_mode);
    std::vector<float> logits;
    auto dump = [](const char* label, const ProfileBreakdown& p, int iters) {
      double tot = p.hc_norm_ms + p.gdp_gemm_ms + p.gdp_conv_rec_ms +
                   p.mqa_attn_ms + p.dense_ffn_ms + p.moe_router_shared_ms +
                   p.moe_mxfp4_ms + p.lm_head_ms;
      std::printf(
          "\n=== PROFILE %s (avg over %d runs, sum=%.2f ms) ===\n"
          "  hc_norm          : %7.2f ms (%5.1f%%)\n"
          "  gdp_gemm (32L)   : %7.2f ms (%5.1f%%)\n"
          "  gdp_conv+rec(32L): %7.2f ms (%5.1f%%)\n"
          "  mqa+idx (8L)     : %7.2f ms (%5.1f%%)\n"
          "  dense_ffn (4L)   : %7.2f ms (%5.1f%%)\n"
          "  moe_rtr+sh (28L) : %7.2f ms (%5.1f%%)\n"
          "  moe_mxfp4 (28L)  : %7.2f ms (%5.1f%%)\n"
          "  lm_head (262k)   : %7.2f ms (%5.1f%%)\n",
          label, iters, tot / iters,
          p.hc_norm_ms / iters, 100.0 * p.hc_norm_ms / tot,
          p.gdp_gemm_ms / iters, 100.0 * p.gdp_gemm_ms / tot,
          p.gdp_conv_rec_ms / iters, 100.0 * p.gdp_conv_rec_ms / tot,
          p.mqa_attn_ms / iters, 100.0 * p.mqa_attn_ms / tot,
          p.dense_ffn_ms / iters, 100.0 * p.dense_ffn_ms / tot,
          p.moe_router_shared_ms / iters, 100.0 * p.moe_router_shared_ms / tot,
          p.moe_mxfp4_ms / iters, 100.0 * p.moe_mxfp4_ms / tot,
          p.lm_head_ms / iters, 100.0 * p.lm_head_ms / tot);
    };

    // Warmup
    std::vector<std::int32_t> wtok(16, 1000);
    wtok[0] = model->tokenizer().bos();
    if (!engine->ForwardTrunk(state.get(), wtok, false, &logits, nullptr, &err)) {
      std::fprintf(stderr, "profile warmup failed: %s\n", err.c_str());
      return 1;
    }

    // 1. pp512 (1 warmup to populate hipBLASLt plan cache, then profiled!)
    std::vector<std::int32_t> pp512(512, 1000);
    pp512[0] = model->tokenizer().bos();
    for (int i = 1; i < 512; ++i) pp512[i] = 1000 + (i * 73) % 20000;
    if (!state->Reset(engine->stream()) ||
        !engine->ForwardTrunk(state.get(), pp512, false, &logits, nullptr, &err) ||
        !state->Reset(engine->stream())) {
      std::fprintf(stderr, "profile pp512 warmup failed: %s\n", err.c_str());
      return 1;
    }
    ProfileBreakdown p_pp;
    engine->SetProfileBreakdown(&p_pp);
    if (!engine->ForwardTrunk(state.get(), pp512, false, &logits, nullptr, &err)) {
      std::fprintf(stderr, "profile pp512 failed: %s\n", err.c_str());
      return 1;
    }
    dump("pp512 (warm)", p_pp, 1);

    // 1b. pp1024 (1 warmup to populate hipBLASLt plan cache, then profiled!)
    std::vector<std::int32_t> pp1024(1024, 1000);
    pp1024[0] = model->tokenizer().bos();
    for (int i = 1; i < 1024; ++i) pp1024[i] = 1000 + (i * 73) % 20000;
    engine->SetProfileBreakdown(nullptr);
    if (!state->Reset(engine->stream()) ||
        !engine->ForwardTrunk(state.get(), pp1024, false, &logits, nullptr, &err) ||
        !state->Reset(engine->stream())) {
      std::fprintf(stderr, "profile pp1024 warmup failed: %s\n", err.c_str());
      return 1;
    }
    ProfileBreakdown p_pp1024;
    engine->SetProfileBreakdown(&p_pp1024);
    if (!engine->ForwardTrunk(state.get(), pp1024, false, &logits, nullptr, &err)) {
      std::fprintf(stderr, "profile pp1024 failed: %s\n", err.c_str());
      return 1;
    }
    dump("pp1024 (warm)", p_pp1024, 1);

    // 2. tg N=1 (avg of 10)
    ProfileBreakdown p_tg1;
    engine->SetProfileBreakdown(&p_tg1);
    for (int i = 0; i < 10; ++i) {
      std::int32_t t1[1] = {1200 + i};
      if (!engine->ForwardTrunk(state.get(), t1, false, &logits, nullptr, &err)) {
        std::fprintf(stderr, "profile tg N=1 failed: %s\n", err.c_str());
        return 1;
      }
    }
    dump("tg N=1", p_tg1, 10);
    engine->SetProfileBreakdown(nullptr);

    // 3. verify N=1..7 (all_logits+record_gdp, avg of 5 each, un-instrumented)
    void* gdp_snap = nullptr;
    if (state->gdp_arena_bytes > 0) {
      if (hipMalloc(&gdp_snap, state->gdp_arena_bytes) != hipSuccess ||
          hipMemcpyAsync(gdp_snap, state->gdp_arena, state->gdp_arena_bytes,
                         hipMemcpyDeviceToDevice, engine->stream()) != hipSuccess ||
          hipStreamSynchronize(engine->stream()) != hipSuccess) {
        std::fprintf(stderr, "Failed to snapshot GDP arena\n");
        if (gdp_snap) (void)hipFree(gdp_snap);
        return 1;
      }
    }
    const std::uint32_t base_pos = state->pos;
    auto restore_verify_base = [&]() -> bool {
      state->pos = base_pos;
      if (state->gdp_arena_bytes > 0 &&
          hipMemcpyAsync(state->gdp_arena, gdp_snap, state->gdp_arena_bytes,
                         hipMemcpyDeviceToDevice, engine->stream()) != hipSuccess) {
        return false;
      }
      return hipStreamSynchronize(engine->stream()) == hipSuccess;
    };

    double v_ms[8]{};
    for (int vn = 1; vn <= 7; ++vn) {
      std::vector<std::int32_t> tv(vn);
      for (int k = 0; k < vn; ++k) tv[k] = 1300 + k * 97;
      // Warmup 1 pass
      if (!restore_verify_base() ||
          !engine->ForwardTrunk(state.get(), tv, true, &logits, nullptr, &err, true)) {
        std::fprintf(stderr, "profile verify N=%d warmup failed: %s\n", vn, err.c_str());
        if (gdp_snap) (void)hipFree(gdp_snap);
        return 1;
      }
      double sum_ms = 0.0;
      for (int i = 0; i < 5; ++i) {
        if (!restore_verify_base()) {
          std::fprintf(stderr, "profile verify restore failed\n");
          if (gdp_snap) (void)hipFree(gdp_snap);
          return 1;
        }
        auto tvs = std::chrono::steady_clock::now();
        if (!engine->ForwardTrunk(state.get(), tv, true, &logits, nullptr, &err, true)) {
          std::fprintf(stderr, "profile verify N=%d failed: %s\n", vn, err.c_str());
          if (gdp_snap) (void)hipFree(gdp_snap);
          return 1;
        }
        sum_ms += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - tvs)
                      .count();
      }
      v_ms[vn] = sum_ms / 5.0;
    }
    std::printf("\n=== VERIFY N=1..7 (all_logits+record_gdp, avg of 5) ===\n");
    for (int vn = 1; vn <= 7; ++vn) {
      const double row_cost =
          (vn > 1 && v_ms[1] > 0.0)
              ? (v_ms[vn] - v_ms[1]) / ((vn - 1) * v_ms[1])
              : 0.0;
      std::printf("  verify N=%d: %6.2f ms (delta=%+5.2f ms, row_cost=%.3f)\n",
                  vn, v_ms[vn], v_ms[vn] - v_ms[1], row_cost);
    }

    if (!restore_verify_base()) {
      std::fprintf(stderr, "profile p_ver4 restore failed\n");
      if (gdp_snap) (void)hipFree(gdp_snap);
      return 1;
    }
    ProfileBreakdown p_ver4;
    engine->SetProfileBreakdown(&p_ver4);
    for (int i = 0; i < 5; ++i) {
      if (!restore_verify_base()) {
        std::fprintf(stderr, "profile p_ver4 iter restore failed\n");
        if (gdp_snap) (void)hipFree(gdp_snap);
        return 1;
      }
      std::int32_t t4[4] = {1300 + i, 1400 + i, 1500 + i, 1600 + i};
      if (!engine->ForwardTrunk(state.get(), t4, true, &logits, nullptr, &err, true)) {
        std::fprintf(stderr, "profile p_ver4 failed: %s\n", err.c_str());
        if (gdp_snap) (void)hipFree(gdp_snap);
        return 1;
      }
    }
    dump("verify N=4 (all_logits+record_gdp)", p_ver4, 5);
    engine->SetProfileBreakdown(nullptr);
    if (gdp_snap) (void)hipFree(gdp_snap);

    if (model->has_mtp()) {
      std::printf("\n=== MTP GREEDY 1-STEP (avg of 10, draft_vocab sweep) ===\n");
      const std::uint32_t saved_mtp = state->mtp_pos;
      for (std::uint32_t dv : {65536u, 131072u, 262144u}) {
        std::int32_t bid = 0;
        float bprob = 0.0f;
        // Warmup
        state->mtp_pos = saved_mtp;
        (void)engine->ForwardMtpGreedy(state.get(), 1200, state->last_hidden,
                                       nullptr, &bid, &bprob, &err, dv);
        auto tds = std::chrono::steady_clock::now();
        for (int i = 0; i < 10; ++i) {
          state->mtp_pos = saved_mtp;
          if (!engine->ForwardMtpGreedy(state.get(), 1200 + i,
                                        state->last_hidden, nullptr, &bid,
                                        &bprob, &err, dv)) {
            std::fprintf(stderr, "ForwardMtpGreedy failed: %s\n", err.c_str());
            return 1;
          }
        }
        const double ms_step = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - tds)
                                   .count() /
                               10.0;
        std::printf("  draft_vocab=%6u: %5.2f ms (step_cost=%.3f)\n", dv,
                    ms_step, v_ms[1] > 0.0 ? ms_step / v_ms[1] : 0.0);
      }
      state->mtp_pos = saved_mtp;
    }
    return 0;
  }

  if (bench_mode) {
    const auto eos = model->tokenizer().eos();

    auto sess = Session::Create(*model, engine, 4096, true, &err, kv_mode);
    if (!sess) {
      std::fprintf(stderr, "Session::Create failed: %s\n", err.c_str());
      return 1;
    }

    // 1. Prefill 512 tokens benchmark (1 warmup to auto-tune hipBLASLt shapes, then timed!)
    std::vector<std::int32_t> pp512(512, 1000);
    pp512[0] = model->tokenizer().bos();
    for (int i = 1; i < 512; ++i) pp512[i] = 1000 + (i * 73) % 20000;
    sess->Reset();
    if (!sess->Prompt(pp512, &err)) {
      std::fprintf(stderr, "pp512 warmup failed: %s\n", err.c_str());
      return 1;
    }
    sess->Reset();
    auto p0 = std::chrono::steady_clock::now();
    if (!sess->Prompt(pp512, &err)) {
      std::fprintf(stderr, "pp512 failed: %s\n", err.c_str());
      return 1;
    }
    double pp512_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - p0)
                          .count();
    std::printf("[BENCH] pp512 (with MTP sync): %.1f ms (%.1f tok/s)\n",
                pp512_ms, 512000.0 / pp512_ms);

    // Also measure pure trunk pp512 (no MTP sync)
    auto sess_nomtp =
        Session::Create(*model, engine, 4096, false, &err, kv_mode);
    sess_nomtp->Reset();
    auto p0n = std::chrono::steady_clock::now();
    if (!sess_nomtp->Prompt(pp512, &err)) {
      std::fprintf(stderr, "pp512 nomtp failed: %s\n", err.c_str());
      return 1;
    }
    double pp512_nomtp_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - p0n)
                                .count();
    std::printf("[BENCH] pp512 (trunk only):    %.1f ms (%.1f tok/s)\n",
                pp512_nomtp_ms, 512000.0 / pp512_nomtp_ms);

    // 1b. Prefill 1024 tokens benchmark (shows 1024-chunk MXFP4 weight reuse!)
    std::vector<std::int32_t> pp1024(1024, 1000);
    pp1024[0] = model->tokenizer().bos();
    for (int i = 1; i < 1024; ++i) pp1024[i] = 1000 + (i * 73) % 20000;
    sess->Reset();
    if (!sess->Prompt(pp1024, &err)) {
      std::fprintf(stderr, "pp1024 warmup failed: %s\n", err.c_str());
      return 1;
    }
    sess->Reset();
    auto p10 = std::chrono::steady_clock::now();
    if (!sess->Prompt(pp1024, &err)) {
      std::fprintf(stderr, "pp1024 failed: %s\n", err.c_str());
      return 1;
    }
    double pp1024_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - p10)
                           .count();
    std::printf("[BENCH] pp1024 (with MTP sync): %.1f ms (%.1f tok/s)\n",
                pp1024_ms, 1024000.0 / pp1024_ms);

    // 2. Sweep C++ and German prompts across draft_vocab & MTP policies!
    struct BenchPrompt { const char* name; std::string text; };
    const BenchPrompt prompts[] = {
        {"cpp", user_prompt},
        {"de", "Erkläre mir ausführlich und verständlich auf Deutsch, wie ein LRU-Cache funktioniert, welche Datenstrukturen man in C++ dafür einsetzt und worauf man bei der Performance achten muss."},
    };
    struct Cfg { MtpPolicy policy; const char* pname; std::uint32_t drafts; float conf; };
    const Cfg cfgs[] = {
        {MtpPolicy::kClassic, "classic", 3, 0.50f},
        {MtpPolicy::kConservative, "conservative", 3, 0.50f},
        {MtpPolicy::kCost, "cost", 3, 0.0f},
        {MtpPolicy::kCost, "cost", 5, 0.0f},
        {MtpPolicy::kCost, "cost", 6, 0.0f},
    };
    bool any_mismatch = false;
    for (const auto& bp : prompts) {
      gufo::ext::ChatRequest breq;
      breq.messages.emplace_back(gufo::ext::ChatRole::kUser, bp.text);
      breq.reasoning.enabled = false;
      const auto brend = RenderChatPrompt(breq);
      const auto btoks = model->tokenizer().EncodeWithSpecials(
          brend.prompt, brend.literal_spans);
      std::printf("\n=== BENCH prompt=%s (%zu prompt toks, max_new=%d) ===\n",
                  bp.name, btoks.size(), max_new);

      struct RefStep {
        std::int32_t t1{0};
        std::int32_t t2{0};
        float l1{-1e30f};
        float l2{-1e30f};
      };
      auto top2 = [](const std::vector<float>& logits) -> RefStep {
        RefStep r;
        for (std::size_t i = 0; i < logits.size(); ++i) {
          const float v = logits[i];
          if (v > r.l1) {
            r.l2 = r.l1;
            r.t2 = r.t1;
            r.l1 = v;
            r.t1 = static_cast<std::int32_t>(i);
          } else if (v > r.l2) {
            r.l2 = v;
            r.t2 = static_cast<std::int32_t>(i);
          }
        }
        return r;
      };
      sess_nomtp->Reset();
      (void)sess_nomtp->Prompt(btoks, &err);
      std::vector<std::int32_t> ref_out;
      std::vector<RefStep> ref_steps;
      auto b0 = std::chrono::steady_clock::now();
      RefStep rstep = top2(sess_nomtp->LastLogits());
      std::int32_t tok = rstep.t1;
      for (int i = 0; i < max_new; ++i) {
        if (tok == eos) break;
        ref_out.push_back(tok);
        ref_steps.push_back(rstep);
        if (!sess_nomtp->Step(tok, &err)) return 1;
        rstep = top2(sess_nomtp->LastLogits());
        tok = rstep.t1;
      }
      double base_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - b0)
                           .count();
      std::printf("[BENCH:%s] no-MTP: %zu toks in %.1f ms -> %.2f tok/s (%.2f ms/tok)\n",
                  bp.name, ref_out.size(), base_ms,
                  ref_out.size() * 1000.0 / base_ms,
                  base_ms / std::max<std::size_t>(1, ref_out.size()));

      for (std::uint32_t dv : {65536u, 131072u, 262144u}) {
        for (const auto& c : cfgs) {
          sess->Reset();
          (void)sess->Prompt(btoks, &err);
          std::vector<std::int32_t> out;
          std::size_t rounds = 0, drafted = 0, accepted = 0;
          double ms_draft = 0, ms_verify = 0, ms_keep = 0;
          auto m0 = std::chrono::steady_clock::now();
          while (static_cast<int>(out.size()) < max_new) {
            std::int32_t anchor = argmax(sess->LastLogits());
            if (anchor == eos) break;
            out.push_back(anchor);
            if (static_cast<int>(out.size()) >= max_new) break;
            const std::uint32_t room = static_cast<std::uint32_t>(
                std::min<int>(c.drafts, max_new - static_cast<int>(out.size())));
            std::vector<std::int32_t> props;
            auto td0 = std::chrono::steady_clock::now();
            if (!sess->DraftMtp(anchor, room, &props, &err, c.conf, c.policy, dv)) {
              std::fprintf(stderr, "DraftMtp err: %s\n", err.c_str());
              return 1;
            }
            ms_draft += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - td0)
                            .count();
            if (props.empty()) {
              if (!sess->Step(anchor, &err)) return 1;
              ++rounds;
              continue;
            }
            std::vector<std::int32_t> vt;
            vt.reserve(1 + props.size());
            vt.push_back(anchor);
            vt.insert(vt.end(), props.begin(), props.end());
            auto tv0 = std::chrono::steady_clock::now();
            if (!sess->VerifyTokens(vt, &err)) {
              std::fprintf(stderr, "Verify err: %s\n", err.c_str());
              return 1;
            }
            ms_verify += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - tv0)
                             .count();
            std::uint32_t kept = 1;
            bool hit_eos = false;
            for (std::uint32_t i = 0; i < props.size(); ++i) {
              std::int32_t t = argmax(sess->PassLogits(i));
              if (t != props[i]) break;
              if (t == eos) {
                hit_eos = true;
                break;
              }
              out.push_back(t);
              ++kept;
            }
            auto tk0 = std::chrono::steady_clock::now();
            if (!sess->Keep(kept, &err)) {
              std::fprintf(stderr, "Keep err: %s\n", err.c_str());
              return 1;
            }
            ms_keep += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - tk0)
                           .count();
            ++rounds;
            drafted += props.size();
            accepted += (kept - 1);
            if (hit_eos) break;
          }
          double tot_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - m0)
                              .count();
          int first_diff = -1;
          for (std::size_t i = 0; i < std::min(out.size(), ref_out.size()); ++i) {
            if (out[i] != ref_out[i]) {
              first_diff = static_cast<int>(i);
              break;
            }
          }
          const bool exact = (out == ref_out);
          if (!exact) any_mismatch = true;
          std::printf(
              "[BENCH:%s] dv=%6u %-12s d=%u cf=%.2f: %3zu toks in %6.1f ms -> %5.2f tok/s | "
              "rnd=%2zu dr=%3zu acc=%3zu (%4.1f%%) tok/r=%.2f | "
              "draft=%4.1f ver=%4.1f keep=%4.1f ms/rnd | exact=%d (diff@%d)\n",
              bp.name, dv, c.pname, c.drafts, c.conf, out.size(), tot_ms,
              out.size() * 1000.0 / tot_ms, rounds, drafted, accepted,
              100.0 * accepted / std::max<std::size_t>(1, drafted),
              double(out.size()) / std::max<std::size_t>(1, rounds),
              ms_draft / std::max<std::size_t>(1, rounds),
              ms_verify / std::max<std::size_t>(1, rounds),
              ms_keep / std::max<std::size_t>(1, rounds), exact ? 1 : 0, first_diff);
          if (first_diff >= 0 &&
              static_cast<std::size_t>(first_diff) < ref_steps.size() &&
              static_cast<std::size_t>(first_diff) < out.size()) {
            const RefStep& rs = ref_steps[first_diff];
            std::printf(
                "  [DIFF@%d] ref_t1=%d (l1=%.6f) ref_t2=%d (l2=%.6f) gap=%.6f got_tok=%d match_t2=%d\n",
                first_diff, rs.t1, rs.l1, rs.t2, rs.l2, rs.l1 - rs.l2,
                out[first_diff], out[first_diff] == rs.t2 ? 1 : 0);
          }
        }
      }
    }
    return (check_exact && any_mismatch) ? 1 : 0;
  }

  auto state = SessionState::Create(*model, 4096, &err, kv_mode);
  if (!state) {
    std::fprintf(stderr, "SessionState::Create failed: %s\n", err.c_str());
    return 1;
  }

  gufo::ext::ChatRequest req;
  req.messages.emplace_back(gufo::ext::ChatRole::kUser, user_prompt);
  req.reasoning.enabled = false;
  const auto rendered = RenderChatPrompt(req);
  auto tokens = model->tokenizer().EncodeWithSpecials(
      rendered.prompt, rendered.literal_spans);
  std::printf("Prompt (%zu tokens): %s\n", tokens.size(),
              rendered.prompt.c_str());

  std::vector<float> logits;
  const auto tp0 = std::chrono::steady_clock::now();
  if (!engine->ForwardTrunk(state.get(), tokens, false, &logits, nullptr,
                            &err)) {
    std::fprintf(stderr, "Prefill failed: %s\n", err.c_str());
    return 1;
  }
  const auto tp1 = std::chrono::steady_clock::now();
  const double pp_s = std::chrono::duration<double>(tp1 - tp0).count();
  std::printf("Prefill %zu tokens in %.1f ms (%.1f tok/s)\n", tokens.size(),
              pp_s * 1000.0, tokens.size() / pp_s);

  std::int32_t next_tok = argmax(logits);
  std::printf("Output: ");
  std::fflush(stdout);

  const auto td0 = std::chrono::steady_clock::now();
  int generated = 0;
  for (int i = 0; i < max_new; ++i) {
    if (next_tok == model->tokenizer().eos()) break;
    std::printf("%s", model->tokenizer().Decode(next_tok).c_str());
    std::fflush(stdout);
    ++generated;

    std::int32_t one[1] = {next_tok};
    if (!engine->ForwardTrunk(state.get(), one, false, &logits, nullptr,
                              &err)) {
      std::fprintf(stderr, "\nDecode failed: %s\n", err.c_str());
      return 1;
    }
    next_tok = argmax(logits);
  }
  const auto td1 = std::chrono::steady_clock::now();
  const double dec_s = std::chrono::duration<double>(td1 - td0).count();
  std::printf("\nDecode %d tokens in %.2f s (%.2f tok/s)\n", generated, dec_s,
              generated > 0 ? generated / dec_s : 0.0);
  return 0;
}
