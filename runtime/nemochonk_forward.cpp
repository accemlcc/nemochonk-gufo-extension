#include "runtime/nemochonk_runtime.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <string>
#include <vector>

namespace gufo::models::nemochonk {

namespace {

inline std::size_t Align256(std::size_t n) noexcept {
  return (n + 255u) & ~std::size_t{255u};
}

bool ValidateTokenIds(std::span<const std::int32_t> tokens,
                      std::uint32_t vocab_size, std::string* error) {
  for (const std::int32_t tok : tokens) {
    if (tok < 0 || static_cast<std::uint32_t>(tok) >= vocab_size) {
      if (error) {
        *error = "nemochonk: token ID " + std::to_string(tok) +
                 " out of vocab range [0, " + std::to_string(vocab_size) + ")";
      }
      return false;
    }
  }
  return true;
}

struct ScopedGpuTimer {
  double* dst{nullptr};
  hipStream_t stream{nullptr};
  hipEvent_t ev0{nullptr};
  hipEvent_t ev1{nullptr};
  ScopedGpuTimer(double* d, hipStream_t s) : dst(d), stream(s) {
    if (dst) {
      (void)hipEventCreate(&ev0);
      (void)hipEventCreate(&ev1);
      (void)hipEventRecord(ev0, stream);
    }
  }
  ~ScopedGpuTimer() {
    if (dst) {
      (void)hipEventRecord(ev1, stream);
      (void)hipEventSynchronize(ev1);
      float ms = 0.0f;
      (void)hipEventElapsedTime(&ms, ev0, ev1);
      *dst += ms;
      (void)hipEventDestroy(ev0);
      (void)hipEventDestroy(ev1);
    }
  }
};

}  // namespace

// ---------------- SessionState ----------------

SessionState::~SessionState() {
  if (kv_arena) (void)hipFree(kv_arena);
  if (gdp_arena) (void)hipFree(gdp_arena);
}

std::unique_ptr<SessionState> SessionState::Create(const Model& model,
                                                   std::uint32_t max_ctx,
                                                   std::string* error,
                                                   KvCacheMode kv_mode,
                                                   bool enable_mtp) {
  const auto& cfg = model.config();
  auto st = std::make_unique<SessionState>();
  st->kv_cache_mode = kv_mode;
  st->max_ctx = max_ctx;

  const bool alloc_mtp = enable_mtp && model.has_mtp();
  const std::uint32_t total_mqa = cfg.n_mqa_layers + (alloc_mtp ? 1u : 0u);
  const std::size_t last_h_bytes = Align256(cfg.d_model * sizeof(float));

  if (kv_mode == KvCacheMode::kFp8) {
    if (cfg.head_dim != 256u || cfg.indexer_head_size != 128u) {
      if (error) {
        *error = "nemochonk: FP8 KV cache requires head_dim=256 and indexer_head_size=128";
      }
      return nullptr;
    }
    const std::size_t kv_layer_bytes =
        Align256(static_cast<std::size_t>(max_ctx) * kernels::kFp8KvRowBytes);
    const std::size_t idx_layer_bytes =
        Align256(static_cast<std::size_t>(max_ctx) * kernels::kFp8IdxRowBytes);
    st->kv_arena_bytes =
        total_mqa * (kv_layer_bytes + idx_layer_bytes) + last_h_bytes;
    if (gufo::hip::AllocateDevice(&st->kv_arena, st->kv_arena_bytes) !=
        hipSuccess) {
      if (error) *error = "nemochonk: hipMalloc failed for FP8 KV/Indexer arena";
      return nullptr;
    }
    auto* p = static_cast<std::uint8_t*>(st->kv_arena);
    st->kv_cache_fp8.resize(cfg.n_mqa_layers);
    st->idx_k_cache_fp8.resize(cfg.n_mqa_layers);
    for (std::uint32_t i = 0; i < cfg.n_mqa_layers; ++i) {
      st->kv_cache_fp8[i] = p;
      p += kv_layer_bytes;
      st->idx_k_cache_fp8[i] = p;
      p += idx_layer_bytes;
    }
    if (alloc_mtp) {
      st->mtp_kv_cache_fp8 = p;
      p += kv_layer_bytes;
      st->mtp_idx_k_cache_fp8 = p;
      p += idx_layer_bytes;
    }
    st->last_hidden = reinterpret_cast<float*>(p);
  } else {
    const std::size_t kv_layer_bytes =
        Align256(static_cast<std::size_t>(max_ctx) * cfg.head_dim *
                 sizeof(std::uint16_t));
    const std::size_t idx_layer_bytes =
        Align256(static_cast<std::size_t>(max_ctx) * cfg.indexer_head_size *
                 sizeof(std::uint16_t));

    st->kv_arena_bytes =
        total_mqa * (2u * kv_layer_bytes + idx_layer_bytes) + last_h_bytes;
    if (gufo::hip::AllocateDevice(&st->kv_arena, st->kv_arena_bytes) !=
        hipSuccess) {
      if (error) *error = "nemochonk: hipMalloc failed for KV/Indexer arena";
      return nullptr;
    }

    auto* p = static_cast<std::uint8_t*>(st->kv_arena);
    st->k_cache.resize(cfg.n_mqa_layers);
    st->v_cache.resize(cfg.n_mqa_layers);
    st->idx_k_cache.resize(cfg.n_mqa_layers);
    for (std::uint32_t i = 0; i < cfg.n_mqa_layers; ++i) {
      st->k_cache[i] = reinterpret_cast<std::uint16_t*>(p);
      p += kv_layer_bytes;
      st->v_cache[i] = reinterpret_cast<std::uint16_t*>(p);
      p += kv_layer_bytes;
      st->idx_k_cache[i] = reinterpret_cast<std::uint16_t*>(p);
      p += idx_layer_bytes;
    }
    if (alloc_mtp) {
      st->mtp_k_cache = reinterpret_cast<std::uint16_t*>(p);
      p += kv_layer_bytes;
      st->mtp_v_cache = reinterpret_cast<std::uint16_t*>(p);
      p += kv_layer_bytes;
      st->mtp_idx_k_cache = reinterpret_cast<std::uint16_t*>(p);
      p += idx_layer_bytes;
    }
    st->last_hidden = reinterpret_cast<float*>(p);
  }

  const std::size_t conv_bytes = Align256(
      static_cast<std::size_t>(cfg.ssm_conv_kernel - 1) * cfg.GdpChannels() *
      sizeof(float));
  const std::size_t ssm_bytes = Align256(
      static_cast<std::size_t>(cfg.ssm_n_group) * cfg.ssm_d_state *
      cfg.ssm_v_head_dim * sizeof(float));
  st->gdp_arena_bytes = cfg.n_gdp_layers * (conv_bytes + ssm_bytes);
  if (gufo::hip::AllocateDevice(&st->gdp_arena, st->gdp_arena_bytes) !=
      hipSuccess) {
    if (error) *error = "nemochonk: hipMalloc failed for GDP recurrent arena";
    return nullptr;
  }

  auto* gp = static_cast<std::uint8_t*>(st->gdp_arena);
  st->gdp_conv_state.resize(cfg.n_gdp_layers);
  st->gdp_ssm_state.resize(cfg.n_gdp_layers);
  for (std::uint32_t i = 0; i < cfg.n_gdp_layers; ++i) {
    st->gdp_conv_state[i] = reinterpret_cast<float*>(gp);
    gp += conv_bytes;
    st->gdp_ssm_state[i] = reinterpret_cast<float*>(gp);
    gp += ssm_bytes;
  }

  if (!st->Reset(nullptr)) {
    if (error) *error = "nemochonk: SessionState::Reset failed";
    return nullptr;
  }
  return st;
}

bool SessionState::Reset(hipStream_t stream) {
  pos = 0;
  mtp_pos = 0;
  if (gdp_arena != nullptr && gdp_arena_bytes > 0) {
    if (hipMemsetAsync(gdp_arena, 0, gdp_arena_bytes, stream) != hipSuccess)
      return false;
  }
  return true;
}

// ---------------- ForwardEngine ----------------

ForwardEngine::~ForwardEngine() {
  if (hipblas_) {
    (void)hipblasDestroy(reinterpret_cast<hipblasHandle_t>(hipblas_));
  }
  if (stream_) (void)hipStreamDestroy(stream_);
  for (void* p : owned_allocs_) {
    if (p) (void)hipFree(p);
  }
}

std::unique_ptr<ForwardEngine> ForwardEngine::Create(
    const Model& model, std::uint32_t max_ctx, std::string* error,
    AttentionOptions attention) {
  std::unique_ptr<ForwardEngine> eng(new ForwardEngine(model, max_ctx));
  eng->attention_ = attention;
  if (hipStreamCreate(&eng->stream_) != hipSuccess) {
    if (error) *error = "nemochonk: hipStreamCreate failed";
    return nullptr;
  }
  hipblasHandle_t blas = nullptr;
  if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS) {
    if (error) *error = "nemochonk: hipblasCreate failed";
    return nullptr;
  }
  eng->hipblas_ = blas;

  const auto& cfg = model.config();
  const std::size_t N = kMaxPrefillChunk;

  auto alloc_buf = [&]<typename T>(T** dst, std::size_t count) -> bool {
    void* p = nullptr;
    const std::size_t bytes = count * sizeof(T);
    if (gufo::hip::AllocateDevice(&p, bytes) != hipSuccess) {
      if (error) *error = "nemochonk: hipMalloc failed for scratch buffer";
      return false;
    }
    eng->owned_allocs_.push_back(p);
    eng->scratch_bytes_ += bytes;
    *dst = static_cast<T*>(p);
    return true;
  };

  const std::size_t gdp_q = cfg.ssm_n_group * cfg.ssm_d_state;
  const std::size_t gdp_k = cfg.ssm_householder_count * gdp_q;
  const std::size_t gdp_v = cfg.ssm_householder_count * cfg.ssm_d_inner;
  const std::size_t mqa_q = cfg.n_head * cfg.head_dim;
  const std::size_t max_ff =
      std::max<std::size_t>(12288, cfg.n_ff_exp.empty() ? 4096 : 4096);
  const std::size_t n_ff_exp = 4096;

  if (!alloc_buf(&eng->d_tokens_, N) ||
      !alloc_buf(&eng->d_streams_, N * cfg.hc_mult * cfg.d_model) ||
      !alloc_buf(&eng->d_cur_, N * cfg.d_model) ||
      !alloc_buf(&eng->d_shortcut_, N * cfg.d_model) ||
      !alloc_buf(&eng->d_upd_, N * cfg.d_model) ||
      !alloc_buf(&eng->d_q_, N * std::max(mqa_q, gdp_q)) ||
      !alloc_buf(&eng->d_k_, N * std::max<std::size_t>(cfg.head_dim, gdp_k)) ||
      !alloc_buf(&eng->d_v_, N * std::max<std::size_t>(cfg.head_dim, gdp_v)) ||
      !alloc_buf(&eng->d_g_, N * cfg.ssm_d_inner) ||
      !alloc_buf(&eng->d_alpha_, N * cfg.ssm_n_group) ||
      !alloc_buf(&eng->d_beta_,
                 N * cfg.ssm_householder_count * cfg.ssm_n_group) ||
      !alloc_buf(&eng->d_gdp_mixed_, N * cfg.GdpChannels()) ||
      !alloc_buf(&eng->d_gdp_out_, N * cfg.ssm_d_inner) ||
      !alloc_buf(&eng->d_idx_qnorm_, N * cfg.d_model) ||
      !alloc_buf(&eng->d_idx_q_,
                 N * cfg.indexer_n_head * cfg.indexer_head_size) ||
      !alloc_buf(&eng->d_idx_k_, N * cfg.indexer_head_size) ||
      !alloc_buf(&eng->d_idx_w_, N * cfg.indexer_n_head) ||
      !alloc_buf(&eng->d_idx_scores_,
                 static_cast<std::size_t>(kMaxIdxScoreBatch) * max_ctx) ||
      (attention.parallel_topk && !alloc_buf(&eng->radix_, kMaxIdxScoreBatch)) ||
      !alloc_buf(&eng->mqa_split_scratch_.buf,
                 kernels::MqaSplitScratch::Elems()) ||
      !alloc_buf(&eng->d_idx_topk_, N * cfg.indexer_top_k) ||
      !alloc_buf(&eng->d_ffn_mid_, N * max_ff) ||
      !alloc_buf(&eng->d_moe_logits_, N * cfg.n_expert) ||
      !alloc_buf(&eng->d_moe_ids_, N * cfg.n_expert_used) ||
      !alloc_buf(&eng->d_moe_wts_, N * cfg.n_expert_used) ||
      !alloc_buf(&eng->d_moe_latent_, N * cfg.moe_latent_size) ||
      !alloc_buf(&eng->d_moe_lat_out_, N * cfg.moe_latent_size) ||
      !alloc_buf(&eng->d_moe_routed_, N * cfg.d_model) ||
      !alloc_buf(&eng->moe_scratch_.expert_counts, cfg.n_expert) ||
      !alloc_buf(&eng->moe_scratch_.expert_offsets, cfg.n_expert + 1) ||
      !alloc_buf(&eng->moe_scratch_.sorted_pair_idx, N * cfg.n_expert_used) ||
      !alloc_buf(&eng->moe_scratch_.mid_buf,
                 N * cfg.n_expert_used * n_ff_exp) ||
      !alloc_buf(&eng->moe_scratch_.down_tmp,
                 N * cfg.n_expert_used * cfg.moe_latent_size) ||
      !alloc_buf(&eng->moe_scratch_.latent_bf16, N * cfg.moe_latent_size) ||
      !alloc_buf(&eng->moe_scratch_.latent_q8, 8 * cfg.moe_latent_size) ||
      !alloc_buf(&eng->moe_scratch_.latent_q8_d,
                 8 * (cfg.moe_latent_size / 32)) ||
      !alloc_buf(&eng->moe_scratch_.mid_q8_d,
                 8 * cfg.n_expert_used * (n_ff_exp / 32)) ||
      !alloc_buf(&eng->d_mtp_concat_, N * 2 * cfg.d_model) ||
      !alloc_buf(&eng->d_mtp_x_, N * cfg.d_model) ||
      !alloc_buf(&eng->d_mtp_res_, N * cfg.d_model) ||
      !alloc_buf(&eng->d_bf16_tmp_, N * std::max<std::size_t>(cfg.GdpChannels(),
                                                              2 * cfg.d_model)) ||
      !alloc_buf(&eng->d_logits_,
                 static_cast<std::size_t>(eng->max_logits_tokens_) *
                     cfg.vocab_size) ||
      !alloc_buf(&eng->d_verify_hidden_,
                 static_cast<std::size_t>(kMaxVerifyTokens + 1) * cfg.d_model) ||
      !alloc_buf(&eng->d_prefill_hidden_,
                 static_cast<std::size_t>(kMaxPrefillChunk + 1) * cfg.d_model) ||
      !alloc_buf(&eng->d_mtp_h_scratch_, 2u * cfg.d_model) ||
      !alloc_buf(&eng->argmax_scratch_.block_max,
                 kernels::ArgmaxScratch::kBlocks) ||
      !alloc_buf(&eng->argmax_scratch_.block_idx,
                 kernels::ArgmaxScratch::kBlocks) ||
      !alloc_buf(&eng->argmax_scratch_.block_sum,
                 kernels::ArgmaxScratch::kBlocks) ||
      !alloc_buf(&eng->argmax_scratch_.out_id, 1u) ||
      !alloc_buf(&eng->argmax_scratch_.out_prob, 1u)) {
    return nullptr;
  }

  if (model.dense_quant() != DenseQuantMode::kBf16) {
    std::size_t max_dense_elems = std::max<std::size_t>({
        max_ff * cfg.d_model,
        gdp_k * cfg.d_model,
        mqa_q * cfg.d_model,
        static_cast<std::size_t>(2) * cfg.d_model * cfg.d_model,
    });
    for (std::uint32_t ff : cfg.n_ff) {
      max_dense_elems =
          std::max(max_dense_elems, static_cast<std::size_t>(ff) * cfg.d_model);
    }
    if (!alloc_buf(&eng->d_w_bf16_scratch_, max_dense_elems)) {
      return nullptr;
    }
  }

  // Chunkwise-parallel GDP workspace for prefill (C_tok = 16, B = 48, ~65 MiB).
  {
    constexpr int kC = kernels::GdpChunkScratch::kChunkTokens;
    constexpr int kB = kernels::GdpChunkScratch::kChunkSub;
    const int max_chunks = (static_cast<int>(N) + kC - 1) / kC;
    const std::size_t total_chunks =
        static_cast<std::size_t>(cfg.ssm_n_group) * max_chunks;
    eng->gdp_chunk_scratch_.max_chunks = max_chunks;
    if (!alloc_buf(&eng->gdp_chunk_scratch_.u,
                   total_chunks * kB * cfg.ssm_v_head_dim) ||
        !alloc_buf(&eng->gdp_chunk_scratch_.w,
                   total_chunks * kB * cfg.ssm_d_state) ||
        !alloc_buf(&eng->gdp_chunk_scratch_.k_t,
                   total_chunks * cfg.ssm_d_state * kB) ||
        !alloc_buf(&eng->gdp_chunk_scratch_.q_d,
                   total_chunks * kC * cfg.ssm_d_state) ||
        !alloc_buf(&eng->gdp_chunk_scratch_.a_qk, total_chunks * kC * kB) ||
        !alloc_buf(&eng->gdp_chunk_scratch_.g_end, total_chunks)) {
      return nullptr;
    }
  }

  // Per-token GDP rollback buffers for VerifyTokens (kMaxVerifyTokens x 32 layers)
  eng->d_step_conv_.resize(cfg.n_gdp_layers, nullptr);
  eng->d_step_ssm_.resize(cfg.n_gdp_layers, nullptr);
  const std::size_t conv_elems =
      static_cast<std::size_t>(cfg.ssm_conv_kernel - 1) * cfg.GdpChannels();
  const std::size_t ssm_elems =
      static_cast<std::size_t>(cfg.ssm_n_group) * cfg.ssm_d_state *
      cfg.ssm_v_head_dim;
  for (std::uint32_t g = 0; g < cfg.n_gdp_layers; ++g) {
    if (!alloc_buf(&eng->d_step_conv_[g],
                   static_cast<std::size_t>(kMaxVerifyTokens) * conv_elems) ||
        !alloc_buf(&eng->d_step_ssm_[g],
                   static_cast<std::size_t>(kMaxVerifyTokens) * ssm_elems)) {
      return nullptr;
    }
  }
  return eng;
}

bool ForwardEngine::RunDensePrefill(kernels::DenseWeight w, const float* x,
                                    float* y, int n_tokens, int in_dim,
                                    int out_dim, bool add_to_y,
                                    float relu_clamp) {
  if (n_tokens > 8 && w.kind != kernels::DenseWeight::Kind::kBf16 &&
      (in_dim & 63) == 0 && kernels::IsRdna3DenseWmmaAvailable()) {
    return kernels::LaunchPackF32ToX16(x, d_bf16_tmp_, n_tokens, in_dim,
                                       stream_) &&
           kernels::LaunchDenseLinearX16(w, d_bf16_tmp_, y, n_tokens, in_dim,
                                         out_dim, add_to_y, stream_,
                                         relu_clamp);
  }
  return kernels::LaunchDenseLinear(hipblas_, w, x, y, d_bf16_tmp_,
                                    d_w_bf16_scratch_, n_tokens, in_dim,
                                    out_dim, add_to_y, stream_, relu_clamp);
}

bool ForwardEngine::RunMqaBlock(const LayerWeights& L, const float* d_x_norm,
                                const MqaCacheView& cache, float* d_out,
                                int pos0, int n_tokens, std::string* error) {
  const auto& cfg = model_.config();
  const int D = static_cast<int>(cfg.d_model);
  const int q_dim = static_cast<int>(cfg.n_head * cfg.head_dim);
  const int kv_dim = static_cast<int>(cfg.head_dim);
  const int idx_h = static_cast<int>(cfg.indexer_n_head);
  const int idx_d = static_cast<int>(cfg.indexer_head_size);
  const int top_k = static_cast<int>(cfg.indexer_top_k);

  // MTP synchronization only needs the cache rows for future drafts.
  const bool cache_only = d_out == nullptr;
  if (n_tokens <= 7) {
    kernels::MultiDenseProj mp{};
    mp.count = cache_only ? 3 : 4;
    mp.w[0] = L.wk;     mp.y[0] = d_k_;     mp.out_dim[0] = kv_dim;
    mp.w[1] = L.wv;     mp.y[1] = d_v_;     mp.out_dim[1] = kv_dim;
    mp.w[2] = L.idx_k;  mp.y[2] = d_idx_k_; mp.out_dim[2] = idx_d;
    mp.w[3] = L.wq;     mp.y[3] = d_q_;     mp.out_dim[3] = q_dim;
    if (!kernels::LaunchDenseMultiLinear(mp, d_x_norm, n_tokens, D, stream_)) {
      if (error) *error = "nemochonk: MQA fused QKV+idxK failed";
      return false;
    }
  } else if (n_tokens > 8 &&
             L.wk.kind != kernels::DenseWeight::Kind::kBf16 &&
             L.wv.kind != kernels::DenseWeight::Kind::kBf16 &&
             L.idx_k.kind != kernels::DenseWeight::Kind::kBf16 &&
             (cache_only || L.wq.kind != kernels::DenseWeight::Kind::kBf16) &&
             (D & 63) == 0 && kernels::IsRdna3DenseWmmaAvailable()) {
    if (!kernels::LaunchPackF32ToX16(d_x_norm, d_bf16_tmp_, n_tokens, D,
                                     stream_) ||
        (!cache_only &&
         !kernels::LaunchDenseLinearX16(L.wq, d_bf16_tmp_, d_q_, n_tokens, D,
                                        q_dim, false, stream_)) ||
        !kernels::LaunchDenseLinearX16(L.wk, d_bf16_tmp_, d_k_, n_tokens, D,
                                       kv_dim, false, stream_) ||
        !kernels::LaunchDenseLinearX16(L.wv, d_bf16_tmp_, d_v_, n_tokens, D,
                                       kv_dim, false, stream_) ||
        !kernels::LaunchDenseLinearX16(L.idx_k, d_bf16_tmp_, d_idx_k_, n_tokens,
                                       D, idx_d, false, stream_)) {
      if (error) *error = "nemochonk: MQA X16 QKV projection failed";
      return false;
    }
  } else {
    if ((!cache_only &&
         !kernels::LaunchDenseLinear(hipblas_, L.wq, d_x_norm, d_q_, d_bf16_tmp_,
                                     d_w_bf16_scratch_, n_tokens, D, q_dim,
                                     false, stream_)) ||
        !kernels::LaunchDenseLinear(hipblas_, L.wk, d_x_norm, d_k_, d_bf16_tmp_,
                                    d_w_bf16_scratch_, n_tokens, D, kv_dim,
                                    false, stream_) ||
        !kernels::LaunchDenseLinear(hipblas_, L.wv, d_x_norm, d_v_, d_bf16_tmp_,
                                    d_w_bf16_scratch_, n_tokens, D, kv_dim,
                                    false, stream_) ||
        !kernels::LaunchDenseLinear(hipblas_, L.idx_k, d_x_norm, d_idx_k_,
                                    d_bf16_tmp_, d_w_bf16_scratch_, n_tokens, D,
                                    idx_d, false, stream_)) {
      if (error) *error = "nemochonk: MQA QKV projection failed";
      return false;
    }
  }
  const bool kv_ok =
      cache.fp8 ? kernels::LaunchKvCacheAppendFp8(d_k_, d_v_, cache.kv8, pos0,
                                                  n_tokens, kv_dim, stream_)
                : kernels::LaunchKvCacheAppendFp16(d_k_, d_v_, cache.k16,
                                                   cache.v16, pos0, n_tokens,
                                                   kv_dim, stream_);
  if (!kv_ok) {
    if (error) *error = "nemochonk: MQA QKV/cache append failed";
    return false;
  }

  // Always update Indexer K cache: k_idx = LayerNorm(W_ik x, k_norm, k_norm_b)
  if (!kernels::LaunchLayerNorm(d_idx_k_, L.idx_k_norm, L.idx_k_norm_b,
                                d_idx_k_, n_tokens, idx_d, cfg.ln_eps,
                                stream_) ||
      !(cache.fp8 ? kernels::LaunchIdxCacheAppendFp8(d_idx_k_, cache.idx8, pos0,
                                                     n_tokens, idx_d, stream_)
                  : kernels::LaunchIdxCacheAppendFp16(
                        d_idx_k_, cache.idx16, pos0, n_tokens, idx_d,
                        stream_))) {
    if (error) *error = "nemochonk: Indexer K update failed";
    return false;
  }

  if (cache_only) return true;

  const int total_kv = pos0 + n_tokens;
  const std::int32_t* topk_ptr = nullptr;
  if (total_kv > top_k) {
    // q_idx = W_iqb(LayerNorm(x, q_norm, q_norm_b)), w_idx = W_iproj x
    if (!kernels::LaunchLayerNorm(d_x_norm, L.idx_q_norm, L.idx_q_norm_b,
                                  d_idx_qnorm_, n_tokens, D, cfg.ln_eps,
                                  stream_) ||
        !RunDensePrefill(L.idx_q_b, d_idx_qnorm_, d_idx_q_, n_tokens, D,
                         idx_h * idx_d, false) ||
        !kernels::LaunchF32Linear(hipblas_, L.idx_proj, d_x_norm, d_idx_w_,
                                  n_tokens, D, idx_h, false, stream_)) {
      if (error) *error = "nemochonk: Indexer Q/W projection failed";
      return false;
    }
    for (int t0 = 0; t0 < n_tokens; t0 += kMaxIdxScoreBatch) {
      const int batch = std::min(kMaxIdxScoreBatch, n_tokens - t0);
      if (trace_) trace_->Record(AttentionTrace::Mark::kStart, stream_);
      const bool score_ok =
          cache.fp8
              ? kernels::LaunchIndexerScoresFp8(
                    d_idx_q_ + static_cast<std::size_t>(t0) * idx_h * idx_d,
                    d_idx_w_ + static_cast<std::size_t>(t0) * idx_h, cache.idx8,
                    d_idx_scores_, pos0 + t0, batch, idx_h, idx_d, total_kv,
                    stream_, attention_.tiled_scores)
              : kernels::LaunchIndexerScores(
                    d_idx_q_ + static_cast<std::size_t>(t0) * idx_h * idx_d,
                    d_idx_w_ + static_cast<std::size_t>(t0) * idx_h,
                    cache.idx16, d_idx_scores_, pos0 + t0, batch, idx_h, idx_d,
                    total_kv, stream_, attention_.tiled_scores);
      if (!score_ok) {
        if (error) *error = "nemochonk: indexer scoring failed";
        return false;
      }
      if (trace_) trace_->Record(AttentionTrace::Mark::kScores, stream_);
      if (!kernels::LaunchIndexerSelect(
              d_idx_scores_, d_idx_topk_ + static_cast<std::size_t>(t0) * top_k,
              pos0 + t0, batch, top_k, total_kv, stream_, radix_)) {
        if (error) *error = "nemochonk: indexer selection failed";
        return false;
      }
      if (trace_) trace_->Record(AttentionTrace::Mark::kTopK, stream_);
    }
    topk_ptr = d_idx_topk_;
  }

  const float scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
  // Reuse d_ffn_mid_ (size N*12288 >= N*4096) for MQA attention output before Wo!
  if (trace_) trace_->Record(AttentionTrace::Mark::kStart, stream_);
  const bool paired = attention_.paired_mqa &&
                      (!attention_.paired_prefill_only || n_tokens > kMaxVerifyTokens);
  const bool attn_ok =
      cache.fp8 ? kernels::LaunchMqaAttentionFp8(
                      d_q_, cache.kv8, topk_ptr, d_ffn_mid_, pos0, n_tokens,
                      static_cast<int>(cfg.n_head), kv_dim, top_k, scale,
                      stream_, &mqa_split_scratch_, attention_.wmma_mqa)
                : kernels::LaunchMqaAttention(
                      d_q_, cache.k16, cache.v16, topk_ptr, d_ffn_mid_, pos0,
                      n_tokens, static_cast<int>(cfg.n_head), kv_dim, top_k,
                      scale, stream_, paired, &mqa_split_scratch_,
                      attention_.wmma_mqa);
  if (!attn_ok) {
    if (error) *error = "nemochonk: MQA attention failed";
    return false;
  }
  if (trace_) trace_->Record(AttentionTrace::Mark::kMqa, stream_);
  if (!RunDensePrefill(L.wo, d_ffn_mid_, d_out, n_tokens, q_dim, D, false)) {
    if (error) *error = "nemochonk: MQA Wo failed";
    return false;
  }
  return true;
}

bool ForwardEngine::RunMoeBlock(const LayerWeights& L, const float* d_x_norm,
                                const float* d_routed_norm, float* d_out,
                                int n_tokens, std::string* error) {
  const auto& cfg = model_.config();
  const int D = static_cast<int>(cfg.d_model);
  const int E = static_cast<int>(cfg.n_expert);
  const int K = static_cast<int>(cfg.n_expert_used);
  const int Ldim = static_cast<int>(cfg.moe_latent_size);
  const int FF = 4096;

  // 1. Router + latent down on d_routed_norm
  {
    ScopedGpuTimer tm(prof_ ? &prof_->moe_router_shared_ms : nullptr, stream_);
    if (!kernels::LaunchF32Linear(hipblas_, L.ffn_gate_inp, d_routed_norm,
                                  d_moe_logits_, n_tokens, D, E, false,
                                  stream_) ||
        !kernels::LaunchMoeRouteTopK(
            d_moe_logits_, L.exp_probs_b, d_moe_ids_, d_moe_wts_, n_tokens, E, K,
            cfg.router_bias_on_logits, cfg.expert_weights_norm,
            cfg.expert_weights_scale, stream_) ||
        !RunDensePrefill(L.ffn_latent_down, d_routed_norm, d_moe_latent_,
                         n_tokens, D, Ldim, false)) {
      if (error) *error = "nemochonk: MoE router or latent_down failed";
      return false;
    }
  }

  // 2. Routed MXFP4 experts (direct for decode/verify N<=8, WMMA grouped for prefill N>8)
  {
    ScopedGpuTimer tm(prof_ ? &prof_->moe_mxfp4_ms : nullptr, stream_);
    if (n_tokens <= 8) {
      if (kernels::IsRdna3DenseWmmaAvailable() && (Ldim & 31) == 0 &&
          (FF & 31) == 0 && n_tokens * K <= 80) {
        if (!kernels::LaunchMxfp4MoeQ8Small(
                d_moe_latent_, L.ffn_up_exps, L.ffn_down_exps, d_moe_ids_,
                d_moe_wts_, d_moe_lat_out_, moe_scratch_, n_tokens, K, Ldim, FF,
                cfg.relu_clamp, stream_)) {
          if (error) *error = "nemochonk: MXFP4 Q8 small-batch MoE failed";
          return false;
        }
      } else if (!kernels::LaunchMxfp4MoeUpAct(
                     d_moe_latent_, L.ffn_up_exps, d_moe_ids_,
                     moe_scratch_.mid_buf, n_tokens, K, Ldim, FF,
                     cfg.relu_clamp, stream_) ||
                 !kernels::LaunchMxfp4MoeDownAccum(
                     moe_scratch_.mid_buf, L.ffn_down_exps, d_moe_ids_,
                     d_moe_wts_, d_moe_lat_out_, n_tokens, K, Ldim, FF,
                     stream_)) {
        if (error) *error = "nemochonk: MXFP4 direct MoE failed";
        return false;
      }
    } else {
      if (!kernels::LaunchMxfp4MoeGrouped(
              d_moe_latent_, L.ffn_up_exps, L.ffn_down_exps, d_moe_ids_,
              d_moe_wts_, d_moe_lat_out_, moe_scratch_, n_tokens, E, K, Ldim, FF,
              cfg.relu_clamp, stream_)) {
        if (error) *error = "nemochonk: MXFP4 grouped MoE failed";
        return false;
      }
    }
  }

  // 3. Routed RMSNorm + latent_up directly into d_out
  // 4. Shared expert on d_x_norm accumulated into d_out (add_to_y=true, fused ClampedReluSqr for N<=5!)
  {
    ScopedGpuTimer tm(prof_ ? &prof_->moe_router_shared_ms : nullptr, stream_);
    const bool fuse_act = (n_tokens <= 7);
    const bool use_x16_shexp =
        (n_tokens > 8 &&
         L.ffn_up_shexp.kind != kernels::DenseWeight::Kind::kBf16 &&
         L.ffn_down_shexp.kind != kernels::DenseWeight::Kind::kBf16 &&
         (D & 63) == 0 && (FF & 63) == 0 &&
         kernels::IsRdna3DenseWmmaAvailable());
    bool sh_ok =
        kernels::LaunchRmsNorm(d_moe_lat_out_, L.ffn_routed_norm,
                               d_moe_lat_out_, n_tokens, Ldim, cfg.rms_eps,
                               stream_) &&
        RunDensePrefill(L.ffn_latent_up, d_moe_lat_out_, d_out, n_tokens, Ldim,
                        D, false);
    if (sh_ok && use_x16_shexp) {
      auto* mid_x16 = reinterpret_cast<std::uint16_t*>(d_ffn_mid_);
      sh_ok =
          kernels::LaunchPackF32ToX16(d_x_norm, d_bf16_tmp_, n_tokens, D,
                                      stream_) &&
          kernels::LaunchDenseLinearX16Crelu2ToX16(
              L.ffn_up_shexp, d_bf16_tmp_, mid_x16, n_tokens, D, FF,
              cfg.relu_clamp, stream_) &&
          kernels::LaunchDenseLinearX16(L.ffn_down_shexp, mid_x16, d_out,
                                        n_tokens, FF, D, true, stream_);
    } else if (sh_ok) {
      sh_ok =
          kernels::LaunchDenseLinear(hipblas_, L.ffn_up_shexp, d_x_norm,
                                     d_ffn_mid_, d_bf16_tmp_, d_w_bf16_scratch_,
                                     n_tokens, D, FF, false, stream_,
                                     fuse_act ? cfg.relu_clamp : 0.0f) &&
          (fuse_act ||
           kernels::LaunchClampedReluSqr(
               d_ffn_mid_, d_ffn_mid_, static_cast<std::size_t>(n_tokens) * FF,
               cfg.relu_clamp, stream_)) &&
          kernels::LaunchDenseLinear(hipblas_, L.ffn_down_shexp, d_ffn_mid_,
                                     d_out, d_bf16_tmp_, d_w_bf16_scratch_,
                                     n_tokens, FF, D, true, stream_);
    }
    if (!sh_ok) {
      if (error) *error = "nemochonk: MoE routed_norm/shared expert failed";
      return false;
    }
  }
  return true;
}

bool ForwardEngine::RunChunk(SessionState* state,
                             std::span<const std::int32_t> tokens,
                             bool compute_logits, bool all_logits,
                             float* d_logits_out, float* d_hidden_out,
                             bool record_gdp_steps, ImageInputs* images,
                             std::string* error) {
  const auto& cfg = model_.config();
  const int N = static_cast<int>(tokens.size());
  const int D = static_cast<int>(cfg.d_model);
  const int pos0 = static_cast<int>(state->pos);

  if (hipMemcpyAsync(d_tokens_, tokens.data(),
                     static_cast<std::size_t>(N) * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess) {
    if (error) *error = "nemochonk: failed to copy tokens to device";
    return false;
  }

  // Embed -> optional vision embedding overlay -> init 3 streams
  if (!kernels::LaunchEmbedGatherBf16(model_.tok_embd(), d_tokens_, d_cur_, N,
                                      D, static_cast<int>(cfg.vocab_size),
                                      stream_)) {
    if (error) *error = "nemochonk: embed failed";
    return false;
  }
  if (images != nullptr) {
    const auto spans = images->Spans();
    for (std::size_t si = 0; si < spans.size(); ++si) {
      const auto& sp = spans[si];
      const std::size_t lo = std::max<std::size_t>(sp.first, pos0);
      const std::size_t hi = std::min<std::size_t>(sp.End(), pos0 + N);
      if (lo >= hi) continue;
      const float* emb = images->Embeddings(si, error);
      if (emb == nullptr) return false;
      const std::size_t src_off = (lo - sp.first) * static_cast<std::size_t>(D);
      const std::size_t dst_off = (lo - pos0) * static_cast<std::size_t>(D);
      const std::size_t copy_bytes =
          (hi - lo) * static_cast<std::size_t>(D) * sizeof(float);
      if (hipMemcpyAsync(d_cur_ + dst_off, emb + src_off, copy_bytes,
                         hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
        if (error) *error = "nemochonk: vision embedding copy failed";
        return false;
      }
    }
  }
  if (!kernels::LaunchHcInitStreams(d_cur_, d_streams_, N, D, stream_)) {
    if (error) *error = "nemochonk: hc_init failed";
    return false;
  }

  const int gdp_q = static_cast<int>(cfg.ssm_n_group * cfg.ssm_d_state);
  const int gdp_k = static_cast<int>(cfg.ssm_householder_count * gdp_q);
  const int gdp_v =
      static_cast<int>(cfg.ssm_householder_count * cfg.ssm_d_inner);
  const int gdp_inner = static_cast<int>(cfg.ssm_d_inner);

  auto write_and_prep_next = [&](const float* mix, const float* write_w,
                                 std::uint32_t next_il) -> bool {
    ScopedGpuTimer tm(prof_ ? &prof_->hc_norm_ms : nullptr, stream_);
    if (next_il < cfg.n_layer) {
      const auto& next = model_.layer(next_il);
      if (next.is_moe) {
        if (!kernels::LaunchHcWriteReadRmsNormPair(
                d_streams_, mix, write_w, d_upd_, next.hc_attn_read,
                next.attn_norm, d_cur_, next.hc_moe_read,
                next.ffn_pre_exp_norm, d_shortcut_, N, D, cfg.rms_eps,
                stream_)) {
          if (error) *error = "nemochonk: hc_write+read_pair failed";
          return false;
        }
      } else {
        if (!kernels::LaunchHcWriteReadRmsNorm(
                d_streams_, mix, write_w, d_upd_, next.hc_attn_read,
                next.attn_norm, d_cur_, N, D, cfg.rms_eps, stream_)) {
          if (error) *error = "nemochonk: hc_write+read failed";
          return false;
        }
      }
      return true;
    }
    if (!kernels::LaunchHcWriteReadRmsNorm(
            d_streams_, mix, write_w, d_upd_, model_.hc_head_read(),
            model_.output_norm(), d_cur_, N, D, cfg.rms_eps, stream_)) {
      if (error) *error = "nemochonk: hc_write+head_read failed";
      return false;
    }
    return true;
  };

  // Pre-mixer read for layer 0 (or final head read when n_layer == 0).
  {
    ScopedGpuTimer tm(prof_ ? &prof_->hc_norm_ms : nullptr, stream_);
    if (cfg.n_layer == 0) {
      if (!kernels::LaunchHcReadRmsNorm(d_streams_, model_.hc_head_read(),
                                        model_.output_norm(), d_cur_, N, D,
                                        cfg.rms_eps, stream_)) {
        if (error) *error = "nemochonk: hc_head_read failed";
        return false;
      }
    } else if (model_.layer(0).is_moe) {
      const auto& L0 = model_.layer(0);
      if (!kernels::LaunchHcReadRmsNormPair(
              d_streams_, L0.hc_attn_read, L0.attn_norm, d_cur_, L0.hc_moe_read,
              L0.ffn_pre_exp_norm, d_shortcut_, N, D, cfg.rms_eps, stream_)) {
        if (error) *error = "nemochonk: hc_attn+moe_read failed";
        return false;
      }
    } else {
      const auto& L0 = model_.layer(0);
      if (!kernels::LaunchHcReadRmsNorm(d_streams_, L0.hc_attn_read,
                                        L0.attn_norm, d_cur_, N, D, cfg.rms_eps,
                                        stream_)) {
        if (error) *error = "nemochonk: hc_attn_read failed";
        return false;
      }
    }
  }

  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    const auto& L = model_.layer(il);

    // Mixer: GDP or MQA+Indexer
    if (L.is_gdp) {
      const int gslot = cfg.gdp_slot[il];
      {
        ScopedGpuTimer tm(prof_ ? &prof_->gdp_gemm_ms : nullptr, stream_);
        if (N <= 7) {
          if (L.wq.kind == L.ssm_alpha.kind) {
            kernels::MultiDenseProj mp{};
            mp.count = 6;
            mp.w[0] = L.wq;        mp.y[0] = d_q_;     mp.out_dim[0] = gdp_q;
            mp.w[1] = L.wk;        mp.y[1] = d_k_;     mp.out_dim[1] = gdp_k;
            mp.w[2] = L.wv;        mp.y[2] = d_v_;     mp.out_dim[2] = gdp_v;
            mp.w[3] = L.wg;        mp.y[3] = d_g_;     mp.out_dim[3] = gdp_inner;
            mp.w[4] = L.ssm_alpha; mp.y[4] = d_alpha_; mp.out_dim[4] = static_cast<int>(cfg.ssm_n_group);
            mp.w[5] = L.ssm_beta;  mp.y[5] = d_beta_;  mp.out_dim[5] = static_cast<int>(cfg.ssm_householder_count * cfg.ssm_n_group);
            if (!kernels::LaunchDenseMultiLinear(mp, d_cur_, N, D, stream_)) {
              if (error) *error = "nemochonk: GDP fused projections failed";
              return false;
            }
          } else if (N > 8 && L.wq.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.wk.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.wv.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.wg.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.ssm_alpha.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.ssm_beta.kind != kernels::DenseWeight::Kind::kBf16 &&
                   (D & 63) == 0 && kernels::IsRdna3DenseWmmaAvailable()) {
          if (!kernels::LaunchPackF32ToX16(d_cur_, d_bf16_tmp_, N, D, stream_) ||
              !kernels::LaunchDenseLinearX16(L.wq, d_bf16_tmp_, d_q_, N, D,
                                             gdp_q, false, stream_) ||
              !kernels::LaunchDenseLinearX16(L.wk, d_bf16_tmp_, d_k_, N, D,
                                             gdp_k, false, stream_) ||
              !kernels::LaunchDenseLinearX16(L.wv, d_bf16_tmp_, d_v_, N, D,
                                             gdp_v, false, stream_) ||
              !kernels::LaunchDenseLinearX16(
                  L.ssm_alpha, d_bf16_tmp_, d_alpha_, N, D,
                  static_cast<int>(cfg.ssm_n_group), false, stream_) ||
              !kernels::LaunchDenseLinearX16(
                  L.ssm_beta, d_bf16_tmp_, d_beta_, N, D,
                  static_cast<int>(cfg.ssm_householder_count * cfg.ssm_n_group),
                  false, stream_) ||
              !kernels::LaunchDenseLinearX16(L.wg, d_bf16_tmp_, d_g_, N, D,
                                             gdp_inner, false, stream_)) {
            if (error) *error = "nemochonk: GDP X16 projections failed";
            return false;
          }
        } else {
            kernels::MultiDenseProj mp_main{};
            mp_main.count = 4;
            mp_main.w[0] = L.wq; mp_main.y[0] = d_q_; mp_main.out_dim[0] = gdp_q;
            mp_main.w[1] = L.wk; mp_main.y[1] = d_k_; mp_main.out_dim[1] = gdp_k;
            mp_main.w[2] = L.wv; mp_main.y[2] = d_v_; mp_main.out_dim[2] = gdp_v;
            mp_main.w[3] = L.wg; mp_main.y[3] = d_g_; mp_main.out_dim[3] = gdp_inner;
            kernels::MultiDenseProj mp_ab{};
            mp_ab.count = 2;
            mp_ab.w[0] = L.ssm_alpha; mp_ab.y[0] = d_alpha_; mp_ab.out_dim[0] = static_cast<int>(cfg.ssm_n_group);
            mp_ab.w[1] = L.ssm_beta;  mp_ab.y[1] = d_beta_;  mp_ab.out_dim[1] = static_cast<int>(cfg.ssm_householder_count * cfg.ssm_n_group);
            if (!kernels::LaunchDenseMultiLinear(mp_main, d_cur_, N, D,
                                                 stream_) ||
                !kernels::LaunchDenseMultiLinear(mp_ab, d_cur_, N, D,
                                                 stream_)) {
              if (error) *error = "nemochonk: GDP split fused projections failed";
              return false;
            }
          }
        } else if (N > 8 && L.wq.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.wk.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.wv.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.wg.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.ssm_alpha.kind != kernels::DenseWeight::Kind::kBf16 &&
                   L.ssm_beta.kind != kernels::DenseWeight::Kind::kBf16 &&
                   (D & 63) == 0 && kernels::IsRdna3DenseWmmaAvailable()) {
          if (!kernels::LaunchPackF32ToX16(d_cur_, d_bf16_tmp_, N, D, stream_) ||
              !kernels::LaunchDenseLinearX16(L.wq, d_bf16_tmp_, d_q_, N, D,
                                             gdp_q, false, stream_) ||
              !kernels::LaunchDenseLinearX16(L.wk, d_bf16_tmp_, d_k_, N, D,
                                             gdp_k, false, stream_) ||
              !kernels::LaunchDenseLinearX16(L.wv, d_bf16_tmp_, d_v_, N, D,
                                             gdp_v, false, stream_) ||
              !kernels::LaunchDenseLinearX16(
                  L.ssm_alpha, d_bf16_tmp_, d_alpha_, N, D,
                  static_cast<int>(cfg.ssm_n_group), false, stream_) ||
              !kernels::LaunchDenseLinearX16(
                  L.ssm_beta, d_bf16_tmp_, d_beta_, N, D,
                  static_cast<int>(cfg.ssm_householder_count * cfg.ssm_n_group),
                  false, stream_) ||
              !kernels::LaunchDenseLinearX16(L.wg, d_bf16_tmp_, d_g_, N, D,
                                             gdp_inner, false, stream_)) {
            if (error) *error = "nemochonk: GDP X16 projections failed";
            return false;
          }
        } else {
          if (!kernels::LaunchDenseLinear(hipblas_, L.wq, d_cur_, d_q_,
                                          d_bf16_tmp_, d_w_bf16_scratch_, N, D,
                                          gdp_q, false, stream_) ||
              !kernels::LaunchDenseLinear(hipblas_, L.wk, d_cur_, d_k_,
                                          d_bf16_tmp_, d_w_bf16_scratch_, N, D,
                                          gdp_k, false, stream_) ||
              !kernels::LaunchDenseLinear(hipblas_, L.wv, d_cur_, d_v_,
                                          d_bf16_tmp_, d_w_bf16_scratch_, N, D,
                                          gdp_v, false, stream_) ||
              !kernels::LaunchDenseLinear(
                  hipblas_, L.ssm_alpha, d_cur_, d_alpha_, d_bf16_tmp_,
                  d_w_bf16_scratch_, N, D, static_cast<int>(cfg.ssm_n_group),
                  false, stream_) ||
              !kernels::LaunchDenseLinear(
                  hipblas_, L.ssm_beta, d_cur_, d_beta_, d_bf16_tmp_,
                  d_w_bf16_scratch_, N, D,
                  static_cast<int>(cfg.ssm_householder_count * cfg.ssm_n_group),
                  false, stream_) ||
              !kernels::LaunchDenseLinear(hipblas_, L.wg, d_cur_, d_g_,
                                          d_bf16_tmp_, d_w_bf16_scratch_, N, D,
                                          gdp_inner, false, stream_)) {
            if (error) *error = "nemochonk: GDP projections failed";
            return false;
          }
        }
      }
      {
        ScopedGpuTimer tm(prof_ ? &prof_->gdp_conv_rec_ms : nullptr, stream_);
        if (!kernels::LaunchGdpConv1dSilu(
                d_q_, d_k_, d_v_, L.ssm_conv1d, state->gdp_conv_state[gslot],
                d_gdp_mixed_, N, gdp_q, gdp_k, gdp_v,
                static_cast<int>(cfg.ssm_conv_kernel), true, stream_,
                record_gdp_steps ? d_step_conv_[gslot] : nullptr) ||
            !kernels::LaunchGdpRecurrence(
                d_gdp_mixed_, d_alpha_, d_beta_, L.ssm_a, L.ssm_dt_b,
                state->gdp_ssm_state[gslot], d_gdp_out_, N,
                static_cast<int>(cfg.ssm_n_group),
                static_cast<int>(cfg.ssm_d_state),
                static_cast<int>(cfg.ssm_v_head_dim),
                static_cast<int>(cfg.ssm_householder_count), cfg.ssm_decay_min,
                true, stream_, record_gdp_steps ? d_step_ssm_[gslot] : nullptr,
                record_gdp_steps ? nullptr : &gdp_chunk_scratch_) ||
            !kernels::LaunchGdpGateRmsNorm(
                d_gdp_out_, d_g_, L.ssm_norm, N,
                static_cast<int>(cfg.ssm_n_group),
                static_cast<int>(cfg.ssm_v_head_dim), cfg.rms_eps, stream_)) {
          if (error) *error = "nemochonk: GDP conv/rec failed";
          return false;
        }
      }
      {
        ScopedGpuTimer tm(prof_ ? &prof_->gdp_gemm_ms : nullptr, stream_);
        if (!RunDensePrefill(L.wo, d_gdp_out_, d_upd_, N, gdp_inner, D, false)) {
          if (error) *error = "nemochonk: GDP wo failed";
          return false;
        }
      }
    } else {
      const int mslot = cfg.mqa_slot[il];
      const bool fp8 = (state->kv_cache_mode == KvCacheMode::kFp8);
      const MqaCacheView cv =
          fp8 ? MqaCacheView{.fp8 = true,
                             .kv8 = state->kv_cache_fp8[mslot],
                             .idx8 = state->idx_k_cache_fp8[mslot]}
              : MqaCacheView{.fp8 = false,
                             .k16 = state->k_cache[mslot],
                             .v16 = state->v_cache[mslot],
                             .idx16 = state->idx_k_cache[mslot]};
      ScopedGpuTimer tm(prof_ ? &prof_->mqa_attn_ms : nullptr, stream_);
      if (!RunMqaBlock(L, d_cur_, cv, d_upd_, pos0, N, error)) {
        return false;
      }
    }

    // FFN: None, Dense, or Latent MoE (fused write + next-read!)
    if (!L.has_ffn) {
      if (!write_and_prep_next(L.hc_attn_mix, L.hc_attn_write, il + 1)) {
        return false;
      }
      continue;
    }

    {
      ScopedGpuTimer tm(prof_ ? &prof_->hc_norm_ms : nullptr, stream_);
      if (!kernels::LaunchHcWriteReadRmsNorm(
              d_streams_, L.hc_attn_mix, L.hc_attn_write, d_upd_, L.hc_ffn_read,
              L.ffn_norm, d_cur_, N, D, cfg.rms_eps, stream_)) {
        if (error) *error = "nemochonk: hc_attn_write+ffn_read failed";
        return false;
      }
    }

    if (L.is_moe) {
      if (!RunMoeBlock(L, d_cur_, d_shortcut_, d_upd_, N, error)) return false;
    } else {
      ScopedGpuTimer tm(prof_ ? &prof_->dense_ffn_ms : nullptr, stream_);
      const int n_ff = static_cast<int>(cfg.n_ff[il]);
      const bool fuse_act = (N <= 7);
      const bool use_x16_ffn =
          (N > 8 && L.ffn_up.kind != kernels::DenseWeight::Kind::kBf16 &&
           L.ffn_down.kind != kernels::DenseWeight::Kind::kBf16 &&
           (D & 63) == 0 && (n_ff & 63) == 0 &&
           kernels::IsRdna3DenseWmmaAvailable());
      bool ffn_ok = false;
      if (use_x16_ffn) {
        auto* mid_x16 = reinterpret_cast<std::uint16_t*>(d_ffn_mid_);
        ffn_ok =
            kernels::LaunchPackF32ToX16(d_cur_, d_bf16_tmp_, N, D, stream_) &&
            kernels::LaunchDenseLinearX16Crelu2ToX16(
                L.ffn_up, d_bf16_tmp_, mid_x16, N, D, n_ff, cfg.relu_clamp,
                stream_) &&
            kernels::LaunchDenseLinearX16(L.ffn_down, mid_x16, d_upd_, N, n_ff,
                                          D, false, stream_);
      } else {
        ffn_ok =
            kernels::LaunchDenseLinear(hipblas_, L.ffn_up, d_cur_, d_ffn_mid_,
                                       d_bf16_tmp_, d_w_bf16_scratch_, N, D,
                                       n_ff, false, stream_,
                                       fuse_act ? cfg.relu_clamp : 0.0f) &&
            (fuse_act ||
             kernels::LaunchClampedReluSqr(
                 d_ffn_mid_, d_ffn_mid_, static_cast<std::size_t>(N) * n_ff,
                 cfg.relu_clamp, stream_)) &&
            kernels::LaunchDenseLinear(hipblas_, L.ffn_down, d_ffn_mid_, d_upd_,
                                       d_bf16_tmp_, d_w_bf16_scratch_, N, n_ff,
                                       D, false, stream_);
      }
      if (!ffn_ok) {
        if (error) *error = "nemochonk: dense FFN failed";
        return false;
      }
    }

    if (!write_and_prep_next(L.hc_ffn_mix, L.hc_ffn_write, il + 1)) {
      return false;
    }
  }

  // Final head read + output_norm is already in d_cur_ via write_and_prep_next.

  // Save last token hidden state for MTP
  if (hipMemcpyAsync(state->last_hidden,
                     d_cur_ + static_cast<std::size_t>(N - 1) * D,
                     static_cast<std::size_t>(D) * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
    if (error) *error = "nemochonk: failed to save last_hidden";
    return false;
  }
  if (d_hidden_out != nullptr) {
    if (hipMemcpyAsync(d_hidden_out, d_cur_,
                       static_cast<std::size_t>(N) * D * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
      if (error) *error = "nemochonk: failed to copy d_hidden_out";
      return false;
    }
  }

  if (compute_logits && d_logits_out != nullptr) {
    ScopedGpuTimer tm(prof_ ? &prof_->lm_head_ms : nullptr, stream_);
    const int n_out = all_logits ? N : 1;
    const float* h_src =
        all_logits ? d_cur_ : (d_cur_ + static_cast<std::size_t>(N - 1) * D);
    if (!kernels::LaunchDenseLinear(hipblas_, model_.output(), h_src,
                                    d_logits_out, d_bf16_tmp_, nullptr, n_out,
                                    D, static_cast<int>(cfg.vocab_size), false,
                                    stream_)) {
      if (error) *error = "nemochonk: output lm_head failed";
      return false;
    }
  }

  state->pos += static_cast<std::uint32_t>(N);
  return true;
}

bool ForwardEngine::ForwardTrunk(SessionState* state,
                                 std::span<const std::int32_t> tokens,
                                 bool all_logits,
                                 std::vector<float>* host_logits,
                                 float* d_hidden_out, std::string* error,
                                 bool record_gdp_steps, ImageInputs* images) {
  if (tokens.empty()) return true;
  if (state->pos + tokens.size() > state->max_ctx) {
    if (error) *error = "nemochonk: sequence exceeds max_ctx";
    return false;
  }
  const auto& cfg = model_.config();
  if (!ValidateTokenIds(tokens, cfg.vocab_size, error)) return false;
  const int total_n = static_cast<int>(tokens.size());
  if (all_logits && total_n > max_logits_tokens_) {
    if (error) *error = "nemochonk: all_logits batch exceeds max_logits_tokens";
    return false;
  }
  if (record_gdp_steps && total_n > kMaxVerifyTokens) {
    if (error) *error = "nemochonk: record_gdp_steps exceeds kMaxVerifyTokens";
    return false;
  }

  for (int off = 0; off < total_n; off += kMaxPrefillChunk) {
    const int chunk = std::min(kMaxPrefillChunk, total_n - off);
    const bool is_last = (off + chunk == total_n);
    const bool want_logits =
        (host_logits != nullptr) && (all_logits || is_last);
    float* hidden_dst =
        d_hidden_out
            ? (d_hidden_out + static_cast<std::size_t>(off) * cfg.d_model)
            : nullptr;
    if (!RunChunk(state, tokens.subspan(off, chunk), want_logits, all_logits,
                  d_logits_, hidden_dst, record_gdp_steps, images, error)) {
      return false;
    }
  }

  if (host_logits != nullptr) {
    const std::size_t n_rows = all_logits ? tokens.size() : 1u;
    host_logits->resize(n_rows * cfg.vocab_size);
    if (hipMemcpyAsync(host_logits->data(), d_logits_,
                       host_logits->size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream_) != hipSuccess) {
      if (error) *error = "nemochonk: D2H logits copy failed";
      return false;
    }
  }
  if (hipStreamSynchronize(stream_) != hipSuccess) {
    if (error) *error = "nemochonk: hipStreamSynchronize failed";
    return false;
  }
  return true;
}

bool ForwardEngine::RestoreGdpStep(SessionState* state, int step_idx,
                                   std::string* error) {
  if (step_idx < 0 || step_idx >= kMaxVerifyTokens) {
    if (error) *error = "nemochonk: RestoreGdpStep step_idx out of range";
    return false;
  }
  const auto& cfg = model_.config();
  const std::size_t conv_elems =
      static_cast<std::size_t>(cfg.ssm_conv_kernel - 1) * cfg.GdpChannels();
  const std::size_t ssm_elems =
      static_cast<std::size_t>(cfg.ssm_n_group) * cfg.ssm_d_state *
      cfg.ssm_v_head_dim;
  for (std::uint32_t g = 0; g < cfg.n_gdp_layers; ++g) {
    if (hipMemcpyAsync(state->gdp_conv_state[g],
                       d_step_conv_[g] +
                           static_cast<std::size_t>(step_idx) * conv_elems,
                       conv_elems * sizeof(float), hipMemcpyDeviceToDevice,
                       stream_) != hipSuccess ||
        hipMemcpyAsync(state->gdp_ssm_state[g],
                       d_step_ssm_[g] +
                           static_cast<std::size_t>(step_idx) * ssm_elems,
                       ssm_elems * sizeof(float), hipMemcpyDeviceToDevice,
                       stream_) != hipSuccess) {
      if (error) *error = "nemochonk: RestoreGdpStep D2D copy failed";
      return false;
    }
  }
  return true;
}

bool ForwardEngine::ForwardMtp(SessionState* state,
                               std::span<const std::int32_t> tokens,
                               const float* d_h_in, bool all_logits,
                               std::vector<float>* host_logits, float* d_h_out,
                               std::string* error, ImageInputs* images) {
  if (!model_.has_mtp()) {
    if (error) *error = "nemochonk: model has no MTP layer";
    return false;
  }
  const bool has_mtp_cache =
      (state->kv_cache_mode == KvCacheMode::kFp8)
          ? (state->mtp_kv_cache_fp8 != nullptr &&
             state->mtp_idx_k_cache_fp8 != nullptr)
          : (state->mtp_k_cache != nullptr && state->mtp_v_cache != nullptr &&
             state->mtp_idx_k_cache != nullptr);
  if (!has_mtp_cache) {
    if (error) *error = "nemochonk: session has no allocated MTP cache";
    return false;
  }
  if (tokens.empty()) return true;
  const auto& cfg = model_.config();
  if (!ValidateTokenIds(tokens, cfg.vocab_size, error)) return false;
  const auto& L = model_.mtp_layer();
  const int N = static_cast<int>(tokens.size());
  const int D = static_cast<int>(cfg.d_model);
  if (N > kMaxPrefillChunk || state->mtp_pos + N > state->max_ctx) {
    if (error) *error = "nemochonk: MTP batch or context overflow";
    return false;
  }

  if (hipMemcpyAsync(d_tokens_, tokens.data(),
                     static_cast<std::size_t>(N) * sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      !kernels::LaunchEmbedGatherBf16(model_.tok_embd(), d_tokens_, d_cur_, N,
                                      D, static_cast<int>(cfg.vocab_size),
                                      stream_)) {
    if (error && error->empty()) *error = "nemochonk: MTP embed failed";
    return false;
  }
  // Overlay vision embeddings for tokens[k] which correspond to trunk position
  // (state->mtp_pos + 1 + k).
  if (images != nullptr) {
    const std::size_t tok_pos0 = static_cast<std::size_t>(state->mtp_pos) + 1u;
    const auto spans = images->Spans();
    for (std::size_t si = 0; si < spans.size(); ++si) {
      const auto& sp = spans[si];
      const std::size_t lo = std::max<std::size_t>(sp.first, tok_pos0);
      const std::size_t hi = std::min<std::size_t>(sp.End(), tok_pos0 + N);
      if (lo >= hi) continue;
      const float* emb = images->Embeddings(si, error);
      if (emb == nullptr) return false;
      const std::size_t src_off = (lo - sp.first) * static_cast<std::size_t>(D);
      const std::size_t dst_off = (lo - tok_pos0) * static_cast<std::size_t>(D);
      const std::size_t copy_bytes =
          (hi - lo) * static_cast<std::size_t>(D) * sizeof(float);
      if (hipMemcpyAsync(d_cur_ + dst_off, emb + src_off, copy_bytes,
                         hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
        if (error) *error = "nemochonk: MTP vision embedding copy failed";
        return false;
      }
    }
  }
  const bool cache_only = !host_logits && !d_h_out;
  const auto finish = [&]() {
    state->mtp_pos += static_cast<std::uint32_t>(N);
    if (hipStreamSynchronize(stream_) != hipSuccess) {
      if (error) *error = "nemochonk: MTP sync failed";
      return false;
    }
    return true;
  };

  const MqaCacheView mtp_cv =
      (state->kv_cache_mode == KvCacheMode::kFp8)
          ? MqaCacheView{.fp8 = true,
                         .kv8 = state->mtp_kv_cache_fp8,
                         .idx8 = state->mtp_idx_k_cache_fp8}
          : MqaCacheView{.fp8 = false,
                         .k16 = state->mtp_k_cache,
                         .v16 = state->mtp_v_cache,
                         .idx16 = state->mtp_idx_k_cache};
  if (!kernels::LaunchMtpConcatNorms(d_cur_, L.enorm, d_h_in, L.hnorm,
                                     d_mtp_concat_, N, D, cfg.rms_eps,
                                     stream_) ||
      !RunDensePrefill(L.eh_proj, d_mtp_concat_, d_mtp_x_, N, 2 * D, D, false) ||
      !kernels::LaunchRmsNorm(d_mtp_x_, L.attn_norm, d_cur_, N, D, cfg.rms_eps,
                              stream_) ||
      !RunMqaBlock(L, d_cur_, mtp_cv, cache_only ? nullptr : d_upd_,
                   static_cast<int>(state->mtp_pos), N, error)) {
    if (error && error->empty()) *error = "nemochonk: MTP cache update failed";
    return false;
  }
  if (cache_only) return finish();

  if (!kernels::LaunchAddF32(d_mtp_x_, d_upd_, d_mtp_res_,
                             static_cast<std::size_t>(N) * D, stream_) ||
      !kernels::LaunchRmsNorm(d_mtp_res_, L.ffn_norm, d_cur_, N, D, cfg.rms_eps,
                              stream_)) {
    if (error && error->empty()) *error = "nemochonk: MTP pre-MoE failed";
    return false;
  }

  const float* routed_in = d_cur_;
  if (L.ffn_pre_exp_norm != nullptr) {
    if (!kernels::LaunchRmsNorm(d_mtp_x_, L.ffn_pre_exp_norm, d_shortcut_, N, D,
                                cfg.rms_eps, stream_)) {
      if (error) *error = "nemochonk: MTP ffn_pre_exp_norm failed";
      return false;
    }
    routed_in = d_shortcut_;
  }

  if (!RunMoeBlock(L, d_cur_, routed_in, d_upd_, N, error) ||
      !kernels::LaunchAddF32(d_mtp_res_, d_upd_, d_cur_,
                             static_cast<std::size_t>(N) * D, stream_) ||
      !kernels::LaunchRmsNorm(d_cur_, L.shared_head_norm, d_cur_, N, D,
                              cfg.rms_eps, stream_)) {
    if (error && error->empty()) *error = "nemochonk: MTP MoE/norm failed";
    return false;
  }

  if (d_h_out != nullptr) {
    if (hipMemcpyAsync(d_h_out, d_cur_,
                       static_cast<std::size_t>(N) * D * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
      if (error) *error = "nemochonk: MTP d_h_out copy failed";
      return false;
    }
  }

  if (host_logits != nullptr) {
    const int n_out = all_logits ? N : 1;
    const float* h_src =
        all_logits ? d_cur_ : (d_cur_ + static_cast<std::size_t>(N - 1) * D);
    if (!kernels::LaunchDenseLinear(hipblas_, model_.output(), h_src, d_logits_,
                                    d_bf16_tmp_, nullptr, n_out, D,
                                    static_cast<int>(cfg.vocab_size), false,
                                    stream_)) {
      if (error) *error = "nemochonk: MTP lm_head failed";
      return false;
    }
    host_logits->resize(static_cast<std::size_t>(n_out) * cfg.vocab_size);
    if (hipMemcpyAsync(host_logits->data(), d_logits_,
                       host_logits->size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream_) != hipSuccess) {
      if (error) *error = "nemochonk: MTP D2H logits failed";
      return false;
    }
  }

  return finish();
}

bool ForwardEngine::ForwardMtpGreedy(SessionState* state, std::int32_t token,
                                     const float* d_h_in, float* d_h_out,
                                     std::int32_t* out_token, float* out_prob,
                                     std::string* error,
                                     std::uint32_t draft_vocab_override) {
  if (!model_.has_mtp()) {
    if (error) *error = "nemochonk: model has no MTP layer";
    return false;
  }
  const bool has_mtp_cache =
      (state->kv_cache_mode == KvCacheMode::kFp8)
          ? (state->mtp_kv_cache_fp8 != nullptr &&
             state->mtp_idx_k_cache_fp8 != nullptr)
          : (state->mtp_k_cache != nullptr && state->mtp_v_cache != nullptr &&
             state->mtp_idx_k_cache != nullptr);
  if (!has_mtp_cache) {
    if (error) *error = "nemochonk: session has no allocated MTP cache";
    return false;
  }
  const auto& cfg = model_.config();
  if (!ValidateTokenIds(std::span<const std::int32_t>(&token, 1),
                        cfg.vocab_size, error)) {
    return false;
  }
  const auto& L = model_.mtp_layer();
  const int D = static_cast<int>(cfg.d_model);
  if (state->mtp_pos + 1u > state->max_ctx) {
    if (error) *error = "nemochonk: MTP context overflow";
    return false;
  }

  const MqaCacheView mtp_cv =
      (state->kv_cache_mode == KvCacheMode::kFp8)
          ? MqaCacheView{.fp8 = true,
                         .kv8 = state->mtp_kv_cache_fp8,
                         .idx8 = state->mtp_idx_k_cache_fp8}
          : MqaCacheView{.fp8 = false,
                         .k16 = state->mtp_k_cache,
                         .v16 = state->mtp_v_cache,
                         .idx16 = state->mtp_idx_k_cache};
  if (hipMemcpyAsync(d_tokens_, &token, sizeof(std::int32_t),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      !kernels::LaunchEmbedGatherBf16(model_.tok_embd(), d_tokens_, d_cur_, 1,
                                      D, static_cast<int>(cfg.vocab_size),
                                      stream_) ||
      !kernels::LaunchMtpConcatNorms(d_cur_, L.enorm, d_h_in, L.hnorm,
                                     d_mtp_concat_, 1, D, cfg.rms_eps,
                                     stream_) ||
      !kernels::LaunchDenseLinear(hipblas_, L.eh_proj, d_mtp_concat_, d_mtp_x_,
                                  d_bf16_tmp_, d_w_bf16_scratch_, 1, 2 * D, D,
                                  false, stream_) ||
      !kernels::LaunchRmsNorm(d_mtp_x_, L.attn_norm, d_cur_, 1, D, cfg.rms_eps,
                              stream_) ||
      !RunMqaBlock(L, d_cur_, mtp_cv, d_upd_,
                   static_cast<int>(state->mtp_pos), 1, error) ||
      !kernels::LaunchAddF32(d_mtp_x_, d_upd_, d_mtp_res_, D, stream_) ||
      !kernels::LaunchRmsNorm(d_mtp_res_, L.ffn_norm, d_cur_, 1, D, cfg.rms_eps,
                              stream_)) {
    if (error && error->empty()) *error = "nemochonk: MTP greedy pre-MoE failed";
    return false;
  }

  const float* routed_in = d_cur_;
  if (L.ffn_pre_exp_norm != nullptr) {
    if (!kernels::LaunchRmsNorm(d_mtp_x_, L.ffn_pre_exp_norm, d_shortcut_, 1, D,
                                cfg.rms_eps, stream_)) {
      if (error) *error = "nemochonk: MTP greedy ffn_pre_exp_norm failed";
      return false;
    }
    routed_in = d_shortcut_;
  }

  if (!RunMoeBlock(L, d_cur_, routed_in, d_upd_, 1, error) ||
      !kernels::LaunchAddF32(d_mtp_res_, d_upd_, d_cur_, D, stream_) ||
      !kernels::LaunchRmsNorm(d_cur_, L.shared_head_norm, d_cur_, 1, D,
                              cfg.rms_eps, stream_)) {
    if (error && error->empty()) *error = "nemochonk: MTP greedy MoE failed";
    return false;
  }

  if (d_h_out != nullptr) {
    if (hipMemcpyAsync(d_h_out, d_cur_, static_cast<std::size_t>(D) * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
      if (error) *error = "nemochonk: MTP greedy d_h_out copy failed";
      return false;
    }
  }

  const auto q4_head = model_.output_draft_q4();
  const bool use_q4_head = (q4_head.qs != nullptr &&
                            q4_head.scales != nullptr &&
                            model_.output_draft_vocab() > 0);
  const std::uint32_t dv =
      use_q4_head
          ? ((draft_vocab_override > 0)
                 ? std::min(draft_vocab_override, model_.output_draft_vocab())
                 : model_.output_draft_vocab())
          : cfg.vocab_size;
  const bool lm_ok =
      use_q4_head
          ? kernels::LaunchQ4Gemv1(q4_head, d_cur_, d_logits_, D,
                                   static_cast<int>(dv), stream_)
          : kernels::LaunchDenseLinear(hipblas_, model_.output(), d_cur_,
                                       d_logits_, d_bf16_tmp_, nullptr, 1, D,
                                       static_cast<int>(cfg.vocab_size), false,
                                       stream_);
  if (!lm_ok ||
      !kernels::LaunchArgmaxConfidence(d_logits_, static_cast<int>(dv),
                                       argmax_scratch_, stream_)) {
    if (error) *error = "nemochonk: MTP greedy lm_head/argmax failed";
    return false;
  }

  std::int32_t host_id = 0;
  float host_prob = 0.0f;
  if (hipMemcpyAsync(&host_id, argmax_scratch_.out_id, sizeof(std::int32_t),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipMemcpyAsync(&host_prob, argmax_scratch_.out_prob, sizeof(float),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipStreamSynchronize(stream_) != hipSuccess) {
    if (error) *error = "nemochonk: MTP greedy D2H failed";
    return false;
  }

  state->mtp_pos += 1u;
  *out_token = host_id;
  *out_prob = host_prob;
  return true;
}

}  // namespace gufo::models::nemochonk
