#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "kernels/rocm/nemochonk_kernels.h"
#include "runtime/attention_options.hpp"
#include "runtime/mtp_cost.hpp"
#include "runtime/tokenizer.hpp"

namespace gufo::models::nemochonk {

enum class MtpPolicy { kClassic, kConservative, kCost };

enum class KvCacheMode : std::uint8_t { kFp16 = 0, kFp8 = 1 };

constexpr const char* KvCacheModeName(KvCacheMode mode) noexcept {
  return (mode == KvCacheMode::kFp8) ? "fp8" : "fp16";
}

struct Config {
  std::uint32_t block_count{41};
  std::uint32_t nextn_layers{1};
  std::uint32_t n_layer{40};
  std::uint32_t context_length{1048576};
  std::uint32_t d_model{3072};
  std::uint32_t vocab_size{262144};

  // MQA attention
  std::uint32_t n_head{16};
  std::uint32_t head_dim{256};

  // Lightning Indexer
  std::uint32_t indexer_n_head{4};
  std::uint32_t indexer_head_size{128};
  std::uint32_t indexer_top_k{2048};

  // GDP (Gated DeltaProduct)
  std::uint32_t ssm_conv_kernel{4};
  std::uint32_t ssm_n_group{24};
  std::uint32_t ssm_d_state{128};
  std::uint32_t ssm_d_inner{1536};
  std::uint32_t ssm_v_head_dim{64};
  std::uint32_t ssm_householder_count{3};
  float ssm_decay_min{0.0f};

  // Hyper-Connections & norms
  std::uint32_t hc_mult{3};
  float rms_eps{1e-5f};
  float ln_eps{1e-6f};
  float relu_clamp{16.0f};

  // MoE
  std::uint32_t n_expert{512};
  std::uint32_t n_expert_used{10};
  std::uint32_t n_expert_shared{1};
  std::uint32_t moe_latent_size{768};
  float expert_weights_scale{3.16f};
  bool expert_weights_norm{true};
  bool router_bias_on_logits{false};

  // Per-layer tables
  std::vector<std::uint32_t> n_head_kv;
  std::vector<std::uint32_t> n_ff;
  std::vector<std::uint32_t> n_ff_exp;
  std::vector<bool> is_gdp;
  std::vector<int> gdp_slot;
  std::vector<int> mqa_slot;

  std::uint32_t n_gdp_layers{0};
  std::uint32_t n_mqa_layers{0};

  [[nodiscard]] std::uint32_t GdpChannels() const noexcept {
    return ssm_n_group *
           (ssm_d_state + ssm_householder_count * (ssm_d_state + ssm_v_head_dim));
  }
};

struct LayerWeights {
  bool is_gdp{false};
  bool has_ffn{false};
  bool is_moe{false};
  bool is_mtp{false};

  const float* attn_norm{nullptr};
  const float* hc_attn_read{nullptr};
  const float* hc_attn_write{nullptr};
  const float* hc_attn_mix{nullptr};

  kernels::DenseWeight wq{};
  kernels::DenseWeight wk{};
  kernels::DenseWeight wv{};
  kernels::DenseWeight wo{};

  kernels::DenseWeight wg{};
  kernels::DenseWeight ssm_alpha{};
  kernels::DenseWeight ssm_beta{};
  const float* ssm_conv1d{nullptr};
  const float* ssm_a{nullptr};
  const float* ssm_dt_b{nullptr};
  const float* ssm_norm{nullptr};

  const float* idx_q_norm{nullptr};
  const float* idx_q_norm_b{nullptr};
  const float* idx_k_norm{nullptr};
  const float* idx_k_norm_b{nullptr};
  kernels::DenseWeight idx_q_b{};
  kernels::DenseWeight idx_k{};
  const float* idx_proj{nullptr};

  const float* ffn_norm{nullptr};
  const float* hc_ffn_read{nullptr};
  const float* hc_ffn_write{nullptr};
  const float* hc_ffn_mix{nullptr};

  kernels::DenseWeight ffn_up{};
  kernels::DenseWeight ffn_down{};

  const float* hc_moe_read{nullptr};
  const float* ffn_pre_exp_norm{nullptr};
  const float* ffn_gate_inp{nullptr};
  const float* exp_probs_b{nullptr};
  const float* ffn_routed_norm{nullptr};
  kernels::DenseWeight ffn_latent_down{};
  kernels::DenseWeight ffn_latent_up{};
  kernels::DenseWeight ffn_up_shexp{};
  kernels::DenseWeight ffn_down_shexp{};
  kernels::Mxfp4SoA ffn_up_exps{};
  kernels::Mxfp4SoA ffn_down_exps{};

  kernels::DenseWeight eh_proj{};
  const float* enorm{nullptr};
  const float* hnorm{nullptr};
  const float* shared_head_norm{nullptr};
};

struct ImageSpan {
  std::size_t first{0};
  std::size_t count{0};
  [[nodiscard]] std::size_t End() const noexcept { return first + count; }
};

class ImageInputs {
public:
  virtual ~ImageInputs() = default;
  [[nodiscard]] virtual std::span<const ImageSpan> Spans() const = 0;
  /// Returns device pointer to [count, d_model] F32 embeddings for span `index`,
  /// or nullptr on error. Rows whose token is [IMG_BREAK]/[IMG_END] may be
  /// filled by the image encoder or replaced selectively via `RowMask`.
  [[nodiscard]] virtual const float* Embeddings(std::size_t index,
                                                std::string* error) = 0;
};

class Model {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  static constexpr std::uint32_t kDefaultMtpDraftVocab = 131072;

  [[nodiscard]] static std::unique_ptr<Model> Load(
      const std::filesystem::path& gguf_path, std::string* error,
      DenseQuantMode dense_quant = DenseQuantMode::kBf16,
      std::uint32_t mtp_draft_vocab = kDefaultMtpDraftVocab,
      bool enable_mtp_draft_head = true);

  [[nodiscard]] static std::unique_ptr<Model> CreateSyntheticForTest(
      Config cfg, bool has_mtp,
      DenseQuantMode dense_quant = DenseQuantMode::kBf16);

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] const Tokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] bool has_mtp() const noexcept { return has_mtp_; }
  [[nodiscard]] DenseQuantMode dense_quant() const noexcept {
    return dense_quant_;
  }
  [[nodiscard]] std::size_t weight_bytes() const noexcept {
    return weight_bytes_;
  }

  [[nodiscard]] const std::uint16_t* tok_embd() const noexcept {
    return tok_embd_;
  }
  [[nodiscard]] kernels::DenseWeight output() const noexcept { return output_; }
  [[nodiscard]] kernels::Q4SoA output_draft_q4() const noexcept {
    return output_draft_q4_;
  }
  [[nodiscard]] std::uint32_t output_draft_vocab() const noexcept {
    return output_draft_vocab_;
  }
  [[nodiscard]] const float* output_norm() const noexcept {
    return output_norm_;
  }
  [[nodiscard]] const float* hc_head_read() const noexcept {
    return hc_head_read_;
  }
  [[nodiscard]] const LayerWeights& layer(std::uint32_t i) const noexcept {
    return layers_[i];
  }
  [[nodiscard]] const LayerWeights& mtp_layer() const noexcept {
    return mtp_layer_;
  }

private:
  Model() = default;

  Config config_;
  std::unique_ptr<Tokenizer> tokenizer_;
  std::vector<void*> owned_allocs_;
  std::size_t weight_bytes_{0};
  bool has_mtp_{false};
  DenseQuantMode dense_quant_{DenseQuantMode::kBf16};

  const std::uint16_t* tok_embd_{nullptr};
  kernels::DenseWeight output_{};
  kernels::Q4SoA output_draft_q4_{};
  std::uint32_t output_draft_vocab_{0};
  const float* output_norm_{nullptr};
  const float* hc_head_read_{nullptr};
  std::vector<LayerWeights> layers_;
  LayerWeights mtp_layer_{};
};

// Per-session mutable GPU state.
struct SessionState {
  KvCacheMode kv_cache_mode{KvCacheMode::kFp8};
  std::uint32_t max_ctx{0};
  std::uint32_t pos{0};
  std::uint32_t mtp_pos{0};

  std::vector<std::uint16_t*> k_cache;
  std::vector<std::uint16_t*> v_cache;
  std::vector<std::uint16_t*> idx_k_cache;

  std::vector<std::uint8_t*> kv_cache_fp8;
  std::vector<std::uint8_t*> idx_k_cache_fp8;

  std::vector<float*> gdp_conv_state;
  std::vector<float*> gdp_ssm_state;

  std::uint16_t* mtp_k_cache{nullptr};
  std::uint16_t* mtp_v_cache{nullptr};
  std::uint16_t* mtp_idx_k_cache{nullptr};

  std::uint8_t* mtp_kv_cache_fp8{nullptr};
  std::uint8_t* mtp_idx_k_cache_fp8{nullptr};

  float* last_hidden{nullptr};

  void* kv_arena{nullptr};
  void* gdp_arena{nullptr};
  std::size_t kv_arena_bytes{0};
  std::size_t gdp_arena_bytes{0};

  [[nodiscard]] std::size_t TotalBytes() const noexcept {
    return kv_arena_bytes + gdp_arena_bytes;
  }

  ~SessionState();
  SessionState() = default;
  SessionState(const SessionState&) = delete;
  SessionState& operator=(const SessionState&) = delete;

  [[nodiscard]] static std::unique_ptr<SessionState> Create(
      const Model& model, std::uint32_t max_ctx, std::string* error,
      KvCacheMode kv_mode = KvCacheMode::kFp8, bool enable_mtp = true);
  bool Reset(hipStream_t stream = nullptr);
};

// The probe records events on the engine stream without synchronizing
// between dependent kernels. Serving leaves the observer unset.
struct AttentionTrace {
  enum class Mark { kStart, kScores, kTopK, kMqa };
  virtual void Record(Mark mark, hipStream_t stream) = 0;
  virtual ~AttentionTrace() = default;
};

struct ProfileBreakdown {
  double hc_norm_ms{0};
  double gdp_gemm_ms{0};
  double gdp_conv_rec_ms{0};
  double mqa_gemm_ms{0};
  double mqa_attn_ms{0};
  double dense_ffn_ms{0};
  double moe_router_shared_ms{0};
  double moe_mxfp4_ms{0};
  double lm_head_ms{0};
  double other_ms{0};
};

// Shared execution scratch & hipBLAS handle.
class ForwardEngine {
public:
  static constexpr int kMaxPrefillChunk = 1024;
  static constexpr int kMaxIdxScoreBatch = 32;
  static constexpr int kMaxVerifyTokens = 8;

  void SetProfileBreakdown(ProfileBreakdown* prof) noexcept { prof_ = prof; }

  void SetAttentionTrace(AttentionTrace* trace) noexcept { trace_ = trace; }

  ~ForwardEngine();
  ForwardEngine(const ForwardEngine&) = delete;
  ForwardEngine& operator=(const ForwardEngine&) = delete;

  [[nodiscard]] static std::unique_ptr<ForwardEngine> Create(
      const Model& model, std::uint32_t max_ctx, std::string* error,
      AttentionOptions attention = {});

  // Runs trunk forward on `tokens` starting at `state->pos`.
  // If `record_gdp_steps` is true (requires tokens.size() <= kMaxVerifyTokens),
  // saves per-token GDP conv & ssm states into internal step buffers so
  // `RestoreGdpStep(state, step_idx)` can roll back to any accepted token in O(1)!
  bool ForwardTrunk(SessionState* state, std::span<const std::int32_t> tokens,
                    bool all_logits, std::vector<float>* host_logits,
                    float* d_hidden_out, std::string* error,
                    bool record_gdp_steps = false,
                    ImageInputs* images = nullptr);

  // Restores all 32 GDP layers' conv_state & ssm_state from step `step_idx`
  // (0 <= step_idx < last recorded verify count) after a partial MTP accept!
  bool RestoreGdpStep(SessionState* state, int step_idx, std::string* error);

  bool ForwardMtp(SessionState* state, std::span<const std::int32_t> tokens,
                  const float* d_h_in, bool all_logits,
                  std::vector<float>* host_logits, float* d_h_out,
                  std::string* error, ImageInputs* images = nullptr);

  // Fast 1-token MTP draft step: runs blk.40 + lm_head + GPU ArgmaxConfidence
  // and transfers only 8 bytes (best_id, top1_prob) back to host!
  bool ForwardMtpGreedy(SessionState* state, std::int32_t token,
                        const float* d_h_in, float* d_h_out,
                        std::int32_t* out_token, float* out_prob,
                        std::string* error,
                        std::uint32_t draft_vocab_override = 0);

  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
  [[nodiscard]] std::size_t scratch_bytes() const noexcept {
    return scratch_bytes_;
  }
  [[nodiscard]] float* d_verify_hidden_buf() const noexcept {
    return d_verify_hidden_;
  }
  [[nodiscard]] float* d_prefill_hidden_buf() const noexcept {
    return d_prefill_hidden_;
  }
  [[nodiscard]] float* d_mtp_h_scratch() const noexcept {
    return d_mtp_h_scratch_;
  }

private:
  ForwardEngine(const Model& model, std::uint32_t max_ctx)
      : model_(model), max_ctx_(max_ctx) {}

  bool RunChunk(SessionState* state, std::span<const std::int32_t> tokens,
                bool compute_logits, bool all_logits, float* d_logits_out,
                float* d_hidden_out, bool record_gdp_steps, ImageInputs* images,
                std::string* error);

  struct MqaCacheView {
    bool fp8{false};
    std::uint16_t* k16{nullptr};
    std::uint16_t* v16{nullptr};
    std::uint16_t* idx16{nullptr};
    std::uint8_t* kv8{nullptr};
    std::uint8_t* idx8{nullptr};
  };

  bool RunMqaBlock(const LayerWeights& L, const float* d_x_norm,
                   const MqaCacheView& cache, float* d_out, int pos0,
                   int n_tokens, std::string* error);

  bool RunMoeBlock(const LayerWeights& L, const float* d_x_norm,
                   const float* d_routed_norm, float* d_out, int n_tokens,
                   std::string* error);

  bool RunDensePrefill(kernels::DenseWeight w, const float* x, float* y,
                       int n_tokens, int in_dim, int out_dim, bool add_to_y,
                       float relu_clamp = 0.0f);

  const Model& model_;
  std::uint32_t max_ctx_{0};
  hipStream_t stream_{nullptr};
  void* hipblas_{nullptr};
  std::size_t scratch_bytes_{0};
  std::vector<void*> owned_allocs_;

  std::int32_t* d_tokens_{nullptr};
  float* d_streams_{nullptr};
  float* d_cur_{nullptr};
  float* d_shortcut_{nullptr};
  float* d_upd_{nullptr};
  float* d_q_{nullptr};
  float* d_k_{nullptr};
  float* d_v_{nullptr};
  float* d_g_{nullptr};
  float* d_alpha_{nullptr};
  float* d_beta_{nullptr};
  float* d_gdp_mixed_{nullptr};
  float* d_gdp_out_{nullptr};
  kernels::GdpChunkScratch gdp_chunk_scratch_{};
  float* d_idx_qnorm_{nullptr};
  float* d_idx_q_{nullptr};
  float* d_idx_k_{nullptr};
  float* d_idx_w_{nullptr};
  float* d_idx_scores_{nullptr};
  std::int32_t* d_idx_topk_{nullptr};
  float* d_ffn_mid_{nullptr};
  float* d_moe_logits_{nullptr};
  std::int32_t* d_moe_ids_{nullptr};
  float* d_moe_wts_{nullptr};
  float* d_moe_latent_{nullptr};
  float* d_moe_lat_out_{nullptr};
  float* d_moe_routed_{nullptr};
  kernels::MoeGroupScratch moe_scratch_{};
  float* d_mtp_concat_{nullptr};
  float* d_mtp_x_{nullptr};
  float* d_mtp_res_{nullptr};
  std::uint16_t* d_bf16_tmp_{nullptr};
  std::uint16_t* d_w_bf16_scratch_{nullptr};
  float* d_logits_{nullptr};
  int max_logits_tokens_{kMaxVerifyTokens};

  // Per-token GDP rollback buffers for VerifyTokens (kMaxVerifyTokens x 32 layers)
  std::vector<float*> d_step_conv_;  // [n_gdp_layers][kMaxVerifyTokens * 3 * channels]
  std::vector<float*> d_step_ssm_;   // [n_gdp_layers][kMaxVerifyTokens * H * D * V]
  float* d_verify_hidden_{nullptr};   // [kMaxVerifyTokens + 1, d_model] (slot 0 = prev_h)
  float* d_prefill_hidden_{nullptr};  // [kMaxPrefillChunk + 1, d_model]
  float* d_mtp_h_scratch_{nullptr};   // [2, d_model] ping-pong for MTP autoregressive draft
  kernels::ArgmaxScratch argmax_scratch_{};
  ProfileBreakdown* prof_{nullptr};
  AttentionOptions attention_{};
  kernels::RadixScratch* radix_{nullptr};
  kernels::MqaSplitScratch mqa_split_scratch_{};
  AttentionTrace* trace_{nullptr};
};

// High-level serving session (owns SessionState, borrows shared ForwardEngine).
class Session {
public:
  static constexpr std::size_t kPrefillMax = ForwardEngine::kMaxPrefillChunk;
  static constexpr std::size_t kVerifyMax = ForwardEngine::kMaxVerifyTokens;

  using WriteHook = void (*)(void* user_data, bool is_mtp, std::uint32_t first,
                             std::uint32_t end);

  static std::unique_ptr<Session> Create(const Model& model,
                                         std::shared_ptr<ForwardEngine> engine,
                                         std::uint32_t max_ctx, bool enable_mtp,
                                         std::string* error,
                                         KvCacheMode kv_mode = KvCacheMode::kFp8);

  void SetWriteHook(WriteHook hook, void* user_data) noexcept {
    write_hook_ = hook;
    write_hook_data_ = user_data;
  }
  void SetImages(std::shared_ptr<ImageInputs> images) {
    images_ = std::move(images);
  }

  bool Reset(std::string* error = nullptr);

  bool Prompt(std::span<const std::int32_t> tokens, std::string* error);
  bool Step(std::int32_t token, std::string* error);

  // Embedded MTP (blk.40) speculative decoding:
  bool DraftMtp(std::int32_t anchor_token, std::uint32_t max_drafts,
                std::vector<std::int32_t>* proposals, std::string* error,
                float conf_floor = 0.0f, MtpPolicy policy = MtpPolicy::kClassic,
                std::uint32_t draft_vocab_override = 0);
  bool VerifyTokens(std::span<const std::int32_t> tokens, std::string* error);
  bool Keep(std::uint32_t kept, std::string* error);

  [[nodiscard]] std::span<const float> PassLogits(std::uint32_t index) const;
  [[nodiscard]] std::vector<float>& LastLogits() noexcept {
    return last_logits_;
  }
  [[nodiscard]] const std::vector<float>& LastLogits() const noexcept {
    return last_logits_;
  }
  [[nodiscard]] const std::vector<std::int32_t>& History() const noexcept {
    return history_;
  }
  [[nodiscard]] std::uint32_t position() const noexcept { return state_->pos; }
  [[nodiscard]] std::uint32_t mtp_position() const noexcept {
    return state_->mtp_pos;
  }
  [[nodiscard]] hipStream_t stream() const noexcept { return engine_->stream(); }
  [[nodiscard]] SessionState& raw_state() noexcept { return *state_; }
  [[nodiscard]] const SessionState& raw_state() const noexcept {
    return *state_;
  }

  void NotifyWrite(bool is_mtp, std::uint32_t first, std::uint32_t end) {
    if (write_hook_) write_hook_(write_hook_data_, is_mtp, first, end);
  }

  // ContinuationAdapter restore hooks:
  [[nodiscard]] std::int32_t* BeginRestore(std::uint32_t n_tokens);
  void CommitRestore(std::uint32_t pos, std::uint32_t mtp_pos);

private:
  Session(const Model& model, std::shared_ptr<ForwardEngine> engine,
          std::unique_ptr<SessionState> state, bool enable_mtp)
      : model_(model),
        engine_(std::move(engine)),
        state_(std::move(state)),
        enable_mtp_(enable_mtp && model.has_mtp()) {}

  const Model& model_;
  std::shared_ptr<ForwardEngine> engine_;
  std::unique_ptr<SessionState> state_;
  bool enable_mtp_{false};

  WriteHook write_hook_{nullptr};
  void* write_hook_data_{nullptr};
  std::shared_ptr<ImageInputs> images_;

  std::vector<std::int32_t> history_;
  std::vector<float> last_logits_;

  // Active VerifyTokens staging:
  std::vector<std::int32_t> verify_tokens_;
  std::vector<float> verify_logits_;
  std::uint32_t verify_start_pos_{0};
};

}  // namespace gufo::models::nemochonk
