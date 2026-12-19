#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::nemochonk::kernels {

// Weight storage types supported by NemoChonk kernels.
enum class WeightType : std::uint8_t {
  kF32 = 0,
  kBF16 = 1,
  kQ8_0 = 2,
  kMxfp4SoA = 3,  // Repacked 16-byte aligned qs + contiguous E8M0 scales
};

// Repacked MXFP4 matrix (N_experts x M rows x K cols, K % 32 == 0).
// Exact same byte footprint as GGML block_mxfp4 (17 bytes / 32 elements):
//   qs:     [N_experts * M * (K / 2)]  bytes (split-half nibbles per 32-block)
//   scales: [N_experts * M * (K / 32)] bytes (raw E8M0 exponent bytes)
struct Mxfp4SoA {
  const std::uint8_t* qs{nullptr};
  const std::uint8_t* scales{nullptr};
};

// Symmetric 4-bit SoA (32 elems/block: 16B split-half nibbles + FP16 scale).
struct Q4SoA {
  std::uint8_t* qs{nullptr};
  std::uint16_t* scales{nullptr};
};

// Symmetric 8-bit SoA (32 elems/block: 32B signed int8 + FP16 scale).
struct Q8SoA {
  std::int8_t* qs{nullptr};
  std::uint16_t* scales{nullptr};
};

// Unified dense projection weight (BF16, on-the-fly Q8_0 SoA, or Q4_0 SoA).
struct DenseWeight {
  enum class Kind : std::uint8_t { kBf16 = 0, kQ8SoA = 1, kQ4SoA = 2 };
  Kind kind{Kind::kBf16};
  const std::uint16_t* bf16{nullptr};
  Q8SoA q8{};
  Q4SoA q4{};

  [[nodiscard]] explicit operator bool() const noexcept {
    if (kind == Kind::kBf16) return bf16 != nullptr;
    if (kind == Kind::kQ8SoA) return q8.qs != nullptr && q8.scales != nullptr;
    return q4.qs != nullptr && q4.scales != nullptr;
  }
  static DenseWeight FromBf16(const std::uint16_t* p) noexcept {
    DenseWeight w;
    w.kind = Kind::kBf16;
    w.bf16 = p;
    return w;
  }
  static DenseWeight FromQ8(Q8SoA p) noexcept {
    DenseWeight w;
    w.kind = Kind::kQ8SoA;
    w.q8 = p;
    return w;
  }
  static DenseWeight FromQ4(Q4SoA p) noexcept {
    DenseWeight w;
    w.kind = Kind::kQ4SoA;
    w.q4 = p;
    return w;
  }
};

bool LaunchQuantizeBf16ToQ4SoA(const std::uint16_t* w_bf16, Q4SoA dst,
                               int out_dim, int in_dim, hipStream_t stream);

bool LaunchQuantizeBf16ToQ8SoA(const std::uint16_t* w_bf16, Q8SoA dst,
                               int out_dim, int in_dim, hipStream_t stream);

bool LaunchDequantQ8ToBf16(Q8SoA src, std::uint16_t* dst_bf16, int out_dim,
                           int in_dim, hipStream_t stream);

bool LaunchDequantQ4ToBf16(Q4SoA src, std::uint16_t* dst_bf16, int out_dim,
                           int in_dim, hipStream_t stream);

bool LaunchQ4Gemv1(Q4SoA w_q4, const float* x, float* y, int in_dim,
                   int out_dim, hipStream_t stream);

// Host helper to unpack GGML AoS block_mxfp4 (17 bytes per 32 elements:
// byte 0 = E8M0 scale, bytes 1..16 = qs[16]) into aligned SoA buffers.
void RepackMxfp4AoSToSoA(const std::uint8_t* aos_src, std::uint8_t* qs_dst,
                         std::uint8_t* scales_dst, std::size_t n_blocks);

// GPU version of AoS -> SoA repack (runs at full memory bandwidth ~200 GB/s).
bool LaunchRepackMxfp4AoSToSoA(const std::uint8_t* d_aos_src,
                               std::uint8_t* d_qs_dst,
                               std::uint8_t* d_scales_dst,
                               std::size_t n_blocks, hipStream_t stream);

// ---------------- Linear / GEMV / GEMM ----------------

// BF16 weight matrix W [out_dim, in_dim] (row-major) * x [n_tokens, in_dim] -> y [n_tokens, out_dim].
// For n_tokens <= 8 uses coalesced Wave32 GEMV; for n_tokens > 8 uses RDNA 3.5 WMMA / hipBLAS GEMM.
// If relu_clamp > 0.0f and n_tokens <= 7, fuses ClampedReluSqr into the GEMV epilogue!
bool LaunchBf16Linear(void* hipblas_handle, const std::uint16_t* w_bf16,
                      const float* x, float* y, std::uint16_t* x_bf16_scratch,
                      int n_tokens, int in_dim, int out_dim, bool add_to_y,
                      hipStream_t stream, float relu_clamp = 0.0f);

// Unified dense linear (BF16 / Q8_0 SoA / Q4_0 SoA).
// For n_tokens <= 8 uses native BF16/Q8/Q4 GEMV; for n_tokens > 8 dequantizes
// Q8/Q4 into w_bf16_scratch and dispatches auto-tuned hipBLASLt BF16 GEMM!
bool LaunchDenseLinear(void* hipblas_handle, DenseWeight w, const float* x,
                       float* y, std::uint16_t* x_bf16_scratch,
                       std::uint16_t* w_bf16_scratch, int n_tokens, int in_dim,
                       int out_dim, bool add_to_y, hipStream_t stream,
                       float relu_clamp = 0.0f);

bool IsRdna3DenseWmmaAvailable();

// Packs F32 activations x [n_tokens, in_dim] into 16x16 tiled FP16 layout
// x16 [((n_tokens + 15) & ~15), in_dim] (zero-padded rows past n_tokens).
bool LaunchPackF32ToX16(const float* x, std::uint16_t* x16, int n_tokens,
                        int in_dim, hipStream_t stream);

// Direct Q4SoA/Q8SoA -> RDNA 3.5 FP16 WMMA GEMM from pre-packed x16.
// Requires in_dim % 64 == 0, w.kind != kBf16, and IsRdna3DenseWmmaAvailable().
bool LaunchDenseLinearX16(DenseWeight w, const std::uint16_t* x16, float* y,
                          int n_tokens, int in_dim, int out_dim, bool add_to_y,
                          hipStream_t stream, float relu_clamp = 0.0f);

// Fused Q4SoA/Q8SoA WMMA GEMM + ClampedReluSqr written directly into tiled
// FP16 y_x16 [((n_tokens + 15) & ~15), out_dim] (requires out_dim % 16 == 0).
bool LaunchDenseLinearX16Crelu2ToX16(DenseWeight w, const std::uint16_t* x16,
                                     std::uint16_t* y_x16, int n_tokens,
                                     int in_dim, int out_dim, float relu_clamp,
                                     hipStream_t stream);

// Fused multi-output BF16 GEMV for small-batch decode/verify (n_tokens <= 7):
// reads x [n_tokens, in_dim] ONCE across up to 6 weight matrices in one launch!
struct MultiBf16Proj {
  static constexpr int kMaxOutputs = 6;
  int count{0};
  const std::uint16_t* w[kMaxOutputs]{};
  float* y[kMaxOutputs]{};
  int out_dim[kMaxOutputs]{};
};

bool LaunchBf16MultiLinear(const MultiBf16Proj& proj, const float* x,
                           int n_tokens, int in_dim, hipStream_t stream);

struct MultiDenseProj {
  static constexpr int kMaxOutputs = 6;
  int count{0};
  DenseWeight w[kMaxOutputs]{};
  float* y[kMaxOutputs]{};
  int out_dim[kMaxOutputs]{};
};

bool LaunchDenseMultiLinear(const MultiDenseProj& proj, const float* x,
                            int n_tokens, int in_dim, hipStream_t stream);

// F32 weight matrix W [out_dim, in_dim] * x [n_tokens, in_dim] -> y [n_tokens, out_dim].
bool LaunchF32Linear(void* hipblas_handle, const float* w_f32, const float* x,
                     float* y, int n_tokens, int in_dim, int out_dim,
                     bool add_to_y, hipStream_t stream);

// Convert F32 <-> BF16.
bool LaunchF32ToBf16(const float* src, std::uint16_t* dst, std::size_t n,
                     hipStream_t stream);

// Embed lookup from BF16 token_embd [vocab, d_model] -> y [n_tokens, d_model] F32.
bool LaunchEmbedGatherBf16(const std::uint16_t* embd_bf16,
                           const std::int32_t* tokens, float* y, int n_tokens,
                           int d_model, int vocab_size, hipStream_t stream);

// ---------------- 3-Stream Hyper-Connections & Norms ----------------

// Replicates x [n_tokens, d] into streams [n_tokens, 3, d].
bool LaunchHcInitStreams(const float* x, float* streams, int n_tokens, int d,
                         hipStream_t stream);

// Fused: s[t, d] = sum_{k=0..2} w[k] * streams[t, k, d], then RMSNorm(s, norm_w, eps) -> out[t, d].
bool LaunchHcReadRmsNorm(const float* streams, const float* hc_w,
                         const float* norm_w, float* out, int n_tokens, int d,
                         float eps, hipStream_t stream);

// Fused dual read+RMSNorm for MoE layers: reads streams[t, 0..2, d] ONCE and
// produces both out_a (hc_w_a, norm_w_a) and out_b (hc_w_b, norm_w_b).
bool LaunchHcReadRmsNormPair(const float* streams, const float* hc_w_a,
                             const float* norm_w_a, float* out_a,
                             const float* hc_w_b, const float* norm_w_b,
                             float* out_b, int n_tokens, int d, float eps,
                             hipStream_t stream);

// In-place: streams[t, i, d] = sum_j mix[i*3+j]*streams[t, j, d] + w[i]*update[t, d].
bool LaunchHcWrite(float* streams, const float* mix_3x3, const float* hc_w,
                   const float* update, int n_tokens, int d,
                   hipStream_t stream);

// Fused HcWrite + HcReadRmsNorm: updates 3 streams in-place and immediately
// reads/normalizes the updated streams from registers without a DRAM round-trip.
bool LaunchHcWriteReadRmsNorm(float* streams, const float* mix_3x3,
                              const float* hc_write_w, const float* update,
                              const float* hc_read_w, const float* norm_w,
                              float* out, int n_tokens, int d, float eps,
                              hipStream_t stream);

// Fused HcWrite + HcReadRmsNormPair for MoE layer boundaries.
bool LaunchHcWriteReadRmsNormPair(float* streams, const float* mix_3x3,
                                  const float* hc_write_w, const float* update,
                                  const float* hc_read_w_a,
                                  const float* norm_w_a, float* out_a,
                                  const float* hc_read_w_b,
                                  const float* norm_w_b, float* out_b,
                                  int n_tokens, int d, float eps,
                                  hipStream_t stream);

// Standard RMSNorm: out[t, d] = x[t, d] * rsqrt(mean(x^2) + eps) * w[d].
bool LaunchRmsNorm(const float* x, const float* w, float* out, int n_tokens,
                   int d, float eps, hipStream_t stream);

// Standard LayerNorm (with weight + bias): out = (x - mean) * rsqrt(var + eps) * w + b.
bool LaunchLayerNorm(const float* x, const float* w, const float* b, float* out,
                     int n_tokens, int d, float eps, hipStream_t stream);

// Elementwise Clamped Squared ReLU: y = (max(0, 16 * tanh(x / 16)))^2.
bool LaunchClampedReluSqr(const float* x, float* y, std::size_t n,
                          float clamp_limit, hipStream_t stream);

// Elementwise residual add: out[i] = a[i] + b[i].
bool LaunchAddF32(const float* a, const float* b, float* out, std::size_t n,
                  hipStream_t stream);

// ---------------- GDP (Gated DeltaProduct) ----------------

// Concatenates q [N, 3072], k [N, 9216], v [N, 4608] -> qkv [N, 16896],
// runs depthwise causal Conv1d (kernel=4) with conv_state [3, 16896], updates
// conv_state in-place (if update_state == true), and applies SiLU -> mixed [N, 16896].
// If step_conv_out != nullptr, saves post-token conv_state[t, 3, channels] for each t.
bool LaunchGdpConv1dSilu(const float* q_in, const float* k_in,
                         const float* v_in, const float* conv_w,
                         float* conv_state, float* mixed_out, int n_tokens,
                         int q_dim, int k_dim, int v_dim, int conv_k,
                         bool update_state, hipStream_t stream,
                         float* step_conv_out = nullptr);

// Workspace for chunkwise-parallel GDP prefill recurrence (C_tok = 16, B = 48).
struct GdpChunkScratch {
  static constexpr int kChunkTokens = 16;
  static constexpr int kChunkSub = 48;  // 3 * kChunkTokens
  float* u{nullptr};             // [n_heads * max_chunks, 48, 64] F32
  std::uint16_t* w{nullptr};     // [n_heads * max_chunks, 48, 128] BF16
  std::uint16_t* k_t{nullptr};   // [n_heads * max_chunks, 128, 48] BF16 (K_tilde^T)
  std::uint16_t* q_d{nullptr};   // [n_heads * max_chunks, 16, 128] BF16 (Q_dec)
  std::uint16_t* a_qk{nullptr};  // [n_heads * max_chunks, 16, 48] BF16
  float* g_end{nullptr};         // [n_heads * max_chunks] F32
  int max_chunks{0};
};

// Register-resident 3-step Householder Gated DeltaProduct recurrence.
// State layout: ssm_state [n_heads=24, d_state=128, v_head_dim=64] F32.
// mixed_qkv: [n_tokens, 16896] (q: [24,128], k: [3,24,128], v: [3,24,64]).
// alpha_proj: [n_tokens, 24], beta_proj: [n_tokens, 72] ([3, 24]).
// ssm_a: [24], ssm_dt_b: [24].
// out: [n_tokens, 1536] ([24, 64]).
// If step_ssm_out != nullptr, saves post-token ssm_state[t, H, D, V] for each t.
// If chunk_scratch != nullptr and n_tokens >= 16 (and step_ssm_out == nullptr),
// uses chunkwise-parallel WY + RDNA 3.5 WMMA propagation.
bool LaunchGdpRecurrence(const float* mixed_qkv, const float* alpha_proj,
                         const float* beta_proj, const float* ssm_a,
                         const float* ssm_dt_b, float* ssm_state, float* out,
                         int n_tokens, int n_heads, int d_state, int v_head_dim,
                         int n_householder, float decay_min, bool update_state,
                         hipStream_t stream, float* step_ssm_out = nullptr,
                         const GdpChunkScratch* chunk_scratch = nullptr);

// Fused: out = out * silu(gate), then per-head RMSNorm(v_head_dim, eps) * ssm_norm[n_heads*v_head_dim].
bool LaunchGdpGateRmsNorm(float* out, const float* gate, const float* ssm_norm,
                          int n_tokens, int n_heads, int v_head_dim, float eps,
                          hipStream_t stream);

// ---------------- MQA + Lightning Indexer ----------------

constexpr std::size_t kFp8KvRowBytes = 528;   // 256B K + 256B V (E4M3) + 16B float4 UE8M0 scales
constexpr std::size_t kFp8IdxRowBytes = 132;  // 128B K_idx (E4M3) + 4B float UE8M0 scale

// Appends K/V [n_tokens, head_dim] F32 into BF16/FP16 cache at positions [pos0 .. pos0+n_tokens-1].
// Cache layout: [max_ctx, head_dim] stored as FP16 (__half / uint16_t).
bool LaunchKvCacheAppendFp16(const float* k_in, const float* v_in,
                             std::uint16_t* k_cache, std::uint16_t* v_cache,
                             int pos0, int n_tokens, int head_dim,
                             hipStream_t stream);

// Appends K/V [n_tokens, 256] F32 into native Mistral 5 FP8 cache (528 B/tok).
bool LaunchKvCacheAppendFp8(const float* k_in, const float* v_in,
                            std::uint8_t* kv_cache, int pos0, int n_tokens,
                            int head_dim, hipStream_t stream);

// Appends Indexer K [n_tokens, idx_dim] F32 into FP16 cache at [pos0 .. pos0+n_tokens-1].
bool LaunchIdxCacheAppendFp16(const float* k_idx, std::uint16_t* idx_k_cache,
                              int pos0, int n_tokens, int idx_dim,
                              hipStream_t stream);

// Appends Indexer K [n_tokens, 128] F32 into native Mistral 5 FP8 cache (132 B/tok).
bool LaunchIdxCacheAppendFp8(const float* k_idx, std::uint8_t* idx_k_cache,
                             int pos0, int n_tokens, int idx_dim,
                             hipStream_t stream);

struct RadixScratch {
  static constexpr int kBlocks = 40;
  unsigned hist[kBlocks][256];
  unsigned greater[kBlocks * 8], equal[kBlocks * 8];
  unsigned prefix, rank;
};

bool LaunchIndexerScores(const float* q, const float* weights,
                         const std::uint16_t* keys, float* scores, int pos0,
                         int n, int heads, int dim, int stride,
                         hipStream_t stream, bool tiled = false);
bool LaunchIndexerScoresFp8(const float* q, const float* weights,
                            const std::uint8_t* keys_fp8, float* scores,
                            int pos0, int n, int heads, int dim, int stride,
                            hipStream_t stream, bool tiled = false);
// scratch, if supplied, must have one entry per query row on this stream.
bool LaunchIndexerSelect(const float* scores, std::int32_t* indices, int pos0,
                         int n, int top_k, int stride, hipStream_t stream,
                         RadixScratch* scratch = nullptr);

// Computes Lightning Indexer scores for each token t in [0..n_tokens-1] at pos = pos0 + t,
// and selects Top-K key indices [n_tokens, top_k] (int32).
// Only needed when pos0 + n_tokens > top_k.
bool LaunchIndexerTopK(const float* q_idx, const float* w_idx,
                       const std::uint16_t* idx_k_cache, float* scores_scratch,
                       std::int32_t* topk_indices, int pos0, int n_tokens,
                       int idx_heads, int idx_dim, int top_k, int max_kv_len,
                       hipStream_t stream);

struct MqaSplitScratch {
  static constexpr int kMaxTokens = 8;
  static constexpr int kMaxChunks = 32;
  static constexpr int kHeads = 16;
  static constexpr int kHeadDim = 256;
  float* buf{nullptr};
  static constexpr std::size_t Elems() noexcept {
    return static_cast<std::size_t>(kMaxTokens) * kMaxChunks * kHeads *
           (kHeadDim + 2);
  }
};

// Multi-Query Attention (n_head=16, n_head_kv=1, head_dim=256, NoPE, scale=1/sqrt(head_dim)).
// If topk_indices == nullptr: dense causal attention over [0 .. pos0 + t].
// If topk_indices != nullptr: sparse attention over topk_indices[t, 0..top_k-1] (ignoring < 0).
bool LaunchMqaAttention(const float* q, const std::uint16_t* k_cache,
                        const std::uint16_t* v_cache,
                        const std::int32_t* topk_indices, float* out, int pos0,
                        int n_tokens, int n_heads, int head_dim, int top_k,
                        float scale, hipStream_t stream, bool paired = false,
                        MqaSplitScratch* split_scratch = nullptr,
                        bool wmma_mqa = false);

bool LaunchMqaAttentionFp8(const float* q, const std::uint8_t* kv_cache,
                           const std::int32_t* topk_indices, float* out,
                           int pos0, int n_tokens, int n_heads, int head_dim,
                           int top_k, float scale, hipStream_t stream,
                           MqaSplitScratch* split_scratch = nullptr,
                           bool wmma_mqa = false);

// ---------------- Latent MoE (512 MXFP4 experts, top-10) ----------------

// Sigmoid router with bias in score (or logit) space, Top-K selection, renorm, scale.
// logits: [n_tokens, n_experts] F32, bias: [n_experts] F32.
// Outputs: topk_ids [n_tokens, top_k] int32, topk_weights [n_tokens, top_k] F32.
bool LaunchMoeRouteTopK(const float* logits, const float* exp_probs_b,
                        std::int32_t* topk_ids, float* topk_weights,
                        int n_tokens, int n_experts, int top_k,
                        bool bias_on_logits, bool norm_weights,
                        float weights_scale, hipStream_t stream);

// Direct MXFP4 routed expert Up + ClampedReluSqr for decode/small batch (n_tokens <= 16).
// latent: [n_tokens, d_latent=768] F32.
// up_exps: [n_experts=512, n_ff_exp=4096, d_latent=768] Mxfp4SoA.
// mid_out: [n_tokens, top_k=10, n_ff_exp=4096] F32.
bool LaunchMxfp4MoeUpAct(const float* latent, Mxfp4SoA up_exps,
                         const std::int32_t* topk_ids, float* mid_out,
                         int n_tokens, int top_k, int d_latent, int n_ff_exp,
                         float clamp_limit, hipStream_t stream);

// Direct MXFP4 routed expert Down + weighted sum across top_k -> latent_out [n_tokens, d_latent].
// mid_in: [n_tokens, top_k, n_ff_exp] F32.
// down_exps: [n_experts, d_latent=768, n_ff_exp=4096] Mxfp4SoA.
bool LaunchMxfp4MoeDownAccum(const float* mid_in, Mxfp4SoA down_exps,
                             const std::int32_t* topk_ids,
                             const float* topk_weights, float* latent_out,
                             int n_tokens, int top_k, int d_latent,
                             int n_ff_exp, hipStream_t stream);

// Batched/grouped MXFP4 MoE for prefill (n_tokens > 8):
// Builds expert buckets on GPU/host and loads each active expert's MXFP4 weights
// once for all tokens routed to it!
struct MoeGroupScratch {
  std::int32_t* expert_counts{nullptr};   // [n_experts] (also active_experts for N<=8)
  std::int32_t* expert_offsets{nullptr};  // [n_experts + 1] (also group_offsets + active_count for N<=8)
  std::int32_t* sorted_pair_idx{nullptr}; // [max_tokens * top_k] (pair = t * top_k + k)
  float* mid_buf{nullptr};                // [max_tokens * top_k * n_ff_exp]
  float* down_tmp{nullptr};               // [max_tokens * top_k * d_latent] (deterministic down staging)
  std::uint16_t* latent_bf16{nullptr};    // [max_tokens * d_latent] (optional, for WMMA Up)
  std::int8_t* latent_q8{nullptr};        // [8 * d_latent] for small-batch v_dot4 MoE
  float* latent_q8_d{nullptr};            // [8 * (d_latent / 32)]
  float* mid_q8_d{nullptr};               // [8 * top_k * (n_ff_exp / 32)] (mid_q8 reuses mid_buf)
};

// Small-batch (1 <= n_tokens <= 8, n_tokens * top_k <= 80) int8 + v_dot4 MXFP4 MoE
// with fused Up+ClampedReluSqr->Q8 in LDS, count-bucket dispatch (cnt==1 vs 2/4/8),
// and deterministic weighted reduction (zero atomicAdd, zero hipMemset).
bool LaunchMxfp4MoeQ8Small(const float* latent, Mxfp4SoA up_exps,
                           Mxfp4SoA down_exps,
                           const std::int32_t* topk_ids,
                           const float* topk_weights, float* latent_out,
                           const MoeGroupScratch& scratch, int n_tokens,
                           int top_k, int d_latent, int n_ff_exp,
                           float clamp_limit, hipStream_t stream);

// Small-batch (2 <= n_tokens <= 8, n_tokens * top_k <= 80) expert-deduplicated
// MXFP4 MoE: groups active pairs in shared memory (zero memset, zero atomicAdd),
// loads each unique expert once across all tokens routed to it!
bool LaunchMxfp4MoeSmallGrouped(const float* latent, Mxfp4SoA up_exps,
                                Mxfp4SoA down_exps,
                                const std::int32_t* topk_ids,
                                const float* topk_weights, float* latent_out,
                                const MoeGroupScratch& scratch, int n_tokens,
                                int top_k, int d_latent, int n_ff_exp,
                                float clamp_limit, hipStream_t stream);

bool LaunchMxfp4MoeGrouped(const float* latent, Mxfp4SoA up_exps,
                           Mxfp4SoA down_exps, const std::int32_t* topk_ids,
                           const float* topk_weights, float* latent_out,
                           const MoeGroupScratch& scratch, int n_tokens,
                           int n_experts, int top_k, int d_latent, int n_ff_exp,
                           float clamp_limit, hipStream_t stream);

// ---------------- MTP Helper ----------------

// Concatenates enorm(e) [N, D] and hnorm(h) [N, D] -> out [N, 2*D].
bool LaunchMtpConcatNorms(const float* e, const float* enorm_w, const float* h,
                          const float* hnorm_w, float* out_2d, int n_tokens,
                          int d, float eps, hipStream_t stream);

// Single-pass GPU argmax + top-1 softmax probability over logits [vocab_size].
// Avoids 1 MB D2H logits transfer + 262k CPU exp() loop on every MTP draft step!
struct ArgmaxScratch {
  static constexpr int kBlocks = 256;
  float* block_max{nullptr};       // [kBlocks]
  std::int32_t* block_idx{nullptr};  // [kBlocks]
  float* block_sum{nullptr};       // [kBlocks]
  std::int32_t* out_id{nullptr};   // [1]
  float* out_prob{nullptr};        // [1]
};

bool LaunchArgmaxConfidence(const float* logits, int vocab_size,
                            const ArgmaxScratch& scratch, hipStream_t stream);

}  // namespace gufo::models::nemochonk::kernels
