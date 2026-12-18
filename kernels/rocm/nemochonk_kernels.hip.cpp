#include "kernels/rocm/nemochonk_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace gufo::models::nemochonk::kernels {
namespace {

__device__ __forceinline__ float Wave32Sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__device__ __forceinline__ float BlockSum256(float v, float* s_wave) {
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const float w = Wave32Sum(v);
  if (lane == 0) s_wave[wave] = w;
  __syncthreads();
  float total = 0.0f;
  if (wave == 0) {
    const float x = (lane < 8) ? s_wave[lane] : 0.0f;
    total = Wave32Sum(x);
    if (lane == 0) s_wave[0] = total;
  }
  __syncthreads();
  return s_wave[0];
}

// ---------------- 3-Stream Hyper-Connections & Norms ----------------

__global__ void HcInitStreamsKernel(const float* __restrict__ x,
                                    float* __restrict__ streams, int n_tokens,
                                    int d) {
  const int t = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= n_tokens || i >= d) return;
  const float v = x[static_cast<std::size_t>(t) * d + i];
  float* st = streams + static_cast<std::size_t>(t) * 3 * d;
  st[0 * d + i] = v;
  st[1 * d + i] = v;
  st[2 * d + i] = v;
}

__global__ void HcReadRmsNormKernel(const float* __restrict__ streams,
                                    const float* __restrict__ hc_w,
                                    const float* __restrict__ norm_w,
                                    float* __restrict__ out, int n_tokens,
                                    int d, float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;

  const float w0 = hc_w[0];
  const float w1 = hc_w[1];
  const float w2 = hc_w[2];
  const float* st = streams + static_cast<std::size_t>(t) * 3 * d;
  float* dst = out + static_cast<std::size_t>(t) * d;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = fmaf(w2, st[2 * d + i], fmaf(w1, st[d + i], w0 * st[i]));
    dst[i] = v;
    ss = fmaf(v, v, ss);
  }
  __shared__ float s_wave[8];
  const float total = BlockSum256(ss, s_wave);
  const float inv_rms = rsqrtf(total / static_cast<float>(d) + eps);
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    dst[i] = dst[i] * inv_rms * norm_w[i];
  }
}

__global__ void HcWriteKernel(float* __restrict__ streams,
                              const float* __restrict__ mix,
                              const float* __restrict__ hc_w,
                              const float* __restrict__ update, int n_tokens,
                              int d) {
  const int t = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= n_tokens || i >= d) return;

  float* st = streams + static_cast<std::size_t>(t) * 3 * d;
  const float s0 = st[0 * d + i];
  const float s1 = st[1 * d + i];
  const float s2 = st[2 * d + i];
  const float u = update[static_cast<std::size_t>(t) * d + i];

  const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
  const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
  const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
  const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];

  st[0 * d + i] = m00 * s0 + m01 * s1 + m02 * s2 + w0 * u;
  st[1 * d + i] = m10 * s0 + m11 * s1 + m12 * s2 + w1 * u;
  st[2 * d + i] = m20 * s0 + m21 * s1 + m22 * s2 + w2 * u;
}

__global__ void RmsNormKernel(const float* __restrict__ x,
                              const float* __restrict__ w,
                              float* __restrict__ out, int n_tokens, int d,
                              float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;
  const float* src = x + static_cast<std::size_t>(t) * d;
  float* dst = out + static_cast<std::size_t>(t) * d;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = src[i];
    ss = fmaf(v, v, ss);
  }
  __shared__ float s_wave[8];
  const float total = BlockSum256(ss, s_wave);
  const float inv_rms = rsqrtf(total / static_cast<float>(d) + eps);
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    dst[i] = src[i] * inv_rms * w[i];
  }
}

__global__ void LayerNormKernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ b,
                                float* __restrict__ out, int n_tokens, int d,
                                float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;
  const float* src = x + static_cast<std::size_t>(t) * d;
  float* dst = out + static_cast<std::size_t>(t) * d;

  float sum = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    sum += src[i];
  }
  __shared__ float s_wave[8];
  const float mean = BlockSum256(sum, s_wave) / static_cast<float>(d);

  float var_sum = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float diff = src[i] - mean;
    var_sum = fmaf(diff, diff, var_sum);
  }
  const float inv_std = rsqrtf(BlockSum256(var_sum, s_wave) /
                                   static_cast<float>(d) +
                               eps);

  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float norm = (src[i] - mean) * inv_std;
    dst[i] = (b != nullptr) ? fmaf(norm, w[i], b[i]) : (norm * w[i]);
  }
}

__global__ void ClampedReluSqrKernel(const float* __restrict__ x,
                                     float* __restrict__ y, std::size_t n,
                                     float clamp_limit) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float v = x[idx];
  if (v <= 0.0f) {
    y[idx] = 0.0f;
  } else {
    const float t = (clamp_limit > 0.0f) ? (clamp_limit * tanhf(v / clamp_limit)) : v;
    y[idx] = t * t;
  }
}

__global__ void AddF32Kernel(const float* __restrict__ a,
                             const float* __restrict__ b,
                             float* __restrict__ out, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void MtpConcatNormsKernel(const float* __restrict__ e,
                                     const float* __restrict__ enorm_w,
                                     const float* __restrict__ h,
                                     const float* __restrict__ hnorm_w,
                                     float* __restrict__ out_2d, int n_tokens,
                                     int d, float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;
  const float* e_row = e + static_cast<std::size_t>(t) * d;
  const float* h_row = h + static_cast<std::size_t>(t) * d;
  float* dst = out_2d + static_cast<std::size_t>(t) * (2 * d);

  __shared__ float s_wave[8];
  float sse = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = e_row[i];
    sse = fmaf(v, v, sse);
  }
  const float inv_e = rsqrtf(BlockSum256(sse, s_wave) / static_cast<float>(d) + eps);
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    dst[i] = e_row[i] * inv_e * enorm_w[i];
  }

  float ssh = 0.0f;
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    const float v = h_row[i];
    ssh = fmaf(v, v, ssh);
  }
  const float inv_h = rsqrtf(BlockSum256(ssh, s_wave) / static_cast<float>(d) + eps);
  for (int i = threadIdx.x; i < d; i += blockDim.x) {
    dst[d + i] = h_row[i] * inv_h * hnorm_w[i];
  }
}

// ---------------- KV & Indexer Cache Append (FP16) ----------------

__global__ void KvCacheAppendFp16Kernel(const float* __restrict__ k_in,
                                        const float* __restrict__ v_in,
                                        __half* __restrict__ k_cache,
                                        __half* __restrict__ v_cache, int pos0,
                                        int n_tokens, int head_dim) {
  const int t = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= n_tokens || i >= head_dim) return;
  const std::size_t src_off = static_cast<std::size_t>(t) * head_dim + i;
  const std::size_t dst_off =
      static_cast<std::size_t>(pos0 + t) * head_dim + i;
  k_cache[dst_off] = __float2half(k_in[src_off]);
  v_cache[dst_off] = __float2half(v_in[src_off]);
}

__global__ void IdxCacheAppendFp16Kernel(const float* __restrict__ k_idx,
                                         __half* __restrict__ idx_k_cache,
                                         int pos0, int n_tokens, int idx_dim) {
  const int t = static_cast<int>(blockIdx.y);
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= n_tokens || i >= idx_dim) return;
  idx_k_cache[static_cast<std::size_t>(pos0 + t) * idx_dim + i] =
      __float2half(k_idx[static_cast<std::size_t>(t) * idx_dim + i]);
}

// ---------------- Lightning Indexer Scoring & Exact Radix Top-K ----------------
// Score(t, j) = sum_{h=0..3} max(0, dot(q_idx[t, h], k_idx[j])) * (w_idx[t, h] * scale)
// Grid: (ceil(max_kv / 8), n_tokens), Block: 256 (8 waves = 8 keys per block!).
// For idx_dim = 128, each lane holds 4 elements of q_idx[t, h] and k_idx[j]!
__launch_bounds__(256, 2) __global__
    void IndexerScoreKernel(const float* __restrict__ q_idx,
                            const float* __restrict__ w_idx,
                            const __half* __restrict__ idx_k_cache,
                            float* __restrict__ scores, int pos0, int n_tokens,
                            int idx_heads, int idx_dim, int max_kv_len) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= n_tokens) return;
  const int valid_kv = pos0 + t + 1;
  const int wave = threadIdx.x >> 5;  // 0..7
  const int lane = threadIdx.x & 31;
  const int j = static_cast<int>(blockIdx.x) * 8 + wave;
  if (j >= max_kv_len) return;

  if (j >= valid_kv) {
    if (lane == 0) {
      scores[static_cast<std::size_t>(t) * max_kv_len + j] = -FLT_MAX;
    }
    return;
  }

  const float scale = rsqrtf(static_cast<float>(idx_heads * idx_dim));
  const __half* kj = idx_k_cache + static_cast<std::size_t>(j) * idx_dim;
  const float* qt =
      q_idx + static_cast<std::size_t>(t) * idx_heads * idx_dim;
  const float* wt = w_idx + static_cast<std::size_t>(t) * idx_heads;

  // Load k_j once across lanes (for idx_dim=128: 4 elements per lane).
  float kv[4];
  const int n_iters = idx_dim >> 5;  // 4
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    kv[m] = (m < n_iters) ? __half2float(kj[m * 32 + lane]) : 0.0f;
  }

  float total = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const float* qh = qt + h * idx_dim;
    float dot = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (m < n_iters) dot = fmaf(qh[m * 32 + lane], kv[m], dot);
    }
    dot = Wave32Sum(dot);
    if (lane == 0) {
      total = fmaf(fmaxf(dot, 0.0f), wt[h] * scale, total);
    }
  }
  if (lane == 0) {
    scores[static_cast<std::size_t>(t) * max_kv_len + j] = total;
  }
}

__device__ __forceinline__ std::uint32_t FloatToOrderedU32(float f) {
  const std::uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// 4-pass 8-bit radix top-k selection per token (exact, O(valid_kv), handles arbitrary context).
// Grid: (n_tokens), Block: 256.
__launch_bounds__(256, 2) __global__
    void IndexerRadixTopKKernel(const float* __restrict__ scores,
                                std::int32_t* __restrict__ topk_indices,
                                int pos0, int n_tokens, int top_k,
                                int max_kv_len) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;
  const int valid_kv = pos0 + t + 1;
  std::int32_t* dst = topk_indices + static_cast<std::size_t>(t) * top_k;

  if (valid_kv <= top_k) {
    for (int i = threadIdx.x; i < top_k; i += blockDim.x) {
      dst[i] = (i < valid_kv) ? i : -1;
    }
    return;
  }

  const float* row = scores + static_cast<std::size_t>(t) * max_kv_len;
  __shared__ std::uint32_t s_hist[256];
  __shared__ std::uint32_t s_prefix;
  __shared__ std::uint32_t s_rem;
  __shared__ std::uint32_t s_out_count;

  if (threadIdx.x == 0) {
    s_prefix = 0u;
    s_rem = static_cast<std::uint32_t>(top_k);
  }
  __syncthreads();

  // 4 passes from MSB byte (shift=24) to LSB byte (shift=0).
  for (int pass = 0; pass < 4; ++pass) {
    const int shift = 24 - pass * 8;
    const std::uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8));
    s_hist[threadIdx.x] = 0u;
    __syncthreads();

    const std::uint32_t prefix = s_prefix;
    for (int j = threadIdx.x; j < valid_kv; j += blockDim.x) {
      const std::uint32_t key = FloatToOrderedU32(row[j]);
      if ((key & mask) == prefix) {
        const std::uint32_t bucket = (key >> shift) & 0xffu;
        atomicAdd(&s_hist[bucket], 1u);
      }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      std::uint32_t rem = s_rem;
      std::uint32_t chosen = 0u;
      for (int b = 255; b >= 0; --b) {
        const std::uint32_t c = s_hist[b];
        if (c >= rem) {
          chosen = static_cast<std::uint32_t>(b);
          break;
        }
        rem -= c;
      }
      s_prefix = prefix | (chosen << shift);
      s_rem = rem;
    }
    __syncthreads();
  }

  const std::uint32_t threshold = s_prefix;
  if (threadIdx.x == 0) s_out_count = 0u;
  __syncthreads();

  // Pass A: gather all elements strictly greater than threshold.
  for (int j = threadIdx.x; j < valid_kv; j += blockDim.x) {
    const std::uint32_t key = FloatToOrderedU32(row[j]);
    if (key > threshold) {
      const std::uint32_t pos = atomicAdd(&s_out_count, 1u);
      if (pos < static_cast<std::uint32_t>(top_k)) dst[pos] = j;
    }
  }
  __syncthreads();

  // Pass B: fill remaining slots with elements equal to threshold.
  for (int j = threadIdx.x; j < valid_kv; j += blockDim.x) {
    const std::uint32_t key = FloatToOrderedU32(row[j]);
    if (key == threshold) {
      const std::uint32_t pos = atomicAdd(&s_out_count, 1u);
      if (pos < static_cast<std::uint32_t>(top_k)) dst[pos] = j;
    }
  }
}

// ---------------- MQA Attention (16 Q heads, 1 KV head, head_dim=256, NoPE) ----------------
// Supports both dense causal (topk_indices == nullptr) and sparse Top-K (topk_indices != nullptr).
// Grid: (n_heads, n_tokens), Block: 256 (8 waves of 32 threads).
// Each wave holds q[8] and o[8] (for head_dim=256 = 8*32) and processes 1 key per step
// -> 8 keys processed in parallel across the 8 waves!
constexpr int kMqaDim = 256;
constexpr int kMqaElemPerLane = kMqaDim / 32;  // 8

__launch_bounds__(256, 2) __global__
    void MqaAttentionKernel(const float* __restrict__ q,
                            const __half* __restrict__ k_cache,
                            const __half* __restrict__ v_cache,
                            const std::int32_t* __restrict__ topk_indices,
                            float* __restrict__ out, int pos0, int n_tokens,
                            int n_heads, int top_k, float scale) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (h >= n_heads || t >= n_tokens) return;

  const int wave = threadIdx.x >> 5;  // 0..7
  const int lane = threadIdx.x & 31;  // 0..31

  const float* q_ptr =
      q + (static_cast<std::size_t>(t) * n_heads + h) * kMqaDim;

  float q_reg[kMqaElemPerLane];
  float o_reg[kMqaElemPerLane];
#pragma unroll
  for (int m = 0; m < kMqaElemPerLane; ++m) {
    q_reg[m] = q_ptr[m * 32 + lane] * scale;
    o_reg[m] = 0.0f;
  }

  const int valid_kv = pos0 + t + 1;
  const bool sparse = (topk_indices != nullptr);
  const int n_keys = sparse ? top_k : valid_kv;
  const std::int32_t* idx_row =
      sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

  float m_max = -FLT_MAX;
  float l_sum = 0.0f;

  // Each wave independently accumulates online softmax over its strided subset of keys:
  // m = wave, wave + 8, wave + 16, ... — ZERO barriers inside the KV loop!!
  for (int idx = wave; idx < n_keys; idx += 8) {
    const int kv_pos = sparse ? idx_row[idx] : idx;
    if (kv_pos < 0 || kv_pos >= valid_kv) continue;

    const __half* k_ptr = k_cache + static_cast<std::size_t>(kv_pos) * kMqaDim;
    const __half* v_ptr = v_cache + static_cast<std::size_t>(kv_pos) * kMqaDim;

    float dot = 0.0f;
#pragma unroll
    for (int m = 0; m < kMqaElemPerLane; ++m) {
      dot = fmaf(q_reg[m], __half2float(k_ptr[m * 32 + lane]), dot);
    }
    const float score = Wave32Sum(dot);

    const float m_new = fmaxf(m_max, score);
    const float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
    const float p = __expf(score - m_new);
    l_sum = fmaf(l_sum, alpha, p);
    m_max = m_new;

#pragma unroll
    for (int m = 0; m < kMqaElemPerLane; ++m) {
      o_reg[m] = fmaf(o_reg[m], alpha, p * __half2float(v_ptr[m * 32 + lane]));
    }
  }

  // Merge the 8 independent waves' (m_max, l_sum, o_reg) ONCE at the end!
  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kMqaDim];

  if (lane == 0) {
    s_m[wave] = m_max;
    s_l[wave] = l_sum;
  }
#pragma unroll
  for (int m = 0; m < kMqaElemPerLane; ++m) {
    s_o[wave][m * 32 + lane] = o_reg[m];
  }
  __syncthreads();

  float g_max = -FLT_MAX;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    g_max = fmaxf(g_max, s_m[w]);
  }

  float g_l = 0.0f;
  float w_scale[8];
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    w_scale[w] = (s_l[w] > 0.0f && s_m[w] > -FLT_MAX * 0.5f)
                     ? __expf(s_m[w] - g_max)
                     : 0.0f;
    g_l += s_l[w] * w_scale[w];
  }

  const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
  const int d_idx = static_cast<int>(threadIdx.x);  // 0..255
  float o_final = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    o_final = fmaf(s_o[w][d_idx], w_scale[w], o_final);
  }
  out[(static_cast<std::size_t>(t) * n_heads + h) * kMqaDim + d_idx] =
      o_final * inv_l;
}

// ---------------- MoE Sigmoid Router + Top-K Selection ----------------
// Grid: (n_tokens), Block: 256 (8 waves, 2 experts/thread in registers for n_experts <= 512).
__launch_bounds__(256, 4) __global__
    void MoeRouteTopKKernel(const float* __restrict__ logits,
                            const float* __restrict__ bias,
                            std::int32_t* __restrict__ topk_ids,
                            float* __restrict__ topk_weights,
                            int n_tokens, int n_experts, int top_k,
                            bool bias_on_logits, bool norm_weights,
                            float weights_scale) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + static_cast<std::size_t>(t) * n_experts;

  __shared__ float s_prob[512];
  __shared__ float s_wv[8];
  __shared__ int s_we[8];
  __shared__ int s_best_e;
  __shared__ int s_out_ids[32];
  __shared__ float s_out_w[32];

  float sel0 = -FLT_MAX;
  float sel1 = -FLT_MAX;
  if (tid < n_experts) {
    const float lg = row[tid];
    const float pr = 1.0f / (1.0f + __expf(-lg));
    s_prob[tid] = pr;
    const float b = (bias != nullptr) ? bias[tid] : 0.0f;
    sel0 = (bias_on_logits ? lg : pr) + b;
  }
  const int e1 = tid + 256;
  if (e1 < n_experts) {
    const float lg = row[e1];
    const float pr = 1.0f / (1.0f + __expf(-lg));
    s_prob[e1] = pr;
    const float b = (bias != nullptr) ? bias[e1] : 0.0f;
    sel1 = (bias_on_logits ? lg : pr) + b;
  }
  __syncthreads();

  float w_sum = 0.0f;
  for (int k = 0; k < top_k; ++k) {
    float mv = sel0;
    int me = tid;
    if (sel1 > mv) {
      mv = sel1;
      me = e1;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(mv, off, 32);
      const int oe = __shfl_xor(me, off, 32);
      if (ov > mv || (ov == mv && oe < me)) {
        mv = ov;
        me = oe;
      }
    }
    if (lane == 0) {
      s_wv[wave] = mv;
      s_we[wave] = me;
    }
    __syncthreads();

    if (tid == 0) {
      float bv = s_wv[0];
      int be = s_we[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        if (s_wv[w] > bv || (s_wv[w] == bv && s_we[w] < be)) {
          bv = s_wv[w];
          be = s_we[w];
        }
      }
      s_best_e = be;
      s_out_ids[k] = be;
      const float pr = s_prob[be];
      s_out_w[k] = pr;
      w_sum += pr;
    }
    __syncthreads();

    const int chosen = s_best_e;
    if (tid == chosen) sel0 = -FLT_MAX;
    if (e1 == chosen) sel1 = -FLT_MAX;
  }

  if (tid == 0) {
    std::int32_t* dst_ids = topk_ids + static_cast<std::size_t>(t) * top_k;
    float* dst_w = topk_weights + static_cast<std::size_t>(t) * top_k;
    const float mult =
        (norm_weights && w_sum > 0.0f) ? (weights_scale / w_sum) : weights_scale;
    for (int k = 0; k < top_k; ++k) {
      dst_ids[k] = s_out_ids[k];
      dst_w[k] = s_out_w[k] * mult;
    }
  }
}

// ---------------- Single-Pass GPU Argmax + Softmax Top-1 Confidence ----------------
__global__ void ArgmaxConfStage1Kernel(const float* __restrict__ logits,
                                       int vocab_size,
                                       float* __restrict__ block_max,
                                       std::int32_t* __restrict__ block_idx,
                                       float* __restrict__ block_sum) {
  float m = -FLT_MAX;
  std::int32_t best = 0;
  float s = 0.0f;

  const int stride = static_cast<int>(gridDim.x * blockDim.x);
  for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
       i < vocab_size; i += stride) {
    const float v = logits[i];
    if (v > m) {
      s = (m == -FLT_MAX) ? 1.0f : (s * __expf(m - v) + 1.0f);
      m = v;
      best = i;
    } else {
      const float d = v - m;
      if (d > -20.0f) s += __expf(d);
    }
  }

  __shared__ float sm[256];
  __shared__ std::int32_t si[256];
  __shared__ float ss[256];
  sm[threadIdx.x] = m;
  si[threadIdx.x] = best;
  ss[threadIdx.x] = s;
  __syncthreads();

  for (unsigned off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      const float m2 = sm[threadIdx.x + off];
      const std::int32_t i2 = si[threadIdx.x + off];
      const float s2 = ss[threadIdx.x + off];
      float m1 = sm[threadIdx.x];
      std::int32_t i1 = si[threadIdx.x];
      float s1 = ss[threadIdx.x];
      if (m2 > m1 || (m2 == m1 && i2 < i1)) {
        const float sc = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - m2);
        s1 = s2 + s1 * sc;
        m1 = m2;
        i1 = i2;
      } else {
        const float sc = (m2 == -FLT_MAX) ? 0.0f : __expf(m2 - m1);
        s1 = s1 + s2 * sc;
      }
      sm[threadIdx.x] = m1;
      si[threadIdx.x] = i1;
      ss[threadIdx.x] = s1;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_max[blockIdx.x] = sm[0];
    block_idx[blockIdx.x] = si[0];
    block_sum[blockIdx.x] = ss[0];
  }
}

__global__ void ArgmaxConfStage2Kernel(const float* __restrict__ block_max,
                                       const std::int32_t* __restrict__ block_idx,
                                       const float* __restrict__ block_sum,
                                       int n_blocks,
                                       std::int32_t* __restrict__ out_id,
                                       float* __restrict__ out_prob) {
  __shared__ float sm[256];
  __shared__ std::int32_t si[256];
  __shared__ float ss[256];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < n_blocks) {
    sm[tid] = block_max[tid];
    si[tid] = block_idx[tid];
    ss[tid] = block_sum[tid];
  } else {
    sm[tid] = -FLT_MAX;
    si[tid] = 0;
    ss[tid] = 0.0f;
  }
  __syncthreads();

  for (unsigned off = 128; off > 0; off >>= 1) {
    if (tid < static_cast<int>(off)) {
      const float m2 = sm[tid + off];
      const std::int32_t i2 = si[tid + off];
      const float s2 = ss[tid + off];
      float m1 = sm[tid];
      std::int32_t i1 = si[tid];
      float s1 = ss[tid];
      if (m2 > m1 || (m2 == m1 && i2 < i1)) {
        const float sc = (m1 == -FLT_MAX) ? 0.0f : __expf(m1 - m2);
        s1 = s2 + s1 * sc;
        m1 = m2;
        i1 = i2;
      } else {
        const float sc = (m2 == -FLT_MAX) ? 0.0f : __expf(m2 - m1);
        s1 = s1 + s2 * sc;
      }
      sm[tid] = m1;
      si[tid] = i1;
      ss[tid] = s1;
    }
    __syncthreads();
  }
  if (tid == 0) {
    *out_id = si[0];
    *out_prob = (ss[0] > 0.0f) ? (1.0f / ss[0]) : 0.0f;
  }
}

}  // namespace

bool LaunchHcInitStreams(const float* x, float* streams, int n_tokens, int d,
                         hipStream_t stream) {
  if (n_tokens <= 0) return true;
  hipLaunchKernelGGL(HcInitStreamsKernel, dim3((d + 255) / 256, n_tokens),
                     dim3(256), 0, stream, x, streams, n_tokens, d);
  return hipGetLastError() == hipSuccess;
}

bool LaunchHcReadRmsNorm(const float* streams, const float* hc_w,
                         const float* norm_w, float* out, int n_tokens, int d,
                         float eps, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  hipLaunchKernelGGL(HcReadRmsNormKernel, dim3(n_tokens), dim3(256), 0, stream,
                     streams, hc_w, norm_w, out, n_tokens, d, eps);
  return hipGetLastError() == hipSuccess;
}

bool LaunchHcWrite(float* streams, const float* mix_3x3, const float* hc_w,
                   const float* update, int n_tokens, int d,
                   hipStream_t stream) {
  if (n_tokens <= 0) return true;
  hipLaunchKernelGGL(HcWriteKernel, dim3((d + 255) / 256, n_tokens), dim3(256),
                     0, stream, streams, mix_3x3, hc_w, update, n_tokens, d);
  return hipGetLastError() == hipSuccess;
}

bool LaunchRmsNorm(const float* x, const float* w, float* out, int n_tokens,
                   int d, float eps, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  hipLaunchKernelGGL(RmsNormKernel, dim3(n_tokens), dim3(256), 0, stream, x, w,
                     out, n_tokens, d, eps);
  return hipGetLastError() == hipSuccess;
}

bool LaunchLayerNorm(const float* x, const float* w, const float* b, float* out,
                     int n_tokens, int d, float eps, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  hipLaunchKernelGGL(LayerNormKernel, dim3(n_tokens), dim3(256), 0, stream, x,
                     w, b, out, n_tokens, d, eps);
  return hipGetLastError() == hipSuccess;
}

bool LaunchClampedReluSqr(const float* x, float* y, std::size_t n,
                          float clamp_limit, hipStream_t stream) {
  if (n == 0) return true;
  const int blocks = static_cast<int>((n + 255) / 256);
  hipLaunchKernelGGL(ClampedReluSqrKernel, dim3(blocks), dim3(256), 0, stream,
                     x, y, n, clamp_limit);
  return hipGetLastError() == hipSuccess;
}

bool LaunchAddF32(const float* a, const float* b, float* out, std::size_t n,
                  hipStream_t stream) {
  if (n == 0) return true;
  const int blocks = static_cast<int>((n + 255) / 256);
  hipLaunchKernelGGL(AddF32Kernel, dim3(blocks), dim3(256), 0, stream, a, b,
                     out, n);
  return hipGetLastError() == hipSuccess;
}

bool LaunchMtpConcatNorms(const float* e, const float* enorm_w, const float* h,
                          const float* hnorm_w, float* out_2d, int n_tokens,
                          int d, float eps, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  hipLaunchKernelGGL(MtpConcatNormsKernel, dim3(n_tokens), dim3(256), 0, stream,
                     e, enorm_w, h, hnorm_w, out_2d, n_tokens, d, eps);
  return hipGetLastError() == hipSuccess;
}

bool LaunchKvCacheAppendFp16(const float* k_in, const float* v_in,
                             std::uint16_t* k_cache, std::uint16_t* v_cache,
                             int pos0, int n_tokens, int head_dim,
                             hipStream_t stream) {
  if (n_tokens <= 0) return true;
  hipLaunchKernelGGL(KvCacheAppendFp16Kernel,
                     dim3((head_dim + 255) / 256, n_tokens), dim3(256), 0,
                     stream, k_in, v_in, reinterpret_cast<__half*>(k_cache),
                     reinterpret_cast<__half*>(v_cache), pos0, n_tokens,
                     head_dim);
  return hipGetLastError() == hipSuccess;
}

bool LaunchIdxCacheAppendFp16(const float* k_idx, std::uint16_t* idx_k_cache,
                              int pos0, int n_tokens, int idx_dim,
                              hipStream_t stream) {
  if (n_tokens <= 0) return true;
  hipLaunchKernelGGL(IdxCacheAppendFp16Kernel,
                     dim3((idx_dim + 255) / 256, n_tokens), dim3(256), 0,
                     stream, k_idx, reinterpret_cast<__half*>(idx_k_cache),
                     pos0, n_tokens, idx_dim);
  return hipGetLastError() == hipSuccess;
}

bool LaunchIndexerTopK(const float* q_idx, const float* w_idx,
                       const std::uint16_t* idx_k_cache, float* scores_scratch,
                       std::int32_t* topk_indices, int pos0, int n_tokens,
                       int idx_heads, int idx_dim, int top_k, int max_kv_len,
                       hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if (idx_dim > 128) return false;
  hipLaunchKernelGGL(IndexerScoreKernel,
                     dim3((max_kv_len + 7) / 8, n_tokens), dim3(256), 0, stream,
                     q_idx, w_idx,
                     reinterpret_cast<const __half*>(idx_k_cache),
                     scores_scratch, pos0, n_tokens, idx_heads, idx_dim,
                     max_kv_len);
  hipLaunchKernelGGL(IndexerRadixTopKKernel, dim3(n_tokens), dim3(256), 0,
                     stream, scores_scratch, topk_indices, pos0, n_tokens,
                     top_k, max_kv_len);
  return hipGetLastError() == hipSuccess;
}

bool LaunchMqaAttention(const float* q, const std::uint16_t* k_cache,
                        const std::uint16_t* v_cache,
                        const std::int32_t* topk_indices, float* out, int pos0,
                        int n_tokens, int n_heads, int head_dim, int top_k,
                        float scale, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if (head_dim != kMqaDim) return false;
  hipLaunchKernelGGL(MqaAttentionKernel, dim3(n_heads, n_tokens), dim3(256), 0,
                     stream, q, reinterpret_cast<const __half*>(k_cache),
                     reinterpret_cast<const __half*>(v_cache), topk_indices,
                     out, pos0, n_tokens, n_heads, top_k, scale);
  return hipGetLastError() == hipSuccess;
}

bool LaunchMoeRouteTopK(const float* logits, const float* exp_probs_b,
                        std::int32_t* topk_ids, float* topk_weights,
                        int n_tokens, int n_experts, int top_k,
                        bool bias_on_logits, bool norm_weights,
                        float weights_scale, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if (n_experts > 512) return false;
  hipLaunchKernelGGL(MoeRouteTopKKernel, dim3(n_tokens), dim3(256), 0, stream,
                     logits, exp_probs_b, topk_ids, topk_weights, n_tokens,
                     n_experts, top_k, bias_on_logits, norm_weights,
                     weights_scale);
  return hipGetLastError() == hipSuccess;
}

bool LaunchArgmaxConfidence(const float* logits, int vocab_size,
                            const ArgmaxScratch& scratch, hipStream_t stream) {
  if (vocab_size <= 0) return false;
  hipLaunchKernelGGL(ArgmaxConfStage1Kernel, dim3(ArgmaxScratch::kBlocks),
                     dim3(256), 0, stream, logits, vocab_size,
                     scratch.block_max, scratch.block_idx, scratch.block_sum);
  hipLaunchKernelGGL(ArgmaxConfStage2Kernel, dim3(1), dim3(256), 0, stream,
                     scratch.block_max, scratch.block_idx, scratch.block_sum,
                     ArgmaxScratch::kBlocks, scratch.out_id, scratch.out_prob);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::nemochonk::kernels
