#include "kernels/rocm/nemochonk_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace gufo::models::nemochonk::kernels {
namespace {

__device__ __forceinline__ float SiluF(float x) {
  return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float Wave32Sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__device__ __forceinline__ std::uint16_t FloatToBf16Rne(float f) {
  std::uint32_t u = __float_as_uint(f);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float Bf16ToFloat(std::uint16_t h) {
  return __uint_as_float(static_cast<std::uint32_t>(h) << 16);
}

using GdpBf16x16 = __attribute__((ext_vector_type(16))) short;
using GdpFloatx8 = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ GdpFloatx8 GdpWmmaBf16(GdpBf16x16 a, GdpBf16x16 b,
                                                  GdpFloatx8 c) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
     defined(__gfx1152__) || defined(__gfx1153__))
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
  (void)a;
  (void)b;
  return c;
#endif
}

__device__ __forceinline__ GdpBf16x16 LoadBf16x16(const short* ptr) {
  GdpBf16x16 v;
  const uint4 lo = *reinterpret_cast<const uint4*>(ptr);
  const uint4 hi = *reinterpret_cast<const uint4*>(ptr + 8);
  std::memcpy(&v, &lo, 16);
  std::memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
  return v;
}

bool IsRdna3GdpDevice() {
  static const bool cached = []() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
    return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
  }();
  return cached;
}

// ---------------- GDP Conv1d (kernel=4) + SiLU ----------------
// Concatenates q [N, q_dim], k [N, k_dim], v [N, v_dim] -> channels = q_dim+k_dim+v_dim.
// conv_w: [channels, conv_k] (contiguous conv_k=4 per channel).
// conv_state: [conv_k - 1, channels] (oldest at row 0, newest at row conv_k - 2).
// Grid: ceil(channels / 256), Block: 256. Each thread processes one channel across all n_tokens.
__global__ void GdpConv1dSiluKernel(const float* __restrict__ q_in,
                                    const float* __restrict__ k_in,
                                    const float* __restrict__ v_in,
                                    const float* __restrict__ conv_w,
                                    float* __restrict__ conv_state,
                                    float* __restrict__ mixed_out, int n_tokens,
                                    int q_dim, int k_dim, int v_dim, int conv_k,
                                    bool update_state,
                                    float* __restrict__ step_conv_out) {
  const int channels = q_dim + k_dim + v_dim;
  const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels) return;

  // Determine source pointer and stride for channel c.
  const float* src_base = nullptr;
  int src_stride = 0;
  int src_col = 0;
  if (c < q_dim) {
    src_base = q_in;
    src_stride = q_dim;
    src_col = c;
  } else if (c < q_dim + k_dim) {
    src_base = k_in;
    src_stride = k_dim;
    src_col = c - q_dim;
  } else {
    src_base = v_in;
    src_stride = v_dim;
    src_col = c - q_dim - k_dim;
  }

  // Load weights w0..w3 (conv_k == 4) and initial history h0, h1, h2.
  const float* cw = conv_w + static_cast<std::size_t>(c) * conv_k;
  const float w0 = cw[0];
  const float w1 = cw[1];
  const float w2 = cw[2];
  const float w3 = cw[3];

  float h0 = conv_state[0 * static_cast<std::size_t>(channels) + c];
  float h1 = conv_state[1 * static_cast<std::size_t>(channels) + c];
  float h2 = conv_state[2 * static_cast<std::size_t>(channels) + c];

  for (int t = 0; t < n_tokens; ++t) {
    const float x =
        src_base[static_cast<std::size_t>(t) * src_stride + src_col];
    const float acc = fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
    mixed_out[static_cast<std::size_t>(t) * channels + c] = SiluF(acc);
    h0 = h1;
    h1 = h2;
    h2 = x;
    if (step_conv_out != nullptr) {
      float* st = step_conv_out +
                  static_cast<std::size_t>(t) * 3u * channels;
      st[0 * static_cast<std::size_t>(channels) + c] = h0;
      st[1 * static_cast<std::size_t>(channels) + c] = h1;
      st[2 * static_cast<std::size_t>(channels) + c] = h2;
    }
  }

  if (update_state) {
    conv_state[0 * static_cast<std::size_t>(channels) + c] = h0;
    conv_state[1 * static_cast<std::size_t>(channels) + c] = h1;
    conv_state[2 * static_cast<std::size_t>(channels) + c] = h2;
  }
}

// ---------------- GDP Register-Resident 3-Step Householder Recurrence ----------------
// Exact NemoChonk Gated DeltaProduct (d_state = 128, v_head_dim = 64, r = 3):
//   Grid: (n_heads=24, 8) -> 192 blocks across 40 CUs, each owns 8 value cols.
//   Block: 128 threads (4 waves) -> tid = i in [0..127] owns row i of S[128, 8].
//   s_row[8] stays 100% in VGPRs (~32 VGPRs total, high CU occupancy, 0 spills!).
constexpr int kGdpD = 128;
constexpr int kGdpColChunk = 8;

__launch_bounds__(128, 4) __global__
    void GdpRecurrenceKernel(const float* __restrict__ mixed_qkv,
                             const float* __restrict__ alpha_proj,
                             const float* __restrict__ beta_proj,
                             const float* __restrict__ ssm_a,
                             const float* __restrict__ ssm_dt_b,
                             float* __restrict__ ssm_state,
                             float* __restrict__ out, int n_tokens, int n_heads,
                             int v_head_dim, int n_householder, float decay_min,
                             bool update_state,
                             float* __restrict__ step_ssm_out) {
  const int hi = static_cast<int>(blockIdx.x);
  const int col_base = static_cast<int>(blockIdx.y) * kGdpColChunk;
  if (hi >= n_heads || col_base >= v_head_dim) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..127 = row i of d_state
  const int wave = tid >> 5;                      // 0..3
  const int lane = tid & 31;                      // 0..31

  const int q_dim = n_heads * kGdpD;
  const int k_dim = n_householder * n_heads * kGdpD;
  const int v_dim = n_householder * n_heads * v_head_dim;
  const int channels = q_dim + k_dim + v_dim;

  // Load state S[hi, i, col_base .. col_base+31] into registers.
  float s_row[kGdpColChunk];
  float* state_head =
      ssm_state +
      static_cast<std::size_t>(hi) * kGdpD * static_cast<std::size_t>(v_head_dim);
  const float* state_row_ptr =
      state_head + static_cast<std::size_t>(tid) * v_head_dim + col_base;
#pragma unroll
  for (int j = 0; j < kGdpColChunk; ++j) {
    s_row[j] = state_row_ptr[j];
  }

  __shared__ float s_norm_red[4];
  __shared__ float s_wave_red[4][kGdpColChunk + 1];
  __shared__ float s_delta[kGdpColChunk];

  const float a_val = ssm_a[hi];
  const float dt_b_val = ssm_dt_b[hi];
  const float q_scale = rsqrtf(static_cast<float>(kGdpD));
  constexpr float kL2Eps = 1e-6f;

  auto block_l2_inv = [&](float val) -> float {
    const float wsum = Wave32Sum(val * val);
    if (lane == 0) s_norm_red[wave] = wsum;
    __syncthreads();
    const float total =
        s_norm_red[0] + s_norm_red[1] + s_norm_red[2] + s_norm_red[3];
    __syncthreads();
    return rsqrtf(total + kL2Eps);
  };

  for (int t = 0; t < n_tokens; ++t) {
    const float* mix_t = mixed_qkv + static_cast<std::size_t>(t) * channels;

    // Decay (applied on step 0 only!).
    float g = SoftplusF(alpha_proj[static_cast<std::size_t>(t) * n_heads + hi] +
                        dt_b_val) *
              a_val;
    if (decay_min < 0.0f) {
      g = fminf(fmaxf(g, decay_min), 0.0f);
    }
    const float decay = __expf(g);

    // Step 0..r-1 Householder DeltaNet updates.
    for (int step = 0; step < n_householder; ++step) {
      const float k_raw =
          mix_t[q_dim + (step * n_heads + hi) * kGdpD + tid];
      const float k_val = k_raw * block_l2_inv(k_raw);

      const float beta_raw =
          beta_proj[static_cast<std::size_t>(t) * (n_householder * n_heads) +
                    step * n_heads + hi];
      const float beta = 1.0f / (1.0f + __expf(-beta_raw));

      if (step == 0) {
#pragma unroll
        for (int j = 0; j < kGdpColChunk; ++j) {
          s_row[j] *= decay;
        }
      }

      // v_pred[j] = sum_i s_row[j] * k_val
#pragma unroll
      for (int j = 0; j < kGdpColChunk; ++j) {
        const float part = Wave32Sum(s_row[j] * k_val);
        if (lane == 0) s_wave_red[wave][j] = part;
      }
      __syncthreads();

      if (tid < kGdpColChunk) {
        const float v_pred = s_wave_red[0][tid] + s_wave_red[1][tid] +
                             s_wave_red[2][tid] + s_wave_red[3][tid];
        const float v_val =
            mix_t[q_dim + k_dim + (step * n_heads + hi) * v_head_dim +
                  col_base + tid];
        s_delta[tid] = beta * (v_val - v_pred);
      }
      __syncthreads();

      // Rank-1 state update: S[i, j] += k[i] * delta[j]
#pragma unroll
      for (int j = 0; j < kGdpColChunk; ++j) {
        s_row[j] = fmaf(k_val, s_delta[j], s_row[j]);
      }
    }

    // Read output after the last update: out[j] = sum_i S[i, j] * (q_norm[i] * q_scale)
    const float q_raw = mix_t[hi * kGdpD + tid];
    const float q_val = q_raw * block_l2_inv(q_raw) * q_scale;

#pragma unroll
    for (int j = 0; j < kGdpColChunk; ++j) {
      const float part = Wave32Sum(s_row[j] * q_val);
      if (lane == 0) s_wave_red[wave][j] = part;
    }
    __syncthreads();

    if (tid < kGdpColChunk) {
      const float o_val = s_wave_red[0][tid] + s_wave_red[1][tid] +
                          s_wave_red[2][tid] + s_wave_red[3][tid];
      out[static_cast<std::size_t>(t) * (n_heads * v_head_dim) +
          hi * v_head_dim + col_base + tid] = o_val;
    }
    if (step_ssm_out != nullptr) {
      const std::size_t per_tok =
          static_cast<std::size_t>(n_heads) * kGdpD * v_head_dim;
      float* dst_step =
          step_ssm_out + static_cast<std::size_t>(t) * per_tok +
          static_cast<std::size_t>(hi) * kGdpD * v_head_dim +
          static_cast<std::size_t>(tid) * v_head_dim + col_base;
#pragma unroll
      for (int j = 0; j < kGdpColChunk; ++j) {
        dst_step[j] = s_row[j];
      }
    }
  }

  if (update_state) {
    float* dst_row =
        state_head + static_cast<std::size_t>(tid) * v_head_dim + col_base;
#pragma unroll
    for (int j = 0; j < kGdpColChunk; ++j) {
      dst_row[j] = s_row[j];
    }
  }
}

// ---------------- Chunkwise-Parallel WY + RDNA 3.5 WMMA GDP Prefill ----------------
// Phase 1: Prepare independent 16-token (48-substep) WY factors in parallel across
// all (n_heads * n_chunks) blocks using RDNA 3.5 WMMA for A_qk, T, block-inverse M,
// W, and U.
// Grid: (n_heads, n_chunks), Block: 128 threads (4 waves). LDS <= 32 KB -> 2 WGs/CU.
__launch_bounds__(128, 2) __global__
    void GdpChunkPrepareKernel(const float* __restrict__ mixed_qkv,
                               const float* __restrict__ alpha_proj,
                               const float* __restrict__ beta_proj,
                               const float* __restrict__ ssm_a,
                               const float* __restrict__ ssm_dt_b,
                               GdpChunkScratch scratch, int n_tokens,
                               int n_heads, int n_chunks, float decay_min) {
  constexpr int kC = GdpChunkScratch::kChunkTokens;  // 16
  constexpr int kB = GdpChunkScratch::kChunkSub;     // 48
  constexpr int kV = 64;
  constexpr float kL2Eps = 1e-6f;

  const int hi = static_cast<int>(blockIdx.x);
  const int ci = static_cast<int>(blockIdx.y);
  if (hi >= n_heads || ci >= n_chunks) return;

  const int tid = static_cast<int>(threadIdx.x);  // 0..127
  const int wave = tid >> 5;                      // 0..3
  const int lane = tid & 31;                      // 0..31
  const int l16 = lane & 15;                      // 0..15
  const int half = lane >> 4;                     // 0..1

  const int t0 = ci * kC;
  const int c_len = min(kC, n_tokens - t0);
  const int b_len = 3 * c_len;

  const int q_dim = n_heads * kGdpD;
  const int k_dim = 3 * n_heads * kGdpD;
  const int v_dim = 3 * n_heads * kV;
  const int channels = q_dim + k_dim + v_dim;

  const std::size_t chunk_id =
      static_cast<std::size_t>(hi) * static_cast<std::size_t>(n_chunks) +
      static_cast<std::size_t>(ci);
  float* u_out = scratch.u + chunk_id * (kB * kV);
  std::uint16_t* w_out = scratch.w + chunk_id * (kB * kGdpD);
  std::uint16_t* kt_out = scratch.k_t + chunk_id * (kGdpD * kB);
  std::uint16_t* qd_out = scratch.q_d + chunk_id * (kC * kGdpD);
  std::uint16_t* aqk_out = scratch.a_qk + chunk_id * (kC * kB);
  float* gend_out = scratch.g_end + chunk_id;

  // Total LDS = 13,056 + 9,408 + 5,376 + 4,352 + 448 = 32,640 B (< 32 KiB -> 2 WGs/CU!).
  __shared__ alignas(16) short s_k[kB][kGdpD + 8];   // 48 x 136 shorts = 13,056 B
  __shared__ float s_t[kB][kB + 1];                   // 48 x 49 floats  =  9,408 B
  __shared__ alignas(16) short s_m[kB][kB + 8];       // 48 x 56 shorts  =  5,376 B
  __shared__ union {
    alignas(16) short q[kC][kGdpD + 8];               // 16 x 136 shorts =  4,352 B
    alignas(16) short b_tile[32][kB + 8];             // 32 x 56 shorts  =  3,584 B
  } s_aux;
  __shared__ float s_g[kB];
  __shared__ float s_gtok[kC];
  __shared__ float s_beta[kB];

  const float a_val = ssm_a[hi];
  const float dt_b_val = ssm_dt_b[hi];
  const float q_scale = rsqrtf(static_cast<float>(kGdpD));

  // 1. Cumulative log-decay G[p] and beta[p].
  if (tid == 0) {
    float acc_g = 0.0f;
    for (int lt = 0; lt < c_len; ++lt) {
      float g = SoftplusF(alpha_proj[static_cast<std::size_t>(t0 + lt) *
                                         n_heads +
                                     hi] +
                          dt_b_val) *
                a_val;
      if (decay_min < 0.0f) {
        g = fminf(fmaxf(g, decay_min), 0.0f);
      }
      acc_g += g;
      s_gtok[lt] = acc_g;
      s_g[3 * lt + 0] = acc_g;
      s_g[3 * lt + 1] = acc_g;
      s_g[3 * lt + 2] = acc_g;
    }
    for (int p = b_len; p < kB; ++p) {
      s_g[p] = acc_g;
    }
    *gend_out = acc_g;
  }
  if (tid < kB) {
    if (tid < b_len) {
      const int lt = tid / 3;
      const int step = tid % 3;
      const float beta_raw =
          beta_proj[static_cast<std::size_t>(t0 + lt) * (3 * n_heads) +
                    step * n_heads + hi];
      s_beta[tid] = 1.0f / (1.0f + __expf(-beta_raw));
    } else {
      s_beta[tid] = 0.0f;
    }
  }
  __syncthreads();

  const float g_end = s_gtok[c_len - 1];

  // 2. Load & L2-normalize all keys into s_k[p][d] (BF16) and queries into s_aux.q[lt][d].
  for (int p = wave; p < kB; p += 4) {
    short* dst = &s_k[p][lane * 4];
    if (p < b_len) {
      const int lt = p / 3;
      const int step = p % 3;
      const float* mix_t =
          mixed_qkv + static_cast<std::size_t>(t0 + lt) * channels;
      const float4 kv = *reinterpret_cast<const float4*>(
          mix_t + q_dim + (step * n_heads + hi) * kGdpD + lane * 4);
      const float sq =
          fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w)));
      const float inv = rsqrtf(Wave32Sum(sq) + kL2Eps);
      dst[0] = static_cast<short>(FloatToBf16Rne(kv.x * inv));
      dst[1] = static_cast<short>(FloatToBf16Rne(kv.y * inv));
      dst[2] = static_cast<short>(FloatToBf16Rne(kv.z * inv));
      dst[3] = static_cast<short>(FloatToBf16Rne(kv.w * inv));
    } else {
      dst[0] = 0;
      dst[1] = 0;
      dst[2] = 0;
      dst[3] = 0;
    }
  }
  for (int lt = wave; lt < kC; lt += 4) {
    short* dst = &s_aux.q[lt][lane * 4];
    std::uint16_t* qd_row = qd_out + lt * kGdpD + lane * 4;
    if (lt < c_len) {
      const float* mix_t =
          mixed_qkv + static_cast<std::size_t>(t0 + lt) * channels;
      const float4 qv = *reinterpret_cast<const float4*>(
          mix_t + hi * kGdpD + lane * 4);
      const float sq =
          fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w)));
      const float scale = rsqrtf(Wave32Sum(sq) + kL2Eps) * q_scale;
      const float q0 = qv.x * scale;
      const float q1 = qv.y * scale;
      const float q2 = qv.z * scale;
      const float q3 = qv.w * scale;
      dst[0] = static_cast<short>(FloatToBf16Rne(q0));
      dst[1] = static_cast<short>(FloatToBf16Rne(q1));
      dst[2] = static_cast<short>(FloatToBf16Rne(q2));
      dst[3] = static_cast<short>(FloatToBf16Rne(q3));
      const float dec = __expf(s_gtok[lt]);
      qd_row[0] = FloatToBf16Rne(dec * q0);
      qd_row[1] = FloatToBf16Rne(dec * q1);
      qd_row[2] = FloatToBf16Rne(dec * q2);
      qd_row[3] = FloatToBf16Rne(dec * q3);
    } else {
      dst[0] = 0;
      dst[1] = 0;
      dst[2] = 0;
      dst[3] = 0;
      qd_row[0] = 0;
      qd_row[1] = 0;
      qd_row[2] = 0;
      qd_row[3] = 0;
    }
  }
  __syncthreads();

  // 2b. Write K_tilde^T [128, 48] (BF16, coalesced).
  for (int idx = tid; idx < kGdpD * kB; idx += 128) {
    const int d = idx / kB;
    const int p = idx % kB;
    const float kv =
        (p < b_len)
            ? (__expf(g_end - s_g[p]) *
               Bf16ToFloat(static_cast<std::uint16_t>(s_k[p][d])))
            : 0.0f;
    kt_out[idx] = FloatToBf16Rne(kv);
  }

  // 3. WMMA A_qk [16, 48] = Q @ K^T (waves 0..2 take the 3 16x16 blocks).
  if (wave < 3) {
    const int r_base = wave * 16;
    GdpFloatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int k0 = 0; k0 < kGdpD; k0 += 16) {
      const GdpBf16x16 a = LoadBf16x16(&s_aux.q[l16][k0]);
      const GdpBf16x16 b = LoadBf16x16(&s_k[r_base + l16][k0]);
      acc = GdpWmmaBf16(a, b, acc);
    }
    const int r_idx = r_base + l16;
    const float gr = s_g[r_idx];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int lt = 2 * i + half;
      float val = 0.0f;
      if (lt < c_len && r_idx <= 3 * lt + 2) {
        val = __expf(s_gtok[lt] - gr) * acc[i];
      }
      aqk_out[lt * kB + r_idx] = FloatToBf16Rne(val);
    }
  }

  // 4. WMMA T = K @ K^T for the 6 lower-triangular 16x16 tiles:
  //    (0,0), (1,1), (2,2), (1,0), (2,1), (2,0).
  //    Store diagonal blocks' strictly-lower T in UPPER triangle s_t[r][p] (r<p)
  //    so Step 5a writes M_diag into lower triangle with 1 sync/row!
  //    Store off-diagonal blocks L10, L21, L20 directly in s_m[p][r] (BF16) and s_t[p][r].
  constexpr int kTileP[6] = {0, 1, 2, 1, 2, 2};
  constexpr int kTileR[6] = {0, 1, 2, 0, 1, 0};
  for (int ti = wave; ti < 6; ti += 4) {
    const int pb = kTileP[ti] * 16;
    const int rb = kTileR[ti] * 16;
    GdpFloatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int k0 = 0; k0 < kGdpD; k0 += 16) {
      const GdpBf16x16 a = LoadBf16x16(&s_k[pb + l16][k0]);
      const GdpBf16x16 b = LoadBf16x16(&s_k[rb + l16][k0]);
      acc = GdpWmmaBf16(a, b, acc);
    }
    const int r = rb + l16;
    const float gr = s_g[r];
    if (pb == rb) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int p = pb + 2 * i + half;
        if (r < p) {
          const float tv =
              (p < b_len) ? (s_beta[p] * __expf(s_g[p] - gr) * acc[i]) : 0.0f;
          s_t[r][p] = tv;  // upper triangle of diag block holds T[p, r]
          s_t[p][r] = 0.0f;
        } else if (r == p) {
          s_t[p][r] = 1.0f;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int p = pb + 2 * i + half;
        const float tv =
            (p < b_len) ? (s_beta[p] * __expf(s_g[p] - gr) * acc[i]) : 0.0f;
        s_t[p][r] = tv;
        s_m[p][r] = static_cast<short>(FloatToBf16Rne(tv));
      }
    }
  }
  __syncthreads();

  // 5a. Invert the three diagonal 16x16 blocks L00, L11, L22 in parallel (waves 0..2, 15 steps!).
  for (int p = 1; p < 16; ++p) {
    if (wave < 3 && lane < p) {
      const int base = wave * 16;
      float acc = 0.0f;
      for (int r = lane; r < p; ++r) {
        acc = fmaf(-s_t[base + r][base + p], s_t[base + r][base + lane], acc);
      }
      s_t[base + p][base + lane] = acc;
    }
    __syncthreads();
  }

  // Stage M00, M11, M22 into s_m (normal) and M00^T, M11^T into s_aux.b_tile[0..31][0..15] (BF16).
  // Also zero upper-triangle off-diagonal blocks of s_m so WMMA sees clean zeros.
  for (int idx = tid; idx < kB * kB; idx += 128) {
    const int p = idx / kB;
    const int r = idx % kB;
    const int bp = p >> 4;
    const int br = r >> 4;
    if (bp == br) {
      const float mv = (r <= p) ? s_t[p][r] : 0.0f;
      const short mh = static_cast<short>(FloatToBf16Rne(mv));
      s_m[p][r] = mh;
      if (bp < 2) {
        s_aux.b_tile[bp * 16 + (r & 15)][p & 15] = mh;  // M00^T at [0..15], M11^T at [16..31]
      }
    } else if (br > bp) {
      s_m[p][r] = 0;
    }
  }
  __syncthreads();

  // 5b. Off-diagonal block inversion via WMMA:
  //     X10 = L10 @ M00, X21 = L21 @ M11, X20 = L20 @ M00
  GdpFloatx8 x20 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if (wave == 0) {
    const GdpBf16x16 a = LoadBf16x16(&s_m[16 + l16][0]);         // L10
    const GdpBf16x16 b = LoadBf16x16(&s_aux.b_tile[l16][0]);     // M00^T
    GdpFloatx8 x10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    x10 = GdpWmmaBf16(a, b, x10);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_aux.b_tile[l16][16 + 2 * i + half] =
          static_cast<short>(FloatToBf16Rne(x10[i]));  // X10^T at [0..15][16..31]
    }
  } else if (wave == 1) {
    const GdpBf16x16 a = LoadBf16x16(&s_m[32 + l16][16]);        // L21
    const GdpBf16x16 b = LoadBf16x16(&s_aux.b_tile[16 + l16][0]); // M11^T
    GdpFloatx8 x21 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    x21 = GdpWmmaBf16(a, b, x21);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_aux.b_tile[16 + l16][16 + 2 * i + half] =
          static_cast<short>(FloatToBf16Rne(x21[i]));  // X21^T at [16..31][16..31]
    }
  } else if (wave == 2) {
    const GdpBf16x16 a = LoadBf16x16(&s_m[32 + l16][0]);         // L20
    const GdpBf16x16 b = LoadBf16x16(&s_aux.b_tile[l16][0]);     // M00^T
    x20 = GdpWmmaBf16(a, b, x20);
  }
  __syncthreads();

  // M10 = -M11 @ X10, M21 = -M22 @ X21
  if (wave == 0) {
    const GdpBf16x16 a = LoadBf16x16(&s_m[16 + l16][16]);        // M11
    const GdpBf16x16 b = LoadBf16x16(&s_aux.b_tile[l16][16]);    // X10^T
    GdpFloatx8 m10 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    m10 = GdpWmmaBf16(a, b, m10);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const short v = static_cast<short>(FloatToBf16Rne(-m10[i]));
      s_m[16 + 2 * i + half][l16] = v;
      s_aux.b_tile[l16][32 + 2 * i + half] = v;  // M10^T at [0..15][32..47]
    }
  } else if (wave == 1) {
    const GdpBf16x16 a = LoadBf16x16(&s_m[32 + l16][32]);        // M22
    const GdpBf16x16 b = LoadBf16x16(&s_aux.b_tile[16 + l16][16]); // X21^T
    GdpFloatx8 m21 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    m21 = GdpWmmaBf16(a, b, m21);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_m[32 + 2 * i + half][16 + l16] =
          static_cast<short>(FloatToBf16Rne(-m21[i]));
    }
  }
  __syncthreads();

  // X20 += L21 @ M10, then M20 = -M22 @ X20
  // Note: s_m[32..47][16..31] was overwritten with M21 above, so read L21 from s_t!
  if (wave == 2) {
    for (int i = 0; i < 8; ++i) {
      s_aux.b_tile[16 + 2 * i + half][32 + l16] =
          static_cast<short>(FloatToBf16Rne(s_t[32 + 2 * i + half][16 + l16]));
    }
  }
  __syncthreads();
  if (wave == 2) {
    const GdpBf16x16 a = LoadBf16x16(&s_aux.b_tile[16 + l16][32]);  // L21
    const GdpBf16x16 b = LoadBf16x16(&s_aux.b_tile[l16][32]);       // M10^T
    x20 = GdpWmmaBf16(a, b, x20);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_aux.b_tile[16 + l16][32 + 2 * i + half] =
          static_cast<short>(FloatToBf16Rne(x20[i]));  // X20^T at [16..31][32..47]
    }
  }
  __syncthreads();
  if (wave == 2) {
    const GdpBf16x16 a = LoadBf16x16(&s_m[32 + l16][32]);           // M22
    const GdpBf16x16 b = LoadBf16x16(&s_aux.b_tile[16 + l16][32]);  // X20^T
    GdpFloatx8 m20 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    m20 = GdpWmmaBf16(a, b, m20);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s_m[32 + 2 * i + half][l16] =
          static_cast<short>(FloatToBf16Rne(-m20[i]));
    }
  }
  __syncthreads();

  // Precompute s_g[r] = beta[r] * exp(G[r]) for Step 6.
  if (tid < kB) {
    s_g[tid] = (tid < b_len) ? (s_beta[tid] * __expf(s_g[tid])) : 0.0f;
  }
  __syncthreads();

  // 6. WMMA W[48, 128] = M[48, 48] @ (diag(beta*exp(G)) * K)[48, 128] in 4 strips of 32 cols.
  for (int d0 = 0; d0 < kGdpD; d0 += 32) {
    // Stage K_scaled^T [32, 48] into s_aux.b_tile[0..31][0..47].
    for (int idx = tid; idx < 32 * kB; idx += 128) {
      const int dc = idx / kB;
      const int r = idx % kB;
      const float kv =
          s_g[r] * Bf16ToFloat(static_cast<std::uint16_t>(s_k[r][d0 + dc]));
      s_aux.b_tile[dc][r] = static_cast<short>(FloatToBf16Rne(kv));
    }
    __syncthreads();

    // 6 tiles (3 row blocks x 2 col blocks of 16) across 4 waves!
    for (int ti = wave; ti < 6; ti += 4) {
      const int mb = (ti >> 1) * 16;   // 0, 16, 32
      const int nb = (ti & 1) * 16;    // 0, 16
      GdpFloatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const int k_max = mb + 16;  // M is lower-triangular!
#pragma unroll 1
      for (int k0 = 0; k0 < k_max; k0 += 16) {
        const GdpBf16x16 a = LoadBf16x16(&s_m[mb + l16][k0]);
        const GdpBf16x16 b = LoadBf16x16(&s_aux.b_tile[nb + l16][k0]);
        acc = GdpWmmaBf16(a, b, acc);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int p = mb + 2 * i + half;
        w_out[p * kGdpD + d0 + nb + l16] =
            (p < b_len) ? FloatToBf16Rne(acc[i]) : 0;
      }
    }
    __syncthreads();
  }

  // 7. WMMA U[48, 64] = M[48, 48] @ (diag(beta) * V)[48, 64] in 2 strips of 32 cols.
  for (int v0 = 0; v0 < kV; v0 += 32) {
    for (int idx = tid; idx < 32 * kB; idx += 128) {
      const int vc = idx / kB;
      const int r = idx % kB;
      float vv = 0.0f;
      if (r < b_len) {
        const int lt = r / 3;
        const int step = r % 3;
        const float* mix_t =
            mixed_qkv + static_cast<std::size_t>(t0 + lt) * channels;
        vv = s_beta[r] *
             mix_t[q_dim + k_dim + (step * n_heads + hi) * kV + v0 + vc];
      }
      s_aux.b_tile[vc][r] = static_cast<short>(FloatToBf16Rne(vv));
    }
    __syncthreads();

    for (int ti = wave; ti < 6; ti += 4) {
      const int mb = (ti >> 1) * 16;
      const int nb = (ti & 1) * 16;
      GdpFloatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      const int k_max = mb + 16;
#pragma unroll 1
      for (int k0 = 0; k0 < k_max; k0 += 16) {
        const GdpBf16x16 a = LoadBf16x16(&s_m[mb + l16][k0]);
        const GdpBf16x16 b = LoadBf16x16(&s_aux.b_tile[nb + l16][k0]);
        acc = GdpWmmaBf16(a, b, acc);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int p = mb + 2 * i + half;
        u_out[p * kV + v0 + nb + l16] = (p < b_len) ? acc[i] : 0.0f;
      }
    }
    __syncthreads();
  }
}

// Phase 2: Sequential chunk propagation across n_chunks using RDNA 3.5 WMMA.
// Keeps S_T[16, 128] resident in FP32 WMMA register tiles across all chunks!
// Grid: (n_heads, 4 col_tiles of 16), Block: 128 threads (4 waves).
__launch_bounds__(128, 4) __global__
    void GdpChunkPropagateWmmaKernel(GdpChunkScratch scratch,
                                     float* __restrict__ ssm_state,
                                     float* __restrict__ out, int n_tokens,
                                     int n_heads, int n_chunks,
                                     bool update_state) {
  constexpr int kC = GdpChunkScratch::kChunkTokens;  // 16
  constexpr int kB = GdpChunkScratch::kChunkSub;     // 48
  constexpr int kV = 64;

  const int hi = static_cast<int>(blockIdx.x);
  const int col_base = static_cast<int>(blockIdx.y) * 16;
  if (hi >= n_heads || col_base >= kV) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;     // 0..3
  const int lane = tid & 31;     // 0..31
  const int l16 = lane & 15;     // 0..15
  const int half = lane >> 4;    // 0..1

  // 16-byte aligned, bank-conflict-free LDS tiles (~6.1 KB total).
  __shared__ alignas(16) short s_ST[16][136];
  __shared__ alignas(16) short s_DT[16][56];

  float* state_head =
      ssm_state +
      static_cast<std::size_t>(hi) * kGdpD * static_cast<std::size_t>(kV);

  // Load initial S[d, col_base + v_col] into FP32 WMMA accumulators.
  GdpFloatx8 s_acc[2];
#pragma unroll
  for (int tile = 0; tile < 2; ++tile) {
    const int d = wave * 32 + tile * 16 + l16;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int v_col = 2 * r + half;
      s_acc[tile][r] =
          state_head[static_cast<std::size_t>(d) * kV + col_base + v_col];
    }
  }

  const std::size_t head_chunk_base =
      static_cast<std::size_t>(hi) * static_cast<std::size_t>(n_chunks);

  for (int ci = 0; ci < n_chunks; ++ci) {
    const int t0 = ci * kC;
    const int c_len = min(kC, n_tokens - t0);
    const int b_len = 3 * c_len;
    const std::size_t chunk_id = head_chunk_base + static_cast<std::size_t>(ci);

    const float* u_ptr = scratch.u + chunk_id * (kB * kV);
    const short* w_ptr =
        reinterpret_cast<const short*>(scratch.w + chunk_id * (kB * kGdpD));
    const short* kt_ptr =
        reinterpret_cast<const short*>(scratch.k_t + chunk_id * (kGdpD * kB));
    const short* qd_ptr =
        reinterpret_cast<const short*>(scratch.q_d + chunk_id * (kC * kGdpD));
    const short* aqk_ptr =
        reinterpret_cast<const short*>(scratch.a_qk + chunk_id * (kC * kB));
    const float decay_chunk = __expf(scratch.g_end[chunk_id]);

    // 1. Stage S_T[v_col][d] into LDS as BF16.
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int d = wave * 32 + tile * 16 + l16;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int v_col = 2 * r + half;
        s_ST[v_col][d] = static_cast<short>(FloatToBf16Rne(s_acc[tile][r]));
      }
    }
    __syncthreads();

    // 2. Waves 0..2: Delta[16, 16] = U - W @ S_T^T -> write s_DT[v_col][p].
    //    Wave 3:     O_base[16, 16] = Q_dec @ S_T^T.
    //    Keep loop rolled (#pragma unroll 1) to stay <=64 VGPRs -> 3-4 WGs/CU!
    GdpFloatx8 prod = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const short* a_row =
        (wave < 3) ? (w_ptr + (wave * 16 + l16) * kGdpD) : (qd_ptr + l16 * kGdpD);
#pragma unroll 1
    for (int k0 = 0; k0 < kGdpD; k0 += 16) {
      const GdpBf16x16 a_frag = LoadBf16x16(a_row + k0);
      const GdpBf16x16 b_frag = LoadBf16x16(&s_ST[l16][k0]);
      prod = GdpWmmaBf16(a_frag, b_frag, prod);
    }

    if (wave < 3) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int p = wave * 16 + 2 * r + half;
        const float delta =
            (p < b_len) ? (u_ptr[p * kV + col_base + l16] - prod[r]) : 0.0f;
        s_DT[l16][p] = static_cast<short>(FloatToBf16Rne(delta));
      }
    }
    __syncthreads();

    // 3. Wave 3 finishes output: O = O_base + A_qk @ D_T^T -> global out.
    if (wave == 3) {
      const short* aqk_row = aqk_ptr + l16 * kB;
#pragma unroll 1
      for (int p0 = 0; p0 < kB; p0 += 16) {
        const GdpBf16x16 a_frag = LoadBf16x16(aqk_row + p0);
        const GdpBf16x16 b_frag = LoadBf16x16(&s_DT[l16][p0]);
        prod = GdpWmmaBf16(a_frag, b_frag, prod);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int lt = 2 * r + half;
        if (lt < c_len) {
          out[static_cast<std::size_t>(t0 + lt) * (n_heads * kV) + hi * kV +
              col_base + l16] = prod[r];
        }
      }
    }

    // 4. All 4 waves update S_T = exp(G_end) * S_T + D_T @ K_tilde_T^T in FP32.
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        s_acc[tile][r] *= decay_chunk;
      }
    }
    const short* kt_row0 = kt_ptr + (wave * 32 + l16) * kB;
    const short* kt_row1 = kt_ptr + (wave * 32 + 16 + l16) * kB;
#pragma unroll 1
    for (int p0 = 0; p0 < kB; p0 += 16) {
      const GdpBf16x16 a_frag = LoadBf16x16(&s_DT[l16][p0]);
      const GdpBf16x16 b0 = LoadBf16x16(kt_row0 + p0);
      const GdpBf16x16 b1 = LoadBf16x16(kt_row1 + p0);
      s_acc[0] = GdpWmmaBf16(a_frag, b0, s_acc[0]);
      s_acc[1] = GdpWmmaBf16(a_frag, b1, s_acc[1]);
    }
  }

  if (update_state) {
#pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
      const int d = wave * 32 + tile * 16 + l16;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int v_col = 2 * r + half;
        state_head[static_cast<std::size_t>(d) * kV + col_base + v_col] =
            s_acc[tile][r];
      }
    }
  }
}

// ---------------- GDP Output Gate (SiLU) + Per-Head RMSNorm * ssm_norm ----------------
// Grid: (n_heads, n_tokens), Block: 64 threads (v_head_dim == 64).
__global__ void GdpGateRmsNormKernel(float* __restrict__ out,
                                     const float* __restrict__ gate,
                                     const float* __restrict__ ssm_norm,
                                     int n_tokens, int n_heads, int v_head_dim,
                                     float eps) {
  const int hi = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (hi >= n_heads || t >= n_tokens) return;

  const int j = static_cast<int>(threadIdx.x);
  const std::size_t off =
      static_cast<std::size_t>(t) * (n_heads * v_head_dim) + hi * v_head_dim +
      j;

  float val = 0.0f;
  if (j < v_head_dim) {
    val = out[off] * SiluF(gate[off]);
  }

  // Sum of squares across v_head_dim (64 threads = 2 waves).
  __shared__ float s_wave[2];
  const float wsum = Wave32Sum(val * val);
  if ((j & 31) == 0) s_wave[j >> 5] = wsum;
  __syncthreads();

  const float inv_rms =
      rsqrtf((s_wave[0] + s_wave[1]) / static_cast<float>(v_head_dim) + eps);
  if (j < v_head_dim) {
    out[off] = val * inv_rms * ssm_norm[hi * v_head_dim + j];
  }
}

}  // namespace

bool LaunchGdpConv1dSilu(const float* q_in, const float* k_in,
                         const float* v_in, const float* conv_w,
                         float* conv_state, float* mixed_out, int n_tokens,
                         int q_dim, int k_dim, int v_dim, int conv_k,
                         bool update_state, hipStream_t stream,
                         float* step_conv_out) {
  if (n_tokens <= 0) return true;
  if (conv_k != 4) return false;
  const int channels = q_dim + k_dim + v_dim;
  const int blocks = (channels + 255) / 256;
  hipLaunchKernelGGL(GdpConv1dSiluKernel, dim3(blocks), dim3(256), 0, stream,
                     q_in, k_in, v_in, conv_w, conv_state, mixed_out, n_tokens,
                     q_dim, k_dim, v_dim, conv_k, update_state, step_conv_out);
  return hipGetLastError() == hipSuccess;
}

bool LaunchGdpRecurrence(const float* mixed_qkv, const float* alpha_proj,
                         const float* beta_proj, const float* ssm_a,
                         const float* ssm_dt_b, float* ssm_state, float* out,
                         int n_tokens, int n_heads, int d_state, int v_head_dim,
                         int n_householder, float decay_min, bool update_state,
                         hipStream_t stream, float* step_ssm_out,
                         const GdpChunkScratch* chunk_scratch) {
  if (n_tokens <= 0) return true;
  if (d_state != kGdpD || (v_head_dim % kGdpColChunk) != 0) return false;
  if (chunk_scratch != nullptr && chunk_scratch->u != nullptr &&
      n_tokens >= GdpChunkScratch::kChunkTokens && step_ssm_out == nullptr &&
      n_householder == 3 && v_head_dim == 64 && IsRdna3GdpDevice()) {
    const int n_chunks =
        (n_tokens + GdpChunkScratch::kChunkTokens - 1) /
        GdpChunkScratch::kChunkTokens;
    if (n_chunks <= chunk_scratch->max_chunks) {
      hipLaunchKernelGGL(GdpChunkPrepareKernel, dim3(n_heads, n_chunks),
                         dim3(128), 0, stream, mixed_qkv, alpha_proj, beta_proj,
                         ssm_a, ssm_dt_b, *chunk_scratch, n_tokens, n_heads,
                         n_chunks, decay_min);
      if (hipGetLastError() != hipSuccess) return false;
      hipLaunchKernelGGL(GdpChunkPropagateWmmaKernel, dim3(n_heads, 4),
                         dim3(128), 0, stream, *chunk_scratch, ssm_state, out,
                         n_tokens, n_heads, n_chunks, update_state);
      return hipGetLastError() == hipSuccess;
    }
  }
  const dim3 grid(n_heads, v_head_dim / kGdpColChunk);
  hipLaunchKernelGGL(GdpRecurrenceKernel, grid, dim3(128), 0, stream, mixed_qkv,
                     alpha_proj, beta_proj, ssm_a, ssm_dt_b, ssm_state, out,
                     n_tokens, n_heads, v_head_dim, n_householder, decay_min,
                     update_state, step_ssm_out);
  return hipGetLastError() == hipSuccess;
}

bool LaunchGdpGateRmsNorm(float* out, const float* gate, const float* ssm_norm,
                          int n_tokens, int n_heads, int v_head_dim, float eps,
                          hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if (v_head_dim > 64) return false;
  hipLaunchKernelGGL(GdpGateRmsNormKernel, dim3(n_heads, n_tokens), dim3(64), 0,
                     stream, out, gate, ssm_norm, n_tokens, n_heads, v_head_dim,
                     eps);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::nemochonk::kernels
