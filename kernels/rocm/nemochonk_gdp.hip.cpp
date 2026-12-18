#include "kernels/rocm/nemochonk_kernels.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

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
                         hipStream_t stream, float* step_ssm_out) {
  if (n_tokens <= 0) return true;
  if (d_state != kGdpD || (v_head_dim % kGdpColChunk) != 0) return false;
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
