#include "kernels/rocm/nemochonk_vision.h"

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace gufo::models::nemochonk::vision_kernels {
namespace {

__device__ __forceinline__ float Wave32Sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

__global__ void PixtralPatchIm2ColKernel(const float* __restrict__ img_chw,
                                         float* __restrict__ out, int h, int w,
                                         int patch) {
  const int nx = w / patch;
  const int p_idx = static_cast<int>(blockIdx.x);
  const int py = p_idx / nx;
  const int px = p_idx % nx;
  const int p_dim = 3 * patch * patch;
  float* dst = out + static_cast<std::size_t>(p_idx) * p_dim;

  for (int i = threadIdx.x; i < p_dim; i += blockDim.x) {
    const int pp = patch * patch;
    const int c = i / pp;
    const int rem = i % pp;
    const int dy = rem / patch;
    const int dx = rem % patch;
    const int y = py * patch + dy;
    const int x = px * patch + dx;
    dst[i] = img_chw[(static_cast<std::size_t>(c) * h + y) * w + x];
  }
}

__global__ void PixtralRope2DKernel(float* __restrict__ q,
                                    float* __restrict__ k, int ny, int nx,
                                    int n_heads, int head_dim, float theta) {
  const int p_idx = static_cast<int>(blockIdx.x);
  const int h = static_cast<int>(blockIdx.y);
  const int pair = static_cast<int>(threadIdx.x);  // 0 .. head_dim/2 - 1 (0..63)
  const int half_pairs = head_dim >> 2;             // 32
  if (p_idx >= ny * nx || h >= n_heads || pair >= (head_dim >> 1)) return;

  const int pos_h = p_idx / nx;
  const int pos_w = p_idx % nx;

  float pos = 0.0f;
  float exp_arg = 0.0f;
  if (pair < half_pairs) {
    pos = static_cast<float>(pos_h);
    exp_arg = -4.0f * static_cast<float>(pair) / static_cast<float>(head_dim);
  } else {
    const int p2 = pair - half_pairs;
    pos = static_cast<float>(pos_w);
    exp_arg =
        -(4.0f * static_cast<float>(p2) + 2.0f) / static_cast<float>(head_dim);
  }
  const float angle = pos * powf(theta, exp_arg);
  const float cs = cosf(angle);
  const float sn = sinf(angle);

  const std::size_t base =
      (static_cast<std::size_t>(p_idx) * n_heads + h) * head_dim + 2 * pair;
  const float q0 = q[base];
  const float q1 = q[base + 1];
  q[base] = q0 * cs - q1 * sn;
  q[base + 1] = q0 * sn + q1 * cs;

  const float k0 = k[base];
  const float k1 = k[base + 1];
  k[base] = k0 * cs - k1 * sn;
  k[base + 1] = k0 * sn + k1 * cs;
}

// Grid: (n_heads, n_patches), Block: 256 (8 waves x 32 lanes).
// For head_dim = 128 = 4 * 32: each wave holds q[4] and o[4], processes 1 key/step -> 8 keys/iter!
constexpr int kVitDim = 128;
constexpr int kVitPerLane = kVitDim / 32;  // 4

__launch_bounds__(256, 2) __global__
    void PixtralBidirectionalAttnKernel(const float* __restrict__ q,
                                        const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        float* __restrict__ out, int n_patches,
                                        int n_heads, float scale) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (h >= n_heads || t >= n_patches) return;

  const int wave = threadIdx.x >> 5;  // 0..7
  const int lane = threadIdx.x & 31;

  const float* q_ptr =
      q + (static_cast<std::size_t>(t) * n_heads + h) * kVitDim;
  float q_reg[kVitPerLane];
  float o_reg[kVitPerLane];
#pragma unroll
  for (int m = 0; m < kVitPerLane; ++m) {
    q_reg[m] = q_ptr[m * 32 + lane] * scale;
    o_reg[m] = 0.0f;
  }

  float m_max = -FLT_MAX;
  float l_sum = 0.0f;
  const std::size_t stride = static_cast<std::size_t>(n_heads) * kVitDim;

  for (int j = wave; j < n_patches; j += 8) {
    const float* k_ptr = k + static_cast<std::size_t>(j) * stride + h * kVitDim;
    const float* v_ptr = v + static_cast<std::size_t>(j) * stride + h * kVitDim;
    float dot = 0.0f;
#pragma unroll
    for (int m = 0; m < kVitPerLane; ++m) {
      dot = fmaf(q_reg[m], k_ptr[m * 32 + lane], dot);
    }
    const float score = Wave32Sum(dot);
    const float m_new = fmaxf(m_max, score);
    const float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
    const float p = __expf(score - m_new);
    l_sum = fmaf(l_sum, alpha, p);
    m_max = m_new;
#pragma unroll
    for (int m = 0; m < kVitPerLane; ++m) {
      o_reg[m] = fmaf(o_reg[m], alpha, p * v_ptr[m * 32 + lane]);
    }
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kVitDim];
  if (lane == 0) {
    s_m[wave] = m_max;
    s_l[wave] = l_sum;
  }
#pragma unroll
  for (int m = 0; m < kVitPerLane; ++m) {
    s_o[wave][m * 32 + lane] = o_reg[m];
  }
  __syncthreads();

  if (threadIdx.x < kVitDim) {
    float g_max = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_m[w]);
    float g_l = 0.0f;
    float o_fin = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float ws = (s_l[w] > 0.0f && s_m[w] > -FLT_MAX * 0.5f)
                           ? __expf(s_m[w] - g_max)
                           : 0.0f;
      g_l += s_l[w] * ws;
      o_fin = fmaf(s_o[w][threadIdx.x], ws, o_fin);
    }
    out[(static_cast<std::size_t>(t) * n_heads + h) * kVitDim + threadIdx.x] =
        (g_l > 0.0f) ? (o_fin / g_l) : 0.0f;
  }
}

__global__ void SwiGluKernel(const float* __restrict__ gate,
                             const float* __restrict__ up,
                             float* __restrict__ out, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
  }
}

__global__ void GeluKernel(const float* __restrict__ x, float* __restrict__ out,
                           std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = x[i];
    out[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
  }
}

__global__ void PixtralSpatialMergeKernel(const float* __restrict__ in,
                                          float* __restrict__ out, int ny,
                                          int nx, int dim, int merge) {
  const int py = ny / merge;
  const int px = nx / merge;
  const int m_idx = static_cast<int>(blockIdx.x);
  if (m_idx >= py * px) return;
  const int my = m_idx / px;
  const int mx = m_idx % px;
  const int mm = merge * merge;
  const int out_dim = dim * mm;
  float* dst = out + static_cast<std::size_t>(m_idx) * out_dim;

  for (int i = threadIdx.x; i < out_dim; i += blockDim.x) {
    const int c = i / mm;
    const int rem = i % mm;
    const int dy = rem / merge;
    const int dx = rem % merge;
    const int y = my * merge + dy;
    const int x = mx * merge + dx;
    dst[i] = in[(static_cast<std::size_t>(y) * nx + x) * dim + c];
  }
}

__global__ void InsertImgBreakKernel(const float* __restrict__ in,
                                     const float* __restrict__ img_break,
                                     float* __restrict__ out, int py, int px,
                                     int d_text) {
  const int out_row = static_cast<int>(blockIdx.x);
  const int total_rows = py * px + (py - 1);
  if (out_row >= total_rows) return;
  const int stride = px + 1;
  const int r = out_row / stride;
  const int c = out_row % stride;
  const float* src = (c == px)
                         ? img_break
                         : (in + (static_cast<std::size_t>(r) * px + c) * d_text);
  float* dst = out + static_cast<std::size_t>(out_row) * d_text;
  for (int i = threadIdx.x; i < d_text; i += blockDim.x) {
    dst[i] = src[i];
  }
}

}  // namespace

bool LaunchPixtralPatchIm2Col(const float* img_chw, float* patches_out, int h,
                              int w, int patch_size, hipStream_t stream) {
  const int n_patches = (h / patch_size) * (w / patch_size);
  if (n_patches <= 0) return false;
  hipLaunchKernelGGL(PixtralPatchIm2ColKernel, dim3(n_patches), dim3(256), 0,
                     stream, img_chw, patches_out, h, w, patch_size);
  return hipGetLastError() == hipSuccess;
}

bool LaunchPixtralRope2D(float* q, float* k, int n_patches_y, int n_patches_x,
                         int n_heads, int head_dim, float theta,
                         hipStream_t stream) {
  const int n_patches = n_patches_y * n_patches_x;
  if (n_patches <= 0) return false;
  hipLaunchKernelGGL(PixtralRope2DKernel, dim3(n_patches, n_heads),
                     dim3(head_dim / 2), 0, stream, q, k, n_patches_y,
                     n_patches_x, n_heads, head_dim, theta);
  return hipGetLastError() == hipSuccess;
}

bool LaunchPixtralBidirectionalAttn(const float* q, const float* k,
                                    const float* v, float* out, int n_patches,
                                    int n_heads, int head_dim, float scale,
                                    hipStream_t stream) {
  if (n_patches <= 0 || head_dim != kVitDim) return false;
  hipLaunchKernelGGL(PixtralBidirectionalAttnKernel, dim3(n_heads, n_patches),
                     dim3(256), 0, stream, q, k, v, out, n_patches, n_heads,
                     scale);
  return hipGetLastError() == hipSuccess;
}

bool LaunchSwiGlu(const float* gate, const float* up, float* out, std::size_t n,
                  hipStream_t stream) {
  if (n == 0) return true;
  const int blocks = static_cast<int>((n + 255) / 256);
  hipLaunchKernelGGL(SwiGluKernel, dim3(blocks), dim3(256), 0, stream, gate, up,
                     out, n);
  return hipGetLastError() == hipSuccess;
}

bool LaunchGelu(const float* x, float* out, std::size_t n, hipStream_t stream) {
  if (n == 0) return true;
  const int blocks = static_cast<int>((n + 255) / 256);
  hipLaunchKernelGGL(GeluKernel, dim3(blocks), dim3(256), 0, stream, x, out, n);
  return hipGetLastError() == hipSuccess;
}

bool LaunchPixtralSpatialMerge(const float* in, float* out, int ny, int nx,
                               int dim, int merge, hipStream_t stream) {
  const int n_merged = (ny / merge) * (nx / merge);
  if (n_merged <= 0) return false;
  hipLaunchKernelGGL(PixtralSpatialMergeKernel, dim3(n_merged), dim3(256), 0,
                     stream, in, out, ny, nx, dim, merge);
  return hipGetLastError() == hipSuccess;
}

bool LaunchInsertImgBreak(const float* in, const float* img_break, float* out,
                          int py, int px, int d_text, hipStream_t stream) {
  const int total_rows = py * px + (py - 1);
  if (total_rows <= 0) return false;
  hipLaunchKernelGGL(InsertImgBreakKernel, dim3(total_rows), dim3(256), 0,
                     stream, in, img_break, out, py, px, d_text);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::nemochonk::vision_kernels
