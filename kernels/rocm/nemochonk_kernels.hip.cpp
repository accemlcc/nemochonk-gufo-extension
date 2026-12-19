#include "kernels/rocm/nemochonk_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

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

  if ((d & 3) == 0 && d <= 4096) {
    const int d4 = d >> 2;
    const auto* s0 = reinterpret_cast<const float4*>(st);
    const auto* s1 = reinterpret_cast<const float4*>(st + d);
    const auto* s2 = reinterpret_cast<const float4*>(st + 2 * d);
    const auto* nw = reinterpret_cast<const float4*>(norm_w);
    auto* dst4 = reinterpret_cast<float4*>(dst);

    float4 vals[4];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = static_cast<int>(threadIdx.x) + k * 256;
      if (i < d4) {
        const float4 a = s0[i];
        const float4 b = s1[i];
        const float4 c = s2[i];
        float4 v;
        v.x = fmaf(w2, c.x, fmaf(w1, b.x, w0 * a.x));
        v.y = fmaf(w2, c.y, fmaf(w1, b.y, w0 * a.y));
        v.z = fmaf(w2, c.z, fmaf(w1, b.z, w0 * a.z));
        v.w = fmaf(w2, c.w, fmaf(w1, b.w, w0 * a.w));
        vals[k] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
      }
    }
    __shared__ float s_wave[8];
    const float total = BlockSum256(ss, s_wave);
    const float inv_rms = rsqrtf(total / static_cast<float>(d) + eps);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = static_cast<int>(threadIdx.x) + k * 256;
      if (i < d4) {
        const float4 v = vals[k];
        const float4 w = nw[i];
        dst4[i] = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                              v.z * inv_rms * w.z, v.w * inv_rms * w.w);
      }
    }
    return;
  }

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

__global__ void HcReadRmsNormPairKernel(const float* __restrict__ streams,
                                        const float* __restrict__ hc_w_a,
                                        const float* __restrict__ norm_w_a,
                                        float* __restrict__ out_a,
                                        const float* __restrict__ hc_w_b,
                                        const float* __restrict__ norm_w_b,
                                        float* __restrict__ out_b, int n_tokens,
                                        int d, float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;

  const float wa0 = hc_w_a[0], wa1 = hc_w_a[1], wa2 = hc_w_a[2];
  const float wb0 = hc_w_b[0], wb1 = hc_w_b[1], wb2 = hc_w_b[2];
  const float* st = streams + static_cast<std::size_t>(t) * 3 * d;
  const int d4 = d >> 2;
  const auto* s0 = reinterpret_cast<const float4*>(st);
  const auto* s1 = reinterpret_cast<const float4*>(st + d);
  const auto* s2 = reinterpret_cast<const float4*>(st + 2 * d);
  const auto* nwa = reinterpret_cast<const float4*>(norm_w_a);
  const auto* nwb = reinterpret_cast<const float4*>(norm_w_b);
  auto* dsta = reinterpret_cast<float4*>(out_a + static_cast<std::size_t>(t) * d);
  auto* dstb = reinterpret_cast<float4*>(out_b + static_cast<std::size_t>(t) * d);

  float4 va[4];
  float4 vb[4];
  float ssa = 0.0f;
  float ssb = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = static_cast<int>(threadIdx.x) + k * 256;
    if (i < d4) {
      const float4 x0 = s0[i];
      const float4 x1 = s1[i];
      const float4 x2 = s2[i];
      float4 a;
      a.x = fmaf(wa2, x2.x, fmaf(wa1, x1.x, wa0 * x0.x));
      a.y = fmaf(wa2, x2.y, fmaf(wa1, x1.y, wa0 * x0.y));
      a.z = fmaf(wa2, x2.z, fmaf(wa1, x1.z, wa0 * x0.z));
      a.w = fmaf(wa2, x2.w, fmaf(wa1, x1.w, wa0 * x0.w));
      float4 b;
      b.x = fmaf(wb2, x2.x, fmaf(wb1, x1.x, wb0 * x0.x));
      b.y = fmaf(wb2, x2.y, fmaf(wb1, x1.y, wb0 * x0.y));
      b.z = fmaf(wb2, x2.z, fmaf(wb1, x1.z, wb0 * x0.z));
      b.w = fmaf(wb2, x2.w, fmaf(wb1, x1.w, wb0 * x0.w));
      va[k] = a;
      vb[k] = b;
      ssa = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ssa))));
      ssb = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ssb))));
    }
  }
  __shared__ float s_wave_a[8];
  __shared__ float s_wave_b[8];
  const float inv_a =
      rsqrtf(BlockSum256(ssa, s_wave_a) / static_cast<float>(d) + eps);
  const float inv_b =
      rsqrtf(BlockSum256(ssb, s_wave_b) / static_cast<float>(d) + eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = static_cast<int>(threadIdx.x) + k * 256;
    if (i < d4) {
      const float4 a = va[k];
      const float4 b = vb[k];
      const float4 wa = nwa[i];
      const float4 wb = nwb[i];
      dsta[i] = make_float4(a.x * inv_a * wa.x, a.y * inv_a * wa.y,
                            a.z * inv_a * wa.z, a.w * inv_a * wa.w);
      dstb[i] = make_float4(b.x * inv_b * wb.x, b.y * inv_b * wb.y,
                            b.z * inv_b * wb.z, b.w * inv_b * wb.w);
    }
  }
}

__global__ void HcWriteVec4Kernel(float* __restrict__ streams,
                                  const float* __restrict__ mix,
                                  const float* __restrict__ hc_w,
                                  const float* __restrict__ update,
                                  int n_tokens, int d) {
  const int t = static_cast<int>(blockIdx.y);
  const int i4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int d4 = d >> 2;
  if (t >= n_tokens || i4 >= d4) return;

  float* st = streams + static_cast<std::size_t>(t) * 3 * d;
  auto* st0 = reinterpret_cast<float4*>(st);
  auto* st1 = reinterpret_cast<float4*>(st + d);
  auto* st2 = reinterpret_cast<float4*>(st + 2 * d);
  const auto* upd =
      reinterpret_cast<const float4*>(update + static_cast<std::size_t>(t) * d);

  const float4 s0 = st0[i4];
  const float4 s1 = st1[i4];
  const float4 s2 = st2[i4];
  const float4 u = upd[i4];

  const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
  const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
  const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
  const float w0 = hc_w[0], w1 = hc_w[1], w2 = hc_w[2];

  st0[i4] = make_float4(
      fmaf(w0, u.x, fmaf(m02, s2.x, fmaf(m01, s1.x, m00 * s0.x))),
      fmaf(w0, u.y, fmaf(m02, s2.y, fmaf(m01, s1.y, m00 * s0.y))),
      fmaf(w0, u.z, fmaf(m02, s2.z, fmaf(m01, s1.z, m00 * s0.z))),
      fmaf(w0, u.w, fmaf(m02, s2.w, fmaf(m01, s1.w, m00 * s0.w))));
  st1[i4] = make_float4(
      fmaf(w1, u.x, fmaf(m12, s2.x, fmaf(m11, s1.x, m10 * s0.x))),
      fmaf(w1, u.y, fmaf(m12, s2.y, fmaf(m11, s1.y, m10 * s0.y))),
      fmaf(w1, u.z, fmaf(m12, s2.z, fmaf(m11, s1.z, m10 * s0.z))),
      fmaf(w1, u.w, fmaf(m12, s2.w, fmaf(m11, s1.w, m10 * s0.w))));
  st2[i4] = make_float4(
      fmaf(w2, u.x, fmaf(m22, s2.x, fmaf(m21, s1.x, m20 * s0.x))),
      fmaf(w2, u.y, fmaf(m22, s2.y, fmaf(m21, s1.y, m20 * s0.y))),
      fmaf(w2, u.z, fmaf(m22, s2.z, fmaf(m21, s1.z, m20 * s0.z))),
      fmaf(w2, u.w, fmaf(m22, s2.w, fmaf(m21, s1.w, m20 * s0.w))));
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

__global__ void HcWriteReadRmsNormKernel(float* __restrict__ streams,
                                         const float* __restrict__ mix,
                                         const float* __restrict__ hc_write_w,
                                         const float* __restrict__ update,
                                         const float* __restrict__ hc_read_w,
                                         const float* __restrict__ norm_w,
                                         float* __restrict__ out, int n_tokens,
                                         int d, float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;

  const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
  const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
  const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
  const float w0 = hc_write_w[0], w1 = hc_write_w[1], w2 = hc_write_w[2];
  const float r0 = hc_read_w[0], r1 = hc_read_w[1], r2 = hc_read_w[2];

  const int d4 = d >> 2;
  float* st = streams + static_cast<std::size_t>(t) * 3 * d;
  auto* st0 = reinterpret_cast<float4*>(st);
  auto* st1 = reinterpret_cast<float4*>(st + d);
  auto* st2 = reinterpret_cast<float4*>(st + 2 * d);
  const auto* upd =
      reinterpret_cast<const float4*>(update + static_cast<std::size_t>(t) * d);
  const auto* nw = reinterpret_cast<const float4*>(norm_w);
  auto* dst4 = reinterpret_cast<float4*>(out + static_cast<std::size_t>(t) * d);

  float4 vals[4];
  float ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = static_cast<int>(threadIdx.x) + k * 256;
    if (i < d4) {
      const float4 s0 = st0[i];
      const float4 s1 = st1[i];
      const float4 s2 = st2[i];
      const float4 u = upd[i];
      const float4 n0 = make_float4(
          fmaf(w0, u.x, fmaf(m02, s2.x, fmaf(m01, s1.x, m00 * s0.x))),
          fmaf(w0, u.y, fmaf(m02, s2.y, fmaf(m01, s1.y, m00 * s0.y))),
          fmaf(w0, u.z, fmaf(m02, s2.z, fmaf(m01, s1.z, m00 * s0.z))),
          fmaf(w0, u.w, fmaf(m02, s2.w, fmaf(m01, s1.w, m00 * s0.w))));
      const float4 n1 = make_float4(
          fmaf(w1, u.x, fmaf(m12, s2.x, fmaf(m11, s1.x, m10 * s0.x))),
          fmaf(w1, u.y, fmaf(m12, s2.y, fmaf(m11, s1.y, m10 * s0.y))),
          fmaf(w1, u.z, fmaf(m12, s2.z, fmaf(m11, s1.z, m10 * s0.z))),
          fmaf(w1, u.w, fmaf(m12, s2.w, fmaf(m11, s1.w, m10 * s0.w))));
      const float4 n2 = make_float4(
          fmaf(w2, u.x, fmaf(m22, s2.x, fmaf(m21, s1.x, m20 * s0.x))),
          fmaf(w2, u.y, fmaf(m22, s2.y, fmaf(m21, s1.y, m20 * s0.y))),
          fmaf(w2, u.z, fmaf(m22, s2.z, fmaf(m21, s1.z, m20 * s0.z))),
          fmaf(w2, u.w, fmaf(m22, s2.w, fmaf(m21, s1.w, m20 * s0.w))));
      st0[i] = n0;
      st1[i] = n1;
      st2[i] = n2;
      float4 v;
      v.x = fmaf(r2, n2.x, fmaf(r1, n1.x, r0 * n0.x));
      v.y = fmaf(r2, n2.y, fmaf(r1, n1.y, r0 * n0.y));
      v.z = fmaf(r2, n2.z, fmaf(r1, n1.z, r0 * n0.z));
      v.w = fmaf(r2, n2.w, fmaf(r1, n1.w, r0 * n0.w));
      vals[k] = v;
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  }
  __shared__ float s_wave[8];
  const float inv_rms =
      rsqrtf(BlockSum256(ss, s_wave) / static_cast<float>(d) + eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = static_cast<int>(threadIdx.x) + k * 256;
    if (i < d4) {
      const float4 v = vals[k];
      const float4 w = nw[i];
      dst4[i] = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                            v.z * inv_rms * w.z, v.w * inv_rms * w.w);
    }
  }
}

__global__ void HcWriteReadRmsNormPairKernel(
    float* __restrict__ streams, const float* __restrict__ mix,
    const float* __restrict__ hc_write_w, const float* __restrict__ update,
    const float* __restrict__ hc_read_w_a, const float* __restrict__ norm_w_a,
    float* __restrict__ out_a, const float* __restrict__ hc_read_w_b,
    const float* __restrict__ norm_w_b, float* __restrict__ out_b, int n_tokens,
    int d, float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;

  const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
  const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
  const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
  const float w0 = hc_write_w[0], w1 = hc_write_w[1], w2 = hc_write_w[2];
  const float ra0 = hc_read_w_a[0], ra1 = hc_read_w_a[1], ra2 = hc_read_w_a[2];
  const float rb0 = hc_read_w_b[0], rb1 = hc_read_w_b[1], rb2 = hc_read_w_b[2];

  const int d4 = d >> 2;
  float* st = streams + static_cast<std::size_t>(t) * 3 * d;
  auto* st0 = reinterpret_cast<float4*>(st);
  auto* st1 = reinterpret_cast<float4*>(st + d);
  auto* st2 = reinterpret_cast<float4*>(st + 2 * d);
  const auto* upd =
      reinterpret_cast<const float4*>(update + static_cast<std::size_t>(t) * d);
  const auto* nwa = reinterpret_cast<const float4*>(norm_w_a);
  const auto* nwb = reinterpret_cast<const float4*>(norm_w_b);
  auto* dsta =
      reinterpret_cast<float4*>(out_a + static_cast<std::size_t>(t) * d);
  auto* dstb =
      reinterpret_cast<float4*>(out_b + static_cast<std::size_t>(t) * d);

  float4 va[4];
  float4 vb[4];
  float ssa = 0.0f;
  float ssb = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = static_cast<int>(threadIdx.x) + k * 256;
    if (i < d4) {
      const float4 s0 = st0[i];
      const float4 s1 = st1[i];
      const float4 s2 = st2[i];
      const float4 u = upd[i];
      const float4 n0 = make_float4(
          fmaf(w0, u.x, fmaf(m02, s2.x, fmaf(m01, s1.x, m00 * s0.x))),
          fmaf(w0, u.y, fmaf(m02, s2.y, fmaf(m01, s1.y, m00 * s0.y))),
          fmaf(w0, u.z, fmaf(m02, s2.z, fmaf(m01, s1.z, m00 * s0.z))),
          fmaf(w0, u.w, fmaf(m02, s2.w, fmaf(m01, s1.w, m00 * s0.w))));
      const float4 n1 = make_float4(
          fmaf(w1, u.x, fmaf(m12, s2.x, fmaf(m11, s1.x, m10 * s0.x))),
          fmaf(w1, u.y, fmaf(m12, s2.y, fmaf(m11, s1.y, m10 * s0.y))),
          fmaf(w1, u.z, fmaf(m12, s2.z, fmaf(m11, s1.z, m10 * s0.z))),
          fmaf(w1, u.w, fmaf(m12, s2.w, fmaf(m11, s1.w, m10 * s0.w))));
      const float4 n2 = make_float4(
          fmaf(w2, u.x, fmaf(m22, s2.x, fmaf(m21, s1.x, m20 * s0.x))),
          fmaf(w2, u.y, fmaf(m22, s2.y, fmaf(m21, s1.y, m20 * s0.y))),
          fmaf(w2, u.z, fmaf(m22, s2.z, fmaf(m21, s1.z, m20 * s0.z))),
          fmaf(w2, u.w, fmaf(m22, s2.w, fmaf(m21, s1.w, m20 * s0.w))));
      st0[i] = n0;
      st1[i] = n1;
      st2[i] = n2;
      float4 a;
      a.x = fmaf(ra2, n2.x, fmaf(ra1, n1.x, ra0 * n0.x));
      a.y = fmaf(ra2, n2.y, fmaf(ra1, n1.y, ra0 * n0.y));
      a.z = fmaf(ra2, n2.z, fmaf(ra1, n1.z, ra0 * n0.z));
      a.w = fmaf(ra2, n2.w, fmaf(ra1, n1.w, ra0 * n0.w));
      float4 b;
      b.x = fmaf(rb2, n2.x, fmaf(rb1, n1.x, rb0 * n0.x));
      b.y = fmaf(rb2, n2.y, fmaf(rb1, n1.y, rb0 * n0.y));
      b.z = fmaf(rb2, n2.z, fmaf(rb1, n1.z, rb0 * n0.z));
      b.w = fmaf(rb2, n2.w, fmaf(rb1, n1.w, rb0 * n0.w));
      va[k] = a;
      vb[k] = b;
      ssa = fmaf(a.x, a.x, fmaf(a.y, a.y, fmaf(a.z, a.z, fmaf(a.w, a.w, ssa))));
      ssb = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ssb))));
    }
  }
  __shared__ float s_wave_a[8];
  __shared__ float s_wave_b[8];
  const float inv_a =
      rsqrtf(BlockSum256(ssa, s_wave_a) / static_cast<float>(d) + eps);
  const float inv_b =
      rsqrtf(BlockSum256(ssb, s_wave_b) / static_cast<float>(d) + eps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = static_cast<int>(threadIdx.x) + k * 256;
    if (i < d4) {
      const float4 a = va[k];
      const float4 b = vb[k];
      const float4 wa = nwa[i];
      const float4 wb = nwb[i];
      dsta[i] = make_float4(a.x * inv_a * wa.x, a.y * inv_a * wa.y,
                            a.z * inv_a * wa.z, a.w * inv_a * wa.w);
      dstb[i] = make_float4(b.x * inv_b * wb.x, b.y * inv_b * wb.y,
                            b.z * inv_b * wb.z, b.w * inv_b * wb.w);
    }
  }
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

// Each wave reuses the query registers across a tile of historical keys.
// The four-term FMA and wave-reduction order matches the scalar kernel.
template <int Keys, int Queries>
__global__ void QueryKeyTile(const float* q, const float* weights,
                             const __half* cache, float* scores, int pos0,
                             int n, int stride) {
  const int first = (blockIdx.x * 8 + threadIdx.x / 32) * Keys;
  const int lane = threadIdx.x % 32;
  const int start = blockIdx.y * Queries;
  if (first >= stride) return;
  const int end = min(pos0 + min(start + Queries, n), stride);
  float keys[Keys][4];
#pragma unroll
  for (int k = 0; k < Keys; ++k)
#pragma unroll
    for (int m = 0; m < 4; ++m)
      keys[k][m] = first + k < end
                       ? __half2float(cache[(first + k) * 128 + m * 32 + lane])
                       : 0.f;
  const float scale = rsqrtf(512.f);
#pragma unroll
  for (int u = 0; u < Queries; ++u) {
    const int t = start + u;
    if (t >= n) return;
    float total[Keys] = {};
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float dots[Keys] = {};
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const float x = q[(t * 4 + h) * 128 + m * 32 + lane];
#pragma unroll
        for (int k = 0; k < Keys; ++k)
          dots[k] = fmaf(x, keys[k][m], dots[k]);
      }
#pragma unroll
      for (int k = 0; k < Keys; ++k) {
        const float dot = Wave32Sum(dots[k]);
        total[k] = fmaf(fmaxf(dot, 0.f), weights[t * 4 + h] * scale, total[k]);
      }
    }
    if (!lane) {
#pragma unroll
      for (int k = 0; k < Keys; ++k)
        if (first + k < stride)
          scores[t * stride + first + k] = first + k <= pos0 + t ? total[k] : -FLT_MAX;
    }
  }
}

// RDNA 3.5 FP16 WMMA Indexer scoring for prefill batches (n >= 8, heads=4, dim=128).
// Loads 32 FP16 historical keys ONCE into LDS and scores up to 32 queries x 4 heads
// (128 dot-128 products per key!) using native 16x16x16 FP16->FP32 WMMA.
// Cuts idx_k_cache DRAM traffic 8x vs QueryKeyTile<4,4> at 91K-512K context!
using IdxF16x16 = __attribute__((ext_vector_type(16))) _Float16;
using IdxFloatx8 = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ IdxFloatx8 IdxWmmaF16(IdxF16x16 a, IdxF16x16 b,
                                                 IdxFloatx8 c) {
#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
     defined(__gfx1152__) || defined(__gfx1153__))
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
  (void)a;
  (void)b;
  return c;
#endif
}

__device__ __forceinline__ IdxF16x16 LoadF16x16(const _Float16* ptr) {
  IdxF16x16 v;
  const uint4 lo = *reinterpret_cast<const uint4*>(ptr);
  const uint4 hi = *reinterpret_cast<const uint4*>(ptr + 8);
  std::memcpy(&v, &lo, 16);
  std::memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
  return v;
}

bool IsRdna3IdxDevice() {
  static const bool cached = []() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
    return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
  }();
  return cached;
}

__launch_bounds__(128, 3) __global__
    void IndexerScoreWmmaF16Kernel(const float* __restrict__ q,
                                   const float* __restrict__ weights,
                                   const __half* __restrict__ cache,
                                   float* __restrict__ scores, int pos0, int n,
                                   int stride) {
  const int k_base = static_cast<int>(blockIdx.x) * 32;
  const int q_base = static_cast<int>(blockIdx.y) * 32;
  if (k_base >= stride || q_base >= n) return;

  const int q_cnt = min(32, n - q_base);
  const int k_max_valid = min(pos0 + q_base + q_cnt, stride);

  const int tid = static_cast<int>(threadIdx.x);  // 0..127
  const int wave = tid >> 5;                      // 0..3
  const int lane = tid & 31;                      // 0..31
  const int wm = wave >> 1;                       // 0..1 (query tile 16)
  const int wn = wave & 1;                        // 0..1 (key tile 16)
  const int l16 = lane & 15;
  const int half = lane >> 4;

  // 17.4 KB LDS total -> 3 WGs/CU on gfx1151.
  __shared__ alignas(16) _Float16 sK[32][136];
  __shared__ alignas(16) _Float16 sQ[32][136];

  // Load 32 FP16 keys x 128 dims via 128-bit coalesced uint4 loads (4 per thread).
  for (int idx = tid; idx < 32 * 16; idx += 128) {
    const int k = idx >> 4;
    const int c8 = (idx & 15) << 3;
    const int gk = k_base + k;
    if (gk < k_max_valid) {
      *reinterpret_cast<uint4*>(&sK[k][c8]) = *reinterpret_cast<const uint4*>(
          cache + static_cast<std::size_t>(gk) * 128 + c8);
    } else {
      *reinterpret_cast<uint4*>(&sK[k][c8]) = make_uint4(0, 0, 0, 0);
    }
  }

  const float scale = rsqrtf(512.f);
  IdxFloatx8 total = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int h = 0; h < 4; ++h) {
    // Load 32 queries for head h (F32 -> FP16) into sQ[32][136].
    for (int idx = tid; idx < 32 * 32; idx += 128) {
      const int u = idx >> 5;
      const int c4 = (idx & 31) << 2;
      _Float16* dst = &sQ[u][c4];
      if (u < q_cnt) {
        const float4 qv = *reinterpret_cast<const float4*>(
            q + (static_cast<std::size_t>(q_base + u) * 4 + h) * 128 + c4);
        dst[0] = static_cast<_Float16>(qv.x);
        dst[1] = static_cast<_Float16>(qv.y);
        dst[2] = static_cast<_Float16>(qv.z);
        dst[3] = static_cast<_Float16>(qv.w);
      } else {
        dst[0] = static_cast<_Float16>(0.f);
        dst[1] = static_cast<_Float16>(0.f);
        dst[2] = static_cast<_Float16>(0.f);
        dst[3] = static_cast<_Float16>(0.f);
      }
    }
    __syncthreads();

    IdxFloatx8 dot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const _Float16* q_row = &sQ[wm * 16 + l16][0];
    const _Float16* k_row = &sK[wn * 16 + l16][0];
#pragma unroll 1
    for (int k0 = 0; k0 < 128; k0 += 16) {
      const IdxF16x16 a = LoadF16x16(q_row + k0);
      const IdxF16x16 b = LoadF16x16(k_row + k0);
      dot = IdxWmmaF16(a, b, dot);
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int u = wm * 16 + 2 * r + half;
      if (u < q_cnt) {
        const float w = weights[(q_base + u) * 4 + h] * scale;
        total[r] = fmaf(fmaxf(dot[r], 0.f), w, total[r]);
      }
    }
    __syncthreads();
  }

  const int gk = k_base + wn * 16 + l16;
  if (gk < stride) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int u = wm * 16 + 2 * r + half;
      if (u < q_cnt) {
        const int t = q_base + u;
        scores[static_cast<std::size_t>(t) * stride + gk] =
            (gk <= pos0 + t) ? total[r] : -FLT_MAX;
      }
    }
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

  // Pass B: fill remaining slots deterministically in increasing index order.
  std::uint32_t out_count = s_out_count;
  const int wave = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const std::uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
  for (int base = 0;
       base < valid_kv && out_count < static_cast<std::uint32_t>(top_k);
       base += 256) {
    const int j = base + static_cast<int>(threadIdx.x);
    const bool eq =
        (j < valid_kv) && (FloatToOrderedU32(row[j]) == threshold);
    const std::uint32_t mask = static_cast<std::uint32_t>(__ballot(eq));
    const std::uint32_t w_rank = static_cast<std::uint32_t>(__popc(mask & lane_mask));
    const std::uint32_t w_tot = static_cast<std::uint32_t>(__popc(mask));
    if (lane == 0) s_hist[wave] = w_tot;
    __syncthreads();

    std::uint32_t w_off = 0u;
    std::uint32_t blk_tot = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const std::uint32_t c = s_hist[w];
      if (w < wave) w_off += c;
      blk_tot += c;
    }
    if (eq) {
      const std::uint32_t pos = out_count + w_off + w_rank;
      if (pos < static_cast<std::uint32_t>(top_k)) dst[pos] = j;
    }
    out_count += blk_tot;
    __syncthreads();
  }
}

// ---------------- MQA Attention (16 Q heads, 1 KV head, head_dim=256, NoPE) ----------------
// Supports both dense causal (topk_indices == nullptr) and sparse Top-K (topk_indices != nullptr).
// Grid: (n_heads, n_tokens), Block: 256 (8 waves of 32 threads).
// Each wave holds q[8] and o[8] (for head_dim=256 = 8*32) and processes 1 key per step
// -> 8 keys processed in parallel across the 8 waves!
constexpr int kMqaDim = 256;
constexpr int kMqaElemPerLane = kMqaDim / 32;  // 8

// One grid per radix digit, with independent histograms for contiguous
// partitions. Kernel boundaries on the same stream are the grid barriers.
__global__ void RadixHistogram(const float* scores, int stride, int pos0,
                               RadixScratch* scratch, int shift) {
  const int t = blockIdx.y;
  const int tid = threadIdx.x;
  const int valid = pos0 + t + 1;
  auto& row = scratch[t];
  const unsigned prefix = shift == 24 ? 0u : row.prefix;
  const unsigned mask = shift == 24 ? 0u : ~0u << (shift + 8);
  __shared__ unsigned bins[256];
  bins[tid] = 0;
  __syncthreads();
  const int span = (valid + gridDim.x - 1) / gridDim.x;
  const int start = blockIdx.x * span;
  const int end = min(valid, start + span);
  for (int j = start + tid; j < end; j += 256) {
    const unsigned key = FloatToOrderedU32(scores[t * stride + j]);
    if ((key & mask) == prefix) atomicAdd(&bins[(key >> shift) & 255], 1u);
  }
  __syncthreads();
  row.hist[blockIdx.x][tid] = bins[tid];
}

__global__ void RadixChoose(RadixScratch* scratch, int blocks, int shift,
                            unsigned top_k) {
  auto& row = scratch[blockIdx.x];
  const int tid = threadIdx.x;
  const int bucket = 255 - tid;
  const int wave = tid / 32;
  const int lane = tid % 32;
  unsigned count = 0;
  for (int b = 0; b < blocks; ++b) count += row.hist[b][bucket];
  unsigned inclusive = count;
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    unsigned v = __shfl_up(inclusive, delta, 32);
    if (lane >= delta) inclusive += v;
  }
  __shared__ unsigned totals[8];
  __shared__ unsigned rank, prefix;
  if (lane == 31) totals[wave] = inclusive;
  if (tid == 0) {
    rank = shift == 24 ? top_k : row.rank;
    prefix = shift == 24 ? 0u : row.prefix;
  }
  __syncthreads();
  for (int i = 0; i < wave; ++i) inclusive += totals[i];
  if (inclusive >= rank && inclusive - count < rank) {
    row.prefix = prefix | (static_cast<unsigned>(bucket) << shift);
    row.rank = rank - (inclusive - count);
  }
}

// Each wave owns consecutive indices. Reserve the first K-rank slots for
// scores strictly above the threshold, then take ties in ascending key index.
// No atomics or dependence on workgroup scheduling in the output ordering.
template <bool Write>
__global__ void RadixGather(const float* scores, int stride, int pos0, int top_k,
                            RadixScratch* scratch, int* output) {
  const int t = blockIdx.y;
  const int valid = pos0 + t + 1;
  const int lane = threadIdx.x % 32;
  const int wave = blockIdx.x * 8 + threadIdx.x / 32;
  const int waves = gridDim.x * 8;
  const int span = (valid + waves - 1) / waves;
  const int first = wave * span;
  const int end = min(valid, first + span);
  auto& row = scratch[t];
  const unsigned threshold = row.prefix;
  unsigned gt = 0, eq = 0;
  if constexpr (Write) {
    for (int i = lane; i < wave; i += 32) {
      gt += row.greater[i];
      eq += row.equal[i];
    }
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
      gt += __shfl_xor(gt, delta, 32);
      eq += __shfl_xor(eq, delta, 32);
    }
    eq += static_cast<unsigned>(top_k) - row.rank;
  }
  for (int base = first; base < end; base += 32) {
    const int j = base + lane;
    const unsigned key = j < end ? FloatToOrderedU32(scores[t * stride + j]) : 0;
    const unsigned high = __ballot(j < end && key > threshold);
    const unsigned same = __ballot(j < end && key == threshold);
    if constexpr (Write) {
      const unsigned before = (1u << lane) - 1u;
      if (j < end && key >= threshold) {
        const unsigned dest = key > threshold ? gt + __popc(high & before)
                                              : eq + __popc(same & before);
        if (dest < static_cast<unsigned>(top_k)) output[t * top_k + dest] = j;
      }
    }
    gt += __popc(high);
    eq += __popc(same);
  }
  if constexpr (!Write) {
    if (!lane) {
      row.greater[wave] = gt;
      row.equal[wave] = eq;
    }
  }
}

// Two query heads per wave share aligned 128-bit K/V loads. Eight waves
// traverse disjoint key subsequences and merge their online softmax states.
struct alignas(16) Half8 { __half x[8]; };

__launch_bounds__(256, 2) __global__
void PairedMqa(const float* q, const __half* k, const __half* v,
               const int* indices, float* out, int pos0, int heads,
               int top_k, float scale) {
  const int t = blockIdx.y;
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int base = (t * heads + 2 * blockIdx.x) * kMqaDim;
  float query[2][8], acc[2][8] = {};
  float mx[2] = {-FLT_MAX, -FLT_MAX}, sum[2] = {};
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int d = 0; d < 8; ++d)
      query[h][d] = q[base + h * kMqaDim + lane * 8 + d] * scale;

  for (int i = wave; i < top_k; i += 8) {
    const int j = indices[t * top_k + i];
    if (j < 0 || j > pos0 + t) continue;
    const int offset = j * kMqaDim + lane * 8;
    Half8 key, value;
    __builtin_memcpy(&key, __builtin_assume_aligned(k + offset, 16), 16);
    __builtin_memcpy(&value, __builtin_assume_aligned(v + offset, 16), 16);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float dot = 0;
#pragma unroll
      for (int d = 0; d < 8; ++d)
        dot = fmaf(query[h][d], __half2float(key.x[d]), dot);
      const float score = Wave32Sum(dot);
      const float next = fmaxf(mx[h], score);
      const float alpha = mx[h] == -FLT_MAX ? 0.f : __expf(mx[h] - next);
      const float p = __expf(score - next);
      sum[h] = fmaf(sum[h], alpha, p);
      mx[h] = next;
#pragma unroll
      for (int d = 0; d < 8; ++d)
        acc[h][d] = fmaf(acc[h][d], alpha, p * __half2float(value.x[d]));
    }
  }
  __shared__ float maxima[2][8], sums[2][8], partial[2][8][kMqaDim];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!lane) {
      maxima[h][wave] = mx[h];
      sums[h][wave] = sum[h];
    }
#pragma unroll
    for (int d = 0; d < 8; ++d)
      partial[h][wave][d * 32 + lane] = acc[h][d];
  }
  __syncthreads();
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float peak = -FLT_MAX;
    for (int w = 0; w < 8; ++w) peak = fmaxf(peak, maxima[h][w]);
    float norm = 0, result = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const float factor = sums[h][w] > 0 ? __expf(maxima[h][w] - peak) : 0.f;
      norm += sums[h][w] * factor;
      result = fmaf(partial[h][w][threadIdx.x], factor, result);
    }
    out[base + h * kMqaDim + lane * 8 + wave] =
        norm > 0 ? result * (1.f / norm) : 0.f;
  }
}

__device__ __forceinline__ std::uint32_t DevicePerm(std::uint32_t a,
                                                    std::uint32_t b,
                                                    std::uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(a, b, sel);
#else
  (void)a;
  (void)b;
  (void)sel;
  return 0u;
#endif
}

// Single-pass WMMA Flash-Attention for MQA (HQ=16, HKV=1, HD=256, NoPE, FP16 KV).
// 1 block = 1 token (4 waves / 128 threads); BK=64 keys/tile, 2x128-dim K/V halves.
__launch_bounds__(128, 2) __global__
    void MqaAttentionWmmaF16Kernel(const float* __restrict__ q,
                                   const __half* __restrict__ k_cache,
                                   const __half* __restrict__ v_cache,
                                   const std::int32_t* __restrict__ topk_indices,
                                   float* __restrict__ out, int pos0,
                                   int n_tokens, int top_k, float scale) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;
  constexpr int kHQ = 16;
  constexpr int kHD = 256;
  constexpr int kBK = 64;
  constexpr int kQRow = 264;
  constexpr int kKRow = 136;
  constexpr int kVTRow = 72;
  constexpr int kPRow = 72;

  __shared__ alignas(16) _Float16 sh_q[kHQ * kQRow];
  __shared__ alignas(16) union {
    _Float16 k[kBK * kKRow];
    _Float16 vt[128 * kVTRow];
    float s[kHQ * kBK];
  } sh_kv;
  __shared__ alignas(16) _Float16 sh_p[kHQ * kPRow];
  __shared__ float sh_m[kHQ];
  __shared__ float sh_l[kHQ];
  __shared__ float sh_alpha[kHQ];
  __shared__ int sh_pos[kBK];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int k_loc = lane >> 3;
  const int d16 = lane & 7;

  // Load Q[t, 0..15, 0..255] * scale into sh_q once per token.
  const auto* q4 = reinterpret_cast<const float4*>(
      q + static_cast<std::size_t>(t) * kHQ * kHD);
  for (int i = tid; i < kHQ * (kHD / 4); i += 128) {
    const int h = i >> 6;
    const int d4 = i & 63;
    const float4 v = q4[i];
    _Float16 h4[4] = {static_cast<_Float16>(v.x * scale),
                      static_cast<_Float16>(v.y * scale),
                      static_cast<_Float16>(v.z * scale),
                      static_cast<_Float16>(v.w * scale)};
    uint2 packed;
    std::memcpy(&packed, h4, 8);
    *reinterpret_cast<uint2*>(sh_q + h * kQRow + d4 * 4) = packed;
  }
  if (tid < kHQ) {
    sh_m[tid] = -FLT_MAX;
    sh_l[tid] = 0.0f;
  }

  const int valid_kv = pos0 + t + 1;
  const bool sparse = (topk_indices != nullptr);
  const int n_keys = sparse ? top_k : valid_kv;
  const std::int32_t* idx_row =
      sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

  IdxFloatx8 o_acc[4] = {};

  for (int k0 = 0; k0 < n_keys; k0 += kBK) {
    const int cnt = min(kBK, n_keys - k0);
    if (tid < kBK) {
      int p = -1;
      if (tid < cnt) {
        p = sparse ? idx_row[k0 + tid] : (k0 + tid);
        if (p < 0 || p >= valid_kv) p = -1;
      }
      sh_pos[tid] = p;
    }
    __syncthreads();

    // 1. S[16, 64] = Q[16, 256] @ K[64, 256]^T in two 128-dim halves.
    IdxFloatx8 s_acc = {};
    for (int kh = 0; kh < 2; ++kh) {
      if (kh > 0) __syncthreads();
#pragma unroll 1
      for (int kb = 0; kb < kBK; kb += 16) {
        const int ki = kb + wave * 4 + k_loc;
        const int p = sh_pos[ki];
        uint4 lo8 = make_uint4(0u, 0u, 0u, 0u);
        uint4 hi8 = make_uint4(0u, 0u, 0u, 0u);
        if (p >= 0) {
          const auto* kp = reinterpret_cast<const uint4*>(
              k_cache + static_cast<std::size_t>(p) * kHD + kh * 128 +
              d16 * 16);
          lo8 = kp[0];
          hi8 = kp[1];
        }
        _Float16* dst = sh_kv.k + ki * kKRow + d16 * 16;
        *reinterpret_cast<uint4*>(dst) = lo8;
        *reinterpret_cast<uint4*>(dst + 8) = hi8;
      }
      __syncthreads();

#pragma unroll 1
      for (int kc = 0; kc < 8; ++kc) {
        const IdxF16x16 qa =
            LoadF16x16(sh_q + l16 * kQRow + kh * 128 + kc * 16);
        const IdxF16x16 kb_frag =
            LoadF16x16(sh_kv.k + (wave * 16 + l16) * kKRow + kc * 16);
        s_acc = IdxWmmaF16(qa, kb_frag, s_acc);
      }
    }
    __syncthreads();

    // 2. Write S tile to sh_kv.s and run exact FP32 online softmax (8 lanes/head).
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int hr = 2 * r + half;
      const int kc = wave * 16 + l16;
      sh_kv.s[hr * kBK + kc] = s_acc[r];
    }
    __syncthreads();

    {
      const int h = tid >> 3;
      const int l8 = tid & 7;
      const int c0 = l8 * 8;
      float sv[8];
      float tm = -FLT_MAX;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v =
            (sh_pos[c0 + j] >= 0) ? sh_kv.s[h * kBK + c0 + j] : -FLT_MAX;
        sv[j] = v;
        tm = fmaxf(tm, v);
      }
      tm = fmaxf(tm, __shfl_xor(tm, 1, 32));
      tm = fmaxf(tm, __shfl_xor(tm, 2, 32));
      tm = fmaxf(tm, __shfl_xor(tm, 4, 32));

      const float m_old = sh_m[h];
      const float m_new = fmaxf(m_old, tm);
      const bool has_any = (m_new > -FLT_MAX * 0.5f);
      const float alpha = (has_any && m_old > -FLT_MAX * 0.5f)
                              ? expf(m_old - m_new)
                              : 0.0f;
      float tl = 0.0f;
      _Float16 ph[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float p =
            (has_any && sh_pos[c0 + j] >= 0) ? expf(sv[j] - m_new) : 0.0f;
        tl += p;
        ph[j] = static_cast<_Float16>(p);
      }
      uint4 p_packed;
      std::memcpy(&p_packed, ph, 16);
      *reinterpret_cast<uint4*>(sh_p + h * kPRow + c0) = p_packed;
      tl += __shfl_xor(tl, 1, 32);
      tl += __shfl_xor(tl, 2, 32);
      tl += __shfl_xor(tl, 4, 32);
      if (l8 == 0) {
        sh_m[h] = m_new;
        sh_l[h] = fmaf(sh_l[h], alpha, tl);
        sh_alpha[h] = alpha;
      }
    }
    __syncthreads();

    if (k0 > 0) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float a = sh_alpha[2 * r + half];
        o_acc[0][r] *= a;
        o_acc[1][r] *= a;
        o_acc[2][r] *= a;
        o_acc[3][r] *= a;
      }
    }

    // 3. O[16, 256] += P[16, 64] @ V[64, 256] in two 128-dim halves with
    //    in-register 2-key transpose + rotated ds_store_b32.
    const int k_odd = k_loc & 1;
    for (int vh = 0; vh < 2; ++vh) {
      if (vh > 0) __syncthreads();
#pragma unroll 1
      for (int kb = 0; kb < kBK; kb += 16) {
        const int ki = kb + wave * 4 + k_loc;
        const int ki_even = ki & ~1;
        const int p = sh_pos[ki];
        std::uint32_t w[8] = {};
        if (p >= 0) {
          const auto* vp = reinterpret_cast<const uint4*>(
              v_cache + static_cast<std::size_t>(p) * kHD + vh * 128 +
              d16 * 16);
          const uint4 v0 = vp[0];
          const uint4 v1 = vp[1];
          w[0] = v0.x;
          w[1] = v0.y;
          w[2] = v0.z;
          w[3] = v0.w;
          w[4] = v1.x;
          w[5] = v1.y;
          w[6] = v1.z;
          w[7] = v1.w;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int jr = (j + d16) & 7;
          const std::uint32_t mine = w[jr];
          const std::uint32_t other =
              static_cast<std::uint32_t>(__shfl_xor(static_cast<int>(mine), 8, 32));
          const std::uint32_t packed =
              k_odd ? DevicePerm(mine, other, 0x07060302u)
                    : DevicePerm(other, mine, 0x05040100u);
          *reinterpret_cast<std::uint32_t*>(
              sh_kv.vt + (d16 * 16 + jr * 2 + k_odd) * kVTRow + ki_even) =
              packed;
        }
      }
      __syncthreads();

#pragma unroll 1
      for (int kt = 0; kt < 4; ++kt) {
        const IdxF16x16 pa = LoadF16x16(sh_p + l16 * kPRow + kt * 16);
        const IdxF16x16 vb0 =
            LoadF16x16(sh_kv.vt + (wave * 32 + l16) * kVTRow + kt * 16);
        const IdxF16x16 vb1 =
            LoadF16x16(sh_kv.vt + (wave * 32 + 16 + l16) * kVTRow + kt * 16);
        if (vh == 0) {
          o_acc[0] = IdxWmmaF16(pa, vb0, o_acc[0]);
          o_acc[1] = IdxWmmaF16(pa, vb1, o_acc[1]);
        } else {
          o_acc[2] = IdxWmmaF16(pa, vb0, o_acc[2]);
          o_acc[3] = IdxWmmaF16(pa, vb1, o_acc[3]);
        }
      }
    }
    if (k0 + kBK < n_keys) __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int h = 2 * r + half;
    const float lv = sh_l[h];
    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    const int cols[4] = {wave * 32 + l16, wave * 32 + 16 + l16,
                         128 + wave * 32 + l16, 128 + wave * 32 + 16 + l16};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      out[(static_cast<std::size_t>(t) * kHQ + h) * kHD + cols[u]] =
          o_acc[u][r] * inv_l;
    }
  }
}

// Split-KV FP32 Sparse/Dense MQA for decode & verify (n_tokens <= 8, HQ=16, HD=256).
// 1 block = (chunk c, token t); 256 threads = 16 Q heads x 16 lanes sharing 4 K/V vectors in LDS.
__launch_bounds__(256) __global__
    void MqaAttentionSplitKVKernel(const float* __restrict__ q,
                                   const __half* __restrict__ k_cache,
                                   const __half* __restrict__ v_cache,
                                   const std::int32_t* __restrict__ topk_indices,
                                   int pos0, int n_tokens, int top_k,
                                   int chunk_size, float scale,
                                   float* __restrict__ scratch) {
  constexpr int kHQ = 16;
  constexpr int kHD = 256;
  constexpr int kSub = 16;
  constexpr int kVecs = 4;
  constexpr int kTileK = 4;
  __shared__ float4 sh_k[kTileK][kHD / 4];
  __shared__ float4 sh_v[kTileK][kHD / 4];
  __shared__ int sh_pos[kTileK];

  const int c = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (t >= n_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int h = tid >> 4;
  const int sub = tid & 15;
  const int lb = tid >> 6;
  const int ld4 = tid & 63;

  const int valid_kv = pos0 + t + 1;
  const bool sparse = (topk_indices != nullptr);
  const int n_keys = sparse ? top_k : valid_kv;
  const int k0 = c * chunk_size;
  const int k1 = min(k0 + chunk_size, n_keys);

  const std::size_t slot_stride = static_cast<std::size_t>(kHQ) * (kHD + 2);
  float* out_slot =
      scratch +
      (static_cast<std::size_t>(t) * MqaSplitScratch::kMaxChunks + c) *
          slot_stride +
      static_cast<std::size_t>(h) * (kHD + 2);
  if (k0 >= k1) {
    if (sub == 0) {
      out_slot[kHD] = -FLT_MAX;
      out_slot[kHD + 1] = 0.0f;
    }
    return;
  }

  const auto* qh4 = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(t) * kHQ + h) * kHD);
  float4 qreg[kVecs];
  float4 oreg[kVecs];
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const float4 qv = qh4[j * kSub + sub];
    qreg[j] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
    oreg[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  float m = -FLT_MAX;
  float l = 0.0f;
  const std::int32_t* idx_row =
      sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

  for (int ki0 = k0; ki0 < k1; ki0 += kTileK) {
    const int cnt = min(kTileK, k1 - ki0);
    if (lb < cnt) {
      int p = sparse ? idx_row[ki0 + lb] : (ki0 + lb);
      if (p < 0 || p >= valid_kv) p = -1;
      if (ld4 == 0) sh_pos[lb] = p;
      if (p >= 0) {
        const std::size_t off = static_cast<std::size_t>(p) * kHD + ld4 * 4;
        const uint2 k2 = *reinterpret_cast<const uint2*>(k_cache + off);
        const uint2 v2 = *reinterpret_cast<const uint2*>(v_cache + off);
        __half2 kh0, kh1, vh0, vh1;
        std::memcpy(&kh0, &k2.x, 4);
        std::memcpy(&kh1, &k2.y, 4);
        std::memcpy(&vh0, &v2.x, 4);
        std::memcpy(&vh1, &v2.y, 4);
        const float2 kf0 = __half22float2(kh0);
        const float2 kf1 = __half22float2(kh1);
        const float2 vf0 = __half22float2(vh0);
        const float2 vf1 = __half22float2(vh1);
        sh_k[lb][ld4] = make_float4(kf0.x, kf0.y, kf1.x, kf1.y);
        sh_v[lb][ld4] = make_float4(vf0.x, vf0.y, vf1.x, vf1.y);
      }
    }
    __syncthreads();

    for (int b = 0; b < cnt; ++b) {
      if (sh_pos[b] < 0) continue;
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < kVecs; ++j) {
        const float4 kv = sh_k[b][j * kSub + sub];
        dot = fmaf(qreg[j].x, kv.x, dot);
        dot = fmaf(qreg[j].y, kv.y, dot);
        dot = fmaf(qreg[j].z, kv.z, dot);
        dot = fmaf(qreg[j].w, kv.w, dot);
      }
      dot += __shfl_xor(dot, 1, 32);
      dot += __shfl_xor(dot, 2, 32);
      dot += __shfl_xor(dot, 4, 32);
      dot += __shfl_xor(dot, 8, 32);

      const float nm = fmaxf(m, dot);
      const float alpha = (m == -FLT_MAX) ? 0.0f : __expf(m - nm);
      const float p = __expf(dot - nm);
      l = fmaf(l, alpha, p);
#pragma unroll
      for (int j = 0; j < kVecs; ++j) {
        const float4 vv = sh_v[b][j * kSub + sub];
        oreg[j].x = fmaf(p, vv.x, oreg[j].x * alpha);
        oreg[j].y = fmaf(p, vv.y, oreg[j].y * alpha);
        oreg[j].z = fmaf(p, vv.z, oreg[j].z * alpha);
        oreg[j].w = fmaf(p, vv.w, oreg[j].w * alpha);
      }
      m = nm;
    }
    if (ki0 + kTileK < k1) __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int d0 = (j * kSub + sub) * 4;
    out_slot[d0 + 0] = oreg[j].x;
    out_slot[d0 + 1] = oreg[j].y;
    out_slot[d0 + 2] = oreg[j].z;
    out_slot[d0 + 3] = oreg[j].w;
  }
  if (sub == 0) {
    out_slot[kHD] = m;
    out_slot[kHD + 1] = l;
  }
}

__launch_bounds__(256) __global__
    void MqaAttentionSplitMergeKernel(const float* __restrict__ scratch,
                                      int n_chunks, float* __restrict__ out) {
  constexpr int kHQ = 16;
  constexpr int kHD = 256;
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(threadIdx.x);
  const std::size_t slot_stride = static_cast<std::size_t>(kHQ) * (kHD + 2);
  const float* base =
      scratch +
      static_cast<std::size_t>(t) * MqaSplitScratch::kMaxChunks * slot_stride +
      static_cast<std::size_t>(h) * (kHD + 2);

  float m = -FLT_MAX;
  for (int c = 0; c < n_chunks; ++c) {
    const float mc = base[static_cast<std::size_t>(c) * slot_stride + kHD];
    if (mc > m) m = mc;
  }
  float l = 0.0f;
  float acc = 0.0f;
  for (int c = 0; c < n_chunks; ++c) {
    const float* sl = base + static_cast<std::size_t>(c) * slot_stride;
    const float mc = sl[kHD];
    const float lc = sl[kHD + 1];
    if (lc > 0.0f) {
      const float w = expf(mc - m);
      l = fmaf(lc, w, l);
      acc = fmaf(sl[d], w, acc);
    }
  }
  out[(static_cast<std::size_t>(t) * kHQ + h) * kHD + d] =
      (l > 0.0f) ? (acc / l) : 0.0f;
}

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

// ---------------- Native Mistral 5 FP8 (E4M3 + UE8M0) KV & Indexer-K Cache ----------------

constexpr float kFp8E4m3Max = 448.0f;
constexpr float kFp8IdxAmaxFloor = 1e-10f;

__device__ __forceinline__ float Wave32Max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor(v, off, 32));
  }
  return v;
}

__device__ __forceinline__ void Ue8m0FromAmax(float amax, float amax_floor,
                                              float* scale_out,
                                              float* qscale_out) {
  const float a = fmaxf(amax, amax_floor);
  const float raw = a * (1.0f / kFp8E4m3Max);
  const std::uint32_t sbits = (__float_as_uint(raw) + 0x007FFFFFu) & 0x7F800000u;
  const float sc = __uint_as_float(sbits);
  *scale_out = sc;
  *qscale_out = (sc == 0.0f) ? 0.0f : (1.0f / sc);
}

__device__ __forceinline__ std::uint8_t F32ToE4m3Byte(float x) {
  const float clamped = fminf(fmaxf(x, -kFp8E4m3Max), kFp8E4m3Max);
  const std::uint32_t u = __float_as_uint(clamped);
  const std::uint32_t sign = (u >> 24) & 0x80u;
  const std::uint32_t mag = u & 0x7FFFFFFFu;
  if (mag < 0x3C800000u) {
    return static_cast<std::uint8_t>(
        sign | static_cast<std::uint32_t>(rintf(__uint_as_float(mag) * 512.0f)));
  }
  const std::uint32_t rounded =
      (mag + 0x7FFFFu + ((mag >> 20) & 1u)) & 0xFFF00000u;
  return static_cast<std::uint8_t>(
      sign | ((rounded - (120u << 23)) >> 20));
}

__device__ __forceinline__ float E4m3ToF32(std::uint32_t c) {
  const std::uint32_t mag = c & 0x7Fu;
  const std::uint32_t sign = (c & 0x80u) << 24;
  const std::uint32_t normal = (mag << 20) + (120u << 23);
  const std::uint32_t sub =
      __float_as_uint(static_cast<float>(mag) * 0.001953125f);
  return __uint_as_float(sign | ((mag >> 3) ? normal : sub));
}

__device__ __forceinline__ _Float16 E4m3ToF16(std::uint32_t c) {
  static constexpr std::uint16_t kSub[8] = {
      0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u};
  const std::uint32_t mag = c & 0x7Fu;
  const std::uint16_t bits = static_cast<std::uint16_t>(
      ((c & 0x80u) << 8) | (mag >= 8u ? ((mag << 7) + 0x2000u) : kSub[mag]));
  _Float16 h;
  std::memcpy(&h, &bits, 2);
  return h;
}

__device__ __forceinline__ std::uint32_t Fp8KvScaleS2(float sc) {
#if !defined(__HIP_DEVICE_COMPILE__)
  (void)sc;
  return 0xFFFFFFFFu;
#else
  const std::uint32_t bits = __float_as_uint(sc);
  const std::uint32_t e = (bits >> 23) & 0xFFu;
  if (__builtin_expect((bits & 0x807FFFFFu) != 0u || e == 94u || e > 134u, 0)) {
    return 0xFFFFFFFFu;
  }
  const std::uint32_t h16 =
      (e >= 105u) ? ((e - 104u) << 10)
                  : ((e >= 95u) ? (1u << (e - 95u)) : 0u);
  return h16 | (h16 << 16);
#endif
}

__device__ __forceinline__ uint2 DecodeFp8x4F16Fast(std::uint32_t b4,
                                                    std::uint32_t s2_bits) {
#if defined(__HIP_DEVICE_COMPILE__)
  const std::uint32_t u0 = DevicePerm(0u, b4, 0x0C010C00u);
  const std::uint32_t u1 = DevicePerm(0u, b4, 0x0C030C02u);
  const std::uint32_t h0_bits =
      ((u0 << 8) & 0x80008000u) | ((u0 << 7) & 0x3F803F80u);
  const std::uint32_t h1_bits =
      ((u1 << 8) & 0x80008000u) | ((u1 << 7) & 0x3F803F80u);
  __half2 h0, h1, s2;
  std::memcpy(&h0, &h0_bits, 4);
  std::memcpy(&h1, &h1_bits, 4);
  std::memcpy(&s2, &s2_bits, 4);
  h0 = __hmul2(h0, s2);
  h1 = __hmul2(h1, s2);
  uint2 r;
  std::memcpy(&r.x, &h0, 4);
  std::memcpy(&r.y, &h1, 4);
  return r;
#else
  (void)b4;
  (void)s2_bits;
  return make_uint2(0u, 0u);
#endif
}

__device__ __forceinline__ uint2 DecodeFp8x4F16Slow(std::uint32_t b4,
                                                    float sc) {
  const _Float16 h[4] = {
      static_cast<_Float16>(E4m3ToF32(b4 & 0xFFu) * sc),
      static_cast<_Float16>(E4m3ToF32((b4 >> 8) & 0xFFu) * sc),
      static_cast<_Float16>(E4m3ToF32((b4 >> 16) & 0xFFu) * sc),
      static_cast<_Float16>(E4m3ToF32(b4 >> 24) * sc)};
  uint2 r;
  std::memcpy(&r, h, 8);
  return r;
}

__launch_bounds__(128, 4) __global__
    void KvCacheAppendFp8Kernel(const float* __restrict__ k_in,
                                const float* __restrict__ v_in,
                                std::uint8_t* __restrict__ kv_cache,
                                int pos0, int n_tokens) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_wm[4];

  std::uint8_t* row =
      kv_cache + static_cast<std::size_t>(pos0 + t) * kFp8KvRowBytes;
  float* scales = reinterpret_cast<float*>(row + 512u);
  const float* srcs[2] = {k_in + static_cast<std::size_t>(t) * 256u,
                          v_in + static_cast<std::size_t>(t) * 256u};
  for (int part = 0; part < 2; ++part) {
    for (int g = 0; g < 2; ++g) {
      const float val = srcs[part][g * 128 + tid];
      const float wm = Wave32Max(fabsf(val));
      if (lane == 0) s_wm[wave] = wm;
      __syncthreads();
      const float amax =
          fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
      float sc = 0.0f;
      float qsc = 0.0f;
      Ue8m0FromAmax(amax, 0.0f, &sc, &qsc);
      row[part * 256 + g * 128 + tid] = F32ToE4m3Byte(val * qsc);
      if (tid == 0) scales[part * 2 + g] = sc;
      __syncthreads();
    }
  }
}

__launch_bounds__(128, 4) __global__
    void IdxCacheAppendFp8Kernel(const float* __restrict__ k_idx,
                                 std::uint8_t* __restrict__ idx_k_cache,
                                 int pos0, int n_tokens) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  __shared__ float s_wm[4];

  const float val = k_idx[static_cast<std::size_t>(t) * 128u + tid];
  const float wm = Wave32Max(fabsf(val));
  if (lane == 0) s_wm[wave] = wm;
  __syncthreads();
  const float amax = fmaxf(fmaxf(s_wm[0], s_wm[1]), fmaxf(s_wm[2], s_wm[3]));
  float sc = 0.0f;
  float qsc = 0.0f;
  Ue8m0FromAmax(amax, kFp8IdxAmaxFloor, &sc, &qsc);
  std::uint8_t* row =
      idx_k_cache + static_cast<std::size_t>(pos0 + t) * kFp8IdxRowBytes;
  row[tid] = F32ToE4m3Byte(val * qsc);
  if (tid == 0) *reinterpret_cast<float*>(row + 128u) = sc;
}

__launch_bounds__(256, 2) __global__
    void IndexerScoreFp8Kernel(const float* __restrict__ q_idx,
                               const float* __restrict__ w_idx,
                               const std::uint8_t* __restrict__ idx_k_cache,
                               float* __restrict__ scores, int pos0,
                               int n_tokens, int idx_heads, int idx_dim,
                               int max_kv_len) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= n_tokens) return;
  const int valid_kv = pos0 + t + 1;
  const int wave = threadIdx.x >> 5;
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
  const std::uint8_t* row =
      idx_k_cache + static_cast<std::size_t>(j) * kFp8IdxRowBytes;
  const float ks = *reinterpret_cast<const float*>(row + 128u);
  std::uint32_t k4 = 0u;
  std::memcpy(&k4, row + lane * 4, 4);
  const float kv0 = E4m3ToF32(k4 & 0xFFu);
  const float kv1 = E4m3ToF32((k4 >> 8) & 0xFFu);
  const float kv2 = E4m3ToF32((k4 >> 16) & 0xFFu);
  const float kv3 = E4m3ToF32(k4 >> 24);

  const float* qt =
      q_idx + static_cast<std::size_t>(t) * idx_heads * idx_dim;
  const float* wt = w_idx + static_cast<std::size_t>(t) * idx_heads;

  float total = 0.0f;
  for (int h = 0; h < idx_heads; ++h) {
    const float4 qv = *reinterpret_cast<const float4*>(qt + h * idx_dim + lane * 4);
    float dot = fmaf(qv.x, kv0, fmaf(qv.y, kv1, fmaf(qv.z, kv2, qv.w * kv3)));
    dot = Wave32Sum(dot);
    total = fmaf(fmaxf(dot, 0.0f), wt[h] * scale, total);
  }
  if (lane == 0) {
    scores[static_cast<std::size_t>(t) * max_kv_len + j] = total * ks;
  }
}

template <int Queries>
__launch_bounds__(256, 2) __global__
    void IndexerScoreFp8DecKernel(const float* __restrict__ q,
                                  const float* __restrict__ weights,
                                  const std::uint8_t* __restrict__ keys_fp8,
                                  float* __restrict__ scores, int pos0, int n,
                                  int stride) {
  const int start = static_cast<int>(blockIdx.y) * Queries;
  const int nt = min(Queries, n - start);
  if (nt <= 0) return;

  const int wave = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int n_tiles = (stride + 7) >> 3;
  const int per = (n_tiles + static_cast<int>(gridDim.x) - 1) /
                  static_cast<int>(gridDim.x);
  const int t_lo = static_cast<int>(blockIdx.x) * per;
  if (t_lo >= n_tiles) return;
  const int t_hi = min(t_lo + per, n_tiles);

  const float scale = rsqrtf(512.0f);
  float4 qreg[4];
  float wreg[4];
  __shared__ float sh_q[Queries][4][128];
  __shared__ float sh_w[Queries][4];

  if constexpr (Queries == 1) {
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      qreg[h] = *reinterpret_cast<const float4*>(
          q + (static_cast<std::size_t>(start) * 4 + h) * 128 + lane * 4);
      wreg[h] = weights[static_cast<std::size_t>(start) * 4 + h] * scale;
    }
  } else {
    for (int i = static_cast<int>(threadIdx.x); i < nt * 4 * 32; i += 256) {
      const int u = i >> 7;
      const int h = (i >> 5) & 3;
      const int l = i & 31;
      const float4 qv = *reinterpret_cast<const float4*>(
          q + (static_cast<std::size_t>(start + u) * 4 + h) * 128 + l * 4);
      *reinterpret_cast<float4*>(&sh_q[u][h][l * 4]) = qv;
    }
    if (static_cast<int>(threadIdx.x) < nt * 4) {
      const int u = static_cast<int>(threadIdx.x) >> 2;
      const int h = static_cast<int>(threadIdx.x) & 3;
      sh_w[u][h] =
          weights[static_cast<std::size_t>(start + u) * 4 + h] * scale;
    }
    __syncthreads();
  }

  for (int tile = t_lo; tile < t_hi; ++tile) {
    const int j = tile * 8 + wave;
    if (j >= stride) break;
    if (j >= pos0 + start + nt) {
      if (lane == 0) {
#pragma unroll
        for (int u = 0; u < Queries; ++u) {
          if (u < nt) {
            scores[static_cast<std::size_t>(start + u) * stride + j] = -FLT_MAX;
          }
        }
      }
      continue;
    }

    const std::uint8_t* row =
        keys_fp8 + static_cast<std::size_t>(j) * kFp8IdxRowBytes;
    const float ks = *reinterpret_cast<const float*>(row + 128u);
    std::uint32_t k4 = 0u;
    std::memcpy(&k4, row + lane * 4, 4);
    const float kv0 = E4m3ToF32(k4 & 0xFFu);
    const float kv1 = E4m3ToF32((k4 >> 8) & 0xFFu);
    const float kv2 = E4m3ToF32((k4 >> 16) & 0xFFu);
    const float kv3 = E4m3ToF32(k4 >> 24);

#pragma unroll
    for (int u = 0; u < Queries; ++u) {
      if (u >= nt) break;
      const int t = start + u;
      if (j > pos0 + t) {
        if (lane == 0) {
          scores[static_cast<std::size_t>(t) * stride + j] = -FLT_MAX;
        }
        continue;
      }
      float total = 0.0f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float4 qv;
        float wh;
        if constexpr (Queries == 1) {
          qv = qreg[h];
          wh = wreg[h];
        } else {
          qv = *reinterpret_cast<const float4*>(&sh_q[u][h][lane * 4]);
          wh = sh_w[u][h];
        }
        float dot =
            fmaf(qv.x, kv0, fmaf(qv.y, kv1, fmaf(qv.z, kv2, qv.w * kv3)));
        dot = Wave32Sum(dot);
        total = fmaf(fmaxf(dot, 0.0f), wh, total);
      }
      if (lane == 0) {
        scores[static_cast<std::size_t>(t) * stride + j] = total * ks;
      }
    }
  }
}

__launch_bounds__(128, 3) __global__
    void IndexerScoreWmmaFp8Kernel(const float* __restrict__ q,
                                   const float* __restrict__ weights,
                                   const std::uint8_t* __restrict__ keys_fp8,
                                   float* __restrict__ scores, int pos0, int n,
                                   int stride) {
  const int k_base = static_cast<int>(blockIdx.x) * 32;
  const int q_base = static_cast<int>(blockIdx.y) * 32;
  if (k_base >= stride || q_base >= n) return;

  const int q_cnt = min(32, n - q_base);
  const int k_max_valid = min(pos0 + q_base + q_cnt, stride);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int wm = wave >> 1;
  const int wn = wave & 1;
  const int l16 = lane & 15;
  const int half = lane >> 4;

  // ~17.5 KiB LDS total -> 3 WGs/CU on gfx1151.
  __shared__ alignas(16) _Float16 sK[32][136];
  __shared__ alignas(16) _Float16 sQ[32][136];
  __shared__ float sKs[32];

  // Each wave loads 8 FP8 keys (unscaled E4M3 -> _Float16) + 1 scale per key.
  for (int k = wave; k < 32; k += 4) {
    const int gk = k_base + k;
    _Float16 h4[4];
    if (gk < k_max_valid) {
      const std::uint8_t* row =
          keys_fp8 + static_cast<std::size_t>(gk) * kFp8IdxRowBytes;
      std::uint32_t k4 = 0u;
      std::memcpy(&k4, row + lane * 4, 4);
      h4[0] = E4m3ToF16(k4 & 0xFFu);
      h4[1] = E4m3ToF16((k4 >> 8) & 0xFFu);
      h4[2] = E4m3ToF16((k4 >> 16) & 0xFFu);
      h4[3] = E4m3ToF16(k4 >> 24);
      if (lane == 0) sKs[k] = *reinterpret_cast<const float*>(row + 128u);
    } else {
      h4[0] = static_cast<_Float16>(0.0f);
      h4[1] = static_cast<_Float16>(0.0f);
      h4[2] = static_cast<_Float16>(0.0f);
      h4[3] = static_cast<_Float16>(0.0f);
      if (lane == 0) sKs[k] = 0.0f;
    }
    uint2 packed;
    std::memcpy(&packed, h4, 8);
    *reinterpret_cast<uint2*>(&sK[k][lane * 4]) = packed;
  }

  const float scale = rsqrtf(512.0f);
  IdxFloatx8 total = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int h = 0; h < 4; ++h) {
    for (int idx = tid; idx < 32 * 32; idx += 128) {
      const int u = idx >> 5;
      const int c4 = (idx & 31) << 2;
      _Float16* dst = &sQ[u][c4];
      if (u < q_cnt) {
        const float4 qv = *reinterpret_cast<const float4*>(
            q + (static_cast<std::size_t>(q_base + u) * 4 + h) * 128 + c4);
        dst[0] = static_cast<_Float16>(qv.x);
        dst[1] = static_cast<_Float16>(qv.y);
        dst[2] = static_cast<_Float16>(qv.z);
        dst[3] = static_cast<_Float16>(qv.w);
      } else {
        dst[0] = static_cast<_Float16>(0.f);
        dst[1] = static_cast<_Float16>(0.f);
        dst[2] = static_cast<_Float16>(0.f);
        dst[3] = static_cast<_Float16>(0.f);
      }
    }
    __syncthreads();

    IdxFloatx8 dot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const _Float16* q_row = &sQ[wm * 16 + l16][0];
    const _Float16* k_row = &sK[wn * 16 + l16][0];
#pragma unroll 1
    for (int k0 = 0; k0 < 128; k0 += 16) {
      const IdxF16x16 a = LoadF16x16(q_row + k0);
      const IdxF16x16 b = LoadF16x16(k_row + k0);
      dot = IdxWmmaF16(a, b, dot);
    }

#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int u = wm * 16 + 2 * r + half;
      if (u < q_cnt) {
        const float w = weights[(q_base + u) * 4 + h] * scale;
        total[r] = fmaf(fmaxf(dot[r], 0.f), w, total[r]);
      }
    }
    __syncthreads();
  }

  const int gk = k_base + wn * 16 + l16;
  if (gk < stride) {
    const float ks = sKs[wn * 16 + l16];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int u = wm * 16 + 2 * r + half;
      if (u < q_cnt) {
        const int t = q_base + u;
        scores[static_cast<std::size_t>(t) * stride + gk] =
            (gk <= pos0 + t) ? (total[r] * ks) : -FLT_MAX;
      }
    }
  }
}

__launch_bounds__(128, 2) __global__
    void MqaAttentionWmmaFp8Kernel(const float* __restrict__ q,
                                   const std::uint8_t* __restrict__ kv_cache,
                                   const std::int32_t* __restrict__ topk_indices,
                                   float* __restrict__ out, int pos0,
                                   int n_tokens, int top_k, float scale) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= n_tokens) return;
  constexpr int kHQ = 16;
  constexpr int kHD = 256;
  constexpr int kBK = 64;
  constexpr int kQRow = 264;
  constexpr int kKRow = 136;
  constexpr int kVTRow = 72;
  constexpr int kPRow = 72;

  __shared__ alignas(16) _Float16 sh_q[kHQ * kQRow];
  __shared__ alignas(16) union {
    _Float16 k[kBK * kKRow];
    _Float16 vt[128 * kVTRow];
    float s[kHQ * kBK];
  } sh_kv;
  __shared__ alignas(16) _Float16 sh_p[kHQ * kPRow];
  __shared__ float sh_m[kHQ];
  __shared__ float sh_l[kHQ];
  __shared__ float sh_alpha[kHQ];
  __shared__ int sh_pos[kBK];
  __shared__ float sh_sc[4][kBK];
  __shared__ std::uint32_t sh_s2[4][kBK];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int k_loc = lane >> 3;
  const int d16 = lane & 7;

  const auto* q4 = reinterpret_cast<const float4*>(
      q + static_cast<std::size_t>(t) * kHQ * kHD);
  for (int i = tid; i < kHQ * (kHD / 4); i += 128) {
    const int h = i >> 6;
    const int d4 = i & 63;
    const float4 v = q4[i];
    _Float16 h4[4] = {static_cast<_Float16>(v.x * scale),
                      static_cast<_Float16>(v.y * scale),
                      static_cast<_Float16>(v.z * scale),
                      static_cast<_Float16>(v.w * scale)};
    uint2 packed;
    std::memcpy(&packed, h4, 8);
    *reinterpret_cast<uint2*>(sh_q + h * kQRow + d4 * 4) = packed;
  }
  if (tid < kHQ) {
    sh_m[tid] = -FLT_MAX;
    sh_l[tid] = 0.0f;
  }

  const int valid_kv = pos0 + t + 1;
  const bool sparse = (topk_indices != nullptr);
  const int n_keys = sparse ? top_k : valid_kv;
  const std::int32_t* idx_row =
      sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

  IdxFloatx8 o_acc[4] = {};

  for (int k0 = 0; k0 < n_keys; k0 += kBK) {
    const int cnt = min(kBK, n_keys - k0);
    if (tid < kBK) {
      int p = -1;
      if (tid < cnt) {
        p = sparse ? idx_row[k0 + tid] : (k0 + tid);
        if (p < 0 || p >= valid_kv) p = -1;
      }
      sh_pos[tid] = p;
      if (p >= 0) {
        const float4 sc = *reinterpret_cast<const float4*>(
            kv_cache + static_cast<std::size_t>(p) * kFp8KvRowBytes + 512u);
        sh_sc[0][tid] = sc.x;
        sh_sc[1][tid] = sc.y;
        sh_sc[2][tid] = sc.z;
        sh_sc[3][tid] = sc.w;
        sh_s2[0][tid] = Fp8KvScaleS2(sc.x);
        sh_s2[1][tid] = Fp8KvScaleS2(sc.y);
        sh_s2[2][tid] = Fp8KvScaleS2(sc.z);
        sh_s2[3][tid] = Fp8KvScaleS2(sc.w);
      }
    }
    __syncthreads();

    // 1. S[16, 64] = Q[16, 256] @ K[64, 256]^T in two 128-dim halves.
    IdxFloatx8 s_acc = {};
    for (int kh = 0; kh < 2; ++kh) {
      if (kh > 0) __syncthreads();
#pragma unroll 1
      for (int kb = 0; kb < kBK; kb += 16) {
        const int ki = kb + wave * 4 + k_loc;
        const int p = sh_pos[ki];
        uint4 lo8 = make_uint4(0u, 0u, 0u, 0u);
        uint4 hi8 = make_uint4(0u, 0u, 0u, 0u);
        if (p >= 0) {
          const uint4 k16 = *reinterpret_cast<const uint4*>(
              kv_cache + static_cast<std::size_t>(p) * kFp8KvRowBytes +
              kh * 128 + d16 * 16);
          const std::uint32_t s2 = sh_s2[kh][ki];
          if (__builtin_expect(s2 != 0xFFFFFFFFu, 1)) {
            const uint2 a0 = DecodeFp8x4F16Fast(k16.x, s2);
            const uint2 a1 = DecodeFp8x4F16Fast(k16.y, s2);
            const uint2 a2 = DecodeFp8x4F16Fast(k16.z, s2);
            const uint2 a3 = DecodeFp8x4F16Fast(k16.w, s2);
            lo8 = make_uint4(a0.x, a0.y, a1.x, a1.y);
            hi8 = make_uint4(a2.x, a2.y, a3.x, a3.y);
          } else {
            const float sk = sh_sc[kh][ki];
            const uint2 a0 = DecodeFp8x4F16Slow(k16.x, sk);
            const uint2 a1 = DecodeFp8x4F16Slow(k16.y, sk);
            const uint2 a2 = DecodeFp8x4F16Slow(k16.z, sk);
            const uint2 a3 = DecodeFp8x4F16Slow(k16.w, sk);
            lo8 = make_uint4(a0.x, a0.y, a1.x, a1.y);
            hi8 = make_uint4(a2.x, a2.y, a3.x, a3.y);
          }
        }
        _Float16* dst = sh_kv.k + ki * kKRow + d16 * 16;
        *reinterpret_cast<uint4*>(dst) = lo8;
        *reinterpret_cast<uint4*>(dst + 8) = hi8;
      }
      __syncthreads();

#pragma unroll 1
      for (int kc = 0; kc < 8; ++kc) {
        const IdxF16x16 qa =
            LoadF16x16(sh_q + l16 * kQRow + kh * 128 + kc * 16);
        const IdxF16x16 kb_frag =
            LoadF16x16(sh_kv.k + (wave * 16 + l16) * kKRow + kc * 16);
        s_acc = IdxWmmaF16(qa, kb_frag, s_acc);
      }
    }
    __syncthreads();

    // 2. Write S tile to sh_kv.s and run exact FP32 online softmax (8 lanes/head).
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const int hr = 2 * r + half;
      const int kc = wave * 16 + l16;
      sh_kv.s[hr * kBK + kc] = s_acc[r];
    }
    __syncthreads();

    {
      const int h = tid >> 3;
      const int l8 = tid & 7;
      const int c0 = l8 * 8;
      float sv[8];
      float tm = -FLT_MAX;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float v =
            (sh_pos[c0 + j] >= 0) ? sh_kv.s[h * kBK + c0 + j] : -FLT_MAX;
        sv[j] = v;
        tm = fmaxf(tm, v);
      }
      tm = fmaxf(tm, __shfl_xor(tm, 1, 32));
      tm = fmaxf(tm, __shfl_xor(tm, 2, 32));
      tm = fmaxf(tm, __shfl_xor(tm, 4, 32));

      const float m_old = sh_m[h];
      const float m_new = fmaxf(m_old, tm);
      const bool has_any = (m_new > -FLT_MAX * 0.5f);
      const float alpha = (has_any && m_old > -FLT_MAX * 0.5f)
                              ? expf(m_old - m_new)
                              : 0.0f;
      float tl = 0.0f;
      _Float16 ph[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float p =
            (has_any && sh_pos[c0 + j] >= 0) ? expf(sv[j] - m_new) : 0.0f;
        tl += p;
        ph[j] = static_cast<_Float16>(p);
      }
      uint4 p_packed;
      std::memcpy(&p_packed, ph, 16);
      *reinterpret_cast<uint4*>(sh_p + h * kPRow + c0) = p_packed;
      tl += __shfl_xor(tl, 1, 32);
      tl += __shfl_xor(tl, 2, 32);
      tl += __shfl_xor(tl, 4, 32);
      if (l8 == 0) {
        sh_m[h] = m_new;
        sh_l[h] = fmaf(sh_l[h], alpha, tl);
        sh_alpha[h] = alpha;
      }
    }
    __syncthreads();

    if (k0 > 0) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float a = sh_alpha[2 * r + half];
        o_acc[0][r] *= a;
        o_acc[1][r] *= a;
        o_acc[2][r] *= a;
        o_acc[3][r] *= a;
      }
    }

    // 3. O[16, 256] += P[16, 64] @ V[64, 256] in two 128-dim halves with
    //    in-register 2-key transpose + rotated ds_store_b32.
    const int k_odd = k_loc & 1;
    for (int vh = 0; vh < 2; ++vh) {
      if (vh > 0) __syncthreads();
#pragma unroll 1
      for (int kb = 0; kb < kBK; kb += 16) {
        const int ki = kb + wave * 4 + k_loc;
        const int ki_even = ki & ~1;
        const int p = sh_pos[ki];
        std::uint32_t w[8] = {};
        if (p >= 0) {
          const uint4 v16 = *reinterpret_cast<const uint4*>(
              kv_cache + static_cast<std::size_t>(p) * kFp8KvRowBytes + 256 +
              vh * 128 + d16 * 16);
          const std::uint32_t s2 = sh_s2[2 + vh][ki];
          if (__builtin_expect(s2 != 0xFFFFFFFFu, 1)) {
            const uint2 a0 = DecodeFp8x4F16Fast(v16.x, s2);
            const uint2 a1 = DecodeFp8x4F16Fast(v16.y, s2);
            const uint2 a2 = DecodeFp8x4F16Fast(v16.z, s2);
            const uint2 a3 = DecodeFp8x4F16Fast(v16.w, s2);
            w[0] = a0.x;
            w[1] = a0.y;
            w[2] = a1.x;
            w[3] = a1.y;
            w[4] = a2.x;
            w[5] = a2.y;
            w[6] = a3.x;
            w[7] = a3.y;
          } else {
            const float sv = sh_sc[2 + vh][ki];
            const uint2 a0 = DecodeFp8x4F16Slow(v16.x, sv);
            const uint2 a1 = DecodeFp8x4F16Slow(v16.y, sv);
            const uint2 a2 = DecodeFp8x4F16Slow(v16.z, sv);
            const uint2 a3 = DecodeFp8x4F16Slow(v16.w, sv);
            w[0] = a0.x;
            w[1] = a0.y;
            w[2] = a1.x;
            w[3] = a1.y;
            w[4] = a2.x;
            w[5] = a2.y;
            w[6] = a3.x;
            w[7] = a3.y;
          }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int jr = (j + d16) & 7;
          const std::uint32_t mine = w[jr];
          const std::uint32_t other = static_cast<std::uint32_t>(
              __shfl_xor(static_cast<int>(mine), 8, 32));
          const std::uint32_t packed =
              k_odd ? DevicePerm(mine, other, 0x07060302u)
                    : DevicePerm(other, mine, 0x05040100u);
          *reinterpret_cast<std::uint32_t*>(
              sh_kv.vt + (d16 * 16 + jr * 2 + k_odd) * kVTRow + ki_even) =
              packed;
        }
      }
      __syncthreads();

#pragma unroll 1
      for (int kt = 0; kt < 4; ++kt) {
        const IdxF16x16 pa = LoadF16x16(sh_p + l16 * kPRow + kt * 16);
        const IdxF16x16 vb0 =
            LoadF16x16(sh_kv.vt + (wave * 32 + l16) * kVTRow + kt * 16);
        const IdxF16x16 vb1 =
            LoadF16x16(sh_kv.vt + (wave * 32 + 16 + l16) * kVTRow + kt * 16);
        if (vh == 0) {
          o_acc[0] = IdxWmmaF16(pa, vb0, o_acc[0]);
          o_acc[1] = IdxWmmaF16(pa, vb1, o_acc[1]);
        } else {
          o_acc[2] = IdxWmmaF16(pa, vb0, o_acc[2]);
          o_acc[3] = IdxWmmaF16(pa, vb1, o_acc[3]);
        }
      }
    }
    if (k0 + kBK < n_keys) __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int h = 2 * r + half;
    const float lv = sh_l[h];
    const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    const int cols[4] = {wave * 32 + l16, wave * 32 + 16 + l16,
                         128 + wave * 32 + l16, 128 + wave * 32 + 16 + l16};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      out[(static_cast<std::size_t>(t) * kHQ + h) * kHD + cols[u]] =
          o_acc[u][r] * inv_l;
    }
  }
}

__launch_bounds__(256) __global__
    void MqaAttentionSplitKVFp8Kernel(
        const float* __restrict__ q,
        const std::uint8_t* __restrict__ kv_cache,
        const std::int32_t* __restrict__ topk_indices, int pos0, int n_tokens,
        int top_k, int chunk_size, float scale, float* __restrict__ scratch) {
  constexpr int kHQ = 16;
  constexpr int kHD = 256;
  constexpr int kSub = 16;
  constexpr int kVecs = 4;
  constexpr int kTileK = 4;
  __shared__ float4 sh_k[kTileK][kHD / 4];
  __shared__ float4 sh_v[kTileK][kHD / 4];
  __shared__ int sh_pos[kTileK];

  const int c = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (t >= n_tokens) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int h = tid >> 4;
  const int sub = tid & 15;
  const int lb = tid >> 6;
  const int ld4 = tid & 63;

  const int valid_kv = pos0 + t + 1;
  const bool sparse = (topk_indices != nullptr);
  const int n_keys = sparse ? top_k : valid_kv;
  const int k0 = c * chunk_size;
  const int k1 = min(k0 + chunk_size, n_keys);

  const std::size_t slot_stride = static_cast<std::size_t>(kHQ) * (kHD + 2);
  float* out_slot =
      scratch +
      (static_cast<std::size_t>(t) * MqaSplitScratch::kMaxChunks + c) *
          slot_stride +
      static_cast<std::size_t>(h) * (kHD + 2);
  if (k0 >= k1) {
    if (sub == 0) {
      out_slot[kHD] = -FLT_MAX;
      out_slot[kHD + 1] = 0.0f;
    }
    return;
  }

  const auto* qh4 = reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(t) * kHQ + h) * kHD);
  float4 qreg[kVecs];
  float4 oreg[kVecs];
#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const float4 qv = qh4[j * kSub + sub];
    qreg[j] = make_float4(qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale);
    oreg[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }

  float m = -FLT_MAX;
  float l = 0.0f;
  const std::int32_t* idx_row =
      sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

  for (int ki0 = k0; ki0 < k1; ki0 += kTileK) {
    const int cnt = min(kTileK, k1 - ki0);
    if (lb < cnt) {
      int p = sparse ? idx_row[ki0 + lb] : (ki0 + lb);
      if (p < 0 || p >= valid_kv) p = -1;
      if (ld4 == 0) sh_pos[lb] = p;
      if (p >= 0) {
        const std::uint8_t* row =
            kv_cache + static_cast<std::size_t>(p) * kFp8KvRowBytes;
        std::uint32_t k4 = 0u;
        std::uint32_t v4 = 0u;
        std::memcpy(&k4, row + ld4 * 4, 4);
        std::memcpy(&v4, row + 256u + ld4 * 4, 4);
        const float* sc = reinterpret_cast<const float*>(row + 512u);
        const int g = ld4 >> 5;
        const float sk = sc[g];
        const float sv = sc[2 + g];
        sh_k[lb][ld4] = make_float4(E4m3ToF32(k4 & 0xFFu) * sk,
                                    E4m3ToF32((k4 >> 8) & 0xFFu) * sk,
                                    E4m3ToF32((k4 >> 16) & 0xFFu) * sk,
                                    E4m3ToF32(k4 >> 24) * sk);
        sh_v[lb][ld4] = make_float4(E4m3ToF32(v4 & 0xFFu) * sv,
                                    E4m3ToF32((v4 >> 8) & 0xFFu) * sv,
                                    E4m3ToF32((v4 >> 16) & 0xFFu) * sv,
                                    E4m3ToF32(v4 >> 24) * sv);
      }
    }
    __syncthreads();

    for (int b = 0; b < cnt; ++b) {
      if (sh_pos[b] < 0) continue;
      float dot = 0.0f;
#pragma unroll
      for (int j = 0; j < kVecs; ++j) {
        const float4 kv = sh_k[b][j * kSub + sub];
        dot = fmaf(qreg[j].x, kv.x, dot);
        dot = fmaf(qreg[j].y, kv.y, dot);
        dot = fmaf(qreg[j].z, kv.z, dot);
        dot = fmaf(qreg[j].w, kv.w, dot);
      }
      dot += __shfl_xor(dot, 1, 32);
      dot += __shfl_xor(dot, 2, 32);
      dot += __shfl_xor(dot, 4, 32);
      dot += __shfl_xor(dot, 8, 32);

      const float nm = fmaxf(m, dot);
      const float alpha = (m == -FLT_MAX) ? 0.0f : __expf(m - nm);
      const float p = __expf(dot - nm);
      l = fmaf(l, alpha, p);
#pragma unroll
      for (int j = 0; j < kVecs; ++j) {
        const float4 vv = sh_v[b][j * kSub + sub];
        oreg[j].x = fmaf(p, vv.x, oreg[j].x * alpha);
        oreg[j].y = fmaf(p, vv.y, oreg[j].y * alpha);
        oreg[j].z = fmaf(p, vv.z, oreg[j].z * alpha);
        oreg[j].w = fmaf(p, vv.w, oreg[j].w * alpha);
      }
      m = nm;
    }
    if (ki0 + kTileK < k1) __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < kVecs; ++j) {
    const int d0 = (j * kSub + sub) * 4;
    out_slot[d0 + 0] = oreg[j].x;
    out_slot[d0 + 1] = oreg[j].y;
    out_slot[d0 + 2] = oreg[j].z;
    out_slot[d0 + 3] = oreg[j].w;
  }
  if (sub == 0) {
    out_slot[kHD] = m;
    out_slot[kHD + 1] = l;
  }
}

__launch_bounds__(256, 2) __global__
    void MqaAttentionFp8Kernel(const float* __restrict__ q,
                               const std::uint8_t* __restrict__ kv_cache,
                               const std::int32_t* __restrict__ topk_indices,
                               float* __restrict__ out, int pos0, int n_tokens,
                               int n_heads, int top_k, float scale) {
  const int h = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (h >= n_heads || t >= n_tokens) return;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int g = lane >> 4;

  const float* q_ptr =
      q + (static_cast<std::size_t>(t) * n_heads + h) * kMqaDim;

  float q_reg[kMqaElemPerLane];
  float o_reg[kMqaElemPerLane];
#pragma unroll
  for (int m = 0; m < kMqaElemPerLane; ++m) {
    q_reg[m] = q_ptr[lane * 8 + m] * scale;
    o_reg[m] = 0.0f;
  }

  const int valid_kv = pos0 + t + 1;
  const bool sparse = (topk_indices != nullptr);
  const int n_keys = sparse ? top_k : valid_kv;
  const std::int32_t* idx_row =
      sparse ? (topk_indices + static_cast<std::size_t>(t) * top_k) : nullptr;

  float m_max = -FLT_MAX;
  float l_sum = 0.0f;

  for (int idx = wave; idx < n_keys; idx += 8) {
    const int kv_pos = sparse ? idx_row[idx] : idx;
    if (kv_pos < 0 || kv_pos >= valid_kv) continue;

    const std::uint8_t* row =
        kv_cache + static_cast<std::size_t>(kv_pos) * kFp8KvRowBytes;
    const float* sc = reinterpret_cast<const float*>(row + 512u);
    const float sk = sc[g];
    const float sv = sc[2 + g];
    uint2 k8, v8;
    std::memcpy(&k8, row + lane * 8, 8);
    std::memcpy(&v8, row + 256u + lane * 8, 8);

    float dot = 0.0f;
    dot = fmaf(q_reg[0], E4m3ToF32(k8.x & 0xFFu), dot);
    dot = fmaf(q_reg[1], E4m3ToF32((k8.x >> 8) & 0xFFu), dot);
    dot = fmaf(q_reg[2], E4m3ToF32((k8.x >> 16) & 0xFFu), dot);
    dot = fmaf(q_reg[3], E4m3ToF32(k8.x >> 24), dot);
    dot = fmaf(q_reg[4], E4m3ToF32(k8.y & 0xFFu), dot);
    dot = fmaf(q_reg[5], E4m3ToF32((k8.y >> 8) & 0xFFu), dot);
    dot = fmaf(q_reg[6], E4m3ToF32((k8.y >> 16) & 0xFFu), dot);
    dot = fmaf(q_reg[7], E4m3ToF32(k8.y >> 24), dot);
    const float score = Wave32Sum(dot * sk);

    const float m_new = fmaxf(m_max, score);
    const float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
    const float p = __expf(score - m_new);
    l_sum = fmaf(l_sum, alpha, p);
    m_max = m_new;

    const float p_sv = p * sv;
    o_reg[0] = fmaf(o_reg[0], alpha, p_sv * E4m3ToF32(v8.x & 0xFFu));
    o_reg[1] = fmaf(o_reg[1], alpha, p_sv * E4m3ToF32((v8.x >> 8) & 0xFFu));
    o_reg[2] = fmaf(o_reg[2], alpha, p_sv * E4m3ToF32((v8.x >> 16) & 0xFFu));
    o_reg[3] = fmaf(o_reg[3], alpha, p_sv * E4m3ToF32(v8.x >> 24));
    o_reg[4] = fmaf(o_reg[4], alpha, p_sv * E4m3ToF32(v8.y & 0xFFu));
    o_reg[5] = fmaf(o_reg[5], alpha, p_sv * E4m3ToF32((v8.y >> 8) & 0xFFu));
    o_reg[6] = fmaf(o_reg[6], alpha, p_sv * E4m3ToF32((v8.y >> 16) & 0xFFu));
    o_reg[7] = fmaf(o_reg[7], alpha, p_sv * E4m3ToF32(v8.y >> 24));
  }

  __shared__ float s_m[8];
  __shared__ float s_l[8];
  __shared__ float s_o[8][kMqaDim];

  if (lane == 0) {
    s_m[wave] = m_max;
    s_l[wave] = l_sum;
  }
#pragma unroll
  for (int m = 0; m < kMqaElemPerLane; ++m) {
    s_o[wave][lane * 8 + m] = o_reg[m];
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
  const int d_idx = static_cast<int>(threadIdx.x);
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

bool LaunchHcReadRmsNormPair(const float* streams, const float* hc_w_a,
                             const float* norm_w_a, float* out_a,
                             const float* hc_w_b, const float* norm_w_b,
                             float* out_b, int n_tokens, int d, float eps,
                             hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if ((d & 3) == 0 && d <= 4096) {
    hipLaunchKernelGGL(HcReadRmsNormPairKernel, dim3(n_tokens), dim3(256), 0,
                       stream, streams, hc_w_a, norm_w_a, out_a, hc_w_b,
                       norm_w_b, out_b, n_tokens, d, eps);
    return hipGetLastError() == hipSuccess;
  }
  return LaunchHcReadRmsNorm(streams, hc_w_a, norm_w_a, out_a, n_tokens, d, eps,
                             stream) &&
         LaunchHcReadRmsNorm(streams, hc_w_b, norm_w_b, out_b, n_tokens, d, eps,
                             stream);
}

bool LaunchHcWrite(float* streams, const float* mix_3x3, const float* hc_w,
                   const float* update, int n_tokens, int d,
                   hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if ((d & 3) == 0) {
    const int d4 = d >> 2;
    hipLaunchKernelGGL(HcWriteVec4Kernel, dim3((d4 + 255) / 256, n_tokens),
                       dim3(256), 0, stream, streams, mix_3x3, hc_w, update,
                       n_tokens, d);
    return hipGetLastError() == hipSuccess;
  }
  hipLaunchKernelGGL(HcWriteKernel, dim3((d + 255) / 256, n_tokens), dim3(256),
                     0, stream, streams, mix_3x3, hc_w, update, n_tokens, d);
  return hipGetLastError() == hipSuccess;
}

bool LaunchHcWriteReadRmsNorm(float* streams, const float* mix_3x3,
                              const float* hc_write_w, const float* update,
                              const float* hc_read_w, const float* norm_w,
                              float* out, int n_tokens, int d, float eps,
                              hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if ((d & 3) == 0 && d <= 4096) {
    hipLaunchKernelGGL(HcWriteReadRmsNormKernel, dim3(n_tokens), dim3(256), 0,
                       stream, streams, mix_3x3, hc_write_w, update, hc_read_w,
                       norm_w, out, n_tokens, d, eps);
    return hipGetLastError() == hipSuccess;
  }
  return LaunchHcWrite(streams, mix_3x3, hc_write_w, update, n_tokens, d,
                       stream) &&
         LaunchHcReadRmsNorm(streams, hc_read_w, norm_w, out, n_tokens, d, eps,
                             stream);
}

bool LaunchHcWriteReadRmsNormPair(float* streams, const float* mix_3x3,
                                  const float* hc_write_w, const float* update,
                                  const float* hc_read_w_a,
                                  const float* norm_w_a, float* out_a,
                                  const float* hc_read_w_b,
                                  const float* norm_w_b, float* out_b,
                                  int n_tokens, int d, float eps,
                                  hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if ((d & 3) == 0 && d <= 4096) {
    hipLaunchKernelGGL(HcWriteReadRmsNormPairKernel, dim3(n_tokens), dim3(256),
                       0, stream, streams, mix_3x3, hc_write_w, update,
                       hc_read_w_a, norm_w_a, out_a, hc_read_w_b, norm_w_b,
                       out_b, n_tokens, d, eps);
    return hipGetLastError() == hipSuccess;
  }
  return LaunchHcWrite(streams, mix_3x3, hc_write_w, update, n_tokens, d,
                       stream) &&
         LaunchHcReadRmsNormPair(streams, hc_read_w_a, norm_w_a, out_a,
                                 hc_read_w_b, norm_w_b, out_b, n_tokens, d, eps,
                                 stream);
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

bool LaunchIndexerScores(const float* q, const float* weights,
                         const std::uint16_t* keys, float* scores, int pos0,
                         int n, int heads, int dim, int stride,
                         hipStream_t stream, bool tiled) {
  if (n <= 0) return true;
  if (dim > 128 || stride < pos0 + n) return false;
  const auto* cache = reinterpret_cast<const __half*>(keys);
  const int blocks = (stride + 7) / 8;
  if (tiled && heads == 4 && dim == 128) {
    if (n >= 5 && IsRdna3IdxDevice() &&
        (reinterpret_cast<std::uintptr_t>(keys) & 15) == 0) {
      const dim3 grid((stride + 31) / 32, (n + 31) / 32);
      hipLaunchKernelGGL(IndexerScoreWmmaF16Kernel, grid, dim3(128), 0, stream,
                         q, weights, cache, scores, pos0, n, stride);
      return hipGetLastError() == hipSuccess;
    }
    const int groups = (stride + 31) / 32;
    if (n == 1) {
      hipLaunchKernelGGL((QueryKeyTile<4, 1>), dim3(groups), dim3(256), 0,
                         stream, q, weights, cache, scores, pos0, n, stride);
    } else if (n == 2) {
      hipLaunchKernelGGL((QueryKeyTile<4, 2>), dim3(groups), dim3(256), 0,
                         stream, q, weights, cache, scores, pos0, n, stride);
    } else {
      hipLaunchKernelGGL((QueryKeyTile<4, 4>), dim3(groups, (n + 3) / 4),
                         dim3(256), 0, stream, q, weights, cache, scores,
                         pos0, n, stride);
    }
  } else {
    hipLaunchKernelGGL(IndexerScoreKernel, dim3(blocks, n), dim3(256), 0,
                       stream, q, weights, cache, scores, pos0, n, heads, dim,
                       stride);
  }
  return hipGetLastError() == hipSuccess;
}

bool LaunchIndexerSelect(const float* scores, std::int32_t* indices, int pos0,
                         int n, int top_k, int stride, hipStream_t stream,
                         RadixScratch* scratch) {
  if (n <= 0) return true;
  if (stride < pos0 + n || top_k <= 0) return false;
  if (!scratch || pos0 < 8192 || pos0 < top_k) {
    hipLaunchKernelGGL(IndexerRadixTopKKernel, dim3(n), dim3(256), 0, stream,
                       scores, indices, pos0, n, top_k, stride);
    return hipGetLastError() == hipSuccess;
  }
  const int blocks = std::clamp(80 / n, 4, RadixScratch::kBlocks);
  const dim3 grid(blocks, n);
  for (int shift = 24; shift >= 0; shift -= 8) {
    hipLaunchKernelGGL(RadixHistogram, grid, dim3(256), 0, stream, scores,
                       stride, pos0, scratch, shift);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL(RadixChoose, dim3(n), dim3(256), 0, stream,
                       scratch, blocks, shift, top_k);
    if (hipGetLastError() != hipSuccess) return false;
  }
  hipLaunchKernelGGL(RadixGather<false>, grid, dim3(256), 0, stream,
                     scores, stride, pos0, top_k, scratch, indices);
  if (hipGetLastError() != hipSuccess) return false;
  hipLaunchKernelGGL(RadixGather<true>, grid, dim3(256), 0, stream,
                     scores, stride, pos0, top_k, scratch, indices);
  return hipGetLastError() == hipSuccess;
}

bool LaunchIndexerTopK(const float* q_idx, const float* w_idx,
                       const std::uint16_t* idx_k_cache, float* scores_scratch,
                       std::int32_t* topk_indices, int pos0, int n_tokens,
                       int idx_heads, int idx_dim, int top_k, int max_kv_len,
                       hipStream_t stream) {
  return LaunchIndexerScores(q_idx, w_idx, idx_k_cache, scores_scratch,
                             pos0, n_tokens, idx_heads, idx_dim, max_kv_len,
                             stream) &&
         LaunchIndexerSelect(scores_scratch, topk_indices, pos0, n_tokens,
                             top_k, max_kv_len, stream);
}

bool LaunchMqaAttention(const float* q, const std::uint16_t* k_cache,
                        const std::uint16_t* v_cache,
                        const std::int32_t* topk_indices, float* out, int pos0,
                        int n_tokens, int n_heads, int head_dim, int top_k,
                        float scale, hipStream_t stream, bool paired,
                        MqaSplitScratch* split_scratch, bool wmma_mqa) {
  if (n_tokens <= 0) return true;
  if (head_dim != kMqaDim) return false;
  if (wmma_mqa && n_heads == 16 && head_dim == 256 &&
      (reinterpret_cast<std::uintptr_t>(q) & 15) == 0 &&
      (reinterpret_cast<std::uintptr_t>(k_cache) & 15) == 0 &&
      (reinterpret_cast<std::uintptr_t>(v_cache) & 15) == 0) {
    if (n_tokens > 8 && IsRdna3IdxDevice()) {
      hipLaunchKernelGGL(MqaAttentionWmmaF16Kernel, dim3(n_tokens), dim3(128),
                         0, stream, q, reinterpret_cast<const __half*>(k_cache),
                         reinterpret_cast<const __half*>(v_cache), topk_indices,
                         out, pos0, n_tokens, top_k, scale);
      return hipGetLastError() == hipSuccess;
    }
    if (n_tokens <= 8 && split_scratch != nullptr &&
        split_scratch->buf != nullptr) {
      const int n_keys_max =
          (topk_indices != nullptr) ? top_k : (pos0 + n_tokens);
      if (n_keys_max >= 256 &&
          n_keys_max <= MqaSplitScratch::kMaxChunks * 64) {
        const int chunk_size = (n_tokens <= 2) ? 64 : 128;
        const int n_chunks = (n_keys_max + chunk_size - 1) / chunk_size;
        hipLaunchKernelGGL(MqaAttentionSplitKVKernel, dim3(n_chunks, n_tokens),
                           dim3(256), 0, stream, q,
                           reinterpret_cast<const __half*>(k_cache),
                           reinterpret_cast<const __half*>(v_cache),
                           topk_indices, pos0, n_tokens, top_k, chunk_size,
                           scale, split_scratch->buf);
        if (hipGetLastError() != hipSuccess) return false;
        hipLaunchKernelGGL(MqaAttentionSplitMergeKernel, dim3(16, n_tokens),
                           dim3(256), 0, stream, split_scratch->buf, n_chunks,
                           out);
        return hipGetLastError() == hipSuccess;
      }
      if (n_keys_max > 2048 && IsRdna3IdxDevice()) {
        hipLaunchKernelGGL(MqaAttentionWmmaF16Kernel, dim3(n_tokens), dim3(128),
                           0, stream, q,
                           reinterpret_cast<const __half*>(k_cache),
                           reinterpret_cast<const __half*>(v_cache),
                           topk_indices, out, pos0, n_tokens, top_k, scale);
        return hipGetLastError() == hipSuccess;
      }
    }
  }
  if (paired && topk_indices && n_heads % 2 == 0 &&
      (reinterpret_cast<std::uintptr_t>(k_cache) & 15) == 0 &&
      (reinterpret_cast<std::uintptr_t>(v_cache) & 15) == 0) {
    hipLaunchKernelGGL(PairedMqa, dim3(n_heads / 2, n_tokens), dim3(256), 0,
                       stream, q, reinterpret_cast<const __half*>(k_cache),
                       reinterpret_cast<const __half*>(v_cache), topk_indices,
                       out, pos0, n_heads, top_k, scale);
    return hipGetLastError() == hipSuccess;
  }
  hipLaunchKernelGGL(MqaAttentionKernel, dim3(n_heads, n_tokens), dim3(256), 0,
                     stream, q, reinterpret_cast<const __half*>(k_cache),
                     reinterpret_cast<const __half*>(v_cache), topk_indices,
                     out, pos0, n_tokens, n_heads, top_k, scale);
  return hipGetLastError() == hipSuccess;
}

bool LaunchKvCacheAppendFp8(const float* k_in, const float* v_in,
                            std::uint8_t* kv_cache, int pos0, int n_tokens,
                            int head_dim, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if (head_dim != kMqaDim) return false;
  hipLaunchKernelGGL(KvCacheAppendFp8Kernel, dim3(n_tokens), dim3(128), 0,
                     stream, k_in, v_in, kv_cache, pos0, n_tokens);
  return hipGetLastError() == hipSuccess;
}

bool LaunchIdxCacheAppendFp8(const float* k_idx, std::uint8_t* idx_k_cache,
                             int pos0, int n_tokens, int idx_dim,
                             hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if (idx_dim != 128) return false;
  hipLaunchKernelGGL(IdxCacheAppendFp8Kernel, dim3(n_tokens), dim3(128), 0,
                     stream, k_idx, idx_k_cache, pos0, n_tokens);
  return hipGetLastError() == hipSuccess;
}

bool LaunchIndexerScoresFp8(const float* q, const float* weights,
                            const std::uint8_t* keys_fp8, float* scores,
                            int pos0, int n, int heads, int dim, int stride,
                            hipStream_t stream, bool tiled) {
  if (n <= 0) return true;
  if (dim != 128 || stride < pos0 + n) return false;
  if (tiled && heads == 4 && dim == 128) {
    if (n >= 5 && IsRdna3IdxDevice()) {
      const dim3 grid((stride + 31) / 32, (n + 31) / 32);
      hipLaunchKernelGGL(IndexerScoreWmmaFp8Kernel, grid, dim3(128), 0, stream,
                         q, weights, keys_fp8, scores, pos0, n, stride);
      return hipGetLastError() == hipSuccess;
    }
    const int n_blocks = std::min((stride + 7) / 8, 160);
    if (n == 1) {
      hipLaunchKernelGGL((IndexerScoreFp8DecKernel<1>), dim3(n_blocks, 1),
                         dim3(256), 0, stream, q, weights, keys_fp8, scores,
                         pos0, n, stride);
    } else if (n == 2) {
      hipLaunchKernelGGL((IndexerScoreFp8DecKernel<2>), dim3(n_blocks, 1),
                         dim3(256), 0, stream, q, weights, keys_fp8, scores,
                         pos0, n, stride);
    } else {
      hipLaunchKernelGGL((IndexerScoreFp8DecKernel<4>),
                         dim3(n_blocks, (n + 3) / 4), dim3(256), 0, stream, q,
                         weights, keys_fp8, scores, pos0, n, stride);
    }
    return hipGetLastError() == hipSuccess;
  }
  const int blocks = (stride + 7) / 8;
  hipLaunchKernelGGL(IndexerScoreFp8Kernel, dim3(blocks, n), dim3(256), 0,
                     stream, q, weights, keys_fp8, scores, pos0, n, heads, dim,
                     stride);
  return hipGetLastError() == hipSuccess;
}

bool LaunchMqaAttentionFp8(const float* q, const std::uint8_t* kv_cache,
                           const std::int32_t* topk_indices, float* out,
                           int pos0, int n_tokens, int n_heads, int head_dim,
                           int top_k, float scale, hipStream_t stream,
                           MqaSplitScratch* split_scratch, bool wmma_mqa) {
  if (n_tokens <= 0) return true;
  if (head_dim != kMqaDim ||
      (reinterpret_cast<std::uintptr_t>(kv_cache) & 15) != 0) {
    return false;
  }
  if (wmma_mqa && n_heads == 16 &&
      (reinterpret_cast<std::uintptr_t>(q) & 15) == 0) {
    if (n_tokens > 8 && IsRdna3IdxDevice()) {
      hipLaunchKernelGGL(MqaAttentionWmmaFp8Kernel, dim3(n_tokens), dim3(128),
                         0, stream, q, kv_cache, topk_indices, out, pos0,
                         n_tokens, top_k, scale);
      return hipGetLastError() == hipSuccess;
    }
    if (n_tokens <= 8 && split_scratch != nullptr &&
        split_scratch->buf != nullptr) {
      const int n_keys_max =
          (topk_indices != nullptr) ? top_k : (pos0 + n_tokens);
      if (n_keys_max >= 256 &&
          n_keys_max <= MqaSplitScratch::kMaxChunks * 64) {
        const int chunk_size = (n_tokens <= 2) ? 64 : 128;
        const int n_chunks = (n_keys_max + chunk_size - 1) / chunk_size;
        hipLaunchKernelGGL(MqaAttentionSplitKVFp8Kernel,
                           dim3(n_chunks, n_tokens), dim3(256), 0, stream, q,
                           kv_cache, topk_indices, pos0, n_tokens, top_k,
                           chunk_size, scale, split_scratch->buf);
        if (hipGetLastError() != hipSuccess) return false;
        hipLaunchKernelGGL(MqaAttentionSplitMergeKernel, dim3(16, n_tokens),
                           dim3(256), 0, stream, split_scratch->buf, n_chunks,
                           out);
        return hipGetLastError() == hipSuccess;
      }
      if (n_keys_max > 2048 && IsRdna3IdxDevice()) {
        hipLaunchKernelGGL(MqaAttentionWmmaFp8Kernel, dim3(n_tokens), dim3(128),
                           0, stream, q, kv_cache, topk_indices, out, pos0,
                           n_tokens, top_k, scale);
        return hipGetLastError() == hipSuccess;
      }
    }
  }
  hipLaunchKernelGGL(MqaAttentionFp8Kernel, dim3(n_heads, n_tokens), dim3(256),
                     0, stream, q, kv_cache, topk_indices, out, pos0, n_tokens,
                     n_heads, top_k, scale);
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
  if (hipGetLastError() != hipSuccess) return false;
  hipLaunchKernelGGL(ArgmaxConfStage2Kernel, dim3(1), dim3(256), 0, stream,
                     scratch.block_max, scratch.block_idx, scratch.block_sum,
                     ArgmaxScratch::kBlocks, scratch.out_id, scratch.out_prob);
  return hipGetLastError() == hipSuccess;
}

}  // namespace gufo::models::nemochonk::kernels
