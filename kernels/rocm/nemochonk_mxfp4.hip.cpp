#include "kernels/rocm/nemochonk_kernels.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>

namespace gufo::models::nemochonk::kernels {

void RepackMxfp4AoSToSoA(const std::uint8_t* aos_src, std::uint8_t* qs_dst,
                         std::uint8_t* scales_dst, std::size_t n_blocks) {
  for (std::size_t b = 0; b < n_blocks; ++b) {
    const std::uint8_t* blk = aos_src + b * 17u;
    scales_dst[b] = blk[0];
    std::memcpy(qs_dst + b * 16u, blk + 1u, 16u);
  }
}

namespace {

__global__ void RepackMxfp4AoSToSoAKernel(const std::uint8_t* __restrict__ aos,
                                          std::uint8_t* __restrict__ qs,
                                          std::uint8_t* __restrict__ sc,
                                          std::size_t n_blocks) {
  const std::size_t b =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (b >= n_blocks) return;
  const std::uint8_t* src = aos + b * 17u;
  sc[b] = src[0];
  std::uint8_t* dst = qs + b * 16u;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    dst[i] = src[1 + i];
  }
}

}  // namespace

bool LaunchRepackMxfp4AoSToSoA(const std::uint8_t* d_aos_src,
                               std::uint8_t* d_qs_dst,
                               std::uint8_t* d_scales_dst,
                               std::size_t n_blocks, hipStream_t stream) {
  if (n_blocks == 0) return true;
  const int threads = 256;
  const std::size_t blocks = (n_blocks + threads - 1) / threads;
  hipLaunchKernelGGL(RepackMxfp4AoSToSoAKernel,
                     dim3(static_cast<unsigned>(blocks)), dim3(threads), 0,
                     stream, d_aos_src, d_qs_dst, d_scales_dst, n_blocks);
  return hipGetLastError() == hipSuccess;
}

namespace {

// Zero-memory-load ALU decode of GGML MXFP4 4-bit E2M1 nibble (2 * value,
// scaled by 0.5f via E8M0 scale). Eliminates 32 global_load LUT stalls per
// MXFP4 block on gfx1151!
// Magnitude table {0,1,2,3,4,6,8,12} packed in one 32-bit immediate 0xC8643210u.
__device__ __forceinline__ float DecodeMxfp4Nibble(std::uint32_t nib) {
  const std::uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
  const float val = __uint2float_rn(mag);
  return __uint_as_float(__float_as_uint(val) | ((nib & 8u) << 28));
}

__device__ __forceinline__ float E8M0ToFp32Half(std::uint8_t e) {
  const std::uint32_t bits =
      (e == 0) ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23);
  return __uint_as_float(bits) * 0.5f;
}

__device__ __forceinline__ float Bf16ToF32(std::uint16_t u) {
  return __uint_as_float(static_cast<std::uint32_t>(u) << 16);
}

__device__ __forceinline__ std::uint16_t F32ToBf16Rne(float f) {
  std::uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  }
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7fffu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float ClampedReluSqrDevice(float x, float limit) {
  if (x <= 0.0f) return 0.0f;
  const float t = (limit > 0.0f) ? (limit * tanhf(x / limit)) : x;
  return t * t;
}

__device__ __forceinline__ float Wave32Sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor(v, off, 32);
  }
  return v;
}

// ---------------- F32 -> BF16 conversion ----------------

__global__ void F32ToBf16Kernel(const float* __restrict__ src,
                                std::uint16_t* __restrict__ dst,
                                std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    dst[idx] = F32ToBf16Rne(src[idx]);
  }
}

// ---------------- Embed gather BF16 ----------------

__global__ void EmbedGatherBf16Kernel(const std::uint16_t* __restrict__ embd,
                                      const std::int32_t* __restrict__ tokens,
                                      float* __restrict__ y, int n_tokens,
                                      int d_model, int vocab_size) {
  const int t = blockIdx.x;
  if (t >= n_tokens) return;
  int tok = tokens[t];
  if (tok < 0 || tok >= vocab_size) tok = 0;
  const std::uint16_t* src =
      embd + static_cast<std::size_t>(tok) * static_cast<std::size_t>(d_model);
  float* dst =
      y + static_cast<std::size_t>(t) * static_cast<std::size_t>(d_model);
  for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
    dst[i] = Bf16ToF32(src[i]);
  }
}

// ---------------- Coalesced Wave32 BF16 GEMV / Small-Batch GEMM ----------------
// Each wave (32 threads) computes 1 output row across up to MAX_T tokens at once,
// loading each 16-byte (8x BF16) weight chunk ONCE for all T tokens!
// 4 waves per block (128 threads) = 4 output rows per workgroup.

template <int kMaxT, bool kExact = false>
__launch_bounds__(128, 4) __global__
    void Bf16GemvSmallBatchKernel(const std::uint16_t* __restrict__ w,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, int n_tokens,
                                  int in_dim, int out_dim, bool add_to_y,
                                  float relu_clamp) {
  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= out_dim) return;

  float acc[kMaxT];
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) acc[t] = 0.0f;

  const std::uint16_t* w_row =
      w + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim);

  // Unrolled-by-2 vectorized path for N=1 (2x uint4 in flight to hide LPDDR5X latency!).
  const int vec_iters = in_dim >> 3;
  const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);

  if constexpr (kExact && kMaxT == 1) {
    int v = lane;
    for (; v + 32 < vec_iters; v += 64) {
      const uint4 wv0 = w_vec[v];
      const uint4 wv1 = w_vec[v + 32];
      const float* xt0 = x + (v << 3);
      const float* xt1 = x + ((v + 32) << 3);
      const float4 x00 = *reinterpret_cast<const float4*>(xt0);
      const float4 x01 = *reinterpret_cast<const float4*>(xt0 + 4);
      const float4 x10 = *reinterpret_cast<const float4*>(xt1);
      const float4 x11 = *reinterpret_cast<const float4*>(xt1 + 4);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv0.x & 0xffffu)), x00.x, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv0.x >> 16)), x00.y, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv0.y & 0xffffu)), x00.z, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv0.y >> 16)), x00.w, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv0.z & 0xffffu)), x01.x, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv0.z >> 16)), x01.y, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv0.w & 0xffffu)), x01.z, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv0.w >> 16)), x01.w, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv1.x & 0xffffu)), x10.x, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv1.x >> 16)), x10.y, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv1.y & 0xffffu)), x10.z, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv1.y >> 16)), x10.w, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv1.z & 0xffffu)), x11.x, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv1.z >> 16)), x11.y, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv1.w & 0xffffu)), x11.z, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv1.w >> 16)), x11.w, acc[0]);
    }
    for (; v < vec_iters; v += 32) {
      const uint4 wv = w_vec[v];
      const float* xt = x + (v << 3);
      const float4 x0 = *reinterpret_cast<const float4*>(xt);
      const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv.x & 0xffffu)), x0.x, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv.x >> 16)), x0.y, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv.y & 0xffffu)), x0.z, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv.y >> 16)), x0.w, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv.z & 0xffffu)), x1.x, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv.z >> 16)), x1.y, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv.w & 0xffffu)), x1.z, acc[0]);
      acc[0] = fmaf(Bf16ToF32(static_cast<std::uint16_t>(wv.w >> 16)), x1.w, acc[0]);
    }
  } else {
    for (int v = lane; v < vec_iters; v += 32) {
      const uint4 wv = w_vec[v];
      const float w0 = Bf16ToF32(static_cast<std::uint16_t>(wv.x & 0xffffu));
      const float w1 = Bf16ToF32(static_cast<std::uint16_t>(wv.x >> 16));
      const float w2 = Bf16ToF32(static_cast<std::uint16_t>(wv.y & 0xffffu));
      const float w3 = Bf16ToF32(static_cast<std::uint16_t>(wv.y >> 16));
      const float w4 = Bf16ToF32(static_cast<std::uint16_t>(wv.z & 0xffffu));
      const float w5 = Bf16ToF32(static_cast<std::uint16_t>(wv.z >> 16));
      const float w6 = Bf16ToF32(static_cast<std::uint16_t>(wv.w & 0xffffu));
      const float w7 = Bf16ToF32(static_cast<std::uint16_t>(wv.w >> 16));

      const int k_base = v << 3;
#pragma unroll
      for (int t = 0; t < kMaxT; ++t) {
        if (kExact || t < n_tokens) {
          const float* xt = x + static_cast<std::size_t>(t) * in_dim + k_base;
          const float4 x0 = *reinterpret_cast<const float4*>(xt);
          const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
          acc[t] = fmaf(w0, x0.x, acc[t]);
          acc[t] = fmaf(w1, x0.y, acc[t]);
          acc[t] = fmaf(w2, x0.z, acc[t]);
          acc[t] = fmaf(w3, x0.w, acc[t]);
          acc[t] = fmaf(w4, x1.x, acc[t]);
          acc[t] = fmaf(w5, x1.y, acc[t]);
          acc[t] = fmaf(w6, x1.z, acc[t]);
          acc[t] = fmaf(w7, x1.w, acc[t]);
        }
      }
    }
  }

  // Tail (if in_dim not multiple of 8).
  for (int k = (vec_iters << 3) + lane; k < in_dim; k += 32) {
    const float wk = Bf16ToF32(w_row[k]);
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
      if (kExact || t < n_tokens) {
        acc[t] = fmaf(wk, x[static_cast<std::size_t>(t) * in_dim + k], acc[t]);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (kExact || t < n_tokens) {
      float sum = Wave32Sum(acc[t]);
      if (lane == 0) {
        if (relu_clamp > 0.0f) sum = ClampedReluSqrDevice(sum, relu_clamp);
        float* dst = y + static_cast<std::size_t>(t) * out_dim + row;
        *dst = add_to_y ? (*dst + sum) : sum;
      }
    }
  }
}

// ---------------- Split-K (4 waves/row) BF16 & F32 GEMV for small out_dim <= 1024 ----------------
// Turns 128-192 block launches (ffn_gate_inp, ffn_latent_down, idx_q_b, idx_proj)
// into 512-768 block launches that saturate all 40 CUs on gfx1151!
template <int kExactT>
__launch_bounds__(128, 4) __global__
    void Bf16GemvSplitKSmallOutKernel(const std::uint16_t* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ y, int in_dim,
                                      int out_dim, bool add_to_y,
                                      float relu_clamp) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= out_dim) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float acc[kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) acc[t] = 0.0f;

  const std::uint16_t* w_row =
      w + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim);
  const int vec_iters = in_dim >> 3;
  const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);

  for (int v = tid; v < vec_iters; v += 128) {
    const uint4 wv = w_vec[v];
    const float w0 = Bf16ToF32(static_cast<std::uint16_t>(wv.x & 0xffffu));
    const float w1 = Bf16ToF32(static_cast<std::uint16_t>(wv.x >> 16));
    const float w2 = Bf16ToF32(static_cast<std::uint16_t>(wv.y & 0xffffu));
    const float w3 = Bf16ToF32(static_cast<std::uint16_t>(wv.y >> 16));
    const float w4 = Bf16ToF32(static_cast<std::uint16_t>(wv.z & 0xffffu));
    const float w5 = Bf16ToF32(static_cast<std::uint16_t>(wv.z >> 16));
    const float w6 = Bf16ToF32(static_cast<std::uint16_t>(wv.w & 0xffffu));
    const float w7 = Bf16ToF32(static_cast<std::uint16_t>(wv.w >> 16));
    const int k_base = v << 3;
#pragma unroll
    for (int t = 0; t < kExactT; ++t) {
      const float* xt = x + static_cast<std::size_t>(t) * in_dim + k_base;
      const float4 x0 = *reinterpret_cast<const float4*>(xt);
      const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
      acc[t] = fmaf(w0, x0.x, acc[t]);
      acc[t] = fmaf(w1, x0.y, acc[t]);
      acc[t] = fmaf(w2, x0.z, acc[t]);
      acc[t] = fmaf(w3, x0.w, acc[t]);
      acc[t] = fmaf(w4, x1.x, acc[t]);
      acc[t] = fmaf(w5, x1.y, acc[t]);
      acc[t] = fmaf(w6, x1.z, acc[t]);
      acc[t] = fmaf(w7, x1.w, acc[t]);
    }
  }

  __shared__ float s_red[4][kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) {
    const float ws = Wave32Sum(acc[t]);
    if (lane == 0) s_red[wave][t] = ws;
  }
  __syncthreads();
  if (tid < kExactT) {
    float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    if (relu_clamp > 0.0f) sum = ClampedReluSqrDevice(sum, relu_clamp);
    float* dst = y + static_cast<std::size_t>(tid) * out_dim + row;
    *dst = add_to_y ? (*dst + sum) : sum;
  }
}

template <int kExactT>
__launch_bounds__(128, 4) __global__
    void F32GemvSplitKSmallOutKernel(const float* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ y, int in_dim,
                                     int out_dim, bool add_to_y) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= out_dim) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float acc[kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) acc[t] = 0.0f;

  const float* w_row =
      w + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim);
  const int vec_iters = in_dim >> 2;
  const float4* w_vec = reinterpret_cast<const float4*>(w_row);

  for (int v = tid; v < vec_iters; v += 128) {
    const float4 wv = w_vec[v];
    const int k_base = v << 2;
#pragma unroll
    for (int t = 0; t < kExactT; ++t) {
      const float4 xv = *reinterpret_cast<const float4*>(
          x + static_cast<std::size_t>(t) * in_dim + k_base);
      acc[t] = fmaf(wv.x, xv.x, acc[t]);
      acc[t] = fmaf(wv.y, xv.y, acc[t]);
      acc[t] = fmaf(wv.z, xv.z, acc[t]);
      acc[t] = fmaf(wv.w, xv.w, acc[t]);
    }
  }

  __shared__ float s_red[4][kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) {
    const float ws = Wave32Sum(acc[t]);
    if (lane == 0) s_red[wave][t] = ws;
  }
  __syncthreads();
  if (tid < kExactT) {
    const float sum =
        s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    float* dst = y + static_cast<std::size_t>(tid) * out_dim + row;
    *dst = add_to_y ? (*dst + sum) : sum;
  }
}

// ---------------- Fused Multi-Output BF16 GEMV (up to 6 outputs sharing x) ----------------
template <int kExactT>
__launch_bounds__(128, 4) __global__
    void Bf16MultiLinearKernel(MultiBf16Proj proj, const float* __restrict__ x,
                               int in_dim, int total_rows) {
  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= total_rows) return;

  int m = 0;
  for (; m < proj.count - 1; ++m) {
    if (row < proj.out_dim[m]) break;
    row -= proj.out_dim[m];
  }
  const std::uint16_t* w_row =
      proj.w[m] + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim);
  float* y_base = proj.y[m];
  const int out_dim = proj.out_dim[m];

  float acc[kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) acc[t] = 0.0f;

  const int vec_iters = in_dim >> 3;
  const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);

  for (int v = lane; v < vec_iters; v += 32) {
    const uint4 wv = w_vec[v];
    const float w0 = Bf16ToF32(static_cast<std::uint16_t>(wv.x & 0xffffu));
    const float w1 = Bf16ToF32(static_cast<std::uint16_t>(wv.x >> 16));
    const float w2 = Bf16ToF32(static_cast<std::uint16_t>(wv.y & 0xffffu));
    const float w3 = Bf16ToF32(static_cast<std::uint16_t>(wv.y >> 16));
    const float w4 = Bf16ToF32(static_cast<std::uint16_t>(wv.z & 0xffffu));
    const float w5 = Bf16ToF32(static_cast<std::uint16_t>(wv.z >> 16));
    const float w6 = Bf16ToF32(static_cast<std::uint16_t>(wv.w & 0xffffu));
    const float w7 = Bf16ToF32(static_cast<std::uint16_t>(wv.w >> 16));
    const int k_base = v << 3;
#pragma unroll
    for (int t = 0; t < kExactT; ++t) {
      const float* xt = x + static_cast<std::size_t>(t) * in_dim + k_base;
      const float4 x0 = *reinterpret_cast<const float4*>(xt);
      const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
      acc[t] = fmaf(w0, x0.x, acc[t]);
      acc[t] = fmaf(w1, x0.y, acc[t]);
      acc[t] = fmaf(w2, x0.z, acc[t]);
      acc[t] = fmaf(w3, x0.w, acc[t]);
      acc[t] = fmaf(w4, x1.x, acc[t]);
      acc[t] = fmaf(w5, x1.y, acc[t]);
      acc[t] = fmaf(w6, x1.z, acc[t]);
      acc[t] = fmaf(w7, x1.w, acc[t]);
    }
  }

#pragma unroll
  for (int t = 0; t < kExactT; ++t) {
    const float sum = Wave32Sum(acc[t]);
    if (lane == 0) {
      y_base[static_cast<std::size_t>(t) * out_dim + row] = sum;
    }
  }
}

// ---------------- Fast Q4_0 SoA Quantizer + GEMV (for MTP shadow draft lm_head) ----------------
// Each block of 32 BF16 weights -> 16B split-half unsigned nibbles (q = round(v/s) + 8)
// + 1 FP16 scale. Runs once at Model::Load (~15 ms) and cuts MTP draft lm_head ~3.5x!
__global__ void QuantizeBf16ToQ4SoAKernel(const std::uint16_t* __restrict__ w,
                                          std::uint8_t* __restrict__ qs,
                                          std::uint16_t* __restrict__ scales,
                                          std::size_t total_blocks) {
  const std::size_t blk =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk >= total_blocks) return;

  const std::uint16_t* src = w + blk * 32u;
  float vals[32];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const float v = Bf16ToF32(src[i]);
    vals[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const float scale = amax / 7.0f;
  const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  const __half sc_h = __float2half(scale);
  std::uint16_t sc_u16 = 0;
  std::memcpy(&sc_u16, &sc_h, 2);
  scales[blk] = sc_u16;

  std::uint8_t* dst = qs + blk * 16u;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    int ql = static_cast<int>(rintf(vals[i] * inv_scale)) + 8;
    int qh = static_cast<int>(rintf(vals[16 + i] * inv_scale)) + 8;
    ql = min(15, max(0, ql));
    qh = min(15, max(0, qh));
    dst[i] = static_cast<std::uint8_t>(ql | (qh << 4));
  }
}

// ---------------- Q8_0 SoA Quantizer, Dequantizer & GEMV Kernels ----------------
// Each block of 32 BF16 weights -> 32B signed int8 (2x uint4) + 1 FP16 scale.
// Cuts dense decode bandwidth ~1.88x (8.45 GB -> 4.49 GB) with ~lossless quality!
__global__ void QuantizeBf16ToQ8SoAKernel(const std::uint16_t* __restrict__ w,
                                          std::int8_t* __restrict__ qs,
                                          std::uint16_t* __restrict__ scales,
                                          std::size_t total_blocks) {
  const std::size_t blk =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (blk >= total_blocks) return;

  const std::uint16_t* src = w + blk * 32u;
  float vals[32];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    const float v = Bf16ToF32(src[i]);
    vals[i] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  const float scale = amax / 127.0f;
  const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
  const __half sc_h = __float2half(scale);
  std::uint16_t sc_u16 = 0;
  std::memcpy(&sc_u16, &sc_h, 2);
  scales[blk] = sc_u16;

  std::int8_t* dst = qs + blk * 32u;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    int q = static_cast<int>(rintf(vals[i] * inv_scale));
    q = min(127, max(-127, q));
    dst[i] = static_cast<std::int8_t>(q);
  }
}

// Coalesced 4-lanes-per-block Q8 -> BF16 dequantizer:
// each thread reads 8B (uint2) and writes 16B (uint4) with unit stride across lanes.
__global__ void DequantQ8ToBf16Kernel(const std::int8_t* __restrict__ qs,
                                      const std::uint16_t* __restrict__ scales,
                                      std::uint16_t* __restrict__ dst_bf16,
                                      std::size_t total_quarters) {
  const std::size_t q =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= total_quarters) return;

  __half sc_h;
  std::memcpy(&sc_h, &scales[q >> 2], 2);
  const float sc = __half2float(sc_h);
  const uint2 q2 = reinterpret_cast<const uint2*>(qs)[q];
  const std::uint32_t p0 = q2.x;
  const std::uint32_t p1 = q2.y;
  uint4 out4;
  out4.x = static_cast<std::uint32_t>(
               F32ToBf16Rne(static_cast<float>(static_cast<std::int8_t>(p0)) * sc)) |
           (static_cast<std::uint32_t>(F32ToBf16Rne(
                static_cast<float>(static_cast<std::int8_t>(p0 >> 8)) * sc))
            << 16);
  out4.y = static_cast<std::uint32_t>(F32ToBf16Rne(
               static_cast<float>(static_cast<std::int8_t>(p0 >> 16)) * sc)) |
           (static_cast<std::uint32_t>(F32ToBf16Rne(
                static_cast<float>(static_cast<std::int8_t>(p0 >> 24)) * sc))
            << 16);
  out4.z = static_cast<std::uint32_t>(
               F32ToBf16Rne(static_cast<float>(static_cast<std::int8_t>(p1)) * sc)) |
           (static_cast<std::uint32_t>(F32ToBf16Rne(
                static_cast<float>(static_cast<std::int8_t>(p1 >> 8)) * sc))
            << 16);
  out4.w = static_cast<std::uint32_t>(F32ToBf16Rne(
               static_cast<float>(static_cast<std::int8_t>(p1 >> 16)) * sc)) |
           (static_cast<std::uint32_t>(F32ToBf16Rne(
                static_cast<float>(static_cast<std::int8_t>(p1 >> 24)) * sc))
            << 16);
  reinterpret_cast<uint4*>(dst_bf16)[q] = out4;
}

// Coalesced 4-lanes-per-block Q4 -> BF16 dequantizer:
// each thread reads 4B (uint32) and writes 2x uint2 (lo/hi halves of the 32-block).
__global__ void DequantQ4ToBf16Kernel(const std::uint8_t* __restrict__ qs,
                                      const std::uint16_t* __restrict__ scales,
                                      std::uint16_t* __restrict__ dst_bf16,
                                      std::size_t total_quarters) {
  const std::size_t q =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (q >= total_quarters) return;

  const std::size_t blk = q >> 2;
  const std::size_t sub = q & 3u;
  __half sc_h;
  std::memcpy(&sc_h, &scales[blk], 2);
  const float sc = __half2float(sc_h);
  const std::uint32_t p = reinterpret_cast<const std::uint32_t*>(qs)[q];

  uint2 lo2;
  lo2.x = static_cast<std::uint32_t>(
              F32ToBf16Rne((__uint2float_rn(p & 0xfu) - 8.0f) * sc)) |
          (static_cast<std::uint32_t>(
               F32ToBf16Rne((__uint2float_rn((p >> 8) & 0xfu) - 8.0f) * sc))
           << 16);
  lo2.y = static_cast<std::uint32_t>(
              F32ToBf16Rne((__uint2float_rn((p >> 16) & 0xfu) - 8.0f) * sc)) |
          (static_cast<std::uint32_t>(
               F32ToBf16Rne((__uint2float_rn((p >> 24) & 0xfu) - 8.0f) * sc))
           << 16);

  uint2 hi2;
  hi2.x = static_cast<std::uint32_t>(
              F32ToBf16Rne((__uint2float_rn((p >> 4) & 0xfu) - 8.0f) * sc)) |
          (static_cast<std::uint32_t>(
               F32ToBf16Rne((__uint2float_rn((p >> 12) & 0xfu) - 8.0f) * sc))
           << 16);
  hi2.y = static_cast<std::uint32_t>(
              F32ToBf16Rne((__uint2float_rn((p >> 20) & 0xfu) - 8.0f) * sc)) |
          (static_cast<std::uint32_t>(
               F32ToBf16Rne((__uint2float_rn((p >> 28) & 0xfu) - 8.0f) * sc))
           << 16);

  std::uint16_t* dst_blk = dst_bf16 + (blk << 5) + (sub << 2);
  *reinterpret_cast<uint2*>(dst_blk) = lo2;
  *reinterpret_cast<uint2*>(dst_blk + 16) = hi2;
}

// 2-lanes-per-block (16 elems/lane, unit-stride uint4!) Q8_0 N=1 dot product.
__device__ __forceinline__ float Q8HalfAccum1(uint4 qv, std::uint16_t sc_u16,
                                              const float* __restrict__ x,
                                              int k_base) {
  __half sc_h;
  std::memcpy(&sc_h, &sc_u16, 2);
  const float sc = __half2float(sc_h);
  const std::uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
  float s = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const std::uint32_t p = words[w];
    const float4 xv = *reinterpret_cast<const float4*>(x + k_base + w * 4);
    s = fmaf(static_cast<float>(static_cast<std::int8_t>(p)), xv.x, s);
    s = fmaf(static_cast<float>(static_cast<std::int8_t>(p >> 8)), xv.y, s);
    s = fmaf(static_cast<float>(static_cast<std::int8_t>(p >> 16)), xv.z, s);
    s = fmaf(static_cast<float>(static_cast<std::int8_t>(p >> 24)), xv.w, s);
  }
  return s * sc;
}

// 1-lane-per-block (32 elems/lane, unit-stride uint4!) Q4_0 N=1 dot product.
__device__ __forceinline__ float Q4BlockAccum1(uint4 qv, std::uint16_t sc_u16,
                                               const float* __restrict__ x,
                                               int k_base) {
  __half sc_h;
  std::memcpy(&sc_h, &sc_u16, 2);
  const float sc = __half2float(sc_h);
  const std::uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
  const float* xb = x + k_base;
  float bsum = 0.0f;
  float xsum = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const std::uint32_t p = words[w];
    const float4 xl = *reinterpret_cast<const float4*>(xb + w * 4);
    const float4 xh = *reinterpret_cast<const float4*>(xb + 16 + w * 4);
    xsum += (xl.x + xl.y + xl.z + xl.w) + (xh.x + xh.y + xh.z + xh.w);
    bsum = fmaf(__uint2float_rn(p & 0xfu), xl.x, bsum);
    bsum = fmaf(__uint2float_rn((p >> 8) & 0xfu), xl.y, bsum);
    bsum = fmaf(__uint2float_rn((p >> 16) & 0xfu), xl.z, bsum);
    bsum = fmaf(__uint2float_rn((p >> 24) & 0xfu), xl.w, bsum);
    bsum = fmaf(__uint2float_rn((p >> 4) & 0xfu), xh.x, bsum);
    bsum = fmaf(__uint2float_rn((p >> 12) & 0xfu), xh.y, bsum);
    bsum = fmaf(__uint2float_rn((p >> 20) & 0xfu), xh.z, bsum);
    bsum = fmaf(__uint2float_rn((p >> 28) & 0xfu), xh.w, bsum);
  }
  return fmaf(-8.0f, xsum, bsum) * sc;
}

// 4-lanes-per-block (8 elems/lane) coalesced Q8_0 quarter-block accumulator.
// Unit-stride uint2 weight loads + unit-stride float4 x loads + ~40 VGPRs at N=4!
template <int kMaxT, bool kExact>
__device__ __forceinline__ void Q8QuarterAccumBatch(
    uint2 q2, std::uint16_t sc_u16, const float* __restrict__ x, int n_tokens,
    int in_dim, int k_base, float (&acc)[kMaxT]) {
  __half sc_h;
  std::memcpy(&sc_h, &sc_u16, 2);
  const float sc = __half2float(sc_h);
  const std::uint32_t p0 = q2.x;
  const std::uint32_t p1 = q2.y;
  const float w0 = static_cast<float>(static_cast<std::int8_t>(p0)) * sc;
  const float w1 = static_cast<float>(static_cast<std::int8_t>(p0 >> 8)) * sc;
  const float w2 = static_cast<float>(static_cast<std::int8_t>(p0 >> 16)) * sc;
  const float w3 = static_cast<float>(static_cast<std::int8_t>(p0 >> 24)) * sc;
  const float w4 = static_cast<float>(static_cast<std::int8_t>(p1)) * sc;
  const float w5 = static_cast<float>(static_cast<std::int8_t>(p1 >> 8)) * sc;
  const float w6 = static_cast<float>(static_cast<std::int8_t>(p1 >> 16)) * sc;
  const float w7 = static_cast<float>(static_cast<std::int8_t>(p1 >> 24)) * sc;
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (kExact || t < n_tokens) {
      const float* xt = x + static_cast<std::size_t>(t) * in_dim + k_base;
      const float4 x0 = *reinterpret_cast<const float4*>(xt);
      const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
      float a = acc[t];
      a = fmaf(w0, x0.x, a);
      a = fmaf(w1, x0.y, a);
      a = fmaf(w2, x0.z, a);
      a = fmaf(w3, x0.w, a);
      a = fmaf(w4, x1.x, a);
      a = fmaf(w5, x1.y, a);
      a = fmaf(w6, x1.z, a);
      a = fmaf(w7, x1.w, a);
      acc[t] = a;
    }
  }
}

// 4-lanes-per-block (8 elems/lane) coalesced Q4_0 quarter-block accumulator.
// Unit-stride uint32 weight loads + 4-lane single-cache-line x loads + ~40 VGPRs at N=4!
template <int kMaxT, bool kExact>
__device__ __forceinline__ void Q4QuarterAccumBatch(
    std::uint32_t p, std::uint16_t sc_u16, const float* __restrict__ x,
    int n_tokens, int in_dim, int k_base_lo, float (&acc)[kMaxT]) {
  __half sc_h;
  std::memcpy(&sc_h, &sc_u16, 2);
  const float sc = __half2float(sc_h);
  const float l0 = (__uint2float_rn(p & 0xfu) - 8.0f) * sc;
  const float l1 = (__uint2float_rn((p >> 8) & 0xfu) - 8.0f) * sc;
  const float l2 = (__uint2float_rn((p >> 16) & 0xfu) - 8.0f) * sc;
  const float l3 = (__uint2float_rn((p >> 24) & 0xfu) - 8.0f) * sc;
  const float h0 = (__uint2float_rn((p >> 4) & 0xfu) - 8.0f) * sc;
  const float h1 = (__uint2float_rn((p >> 12) & 0xfu) - 8.0f) * sc;
  const float h2 = (__uint2float_rn((p >> 20) & 0xfu) - 8.0f) * sc;
  const float h3 = (__uint2float_rn((p >> 28) & 0xfu) - 8.0f) * sc;
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (kExact || t < n_tokens) {
      const float* xb = x + static_cast<std::size_t>(t) * in_dim + k_base_lo;
      const float4 xl = *reinterpret_cast<const float4*>(xb);
      const float4 xh = *reinterpret_cast<const float4*>(xb + 16);
      float a = acc[t];
      a = fmaf(l0, xl.x, a);
      a = fmaf(l1, xl.y, a);
      a = fmaf(l2, xl.z, a);
      a = fmaf(l3, xl.w, a);
      a = fmaf(h0, xh.x, a);
      a = fmaf(h1, xh.y, a);
      a = fmaf(h2, xh.z, a);
      a = fmaf(h3, xh.w, a);
      acc[t] = a;
    }
  }
}

template <int kMaxT, bool kExact = false>
__launch_bounds__(128, 4) __global__
    void Q8GemvSmallBatchKernel(const std::int8_t* __restrict__ qs,
                                const std::uint16_t* __restrict__ scales,
                                const float* __restrict__ x,
                                float* __restrict__ y, int n_tokens,
                                int in_dim, int out_dim, bool add_to_y,
                                float relu_clamp) {
  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= out_dim) return;

  float acc[kMaxT];
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) acc[t] = 0.0f;

  const int n_blocks = in_dim >> 5;
  const std::size_t row_base = static_cast<std::size_t>(row) * n_blocks;
  const std::uint16_t* sc_row = scales + row_base;

  if constexpr (kExact && kMaxT == 1) {
    const int n_halves = in_dim >> 4;
    const uint4* qs_h = reinterpret_cast<const uint4*>(qs + row_base * 32u);
    for (int h = lane; h < n_halves; h += 32) {
      acc[0] += Q8HalfAccum1(qs_h[h], sc_row[h >> 1], x, h << 4);
    }
  } else {
    const int n_quarters = in_dim >> 3;
    const uint2* qs_q = reinterpret_cast<const uint2*>(qs + row_base * 32u);
    for (int q = lane; q < n_quarters; q += 32) {
      Q8QuarterAccumBatch<kMaxT, kExact>(qs_q[q], sc_row[q >> 2], x, n_tokens,
                                         in_dim, q << 3, acc);
    }
  }

#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (kExact || t < n_tokens) {
      float sum = Wave32Sum(acc[t]);
      if (lane == 0) {
        if (relu_clamp > 0.0f) sum = ClampedReluSqrDevice(sum, relu_clamp);
        float* dst = y + static_cast<std::size_t>(t) * out_dim + row;
        *dst = add_to_y ? (*dst + sum) : sum;
      }
    }
  }
}

template <int kExactT>
__launch_bounds__(128, 4) __global__
    void Q8GemvSplitKSmallOutKernel(const std::int8_t* __restrict__ qs,
                                    const std::uint16_t* __restrict__ scales,
                                    const float* __restrict__ x,
                                    float* __restrict__ y, int in_dim,
                                    int out_dim, bool add_to_y,
                                    float relu_clamp) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= out_dim) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float acc[kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) acc[t] = 0.0f;

  const int n_blocks = in_dim >> 5;
  const std::size_t row_base = static_cast<std::size_t>(row) * n_blocks;
  const std::uint16_t* sc_row = scales + row_base;

  if constexpr (kExactT == 1) {
    const int n_halves = in_dim >> 4;
    const uint4* qs_h = reinterpret_cast<const uint4*>(qs + row_base * 32u);
    for (int h = tid; h < n_halves; h += 128) {
      acc[0] += Q8HalfAccum1(qs_h[h], sc_row[h >> 1], x, h << 4);
    }
  } else {
    const int n_quarters = in_dim >> 3;
    const uint2* qs_q = reinterpret_cast<const uint2*>(qs + row_base * 32u);
    for (int q = tid; q < n_quarters; q += 128) {
      Q8QuarterAccumBatch<kExactT, true>(qs_q[q], sc_row[q >> 2], x, kExactT,
                                         in_dim, q << 3, acc);
    }
  }

  __shared__ float s_red[4][kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) {
    const float ws = Wave32Sum(acc[t]);
    if (lane == 0) s_red[wave][t] = ws;
  }
  __syncthreads();
  if (tid < kExactT) {
    float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    if (relu_clamp > 0.0f) sum = ClampedReluSqrDevice(sum, relu_clamp);
    float* dst = y + static_cast<std::size_t>(tid) * out_dim + row;
    *dst = add_to_y ? (*dst + sum) : sum;
  }
}

template <int kExactT>
__launch_bounds__(128, 4) __global__
    void Q8MultiLinearKernel(MultiDenseProj proj, const float* __restrict__ x,
                             int in_dim, int total_rows) {
  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= total_rows) return;

  int m = 0;
  for (; m < proj.count - 1; ++m) {
    if (row < proj.out_dim[m]) break;
    row -= proj.out_dim[m];
  }
  const int n_blocks = in_dim >> 5;
  const std::size_t row_base = static_cast<std::size_t>(row) * n_blocks;
  const std::uint16_t* sc_row = proj.w[m].q8.scales + row_base;
  float* y_base = proj.y[m];
  const int out_dim = proj.out_dim[m];

  float acc[kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) acc[t] = 0.0f;

  if constexpr (kExactT == 1) {
    const int n_halves = in_dim >> 4;
    const uint4* qs_h =
        reinterpret_cast<const uint4*>(proj.w[m].q8.qs + row_base * 32u);
    for (int h = lane; h < n_halves; h += 32) {
      acc[0] += Q8HalfAccum1(qs_h[h], sc_row[h >> 1], x, h << 4);
    }
  } else {
    const int n_quarters = in_dim >> 3;
    const uint2* qs_q =
        reinterpret_cast<const uint2*>(proj.w[m].q8.qs + row_base * 32u);
    for (int q = lane; q < n_quarters; q += 32) {
      Q8QuarterAccumBatch<kExactT, true>(qs_q[q], sc_row[q >> 2], x, kExactT,
                                         in_dim, q << 3, acc);
    }
  }

#pragma unroll
  for (int t = 0; t < kExactT; ++t) {
    const float sum = Wave32Sum(acc[t]);
    if (lane == 0) {
      y_base[static_cast<std::size_t>(t) * out_dim + row] = sum;
    }
  }
}

template <int kMaxT, bool kExact = false>
__launch_bounds__(128, 4) __global__
    void Q4GemvSmallBatchKernel(const std::uint8_t* __restrict__ qs,
                                const std::uint16_t* __restrict__ scales,
                                const float* __restrict__ x,
                                float* __restrict__ y, int n_tokens,
                                int in_dim, int out_dim, bool add_to_y,
                                float relu_clamp) {
  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= out_dim) return;

  float acc[kMaxT];
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) acc[t] = 0.0f;

  const int n_blocks = in_dim >> 5;
  const std::size_t row_base = static_cast<std::size_t>(row) * n_blocks;
  const std::uint16_t* sc_row = scales + row_base;

  if constexpr (kExact && kMaxT == 1) {
    const uint4* qs_b = reinterpret_cast<const uint4*>(qs + row_base * 16u);
    for (int b = lane; b < n_blocks; b += 32) {
      acc[0] += Q4BlockAccum1(qs_b[b], sc_row[b], x, b << 5);
    }
  } else {
    const int n_quarters = in_dim >> 3;
    const std::uint32_t* qs_u32 =
        reinterpret_cast<const std::uint32_t*>(qs + row_base * 16u);
    for (int q = lane; q < n_quarters; q += 32) {
      const int blk = q >> 2;
      const int k_base_lo = (blk << 5) + ((q & 3) << 2);
      Q4QuarterAccumBatch<kMaxT, kExact>(qs_u32[q], sc_row[blk], x, n_tokens,
                                         in_dim, k_base_lo, acc);
    }
  }

#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (kExact || t < n_tokens) {
      float sum = Wave32Sum(acc[t]);
      if (lane == 0) {
        if (relu_clamp > 0.0f) sum = ClampedReluSqrDevice(sum, relu_clamp);
        float* dst = y + static_cast<std::size_t>(t) * out_dim + row;
        *dst = add_to_y ? (*dst + sum) : sum;
      }
    }
  }
}

template <int kExactT>
__launch_bounds__(128, 4) __global__
    void Q4GemvSplitKSmallOutKernel(const std::uint8_t* __restrict__ qs,
                                    const std::uint16_t* __restrict__ scales,
                                    const float* __restrict__ x,
                                    float* __restrict__ y, int in_dim,
                                    int out_dim, bool add_to_y,
                                    float relu_clamp) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= out_dim) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;

  float acc[kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) acc[t] = 0.0f;

  const int n_blocks = in_dim >> 5;
  const std::size_t row_base = static_cast<std::size_t>(row) * n_blocks;
  const std::uint16_t* sc_row = scales + row_base;

  if constexpr (kExactT == 1) {
    const uint4* qs_b = reinterpret_cast<const uint4*>(qs + row_base * 16u);
    for (int b = tid; b < n_blocks; b += 128) {
      acc[0] += Q4BlockAccum1(qs_b[b], sc_row[b], x, b << 5);
    }
  } else {
    const int n_quarters = in_dim >> 3;
    const std::uint32_t* qs_u32 =
        reinterpret_cast<const std::uint32_t*>(qs + row_base * 16u);
    for (int q = tid; q < n_quarters; q += 128) {
      const int blk = q >> 2;
      const int k_base_lo = (blk << 5) + ((q & 3) << 2);
      Q4QuarterAccumBatch<kExactT, true>(qs_u32[q], sc_row[blk], x, kExactT,
                                         in_dim, k_base_lo, acc);
    }
  }

  __shared__ float s_red[4][kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) {
    const float ws = Wave32Sum(acc[t]);
    if (lane == 0) s_red[wave][t] = ws;
  }
  __syncthreads();
  if (tid < kExactT) {
    float sum = s_red[0][tid] + s_red[1][tid] + s_red[2][tid] + s_red[3][tid];
    if (relu_clamp > 0.0f) sum = ClampedReluSqrDevice(sum, relu_clamp);
    float* dst = y + static_cast<std::size_t>(tid) * out_dim + row;
    *dst = add_to_y ? (*dst + sum) : sum;
  }
}

template <int kExactT>
__launch_bounds__(128, 4) __global__
    void Q4MultiLinearKernel(MultiDenseProj proj, const float* __restrict__ x,
                             int in_dim, int total_rows) {
  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= total_rows) return;

  int m = 0;
  for (; m < proj.count - 1; ++m) {
    if (row < proj.out_dim[m]) break;
    row -= proj.out_dim[m];
  }
  const int n_blocks = in_dim >> 5;
  const std::size_t row_base = static_cast<std::size_t>(row) * n_blocks;
  const std::uint16_t* sc_row = proj.w[m].q4.scales + row_base;
  float* y_base = proj.y[m];
  const int out_dim = proj.out_dim[m];

  float acc[kExactT];
#pragma unroll
  for (int t = 0; t < kExactT; ++t) acc[t] = 0.0f;

  if constexpr (kExactT == 1) {
    const uint4* qs_b =
        reinterpret_cast<const uint4*>(proj.w[m].q4.qs + row_base * 16u);
    for (int b = lane; b < n_blocks; b += 32) {
      acc[0] += Q4BlockAccum1(qs_b[b], sc_row[b], x, b << 5);
    }
  } else {
    const int n_quarters = in_dim >> 3;
    const std::uint32_t* qs_u32 =
        reinterpret_cast<const std::uint32_t*>(proj.w[m].q4.qs + row_base * 16u);
    for (int q = lane; q < n_quarters; q += 32) {
      const int blk = q >> 2;
      const int k_base_lo = (blk << 5) + ((q & 3) << 2);
      Q4QuarterAccumBatch<kExactT, true>(qs_u32[q], sc_row[blk], x, kExactT,
                                         in_dim, k_base_lo, acc);
    }
  }

#pragma unroll
  for (int t = 0; t < kExactT; ++t) {
    const float sum = Wave32Sum(acc[t]);
    if (lane == 0) {
      y_base[static_cast<std::size_t>(t) * out_dim + row] = sum;
    }
  }
}

// ---------------- Coalesced Wave32 F32 GEMV ----------------

template <int kMaxT, bool kExact = false>
__launch_bounds__(128, 4) __global__
    void F32GemvSmallBatchKernel(const float* __restrict__ w,
                                 const float* __restrict__ x,
                                 float* __restrict__ y, int n_tokens,
                                 int in_dim, int out_dim, bool add_to_y) {
  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= out_dim) return;

  float acc[kMaxT];
#pragma unroll
  for (int t = 0; t < kMaxT; ++t) acc[t] = 0.0f;

  const float* w_row =
      w + static_cast<std::size_t>(row) * static_cast<std::size_t>(in_dim);
  const int vec_iters = in_dim >> 2;
  const float4* w_vec = reinterpret_cast<const float4*>(w_row);

  for (int v = lane; v < vec_iters; v += 32) {
    const float4 wv = w_vec[v];
    const int k_base = v << 2;
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
      if (kExact || t < n_tokens) {
        const float4 xv = *reinterpret_cast<const float4*>(
            x + static_cast<std::size_t>(t) * in_dim + k_base);
        acc[t] = fmaf(wv.x, xv.x, acc[t]);
        acc[t] = fmaf(wv.y, xv.y, acc[t]);
        acc[t] = fmaf(wv.z, xv.z, acc[t]);
        acc[t] = fmaf(wv.w, xv.w, acc[t]);
      }
    }
  }

  for (int k = (vec_iters << 2) + lane; k < in_dim; k += 32) {
    const float wk = w_row[k];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
      if (kExact || t < n_tokens) {
        acc[t] = fmaf(wk, x[static_cast<std::size_t>(t) * in_dim + k], acc[t]);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < kMaxT; ++t) {
    if (kExact || t < n_tokens) {
      const float sum = Wave32Sum(acc[t]);
      if (lane == 0) {
        float* dst = y + static_cast<std::size_t>(t) * out_dim + row;
        *dst = add_to_y ? (*dst + sum) : sum;
      }
    }
  }
}

// ---------------- MXFP4 SoA Dot-Product Helper ----------------
// Computes dot product of one 32-element MXFP4 block (16 bytes qs + 1 byte scale)
// with 32 consecutive floats from x_blk.
// Split-half packing: low nibble -> elements 0..15, high nibble -> elements 16..31.
__device__ __forceinline__ float Mxfp4BlockDot(const uint4 qs_u4,
                                               std::uint8_t scale_e,
                                               const float* __restrict__ x_blk) {
  const std::uint32_t words[4] = {qs_u4.x, qs_u4.y, qs_u4.z, qs_u4.w};
  float sum = 0.0f;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const std::uint32_t packed = words[w];
    const float4 xl = *reinterpret_cast<const float4*>(x_blk + w * 4);
    const float4 xh = *reinterpret_cast<const float4*>(x_blk + 16 + w * 4);

    const std::uint32_t b0 = packed & 0xffu;
    const std::uint32_t b1 = (packed >> 8) & 0xffu;
    const std::uint32_t b2 = (packed >> 16) & 0xffu;
    const std::uint32_t b3 = (packed >> 24) & 0xffu;

    sum = fmaf(DecodeMxfp4Nibble(b0 & 0x0fu), xl.x, sum);
    sum = fmaf(DecodeMxfp4Nibble(b1 & 0x0fu), xl.y, sum);
    sum = fmaf(DecodeMxfp4Nibble(b2 & 0x0fu), xl.z, sum);
    sum = fmaf(DecodeMxfp4Nibble(b3 & 0x0fu), xl.w, sum);

    sum = fmaf(DecodeMxfp4Nibble(b0 >> 4), xh.x, sum);
    sum = fmaf(DecodeMxfp4Nibble(b1 >> 4), xh.y, sum);
    sum = fmaf(DecodeMxfp4Nibble(b2 >> 4), xh.z, sum);
    sum = fmaf(DecodeMxfp4Nibble(b3 >> 4), xh.w, sum);
  }
  return sum * E8M0ToFp32Half(scale_e);
}

// ---------------- Direct MXFP4 MoE Up + ClampedReluSqr (Decode N=1) ----------------
// Grid: (ceil(n_ff_exp / 4), n_tokens * top_k)
// 128 threads (4 waves) -> 4 output rows per block.
// For d_latent = 768 -> 24 blocks of 32 elements: lanes 0..23 each handle 1 block!
__launch_bounds__(128, 4) __global__
    void Mxfp4MoeUpActKernel(const float* __restrict__ latent,
                             const std::uint8_t* __restrict__ qs_all,
                             const std::uint8_t* __restrict__ sc_all,
                             const std::int32_t* __restrict__ topk_ids,
                             float* __restrict__ mid_out, int n_tokens,
                             int top_k, int d_latent, int n_ff_exp,
                             float clamp_limit) {
  const int pair = static_cast<int>(blockIdx.y);
  const int t = pair / top_k;
  if (t >= n_tokens) return;
  const int expert = topk_ids[pair];

  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= n_ff_exp) return;

  const int n_blocks = d_latent >> 5;  // 768 / 32 = 24
  const std::size_t row_blocks =
      (static_cast<std::size_t>(expert) * static_cast<std::size_t>(n_ff_exp) +
       static_cast<std::size_t>(row)) *
      static_cast<std::size_t>(n_blocks);

  const uint4* qs_row =
      reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
  const std::uint8_t* sc_row = sc_all + row_blocks;
  const float* x_row = latent + static_cast<std::size_t>(t) * d_latent;

  float acc = 0.0f;
  for (int b = lane; b < n_blocks; b += 32) {
    acc += Mxfp4BlockDot(qs_row[b], sc_row[b], x_row + (b << 5));
  }
  const float sum = Wave32Sum(acc);
  if (lane == 0) {
    mid_out[static_cast<std::size_t>(pair) * n_ff_exp + row] =
        ClampedReluSqrDevice(sum, clamp_limit);
  }
}

// ---------------- Direct MXFP4 MoE Down + Weighted Sum across top_k ----------------
// Grid: (ceil(d_latent / kRowsPerBlock), n_tokens)
// For n_tokens == 1 uses kRowsPerBlock = 2 (64 threads -> 384 blocks, 9.6 blocks/CU)!
template <int kRowsPerBlock>
__launch_bounds__(kRowsPerBlock * 32, 4) __global__
    void Mxfp4MoeDownAccumKernel(const float* __restrict__ mid_in,
                                 const std::uint8_t* __restrict__ qs_all,
                                 const std::uint8_t* __restrict__ sc_all,
                                 const std::int32_t* __restrict__ topk_ids,
                                 const float* __restrict__ topk_weights,
                                 float* __restrict__ latent_out, int n_tokens,
                                 int top_k, int d_latent, int n_ff_exp) {
  const int t = static_cast<int>(blockIdx.y);
  if (t >= n_tokens) return;

  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * kRowsPerBlock + wave_id;
  if (row >= d_latent) return;

  const int n_blocks = n_ff_exp >> 5;  // 4096 / 32 = 128
  float total = 0.0f;

  for (int k = 0; k < top_k; ++k) {
    const int pair = t * top_k + k;
    const int expert = topk_ids[pair];
    const float wt = topk_weights[pair];
    const std::size_t row_blocks =
        (static_cast<std::size_t>(expert) * static_cast<std::size_t>(d_latent) +
         static_cast<std::size_t>(row)) *
        static_cast<std::size_t>(n_blocks);
    const uint4* qs_row =
        reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
    const std::uint8_t* sc_row = sc_all + row_blocks;
    const float* m_row =
        mid_in + static_cast<std::size_t>(pair) * static_cast<std::size_t>(n_ff_exp);

    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
      acc += Mxfp4BlockDot(qs_row[b], sc_row[b], m_row + (b << 5));
    }
    total = fmaf(wt, acc, total);
  }

  const float sum = Wave32Sum(total);
  if (lane == 0) {
    latent_out[static_cast<std::size_t>(t) * d_latent + row] = sum;
  }
}

// ---------------- Small-Batch (2..8 tokens) Expert-Dedup MXFP4 MoE ----------------
// Groups <= 80 (tok, k) pairs by unique expert in 1 block of LDS (zero hipMemsetAsync,
// zero atomicAdd, 100% deterministic!) so MTP verify loads each duplicate expert ONCE!
constexpr int kMaxSmallPairs = 80;

__global__ void MoeSmallBatchGroupKernel(
    const std::int32_t* __restrict__ topk_ids,
    std::int32_t* __restrict__ active_experts,
    std::int32_t* __restrict__ group_offsets,
    std::int32_t* __restrict__ sorted_pairs, int total_pairs) {
  __shared__ std::int32_t s_exp[kMaxSmallPairs];
  __shared__ std::uint8_t s_used[kMaxSmallPairs];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < total_pairs) {
    s_exp[tid] = topk_ids[tid];
    s_used[tid] = 0;
  }
  __syncthreads();

  if (tid == 0) {
    int n_active = 0;
    int out_pos = 0;
    for (int i = 0; i < total_pairs; ++i) {
      if (s_used[i]) continue;
      const int e = s_exp[i];
      active_experts[n_active] = e;
      group_offsets[n_active] = out_pos;
      for (int j = i; j < total_pairs; ++j) {
        if (!s_used[j] && s_exp[j] == e) {
          s_used[j] = 1;
          sorted_pairs[out_pos++] = j;
        }
      }
      ++n_active;
    }
    group_offsets[n_active] = out_pos;
    // Store n_active in fixed slot total_pairs + 1 (always <= 81).
    group_offsets[total_pairs + 1] = n_active;
  }
}

template <int kMaxCnt>
__launch_bounds__(128, 4) __global__
    void Mxfp4MoeSmallGroupUpActKernel(
        const float* __restrict__ latent,
        const std::uint8_t* __restrict__ qs_all,
        const std::uint8_t* __restrict__ sc_all,
        const std::int32_t* __restrict__ active_experts,
        const std::int32_t* __restrict__ group_offsets,
        const std::int32_t* __restrict__ sorted_pairs,
        float* __restrict__ mid_out, int total_pairs, int top_k, int d_latent,
        int n_ff_exp, float clamp_limit) {
  const int g = static_cast<int>(blockIdx.y);
  const int n_active = group_offsets[total_pairs + 1];
  if (g >= n_active) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= n_ff_exp) return;

  const int expert = active_experts[g];
  const int start = group_offsets[g];
  const int end = group_offsets[g + 1];
  const int cnt = min(kMaxCnt, end - start);

  const int n_blocks = d_latent >> 5;
  const std::size_t row_blocks =
      (static_cast<std::size_t>(expert) * static_cast<std::size_t>(n_ff_exp) +
       static_cast<std::size_t>(row)) *
      static_cast<std::size_t>(n_blocks);
  const uint4* qs_row =
      reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
  const std::uint8_t* sc_row = sc_all + row_blocks;

  if (cnt == 1) {
    const int p0 = sorted_pairs[start];
    const float* x0 =
        latent + static_cast<std::size_t>(p0 / top_k) * d_latent;
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
      acc += Mxfp4BlockDot(qs_row[b], sc_row[b], x0 + (b << 5));
    }
    const float sum = Wave32Sum(acc);
    if (lane == 0) {
      mid_out[static_cast<std::size_t>(p0) * n_ff_exp + row] =
          ClampedReluSqrDevice(sum, clamp_limit);
    }
    return;
  }

  if (cnt == 2) {
    const int p0 = sorted_pairs[start];
    const int p1 = sorted_pairs[start + 1];
    const float* x0 =
        latent + static_cast<std::size_t>(p0 / top_k) * d_latent;
    const float* x1 =
        latent + static_cast<std::size_t>(p1 / top_k) * d_latent;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
      const uint4 qv = qs_row[b];
      const std::uint8_t sc = sc_row[b];
      const int off = b << 5;
      a0 += Mxfp4BlockDot(qv, sc, x0 + off);
      a1 += Mxfp4BlockDot(qv, sc, x1 + off);
    }
    const float s0 = Wave32Sum(a0);
    const float s1 = Wave32Sum(a1);
    if (lane == 0) {
      mid_out[static_cast<std::size_t>(p0) * n_ff_exp + row] =
          ClampedReluSqrDevice(s0, clamp_limit);
      mid_out[static_cast<std::size_t>(p1) * n_ff_exp + row] =
          ClampedReluSqrDevice(s1, clamp_limit);
    }
    return;
  }

  __shared__ int sPair[kMaxCnt];
  __shared__ int sTok[kMaxCnt];
  if (tid < cnt) {
    const int p = sorted_pairs[start + tid];
    sPair[tid] = p;
    sTok[tid] = p / top_k;
  }
  __syncthreads();

  float acc[kMaxCnt];
#pragma unroll
  for (int c = 0; c < kMaxCnt; ++c) acc[c] = 0.0f;

  for (int b = lane; b < n_blocks; b += 32) {
    const uint4 qv = qs_row[b];
    const std::uint8_t sc = sc_row[b];
    const int off = b << 5;
#pragma unroll
    for (int c = 0; c < kMaxCnt; ++c) {
      if (c < cnt) {
        const float* xb =
            latent + static_cast<std::size_t>(sTok[c]) * d_latent + off;
        acc[c] += Mxfp4BlockDot(qv, sc, xb);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kMaxCnt; ++c) {
    if (c < cnt) {
      const float sum = Wave32Sum(acc[c]);
      if (lane == 0) {
        mid_out[static_cast<std::size_t>(sPair[c]) * n_ff_exp + row] =
            ClampedReluSqrDevice(sum, clamp_limit);
      }
    }
  }
}

template <int kMaxCnt>
__launch_bounds__(128, 4) __global__
    void Mxfp4MoeSmallGroupDownKernel(
        const float* __restrict__ mid_in,
        const std::uint8_t* __restrict__ qs_all,
        const std::uint8_t* __restrict__ sc_all,
        const std::int32_t* __restrict__ active_experts,
        const std::int32_t* __restrict__ group_offsets,
        const std::int32_t* __restrict__ sorted_pairs,
        const float* __restrict__ topk_weights, float* __restrict__ latent_out,
        int total_pairs, int top_k, int d_latent, int n_ff_exp) {
  const int g = static_cast<int>(blockIdx.y);
  const int n_active = group_offsets[total_pairs + 1];
  if (g >= n_active) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= d_latent) return;

  const int expert = active_experts[g];
  const int start = group_offsets[g];
  const int end = group_offsets[g + 1];
  const int cnt = min(kMaxCnt, end - start);

  const int n_blocks = n_ff_exp >> 5;  // 128
  const std::size_t row_blocks =
      (static_cast<std::size_t>(expert) * static_cast<std::size_t>(d_latent) +
       static_cast<std::size_t>(row)) *
      static_cast<std::size_t>(n_blocks);
  const uint4* qs_row =
      reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
  const std::uint8_t* sc_row = sc_all + row_blocks;

  if (cnt == 1) {
    const int p0 = sorted_pairs[start];
    const float* m0 = mid_in + static_cast<std::size_t>(p0) * n_ff_exp;
    float acc = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
      acc += Mxfp4BlockDot(qs_row[b], sc_row[b], m0 + (b << 5));
    }
    const float sum = Wave32Sum(acc);
    if (lane == 0) {
      atomicAdd(&latent_out[static_cast<std::size_t>(p0 / top_k) * d_latent + row],
                topk_weights[p0] * sum);
    }
    return;
  }

  if (cnt == 2) {
    const int p0 = sorted_pairs[start];
    const int p1 = sorted_pairs[start + 1];
    const float* m0 = mid_in + static_cast<std::size_t>(p0) * n_ff_exp;
    const float* m1 = mid_in + static_cast<std::size_t>(p1) * n_ff_exp;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = lane; b < n_blocks; b += 32) {
      const uint4 qv = qs_row[b];
      const std::uint8_t sc = sc_row[b];
      const int off = b << 5;
      a0 += Mxfp4BlockDot(qv, sc, m0 + off);
      a1 += Mxfp4BlockDot(qv, sc, m1 + off);
    }
    const float s0 = Wave32Sum(a0);
    const float s1 = Wave32Sum(a1);
    if (lane == 0) {
      atomicAdd(&latent_out[static_cast<std::size_t>(p0 / top_k) * d_latent + row],
                topk_weights[p0] * s0);
      atomicAdd(&latent_out[static_cast<std::size_t>(p1 / top_k) * d_latent + row],
                topk_weights[p1] * s1);
    }
    return;
  }

  __shared__ int sPair[kMaxCnt];
  __shared__ float sWt[kMaxCnt];
  if (tid < cnt) {
    const int p = sorted_pairs[start + tid];
    sPair[tid] = p;
    sWt[tid] = topk_weights[p];
  }
  __syncthreads();

  float acc[kMaxCnt];
#pragma unroll
  for (int c = 0; c < kMaxCnt; ++c) acc[c] = 0.0f;

  for (int b = lane; b < n_blocks; b += 32) {
    const uint4 qv = qs_row[b];
    const std::uint8_t sc = sc_row[b];
    const int off = b << 5;
#pragma unroll
    for (int c = 0; c < kMaxCnt; ++c) {
      if (c < cnt) {
        const float* mb =
            mid_in + static_cast<std::size_t>(sPair[c]) * n_ff_exp + off;
        acc[c] += Mxfp4BlockDot(qv, sc, mb);
      }
    }
  }

#pragma unroll
  for (int c = 0; c < kMaxCnt; ++c) {
    if (c < cnt) {
      const float sum = Wave32Sum(acc[c]);
      if (lane == 0) {
        atomicAdd(
            &latent_out[static_cast<std::size_t>(sPair[c] / top_k) * d_latent +
                        row],
            sWt[c] * sum);
      }
    }
  }
}

// ---------------- Grouped MXFP4 MoE for Prefill (Multi-Token Weight Reuse!) ----------------
// Step 1: Count pairs per expert.
__global__ void MoeCountExpertsKernel(const std::int32_t* __restrict__ topk_ids,
                                      std::int32_t* __restrict__ counts,
                                      int total_pairs, int n_experts) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total_pairs) {
    const int e = topk_ids[idx];
    if (e >= 0 && e < n_experts) {
      atomicAdd(&counts[e], 1);
    }
  }
}

// Step 2: Single-block prefix sum over n_experts (<= 512) -> expert_offsets[n_experts+1],
// also resets counts[e] = expert_offsets[e] for scatter.
__global__ void MoePrefixSumKernel(std::int32_t* __restrict__ counts,
                                   std::int32_t* __restrict__ offsets,
                                   int n_experts) {
  if (threadIdx.x == 0) {
    int sum = 0;
    for (int e = 0; e < n_experts; ++e) {
      offsets[e] = sum;
      const int c = counts[e];
      counts[e] = sum;  // reused as write cursor
      sum += c;
    }
    offsets[n_experts] = sum;
  }
}

// Step 3: Scatter pair indices into expert-contiguous order.
__global__ void MoeScatterPairsKernel(const std::int32_t* __restrict__ topk_ids,
                                      std::int32_t* __restrict__ write_cursors,
                                      std::int32_t* __restrict__ sorted_pairs,
                                      int total_pairs, int n_experts) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total_pairs) {
    const int e = topk_ids[idx];
    if (e >= 0 && e < n_experts) {
      const int dst = atomicAdd(&write_cursors[e], 1);
      sorted_pairs[dst] = idx;
    }
  }
}

// Step 4: Grouped MXFP4 Up + ClampedReluSqr.
// Grid: (ceil(n_ff_exp / 4), n_experts)
// Each block loads one MXFP4 weight row ONCE per tile of up to 8 tokens routed to expert `e`!
constexpr int kGroupTileT = 8;

__launch_bounds__(128, 4) __global__
    void Mxfp4MoeGroupedUpActKernel(const float* __restrict__ latent,
                                    const std::uint8_t* __restrict__ qs_all,
                                    const std::uint8_t* __restrict__ sc_all,
                                    const std::int32_t* __restrict__ offsets,
                                    const std::int32_t* __restrict__ sorted_pairs,
                                    float* __restrict__ mid_out, int top_k,
                                    int d_latent, int n_ff_exp,
                                    float clamp_limit) {
  const int expert = static_cast<int>(blockIdx.y);
  const int start = offsets[expert];
  const int end = offsets[expert + 1];
  if (start >= end) return;

  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= n_ff_exp) return;

  const int n_blocks = d_latent >> 5;  // 24
  const std::size_t row_blocks =
      (static_cast<std::size_t>(expert) * static_cast<std::size_t>(n_ff_exp) +
       static_cast<std::size_t>(row)) *
      static_cast<std::size_t>(n_blocks);
  const uint4* qs_row =
      reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
  const std::uint8_t* sc_row = sc_all + row_blocks;

  // Since n_blocks = 24 <= 32, lanes 0..23 can hold their ENTIRE MXFP4 block in registers
  // across ALL tokens routed to this expert!! ZERO repeated HBM reads!!
  uint4 cached_qs{0, 0, 0, 0};
  std::uint8_t cached_sc = 0;
  const bool active_lane = (lane < n_blocks);
  if (n_blocks <= 32 && active_lane) {
    cached_qs = qs_row[lane];
    cached_sc = sc_row[lane];
  }

  for (int base = start; base < end; base += kGroupTileT) {
    const int count = min(kGroupTileT, end - base);
    int tok_ids[kGroupTileT];
    int pair_ids[kGroupTileT];
    float acc[kGroupTileT];
#pragma unroll
    for (int i = 0; i < kGroupTileT; ++i) {
      acc[i] = 0.0f;
      if (i < count) {
        const int p = sorted_pairs[base + i];
        pair_ids[i] = p;
        tok_ids[i] = p / top_k;
      } else {
        pair_ids[i] = 0;
        tok_ids[i] = 0;
      }
    }

    if (n_blocks <= 32) {
      if (active_lane) {
#pragma unroll
        for (int i = 0; i < kGroupTileT; ++i) {
          if (i < count) {
            const float* x_blk =
                latent + static_cast<std::size_t>(tok_ids[i]) * d_latent +
                (lane << 5);
            acc[i] = Mxfp4BlockDot(cached_qs, cached_sc, x_blk);
          }
        }
      }
    } else {
      for (int b = lane; b < n_blocks; b += 32) {
        const uint4 qv = qs_row[b];
        const std::uint8_t sv = sc_row[b];
#pragma unroll
        for (int i = 0; i < kGroupTileT; ++i) {
          if (i < count) {
            const float* x_blk =
                latent + static_cast<std::size_t>(tok_ids[i]) * d_latent +
                (b << 5);
            acc[i] += Mxfp4BlockDot(qv, sv, x_blk);
          }
        }
      }
    }

#pragma unroll
    for (int i = 0; i < kGroupTileT; ++i) {
      if (i < count) {
        const float sum = Wave32Sum(acc[i]);
        if (lane == 0) {
          mid_out[static_cast<std::size_t>(pair_ids[i]) * n_ff_exp + row] =
              ClampedReluSqrDevice(sum, clamp_limit);
        }
      }
    }
  }
}

// Step 5: Grouped MXFP4 Down + atomicAdd weighted output into latent_out[tok, row].
// Grid: (ceil(d_latent / 4), n_experts)
// Loads each MXFP4 down weight block ONCE per tile of 8 tokens!
__launch_bounds__(128, 4) __global__
    void Mxfp4MoeGroupedDownKernel(const float* __restrict__ mid_in,
                                   const std::uint8_t* __restrict__ qs_all,
                                   const std::uint8_t* __restrict__ sc_all,
                                   const std::int32_t* __restrict__ offsets,
                                   const std::int32_t* __restrict__ sorted_pairs,
                                   const float* __restrict__ topk_weights,
                                   float* __restrict__ latent_out, int top_k,
                                   int d_latent, int n_ff_exp) {
  const int expert = static_cast<int>(blockIdx.y);
  const int start = offsets[expert];
  const int end = offsets[expert + 1];
  if (start >= end) return;

  const int wave_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
  if (row >= d_latent) return;

  const int n_blocks = n_ff_exp >> 5;  // 128
  const std::size_t row_blocks =
      (static_cast<std::size_t>(expert) * static_cast<std::size_t>(d_latent) +
       static_cast<std::size_t>(row)) *
      static_cast<std::size_t>(n_blocks);
  const uint4* qs_row =
      reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
  const std::uint8_t* sc_row = sc_all + row_blocks;

  for (int base = start; base < end; base += kGroupTileT) {
    const int count = min(kGroupTileT, end - base);
    int pair_ids[kGroupTileT];
    float acc[kGroupTileT];
#pragma unroll
    for (int i = 0; i < kGroupTileT; ++i) {
      acc[i] = 0.0f;
      pair_ids[i] = (i < count) ? sorted_pairs[base + i] : 0;
    }

    for (int b = lane; b < n_blocks; b += 32) {
      const uint4 qv = qs_row[b];
      const std::uint8_t sv = sc_row[b];
#pragma unroll
      for (int i = 0; i < kGroupTileT; ++i) {
        if (i < count) {
          const float* m_blk =
              mid_in + static_cast<std::size_t>(pair_ids[i]) * n_ff_exp +
              (b << 5);
          acc[i] += Mxfp4BlockDot(qv, sv, m_blk);
        }
      }
    }

#pragma unroll
    for (int i = 0; i < kGroupTileT; ++i) {
      if (i < count) {
        const float sum = Wave32Sum(acc[i]);
        if (lane == 0) {
          const int p = pair_ids[i];
          const int t = p / top_k;
          const float wt = topk_weights[p];
          atomicAdd(&latent_out[static_cast<std::size_t>(t) * d_latent + row],
                    wt * sum);
        }
      }
    }
  }
}

// ---------------- Block 3A: int8 + v_dot4 MXFP4 MoE (N=1..8) ----------------
__device__ __forceinline__ int Sudot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
  (void)a;
  (void)b;
  return c;
#endif
}

__device__ __forceinline__ int Mxfp4Table4(std::uint32_t w, int sh) {
#if defined(__HIP_DEVICE_COMPILE__)
  constexpr std::uint32_t kT0 = 0x03020100u;  // {0, 1, 2, 3}
  constexpr std::uint32_t kT1 = 0x0C080604u;  // {4, 6, 8, 12}
  constexpr std::uint32_t kT2 = 0xFDFEFF00u;  // {0, -1, -2, -3}
  constexpr std::uint32_t kT3 = 0xF4F8FAFCu;  // {-4, -6, -8, -12}
  const std::uint32_t n = (w >> sh) & 0x0F0F0F0Fu;
  const std::uint32_t sel = n & 0x07070707u;
  const std::uint32_t lo = __builtin_amdgcn_perm(kT1, kT0, sel);
  const std::uint32_t hi = __builtin_amdgcn_perm(kT3, kT2, sel);
  const std::uint32_t m = ((n >> 3) & 0x01010101u) * 0xFFu;
  return static_cast<int>((hi & m) | (lo & ~m));
#else
  (void)w;
  (void)sh;
  return 0;
#endif
}

__device__ __forceinline__ float Mxfp4Q8BlockDot(uint4 qv, std::uint8_t sc,
                                                 const int4* __restrict__ xq_blk,
                                                 float xd) {
  const int4 xa = xq_blk[0];
  const int4 xb = xq_blk[1];
  int idot = 0;
  idot = Sudot4(Mxfp4Table4(qv.x, 0), xa.x, idot);
  idot = Sudot4(Mxfp4Table4(qv.y, 0), xa.y, idot);
  idot = Sudot4(Mxfp4Table4(qv.z, 0), xa.z, idot);
  idot = Sudot4(Mxfp4Table4(qv.w, 0), xa.w, idot);
  idot = Sudot4(Mxfp4Table4(qv.x, 4), xb.x, idot);
  idot = Sudot4(Mxfp4Table4(qv.y, 4), xb.y, idot);
  idot = Sudot4(Mxfp4Table4(qv.z, 4), xb.z, idot);
  idot = Sudot4(Mxfp4Table4(qv.w, 4), xb.w, idot);
  return xd * E8M0ToFp32Half(sc) * static_cast<float>(idot);
}

__device__ __forceinline__ void WaveRoundQ8(float v, int lane,
                                            std::int8_t* __restrict__ q_blk,
                                            float* __restrict__ d_blk) {
  if (__any(isnan(v))) {
    q_blk[lane] = 0;
    if (lane == 0) *d_blk = __builtin_nanf("");
    return;
  }
  float amax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, off, 32));
  }
  const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
  int q = static_cast<int>(rintf(v * inv));
  q = min(127, max(-127, q));
  q_blk[lane] = static_cast<std::int8_t>(q);
  if (lane == 0) *d_blk = amax / 127.0f;
}

__launch_bounds__(256) __global__
    void RoundF32ToQ8Kernel(const float* __restrict__ x,
                            std::int8_t* __restrict__ q,
                            float* __restrict__ d, int n_rows, int cols) {
  const int n_blocks = cols >> 5;
  const int blk = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (blk >= n_rows * n_blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int r = blk / n_blocks;
  const int s = blk % n_blocks;
  const float v = x[static_cast<std::size_t>(r) * cols + (s << 5) + lane];
  WaveRoundQ8(v, lane, q + static_cast<std::size_t>(r) * cols + (s << 5),
              d + static_cast<std::size_t>(r) * n_blocks + s);
}

__global__ void MoeSmallBatchGroupByCountKernel(
    const std::int32_t* __restrict__ topk_ids,
    std::int32_t* __restrict__ active_and_counts,
    std::int32_t* __restrict__ group_offsets,
    std::int32_t* __restrict__ sorted_pairs, int total_pairs) {
  __shared__ std::int32_t s_exp[kMaxSmallPairs];
  __shared__ std::uint8_t s_used[kMaxSmallPairs];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < total_pairs) {
    s_exp[tid] = topk_ids[tid];
    s_used[tid] = 0;
  }
  __syncthreads();

  if (tid == 0) {
    int n_active = 0;
    int out_pos = 0;
    for (int i = 0; i < total_pairs; ++i) {
      if (s_used[i]) continue;
      const int e = s_exp[i];
      active_and_counts[n_active] = e;
      group_offsets[n_active] = out_pos;
      int cnt = 0;
      for (int j = i; j < total_pairs; ++j) {
        if (!s_used[j] && s_exp[j] == e) {
          s_used[j] = 1;
          sorted_pairs[out_pos++] = j;
          ++cnt;
        }
      }
      active_and_counts[kMaxSmallPairs + n_active] = cnt;
      ++n_active;
    }
    group_offsets[n_active] = out_pos;
    group_offsets[total_pairs + 1] = n_active;
  }
}

__launch_bounds__(256, 2) __global__
    void Mxfp4MoeQ8UpAct1Kernel(const std::int8_t* __restrict__ xq,
                                const float* __restrict__ xd,
                                const std::uint8_t* __restrict__ qs_all,
                                const std::uint8_t* __restrict__ sc_all,
                                const std::int32_t* __restrict__ topk_ids,
                                std::int8_t* __restrict__ mid_q8,
                                float* __restrict__ mid_q8_d, int d_latent,
                                int n_ff_exp, float clamp_limit) {
  const int pair = static_cast<int>(blockIdx.y);
  const int expert = topk_ids[pair];
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int row_in_blk = wave * 4 + (lane >> 3);
  const int ll = lane & 7;
  const int row = static_cast<int>(blockIdx.x) * 32 + row_in_blk;

  const int n_blocks = d_latent >> 5;
  const std::size_t row_blocks =
      (static_cast<std::size_t>(expert) * static_cast<std::size_t>(n_ff_exp) +
       static_cast<std::size_t>(row)) *
      static_cast<std::size_t>(n_blocks);
  const auto* qs_row =
      reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
  const std::uint8_t* sc_row = sc_all + row_blocks;

  float acc = 0.0f;
  if (row < n_ff_exp) {
    for (int b = ll; b < n_blocks; b += 8) {
      const auto* xq_blk = reinterpret_cast<const int4*>(xq + (b << 5));
      acc += Mxfp4Q8BlockDot(qs_row[b], sc_row[b], xq_blk, xd[b]);
    }
  }
  acc += __shfl_xor(acc, 4, 32);
  acc += __shfl_xor(acc, 2, 32);
  acc += __shfl_xor(acc, 1, 32);

  __shared__ float s_mid[32];
  if (ll == 0) {
    s_mid[row_in_blk] =
        (row < n_ff_exp) ? ClampedReluSqrDevice(acc, clamp_limit) : 0.0f;
  }
  __syncthreads();
  if (wave == 0) {
    WaveRoundQ8(
        s_mid[lane], lane,
        mid_q8 + static_cast<std::size_t>(pair) * n_ff_exp +
            static_cast<int>(blockIdx.x) * 32,
        mid_q8_d + static_cast<std::size_t>(pair) * (n_ff_exp >> 5) +
            static_cast<int>(blockIdx.x));
  }
}

template <int kNT>
__launch_bounds__(256) __global__
    void Mxfp4MoeQ8UpActBucketKernel(
        const std::int8_t* __restrict__ xq, const float* __restrict__ xd,
        const std::uint8_t* __restrict__ qs_all,
        const std::uint8_t* __restrict__ sc_all,
        const std::int32_t* __restrict__ active_and_counts,
        const std::int32_t* __restrict__ group_offsets,
        const std::int32_t* __restrict__ sorted_pairs,
        std::int8_t* __restrict__ mid_q8, float* __restrict__ mid_q8_d,
        int total_pairs, int top_k, int d_latent, int n_ff_exp,
        float clamp_limit, int lo, int hi) {
  const int g = static_cast<int>(blockIdx.y);
  const int n_active = group_offsets[total_pairs + 1];
  if (g >= n_active) return;
  const int cnt = active_and_counts[kMaxSmallPairs + g];
  if (cnt <= lo || cnt > hi) return;

  const int expert = active_and_counts[g];
  const int start = group_offsets[g];
  int toks[kNT];
#pragma unroll
  for (int c = 0; c < kNT; ++c) {
    const int idx = (c < cnt) ? c : (cnt - 1);
    toks[c] = sorted_pairs[start + idx] / top_k;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int row_in_blk = wave * 4 + (lane >> 3);
  const int ll = lane & 7;
  const int row = static_cast<int>(blockIdx.x) * 32 + row_in_blk;

  const int n_blocks = d_latent >> 5;
  const std::size_t row_blocks =
      (static_cast<std::size_t>(expert) * static_cast<std::size_t>(n_ff_exp) +
       static_cast<std::size_t>(row)) *
      static_cast<std::size_t>(n_blocks);
  const auto* qs_row =
      reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
  const std::uint8_t* sc_row = sc_all + row_blocks;

  float acc[kNT];
#pragma unroll
  for (int c = 0; c < kNT; ++c) acc[c] = 0.0f;

  if (row < n_ff_exp) {
    for (int b = ll; b < n_blocks; b += 8) {
      const uint4 qv = qs_row[b];
      const std::uint8_t sc = sc_row[b];
#pragma unroll
      for (int c = 0; c < kNT; ++c) {
        const auto* xq_blk = reinterpret_cast<const int4*>(
            xq + static_cast<std::size_t>(toks[c]) * d_latent + (b << 5));
        const float xdv = xd[static_cast<std::size_t>(toks[c]) * n_blocks + b];
        acc[c] += Mxfp4Q8BlockDot(qv, sc, xq_blk, xdv);
      }
    }
  }

  __shared__ float s_mid[kNT][32];
#pragma unroll
  for (int c = 0; c < kNT; ++c) {
    float v = acc[c];
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    if (ll == 0 && c < cnt) {
      s_mid[c][row_in_blk] =
          (row < n_ff_exp) ? ClampedReluSqrDevice(v, clamp_limit) : 0.0f;
    }
  }
  __syncthreads();
  if (wave < cnt) {
    const int pair = sorted_pairs[start + wave];
    WaveRoundQ8(
        s_mid[wave][lane], lane,
        mid_q8 + static_cast<std::size_t>(pair) * n_ff_exp +
            static_cast<int>(blockIdx.x) * 32,
        mid_q8_d + static_cast<std::size_t>(pair) * (n_ff_exp >> 5) +
            static_cast<int>(blockIdx.x));
  }
}

__launch_bounds__(128, 4) __global__
    void Mxfp4MoeQ8Down1Kernel(const std::int8_t* __restrict__ mid_q8,
                               const float* __restrict__ mid_q8_d,
                               const std::uint8_t* __restrict__ qs_all,
                               const std::uint8_t* __restrict__ sc_all,
                               const std::int32_t* __restrict__ topk_ids,
                               float* __restrict__ down_tmp, int d_latent,
                               int n_ff_exp) {
  const int pair = static_cast<int>(blockIdx.y);
  const int expert = topk_ids[pair];
  const int wave = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * 4 + wave;
  if (row >= d_latent) return;

  const int n_blocks = n_ff_exp >> 5;
  const std::size_t row_blocks =
      (static_cast<std::size_t>(expert) * static_cast<std::size_t>(d_latent) +
       static_cast<std::size_t>(row)) *
      static_cast<std::size_t>(n_blocks);
  const auto* qs_row =
      reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
  const std::uint8_t* sc_row = sc_all + row_blocks;
  const std::int8_t* mq = mid_q8 + static_cast<std::size_t>(pair) * n_ff_exp;
  const float* md = mid_q8_d + static_cast<std::size_t>(pair) * n_blocks;

  float acc = 0.0f;
  for (int b = lane; b < n_blocks; b += 32) {
    const auto* mq_blk = reinterpret_cast<const int4*>(mq + (b << 5));
    acc += Mxfp4Q8BlockDot(qs_row[b], sc_row[b], mq_blk, md[b]);
  }
  const float sum = Wave32Sum(acc);
  if (lane == 0) {
    down_tmp[static_cast<std::size_t>(pair) * d_latent + row] = sum;
  }
}

template <int kNT>
__launch_bounds__(128) __global__
    void Mxfp4MoeQ8DownBucketKernel(
        const std::int8_t* __restrict__ mid_q8,
        const float* __restrict__ mid_q8_d,
        const std::uint8_t* __restrict__ qs_all,
        const std::uint8_t* __restrict__ sc_all,
        const std::int32_t* __restrict__ active_and_counts,
        const std::int32_t* __restrict__ group_offsets,
        const std::int32_t* __restrict__ sorted_pairs,
        float* __restrict__ down_tmp, int total_pairs, int d_latent,
        int n_ff_exp, int lo, int hi) {
  const int g = static_cast<int>(blockIdx.y);
  const int n_active = group_offsets[total_pairs + 1];
  if (g >= n_active) return;
  const int cnt = active_and_counts[kMaxSmallPairs + g];
  if (cnt <= lo || cnt > hi) return;

  const int expert = active_and_counts[g];
  const int start = group_offsets[g];
  int pairs[kNT];
#pragma unroll
  for (int c = 0; c < kNT; ++c) {
    const int idx = (c < cnt) ? c : (cnt - 1);
    pairs[c] = sorted_pairs[start + idx];
  }

  const int wave = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * 4 + wave;
  if (row >= d_latent) return;

  const int n_blocks = n_ff_exp >> 5;
  const std::size_t row_blocks =
      (static_cast<std::size_t>(expert) * static_cast<std::size_t>(d_latent) +
       static_cast<std::size_t>(row)) *
      static_cast<std::size_t>(n_blocks);
  const auto* qs_row =
      reinterpret_cast<const uint4*>(qs_all + row_blocks * 16u);
  const std::uint8_t* sc_row = sc_all + row_blocks;

  float acc[kNT];
#pragma unroll
  for (int c = 0; c < kNT; ++c) acc[c] = 0.0f;

  for (int b = lane; b < n_blocks; b += 32) {
    const uint4 qv = qs_row[b];
    const std::uint8_t sc = sc_row[b];
#pragma unroll
    for (int c = 0; c < kNT; ++c) {
      const auto* mq_blk = reinterpret_cast<const int4*>(
          mid_q8 + static_cast<std::size_t>(pairs[c]) * n_ff_exp + (b << 5));
      const float mdv =
          mid_q8_d[static_cast<std::size_t>(pairs[c]) * n_blocks + b];
      acc[c] += Mxfp4Q8BlockDot(qv, sc, mq_blk, mdv);
    }
  }

#pragma unroll
  for (int c = 0; c < kNT; ++c) {
    const float sum = Wave32Sum(acc[c]);
    if (lane == 0 && c < cnt) {
      down_tmp[static_cast<std::size_t>(pairs[c]) * d_latent + row] = sum;
    }
  }
}

__global__ void MoeWeightedSumKernel(const float* __restrict__ down_tmp,
                                     const float* __restrict__ topk_weights,
                                     float* __restrict__ latent_out,
                                     int n_tokens, int top_k, int d_latent) {
  const int row = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
  const int t = static_cast<int>(blockIdx.y);
  if (t >= n_tokens || row >= d_latent) return;
  float sum = 0.0f;
  const int pair_base = t * top_k;
  for (int k = 0; k < top_k; ++k) {
    const int p = pair_base + k;
    sum = fmaf(topk_weights[p],
               down_tmp[static_cast<std::size_t>(p) * d_latent + row], sum);
  }
  latent_out[static_cast<std::size_t>(t) * d_latent + row] = sum;
}

// ---------------- Block 3A Part B: Prefill FP16 MXFP4 Grouped WMMA ----------------
using Floatx8 = __attribute__((ext_vector_type(8))) float;
using F16x16 = __attribute__((ext_vector_type(16))) _Float16;

__device__ __forceinline__ F16x16 Mxfp4DecodeHalfToF16(uint4 qv,
                                                       std::uint8_t sc_byte,
                                                       int shift) {
  F16x16 frag;
#if defined(__HIP_DEVICE_COMPILE__)
  if (__builtin_expect(sc_byte <= 133u, 1)) {
    constexpr std::uint32_t kHiLo = 0x1A181400u;
    constexpr std::uint32_t kHiHi = 0x22201E1Cu;
    const std::uint16_t sc_bits =
        (sc_byte >= 104u)
            ? static_cast<std::uint16_t>((sc_byte - 103u) << 10)
            : (sc_byte >= 94u ? static_cast<std::uint16_t>(1u << (sc_byte - 94u))
                              : static_cast<std::uint16_t>(0u));
    __half sc_h;
    std::memcpy(&sc_h, &sc_bits, 2);
    const __half2 dd = __half2half2(sc_h);
    auto decode4 = [&](std::uint32_t codes) -> uint2 {
      const std::uint32_t mag = codes & 0x07070707u;
      const std::uint32_t nz = (mag + 0x7F7F7F7Fu) & 0x80808080u;
      const std::uint32_t hb =
          __builtin_amdgcn_perm(kHiHi, kHiLo, mag) |
          (((codes & 0x08080808u) << 4) & nz);
      const std::uint32_t p01 = __builtin_amdgcn_perm(0u, hb, 0x010C000Cu);
      const std::uint32_t p23 = __builtin_amdgcn_perm(0u, hb, 0x030C020Cu);
      __half2 h0, h1;
      std::memcpy(&h0, &p01, 4);
      std::memcpy(&h1, &p23, 4);
      h0 = __hmul2(h0, dd);
      h1 = __hmul2(h1, dd);
      uint2 r;
      std::memcpy(&r.x, &h0, 4);
      std::memcpy(&r.y, &h1, 4);
      return r;
    };
    const uint2 d0 = decode4(qv.x >> shift);
    const uint2 d1 = decode4(qv.y >> shift);
    const uint2 d2 = decode4(qv.z >> shift);
    const uint2 d3 = decode4(qv.w >> shift);
    const uint4 lo = make_uint4(d0.x, d0.y, d1.x, d1.y);
    const uint4 hi = make_uint4(d2.x, d2.y, d3.x, d3.y);
    std::memcpy(&frag, &lo, 16);
    std::memcpy(reinterpret_cast<char*>(&frag) + 16, &hi, 16);
    return frag;
  }
#endif
  const float sc = E8M0ToFp32Half(sc_byte);
  const std::uint32_t words[4] = {qv.x, qv.y, qv.z, qv.w};
  _Float16 out[16];
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    const std::uint32_t p = words[w] >> shift;
    out[w * 4 + 0] = static_cast<_Float16>(DecodeMxfp4Nibble(p & 0x0Fu) * sc);
    out[w * 4 + 1] =
        static_cast<_Float16>(DecodeMxfp4Nibble((p >> 8) & 0x0Fu) * sc);
    out[w * 4 + 2] =
        static_cast<_Float16>(DecodeMxfp4Nibble((p >> 16) & 0x0Fu) * sc);
    out[w * 4 + 3] =
        static_cast<_Float16>(DecodeMxfp4Nibble((p >> 24) & 0x0Fu) * sc);
  }
  std::memcpy(&frag, out, sizeof(F16x16));
  return frag;
}

__global__ void F32ToF16Kernel(const float* __restrict__ src,
                               _Float16* __restrict__ dst, std::size_t n) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] = static_cast<_Float16>(src[idx]);
}

bool LaunchF32ToF16(const float* src, std::uint16_t* dst, std::size_t n,
                    hipStream_t stream) {
  if (n == 0) return true;
  const std::size_t blocks = (n + 255u) / 256u;
  hipLaunchKernelGGL(F32ToF16Kernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(256), 0, stream, src,
                     reinterpret_cast<_Float16*>(dst), n);
  return hipGetLastError() == hipSuccess;
}

__device__ __forceinline__ Floatx8 WmmaF16(F16x16 a, F16x16 b, Floatx8 c) {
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

__device__ __forceinline__ F16x16 LoadF16x16(const _Float16* ptr) {
  F16x16 v;
  const uint4 lo = *reinterpret_cast<const uint4*>(ptr);
  const uint4 hi = *reinterpret_cast<const uint4*>(ptr + 8);
  std::memcpy(&v, &lo, 16);
  std::memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
  return v;
}

// Native RDNA 3.5 FP16 WMMA Grouped MXFP4 MoE Up + ClampedReluSqr -> FP16 mid_out.
// Features: BN=32, b0+=4, ~13.3 KiB LDS (4 WGs/CU), software-pipelined b0+4 weight
// prefetch, packed permute+__hmul2 MXFP4->FP16 decode (0-ULP for sc_byte <= 133).
// Grid: (ceil(n_ff_exp / 64), n_experts), Block: 128 (4 waves).
__launch_bounds__(128, 4) __global__
    void Mxfp4MoeGroupedWmmaUpActF16Kernel(
        const _Float16* __restrict__ latent_f16,
        const std::uint8_t* __restrict__ qs_all,
        const std::uint8_t* __restrict__ sc_all,
        const std::int32_t* __restrict__ offsets,
        const std::int32_t* __restrict__ sorted_pairs,
        _Float16* __restrict__ mid_out_f16, int top_k, int d_latent,
        int n_ff_exp, float clamp_limit) {
  const int expert = static_cast<int>(blockIdx.y);
  const int start = offsets[expert];
  const int end = offsets[expert + 1];
  if (start >= end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int blk_row0 = static_cast<int>(blockIdx.x) * 64;
  const int row = blk_row0 + wave * 16 + l16;
  const bool valid_row = (row < n_ff_exp);
  const int n_blocks = d_latent >> 5;
  const std::size_t exp_base_blocks =
      static_cast<std::size_t>(expert) * static_cast<std::size_t>(n_ff_exp) *
      static_cast<std::size_t>(n_blocks);
  const auto* qs_exp =
      reinterpret_cast<const uint4*>(qs_all + exp_base_blocks * 16u);
  const std::uint8_t* sc_exp = sc_all + exp_base_blocks;

  // 32 x 136 halfs = 8704 B, sQs[64][4] = 4096 B, sSc = 256 B -> ~13.3 KiB LDS.
  __shared__ alignas(16) _Float16 sX[32][136];
  __shared__ alignas(16) uint4 sQs[64][4];
  __shared__ std::uint8_t sSc[64][4];
  __shared__ int sPair[32];
  __shared__ int sTok[32];

  const int bi = tid & 3;
  const int r_lo = tid >> 2;
  const int gr0 = blk_row0 + r_lo;
  const int gr1 = gr0 + 32;
  const bool vr0 = (gr0 < n_ff_exp);
  const bool vr1 = (gr1 < n_ff_exp);
  const std::size_t base_off0 = static_cast<std::size_t>(gr0) * n_blocks + bi;
  const std::size_t base_off1 = static_cast<std::size_t>(gr1) * n_blocks + bi;

  for (int base = start; base < end; base += 32) {
    const int count = min(32, end - base);
    const bool has_hi = (count > 16);
    if (tid < 32) {
      if (tid < count) {
        const int p = sorted_pairs[base + tid];
        sPair[tid] = p;
        sTok[tid] = p / top_k;
      } else {
        sPair[tid] = 0;
        sTok[tid] = -1;
      }
    }
    __syncthreads();

    Floatx8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    Floatx8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 rq0 = vr0 ? qs_exp[base_off0] : make_uint4(0u, 0u, 0u, 0u);
    std::uint8_t rs0 = vr0 ? sc_exp[base_off0] : 0u;
    uint4 rq1 = vr1 ? qs_exp[base_off1] : make_uint4(0u, 0u, 0u, 0u);
    std::uint8_t rs1 = vr1 ? sc_exp[base_off1] : 0u;

    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
      sQs[r_lo][bi] = rq0;
      sSc[r_lo][bi] = rs0;
      sQs[r_lo + 32][bi] = rq1;
      sSc[r_lo + 32][bi] = rs1;

      const int load_vecs = has_hi ? (32 * 16) : (16 * 16);
      for (int idx = tid; idx < load_vecs; idx += 128) {
        const int ti = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const int tok = sTok[ti];
        if (tok >= 0) {
          *reinterpret_cast<uint4*>(&sX[ti][c8]) =
              *reinterpret_cast<const uint4*>(
                  latent_f16 + static_cast<std::size_t>(tok) * d_latent +
                  (b0 << 5) + c8);
        } else {
          *reinterpret_cast<uint4*>(&sX[ti][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      const int nb = b0 + 4;
      if (nb < n_blocks) {
        rq0 = vr0 ? qs_exp[base_off0 + nb] : make_uint4(0u, 0u, 0u, 0u);
        rs0 = vr0 ? sc_exp[base_off0 + nb] : 0u;
        rq1 = vr1 ? qs_exp[base_off1 + nb] : make_uint4(0u, 0u, 0u, 0u);
        rs1 = vr1 ? sc_exp[base_off1 + nb] : 0u;
      }

      const int w_lr = wave * 16 + l16;
#pragma unroll
      for (int sb = 0; sb < 4; ++sb) {
        const uint4 qv = sQs[w_lr][sb];
        const std::uint8_t sc = sSc[w_lr][sb];
        const F16x16 w_lo = Mxfp4DecodeHalfToF16(qv, sc, 0);
        const F16x16 x0_lo = LoadF16x16(&sX[l16][sb * 32]);
        acc0 = WmmaF16(x0_lo, w_lo, acc0);
        if (has_hi) {
          const F16x16 x1_lo = LoadF16x16(&sX[16 + l16][sb * 32]);
          acc1 = WmmaF16(x1_lo, w_lo, acc1);
        }
        const F16x16 w_hi = Mxfp4DecodeHalfToF16(qv, sc, 4);
        const F16x16 x0_hi = LoadF16x16(&sX[l16][sb * 32 + 16]);
        acc0 = WmmaF16(x0_hi, w_hi, acc0);
        if (has_hi) {
          const F16x16 x1_hi = LoadF16x16(&sX[16 + l16][sb * 32 + 16]);
          acc1 = WmmaF16(x1_hi, w_hi, acc1);
        }
      }
      __syncthreads();
    }

    if (valid_row) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int ti0 = 2 * r + half;
        if (ti0 < count) {
          mid_out_f16[static_cast<std::size_t>(sPair[ti0]) * n_ff_exp + row] =
              static_cast<_Float16>(
                  ClampedReluSqrDevice(acc0[r], clamp_limit));
        }
        if (has_hi) {
          const int ti1 = 16 + ti0;
          if (ti1 < count) {
            mid_out_f16[static_cast<std::size_t>(sPair[ti1]) * n_ff_exp + row] =
                static_cast<_Float16>(
                    ClampedReluSqrDevice(acc1[r], clamp_limit));
          }
        }
      }
    }
    __syncthreads();
  }
}

// Native RDNA 3.5 FP16 WMMA Grouped MXFP4 MoE Down -> deterministic per-pair staging.
// Features: BN=32, b0+=4, ~13.3 KiB LDS (4 WGs/CU), software-pipelined b0+4 weight
// prefetch, packed permute+__hmul2 MXFP4->FP16 decode (0-ULP for sc_byte <= 133).
// Grid: (ceil(d_latent / 64), n_experts), Block: 128 (4 waves).
__launch_bounds__(128, 4) __global__
    void Mxfp4MoeGroupedWmmaDownF16Kernel(
        const _Float16* __restrict__ mid_in_f16,
        const std::uint8_t* __restrict__ qs_all,
        const std::uint8_t* __restrict__ sc_all,
        const std::int32_t* __restrict__ offsets,
        const std::int32_t* __restrict__ sorted_pairs,
        float* __restrict__ down_tmp, int d_latent, int n_ff_exp) {
  const int expert = static_cast<int>(blockIdx.y);
  const int start = offsets[expert];
  const int end = offsets[expert + 1];
  if (start >= end) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int blk_row0 = static_cast<int>(blockIdx.x) * 64;
  const int row = blk_row0 + wave * 16 + l16;
  const bool valid_row = (row < d_latent);
  const int n_blocks = n_ff_exp >> 5;
  const std::size_t exp_base_blocks =
      static_cast<std::size_t>(expert) * static_cast<std::size_t>(d_latent) *
      static_cast<std::size_t>(n_blocks);
  const auto* qs_exp =
      reinterpret_cast<const uint4*>(qs_all + exp_base_blocks * 16u);
  const std::uint8_t* sc_exp = sc_all + exp_base_blocks;

  __shared__ alignas(16) _Float16 sX[32][136];
  __shared__ alignas(16) uint4 sQs[64][4];
  __shared__ std::uint8_t sSc[64][4];
  __shared__ int sPair[32];

  const int bi = tid & 3;
  const int r_lo = tid >> 2;
  const int gr0 = blk_row0 + r_lo;
  const int gr1 = gr0 + 32;
  const bool vr0 = (gr0 < d_latent);
  const bool vr1 = (gr1 < d_latent);
  const std::size_t base_off0 = static_cast<std::size_t>(gr0) * n_blocks + bi;
  const std::size_t base_off1 = static_cast<std::size_t>(gr1) * n_blocks + bi;

  for (int base = start; base < end; base += 32) {
    const int count = min(32, end - base);
    const bool has_hi = (count > 16);
    if (tid < 32) {
      if (tid < count) {
        sPair[tid] = sorted_pairs[base + tid];
      } else {
        sPair[tid] = -1;
      }
    }
    __syncthreads();

    Floatx8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    Floatx8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint4 rq0 = vr0 ? qs_exp[base_off0] : make_uint4(0u, 0u, 0u, 0u);
    std::uint8_t rs0 = vr0 ? sc_exp[base_off0] : 0u;
    uint4 rq1 = vr1 ? qs_exp[base_off1] : make_uint4(0u, 0u, 0u, 0u);
    std::uint8_t rs1 = vr1 ? sc_exp[base_off1] : 0u;

    for (int b0 = 0; b0 < n_blocks; b0 += 4) {
      sQs[r_lo][bi] = rq0;
      sSc[r_lo][bi] = rs0;
      sQs[r_lo + 32][bi] = rq1;
      sSc[r_lo + 32][bi] = rs1;

      const int load_vecs = has_hi ? (32 * 16) : (16 * 16);
      for (int idx = tid; idx < load_vecs; idx += 128) {
        const int ti = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const int p_id = sPair[ti];
        if (p_id >= 0) {
          *reinterpret_cast<uint4*>(&sX[ti][c8]) =
              *reinterpret_cast<const uint4*>(
                  mid_in_f16 + static_cast<std::size_t>(p_id) * n_ff_exp +
                  (b0 << 5) + c8);
        } else {
          *reinterpret_cast<uint4*>(&sX[ti][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      __syncthreads();

      const int nb = b0 + 4;
      if (nb < n_blocks) {
        rq0 = vr0 ? qs_exp[base_off0 + nb] : make_uint4(0u, 0u, 0u, 0u);
        rs0 = vr0 ? sc_exp[base_off0 + nb] : 0u;
        rq1 = vr1 ? qs_exp[base_off1 + nb] : make_uint4(0u, 0u, 0u, 0u);
        rs1 = vr1 ? sc_exp[base_off1 + nb] : 0u;
      }

      const int w_lr = wave * 16 + l16;
#pragma unroll
      for (int sb = 0; sb < 4; ++sb) {
        const uint4 qv = sQs[w_lr][sb];
        const std::uint8_t sc = sSc[w_lr][sb];
        const F16x16 w_lo = Mxfp4DecodeHalfToF16(qv, sc, 0);
        const F16x16 x0_lo = LoadF16x16(&sX[l16][sb * 32]);
        acc0 = WmmaF16(x0_lo, w_lo, acc0);
        if (has_hi) {
          const F16x16 x1_lo = LoadF16x16(&sX[16 + l16][sb * 32]);
          acc1 = WmmaF16(x1_lo, w_lo, acc1);
        }
        const F16x16 w_hi = Mxfp4DecodeHalfToF16(qv, sc, 4);
        const F16x16 x0_hi = LoadF16x16(&sX[l16][sb * 32 + 16]);
        acc0 = WmmaF16(x0_hi, w_hi, acc0);
        if (has_hi) {
          const F16x16 x1_hi = LoadF16x16(&sX[16 + l16][sb * 32 + 16]);
          acc1 = WmmaF16(x1_hi, w_hi, acc1);
        }
      }
      __syncthreads();
    }

    if (valid_row) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int ti0 = 2 * r + half;
        if (ti0 < count) {
          down_tmp[static_cast<std::size_t>(sPair[ti0]) * d_latent + row] =
              acc0[r];
        }
        if (has_hi) {
          const int ti1 = 16 + ti0;
          if (ti1 < count) {
            down_tmp[static_cast<std::size_t>(sPair[ti1]) * d_latent + row] =
                acc1[r];
          }
        }
      }
    }
    __syncthreads();
  }
}

// ---------------- Native RDNA 3.5 (gfx1151) BF16->FP32 WMMA GEMM ----------------
// Computes Y[N, O] = X[N, I] * W[O, I]^T (+ Y when add_to_y), converting X from
// F32->BF16 on the fly in LDS (eliminates separate F32ToBf16 pass and avoids
// hipBLASLt/rocBLAS slow FP32-output fallback on gfx1151!).
bool IsRdna3Device() {
  static const bool cached = []() {
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess ||
        hipGetDeviceProperties(&prop, dev) != hipSuccess) {
      return false;
    }
    return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
  }();
  return cached;
}

using Bf16x16 = __attribute__((ext_vector_type(16))) short;

__device__ __forceinline__ Floatx8 WmmaBf16(Bf16x16 a, Bf16x16 b, Floatx8 c) {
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

__device__ __forceinline__ Bf16x16 LoadBf16x16FromLds(const short* ptr) {
  Bf16x16 v;
  const uint4 lo = *reinterpret_cast<const uint4*>(ptr);
  const uint4 hi = *reinterpret_cast<const uint4*>(ptr + 8);
  std::memcpy(&v, &lo, 16);
  std::memcpy(reinterpret_cast<char*>(&v) + 16, &hi, 16);
  return v;
}

// Tile: BM=64 (2 waves * 32), BN=128 (4 waves * 32), BK=32 (2 * 16).
// Pre-converted BF16 X -> uint4 coalesced global loads + uint4 (128-bit) LDS loads!
template <int kWavesM, int kWavesN>
__launch_bounds__(kWavesM * kWavesN * 32, 2) __global__
    void Bf16WmmaGemmKernel(const std::uint16_t* __restrict__ w,
                            const std::uint16_t* __restrict__ x_bf16,
                            float* __restrict__ y, int n_tokens, int in_dim,
                            int out_dim, bool add_to_y) {
  constexpr int kBM = kWavesM * 32;
  constexpr int kBN = kWavesN * 32;
  constexpr int kBK = 32;
  // 40 shorts = 80 bytes: 16-byte aligned for every row (uint4 LDS loads) and
  // bank-conflict free on RDNA 3.5!
  constexpr int kStride = kBK + 8;
  constexpr int kThreads = kWavesM * kWavesN * 32;

  __shared__ alignas(16) short sX[kBM][kStride];
  __shared__ alignas(16) short sW[kBN][kStride];

  // Swizzle blockIdx so M (tokens) is the inner (x) dimension and N (weight rows)
  // is outer (y): all M-blocks for the SAME W tile execute concurrently and hit
  // L2 cache instead of re-reading 55-75 MB of weights 8x from LPDDR5X!
  const int bm_base = static_cast<int>(blockIdx.x) * kBM;
  const int bn_base = static_cast<int>(blockIdx.y) * kBN;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int wm = wave / kWavesN;
  const int wn = wave % kWavesN;

  Floatx8 acc[2][2];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      acc[mi][ni] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  for (int k0 = 0; k0 < in_dim; k0 += kBK) {
    // Load sX[kBM, 32] (BF16): 8 elements (uint4) per iter -> kBM*4 vecs.
    for (int idx = tid; idx < kBM * (kBK / 8); idx += kThreads) {
      const int r = idx >> 2;
      const int c8 = (idx & 3) << 3;
      const int gm = bm_base + r;
      if (gm < n_tokens) {
        *reinterpret_cast<uint4*>(&sX[r][c8]) = *reinterpret_cast<const uint4*>(
            x_bf16 + static_cast<std::size_t>(gm) * in_dim + k0 + c8);
      } else {
        *reinterpret_cast<uint4*>(&sX[r][c8]) = make_uint4(0, 0, 0, 0);
      }
    }

    // Load sW[kBN, 32] (BF16): 8 elements (uint4) per iter -> kBN*4 vecs.
    for (int idx = tid; idx < kBN * (kBK / 8); idx += kThreads) {
      const int r = idx >> 2;
      const int c8 = (idx & 3) << 3;
      const int gn = bn_base + r;
      if (gn < out_dim) {
        *reinterpret_cast<uint4*>(&sW[r][c8]) = *reinterpret_cast<const uint4*>(
            w + static_cast<std::size_t>(gn) * in_dim + k0 + c8);
      } else {
        *reinterpret_cast<uint4*>(&sW[r][c8]) = make_uint4(0, 0, 0, 0);
      }
    }

    __syncthreads();

    const int l16 = lane & 15;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ko = ks * 16;
      Bf16x16 a_frag[2];
      Bf16x16 b_frag[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        a_frag[mi] = LoadBf16x16FromLds(&sX[wm * 32 + mi * 16 + l16][ko]);
      }
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        b_frag[ni] = LoadBf16x16FromLds(&sW[wn * 32 + ni * 16 + l16][ko]);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          acc[mi][ni] = WmmaBf16(a_frag[mi], b_frag[ni], acc[mi][ni]);
        }
      }
    }

    __syncthreads();
  }

  const int l16 = lane & 15;
  const int half = lane >> 4;
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int col = bn_base + wn * 32 + ni * 16 + l16;
      if (col < out_dim) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int row = bm_base + wm * 32 + mi * 16 + 2 * r + half;
          if (row < n_tokens) {
            float* dst = y + static_cast<std::size_t>(row) * out_dim + col;
            *dst = add_to_y ? (*dst + acc[mi][ni][r]) : acc[mi][ni][r];
          }
        }
      }
    }
  }
}

// ---------------- Auto-Tuned hipBLASLt BF16 -> FP32 GEMM Cache ----------------
// On gfx1151, default hipBLASLt rank 0 is ~5.6 TFLOPs while rank 4 hits 24+ TFLOPs!
// We micro-benchmark up to 12 zero-workspace heuristic candidates ONCE per unique
// (out_dim, n_tokens, in_dim) shape and cache the fastest algo forever.
class HipblasLtBf16Cache {
public:
  struct Plan {
    hipblasLtMatmulDesc_t op{};
    hipblasLtMatrixLayout_t lW{}, lX{}, lY{};
    hipblasLtMatmulAlgo_t algo{};
    bool usable{false};
    ~Plan() {
      if (lY) (void)hipblasLtMatrixLayoutDestroy(lY);
      if (lX) (void)hipblasLtMatrixLayoutDestroy(lX);
      if (lW) (void)hipblasLtMatrixLayoutDestroy(lW);
      if (op) (void)hipblasLtMatmulDescDestroy(op);
    }
  };

  static HipblasLtBf16Cache& Instance() {
    static HipblasLtBf16Cache inst;
    return inst;
  }

  bool Run(const std::uint16_t* w_bf16, const std::uint16_t* x_bf16, float* y,
           int n_tokens, int in_dim, int out_dim, bool add_to_y,
           hipStream_t stream) {
    std::lock_guard<std::mutex> lk(mu_);
    if (!handle_ && hipblasLtCreate(&handle_) != HIPBLAS_STATUS_SUCCESS) {
      return false;
    }
    const Key key{out_dim, n_tokens, in_dim};
    auto it = plans_.find(key);
    if (it == plans_.end()) {
      auto plan = BuildPlan(out_dim, n_tokens, in_dim, w_bf16, x_bf16, y, stream);
      it = plans_.emplace(key, std::move(plan)).first;
    }
    const Plan& p = *it->second;
    if (!p.usable) return false;
    const float alpha = 1.0f;
    const float beta = add_to_y ? 1.0f : 0.0f;
    return hipblasLtMatmul(handle_, p.op, &alpha, w_bf16, p.lW, x_bf16, p.lX,
                           &beta, y, p.lY, y, p.lY, &p.algo, nullptr, 0,
                           stream) == HIPBLAS_STATUS_SUCCESS;
  }

  ~HipblasLtBf16Cache() {
    plans_.clear();
    if (handle_) (void)hipblasLtDestroy(handle_);
  }

private:
  using Key = std::tuple<int, int, int>;

  std::unique_ptr<Plan> BuildPlan(int M, int N, int K,
                                  const std::uint16_t* w_bf16,
                                  const std::uint16_t* x_bf16, float* y,
                                  hipStream_t stream) {
    auto p = std::make_unique<Plan>();
    if (hipblasLtMatmulDescCreate(&p->op, HIPBLAS_COMPUTE_32F, HIP_R_32F) !=
        HIPBLAS_STATUS_SUCCESS) {
      return p;
    }
    const hipblasOperation_t trans = HIPBLAS_OP_T;
    if (hipblasLtMatmulDescSetAttribute(p->op, HIPBLASLT_MATMUL_DESC_TRANSA,
                                        &trans, sizeof(trans)) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&p->lW, HIP_R_16BF, K, M, K) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&p->lX, HIP_R_16BF, K, N, K) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatrixLayoutCreate(&p->lY, HIP_R_32F, M, N, M) !=
            HIPBLAS_STATUS_SUCCESS) {
      return p;
    }

    hipblasLtMatmulPreference_t pref{};
    if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
      return p;
    }
    const std::size_t ws = 0;
    (void)hipblasLtMatmulPreferenceSetAttribute(
        pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    std::array<hipblasLtMatmulHeuristicResult_t, 16> cands{};
    int count = 0;
    const auto st = hipblasLtMatmulAlgoGetHeuristic(
        handle_, p->op, p->lW, p->lX, p->lY, p->lY, pref,
        static_cast<int>(cands.size()), cands.data(), &count);
    (void)hipblasLtMatmulPreferenceDestroy(pref);
    if (st != HIPBLAS_STATUS_SUCCESS || count <= 0) return p;

    // Micro-time zero-workspace candidates once using a tiny temporary output
    // buffer? We already have valid device pointers w_bf16, x_bf16, y (and
    // y will be overwritten immediately on the real call if beta==0; to avoid
    // corrupting y when add_to_y==true, time with a small temp buffer or only
    // when beta==0!). Even simpler: allocate a scratch y_tmp for tuning once!
    float* y_tmp = nullptr;
    const std::size_t y_bytes =
        static_cast<std::size_t>(M) * static_cast<std::size_t>(N) * sizeof(float);
    if (hipMalloc(&y_tmp, y_bytes) != hipSuccess) {
      // Fallback: pick rank 4 (known gfx1151 optimum) without timing.
      const int pick = std::min(4, count - 1);
      if (cands[pick].state == HIPBLAS_STATUS_SUCCESS &&
          cands[pick].workspaceSize == 0) {
        p->algo = cands[pick].algo;
        p->usable = true;
      }
      return p;
    }

    hipEvent_t e0{}, e1{};
    (void)hipEventCreate(&e0);
    (void)hipEventCreate(&e1);
    const float alpha = 1.0f, beta = 0.0f;
    float best_ms = 1e30f;
    int best_idx = -1;
    const int limit = std::min(count, 12);
    for (int i = 0; i < limit; ++i) {
      if (cands[i].state != HIPBLAS_STATUS_SUCCESS ||
          cands[i].workspaceSize != 0) {
        continue;
      }
      if (hipblasLtMatmul(handle_, p->op, &alpha, w_bf16, p->lW, x_bf16, p->lX,
                          &beta, y_tmp, p->lY, y_tmp, p->lY, &cands[i].algo,
                          nullptr, 0, stream) != HIPBLAS_STATUS_SUCCESS) {
        continue;
      }
      (void)hipEventRecord(e0, stream);
      for (int it = 0; it < 2; ++it) {
        (void)hipblasLtMatmul(handle_, p->op, &alpha, w_bf16, p->lW, x_bf16,
                              p->lX, &beta, y_tmp, p->lY, y_tmp, p->lY,
                              &cands[i].algo, nullptr, 0, stream);
      }
      (void)hipEventRecord(e1, stream);
      (void)hipEventSynchronize(e1);
      float ms = 1e30f;
      (void)hipEventElapsedTime(&ms, e0, e1);
      if (ms < best_ms) {
        best_ms = ms;
        best_idx = i;
      }
    }
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    (void)hipFree(y_tmp);
    (void)y;

    if (best_idx >= 0) {
      p->algo = cands[best_idx].algo;
      p->usable = true;
    }
    return p;
  }

  std::mutex mu_;
  hipblasLtHandle_t handle_{nullptr};
  std::map<Key, std::unique_ptr<Plan>> plans_;
};

// ---------------- Direct Q4_0 / Q8_0 -> RDNA 3.5 FP16 WMMA GEMM ----------------

__host__ __device__ __forceinline__ std::size_t X16At(std::uint32_t t,
                                                      std::uint32_t c,
                                                      std::uint32_t cols) {
  return (static_cast<std::size_t>(t >> 4) * 16u * cols) +
         (static_cast<std::size_t>(c >> 4) * 256u) +
         (static_cast<std::size_t>(t & 15u) * 16u) + (c & 15u);
}

__device__ __forceinline__ void Q8Dequant4ToF16(std::uint32_t q4, __half2 d2,
                                                std::uint32_t& lo,
                                                std::uint32_t& hi) {
#if defined(__HIP_DEVICE_COMPILE__)
  const __half2 bias =
      __halves2half2(__float2half(-1152.0f), __float2half(-1152.0f));
  const std::uint32_t ux = q4 ^ 0x80808080u;
  const std::uint32_t h0 =
      __builtin_amdgcn_perm(0x64006400u, ux, 0x05010500u);
  const std::uint32_t h1 =
      __builtin_amdgcn_perm(0x64006400u, ux, 0x05030502u);
  __half2 p0, p1;
  std::memcpy(&p0, &h0, 4);
  std::memcpy(&p1, &h1, 4);
  p0 = __hmul2(__hadd2(p0, bias), d2);
  p1 = __hmul2(__hadd2(p1, bias), d2);
  std::memcpy(&lo, &p0, 4);
  std::memcpy(&hi, &p1, 4);
#else
  (void)q4;
  (void)d2;
  lo = 0u;
  hi = 0u;
#endif
}

__device__ __forceinline__ void Q4Dequant4ToF16(std::uint32_t nib4, __half2 d2,
                                                std::uint32_t& lo,
                                                std::uint32_t& hi) {
#if defined(__HIP_DEVICE_COMPILE__)
  const __half2 bias =
      __halves2half2(__float2half(-1032.0f), __float2half(-1032.0f));
  const std::uint32_t h0 =
      __builtin_amdgcn_perm(0x64006400u, nib4, 0x05010500u);
  const std::uint32_t h1 =
      __builtin_amdgcn_perm(0x64006400u, nib4, 0x05030502u);
  __half2 p0, p1;
  std::memcpy(&p0, &h0, 4);
  std::memcpy(&p1, &h1, 4);
  p0 = __hmul2(__hadd2(p0, bias), d2);
  p1 = __hmul2(__hadd2(p1, bias), d2);
  std::memcpy(&lo, &p0, 4);
  std::memcpy(&hi, &p1, 4);
#else
  (void)nib4;
  (void)d2;
  lo = 0u;
  hi = 0u;
#endif
}

__global__ void PackF32ToX16Vec8Kernel(const float* __restrict__ x,
                                       _Float16* __restrict__ x16,
                                       int n_tokens, int in_dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint32_t per = static_cast<std::uint32_t>(in_dim >> 3);
  const std::uint32_t t = static_cast<std::uint32_t>(idx / per);
  const std::uint32_t n16 = static_cast<std::uint32_t>((n_tokens + 15) & ~15);
  if (t >= n16) return;
  const std::uint32_t c = static_cast<std::uint32_t>(idx % per) << 3;
  _Float16 h[8] = {};
  if (t < static_cast<std::uint32_t>(n_tokens)) {
    const auto* src = reinterpret_cast<const float4*>(
        x + static_cast<std::size_t>(t) * in_dim + c);
    const float4 a = src[0];
    const float4 b = src[1];
    h[0] = static_cast<_Float16>(a.x);
    h[1] = static_cast<_Float16>(a.y);
    h[2] = static_cast<_Float16>(a.z);
    h[3] = static_cast<_Float16>(a.w);
    h[4] = static_cast<_Float16>(b.x);
    h[5] = static_cast<_Float16>(b.y);
    h[6] = static_cast<_Float16>(b.z);
    h[7] = static_cast<_Float16>(b.w);
  }
  uint4 packed;
  std::memcpy(&packed, h, 16);
  *reinterpret_cast<uint4*>(
      x16 + X16At(t, c, static_cast<std::uint32_t>(in_dim))) = packed;
}

__global__ void PackF32ToX16ScalarKernel(const float* __restrict__ x,
                                         _Float16* __restrict__ x16,
                                         int n_tokens, int in_dim) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::uint32_t ucols = static_cast<std::uint32_t>(in_dim);
  const std::uint32_t t = static_cast<std::uint32_t>(idx / ucols);
  const std::uint32_t n16 = static_cast<std::uint32_t>((n_tokens + 15) & ~15);
  if (t >= n16) return;
  const std::uint32_t c = static_cast<std::uint32_t>(idx % ucols);
  const float v = (t < static_cast<std::uint32_t>(n_tokens))
                      ? x[static_cast<std::size_t>(t) * ucols + c]
                      : 0.0f;
  x16[X16At(t, c, ucols)] = static_cast<_Float16>(v);
}

template <bool kIsQ4, int kRN, bool kOutCrelu2X16>
__launch_bounds__(256) __global__
    void DenseQuantWmmaGemmKernel(const void* __restrict__ qs_void,
                                   const std::uint16_t* __restrict__ scales,
                                   const _Float16* __restrict__ x16,
                                   void* __restrict__ y_void, int n_tokens,
                                   int in_dim, int out_dim, bool add_to_y,
                                   float relu_clamp) {
  constexpr int kBM = 64;
  constexpr int kBN = 64 * kRN;
  constexpr int kBK = 64;
  constexpr int kRowLds = kBK + 8;  // 72 halves (144 B), bank-conflict free

  __shared__ alignas(16) _Float16 lds2[2][kBM * kRowLds];

  std::uint32_t bx = blockIdx.x;
  std::uint32_t bz = blockIdx.z;
  if (gridDim.z > 1u && gridDim.x > 8u) {
    constexpr std::uint32_t kGM = 8u;
    const std::uint32_t lin = bz * gridDim.x + bx;
    const std::uint32_t group_sz = kGM * gridDim.z;
    const std::uint32_t grp = lin / group_sz;
    const std::uint32_t r_grp = grp * kGM;
    const std::uint32_t gm =
        (gridDim.x - r_grp < kGM) ? (gridDim.x - r_grp) : kGM;
    const std::uint32_t rem = lin - grp * group_sz;
    bx = r_grp + rem % gm;
    bz = rem / gm;
  }

  const int row0 = static_cast<int>(bx) * kBM;
  const int c0 = static_cast<int>(bz) * kBN;
  if (row0 >= out_dim) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int l16 = lane & 15;
  const int half = lane >> 4;
  const int wr = wave >> 2;
  const int wc = wave & 3;

  const int r_loc = tid >> 2;
  const int sub16 = tid & 3;
  const int w_row = min(row0 + r_loc, out_dim - 1);
  const int n_blocks = in_dim >> 5;
  const int blk_off = sub16 >> 1;
  const std::size_t row_blk_base = static_cast<std::size_t>(w_row) * n_blocks;
  const auto* qs_q4 = static_cast<const std::uint8_t*>(qs_void);
  const auto* qs_q8 = static_cast<const std::int8_t*>(qs_void);

  auto fetch = [&](int k0, uint4& rq, std::uint16_t& rsc) {
    const std::size_t blk = row_blk_base + static_cast<std::size_t>((k0 >> 5) + blk_off);
    rsc = scales[blk];
    if constexpr (kIsQ4) {
      rq = *reinterpret_cast<const uint4*>(qs_q4 + blk * 16u);
    } else {
      rq = *reinterpret_cast<const uint4*>(qs_q8 + blk * 32u + (sub16 & 1) * 16);
    }
  };

  auto decode_store = [&](int buf, uint4 rq, std::uint16_t rsc) {
    __half sc_h;
    std::memcpy(&sc_h, &rsc, 2);
    const __half2 d2 = __half2half2(sc_h);
    const std::uint32_t words[4] = {rq.x, rq.y, rq.z, rq.w};
    std::uint32_t p[8];
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      if constexpr (kIsQ4) {
        const std::uint32_t sh = static_cast<std::uint32_t>(sub16 & 1) << 2;
        const std::uint32_t nib4 = (words[wi] >> sh) & 0x0F0F0F0Fu;
        Q4Dequant4ToF16(nib4, d2, p[wi * 2], p[wi * 2 + 1]);
      } else {
        Q8Dequant4ToF16(words[wi], d2, p[wi * 2], p[wi * 2 + 1]);
      }
    }
    _Float16* dst = lds2[buf] + r_loc * kRowLds + sub16 * 16;
    *reinterpret_cast<uint4*>(dst) = make_uint4(p[0], p[1], p[2], p[3]);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(p[4], p[5], p[6], p[7]);
  };

  const _Float16* xb[kRN];
  bool live[kRN];
  const std::uint32_t ucols = static_cast<std::uint32_t>(in_dim);
#pragma unroll
  for (int j = 0; j < kRN; ++j) {
    const int t0 = c0 + (wc * kRN + j) * 16;
    live[j] = (t0 < n_tokens);
    xb[j] = x16 + X16At(static_cast<std::uint32_t>(live[j] ? t0 : c0), 0u, ucols);
  }

  Floatx8 acc[2][kRN];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < kRN; ++j) {
      acc[i][j] = Floatx8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
  }

  uint4 rq{};
  std::uint16_t rsc = 0;
  fetch(0, rq, rsc);
  decode_store(0, rq, rsc);
  __syncthreads();

  int cur = 0;
  for (int k0 = 0; k0 < in_dim; k0 += kBK) {
    const int k_next = k0 + kBK;
    if (k_next < in_dim) fetch(k_next, rq, rsc);

    const std::size_t g_base = static_cast<std::size_t>(k0 >> 4) * 256u;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const F16x16 a0 = LoadF16x16(
          lds2[cur] + ((wr * 2 + 0) * 16 + l16) * kRowLds + g * 16);
      const F16x16 a1 = LoadF16x16(
          lds2[cur] + ((wr * 2 + 1) * 16 + l16) * kRowLds + g * 16);
      const std::size_t g_off = g_base + static_cast<std::size_t>(g) * 256u;
#pragma unroll
      for (int j = 0; j < kRN; ++j) {
        if (live[j]) {
          const F16x16 bj = LoadF16x16(xb[j] + g_off + l16 * 16);
          acc[0][j] = WmmaF16(a0, bj, acc[0][j]);
          acc[1][j] = WmmaF16(a1, bj, acc[1][j]);
        }
      }
    }

    if (k_next < in_dim) {
      decode_store(cur ^ 1, rq, rsc);
      __syncthreads();
      cur ^= 1;
    }
  }

  __syncthreads();
  if constexpr (!kOutCrelu2X16) {
    auto* y = static_cast<float*>(y_void);
    auto* epi = reinterpret_cast<float(*)[17]>(
        reinterpret_cast<char*>(lds2) + wave * 16 * 17 * sizeof(float));
#pragma unroll
    for (int j = 0; j < kRN; ++j) {
      const int t_tile = c0 + (wc * kRN + j) * 16;
      if (t_tile >= n_tokens) continue;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r0 = row0 + (wr * 2 + i) * 16;
        if (r0 >= out_dim) continue;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float val = acc[i][j][e];
          if (relu_clamp > 0.0f) val = ClampedReluSqrDevice(val, relu_clamp);
          epi[l16][2 * e + half] = val;
        }
        __builtin_amdgcn_wave_barrier();
        const int dr = l16;
        if (r0 + dr < out_dim) {
#pragma unroll
          for (int tk = 0; tk < 16; tk += 2) {
            const int t = t_tile + tk + half;
            if (t < n_tokens) {
              float* dst =
                  y + static_cast<std::size_t>(t) * out_dim + r0 + dr;
              const float v = epi[tk + half][dr];
              *dst = add_to_y ? (*dst + v) : v;
            }
          }
        }
        __builtin_amdgcn_wave_barrier();
      }
    }
  } else {
    auto* y_x16 = static_cast<_Float16*>(y_void);
    auto* hepi = reinterpret_cast<_Float16(*)[18]>(
        reinterpret_cast<char*>(lds2) + wave * 16 * 18 * sizeof(_Float16));
    const int n16 = (n_tokens + 15) & ~15;
    const std::uint32_t uout = static_cast<std::uint32_t>(out_dim);
#pragma unroll
    for (int j = 0; j < kRN; ++j) {
      const int t_tile = c0 + (wc * kRN + j) * 16;
      if (t_tile >= n16) continue;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r0 = row0 + (wr * 2 + i) * 16;
        if (r0 >= out_dim) continue;
        const int t = t_tile + l16;
        if (t < n_tokens) {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            hepi[l16][2 * e + half] = static_cast<_Float16>(
                ClampedReluSqrDevice(acc[i][j][e], relu_clamp));
          }
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            hepi[l16][2 * e + half] = static_cast<_Float16>(0.0f);
          }
        }
        __builtin_amdgcn_wave_barrier();
        const int tk = lane >> 1;
        const int c_off = (lane & 1) * 8;
        uint4 packed;
        std::memcpy(&packed, &hepi[tk][c_off], 16);
        *reinterpret_cast<uint4*>(
            y_x16 +
            X16At(static_cast<std::uint32_t>(t_tile),
                  static_cast<std::uint32_t>(r0), uout) +
            static_cast<std::size_t>(lane) * 8u) = packed;
        __builtin_amdgcn_wave_barrier();
      }
    }
  }
}

int PickDenseWmmaRN(int n_tokens, int out_dim) {
  const int gx = (out_dim + 63) / 64;
  const int gz4 = (n_tokens + 255) / 256;
  if (n_tokens > 128 && gx * gz4 >= 40) return 4;
  const int gz2 = (n_tokens + 127) / 128;
  if (n_tokens > 64 && gx * gz2 >= 40) return 2;
  return 1;
}

template <bool kIsQ4, bool kOutCrelu2X16>
bool LaunchDenseWmmaDispatch(const void* qs, const std::uint16_t* scales,
                             const std::uint16_t* x16_u16, void* y_void,
                             int n_tokens, int in_dim, int out_dim,
                             bool add_to_y, float relu_clamp,
                             hipStream_t stream) {
  const int rn = PickDenseWmmaRN(n_tokens, out_dim);
  const int gx = (out_dim + 63) / 64;
  const int gz = (n_tokens + 64 * rn - 1) / (64 * rn);
  const auto* x16 = reinterpret_cast<const _Float16*>(x16_u16);
  if (rn == 4) {
    hipLaunchKernelGGL((DenseQuantWmmaGemmKernel<kIsQ4, 4, kOutCrelu2X16>),
                       dim3(gx, 1, gz), dim3(256), 0, stream, qs, scales, x16,
                       y_void, n_tokens, in_dim, out_dim, add_to_y, relu_clamp);
  } else if (rn == 2) {
    hipLaunchKernelGGL((DenseQuantWmmaGemmKernel<kIsQ4, 2, kOutCrelu2X16>),
                       dim3(gx, 1, gz), dim3(256), 0, stream, qs, scales, x16,
                       y_void, n_tokens, in_dim, out_dim, add_to_y, relu_clamp);
  } else {
    hipLaunchKernelGGL((DenseQuantWmmaGemmKernel<kIsQ4, 1, kOutCrelu2X16>),
                       dim3(gx, 1, gz), dim3(256), 0, stream, qs, scales, x16,
                       y_void, n_tokens, in_dim, out_dim, add_to_y, relu_clamp);
  }
  return hipGetLastError() == hipSuccess;
}

}  // namespace

bool LaunchF32ToBf16(const float* src, std::uint16_t* dst, std::size_t n,
                     hipStream_t stream) {
  if (n == 0) return true;
  const int threads = 256;
  const int blocks = static_cast<int>((n + threads - 1) / threads);
  hipLaunchKernelGGL(F32ToBf16Kernel, dim3(blocks), dim3(threads), 0, stream,
                     src, dst, n);
  return hipGetLastError() == hipSuccess;
}

bool LaunchEmbedGatherBf16(const std::uint16_t* embd_bf16,
                           const std::int32_t* tokens, float* y, int n_tokens,
                           int d_model, int vocab_size, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  hipLaunchKernelGGL(EmbedGatherBf16Kernel, dim3(n_tokens), dim3(256), 0,
                     stream, embd_bf16, tokens, y, n_tokens, d_model,
                     vocab_size);
  return hipGetLastError() == hipSuccess;
}

bool LaunchQuantizeBf16ToQ4SoA(const std::uint16_t* w_bf16, Q4SoA dst,
                               int out_dim, int in_dim, hipStream_t stream) {
  if (out_dim <= 0 || in_dim <= 0 || (in_dim & 31) != 0) return false;
  const std::size_t total_blocks =
      static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim >> 5);
  const std::size_t blocks = (total_blocks + 255u) / 256u;
  hipLaunchKernelGGL(QuantizeBf16ToQ4SoAKernel,
                     dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream,
                     w_bf16, dst.qs, dst.scales, total_blocks);
  return hipGetLastError() == hipSuccess;
}

bool LaunchQuantizeBf16ToQ8SoA(const std::uint16_t* w_bf16, Q8SoA dst,
                               int out_dim, int in_dim, hipStream_t stream) {
  if (out_dim <= 0 || in_dim <= 0 || (in_dim & 31) != 0) return false;
  const std::size_t total_blocks =
      static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim >> 5);
  const std::size_t blocks = (total_blocks + 255u) / 256u;
  hipLaunchKernelGGL(QuantizeBf16ToQ8SoAKernel,
                     dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream,
                     w_bf16, dst.qs, dst.scales, total_blocks);
  return hipGetLastError() == hipSuccess;
}

bool LaunchDequantQ8ToBf16(Q8SoA src, std::uint16_t* dst_bf16, int out_dim,
                           int in_dim, hipStream_t stream) {
  if (out_dim <= 0 || in_dim <= 0 || (in_dim & 31) != 0) return false;
  const std::size_t total_quarters =
      static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim >> 3);
  const std::size_t blocks = (total_quarters + 255u) / 256u;
  hipLaunchKernelGGL(DequantQ8ToBf16Kernel,
                     dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream,
                     src.qs, src.scales, dst_bf16, total_quarters);
  return hipGetLastError() == hipSuccess;
}

bool LaunchDequantQ4ToBf16(Q4SoA src, std::uint16_t* dst_bf16, int out_dim,
                           int in_dim, hipStream_t stream) {
  if (out_dim <= 0 || in_dim <= 0 || (in_dim & 31) != 0) return false;
  const std::size_t total_quarters =
      static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim >> 3);
  const std::size_t blocks = (total_quarters + 255u) / 256u;
  hipLaunchKernelGGL(DequantQ4ToBf16Kernel,
                     dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream,
                     src.qs, src.scales, dst_bf16, total_quarters);
  return hipGetLastError() == hipSuccess;
}

bool LaunchQ4Gemv1(Q4SoA w_q4, const float* x, float* y, int in_dim,
                   int out_dim, hipStream_t stream) {
  if (out_dim <= 0 || in_dim <= 0 || (in_dim & 31) != 0) return false;
  const int blocks = (out_dim + 3) / 4;
  hipLaunchKernelGGL((Q4GemvSmallBatchKernel<1, true>), dim3(blocks), dim3(128),
                     0, stream, w_q4.qs, w_q4.scales, x, y, 1, in_dim, out_dim,
                     false, 0.0f);
  return hipGetLastError() == hipSuccess;
}

bool LaunchDenseMultiLinear(const MultiDenseProj& proj, const float* x,
                            int n_tokens, int in_dim, hipStream_t stream) {
  if (n_tokens <= 0 || proj.count <= 0) return true;
  if (n_tokens > 7) return false;
  const auto kind = proj.w[0].kind;
  bool uniform = true;
  for (int i = 1; i < proj.count; ++i) {
    if (proj.w[i].kind != kind) {
      uniform = false;
      break;
    }
  }
  if (!uniform) {
    for (int i = 0; i < proj.count; ++i) {
      if (!LaunchDenseLinear(nullptr, proj.w[i], x, proj.y[i], nullptr, nullptr,
                             n_tokens, in_dim, proj.out_dim[i], false, stream)) {
        return false;
      }
    }
    return true;
  }
  if (kind == DenseWeight::Kind::kBf16) {
    MultiBf16Proj bp{};
    bp.count = proj.count;
    for (int i = 0; i < proj.count; ++i) {
      bp.w[i] = proj.w[i].bf16;
      bp.y[i] = proj.y[i];
      bp.out_dim[i] = proj.out_dim[i];
    }
    return LaunchBf16MultiLinear(bp, x, n_tokens, in_dim, stream);
  }
  if ((in_dim & 31) != 0) return false;
  int total_rows = 0;
  for (int i = 0; i < proj.count; ++i) total_rows += proj.out_dim[i];
  const int blocks = (total_rows + 3) / 4;
  if (kind == DenseWeight::Kind::kQ8SoA) {
    if (n_tokens == 1)
      hipLaunchKernelGGL((Q8MultiLinearKernel<1>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 2)
      hipLaunchKernelGGL((Q8MultiLinearKernel<2>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 3)
      hipLaunchKernelGGL((Q8MultiLinearKernel<3>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 4)
      hipLaunchKernelGGL((Q8MultiLinearKernel<4>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 5)
      hipLaunchKernelGGL((Q8MultiLinearKernel<5>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 6)
      hipLaunchKernelGGL((Q8MultiLinearKernel<6>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else
      hipLaunchKernelGGL((Q8MultiLinearKernel<7>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
  } else {
    if (n_tokens == 1)
      hipLaunchKernelGGL((Q4MultiLinearKernel<1>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 2)
      hipLaunchKernelGGL((Q4MultiLinearKernel<2>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 3)
      hipLaunchKernelGGL((Q4MultiLinearKernel<3>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 4)
      hipLaunchKernelGGL((Q4MultiLinearKernel<4>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 5)
      hipLaunchKernelGGL((Q4MultiLinearKernel<5>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else if (n_tokens == 6)
      hipLaunchKernelGGL((Q4MultiLinearKernel<6>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
    else
      hipLaunchKernelGGL((Q4MultiLinearKernel<7>), dim3(blocks), dim3(128), 0, stream, proj, x, in_dim, total_rows);
  }
  return hipGetLastError() == hipSuccess;
}

bool IsRdna3DenseWmmaAvailable() { return IsRdna3Device(); }

bool LaunchPackF32ToX16(const float* x, std::uint16_t* x16, int n_tokens,
                        int in_dim, hipStream_t stream) {
  if (n_tokens <= 0 || in_dim <= 0) return true;
  const int n16 = (n_tokens + 15) & ~15;
  auto* dst = reinterpret_cast<_Float16*>(x16);
  if ((in_dim & 7) == 0 && (reinterpret_cast<std::uintptr_t>(x) & 15) == 0 &&
      (reinterpret_cast<std::uintptr_t>(x16) & 15) == 0) {
    const std::size_t vecs =
        static_cast<std::size_t>(n16) * static_cast<std::size_t>(in_dim >> 3);
    const std::size_t blocks = (vecs + 255u) / 256u;
    hipLaunchKernelGGL(PackF32ToX16Vec8Kernel,
                       dim3(static_cast<unsigned>(blocks)), dim3(256), 0,
                       stream, x, dst, n_tokens, in_dim);
    return hipGetLastError() == hipSuccess;
  }
  const std::size_t total =
      static_cast<std::size_t>(n16) * static_cast<std::size_t>(in_dim);
  const std::size_t blocks = (total + 255u) / 256u;
  hipLaunchKernelGGL(PackF32ToX16ScalarKernel,
                     dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream,
                     x, dst, n_tokens, in_dim);
  return hipGetLastError() == hipSuccess;
}

bool LaunchDenseLinearX16(DenseWeight w, const std::uint16_t* x16, float* y,
                          int n_tokens, int in_dim, int out_dim, bool add_to_y,
                          hipStream_t stream, float relu_clamp) {
  if (n_tokens <= 0 || out_dim <= 0) return true;
  if (w.kind == DenseWeight::Kind::kBf16 || (in_dim & 63) != 0 ||
      !IsRdna3Device()) {
    return false;
  }
  if (w.kind == DenseWeight::Kind::kQ4SoA) {
    return LaunchDenseWmmaDispatch<true, false>(
        w.q4.qs, w.q4.scales, x16, y, n_tokens, in_dim, out_dim, add_to_y,
        relu_clamp, stream);
  }
  return LaunchDenseWmmaDispatch<false, false>(
      w.q8.qs, w.q8.scales, x16, y, n_tokens, in_dim, out_dim, add_to_y,
      relu_clamp, stream);
}

bool LaunchDenseLinearX16Crelu2ToX16(DenseWeight w, const std::uint16_t* x16,
                                     std::uint16_t* y_x16, int n_tokens,
                                     int in_dim, int out_dim, float relu_clamp,
                                     hipStream_t stream) {
  if (n_tokens <= 0 || out_dim <= 0) return true;
  if (w.kind == DenseWeight::Kind::kBf16 || (in_dim & 63) != 0 ||
      (out_dim & 15) != 0 || !IsRdna3Device()) {
    return false;
  }
  if (w.kind == DenseWeight::Kind::kQ4SoA) {
    return LaunchDenseWmmaDispatch<true, true>(
        w.q4.qs, w.q4.scales, x16, y_x16, n_tokens, in_dim, out_dim, false,
        relu_clamp, stream);
  }
  return LaunchDenseWmmaDispatch<false, true>(
      w.q8.qs, w.q8.scales, x16, y_x16, n_tokens, in_dim, out_dim, false,
      relu_clamp, stream);
}

bool LaunchDenseLinear(void* hipblas_handle, DenseWeight w, const float* x,
                       float* y, std::uint16_t* x_bf16_scratch,
                       std::uint16_t* w_bf16_scratch, int n_tokens, int in_dim,
                       int out_dim, bool add_to_y, hipStream_t stream,
                       float relu_clamp) {
  if (n_tokens <= 0 || out_dim <= 0) return true;
  if (w.kind == DenseWeight::Kind::kBf16) {
    return LaunchBf16Linear(hipblas_handle, w.bf16, x, y, x_bf16_scratch,
                            n_tokens, in_dim, out_dim, add_to_y, stream,
                            relu_clamp);
  }
  if ((in_dim & 31) != 0) return false;
  if (n_tokens > 8 && (n_tokens & 15) == 0 && (in_dim & 63) == 0 &&
      x_bf16_scratch != nullptr && IsRdna3Device()) {
    return LaunchPackF32ToX16(x, x_bf16_scratch, n_tokens, in_dim, stream) &&
           LaunchDenseLinearX16(w, x_bf16_scratch, y, n_tokens, in_dim, out_dim,
                                add_to_y, stream, relu_clamp);
  }
  if (n_tokens > 8 && hipblas_handle != nullptr && x_bf16_scratch != nullptr &&
      w_bf16_scratch != nullptr) {
    const bool ok = (w.kind == DenseWeight::Kind::kQ8SoA)
                        ? LaunchDequantQ8ToBf16(w.q8, w_bf16_scratch, out_dim,
                                                in_dim, stream)
                        : LaunchDequantQ4ToBf16(w.q4, w_bf16_scratch, out_dim,
                                                in_dim, stream);
    if (!ok) return false;
    return LaunchBf16Linear(hipblas_handle, w_bf16_scratch, x, y,
                            x_bf16_scratch, n_tokens, in_dim, out_dim, add_to_y,
                            stream, relu_clamp);
  }

  const int blocks = (out_dim + 3) / 4;
  if (w.kind == DenseWeight::Kind::kQ8SoA) {
    if (n_tokens <= 7 && out_dim <= 1024 && in_dim >= 1024) {
      if (n_tokens == 1)
        hipLaunchKernelGGL((Q8GemvSplitKSmallOutKernel<1>), dim3(out_dim), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
      else if (n_tokens == 2)
        hipLaunchKernelGGL((Q8GemvSplitKSmallOutKernel<2>), dim3(out_dim), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
      else if (n_tokens == 3)
        hipLaunchKernelGGL((Q8GemvSplitKSmallOutKernel<3>), dim3(out_dim), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
      else if (n_tokens == 4)
        hipLaunchKernelGGL((Q8GemvSplitKSmallOutKernel<4>), dim3(out_dim), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
      else if (n_tokens == 5)
        hipLaunchKernelGGL((Q8GemvSplitKSmallOutKernel<5>), dim3(out_dim), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
      else if (n_tokens == 6)
        hipLaunchKernelGGL((Q8GemvSplitKSmallOutKernel<6>), dim3(out_dim), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
      else
        hipLaunchKernelGGL((Q8GemvSplitKSmallOutKernel<7>), dim3(out_dim), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
      return hipGetLastError() == hipSuccess;
    }
    if (n_tokens == 1)
      hipLaunchKernelGGL((Q8GemvSmallBatchKernel<1, true>), dim3(blocks), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, 1, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 2)
      hipLaunchKernelGGL((Q8GemvSmallBatchKernel<2, true>), dim3(blocks), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, 2, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 3)
      hipLaunchKernelGGL((Q8GemvSmallBatchKernel<3, true>), dim3(blocks), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, 3, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 4)
      hipLaunchKernelGGL((Q8GemvSmallBatchKernel<4, true>), dim3(blocks), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, 4, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 5)
      hipLaunchKernelGGL((Q8GemvSmallBatchKernel<5, true>), dim3(blocks), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, 5, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 6)
      hipLaunchKernelGGL((Q8GemvSmallBatchKernel<6, true>), dim3(blocks), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, 6, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 7)
      hipLaunchKernelGGL((Q8GemvSmallBatchKernel<7, true>), dim3(blocks), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x, y, 7, in_dim, out_dim, add_to_y, relu_clamp);
    else {
      for (int t0 = 0; t0 < n_tokens; t0 += 8) {
        const int chunk = std::min(8, n_tokens - t0);
        hipLaunchKernelGGL((Q8GemvSmallBatchKernel<8, false>), dim3(blocks), dim3(128), 0, stream, w.q8.qs, w.q8.scales, x + static_cast<std::size_t>(t0) * in_dim, y + static_cast<std::size_t>(t0) * out_dim, chunk, in_dim, out_dim, add_to_y, relu_clamp);
        if (hipGetLastError() != hipSuccess) return false;
      }
      return true;
    }
    return hipGetLastError() == hipSuccess;
  }

  // Q4SoA path
  if (n_tokens <= 7 && out_dim <= 1024 && in_dim >= 1024) {
    if (n_tokens == 1)
      hipLaunchKernelGGL((Q4GemvSplitKSmallOutKernel<1>), dim3(out_dim), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 2)
      hipLaunchKernelGGL((Q4GemvSplitKSmallOutKernel<2>), dim3(out_dim), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 3)
      hipLaunchKernelGGL((Q4GemvSplitKSmallOutKernel<3>), dim3(out_dim), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 4)
      hipLaunchKernelGGL((Q4GemvSplitKSmallOutKernel<4>), dim3(out_dim), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 5)
      hipLaunchKernelGGL((Q4GemvSplitKSmallOutKernel<5>), dim3(out_dim), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
    else if (n_tokens == 6)
      hipLaunchKernelGGL((Q4GemvSplitKSmallOutKernel<6>), dim3(out_dim), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
    else
      hipLaunchKernelGGL((Q4GemvSplitKSmallOutKernel<7>), dim3(out_dim), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, in_dim, out_dim, add_to_y, relu_clamp);
    return hipGetLastError() == hipSuccess;
  }
  if (n_tokens == 1)
    hipLaunchKernelGGL((Q4GemvSmallBatchKernel<1, true>), dim3(blocks), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, 1, in_dim, out_dim, add_to_y, relu_clamp);
  else if (n_tokens == 2)
    hipLaunchKernelGGL((Q4GemvSmallBatchKernel<2, true>), dim3(blocks), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, 2, in_dim, out_dim, add_to_y, relu_clamp);
  else if (n_tokens == 3)
    hipLaunchKernelGGL((Q4GemvSmallBatchKernel<3, true>), dim3(blocks), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, 3, in_dim, out_dim, add_to_y, relu_clamp);
  else if (n_tokens == 4)
    hipLaunchKernelGGL((Q4GemvSmallBatchKernel<4, true>), dim3(blocks), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, 4, in_dim, out_dim, add_to_y, relu_clamp);
  else if (n_tokens == 5)
    hipLaunchKernelGGL((Q4GemvSmallBatchKernel<5, true>), dim3(blocks), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, 5, in_dim, out_dim, add_to_y, relu_clamp);
  else if (n_tokens == 6)
    hipLaunchKernelGGL((Q4GemvSmallBatchKernel<6, true>), dim3(blocks), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, 6, in_dim, out_dim, add_to_y, relu_clamp);
  else if (n_tokens == 7)
    hipLaunchKernelGGL((Q4GemvSmallBatchKernel<7, true>), dim3(blocks), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x, y, 7, in_dim, out_dim, add_to_y, relu_clamp);
  else {
    for (int t0 = 0; t0 < n_tokens; t0 += 8) {
      const int chunk = std::min(8, n_tokens - t0);
      hipLaunchKernelGGL((Q4GemvSmallBatchKernel<8, false>), dim3(blocks), dim3(128), 0, stream, w.q4.qs, w.q4.scales, x + static_cast<std::size_t>(t0) * in_dim, y + static_cast<std::size_t>(t0) * out_dim, chunk, in_dim, out_dim, add_to_y, relu_clamp);
      if (hipGetLastError() != hipSuccess) return false;
    }
    return true;
  }
  return hipGetLastError() == hipSuccess;
}

bool LaunchBf16MultiLinear(const MultiBf16Proj& proj, const float* x,
                           int n_tokens, int in_dim, hipStream_t stream) {
  if (n_tokens <= 0 || proj.count <= 0) return true;
  int total_rows = 0;
  for (int i = 0; i < proj.count; ++i) total_rows += proj.out_dim[i];
  const int blocks = (total_rows + 3) / 4;
  if (n_tokens == 1) {
    hipLaunchKernelGGL((Bf16MultiLinearKernel<1>), dim3(blocks), dim3(128), 0,
                       stream, proj, x, in_dim, total_rows);
  } else if (n_tokens == 2) {
    hipLaunchKernelGGL((Bf16MultiLinearKernel<2>), dim3(blocks), dim3(128), 0,
                       stream, proj, x, in_dim, total_rows);
  } else if (n_tokens == 3) {
    hipLaunchKernelGGL((Bf16MultiLinearKernel<3>), dim3(blocks), dim3(128), 0,
                       stream, proj, x, in_dim, total_rows);
  } else if (n_tokens == 4) {
    hipLaunchKernelGGL((Bf16MultiLinearKernel<4>), dim3(blocks), dim3(128), 0,
                       stream, proj, x, in_dim, total_rows);
  } else if (n_tokens == 5) {
    hipLaunchKernelGGL((Bf16MultiLinearKernel<5>), dim3(blocks), dim3(128), 0,
                       stream, proj, x, in_dim, total_rows);
  } else if (n_tokens == 6) {
    hipLaunchKernelGGL((Bf16MultiLinearKernel<6>), dim3(blocks), dim3(128), 0,
                       stream, proj, x, in_dim, total_rows);
  } else if (n_tokens == 7) {
    hipLaunchKernelGGL((Bf16MultiLinearKernel<7>), dim3(blocks), dim3(128), 0,
                       stream, proj, x, in_dim, total_rows);
  } else {
    return false;
  }
  return hipGetLastError() == hipSuccess;
}

bool LaunchBf16Linear(void* hipblas_handle, const std::uint16_t* w_bf16,
                      const float* x, float* y, std::uint16_t* x_bf16_scratch,
                      int n_tokens, int in_dim, int out_dim, bool add_to_y,
                      hipStream_t stream, float relu_clamp) {
  if (n_tokens <= 0 || out_dim <= 0) return true;
  if (n_tokens <= 8 || hipblas_handle == nullptr || x_bf16_scratch == nullptr) {
    // Split-K (4 waves/row = 1 block/row) for small out_dim <= 1024 to saturate all 40 CUs!
    if (n_tokens <= 7 && out_dim <= 1024 && in_dim >= 1024 && (in_dim & 7) == 0) {
      if (n_tokens == 1) {
        hipLaunchKernelGGL((Bf16GemvSplitKSmallOutKernel<1>), dim3(out_dim),
                           dim3(128), 0, stream, w_bf16, x, y, in_dim, out_dim,
                           add_to_y, relu_clamp);
      } else if (n_tokens == 2) {
        hipLaunchKernelGGL((Bf16GemvSplitKSmallOutKernel<2>), dim3(out_dim),
                           dim3(128), 0, stream, w_bf16, x, y, in_dim, out_dim,
                           add_to_y, relu_clamp);
      } else if (n_tokens == 3) {
        hipLaunchKernelGGL((Bf16GemvSplitKSmallOutKernel<3>), dim3(out_dim),
                           dim3(128), 0, stream, w_bf16, x, y, in_dim, out_dim,
                           add_to_y, relu_clamp);
      } else if (n_tokens == 4) {
        hipLaunchKernelGGL((Bf16GemvSplitKSmallOutKernel<4>), dim3(out_dim),
                           dim3(128), 0, stream, w_bf16, x, y, in_dim, out_dim,
                           add_to_y, relu_clamp);
      } else if (n_tokens == 5) {
        hipLaunchKernelGGL((Bf16GemvSplitKSmallOutKernel<5>), dim3(out_dim),
                           dim3(128), 0, stream, w_bf16, x, y, in_dim, out_dim,
                           add_to_y, relu_clamp);
      } else if (n_tokens == 6) {
        hipLaunchKernelGGL((Bf16GemvSplitKSmallOutKernel<6>), dim3(out_dim),
                           dim3(128), 0, stream, w_bf16, x, y, in_dim, out_dim,
                           add_to_y, relu_clamp);
      } else {
        hipLaunchKernelGGL((Bf16GemvSplitKSmallOutKernel<7>), dim3(out_dim),
                           dim3(128), 0, stream, w_bf16, x, y, in_dim, out_dim,
                           add_to_y, relu_clamp);
      }
      return hipGetLastError() == hipSuccess;
    }

    const int blocks = (out_dim + 3) / 4;
    if (n_tokens == 1) {
      hipLaunchKernelGGL((Bf16GemvSmallBatchKernel<1, true>), dim3(blocks),
                         dim3(128), 0, stream, w_bf16, x, y, 1, in_dim, out_dim,
                         add_to_y, relu_clamp);
    } else if (n_tokens == 2) {
      hipLaunchKernelGGL((Bf16GemvSmallBatchKernel<2, true>), dim3(blocks),
                         dim3(128), 0, stream, w_bf16, x, y, 2, in_dim, out_dim,
                         add_to_y, relu_clamp);
    } else if (n_tokens == 3) {
      hipLaunchKernelGGL((Bf16GemvSmallBatchKernel<3, true>), dim3(blocks),
                         dim3(128), 0, stream, w_bf16, x, y, 3, in_dim, out_dim,
                         add_to_y, relu_clamp);
    } else if (n_tokens == 4) {
      hipLaunchKernelGGL((Bf16GemvSmallBatchKernel<4, true>), dim3(blocks),
                         dim3(128), 0, stream, w_bf16, x, y, 4, in_dim, out_dim,
                         add_to_y, relu_clamp);
    } else if (n_tokens == 5) {
      hipLaunchKernelGGL((Bf16GemvSmallBatchKernel<5, true>), dim3(blocks),
                         dim3(128), 0, stream, w_bf16, x, y, 5, in_dim, out_dim,
                         add_to_y, relu_clamp);
    } else if (n_tokens == 6) {
      hipLaunchKernelGGL((Bf16GemvSmallBatchKernel<6, true>), dim3(blocks),
                         dim3(128), 0, stream, w_bf16, x, y, 6, in_dim, out_dim,
                         add_to_y, relu_clamp);
    } else if (n_tokens == 7) {
      hipLaunchKernelGGL((Bf16GemvSmallBatchKernel<7, true>), dim3(blocks),
                         dim3(128), 0, stream, w_bf16, x, y, 7, in_dim, out_dim,
                         add_to_y, relu_clamp);
    } else if (n_tokens <= 8) {
      hipLaunchKernelGGL((Bf16GemvSmallBatchKernel<8, false>), dim3(blocks),
                         dim3(128), 0, stream, w_bf16, x, y, n_tokens, in_dim,
                         out_dim, add_to_y, relu_clamp);
    } else {
      // Fallback loop in chunks of 8 if no hipBLAS handle was provided.
      for (int t0 = 0; t0 < n_tokens; t0 += 8) {
        const int chunk = std::min(8, n_tokens - t0);
        hipLaunchKernelGGL((Bf16GemvSmallBatchKernel<8, false>), dim3(blocks),
                           dim3(128), 0, stream, w_bf16,
                           x + static_cast<std::size_t>(t0) * in_dim,
                           y + static_cast<std::size_t>(t0) * out_dim, chunk,
                           in_dim, out_dim, add_to_y, relu_clamp);
        if (hipGetLastError() != hipSuccess) return false;
      }
      return true;
    }
    return hipGetLastError() == hipSuccess;
  }

  // Prefill path: pre-convert X once F32->BF16, then auto-tuned hipBLASLt
  // (~24+ TFLOPs on gfx1151, 4.3x faster than default hipblasGemmEx!), falling
  // back to native RDNA 3.5 WMMA GEMM or hipBLAS GemmEx.
  if (!LaunchF32ToBf16(x, x_bf16_scratch,
                       static_cast<std::size_t>(n_tokens) * in_dim, stream)) {
    return false;
  }
  if (n_tokens >= 32 && out_dim >= 64 &&
      HipblasLtBf16Cache::Instance().Run(w_bf16, x_bf16_scratch, y, n_tokens,
                                         in_dim, out_dim, add_to_y, stream)) {
    return true;
  }
  if (IsRdna3Device() && (in_dim & 31) == 0 && out_dim >= 16) {
    if (n_tokens <= 32 || out_dim < 128) {
      const dim3 grid((n_tokens + 31) / 32, (out_dim + 63) / 64);
      hipLaunchKernelGGL((Bf16WmmaGemmKernel<1, 2>), grid, dim3(64), 0, stream,
                         w_bf16, x_bf16_scratch, y, n_tokens, in_dim, out_dim,
                         add_to_y);
    } else {
      const dim3 grid((n_tokens + 63) / 64, (out_dim + 127) / 128);
      hipLaunchKernelGGL((Bf16WmmaGemmKernel<2, 4>), grid, dim3(256), 0, stream,
                         w_bf16, x_bf16_scratch, y, n_tokens, in_dim, out_dim,
                         add_to_y);
    }
    return hipGetLastError() == hipSuccess;
  }

  // Fallback prefill path: hipBLAS GemmEx.
  auto handle = reinterpret_cast<hipblasHandle_t>(hipblas_handle);
  if (hipblasSetStream(handle, stream) != HIPBLAS_STATUS_SUCCESS) return false;
  const float alpha = 1.0f;
  const float beta = add_to_y ? 1.0f : 0.0f;
  const hipblasStatus_t st = hipblasGemmEx(
      handle, HIPBLAS_OP_T, HIPBLAS_OP_N, out_dim, n_tokens, in_dim, &alpha,
      w_bf16, HIP_R_16BF, in_dim, x_bf16_scratch, HIP_R_16BF, in_dim, &beta, y,
      HIP_R_32F, out_dim, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
  return st == HIPBLAS_STATUS_SUCCESS;
}

bool LaunchF32Linear(void* hipblas_handle, const float* w_f32, const float* x,
                     float* y, int n_tokens, int in_dim, int out_dim,
                     bool add_to_y, hipStream_t stream) {
  if (n_tokens <= 0 || out_dim <= 0) return true;
  if (n_tokens <= 8 || hipblas_handle == nullptr) {
    if (n_tokens <= 7 && out_dim <= 1024 && in_dim >= 1024 && (in_dim & 3) == 0) {
      if (n_tokens == 1) {
        hipLaunchKernelGGL((F32GemvSplitKSmallOutKernel<1>), dim3(out_dim),
                           dim3(128), 0, stream, w_f32, x, y, in_dim, out_dim,
                           add_to_y);
      } else if (n_tokens == 2) {
        hipLaunchKernelGGL((F32GemvSplitKSmallOutKernel<2>), dim3(out_dim),
                           dim3(128), 0, stream, w_f32, x, y, in_dim, out_dim,
                           add_to_y);
      } else if (n_tokens == 3) {
        hipLaunchKernelGGL((F32GemvSplitKSmallOutKernel<3>), dim3(out_dim),
                           dim3(128), 0, stream, w_f32, x, y, in_dim, out_dim,
                           add_to_y);
      } else if (n_tokens == 4) {
        hipLaunchKernelGGL((F32GemvSplitKSmallOutKernel<4>), dim3(out_dim),
                           dim3(128), 0, stream, w_f32, x, y, in_dim, out_dim,
                           add_to_y);
      } else if (n_tokens == 5) {
        hipLaunchKernelGGL((F32GemvSplitKSmallOutKernel<5>), dim3(out_dim),
                           dim3(128), 0, stream, w_f32, x, y, in_dim, out_dim,
                           add_to_y);
      } else if (n_tokens == 6) {
        hipLaunchKernelGGL((F32GemvSplitKSmallOutKernel<6>), dim3(out_dim),
                           dim3(128), 0, stream, w_f32, x, y, in_dim, out_dim,
                           add_to_y);
      } else {
        hipLaunchKernelGGL((F32GemvSplitKSmallOutKernel<7>), dim3(out_dim),
                           dim3(128), 0, stream, w_f32, x, y, in_dim, out_dim,
                           add_to_y);
      }
      return hipGetLastError() == hipSuccess;
    }
    const int blocks = (out_dim + 3) / 4;
    if (n_tokens == 1) {
      hipLaunchKernelGGL((F32GemvSmallBatchKernel<1, true>), dim3(blocks),
                         dim3(128), 0, stream, w_f32, x, y, 1, in_dim, out_dim,
                         add_to_y);
    } else if (n_tokens == 2) {
      hipLaunchKernelGGL((F32GemvSmallBatchKernel<2, true>), dim3(blocks),
                         dim3(128), 0, stream, w_f32, x, y, 2, in_dim, out_dim,
                         add_to_y);
    } else if (n_tokens == 3) {
      hipLaunchKernelGGL((F32GemvSmallBatchKernel<3, true>), dim3(blocks),
                         dim3(128), 0, stream, w_f32, x, y, 3, in_dim, out_dim,
                         add_to_y);
    } else if (n_tokens == 4) {
      hipLaunchKernelGGL((F32GemvSmallBatchKernel<4, true>), dim3(blocks),
                         dim3(128), 0, stream, w_f32, x, y, 4, in_dim, out_dim,
                         add_to_y);
    } else if (n_tokens == 5) {
      hipLaunchKernelGGL((F32GemvSmallBatchKernel<5, true>), dim3(blocks),
                         dim3(128), 0, stream, w_f32, x, y, 5, in_dim, out_dim,
                         add_to_y);
    } else if (n_tokens == 6) {
      hipLaunchKernelGGL((F32GemvSmallBatchKernel<6, true>), dim3(blocks),
                         dim3(128), 0, stream, w_f32, x, y, 6, in_dim, out_dim,
                         add_to_y);
    } else if (n_tokens == 7) {
      hipLaunchKernelGGL((F32GemvSmallBatchKernel<7, true>), dim3(blocks),
                         dim3(128), 0, stream, w_f32, x, y, 7, in_dim, out_dim,
                         add_to_y);
    } else {
      for (int t0 = 0; t0 < n_tokens; t0 += 8) {
        const int chunk = std::min(8, n_tokens - t0);
        hipLaunchKernelGGL((F32GemvSmallBatchKernel<8, false>), dim3(blocks),
                           dim3(128), 0, stream, w_f32,
                           x + static_cast<std::size_t>(t0) * in_dim,
                           y + static_cast<std::size_t>(t0) * out_dim, chunk,
                           in_dim, out_dim, add_to_y);
        if (hipGetLastError() != hipSuccess) return false;
      }
      return true;
    }
    return hipGetLastError() == hipSuccess;
  }
  auto handle = reinterpret_cast<hipblasHandle_t>(hipblas_handle);
  if (hipblasSetStream(handle, stream) != HIPBLAS_STATUS_SUCCESS) return false;
  const float alpha = 1.0f;
  const float beta = add_to_y ? 1.0f : 0.0f;
  const hipblasStatus_t st =
      hipblasSgemm(handle, HIPBLAS_OP_T, HIPBLAS_OP_N, out_dim, n_tokens,
                   in_dim, &alpha, w_f32, in_dim, x, in_dim, &beta, y, out_dim);
  return st == HIPBLAS_STATUS_SUCCESS;
}

bool LaunchMxfp4MoeUpAct(const float* latent, Mxfp4SoA up_exps,
                         const std::int32_t* topk_ids, float* mid_out,
                         int n_tokens, int top_k, int d_latent, int n_ff_exp,
                         float clamp_limit, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  const dim3 grid((n_ff_exp + 3) / 4, n_tokens * top_k);
  hipLaunchKernelGGL(Mxfp4MoeUpActKernel, grid, dim3(128), 0, stream, latent,
                     up_exps.qs, up_exps.scales, topk_ids, mid_out, n_tokens,
                     top_k, d_latent, n_ff_exp, clamp_limit);
  return hipGetLastError() == hipSuccess;
}

bool LaunchMxfp4MoeDownAccum(const float* mid_in, Mxfp4SoA down_exps,
                             const std::int32_t* topk_ids,
                             const float* topk_weights, float* latent_out,
                             int n_tokens, int top_k, int d_latent,
                             int n_ff_exp, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  if (n_tokens == 1) {
    const dim3 grid((d_latent + 1) / 2, 1);
    hipLaunchKernelGGL((Mxfp4MoeDownAccumKernel<2>), grid, dim3(64), 0, stream,
                       mid_in, down_exps.qs, down_exps.scales, topk_ids,
                       topk_weights, latent_out, 1, top_k, d_latent, n_ff_exp);
  } else {
    const dim3 grid((d_latent + 3) / 4, n_tokens);
    hipLaunchKernelGGL((Mxfp4MoeDownAccumKernel<4>), grid, dim3(128), 0, stream,
                       mid_in, down_exps.qs, down_exps.scales, topk_ids,
                       topk_weights, latent_out, n_tokens, top_k, d_latent,
                       n_ff_exp);
  }
  return hipGetLastError() == hipSuccess;
}

bool LaunchMxfp4MoeSmallGrouped(const float* latent, Mxfp4SoA up_exps,
                                Mxfp4SoA down_exps,
                                const std::int32_t* topk_ids,
                                const float* topk_weights, float* latent_out,
                                const MoeGroupScratch& scratch, int n_tokens,
                                int top_k, int d_latent, int n_ff_exp,
                                float clamp_limit, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  const int total_pairs = n_tokens * top_k;
  if (total_pairs > kMaxSmallPairs || scratch.down_tmp == nullptr) {
    return LaunchMxfp4MoeUpAct(latent, up_exps, topk_ids, scratch.mid_buf,
                               n_tokens, top_k, d_latent, n_ff_exp, clamp_limit,
                               stream) &&
           LaunchMxfp4MoeDownAccum(scratch.mid_buf, down_exps, topk_ids,
                                   topk_weights, latent_out, n_tokens, top_k,
                                   d_latent, n_ff_exp, stream);
  }
  if (hipMemsetAsync(latent_out, 0,
                     static_cast<std::size_t>(n_tokens) * d_latent *
                         sizeof(float),
                     stream) != hipSuccess) {
    return false;
  }
  hipLaunchKernelGGL(MoeSmallBatchGroupKernel, dim3(1), dim3(128), 0, stream,
                     topk_ids, scratch.expert_counts, scratch.expert_offsets,
                     scratch.sorted_pair_idx, total_pairs);
  if (hipGetLastError() != hipSuccess) return false;

  const dim3 up_grid((n_ff_exp + 3) / 4, total_pairs);
  const dim3 down_grid((d_latent + 3) / 4, total_pairs);
  if (n_tokens <= 4) {
    hipLaunchKernelGGL((Mxfp4MoeSmallGroupUpActKernel<4>), up_grid, dim3(128),
                       0, stream, latent, up_exps.qs, up_exps.scales,
                       scratch.expert_counts, scratch.expert_offsets,
                       scratch.sorted_pair_idx, scratch.mid_buf, total_pairs,
                       top_k, d_latent, n_ff_exp, clamp_limit);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL((Mxfp4MoeSmallGroupDownKernel<4>), down_grid, dim3(128),
                       0, stream, scratch.mid_buf, down_exps.qs,
                       down_exps.scales, scratch.expert_counts,
                       scratch.expert_offsets, scratch.sorted_pair_idx,
                       topk_weights, latent_out, total_pairs, top_k, d_latent,
                       n_ff_exp);
    return hipGetLastError() == hipSuccess;
  } else {
    hipLaunchKernelGGL((Mxfp4MoeSmallGroupUpActKernel<8>), up_grid, dim3(128),
                       0, stream, latent, up_exps.qs, up_exps.scales,
                       scratch.expert_counts, scratch.expert_offsets,
                       scratch.sorted_pair_idx, scratch.mid_buf, total_pairs,
                       top_k, d_latent, n_ff_exp, clamp_limit);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL((Mxfp4MoeSmallGroupDownKernel<8>), down_grid, dim3(128),
                       0, stream, scratch.mid_buf, down_exps.qs,
                       down_exps.scales, scratch.expert_counts,
                       scratch.expert_offsets, scratch.sorted_pair_idx,
                       topk_weights, latent_out, total_pairs, top_k, d_latent,
                       n_ff_exp);
    return hipGetLastError() == hipSuccess;
  }
}

bool LaunchMxfp4MoeQ8Small(const float* latent, Mxfp4SoA up_exps,
                           Mxfp4SoA down_exps,
                           const std::int32_t* topk_ids,
                           const float* topk_weights, float* latent_out,
                           const MoeGroupScratch& scratch, int n_tokens,
                           int top_k, int d_latent, int n_ff_exp,
                           float clamp_limit, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  const int total_pairs = n_tokens * top_k;
  if (n_tokens > 8 || total_pairs > kMaxSmallPairs || (d_latent & 31) != 0 ||
      (n_ff_exp & 31) != 0 || scratch.latent_q8 == nullptr ||
      scratch.latent_q8_d == nullptr || scratch.mid_q8_d == nullptr ||
      scratch.mid_buf == nullptr || scratch.down_tmp == nullptr) {
    return false;
  }

  const int q8_blks = (n_tokens * (d_latent >> 5) + 7) / 8;
  hipLaunchKernelGGL(RoundF32ToQ8Kernel, dim3(q8_blks), dim3(256), 0, stream,
                     latent, scratch.latent_q8, scratch.latent_q8_d, n_tokens,
                     d_latent);
  if (hipGetLastError() != hipSuccess) return false;

  auto* mid_q8 = reinterpret_cast<std::int8_t*>(scratch.mid_buf);
  const dim3 up_grid(n_ff_exp / 32, total_pairs);
  const dim3 down_grid((d_latent + 3) / 4, total_pairs);

  if (n_tokens == 1) {
    hipLaunchKernelGGL(Mxfp4MoeQ8UpAct1Kernel, up_grid, dim3(256), 0, stream,
                       scratch.latent_q8, scratch.latent_q8_d, up_exps.qs,
                       up_exps.scales, topk_ids, mid_q8, scratch.mid_q8_d,
                       d_latent, n_ff_exp, clamp_limit);
    if (hipGetLastError() != hipSuccess) return false;
    hipLaunchKernelGGL(Mxfp4MoeQ8Down1Kernel, down_grid, dim3(128), 0, stream,
                       mid_q8, scratch.mid_q8_d, down_exps.qs, down_exps.scales,
                       topk_ids, scratch.down_tmp, d_latent, n_ff_exp);
    if (hipGetLastError() != hipSuccess) return false;
  } else {
    hipLaunchKernelGGL(MoeSmallBatchGroupByCountKernel, dim3(1), dim3(128), 0,
                       stream, topk_ids, scratch.expert_counts,
                       scratch.expert_offsets, scratch.sorted_pair_idx,
                       total_pairs);
    if (hipGetLastError() != hipSuccess) return false;

    auto launch_up = [&](auto nt_tag, int lo, int hi) -> bool {
      constexpr int kNT = decltype(nt_tag)::value;
      hipLaunchKernelGGL((Mxfp4MoeQ8UpActBucketKernel<kNT>), up_grid, dim3(256),
                         0, stream, scratch.latent_q8, scratch.latent_q8_d,
                         up_exps.qs, up_exps.scales, scratch.expert_counts,
                         scratch.expert_offsets, scratch.sorted_pair_idx,
                         mid_q8, scratch.mid_q8_d, total_pairs, top_k, d_latent,
                         n_ff_exp, clamp_limit, lo, hi);
      return hipGetLastError() == hipSuccess;
    };
    auto launch_dn = [&](auto nt_tag, int lo, int hi) -> bool {
      constexpr int kNT = decltype(nt_tag)::value;
      hipLaunchKernelGGL((Mxfp4MoeQ8DownBucketKernel<kNT>), down_grid,
                         dim3(128), 0, stream, mid_q8, scratch.mid_q8_d,
                         down_exps.qs, down_exps.scales, scratch.expert_counts,
                         scratch.expert_offsets, scratch.sorted_pair_idx,
                         scratch.down_tmp, total_pairs, d_latent, n_ff_exp, lo,
                         hi);
      return hipGetLastError() == hipSuccess;
    };

    if (!launch_up(std::integral_constant<int, 1>{}, 0, 1) ||
        !launch_up(std::integral_constant<int, 2>{}, 1, 2) ||
        (n_tokens >= 3 && !launch_up(std::integral_constant<int, 4>{}, 2, 4)) ||
        (n_tokens >= 5 && !launch_up(std::integral_constant<int, 8>{}, 4, 8))) {
      return false;
    }
    if (!launch_dn(std::integral_constant<int, 1>{}, 0, 1) ||
        !launch_dn(std::integral_constant<int, 2>{}, 1, 2) ||
        (n_tokens >= 3 && !launch_dn(std::integral_constant<int, 4>{}, 2, 4)) ||
        (n_tokens >= 5 && !launch_dn(std::integral_constant<int, 8>{}, 4, 8))) {
      return false;
    }
  }

  hipLaunchKernelGGL(MoeWeightedSumKernel, dim3((d_latent + 255) / 256, n_tokens),
                     dim3(256), 0, stream, scratch.down_tmp, topk_weights,
                     latent_out, n_tokens, top_k, d_latent);
  return hipGetLastError() == hipSuccess;
}

bool LaunchMxfp4MoeGrouped(const float* latent, Mxfp4SoA up_exps,
                           Mxfp4SoA down_exps, const std::int32_t* topk_ids,
                           const float* topk_weights, float* latent_out,
                           const MoeGroupScratch& scratch, int n_tokens,
                           int n_experts, int top_k, int d_latent, int n_ff_exp,
                           float clamp_limit, hipStream_t stream) {
  if (n_tokens <= 0) return true;
  const int total_pairs = n_tokens * top_k;
  if (hipMemsetAsync(scratch.expert_counts, 0,
                     static_cast<std::size_t>(n_experts) * sizeof(std::int32_t),
                     stream) != hipSuccess) {
    return false;
  }
  const int p_blocks = (total_pairs + 255) / 256;
  hipLaunchKernelGGL(MoeCountExpertsKernel, dim3(p_blocks), dim3(256), 0,
                     stream, topk_ids, scratch.expert_counts, total_pairs,
                     n_experts);
  if (hipGetLastError() != hipSuccess) return false;
  hipLaunchKernelGGL(MoePrefixSumKernel, dim3(1), dim3(1), 0, stream,
                     scratch.expert_counts, scratch.expert_offsets, n_experts);
  if (hipGetLastError() != hipSuccess) return false;
  hipLaunchKernelGGL(MoeScatterPairsKernel, dim3(p_blocks), dim3(256), 0,
                     stream, topk_ids, scratch.expert_counts,
                     scratch.sorted_pair_idx, total_pairs, n_experts);
  if (hipGetLastError() != hipSuccess) return false;

  if (IsRdna3Device() && (d_latent & 127) == 0 && (n_ff_exp & 127) == 0 &&
      scratch.latent_bf16 != nullptr && scratch.down_tmp != nullptr) {
    if (!LaunchF32ToF16(latent, scratch.latent_bf16,
                        static_cast<std::size_t>(n_tokens) * d_latent,
                        stream)) {
      return false;
    }
    auto* mid_f16 = reinterpret_cast<_Float16*>(scratch.mid_buf);
    const auto* lat_f16 = reinterpret_cast<const _Float16*>(scratch.latent_bf16);
    const dim3 up_grid((n_ff_exp + 63) / 64, n_experts);
    hipLaunchKernelGGL(Mxfp4MoeGroupedWmmaUpActF16Kernel, up_grid, dim3(128), 0,
                       stream, lat_f16, up_exps.qs, up_exps.scales,
                       scratch.expert_offsets, scratch.sorted_pair_idx, mid_f16,
                       top_k, d_latent, n_ff_exp, clamp_limit);
    if (hipGetLastError() != hipSuccess) return false;

    const dim3 down_grid((d_latent + 63) / 64, n_experts);
    hipLaunchKernelGGL(Mxfp4MoeGroupedWmmaDownF16Kernel, down_grid, dim3(128),
                       0, stream, mid_f16, down_exps.qs, down_exps.scales,
                       scratch.expert_offsets, scratch.sorted_pair_idx,
                       scratch.down_tmp, d_latent, n_ff_exp);
    if (hipGetLastError() != hipSuccess) return false;

    hipLaunchKernelGGL(MoeWeightedSumKernel,
                       dim3((d_latent + 255) / 256, n_tokens), dim3(256), 0,
                       stream, scratch.down_tmp, topk_weights, latent_out,
                       n_tokens, top_k, d_latent);
  } else {
    if (hipMemsetAsync(latent_out, 0,
                       static_cast<std::size_t>(n_tokens) * d_latent *
                           sizeof(float),
                       stream) != hipSuccess) {
      return false;
    }
    const dim3 up_grid((n_ff_exp + 3) / 4, n_experts);
    hipLaunchKernelGGL(Mxfp4MoeGroupedUpActKernel, up_grid, dim3(128), 0, stream,
                       latent, up_exps.qs, up_exps.scales, scratch.expert_offsets,
                       scratch.sorted_pair_idx, scratch.mid_buf, top_k, d_latent,
                       n_ff_exp, clamp_limit);
    if (hipGetLastError() != hipSuccess) return false;

    const dim3 down_grid((d_latent + 3) / 4, n_experts);
    hipLaunchKernelGGL(Mxfp4MoeGroupedDownKernel, down_grid, dim3(128), 0, stream,
                       scratch.mid_buf, down_exps.qs, down_exps.scales,
                       scratch.expert_offsets, scratch.sorted_pair_idx,
                       topk_weights, latent_out, top_k, d_latent, n_ff_exp);
  }

  return hipGetLastError() == hipSuccess;
}


}  // namespace gufo::models::nemochonk::kernels
