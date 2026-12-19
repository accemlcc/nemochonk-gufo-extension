#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <set>
#include <vector>

#include <cfloat>
#include "kernels/rocm/nemochonk_kernels.h"

using namespace gufo::models::nemochonk::kernels;

namespace {

#define CHECK_HIP(x)                                                    \
  do {                                                                  \
    hipError_t err = (x);                                               \
    if (err != hipSuccess) {                                            \
      std::fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(err));                             \
      std::exit(1);                                                     \
    }                                                                   \
  } while (0)

template <typename T>
T* DevAlloc(std::size_t n) {
  T* p = nullptr;
  CHECK_HIP(hipMalloc(&p, n * sizeof(T)));
  return p;
}

template <typename T>
T* ToDev(const std::vector<T>& v) {
  T* p = DevAlloc<T>(v.size());
  CHECK_HIP(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
  return p;
}

template <typename T>
std::vector<T> FromDev(const T* p, std::size_t n) {
  std::vector<T> v(n);
  CHECK_HIP(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
  return v;
}

std::uint16_t HostF32ToBf16(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}

float HostBf16ToF32(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

float HostE8M0Half(std::uint8_t e) {
  const std::uint32_t bits =
      (e == 0) ? 0x00400000u : (static_cast<std::uint32_t>(e) << 23);
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f * 0.5f;
}

constexpr float kMxfp4HostLut[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

float MaxAbsErr(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

void AssertErr(const char* name, float err, float tol) {
  std::printf("  %-32s max_err=%.3e (tol=%.1e)\n", name, err, tol);
  if (!(err <= tol)) {
    std::fprintf(stderr, "FAIL: %s exceeded tolerance\n", name);
    std::exit(1);
  }
}

void TestHyperConnections(std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const int N = 5, D = 512;
  std::vector<float> x(N * D), hc_r(3), hc_w(3), mix(9, 0.0f), norm_w(D),
      upd(N * D);
  for (auto& v : x) v = dist(rng);
  for (auto& v : hc_r) v = dist(rng);
  for (auto& v : hc_w) v = dist(rng);
  for (int i = 0; i < 3; ++i) mix[i * 3 + i] = 0.8f + 0.05f * i;
  for (auto& v : norm_w) v = 0.5f + std::fabs(dist(rng));
  for (auto& v : upd) v = dist(rng);

  float* d_x = ToDev(x);
  float* d_st = DevAlloc<float>(N * 3 * D);
  float* d_hcr = ToDev(hc_r);
  float* d_hcw = ToDev(hc_w);
  float* d_mix = ToDev(mix);
  float* d_nw = ToDev(norm_w);
  float* d_upd = ToDev(upd);
  float* d_out = DevAlloc<float>(N * D);

  assert(LaunchHcInitStreams(d_x, d_st, N, D, nullptr));
  assert(LaunchHcWrite(d_st, d_mix, d_hcw, d_upd, N, D, nullptr));
  assert(LaunchHcReadRmsNorm(d_st, d_hcr, d_nw, d_out, N, D, 1e-5f, nullptr));
  CHECK_HIP(hipDeviceSynchronize());

  const auto got = FromDev(d_out, N * D);
  std::vector<float> ref(N * D);
  for (int t = 0; t < N; ++t) {
    double ss = 0.0;
    std::vector<float> tmp(D);
    for (int d = 0; d < D; ++d) {
      float s[3];
      for (int k = 0; k < 3; ++k) {
        s[k] = mix[k * 3 + k] * x[t * D + d] + hc_w[k] * upd[t * D + d];
      }
      tmp[d] = hc_r[0] * s[0] + hc_r[1] * s[1] + hc_r[2] * s[2];
      ss += double(tmp[d]) * tmp[d];
    }
    const float inv = 1.0f / std::sqrt(float(ss / D) + 1e-5f);
    for (int d = 0; d < D; ++d) ref[t * D + d] = tmp[d] * inv * norm_w[d];
  }
  AssertErr("HyperConnections+RmsNorm", MaxAbsErr(got, ref), 1e-5f);

  for (float* p : {d_x, d_st, d_hcr, d_hcw, d_mix, d_nw, d_upd, d_out})
    CHECK_HIP(hipFree(p));
}

void TestBf16Linear(hipblasHandle_t blas, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const int in_dim = 768, out_dim = 512;
  std::vector<std::uint16_t> w(out_dim * in_dim);
  for (auto& v : w) v = HostF32ToBf16(dist(rng));

  for (int N : {1, 4, 32}) {
    std::vector<float> x(N * in_dim);
    for (auto& v : x) v = dist(rng);

    auto* d_w = ToDev(w);
    auto* d_x = ToDev(x);
    auto* d_y = DevAlloc<float>(N * out_dim);
    auto* d_xbf = DevAlloc<std::uint16_t>(N * in_dim);

    assert(LaunchBf16Linear(blas, d_w, d_x, d_y, d_xbf, N, in_dim, out_dim,
                            false, nullptr));
    CHECK_HIP(hipDeviceSynchronize());
    const auto got = FromDev(d_y, N * out_dim);

    std::vector<float> ref(N * out_dim, 0.0f);
    for (int t = 0; t < N; ++t) {
      for (int o = 0; o < out_dim; ++o) {
        double acc = 0.0;
        for (int i = 0; i < in_dim; ++i) {
          const float xv = (N > 8) ? HostBf16ToF32(HostF32ToBf16(x[t * in_dim + i]))
                                   : x[t * in_dim + i];
          acc += double(HostBf16ToF32(w[o * in_dim + i])) * xv;
        }
        ref[t * out_dim + o] = static_cast<float>(acc);
      }
    }
    char label[64];
    std::snprintf(label, sizeof(label), "Bf16Linear (N=%d)", N);
    AssertErr(label, MaxAbsErr(got, ref), 1e-4f);

    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_x));
    CHECK_HIP(hipFree(d_y));
    CHECK_HIP(hipFree(d_xbf));
  }
}

void TestGdp(std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  const int N = 6, H = 4, D = 128, V = 64, R = 3, Kconv = 4;
  const int q_dim = H * D, k_dim = R * H * D, v_dim = R * H * V;
  const int C = q_dim + k_dim + v_dim;

  std::vector<float> q(N * q_dim), k(N * k_dim), v(N * v_dim);
  std::vector<float> cw(C * Kconv), cs_init((Kconv - 1) * C, 0.0f);
  std::vector<float> alpha(N * H), beta(N * R * H), ssm_a(H), dt_b(H),
      gate(N * H * V), ssm_norm(H * V);
  for (auto& x : q) x = dist(rng);
  for (auto& x : k) x = dist(rng);
  for (auto& x : v) x = dist(rng);
  for (auto& x : cw) x = dist(rng);
  for (auto& x : cs_init) x = dist(rng);
  for (auto& x : alpha) x = dist(rng);
  for (auto& x : beta) x = dist(rng);
  for (auto& x : ssm_a) x = -0.5f - std::fabs(dist(rng));
  for (auto& x : dt_b) x = dist(rng);
  for (auto& x : gate) x = dist(rng);
  for (auto& x : ssm_norm) x = 0.5f + std::fabs(dist(rng));

  // Batched GPU run (N=6 at once).
  float* d_q = ToDev(q);
  float* d_k = ToDev(k);
  float* d_v = ToDev(v);
  float* d_cw = ToDev(cw);
  float* d_cs = ToDev(cs_init);
  float* d_mix = DevAlloc<float>(N * C);
  float* d_alpha = ToDev(alpha);
  float* d_beta = ToDev(beta);
  float* d_a = ToDev(ssm_a);
  float* d_dtb = ToDev(dt_b);
  float* d_state = DevAlloc<float>(H * D * V);
  CHECK_HIP(hipMemset(d_state, 0, H * D * V * sizeof(float)));
  float* d_out = DevAlloc<float>(N * H * V);
  float* d_gate = ToDev(gate);
  float* d_snorm = ToDev(ssm_norm);

  assert(LaunchGdpConv1dSilu(d_q, d_k, d_v, d_cw, d_cs, d_mix, N, q_dim, k_dim,
                             v_dim, Kconv, true, nullptr));
  assert(LaunchGdpRecurrence(d_mix, d_alpha, d_beta, d_a, d_dtb, d_state, d_out,
                             N, H, D, V, R, 0.0f, true, nullptr));
  assert(LaunchGdpGateRmsNorm(d_out, d_gate, d_snorm, N, H, V, 1e-5f, nullptr));
  CHECK_HIP(hipDeviceSynchronize());
  const auto got_batched = FromDev(d_out, N * H * V);
  const auto state_batched = FromDev(d_state, H * D * V);

  // Step-by-step (N=1 x 6) GPU run — must match batched!
  CHECK_HIP(hipMemcpy(d_cs, cs_init.data(), cs_init.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemset(d_state, 0, H * D * V * sizeof(float)));
  std::vector<float> got_serial(N * H * V);
  for (int t = 0; t < N; ++t) {
    assert(LaunchGdpConv1dSilu(d_q + t * q_dim, d_k + t * k_dim, d_v + t * v_dim,
                               d_cw, d_cs, d_mix, 1, q_dim, k_dim, v_dim, Kconv,
                               true, nullptr));
    assert(LaunchGdpRecurrence(d_mix, d_alpha + t * H, d_beta + t * R * H, d_a,
                               d_dtb, d_state, d_out + t * H * V, 1, H, D, V, R,
                               0.0f, true, nullptr));
    assert(LaunchGdpGateRmsNorm(d_out + t * H * V, d_gate + t * H * V, d_snorm,
                                1, H, V, 1e-5f, nullptr));
  }
  CHECK_HIP(hipDeviceSynchronize());
  got_serial = FromDev(d_out, N * H * V);
  const auto state_serial = FromDev(d_state, H * D * V);
  AssertErr("GDP batched vs serial out", MaxAbsErr(got_batched, got_serial),
            1e-6f);
  AssertErr("GDP batched vs serial state",
            MaxAbsErr(state_batched, state_serial), 1e-6f);

  // CPU FP64 reference!
  auto silu = [](double x) { return x / (1.0 + std::exp(-x)); };
  std::vector<double> h_cs(cs_init.begin(), cs_init.end());
  std::vector<double> S(H * D * V, 0.0);
  std::vector<float> ref(N * H * V);
  for (int t = 0; t < N; ++t) {
    std::vector<double> mix(C);
    for (int c = 0; c < C; ++c) {
      double x = 0.0;
      if (c < q_dim) x = q[t * q_dim + c];
      else if (c < q_dim + k_dim) x = k[t * k_dim + (c - q_dim)];
      else x = v[t * v_dim + (c - q_dim - k_dim)];
      double acc = cw[c * 4 + 0] * h_cs[0 * C + c] +
                   cw[c * 4 + 1] * h_cs[1 * C + c] +
                   cw[c * 4 + 2] * h_cs[2 * C + c] + cw[c * 4 + 3] * x;
      h_cs[0 * C + c] = h_cs[1 * C + c];
      h_cs[1 * C + c] = h_cs[2 * C + c];
      h_cs[2 * C + c] = x;
      mix[c] = silu(acc);
    }
    for (int hi = 0; hi < H; ++hi) {
      double g_in = alpha[t * H + hi] + dt_b[hi];
      double sp = g_in > 20.0 ? g_in : std::log1p(std::exp(g_in));
      double decay = std::exp(sp * ssm_a[hi]);
      for (int s = 0; s < R; ++s) {
        double kvec[D];
        double kss = 0.0;
        for (int i = 0; i < D; ++i) {
          kvec[i] = mix[q_dim + (s * H + hi) * D + i];
          kss += kvec[i] * kvec[i];
        }
        double kinv = 1.0 / std::sqrt(kss + 1e-6);
        for (int i = 0; i < D; ++i) kvec[i] *= kinv;
        double b_val = 1.0 / (1.0 + std::exp(-double(beta[(t * R + s) * H + hi])));
        if (s == 0) {
          for (int i = 0; i < D * V; ++i) S[hi * D * V + i] *= decay;
        }
        double delta[V];
        for (int j = 0; j < V; ++j) {
          double vp = 0.0;
          for (int i = 0; i < D; ++i) vp += S[(hi * D + i) * V + j] * kvec[i];
          double vv = mix[q_dim + k_dim + (s * H + hi) * V + j];
          delta[j] = b_val * (vv - vp);
        }
        for (int i = 0; i < D; ++i) {
          for (int j = 0; j < V; ++j) {
            S[(hi * D + i) * V + j] += kvec[i] * delta[j];
          }
        }
      }
      double qvec[D];
      double qss = 0.0;
      for (int i = 0; i < D; ++i) {
        qvec[i] = mix[hi * D + i];
        qss += qvec[i] * qvec[i];
      }
      double qinv = (1.0 / std::sqrt(qss + 1e-6)) / std::sqrt(double(D));
      double ovec[V];
      double oss = 0.0;
      for (int j = 0; j < V; ++j) {
        double o = 0.0;
        for (int i = 0; i < D; ++i) o += S[(hi * D + i) * V + j] * (qvec[i] * qinv);
        o *= silu(gate[(t * H + hi) * V + j]);
        ovec[j] = o;
        oss += o * o;
      }
      double oinv = 1.0 / std::sqrt(oss / V + 1e-5);
      for (int j = 0; j < V; ++j) {
        ref[(t * H + hi) * V + j] =
            static_cast<float>(ovec[j] * oinv * ssm_norm[hi * V + j]);
      }
    }
  }
  AssertErr("GDP GPU vs CPU FP64", MaxAbsErr(got_batched, ref), 5e-5f);

  for (float* p : {d_q, d_k, d_v, d_cw, d_cs, d_mix, d_alpha, d_beta, d_a,
                   d_dtb, d_state, d_out, d_gate, d_snorm})
    CHECK_HIP(hipFree(p));
}

void TestQueryKeyTiles(std::mt19937& rng) {
  constexpr int stride = 91155;
  constexpr int n = 32;
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<float> keys(stride * 128), q(n * 512), weights(n * 4);
  for (auto& x : keys) x = dist(rng);
  for (auto& x : q) x = dist(rng);
  for (auto& x : weights) x = dist(rng);
  auto* k32 = ToDev(keys);
  auto* k16 = DevAlloc<std::uint16_t>(keys.size());
  auto* queries = ToDev(q);
  auto* w = ToDev(weights);
  auto* scores = DevAlloc<float>(n * stride);
  assert(LaunchIdxCacheAppendFp16(k32, k16, 0, stride, 128, nullptr));
  for (int batch : {1, 2, 3, 4, 5, 6, 7, 8, n}) {
    const auto evaluate = [&](bool tiled) {
      CHECK_HIP(hipMemset(scores, 0xff, batch * stride * sizeof(float)));
      assert(LaunchIndexerScores(queries, w, k16, scores, stride - batch, batch,
                                 4, 128, stride, nullptr, tiled));
      return FromDev(scores, batch * stride);
    };
    const auto ref = evaluate(false);
    const auto got = evaluate(true);
    if (batch < 5) {
      assert(ref == got);
    } else {
      float max_diff = 0.0f;
      for (std::size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] == -FLT_MAX) {
          assert(got[i] == -FLT_MAX);
        } else {
          max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
        }
      }
      assert(max_diff < 2e-3f);
    }
  }
  std::puts("  Query/key tiles + WMMA F16: parity passed at 91155 keys");
  CHECK_HIP(hipFree(k32));
  CHECK_HIP(hipFree(k16));
  CHECK_HIP(hipFree(queries));
  CHECK_HIP(hipFree(w));
  CHECK_HIP(hipFree(scores));
}

// Production K, non-aligned row lengths, partial waves, all-equal scores and
// multiple rows sharing reusable scratch. Future positions must never win.
void TestParallelRadix(std::mt19937& rng) {
  constexpr int k = 2048;
  for (const auto& [n, pos] : {std::pair{1, 262143}, std::pair{4, 91151},
                               std::pair{32, 8192}}) {
    const int stride = pos + n;
    std::vector<float> scores(n * stride, 1e6f);
    std::uniform_real_distribution<float> dist(-2.f, 2.f);
    for (int t = 0; t < n; ++t) {
      for (int j = 0; j <= pos + t; ++j) {
        auto& value = scores[t * stride + j];
        if (t == 1) value = -1.f;
        else if (t == 2) value = j % 127 == 0 ? 1.f : 0.f;
        else value = dist(rng);
      }
    }
    auto* input = ToDev(scores);
    auto* scratch = DevAlloc<RadixScratch>(n);
    auto* output = DevAlloc<std::int32_t>(n * k);
    CHECK_HIP(hipMemset(scratch, 0xa5, n * sizeof(RadixScratch)));
    assert(LaunchIndexerSelect(input, output, pos, n, k, stride, nullptr, scratch));
    const auto result = FromDev(output, n * k);
    CHECK_HIP(hipMemset(output, 0xff, n * k * sizeof(int)));
    assert(LaunchIndexerSelect(input, output, pos, n, k, stride, nullptr, scratch));
    assert(result == FromDev(output, n * k));
    for (int t = 0; t < n; ++t) {
      const auto* row = scores.data() + t * stride;
      std::vector<int> ref(pos + t + 1);
      std::iota(ref.begin(), ref.end(), 0);
      std::partial_sort(ref.begin(), ref.begin() + k, ref.end(), [&](int a, int b) {
        return row[a] == row[b] ? a < b : row[a] > row[b];
      });
      ref.resize(k);
      std::sort(ref.begin(), ref.end());
      auto start = result.begin() + t * k;
      std::vector<int> got(start, start + k);
      std::sort(got.begin(), got.end());
      assert(got == ref);
    }
    CHECK_HIP(hipFree(input));
    CHECK_HIP(hipFree(scratch));
    CHECK_HIP(hipFree(output));
    std::printf("  Parallel Radix Top-%d: PASS n=%d stride=%d\n", k, n, stride);
  }
}

void TestIndexerAndMqa(std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  const int max_kv = 2500, n_tok = 3, pos0 = max_kv - n_tok;
  const int idx_h = 4, idx_d = 128, top_k = 64;
  const int n_heads = 16, head_dim = 256;

  std::vector<float> k_idx(max_kv * idx_d), q_idx(n_tok * idx_h * idx_d),
      w_idx(n_tok * idx_h);
  std::vector<float> k_all(max_kv * head_dim), v_all(max_kv * head_dim),
      q_all(n_tok * n_heads * head_dim);
  for (auto& x : k_idx) x = dist(rng);
  for (auto& x : q_idx) x = dist(rng);
  for (auto& x : w_idx) x = dist(rng);
  for (auto& x : k_all) x = dist(rng);
  for (auto& x : v_all) x = dist(rng);
  for (auto& x : q_all) x = dist(rng);

  auto* d_kidx_f = ToDev(k_idx);
  auto* d_kidx_h = DevAlloc<std::uint16_t>(max_kv * idx_d);
  assert(LaunchIdxCacheAppendFp16(d_kidx_f, d_kidx_h, 0, max_kv, idx_d,
                                  nullptr));

  auto* d_qidx = ToDev(q_idx);
  auto* d_widx = ToDev(w_idx);
  auto* d_scores = DevAlloc<float>(n_tok * max_kv);
  auto* d_topk = DevAlloc<std::int32_t>(n_tok * top_k);

  assert(LaunchIndexerTopK(d_qidx, d_widx, d_kidx_h, d_scores, d_topk, pos0,
                           n_tok, idx_h, idx_d, top_k, max_kv, nullptr));
  CHECK_HIP(hipDeviceSynchronize());

  const auto got_topk = FromDev(d_topk, n_tok * top_k);
  const auto got_scores = FromDev(d_scores, n_tok * max_kv);

  for (int batch : {1, 2, n_tok}) {
    CHECK_HIP(hipMemset(d_scores, 0xff, n_tok * max_kv * sizeof(float)));
    assert(LaunchIndexerScores(d_qidx, d_widx, d_kidx_h, d_scores, pos0,
                               batch, idx_h, idx_d, max_kv, nullptr, true));
    const auto tiled = FromDev(d_scores, batch * max_kv);
    assert(std::equal(tiled.begin(), tiled.end(), got_scores.begin()));
  }

  // Verify Top-K set matches CPU scores for every token!
  for (int t = 0; t < n_tok; ++t) {
    const int valid = pos0 + t + 1;
    std::vector<int> order(valid);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [&](int a, int b) {
                        return got_scores[t * max_kv + a] >
                               got_scores[t * max_kv + b];
                      });
    const float kth_score = got_scores[t * max_kv + order[top_k - 1]];
    std::set<int> got_set;
    for (int i = 0; i < top_k; ++i) {
      const int idx = got_topk[t * top_k + i];
      assert(idx >= 0 && idx < valid);
      assert(got_scores[t * max_kv + idx] >= kth_score - 1e-6f);
      got_set.insert(idx);
    }
    assert(static_cast<int>(got_set.size()) == top_k);
  }
  std::printf("  %-32s PASS (exact Top-%d of %d)\n", "IndexerRadixTopK",
              top_k, max_kv);

  // Test Dense & Sparse MQA Attention against CPU reference.
  auto* d_kf = ToDev(k_all);
  auto* d_vf = ToDev(v_all);
  auto* d_kc = DevAlloc<std::uint16_t>(max_kv * head_dim);
  auto* d_vc = DevAlloc<std::uint16_t>(max_kv * head_dim);
  assert(LaunchKvCacheAppendFp16(d_kf, d_vf, d_kc, d_vc, 0, max_kv, head_dim,
                                 nullptr));
  auto* d_q = ToDev(q_all);
  auto* d_o = DevAlloc<float>(n_tok * n_heads * head_dim);

  const float scale = 1.0f / std::sqrt(float(head_dim));
  // Sparse test:
  assert(LaunchMqaAttention(d_q, d_kc, d_vc, d_topk, d_o, pos0, n_tok, n_heads,
                            head_dim, top_k, scale, nullptr));
  CHECK_HIP(hipDeviceSynchronize());
  const auto got_sparse = FromDev(d_o, n_tok * n_heads * head_dim);

  // Read back FP16 KV so CPU uses identical FP16 values.
  const auto kc_h = FromDev(d_kc, max_kv * head_dim);
  const auto vc_h = FromDev(d_vc, max_kv * head_dim);
  auto h2f = [](std::uint16_t u) -> float {
    __half h;
    std::memcpy(static_cast<void*>(&h), &u, 2);
    return __half2float(h);
  };

  std::vector<float> ref_sparse(n_tok * n_heads * head_dim, 0.0f);
  for (int t = 0; t < n_tok; ++t) {
    for (int h = 0; h < n_heads; ++h) {
      std::vector<double> logits(top_k);
      double mx = -1e30;
      for (int m = 0; m < top_k; ++m) {
        const int j = got_topk[t * top_k + m];
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          dot += double(q_all[(t * n_heads + h) * head_dim + d]) *
                 h2f(kc_h[j * head_dim + d]);
        }
        logits[m] = dot * scale;
        mx = std::max(mx, logits[m]);
      }
      double sum = 0.0;
      for (int m = 0; m < top_k; ++m) {
        logits[m] = std::exp(logits[m] - mx);
        sum += logits[m];
      }
      for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int m = 0; m < top_k; ++m) {
          const int j = got_topk[t * top_k + m];
          acc += logits[m] * h2f(vc_h[j * head_dim + d]);
        }
        ref_sparse[(t * n_heads + h) * head_dim + d] = float(acc / sum);
      }
    }
  }
  AssertErr("MQA Sparse Attention", MaxAbsErr(got_sparse, ref_sparse), 1e-5f);

  CHECK_HIP(hipMemset(d_o, 0xff, got_sparse.size() * sizeof(float)));
  assert(LaunchMqaAttention(d_q, d_kc, d_vc, d_topk, d_o, pos0, n_tok, n_heads,
                            head_dim, top_k, scale, nullptr, true));
  const auto paired = FromDev(d_o, got_sparse.size());
  for (float x : paired) assert(std::isfinite(x));
  AssertErr("Paired sparse MQA", MaxAbsErr(paired, ref_sparse), 1e-5f);

  // Dense test (small prefix: pos0=0, n_tok=3):
  assert(LaunchMqaAttention(d_q, d_kc, d_vc, nullptr, d_o, 0, n_tok, n_heads,
                            head_dim, 0, scale, nullptr));
  CHECK_HIP(hipDeviceSynchronize());
  const auto got_dense = FromDev(d_o, n_tok * n_heads * head_dim);
  std::vector<float> ref_dense(n_tok * n_heads * head_dim, 0.0f);
  for (int t = 0; t < n_tok; ++t) {
    const int valid = t + 1;
    for (int h = 0; h < n_heads; ++h) {
      std::vector<double> logits(valid);
      double mx = -1e30;
      for (int j = 0; j < valid; ++j) {
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d)
          dot += double(q_all[(t * n_heads + h) * head_dim + d]) *
                 h2f(kc_h[j * head_dim + d]);
        logits[j] = dot * scale;
        mx = std::max(mx, logits[j]);
      }
      double sum = 0.0;
      for (int j = 0; j < valid; ++j) {
        logits[j] = std::exp(logits[j] - mx);
        sum += logits[j];
      }
      for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int j = 0; j < valid; ++j)
          acc += logits[j] * h2f(vc_h[j * head_dim + d]);
        ref_dense[(t * n_heads + h) * head_dim + d] = float(acc / sum);
      }
    }
  }
  AssertErr("MQA Dense Causal Attention", MaxAbsErr(got_dense, ref_dense),
            1e-5f);

  CHECK_HIP(hipFree(d_kidx_f));
  CHECK_HIP(hipFree(d_kidx_h));
  CHECK_HIP(hipFree(d_qidx));
  CHECK_HIP(hipFree(d_widx));
  CHECK_HIP(hipFree(d_scores));
  CHECK_HIP(hipFree(d_topk));
  CHECK_HIP(hipFree(d_kf));
  CHECK_HIP(hipFree(d_vf));
  CHECK_HIP(hipFree(d_kc));
  CHECK_HIP(hipFree(d_vc));
  CHECK_HIP(hipFree(d_q));
  CHECK_HIP(hipFree(d_o));
}

void TestMxfp4Moe(std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> exp_dist(120, 128);

  const int N = 12, E = 32, K = 4, D = 768, FF = 256;
  const float clamp_lim = 16.0f;

  std::vector<float> latent(N * D), logits(N * E), bias(E);
  for (auto& v : latent) v = dist(rng);
  for (auto& v : logits) v = dist(rng) * 4.0f;
  for (auto& v : bias) v = dist(rng);

  const std::size_t up_blocks = std::size_t(E) * FF * (D / 32);
  const std::size_t dn_blocks = std::size_t(E) * D * (FF / 32);
  std::vector<std::uint8_t> up_aos(up_blocks * 17), dn_aos(dn_blocks * 17);
  for (std::size_t b = 0; b < up_blocks; ++b) {
    up_aos[b * 17] = static_cast<std::uint8_t>(exp_dist(rng));
    for (int j = 0; j < 16; ++j)
      up_aos[b * 17 + 1 + j] = static_cast<std::uint8_t>(byte_dist(rng));
  }
  for (std::size_t b = 0; b < dn_blocks; ++b) {
    dn_aos[b * 17] = static_cast<std::uint8_t>(exp_dist(rng));
    for (int j = 0; j < 16; ++j)
      dn_aos[b * 17 + 1 + j] = static_cast<std::uint8_t>(byte_dist(rng));
  }

  std::vector<std::uint8_t> up_qs(up_blocks * 16), up_sc(up_blocks);
  std::vector<std::uint8_t> dn_qs(dn_blocks * 16), dn_sc(dn_blocks);
  RepackMxfp4AoSToSoA(up_aos.data(), up_qs.data(), up_sc.data(), up_blocks);
  RepackMxfp4AoSToSoA(dn_aos.data(), dn_qs.data(), dn_sc.data(), dn_blocks);

  auto* d_lat = ToDev(latent);
  auto* d_lg = ToDev(logits);
  auto* d_b = ToDev(bias);
  auto* d_ids = DevAlloc<std::int32_t>(N * K);
  auto* d_wts = DevAlloc<float>(N * K);
  auto* d_up_qs = ToDev(up_qs);
  auto* d_up_sc = ToDev(up_sc);
  auto* d_dn_qs = ToDev(dn_qs);
  auto* d_dn_sc = ToDev(dn_sc);
  auto* d_mid = DevAlloc<float>(N * K * FF);
  auto* d_out_dir = DevAlloc<float>(N * D);
  auto* d_out_grp = DevAlloc<float>(N * D);

  assert(LaunchMoeRouteTopK(d_lg, d_b, d_ids, d_wts, N, E, K, false, true,
                            3.16f, nullptr));
  Mxfp4SoA up_soa{d_up_qs, d_up_sc};
  Mxfp4SoA dn_soa{d_dn_qs, d_dn_sc};
  assert(LaunchMxfp4MoeUpAct(d_lat, up_soa, d_ids, d_mid, N, K, D, FF,
                             clamp_lim, nullptr));
  assert(LaunchMxfp4MoeDownAccum(d_mid, dn_soa, d_ids, d_wts, d_out_dir, N, K,
                                 D, FF, nullptr));

  const int N_big = 80;
  MoeGroupScratch gs;
  gs.expert_counts = DevAlloc<std::int32_t>(std::max(E, 160));
  gs.expert_offsets = DevAlloc<std::int32_t>(std::max(E + 1, 82));
  gs.sorted_pair_idx = DevAlloc<std::int32_t>(N_big * K);
  gs.mid_buf = DevAlloc<float>(N_big * K * FF);
  gs.down_tmp = DevAlloc<float>(N_big * K * D);
  gs.latent_bf16 = DevAlloc<std::uint16_t>(N_big * D);
  gs.latent_q8 = DevAlloc<std::int8_t>(8 * D);
  gs.latent_q8_d = DevAlloc<float>(8 * (D / 32));
  gs.mid_q8_d = DevAlloc<float>(8 * K * (FF / 32));
  auto* d_out_sm = DevAlloc<float>(4 * D);
  assert(LaunchMxfp4MoeGrouped(d_lat, up_soa, dn_soa, d_ids, d_wts, d_out_grp,
                               gs, N, E, K, D, FF, clamp_lim, nullptr));
  assert(LaunchMxfp4MoeSmallGrouped(d_lat, up_soa, dn_soa, d_ids, d_wts,
                                    d_out_sm, gs, 4, K, D, FF, clamp_lim,
                                    nullptr));
  CHECK_HIP(hipDeviceSynchronize());

  const auto got_dir = FromDev(d_out_dir, N * D);
  const auto got_grp = FromDev(d_out_grp, N * D);
  const auto got_sm = FromDev(d_out_sm, 4 * D);
  const auto ids_h = FromDev(d_ids, N * K);
  const auto wts_h = FromDev(d_wts, N * K);

  // CPU exact MXFP4 reference!
  auto mxfp4_row_dot = [](const std::uint8_t* aos, const float* x, int Kdim) {
    double acc = 0.0;
    const int nb = Kdim / 32;
    for (int b = 0; b < nb; ++b) {
      const float sc = HostE8M0Half(aos[b * 17]);
      double bs = 0.0;
      for (int j = 0; j < 16; ++j) {
        const std::uint8_t q = aos[b * 17 + 1 + j];
        bs += kMxfp4HostLut[q & 0x0f] * x[b * 32 + j];
        bs += kMxfp4HostLut[q >> 4] * x[b * 32 + 16 + j];
      }
      acc += bs * sc;
    }
    return float(acc);
  };

  auto compute_ref = [&](const std::vector<float>& lat_in,
                         const std::vector<std::int32_t>& ids_in,
                         const std::vector<float>& wts_in, int nt) {
    std::vector<float> r_out(std::size_t(nt) * D, 0.0f);
    for (int t = 0; t < nt; ++t) {
      for (int k = 0; k < K; ++k) {
        const int e = ids_in[t * K + k];
        const float wt = wts_in[t * K + k];
        std::vector<float> mid(FF);
        for (int r = 0; r < FF; ++r) {
          const std::size_t off = (std::size_t(e) * FF + r) * (D / 32) * 17;
          float v = mxfp4_row_dot(up_aos.data() + off, lat_in.data() + t * D, D);
          if (v <= 0.0f) {
            mid[r] = 0.0f;
          } else {
            float c = clamp_lim * std::tanh(v / clamp_lim);
            mid[r] = c * c;
          }
        }
        for (int r = 0; r < D; ++r) {
          const std::size_t off = (std::size_t(e) * D + r) * (FF / 32) * 17;
          r_out[t * D + r] +=
              wt * mxfp4_row_dot(dn_aos.data() + off, mid.data(), FF);
        }
      }
    }
    return r_out;
  };

  const auto ref = compute_ref(latent, ids_h, wts_h, N);
  float max_ref_mag = 0.0f;
  for (float v : ref) max_ref_mag = std::max(max_ref_mag, std::fabs(v));
  std::printf("  MXFP4 MoE max_ref=%.1f | abs_dir=%.3e abs_grp=%.3e abs_dg=%.3e\n",
              max_ref_mag, MaxAbsErr(got_dir, ref), MaxAbsErr(got_grp, ref),
              MaxAbsErr(got_dir, got_grp));
  std::vector<float> ref_sm(ref.begin(), ref.begin() + 4 * D);
  AssertErr("MXFP4 MoE SmallGrouped vs CPU (norm)",
            MaxAbsErr(got_sm, ref_sm) / std::max(1.0f, max_ref_mag), 1e-5f);
  AssertErr("MXFP4 MoE Direct vs CPU (norm)",
            MaxAbsErr(got_dir, ref) / std::max(1.0f, max_ref_mag), 1e-5f);
  // Grouped path uses RDNA 3.5 FP16 WMMA.
  AssertErr("MXFP4 MoE Grouped N=12 vs CPU (norm)",
            MaxAbsErr(got_grp, ref) / std::max(1.0f, max_ref_mag), 5e-3f);
  AssertErr("MXFP4 MoE Direct vs Grouped (norm)",
            MaxAbsErr(got_dir, got_grp) / std::max(1.0f, max_ref_mag), 5e-3f);

  // Block 3A: int8 + v_dot4 small-batch MoE with forced count buckets (1, 2, 3, 5).
  if (IsRdna3DenseWmmaAvailable()) {
    std::vector<std::int32_t> ids_col(8 * K);
    std::vector<float> wts_col(8 * K, 0.79f);
    // Token 0..4 share expert 0 (cnt=5), tokens 0..2 share expert 1 (cnt=3),
    // tokens 0..1 share expert 2 (cnt=2), rest distinct (cnt=1).
    for (int t = 0; t < 8; ++t) {
      ids_col[t * K + 0] = (t < 5) ? 0 : (10 + t);
      ids_col[t * K + 1] = (t < 3) ? 1 : (18 + t);
      ids_col[t * K + 2] = (t < 2) ? 2 : (24 + (t % 7));
      ids_col[t * K + 3] = 3 + t;
    }
    auto* d_ids_col = ToDev(ids_col);
    auto* d_wts_col = ToDev(wts_col);
    auto* d_out_q8 = DevAlloc<float>(8 * D);
    const auto ref_col = compute_ref(latent, ids_col, wts_col, 8);
    float max_col = 0.0f;
    for (float v : ref_col) max_col = std::max(max_col, std::fabs(v));
    for (int nt : {1, 2, 4, 7, 8}) {
      assert(LaunchMxfp4MoeQ8Small(d_lat, up_soa, dn_soa, d_ids_col, d_wts_col,
                                   d_out_q8, gs, nt, K, D, FF, clamp_lim,
                                   nullptr));
      CHECK_HIP(hipDeviceSynchronize());
      const auto got_q8 = FromDev(d_out_q8, std::size_t(nt) * D);
      std::vector<float> ref_nt(ref_col.begin(), ref_col.begin() + nt * D);
      char label[64];
      std::snprintf(label, sizeof(label), "MXFP4 MoE Q8Small N=%d (norm)", nt);
      AssertErr(label, MaxAbsErr(got_q8, ref_nt) / std::max(1.0f, max_col),
                1.5e-2f);
    }
    CHECK_HIP(hipFree(d_ids_col));
    CHECK_HIP(hipFree(d_wts_col));
    CHECK_HIP(hipFree(d_out_q8));
  }

  // Block 3A: FP16 WMMA grouped MoE at N=80 exercising count > 32 and count > 64.
  {
    std::vector<float> lat80(std::size_t(N_big) * D);
    for (auto& v : lat80) v = dist(rng);
    std::vector<std::int32_t> ids80(std::size_t(N_big) * K);
    std::vector<float> wts80(std::size_t(N_big) * K, 0.79f);
    for (int t = 0; t < N_big; ++t) {
      ids80[t * K + 0] = 0;                 // cnt = 80 (> 64)
      ids80[t * K + 1] = 1 + (t % 2);       // cnt = 40 (> 32)
      ids80[t * K + 2] = 3 + (t % 4);       // cnt = 20
      ids80[t * K + 3] = 7 + (t % 25);      // cnt = 3..4
    }
    auto* d_lat80 = ToDev(lat80);
    auto* d_ids80 = ToDev(ids80);
    auto* d_wts80 = ToDev(wts80);
    auto* d_out80 = DevAlloc<float>(std::size_t(N_big) * D);
    auto* d_out80_b = DevAlloc<float>(std::size_t(N_big) * D);
    assert(LaunchMxfp4MoeGrouped(d_lat80, up_soa, dn_soa, d_ids80, d_wts80,
                                 d_out80, gs, N_big, E, K, D, FF, clamp_lim,
                                 nullptr));
    assert(LaunchMxfp4MoeGrouped(d_lat80, up_soa, dn_soa, d_ids80, d_wts80,
                                 d_out80_b, gs, N_big, E, K, D, FF, clamp_lim,
                                 nullptr));
    CHECK_HIP(hipDeviceSynchronize());
    const auto got80 = FromDev(d_out80, std::size_t(N_big) * D);
    const auto got80_b = FromDev(d_out80_b, std::size_t(N_big) * D);
    assert(got80 == got80_b);
    const auto ref80 = compute_ref(lat80, ids80, wts80, N_big);
    float max80 = 0.0f;
    for (float v : ref80) max80 = std::max(max80, std::fabs(v));
    AssertErr("MXFP4 MoE Grouped N=80 vs CPU (norm)",
              MaxAbsErr(got80, ref80) / std::max(1.0f, max80), 5e-3f);
    CHECK_HIP(hipFree(d_lat80));
    CHECK_HIP(hipFree(d_ids80));
    CHECK_HIP(hipFree(d_wts80));
    CHECK_HIP(hipFree(d_out80));
    CHECK_HIP(hipFree(d_out80_b));
  }

  CHECK_HIP(hipFree(d_out_sm));
  CHECK_HIP(hipFree(gs.down_tmp));
  CHECK_HIP(hipFree(gs.latent_bf16));
  CHECK_HIP(hipFree(gs.latent_q8));
  CHECK_HIP(hipFree(gs.latent_q8_d));
  CHECK_HIP(hipFree(gs.mid_q8_d));
  CHECK_HIP(hipFree(d_lat));
  CHECK_HIP(hipFree(d_lg));
  CHECK_HIP(hipFree(d_b));
  CHECK_HIP(hipFree(d_ids));
  CHECK_HIP(hipFree(d_wts));
  CHECK_HIP(hipFree(d_up_qs));
  CHECK_HIP(hipFree(d_up_sc));
  CHECK_HIP(hipFree(d_dn_qs));
  CHECK_HIP(hipFree(d_dn_sc));
  CHECK_HIP(hipFree(d_mid));
  CHECK_HIP(hipFree(d_out_dir));
  CHECK_HIP(hipFree(d_out_grp));
  CHECK_HIP(hipFree(gs.expert_counts));
  CHECK_HIP(hipFree(gs.expert_offsets));
  CHECK_HIP(hipFree(gs.sorted_pair_idx));
  CHECK_HIP(hipFree(gs.mid_buf));
}

void TestDenseQuantLinear(hipblasHandle_t blas, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  auto h2f = [](std::uint16_t u) -> float {
    __half h;
    std::memcpy(static_cast<void*>(&h), &u, 2);
    return __half2float(h);
  };
  auto clamp_relu_sqr = [](float v, float lim) -> float {
    if (v <= 0.0f) return 0.0f;
    float c = lim * std::tanh(v / lim);
    return c * c;
  };

  for (int out_dim : {256, 1280}) {
    const int in_dim = 1024;
    const std::size_t n_blocks = std::size_t(out_dim) * (in_dim / 32);
    std::vector<std::uint16_t> w_bf16(std::size_t(out_dim) * in_dim);
    for (auto& v : w_bf16) v = HostF32ToBf16(dist(rng));

    auto* d_wbf = ToDev(w_bf16);
    Q8SoA q8{DevAlloc<std::int8_t>(std::size_t(out_dim) * in_dim),
             DevAlloc<std::uint16_t>(n_blocks)};
    Q4SoA q4{DevAlloc<std::uint8_t>(n_blocks * 16),
             DevAlloc<std::uint16_t>(n_blocks)};
    auto* d_deq = DevAlloc<std::uint16_t>(std::size_t(out_dim) * in_dim);

    assert(LaunchQuantizeBf16ToQ8SoA(d_wbf, q8, out_dim, in_dim, nullptr));
    assert(LaunchQuantizeBf16ToQ4SoA(d_wbf, q4, out_dim, in_dim, nullptr));
    assert(LaunchDequantQ8ToBf16(q8, d_deq, out_dim, in_dim, nullptr));
    CHECK_HIP(hipDeviceSynchronize());
    const auto q8_deq_bf = FromDev(d_deq, w_bf16.size());
    assert(LaunchDequantQ4ToBf16(q4, d_deq, out_dim, in_dim, nullptr));
    CHECK_HIP(hipDeviceSynchronize());
    const auto q4_deq_bf = FromDev(d_deq, w_bf16.size());

    // Exact dequantized FP32 weights on CPU from Q8 and Q4 buffers
    const auto q8_qs = FromDev(q8.qs, w_bf16.size());
    const auto q8_sc = FromDev(q8.scales, n_blocks);
    const auto q4_qs = FromDev(q4.qs, n_blocks * 16);
    const auto q4_sc = FromDev(q4.scales, n_blocks);

    std::vector<float> w_q8_f(w_bf16.size()), w_q4_f(w_bf16.size());
    float max_q8_deq_diff = 0.0f, max_q4_deq_diff = 0.0f;
    for (std::size_t b = 0; b < n_blocks; ++b) {
      const float s8 = h2f(q8_sc[b]);
      const float s4 = h2f(q4_sc[b]);
      for (int i = 0; i < 32; ++i) {
        const std::size_t idx = b * 32 + i;
        w_q8_f[idx] = float(q8_qs[idx]) * s8;
        max_q8_deq_diff = std::max(
            max_q8_deq_diff, std::fabs(HostBf16ToF32(q8_deq_bf[idx]) - w_q8_f[idx]));
      }
      for (int j = 0; j < 16; ++j) {
        const std::uint8_t byte = q4_qs[b * 16 + j];
        const int lo = static_cast<int>(byte & 0x0f) - 8;
        const int hi = static_cast<int>(byte >> 4) - 8;
        const std::size_t i0 = b * 32 + j;
        const std::size_t i1 = b * 32 + 16 + j;
        w_q4_f[i0] = float(lo) * s4;
        w_q4_f[i1] = float(hi) * s4;
        max_q4_deq_diff = std::max(
            max_q4_deq_diff, std::fabs(HostBf16ToF32(q4_deq_bf[i0]) - w_q4_f[i0]));
        max_q4_deq_diff = std::max(
            max_q4_deq_diff, std::fabs(HostBf16ToF32(q4_deq_bf[i1]) - w_q4_f[i1]));
      }
    }
    if (out_dim == 256) {
      AssertErr("Q8 Dequant->BF16 vs exact", max_q8_deq_diff, 3e-3f);
      AssertErr("Q4 Dequant->BF16 vs exact", max_q4_deq_diff, 3e-3f);
    }

    for (int N : {1, 4, 6, 7, 32}) {
      std::vector<float> x(std::size_t(N) * in_dim);
      std::vector<float> y_init(std::size_t(N) * out_dim);
      for (auto& v : x) v = dist(rng);
      for (auto& v : y_init) v = dist(rng);

      auto* d_x = ToDev(x);
      auto* d_y = ToDev(y_init);
      auto* d_xbf = DevAlloc<std::uint16_t>(std::size_t(N) * in_dim);
      const bool add_y = (N == 4);
      const float relu_lim = (N == 1 && out_dim == 1280) ? 16.0f : 0.0f;

      for (int mode = 0; mode < 2; ++mode) {
        const DenseWeight dw =
            (mode == 0) ? DenseWeight::FromQ8(q8) : DenseWeight::FromQ4(q4);
        const auto& wf = (mode == 0) ? w_q8_f : w_q4_f;
        CHECK_HIP(hipMemcpy(d_y, y_init.data(), y_init.size() * sizeof(float),
                            hipMemcpyHostToDevice));
        assert(LaunchDenseLinear(blas, dw, d_x, d_y, d_xbf, d_deq, N, in_dim,
                                 out_dim, add_y, nullptr, relu_lim));
        CHECK_HIP(hipDeviceSynchronize());
        const auto got = FromDev(d_y, y_init.size());

        std::vector<float> ref(y_init.size(), 0.0f);
        for (int t = 0; t < N; ++t) {
          for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int i = 0; i < in_dim; ++i) {
              acc += double(wf[std::size_t(o) * in_dim + i]) *
                     x[std::size_t(t) * in_dim + i];
            }
            float val = static_cast<float>(acc);
            if (relu_lim > 0.0f) val = clamp_relu_sqr(val, relu_lim);
            if (add_y) val += y_init[t * out_dim + o];
            ref[t * out_dim + o] = val;
          }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "%sLinear O=%d N=%d",
                      mode == 0 ? "Q8" : "Q4", out_dim, N);
        AssertErr(label, MaxAbsErr(got, ref), (N > 8) ? 3e-3f : 5e-4f);
      }

      // MultiLinear check at N=1, 4, 6, 7 for out_dim=256 (3 outputs)
      if (out_dim == 256 && (N == 1 || N == 4 || N == 6 || N == 7)) {
        auto* d_y0 = DevAlloc<float>(std::size_t(N) * 64);
        auto* d_y1 = DevAlloc<float>(std::size_t(N) * 128);
        auto* d_y2 = DevAlloc<float>(std::size_t(N) * 64);
        for (int mode = 0; mode < 2; ++mode) {
          const DenseWeight dw =
              (mode == 0) ? DenseWeight::FromQ8(q8) : DenseWeight::FromQ4(q4);
          const auto& wf = (mode == 0) ? w_q8_f : w_q4_f;
          MultiDenseProj mp{};
          mp.count = 3;
          mp.w[0] = dw; mp.y[0] = d_y0; mp.out_dim[0] = 64;
          mp.w[1] = dw; mp.y[1] = d_y1; mp.out_dim[1] = 128;
          mp.w[2] = dw; mp.y[2] = d_y2; mp.out_dim[2] = 64;
          assert(LaunchDenseMultiLinear(mp, d_x, N, in_dim, nullptr));
          CHECK_HIP(hipDeviceSynchronize());
          const auto g1 = FromDev(d_y1, std::size_t(N) * 128);
          std::vector<float> r1(std::size_t(N) * 128, 0.0f);
          for (int t = 0; t < N; ++t) {
            for (int o = 0; o < 128; ++o) {
              double acc = 0.0;
              for (int i = 0; i < in_dim; ++i)
                acc += double(wf[std::size_t(o) * in_dim + i]) * x[t * in_dim + i];
              r1[t * 128 + o] = float(acc);
            }
          }
          char label[64];
          std::snprintf(label, sizeof(label), "%sMultiLinear N=%d",
                        mode == 0 ? "Q8" : "Q4", N);
          AssertErr(label, MaxAbsErr(g1, r1), 5e-4f);
        }
        CHECK_HIP(hipFree(d_y0));
        CHECK_HIP(hipFree(d_y1));
        CHECK_HIP(hipFree(d_y2));
      }

      CHECK_HIP(hipFree(d_x));
      CHECK_HIP(hipFree(d_y));
      CHECK_HIP(hipFree(d_xbf));
    }

    CHECK_HIP(hipFree(d_wbf));
    CHECK_HIP(hipFree(q8.qs));
    CHECK_HIP(hipFree(q8.scales));
    CHECK_HIP(hipFree(q4.qs));
    CHECK_HIP(hipFree(q4.scales));
    CHECK_HIP(hipFree(d_deq));
  }
}

void TestGdpChunkwiseParity(std::mt19937& rng) {
  const int H = 4, D = 128, V = 64, R = 3;
  const int q_dim = H * D, k_dim = R * H * D, v_dim = R * H * V;
  const int C = q_dim + k_dim + v_dim;
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  for (int N : {16, 50, 128}) {
    std::vector<float> mix(N * C), alpha(N * H), beta(N * R * H), ssm_a(H),
        dt_b(H), init_state(H * D * V);
    for (auto& x : mix) x = dist(rng);
    for (auto& x : alpha) x = dist(rng);
    for (auto& x : beta) x = dist(rng);
    for (auto& x : ssm_a) x = -0.3f - std::fabs(dist(rng));
    for (auto& x : dt_b) x = dist(rng);
    for (auto& x : init_state) x = 0.25f * dist(rng);

    auto* d_mix = ToDev(mix);
    auto* d_alpha = ToDev(alpha);
    auto* d_beta = ToDev(beta);
    auto* d_a = ToDev(ssm_a);
    auto* d_dtb = ToDev(dt_b);
    auto* d_state_ref = ToDev(init_state);
    auto* d_state_chk = ToDev(init_state);
    auto* d_out_ref = DevAlloc<float>(N * H * V);
    auto* d_out_chk = DevAlloc<float>(N * H * V);

    constexpr int kC = GdpChunkScratch::kChunkTokens;
    constexpr int kB = GdpChunkScratch::kChunkSub;
    const int n_chunks = (N + kC - 1) / kC;
    const std::size_t tc = static_cast<std::size_t>(H) * n_chunks;
    GdpChunkScratch sc{};
    sc.max_chunks = n_chunks;
    sc.u = DevAlloc<float>(tc * kB * V);
    sc.w = DevAlloc<std::uint16_t>(tc * kB * D);
    sc.k_t = DevAlloc<std::uint16_t>(tc * D * kB);
    sc.q_d = DevAlloc<std::uint16_t>(tc * kC * D);
    sc.a_qk = DevAlloc<std::uint16_t>(tc * kC * kB);
    sc.g_end = DevAlloc<float>(tc);

    assert(LaunchGdpRecurrence(d_mix, d_alpha, d_beta, d_a, d_dtb, d_state_ref,
                               d_out_ref, N, H, D, V, R, 0.0f, true, nullptr,
                               nullptr, nullptr));
    assert(LaunchGdpRecurrence(d_mix, d_alpha, d_beta, d_a, d_dtb, d_state_chk,
                               d_out_chk, N, H, D, V, R, 0.0f, true, nullptr,
                               nullptr, &sc));
    CHECK_HIP(hipDeviceSynchronize());

    const auto out_ref = FromDev(d_out_ref, N * H * V);
    const auto out_chk = FromDev(d_out_chk, N * H * V);
    const auto st_ref = FromDev(d_state_ref, H * D * V);
    const auto st_chk = FromDev(d_state_chk, H * D * V);
    const std::string tag = "GDP chunkwise N=" + std::to_string(N);
    AssertErr((tag + " out").c_str(), MaxAbsErr(out_chk, out_ref), 3e-2f);
    AssertErr((tag + " state").c_str(), MaxAbsErr(st_chk, st_ref), 3e-2f);

    CHECK_HIP(hipFree(d_mix));
    CHECK_HIP(hipFree(d_alpha));
    CHECK_HIP(hipFree(d_beta));
    CHECK_HIP(hipFree(d_a));
    CHECK_HIP(hipFree(d_dtb));
    CHECK_HIP(hipFree(d_state_ref));
    CHECK_HIP(hipFree(d_state_chk));
    CHECK_HIP(hipFree(d_out_ref));
    CHECK_HIP(hipFree(d_out_chk));
    CHECK_HIP(hipFree(sc.u));
    CHECK_HIP(hipFree(sc.w));
    CHECK_HIP(hipFree(sc.k_t));
    CHECK_HIP(hipFree(sc.q_d));
    CHECK_HIP(hipFree(sc.a_qk));
    CHECK_HIP(hipFree(sc.g_end));
  }

  // Verify HcReadRmsNormPair against two separate HcReadRmsNorm calls (D=3072, N=512).
  const int Np = 512, Dp = 3072;
  std::vector<float> st(Np * 3 * Dp), wa(3), wb(3), nwa(Dp), nwb(Dp);
  for (auto& x : st) x = dist(rng);
  for (auto& x : wa) x = dist(rng);
  for (auto& x : wb) x = dist(rng);
  for (auto& x : nwa) x = 0.5f + std::fabs(dist(rng));
  for (auto& x : nwb) x = 0.5f + std::fabs(dist(rng));
  auto* d_st = ToDev(st);
  auto* d_wa = ToDev(wa);
  auto* d_wb = ToDev(wb);
  auto* d_nwa = ToDev(nwa);
  auto* d_nwb = ToDev(nwb);
  auto* d_oa1 = DevAlloc<float>(Np * Dp);
  auto* d_ob1 = DevAlloc<float>(Np * Dp);
  auto* d_oa2 = DevAlloc<float>(Np * Dp);
  auto* d_ob2 = DevAlloc<float>(Np * Dp);
  assert(LaunchHcReadRmsNorm(d_st, d_wa, d_nwa, d_oa1, Np, Dp, 1e-5f, nullptr));
  assert(LaunchHcReadRmsNorm(d_st, d_wb, d_nwb, d_ob1, Np, Dp, 1e-5f, nullptr));
  assert(LaunchHcReadRmsNormPair(d_st, d_wa, d_nwa, d_oa2, d_wb, d_nwb, d_ob2,
                                 Np, Dp, 1e-5f, nullptr));
  CHECK_HIP(hipDeviceSynchronize());
  AssertErr("HcReadRmsNormPair out_a",
            MaxAbsErr(FromDev(d_oa2, Np * Dp), FromDev(d_oa1, Np * Dp)), 1e-6f);
  AssertErr("HcReadRmsNormPair out_b",
            MaxAbsErr(FromDev(d_ob2, Np * Dp), FromDev(d_ob1, Np * Dp)), 1e-6f);
  CHECK_HIP(hipFree(d_st));
  CHECK_HIP(hipFree(d_wa));
  CHECK_HIP(hipFree(d_wb));
  CHECK_HIP(hipFree(d_nwa));
  CHECK_HIP(hipFree(d_nwb));
  CHECK_HIP(hipFree(d_oa1));
  CHECK_HIP(hipFree(d_ob1));
  CHECK_HIP(hipFree(d_oa2));
  CHECK_HIP(hipFree(d_ob2));
}

void TestScalarRadixTieBreak() {
  const int n_scores = 4096;
  const int top_k = 1024;
  std::vector<float> scores(n_scores, 1.5f);
  // Put 10 strictly higher scores near the end, rest all tied at 1.5f.
  for (int i = 0; i < 10; ++i) scores[n_scores - 1 - i] = 3.0f;

  auto* d_scores = ToDev(scores);
  auto* d_topk = DevAlloc<std::int32_t>(top_k);
  assert(LaunchIndexerSelect(d_scores, d_topk, n_scores - 1, 1, top_k, n_scores,
                             nullptr, nullptr));
  CHECK_HIP(hipDeviceSynchronize());
  auto got = FromDev(d_topk, top_k);
  std::sort(got.begin(), got.end());

  std::vector<std::int32_t> expected;
  expected.reserve(top_k);
  for (int i = 0; i < top_k - 10; ++i) expected.push_back(i);
  for (int i = n_scores - 10; i < n_scores; ++i) expected.push_back(i);
  assert(got == expected);
  std::printf("  %-32s PASS (deterministic tie-break)\n", "ScalarRadixTieBreak");

  CHECK_HIP(hipFree(d_scores));
  CHECK_HIP(hipFree(d_topk));
}

void TestHcWriteReadFused(std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  const int N = 512, D = 3072;
  std::vector<float> st(std::size_t(N) * 3 * D), upd(std::size_t(N) * D);
  std::vector<float> mix(9), hcw(3), hcra(3), hcrb(3), nwa(D), nwb(D);
  for (auto& x : st) x = dist(rng);
  for (auto& x : upd) x = dist(rng);
  for (auto& x : mix) x = dist(rng);
  for (auto& x : hcw) x = dist(rng);
  for (auto& x : hcra) x = dist(rng);
  for (auto& x : hcrb) x = dist(rng);
  for (auto& x : nwa) x = 0.5f + std::fabs(dist(rng));
  for (auto& x : nwb) x = 0.5f + std::fabs(dist(rng));

  auto* d_st_ref = ToDev(st);
  auto* d_st_chk = ToDev(st);
  auto* d_upd = ToDev(upd);
  auto* d_mix = ToDev(mix);
  auto* d_hcw = ToDev(hcw);
  auto* d_hcra = ToDev(hcra);
  auto* d_hcrb = ToDev(hcrb);
  auto* d_nwa = ToDev(nwa);
  auto* d_nwb = ToDev(nwb);
  auto* d_oa_ref = DevAlloc<float>(std::size_t(N) * D);
  auto* d_ob_ref = DevAlloc<float>(std::size_t(N) * D);
  auto* d_oa_chk = DevAlloc<float>(std::size_t(N) * D);
  auto* d_ob_chk = DevAlloc<float>(std::size_t(N) * D);

  // Single HcWriteReadRmsNorm vs HcWrite + HcReadRmsNorm
  assert(LaunchHcWrite(d_st_ref, d_mix, d_hcw, d_upd, N, D, nullptr));
  assert(LaunchHcReadRmsNorm(d_st_ref, d_hcra, d_nwa, d_oa_ref, N, D, 1e-5f,
                             nullptr));
  assert(LaunchHcWriteReadRmsNorm(d_st_chk, d_mix, d_hcw, d_upd, d_hcra, d_nwa,
                                  d_oa_chk, N, D, 1e-5f, nullptr));
  CHECK_HIP(hipDeviceSynchronize());
  AssertErr("HcWriteReadRmsNorm out",
            MaxAbsErr(FromDev(d_oa_chk, std::size_t(N) * D),
                      FromDev(d_oa_ref, std::size_t(N) * D)),
            1e-6f);
  AssertErr("HcWriteReadRmsNorm streams",
            MaxAbsErr(FromDev(d_st_chk, std::size_t(N) * 3 * D),
                      FromDev(d_st_ref, std::size_t(N) * 3 * D)),
            1e-6f);

  // Pair HcWriteReadRmsNormPair vs HcWrite + HcReadRmsNormPair
  CHECK_HIP(hipMemcpy(d_st_ref, st.data(), st.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  CHECK_HIP(hipMemcpy(d_st_chk, st.data(), st.size() * sizeof(float),
                      hipMemcpyHostToDevice));
  assert(LaunchHcWrite(d_st_ref, d_mix, d_hcw, d_upd, N, D, nullptr));
  assert(LaunchHcReadRmsNormPair(d_st_ref, d_hcra, d_nwa, d_oa_ref, d_hcrb,
                                 d_nwb, d_ob_ref, N, D, 1e-5f, nullptr));
  assert(LaunchHcWriteReadRmsNormPair(d_st_chk, d_mix, d_hcw, d_upd, d_hcra,
                                      d_nwa, d_oa_chk, d_hcrb, d_nwb, d_ob_chk,
                                      N, D, 1e-5f, nullptr));
  CHECK_HIP(hipDeviceSynchronize());
  AssertErr("HcWriteReadPair out_a",
            MaxAbsErr(FromDev(d_oa_chk, std::size_t(N) * D),
                      FromDev(d_oa_ref, std::size_t(N) * D)),
            1e-6f);
  AssertErr("HcWriteReadPair out_b",
            MaxAbsErr(FromDev(d_ob_chk, std::size_t(N) * D),
                      FromDev(d_ob_ref, std::size_t(N) * D)),
            1e-6f);
  AssertErr("HcWriteReadPair streams",
            MaxAbsErr(FromDev(d_st_chk, std::size_t(N) * 3 * D),
                      FromDev(d_st_ref, std::size_t(N) * 3 * D)),
            1e-6f);

  for (float* p : {d_st_ref, d_st_chk, d_upd, d_mix, d_hcw, d_hcra, d_hcrb,
                   d_nwa, d_nwb, d_oa_ref, d_ob_ref, d_oa_chk, d_ob_chk}) {
    CHECK_HIP(hipFree(p));
  }
}

void TestSmallBatch67Extra(hipblasHandle_t blas, std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
  const int in_dim = 1024;
  for (int out_dim : {256, 1280}) {
    std::vector<std::uint16_t> w_bf16(std::size_t(out_dim) * in_dim);
    std::vector<float> w_f32(std::size_t(out_dim) * in_dim);
    for (std::size_t i = 0; i < w_bf16.size(); ++i) {
      w_bf16[i] = HostF32ToBf16(dist(rng));
      w_f32[i] = dist(rng);
    }
    auto* d_wbf = ToDev(w_bf16);
    auto* d_wf = ToDev(w_f32);
    for (int N : {6, 7}) {
      std::vector<float> x(std::size_t(N) * in_dim);
      for (auto& v : x) v = dist(rng);
      auto* d_x = ToDev(x);
      auto* d_y = DevAlloc<float>(std::size_t(N) * out_dim);
      auto* d_xbf = DevAlloc<std::uint16_t>(std::size_t(N) * in_dim);

      assert(LaunchBf16Linear(blas, d_wbf, d_x, d_y, d_xbf, N, in_dim, out_dim,
                              false, nullptr));
      CHECK_HIP(hipDeviceSynchronize());
      auto got_bf = FromDev(d_y, std::size_t(N) * out_dim);

      assert(LaunchF32Linear(blas, d_wf, d_x, d_y, N, in_dim, out_dim, false,
                             nullptr));
      CHECK_HIP(hipDeviceSynchronize());
      auto got_f = FromDev(d_y, std::size_t(N) * out_dim);

      std::vector<float> ref_bf(std::size_t(N) * out_dim),
          ref_f(std::size_t(N) * out_dim);
      for (int t = 0; t < N; ++t) {
        for (int o = 0; o < out_dim; ++o) {
          double ab = 0.0, af = 0.0;
          for (int i = 0; i < in_dim; ++i) {
            const double xv = x[std::size_t(t) * in_dim + i];
            ab += double(HostBf16ToF32(w_bf16[std::size_t(o) * in_dim + i])) * xv;
            af += double(w_f32[std::size_t(o) * in_dim + i]) * xv;
          }
          ref_bf[std::size_t(t) * out_dim + o] = float(ab);
          ref_f[std::size_t(t) * out_dim + o] = float(af);
        }
      }
      char label[64];
      std::snprintf(label, sizeof(label), "Bf16Linear O=%d N=%d", out_dim, N);
      AssertErr(label, MaxAbsErr(got_bf, ref_bf), 5e-4f);
      std::snprintf(label, sizeof(label), "F32Linear O=%d N=%d", out_dim, N);
      AssertErr(label, MaxAbsErr(got_f, ref_f), 5e-4f);

      if (out_dim == 256) {
        auto* d_y0 = DevAlloc<float>(std::size_t(N) * 64);
        auto* d_y1 = DevAlloc<float>(std::size_t(N) * 192);
        MultiBf16Proj bp{};
        bp.count = 2;
        bp.w[0] = d_wbf; bp.y[0] = d_y0; bp.out_dim[0] = 64;
        bp.w[1] = d_wbf; bp.y[1] = d_y1; bp.out_dim[1] = 192;
        assert(LaunchBf16MultiLinear(bp, d_x, N, in_dim, nullptr));
        CHECK_HIP(hipDeviceSynchronize());
        auto g1 = FromDev(d_y1, std::size_t(N) * 192);
        std::vector<float> r1(std::size_t(N) * 192);
        for (int t = 0; t < N; ++t) {
          for (int o = 0; o < 192; ++o) {
            r1[std::size_t(t) * 192 + o] = ref_bf[std::size_t(t) * out_dim + o];
          }
        }
        std::snprintf(label, sizeof(label), "Bf16MultiLinear N=%d", N);
        AssertErr(label, MaxAbsErr(g1, r1), 5e-4f);
        CHECK_HIP(hipFree(d_y0));
        CHECK_HIP(hipFree(d_y1));
      }

      CHECK_HIP(hipFree(d_x));
      CHECK_HIP(hipFree(d_y));
      CHECK_HIP(hipFree(d_xbf));
    }
    CHECK_HIP(hipFree(d_wbf));
    CHECK_HIP(hipFree(d_wf));
  }
}

void TestDenseQuantWmmaX16(std::mt19937& rng) {
  if (!IsRdna3DenseWmmaAvailable()) {
    std::puts("  SKIP: TestDenseQuantWmmaX16 (non-RDNA3 device)");
    return;
  }
  std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
  auto h2f = [](std::uint16_t u) -> float {
    __half h;
    std::memcpy(static_cast<void*>(&h), &u, 2);
    return __half2float(h);
  };
  auto clamp_relu_sqr = [](float v, float limit) -> float {
    if (v <= 0.0f) return 0.0f;
    const float t = (limit > 0.0f) ? (limit * std::tanh(v / limit)) : v;
    return t * t;
  };
  const int in_dim = 256;
  for (int out_dim : {24, 72, 256, 1280}) {
    std::vector<std::uint16_t> w_bf(std::size_t(out_dim) * in_dim);
    for (auto& v : w_bf) v = HostF32ToBf16(dist(rng));
    auto* d_wbf = ToDev(w_bf);
    const std::size_t n_blocks = std::size_t(out_dim) * (in_dim / 32);
    Q8SoA q8{DevAlloc<std::int8_t>(n_blocks * 32),
             DevAlloc<std::uint16_t>(n_blocks)};
    Q4SoA q4{DevAlloc<std::uint8_t>(n_blocks * 16),
             DevAlloc<std::uint16_t>(n_blocks)};
    assert(LaunchQuantizeBf16ToQ8SoA(d_wbf, q8, out_dim, in_dim, nullptr));
    assert(LaunchQuantizeBf16ToQ4SoA(d_wbf, q4, out_dim, in_dim, nullptr));
    CHECK_HIP(hipDeviceSynchronize());
    const auto q8_qs = FromDev(q8.qs, n_blocks * 32);
    const auto q8_sc = FromDev(q8.scales, n_blocks);
    const auto q4_qs = FromDev(q4.qs, n_blocks * 16);
    const auto q4_sc = FromDev(q4.scales, n_blocks);
    std::vector<float> w_q8_f(w_bf.size()), w_q4_f(w_bf.size());
    for (std::size_t b = 0; b < n_blocks; ++b) {
      const float s8 = h2f(q8_sc[b]);
      const float s4 = h2f(q4_sc[b]);
      for (int i = 0; i < 32; ++i) w_q8_f[b * 32 + i] = float(q8_qs[b * 32 + i]) * s8;
      for (int j = 0; j < 16; ++j) {
        const std::uint8_t byte = q4_qs[b * 16 + j];
        w_q4_f[b * 32 + j] = float(int(byte & 0x0f) - 8) * s4;
        w_q4_f[b * 32 + 16 + j] = float(int(byte >> 4) - 8) * s4;
      }
    }

    for (int N : {17, 65, 130, 300}) {
      const int n16 = (N + 15) & ~15;
      std::vector<float> x(std::size_t(N) * in_dim);
      std::vector<float> y_init(std::size_t(N) * out_dim);
      for (auto& v : x) v = dist(rng);
      for (auto& v : y_init) v = dist(rng);
      auto* d_x = ToDev(x);
      auto* d_x16 = DevAlloc<std::uint16_t>(std::size_t(n16) * in_dim);
      auto* d_y = DevAlloc<float>(std::size_t(N) * out_dim);
      assert(LaunchPackF32ToX16(d_x, d_x16, N, in_dim, nullptr));
      const bool add_y = (N == 65 || N == 300);
      const float relu_lim = (N == 130 && out_dim == 72) ? 16.0f : 0.0f;

      for (int mode = 0; mode < 2; ++mode) {
        const DenseWeight dw =
            (mode == 0) ? DenseWeight::FromQ8(q8) : DenseWeight::FromQ4(q4);
        const auto& wf = (mode == 0) ? w_q8_f : w_q4_f;
        CHECK_HIP(hipMemcpy(d_y, y_init.data(), y_init.size() * sizeof(float),
                            hipMemcpyHostToDevice));
        assert(LaunchDenseLinearX16(dw, d_x16, d_y, N, in_dim, out_dim, add_y,
                                    nullptr, relu_lim));
        CHECK_HIP(hipDeviceSynchronize());
        const auto got = FromDev(d_y, y_init.size());
        std::vector<float> ref(y_init.size());
        float max_ref = 0.0f;
        for (int t = 0; t < N; ++t) {
          for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int i = 0; i < in_dim; ++i)
              acc += double(wf[std::size_t(o) * in_dim + i]) *
                     x[std::size_t(t) * in_dim + i];
            float v = static_cast<float>(acc);
            if (relu_lim > 0.0f) v = clamp_relu_sqr(v, relu_lim);
            if (add_y) v += y_init[std::size_t(t) * out_dim + o];
            ref[std::size_t(t) * out_dim + o] = v;
            max_ref = std::max(max_ref, std::fabs(v));
          }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "%sWmmaX16 O=%d N=%d",
                      mode == 0 ? "Q8" : "Q4", out_dim, N);
        AssertErr(label, MaxAbsErr(got, ref) / std::max(1.0f, max_ref), 3e-3f);
      }

      // Fused 2-layer Crelu2->x16 + down(add_to_y=true) check on out_dim == 256.
      if (out_dim == 256 && (N == 17 || N == 130)) {
        const int down_out = 128;
        std::vector<std::uint16_t> wd_bf(std::size_t(down_out) * out_dim);
        for (auto& v : wd_bf) v = HostF32ToBf16(dist(rng));
        auto* d_wdbf = ToDev(wd_bf);
        const std::size_t dn_blocks = std::size_t(down_out) * (out_dim / 32);
        Q4SoA q4d{DevAlloc<std::uint8_t>(dn_blocks * 16),
                  DevAlloc<std::uint16_t>(dn_blocks)};
        Q8SoA q8d{DevAlloc<std::int8_t>(dn_blocks * 32),
                  DevAlloc<std::uint16_t>(dn_blocks)};
        assert(LaunchQuantizeBf16ToQ4SoA(d_wdbf, q4d, down_out, out_dim, nullptr));
        assert(LaunchQuantizeBf16ToQ8SoA(d_wdbf, q8d, down_out, out_dim, nullptr));
        CHECK_HIP(hipDeviceSynchronize());
        const auto q4d_qs = FromDev(q4d.qs, dn_blocks * 16);
        const auto q4d_sc = FromDev(q4d.scales, dn_blocks);
        const auto q8d_qs = FromDev(q8d.qs, dn_blocks * 32);
        const auto q8d_sc = FromDev(q8d.scales, dn_blocks);
        std::vector<float> wd_q4_f(wd_bf.size()), wd_q8_f(wd_bf.size());
        for (std::size_t b = 0; b < dn_blocks; ++b) {
          const float s4 = h2f(q4d_sc[b]);
          const float s8 = h2f(q8d_sc[b]);
          for (int i = 0; i < 32; ++i)
            wd_q8_f[b * 32 + i] = float(q8d_qs[b * 32 + i]) * s8;
          for (int j = 0; j < 16; ++j) {
            const std::uint8_t byte = q4d_qs[b * 16 + j];
            wd_q4_f[b * 32 + j] = float(int(byte & 0x0f) - 8) * s4;
            wd_q4_f[b * 32 + 16 + j] = float(int(byte >> 4) - 8) * s4;
          }
        }
        std::vector<float> d_init(std::size_t(N) * down_out);
        for (auto& v : d_init) v = dist(rng);
        auto* d_mid_x16 = DevAlloc<std::uint16_t>(std::size_t(n16) * out_dim);
        auto* d_out = DevAlloc<float>(std::size_t(N) * down_out);
        for (int mode = 0; mode < 2; ++mode) {
          const DenseWeight up_w =
              (mode == 0) ? DenseWeight::FromQ8(q8) : DenseWeight::FromQ4(q4);
          const DenseWeight dn_w =
              (mode == 0) ? DenseWeight::FromQ8(q8d) : DenseWeight::FromQ4(q4d);
          const auto& wuf = (mode == 0) ? w_q8_f : w_q4_f;
          const auto& wdf = (mode == 0) ? wd_q8_f : wd_q4_f;
          CHECK_HIP(hipMemcpy(d_out, d_init.data(), d_init.size() * sizeof(float),
                              hipMemcpyHostToDevice));
          assert(LaunchDenseLinearX16Crelu2ToX16(up_w, d_x16, d_mid_x16, N,
                                                 in_dim, out_dim, 16.0f,
                                                 nullptr));
          assert(LaunchDenseLinearX16(dn_w, d_mid_x16, d_out, N, out_dim,
                                      down_out, true, nullptr));
          CHECK_HIP(hipDeviceSynchronize());
          const auto got = FromDev(d_out, d_init.size());
          std::vector<float> ref(d_init.size());
          float max_ref = 0.0f;
          for (int t = 0; t < N; ++t) {
            std::vector<float> mid(out_dim);
            for (int m = 0; m < out_dim; ++m) {
              double a = 0.0;
              for (int i = 0; i < in_dim; ++i)
                a += double(wuf[std::size_t(m) * in_dim + i]) *
                     x[std::size_t(t) * in_dim + i];
              mid[m] = clamp_relu_sqr(static_cast<float>(a), 16.0f);
            }
            for (int o = 0; o < down_out; ++o) {
              double a = d_init[std::size_t(t) * down_out + o];
              for (int m = 0; m < out_dim; ++m)
                a += double(wdf[std::size_t(o) * out_dim + m]) * mid[m];
              ref[std::size_t(t) * down_out + o] = static_cast<float>(a);
              max_ref = std::max(max_ref, std::fabs(static_cast<float>(a)));
            }
          }
          char label[64];
          std::snprintf(label, sizeof(label), "%sCrelu2X16 N=%d",
                        mode == 0 ? "Q8" : "Q4", N);
          AssertErr(label, MaxAbsErr(got, ref) / std::max(1.0f, max_ref), 3e-3f);
        }
        CHECK_HIP(hipFree(d_wdbf));
        CHECK_HIP(hipFree(q4d.qs));
        CHECK_HIP(hipFree(q4d.scales));
        CHECK_HIP(hipFree(q8d.qs));
        CHECK_HIP(hipFree(q8d.scales));
        CHECK_HIP(hipFree(d_mid_x16));
        CHECK_HIP(hipFree(d_out));
      }

      CHECK_HIP(hipFree(d_x));
      CHECK_HIP(hipFree(d_x16));
      CHECK_HIP(hipFree(d_y));
    }
    CHECK_HIP(hipFree(d_wbf));
    CHECK_HIP(hipFree(q8.qs));
    CHECK_HIP(hipFree(q8.scales));
    CHECK_HIP(hipFree(q4.qs));
    CHECK_HIP(hipFree(q4.scales));
  }
}

void TestMqaWmmaAndSplitKV(std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
  constexpr int max_kv = 2500;
  constexpr int n_heads = 16;
  constexpr int head_dim = 256;
  const float scale = 1.0f / std::sqrt(float(head_dim));
  auto h2f = [](std::uint16_t u) -> float {
    __half h;
    std::memcpy(static_cast<void*>(&h), &u, 2);
    return __half2float(h);
  };

  std::vector<float> k_all(std::size_t(max_kv) * head_dim);
  std::vector<float> v_all(std::size_t(max_kv) * head_dim);
  for (auto& x : k_all) x = dist(rng);
  for (auto& x : v_all) x = dist(rng);
  auto* d_kf = ToDev(k_all);
  auto* d_vf = ToDev(v_all);
  auto* d_kc = DevAlloc<std::uint16_t>(k_all.size());
  auto* d_vc = DevAlloc<std::uint16_t>(v_all.size());
  assert(LaunchKvCacheAppendFp16(d_kf, d_vf, d_kc, d_vc, 0, max_kv, head_dim,
                                 nullptr));
  CHECK_HIP(hipDeviceSynchronize());
  const auto kc_h = FromDev(d_kc, k_all.size());
  const auto vc_h = FromDev(d_vc, v_all.size());

  auto cpu_mqa = [&](const std::vector<float>& q,
                     const std::vector<std::int32_t>* topk, int pos0, int n_tok,
                     int top_k) {
    std::vector<float> ref(std::size_t(n_tok) * n_heads * head_dim, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
      const int valid = pos0 + t + 1;
      for (int h = 0; h < n_heads; ++h) {
        const float* qp = q.data() + (std::size_t(t) * n_heads + h) * head_dim;
        const int n_keys = topk ? top_k : valid;
        std::vector<double> scores(n_keys, -1e30);
        double mx = -1e30;
        for (int m = 0; m < n_keys; ++m) {
          const int j = topk ? (*topk)[std::size_t(t) * top_k + m] : m;
          if (j < 0 || j >= valid) continue;
          double dot = 0.0;
          for (int d = 0; d < head_dim; ++d)
            dot += double(qp[d]) * h2f(kc_h[std::size_t(j) * head_dim + d]);
          scores[m] = dot * scale;
          mx = std::max(mx, scores[m]);
        }
        std::vector<double> w(n_keys, 0.0);
        double sum = 0.0;
        if (mx > -1e29) {
          for (int m = 0; m < n_keys; ++m) {
            const int j = topk ? (*topk)[std::size_t(t) * top_k + m] : m;
            if (j < 0 || j >= valid) continue;
            w[m] = std::exp(scores[m] - mx);
            sum += w[m];
          }
        }
        const double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
        for (int d = 0; d < head_dim; ++d) {
          double acc = 0.0;
          for (int m = 0; m < n_keys; ++m) {
            const int j = topk ? (*topk)[std::size_t(t) * top_k + m] : m;
            if (j < 0 || j >= valid) continue;
            acc += w[m] * h2f(vc_h[std::size_t(j) * head_dim + d]);
          }
          ref[(std::size_t(t) * n_heads + h) * head_dim + d] =
              static_cast<float>(acc * inv);
        }
      }
    }
    return ref;
  };

  auto make_topk = [&](int n_tok, int pos0, int top_k) {
    std::vector<std::int32_t> topk(std::size_t(n_tok) * top_k, -1);
    std::uniform_int_distribution<int> pd(0, max_kv - 1);
    for (int t = 0; t < n_tok; ++t) {
      const int valid = pos0 + t + 1;
      for (int m = 0; m < top_k; ++m) {
        if (m % 17 == 16 || (m >= 60 && m < 128 && top_k == 2048)) {
          topk[std::size_t(t) * top_k + m] = -1;
        } else {
          topk[std::size_t(t) * top_k + m] = pd(rng) % valid;
        }
      }
    }
    return topk;
  };

  MqaSplitScratch split{};
  split.buf = DevAlloc<float>(MqaSplitScratch::Elems());

  // 1. Sparse WMMA (N=19, top_k=64 and 2048 with -1 padded entries).
  for (int top_k : {64, 2048}) {
    const int n_tok = 19;
    const int pos0 = max_kv - n_tok;
    std::vector<float> q(std::size_t(n_tok) * n_heads * head_dim);
    for (auto& x : q) x = dist(rng);
    auto topk = make_topk(n_tok, pos0, top_k);
    auto* d_q = ToDev(q);
    auto* d_topk = ToDev(topk);
    auto* d_o = DevAlloc<float>(q.size());
    assert(LaunchMqaAttention(d_q, d_kc, d_vc, d_topk, d_o, pos0, n_tok,
                              n_heads, head_dim, top_k, scale, nullptr, false,
                              &split, true));
    CHECK_HIP(hipDeviceSynchronize());
    const auto got = FromDev(d_o, q.size());
    const auto ref = cpu_mqa(q, &topk, pos0, n_tok, top_k);
    char label[64];
    std::snprintf(label, sizeof(label), "MQA WMMA Sparse K=%d", top_k);
    AssertErr(label, MaxAbsErr(got, ref), 2e-3f);
    CHECK_HIP(hipFree(d_q));
    CHECK_HIP(hipFree(d_topk));
    CHECK_HIP(hipFree(d_o));
  }

  // 2. Dense causal WMMA (N=35, pos0=0 and pos0=64).
  for (int pos0 : {0, 64}) {
    const int n_tok = 35;
    std::vector<float> q(std::size_t(n_tok) * n_heads * head_dim);
    for (auto& x : q) x = dist(rng);
    auto* d_q = ToDev(q);
    auto* d_o = DevAlloc<float>(q.size());
    assert(LaunchMqaAttention(d_q, d_kc, d_vc, nullptr, d_o, pos0, n_tok,
                              n_heads, head_dim, 0, scale, nullptr, false,
                              &split, true));
    CHECK_HIP(hipDeviceSynchronize());
    const auto got = FromDev(d_o, q.size());
    const auto ref = cpu_mqa(q, nullptr, pos0, n_tok, 0);
    char label[64];
    std::snprintf(label, sizeof(label), "MQA WMMA Dense pos0=%d", pos0);
    AssertErr(label, MaxAbsErr(got, ref), 2e-3f);
    CHECK_HIP(hipFree(d_q));
    CHECK_HIP(hipFree(d_o));
  }

  // 3. Split-KV decode/verify (N=1, 4, 7; top_k=512, 2048 w/ -1; dense pos0=512).
  for (int n_tok : {1, 4, 7}) {
    const int pos0 = max_kv - n_tok;
    std::vector<float> q(std::size_t(n_tok) * n_heads * head_dim);
    for (auto& x : q) x = dist(rng);
    auto* d_q = ToDev(q);
    auto* d_o = DevAlloc<float>(q.size());
    for (int top_k : {512, 2048}) {
      auto topk = make_topk(n_tok, pos0, top_k);
      auto* d_topk = ToDev(topk);
      assert(LaunchMqaAttention(d_q, d_kc, d_vc, d_topk, d_o, pos0, n_tok,
                                n_heads, head_dim, top_k, scale, nullptr, false,
                                &split, true));
      CHECK_HIP(hipDeviceSynchronize());
      const auto got = FromDev(d_o, q.size());
      const auto ref = cpu_mqa(q, &topk, pos0, n_tok, top_k);
      char label[64];
      std::snprintf(label, sizeof(label), "MQA SplitKV N=%d K=%d", n_tok, top_k);
      AssertErr(label, MaxAbsErr(got, ref), 1e-5f);
      CHECK_HIP(hipFree(d_topk));
    }
    assert(LaunchMqaAttention(d_q, d_kc, d_vc, nullptr, d_o, 512, n_tok,
                              n_heads, head_dim, 0, scale, nullptr, false,
                              &split, true));
    CHECK_HIP(hipDeviceSynchronize());
    const auto got_d = FromDev(d_o, q.size());
    const auto ref_d = cpu_mqa(q, nullptr, 512, n_tok, 0);
    char label[64];
    std::snprintf(label, sizeof(label), "MQA SplitKV Dense N=%d", n_tok);
    AssertErr(label, MaxAbsErr(got_d, ref_d), 1e-5f);
    CHECK_HIP(hipFree(d_q));
    CHECK_HIP(hipFree(d_o));
  }

  CHECK_HIP(hipFree(split.buf));
  CHECK_HIP(hipFree(d_kf));
  CHECK_HIP(hipFree(d_vf));
  CHECK_HIP(hipFree(d_kc));
  CHECK_HIP(hipFree(d_vc));
}

float HostUe8m0Scale(float amax, float floor_v) {
  const float a = std::max(amax, floor_v);
  const float raw = a * (1.0f / 448.0f);
  std::uint32_t bits = 0;
  std::memcpy(&bits, &raw, 4);
  bits = (bits + 0x007FFFFFu) & 0x7F800000u;
  float sc = 0.0f;
  std::memcpy(&sc, &bits, 4);
  return sc;
}

std::uint8_t HostF32ToE4m3(float x) {
  const float clamped = std::min(std::max(x, -448.0f), 448.0f);
  std::uint32_t u = 0;
  std::memcpy(&u, &clamped, 4);
  const std::uint32_t sign = (u >> 24) & 0x80u;
  const std::uint32_t mag = u & 0x7FFFFFFFu;
  if (mag < 0x3C800000u) {
    float mag_f = 0.0f;
    std::memcpy(&mag_f, &mag, 4);
    return static_cast<std::uint8_t>(
        sign | static_cast<std::uint32_t>(std::rint(mag_f * 512.0f)));
  }
  const std::uint32_t rounded =
      (mag + 0x7FFFFu + ((mag >> 20) & 1u)) & 0xFFF00000u;
  return static_cast<std::uint8_t>(sign | ((rounded - (120u << 23)) >> 20));
}

float HostE4m3ToF32(std::uint8_t c) {
  const std::uint32_t mag = c & 0x7Fu;
  const std::uint32_t sign = (static_cast<std::uint32_t>(c) & 0x80u) << 24;
  const std::uint32_t normal = (mag << 20) + (120u << 23);
  const float sub_f = static_cast<float>(mag) * 0.001953125f;
  std::uint32_t sub = 0;
  std::memcpy(&sub, &sub_f, 4);
  const std::uint32_t out = sign | ((mag >> 3) ? normal : sub);
  float f = 0.0f;
  std::memcpy(&f, &out, 4);
  return f;
}

void TestFp8KvAndIndexer(std::mt19937& rng) {
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

  // 1. Exact byte-for-byte append test incl. zeros, negatives, and scale exponents 94..135.
  {
    constexpr int n_rows = 16;
    std::vector<float> k(n_rows * 256, 0.0f), v(n_rows * 256, 0.0f),
        ki(n_rows * 128, 0.0f);
    for (int r = 1; r < n_rows; ++r) {
      for (int i = 0; i < 256; ++i) {
        k[r * 256 + i] = dist(rng);
        v[r * 256 + i] = dist(rng);
      }
      for (int i = 0; i < 128; ++i) ki[r * 128 + i] = dist(rng);
    }
    // Row 1: purely negative values.
    for (int i = 0; i < 256; ++i) {
      k[256 + i] = -std::fabs(k[256 + i]) - 1e-3f;
      v[256 + i] = -std::fabs(v[256 + i]) - 1e-3f;
    }
    for (int i = 0; i < 128; ++i) ki[128 + i] = -std::fabs(ki[128 + i]) - 1e-3f;
    // Rows 2..7: force UE8M0 exponents {94, 95, 104, 105, 134, 135}.
    // For e=135 (sc=256), use 58000 (> 448*128=57344, yet quantized 57344 < FP16 max 65504).
    const int exps[6] = {94, 95, 104, 105, 134, 135};
    for (int e_i = 0; e_i < 6; ++e_i) {
      const int r = 2 + e_i;
      const float peak = (exps[e_i] == 135)
                             ? 58000.0f
                             : (448.0f * std::ldexp(1.0f, exps[e_i] - 127));
      std::fill(k.begin() + r * 256, k.begin() + (r + 1) * 256, 0.0f);
      std::fill(v.begin() + r * 256, v.begin() + (r + 1) * 256, 0.0f);
      std::fill(ki.begin() + r * 128, ki.begin() + (r + 1) * 128, 0.0f);
      k[r * 256 + 0] = peak;
      k[r * 256 + 128] = -peak;
      v[r * 256 + 0] = peak * 0.5f;
      v[r * 256 + 128] = -peak * 0.5f;
      ki[r * 128 + 0] = peak;
      // Add small subnormal values inside the same group.
      k[r * 256 + 1] = peak * 0.001f;
      v[r * 256 + 1] = -peak * 0.001f;
      ki[r * 128 + 1] = peak * 0.001f;
    }

    auto* d_k = ToDev(k);
    auto* d_v = ToDev(v);
    auto* d_ki = ToDev(ki);
    auto* d_kv8 = DevAlloc<std::uint8_t>(n_rows * kFp8KvRowBytes);
    auto* d_ki8 = DevAlloc<std::uint8_t>(n_rows * kFp8IdxRowBytes);
    CHECK_HIP(hipMemset(d_kv8, 0xaa, n_rows * kFp8KvRowBytes));
    CHECK_HIP(hipMemset(d_ki8, 0xaa, n_rows * kFp8IdxRowBytes));
    assert(LaunchKvCacheAppendFp8(d_k, d_v, d_kv8, 0, n_rows, 256, nullptr));
    assert(LaunchIdxCacheAppendFp8(d_ki, d_ki8, 0, n_rows, 128, nullptr));
    CHECK_HIP(hipDeviceSynchronize());
    const auto got_kv = FromDev(d_kv8, n_rows * kFp8KvRowBytes);
    const auto got_ki = FromDev(d_ki8, n_rows * kFp8IdxRowBytes);

    std::vector<std::uint8_t> ref_kv(n_rows * kFp8KvRowBytes, 0);
    std::vector<std::uint8_t> ref_ki(n_rows * kFp8IdxRowBytes, 0);
    for (int r = 0; r < n_rows; ++r) {
      std::uint8_t* dst = ref_kv.data() + r * kFp8KvRowBytes;
      float scales[4];
      for (int part = 0; part < 2; ++part) {
        const float* src = (part == 0 ? k.data() : v.data()) + r * 256;
        for (int g = 0; g < 2; ++g) {
          float amax = 0.0f;
          for (int i = 0; i < 128; ++i)
            amax = std::max(amax, std::fabs(src[g * 128 + i]));
          const float sc = HostUe8m0Scale(amax, 0.0f);
          const float qsc = (sc == 0.0f) ? 0.0f : (1.0f / sc);
          scales[part * 2 + g] = sc;
          for (int i = 0; i < 128; ++i)
            dst[part * 256 + g * 128 + i] = HostF32ToE4m3(src[g * 128 + i] * qsc);
        }
      }
      std::memcpy(dst + 512, scales, 16);

      std::uint8_t* idst = ref_ki.data() + r * kFp8IdxRowBytes;
      float iamax = 0.0f;
      for (int i = 0; i < 128; ++i)
        iamax = std::max(iamax, std::fabs(ki[r * 128 + i]));
      const float isc = HostUe8m0Scale(iamax, 1e-10f);
      const float iqsc = (isc == 0.0f) ? 0.0f : (1.0f / isc);
      for (int i = 0; i < 128; ++i)
        idst[i] = HostF32ToE4m3(ki[r * 128 + i] * iqsc);
      std::memcpy(idst + 128, &isc, 4);
    }
    assert(got_kv == ref_kv);
    assert(got_ki == ref_ki);
    std::puts("  FP8 KV & Idx append: exact byte-for-byte parity (incl. e=94..135)");

    // Dedicated edge-exponent MQA check (fast e=95,104,105,134 and slow e=94,135).
    std::vector<float> q_edge(16 * 256, 0.0f);
    for (int h = 0; h < 16; ++h) {
      q_edge[h * 256 + 2] = 0.1f * (h + 1);
      q_edge[h * 256 + 1] = 1e-5f * (h + 1);
    }
    auto* d_qe = ToDev(q_edge);
    auto* d_oe_ref = DevAlloc<float>(q_edge.size());
    auto* d_oe_wmma = DevAlloc<float>(q_edge.size());
    const float scale = 1.0f / std::sqrt(256.0f);
    assert(LaunchMqaAttentionFp8(d_qe, d_kv8, nullptr, d_oe_ref, n_rows - 1, 1,
                                 16, 256, 0, scale, nullptr, nullptr, false));
    // Trigger WMMA kernel directly via 9 tokens or verify non-NaN finite via fallback + batch=9.
    std::vector<float> q_edge9(9 * 16 * 256, 0.0f);
    for (int t = 0; t < 9; ++t) {
      std::copy(q_edge.begin(), q_edge.end(), q_edge9.begin() + t * 16 * 256);
    }
    auto* d_qe9 = ToDev(q_edge9);
    auto* d_oe9_ref = DevAlloc<float>(q_edge9.size());
    auto* d_oe9_wmma = DevAlloc<float>(q_edge9.size());
    assert(LaunchMqaAttentionFp8(d_qe9, d_kv8, nullptr, d_oe9_ref, 7, 9, 16,
                                 256, 0, scale, nullptr, nullptr, false));
    assert(LaunchMqaAttentionFp8(d_qe9, d_kv8, nullptr, d_oe9_wmma, 7, 9, 16,
                                 256, 0, scale, nullptr, nullptr, true));
    CHECK_HIP(hipDeviceSynchronize());
    const auto oe_ref = FromDev(d_oe9_ref, q_edge9.size());
    const auto oe_wmma = FromDev(d_oe9_wmma, q_edge9.size());
    for (std::size_t i = 0; i < oe_ref.size(); ++i) {
      assert(std::isfinite(oe_ref[i]));
      assert(std::isfinite(oe_wmma[i]));
    }
    // Check relative tolerance because row 7 has peak value ~448*256.
    float max_rel = 0.0f;
    for (std::size_t i = 0; i < oe_ref.size(); ++i) {
      const float denom = std::max(1.0f, std::fabs(oe_ref[i]));
      max_rel = std::max(max_rel, std::fabs(oe_ref[i] - oe_wmma[i]) / denom);
    }
    AssertErr("FP8 MQA edge-exp WMMA rel", max_rel, 5e-3f);

    CHECK_HIP(hipFree(d_qe));
    CHECK_HIP(hipFree(d_oe_ref));
    CHECK_HIP(hipFree(d_oe_wmma));
    CHECK_HIP(hipFree(d_qe9));
    CHECK_HIP(hipFree(d_oe9_ref));
    CHECK_HIP(hipFree(d_oe9_wmma));
    CHECK_HIP(hipFree(d_k));
    CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_ki));
    CHECK_HIP(hipFree(d_kv8));
    CHECK_HIP(hipFree(d_ki8));
  }

  // 2. Indexer scoring FP8 parity at stride = 91155.
  {
    constexpr int stride = 91155;
    constexpr int n = 32;
    std::vector<float> keys(stride * 128), q(n * 512), weights(n * 4);
    for (auto& x : keys) x = dist(rng);
    for (auto& x : q) x = dist(rng);
    for (auto& x : weights) x = dist(rng);
    auto* d_k32 = ToDev(keys);
    auto* d_k8 = DevAlloc<std::uint8_t>(static_cast<std::size_t>(stride) *
                                        kFp8IdxRowBytes);
    auto* d_q = ToDev(q);
    auto* d_w = ToDev(weights);
    auto* d_sc = DevAlloc<float>(static_cast<std::size_t>(n) * stride);
    assert(LaunchIdxCacheAppendFp8(d_k32, d_k8, 0, stride, 128, nullptr));
    CHECK_HIP(hipDeviceSynchronize());
    const auto h_k8 =
        FromDev(d_k8, static_cast<std::size_t>(stride) * kFp8IdxRowBytes);

    for (int batch : {1, 2, 3, 4, 5, 6, 7, 8, n}) {
      const auto eval = [&](bool tiled) {
        CHECK_HIP(hipMemset(d_sc, 0xff,
                            static_cast<std::size_t>(batch) * stride *
                                sizeof(float)));
        assert(LaunchIndexerScoresFp8(d_q, d_w, d_k8, d_sc, stride - batch,
                                      batch, 4, 128, stride, nullptr, tiled));
        return FromDev(d_sc, static_cast<std::size_t>(batch) * stride);
      };
      const auto ref = eval(false);
      const auto got = eval(true);
      if (batch < 5) {
        assert(ref == got);
      } else {
        float max_diff = 0.0f;
        for (std::size_t i = 0; i < ref.size(); ++i) {
          if (ref[i] == -FLT_MAX) {
            assert(got[i] == -FLT_MAX);
          } else {
            max_diff = std::max(max_diff, std::fabs(ref[i] - got[i]));
          }
        }
        assert(max_diff < 2e-3f);
      }
      if (batch == 1 || batch == 4) {
        // Spot-check against CPU FP64 reference of quantized FP8 keys.
        const double scale = 1.0 / std::sqrt(512.0);
        float max_cpu_err = 0.0f;
        for (int t = 0; t < batch; ++t) {
          for (int j : {0, 123, 4567, 91150, stride - 1}) {
            if (j > stride - batch + t) {
              assert(got[static_cast<std::size_t>(t) * stride + j] == -FLT_MAX);
              continue;
            }
            const std::uint8_t* row =
                h_k8.data() + static_cast<std::size_t>(j) * kFp8IdxRowBytes;
            float ks = 0.0f;
            std::memcpy(&ks, row + 128, 4);
            double tot = 0.0;
            for (int h = 0; h < 4; ++h) {
              double dot = 0.0;
              for (int d = 0; d < 128; ++d) {
                dot += double(q[(t * 4 + h) * 128 + d]) *
                       double(HostE4m3ToF32(row[d]) * ks);
              }
              tot += std::max(0.0, dot) * double(weights[t * 4 + h]) * scale;
            }
            max_cpu_err = std::max(
                max_cpu_err,
                std::fabs(got[static_cast<std::size_t>(t) * stride + j] -
                          static_cast<float>(tot)));
          }
        }
        assert(max_cpu_err < 1e-4f);
      }
    }
    std::puts("  FP8 Indexer scores: 0-ULP decode/verify + WMMA parity at 91155 keys");
    CHECK_HIP(hipFree(d_k32));
    CHECK_HIP(hipFree(d_k8));
    CHECK_HIP(hipFree(d_q));
    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_sc));
  }

  // 3. MQA FP8 dense & sparse parity (fallback, Split-KV, WMMA).
  {
    constexpr int n_kv = 2500;
    constexpr int n_heads = 16;
    constexpr int head_dim = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> k(n_kv * head_dim), v(n_kv * head_dim);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    // Inject small-scale exponent rows (e=94, 95, 104, 105) inside normal context.
    const int tiny_exps[4] = {94, 95, 104, 105};
    for (int i = 0; i < 4; ++i) {
      const int r = 10 + i;
      const float peak = 448.0f * std::ldexp(1.0f, tiny_exps[i] - 127);
      std::fill(k.begin() + r * 256, k.begin() + (r + 1) * 256, peak * 0.25f);
      std::fill(v.begin() + r * 256, v.begin() + (r + 1) * 256, peak * 0.25f);
      k[r * 256] = peak;
      k[r * 256 + 128] = -peak;
      v[r * 256] = peak;
      v[r * 256 + 128] = -peak;
    }

    auto* d_k = ToDev(k);
    auto* d_v = ToDev(v);
    auto* d_kv8 = DevAlloc<std::uint8_t>(n_kv * kFp8KvRowBytes);
    assert(LaunchKvCacheAppendFp8(d_k, d_v, d_kv8, 0, n_kv, head_dim, nullptr));
    CHECK_HIP(hipDeviceSynchronize());
    const auto h_kv8 = FromDev(d_kv8, n_kv * kFp8KvRowBytes);

    auto cpu_mqa_fp8 = [&](const std::vector<float>& q,
                           const std::vector<std::int32_t>* topk, int pos0,
                           int n_tok, int top_k) {
      std::vector<float> out(static_cast<std::size_t>(n_tok) * n_heads * head_dim,
                             0.0f);
      for (int t = 0; t < n_tok; ++t) {
        const int valid_kv = pos0 + t + 1;
        const int n_keys = topk ? top_k : valid_kv;
        for (int h = 0; h < n_heads; ++h) {
          const float* qp = q.data() + (t * n_heads + h) * head_dim;
          std::vector<double> scores(n_keys, -1e30);
          double mx = -1e30;
          for (int i = 0; i < n_keys; ++i) {
            const int p = topk ? (*topk)[t * top_k + i] : i;
            if (p < 0 || p >= valid_kv) continue;
            const std::uint8_t* row = h_kv8.data() + p * kFp8KvRowBytes;
            float sc[4];
            std::memcpy(sc, row + 512, 16);
            double dot = 0.0;
            for (int d = 0; d < head_dim; ++d) {
              const float sk = sc[d >> 7];
              dot += double(qp[d]) * double(HostE4m3ToF32(row[d]) * sk);
            }
            scores[i] = dot * double(scale);
            mx = std::max(mx, scores[i]);
          }
          double denom = 0.0;
          std::vector<double> acc(head_dim, 0.0);
          for (int i = 0; i < n_keys; ++i) {
            const int p = topk ? (*topk)[t * top_k + i] : i;
            if (p < 0 || p >= valid_kv) continue;
            const double w = std::exp(scores[i] - mx);
            denom += w;
            const std::uint8_t* row = h_kv8.data() + p * kFp8KvRowBytes;
            float sc[4];
            std::memcpy(sc, row + 512, 16);
            for (int d = 0; d < head_dim; ++d) {
              const float sv = sc[2 + (d >> 7)];
              acc[d] += w * double(HostE4m3ToF32(row[256 + d]) * sv);
            }
          }
          for (int d = 0; d < head_dim; ++d) {
            out[(t * n_heads + h) * head_dim + d] =
                static_cast<float>(denom > 0.0 ? acc[d] / denom : 0.0);
          }
        }
      }
      return out;
    };

    MqaSplitScratch split{};
    split.buf = DevAlloc<float>(MqaSplitScratch::Elems());
    for (bool sparse : {false, true}) {
      const int pos0 = sparse ? 2400 : 300;
      const int top_k = sparse ? 2048 : 0;
      for (int n_tok : {1, 4, 16}) {
        std::vector<float> q(static_cast<std::size_t>(n_tok) * n_heads *
                             head_dim);
        for (auto& x : q) x = dist(rng);
        std::vector<std::int32_t> topk;
        std::int32_t* d_topk = nullptr;
        if (sparse) {
          topk.resize(static_cast<std::size_t>(n_tok) * top_k);
          for (int t = 0; t < n_tok; ++t) {
            std::vector<int> perm(pos0 + t + 1);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng);
            std::copy(perm.begin(), perm.begin() + top_k,
                      topk.begin() + t * top_k);
          }
          d_topk = ToDev(topk);
        }
        auto* d_q = ToDev(q);
        auto* d_o = DevAlloc<float>(q.size());
        const auto ref = cpu_mqa_fp8(q, sparse ? &topk : nullptr, pos0, n_tok,
                                     top_k);
        char label[64];

        // Fallback FP32 path.
        assert(LaunchMqaAttentionFp8(d_q, d_kv8, d_topk, d_o, pos0, n_tok,
                                     n_heads, head_dim, top_k, scale, nullptr,
                                     &split, false));
        CHECK_HIP(hipDeviceSynchronize());
        std::snprintf(label, sizeof(label), "FP8 MQA fb %s N=%d",
                      sparse ? "sparse" : "dense", n_tok);
        AssertErr(label, MaxAbsErr(FromDev(d_o, q.size()), ref), 5e-4f);

        // Split-KV (N<=8) or WMMA (N=16) path.
        assert(LaunchMqaAttentionFp8(d_q, d_kv8, d_topk, d_o, pos0, n_tok,
                                     n_heads, head_dim, top_k, scale, nullptr,
                                     &split, true));
        CHECK_HIP(hipDeviceSynchronize());
        std::snprintf(label, sizeof(label), "FP8 MQA %s %s N=%d",
                      n_tok <= 8 ? "SplitKV" : "WMMA",
                      sparse ? "sparse" : "dense", n_tok);
        AssertErr(label, MaxAbsErr(FromDev(d_o, q.size()), ref),
                  n_tok <= 8 ? 5e-4f : 3e-3f);

        CHECK_HIP(hipFree(d_q));
        CHECK_HIP(hipFree(d_o));
        if (d_topk) CHECK_HIP(hipFree(d_topk));
      }
    }
    CHECK_HIP(hipFree(split.buf));
    CHECK_HIP(hipFree(d_k));
    CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_kv8));
  }
}

}  // namespace

int main() {
  int dev_count = 0;
  if (hipGetDeviceCount(&dev_count) != hipSuccess || dev_count == 0) {
    std::printf("SKIP: no HIP device available\n");
    return 77;
  }
  hipblasHandle_t blas = nullptr;
  assert(hipblasCreate(&blas) == HIPBLAS_STATUS_SUCCESS);

  std::mt19937 rng(42);
  std::printf("Running nemochonk_kernels_test on gfx1151...\n");
  TestHyperConnections(rng);
  TestHcWriteReadFused(rng);
  TestBf16Linear(blas, rng);
  TestSmallBatch67Extra(blas, rng);
  TestDenseQuantLinear(blas, rng);
  TestDenseQuantWmmaX16(rng);
  TestGdp(rng);
  TestGdpChunkwiseParity(rng);
  TestIndexerAndMqa(rng);
  TestMqaWmmaAndSplitKV(rng);
  TestFp8KvAndIndexer(rng);
  TestScalarRadixTieBreak();
  TestParallelRadix(rng);
  TestQueryKeyTiles(rng);
  TestMxfp4Moe(rng);

  hipblasDestroy(blas);
  std::printf("PASS: nemochonk_kernels_test\n");
  return 0;
}
