#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "kernels/rocm/nemochonk_vision.h"

namespace {

using namespace gufo::models::nemochonk::vision_kernels;

int g_failures = 0;

void Check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

float MaxAbsErr(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    m = std::max(m, std::fabs(a[i] - b[i]));
  }
  return m;
}

void TestPatchIm2Col(hipStream_t s) {
  constexpr int H = 28, W = 42, P = 14;
  constexpr int ny = H / P, nx = W / P, np = ny * nx, pdim = 3 * P * P;
  std::mt19937 rng(101);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> img(3 * H * W);
  for (float& v : img) v = dist(rng);

  std::vector<float> ref(np * pdim, 0.0f);
  for (int py = 0; py < ny; ++py) {
    for (int px = 0; px < nx; ++px) {
      int p = py * nx + px;
      for (int c = 0; c < 3; ++c) {
        for (int dy = 0; dy < P; ++dy) {
          for (int dx = 0; dx < P; ++dx) {
            ref[p * pdim + (c * P + dy) * P + dx] =
                img[(c * H + py * P + dy) * W + (px * P + dx)];
          }
        }
      }
    }
  }

  float *d_img = nullptr, *d_out = nullptr;
  (void)hipMalloc(&d_img, img.size() * sizeof(float));
  (void)hipMalloc(&d_out, ref.size() * sizeof(float));
  (void)hipMemcpy(d_img, img.data(), img.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  Check(LaunchPixtralPatchIm2Col(d_img, d_out, H, W, P, s), "im2col launch");
  std::vector<float> got(ref.size());
  (void)hipStreamSynchronize(s);
  (void)hipMemcpy(got.data(), d_out, got.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipFree(d_img);
  (void)hipFree(d_out);

  const float err = MaxAbsErr(got, ref);
  std::printf("  PixtralPatchIm2Col max_err = %.3e\n", err);
  Check(err == 0.0f, "im2col exact match");
}

void TestRope2D(hipStream_t s) {
  constexpr int ny = 4, nx = 5, np = ny * nx, nh = 4, hd = 128;
  constexpr float theta = 10000.0f;
  std::mt19937 rng(202);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> q(np * nh * hd), k(np * nh * hd);
  for (float& v : q) v = dist(rng);
  for (float& v : k) v = dist(rng);

  auto ref_q = q;
  auto ref_k = k;
  for (int py = 0; py < ny; ++py) {
    for (int px = 0; px < nx; ++px) {
      int p = py * nx + px;
      for (int h = 0; h < nh; ++h) {
        std::size_t base = (static_cast<std::size_t>(p) * nh + h) * hd;
        for (int pair = 0; pair < hd / 2; ++pair) {
          double angle = 0.0;
          if (pair < hd / 4) {
            angle = py * std::pow(double(theta), -4.0 * pair / hd);
          } else {
            int p2 = pair - hd / 4;
            angle = px * std::pow(double(theta), -(4.0 * p2 + 2.0) / hd);
          }
          double cs = std::cos(angle);
          double sn = std::sin(angle);
          double q0 = ref_q[base + 2 * pair], q1 = ref_q[base + 2 * pair + 1];
          ref_q[base + 2 * pair] = static_cast<float>(q0 * cs - q1 * sn);
          ref_q[base + 2 * pair + 1] = static_cast<float>(q0 * sn + q1 * cs);
          double k0 = ref_k[base + 2 * pair], k1 = ref_k[base + 2 * pair + 1];
          ref_k[base + 2 * pair] = static_cast<float>(k0 * cs - k1 * sn);
          ref_k[base + 2 * pair + 1] = static_cast<float>(k0 * sn + k1 * cs);
        }
      }
    }
  }

  float *d_q = nullptr, *d_k = nullptr;
  (void)hipMalloc(&d_q, q.size() * sizeof(float));
  (void)hipMalloc(&d_k, k.size() * sizeof(float));
  (void)hipMemcpy(d_q, q.data(), q.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(d_k, k.data(), k.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  Check(LaunchPixtralRope2D(d_q, d_k, ny, nx, nh, hd, theta, s),
        "rope2d launch");
  (void)hipStreamSynchronize(s);
  (void)hipMemcpy(q.data(), d_q, q.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(k.data(), d_k, k.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipFree(d_q);
  (void)hipFree(d_k);

  const float err = std::max(MaxAbsErr(q, ref_q), MaxAbsErr(k, ref_k));
  std::printf("  PixtralRope2D      max_err = %.3e\n", err);
  Check(err < 1e-5f, "rope2d parity");
}

void TestBidirectionalAttn(hipStream_t s) {
  constexpr int np = 37, nh = 4, hd = 128;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  std::mt19937 rng(303);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<float> q(np * nh * hd), k(np * nh * hd), v(np * nh * hd);
  for (float& x : q) x = dist(rng);
  for (float& x : k) x = dist(rng);
  for (float& x : v) x = dist(rng);

  std::vector<float> ref(np * nh * hd, 0.0f);
  for (int h = 0; h < nh; ++h) {
    for (int t = 0; t < np; ++t) {
      std::vector<double> scores(np, 0.0);
      double m = -1e300;
      for (int j = 0; j < np; ++j) {
        double dot = 0.0;
        for (int d = 0; d < hd; ++d) {
          dot += double(q[(t * nh + h) * hd + d]) *
                 double(k[(j * nh + h) * hd + d]);
        }
        scores[j] = dot * scale;
        m = std::max(m, scores[j]);
      }
      double l = 0.0;
      for (int j = 0; j < np; ++j) {
        scores[j] = std::exp(scores[j] - m);
        l += scores[j];
      }
      for (int d = 0; d < hd; ++d) {
        double acc = 0.0;
        for (int j = 0; j < np; ++j) {
          acc += scores[j] * double(v[(j * nh + h) * hd + d]);
        }
        ref[(t * nh + h) * hd + d] = static_cast<float>(acc / l);
      }
    }
  }

  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr;
  const std::size_t bytes = q.size() * sizeof(float);
  (void)hipMalloc(&d_q, bytes);
  (void)hipMalloc(&d_k, bytes);
  (void)hipMalloc(&d_v, bytes);
  (void)hipMalloc(&d_o, bytes);
  (void)hipMemcpy(d_q, q.data(), bytes, hipMemcpyHostToDevice);
  (void)hipMemcpy(d_k, k.data(), bytes, hipMemcpyHostToDevice);
  (void)hipMemcpy(d_v, v.data(), bytes, hipMemcpyHostToDevice);
  Check(LaunchPixtralBidirectionalAttn(d_q, d_k, d_v, d_o, np, nh, hd, scale, s),
        "bidir attn launch");
  std::vector<float> got(q.size());
  (void)hipStreamSynchronize(s);
  (void)hipMemcpy(got.data(), d_o, bytes, hipMemcpyDeviceToHost);
  (void)hipFree(d_q);
  (void)hipFree(d_k);
  (void)hipFree(d_v);
  (void)hipFree(d_o);

  const float err = MaxAbsErr(got, ref);
  std::printf("  PixtralBidirAttn   max_err = %.3e\n", err);
  Check(err < 1e-5f, "bidir attn parity");
}

void TestSpatialMergeAndImgBreak(hipStream_t s) {
  constexpr int ny = 4, nx = 6, dim = 16, merge = 2;
  constexpr int py = ny / merge, px = nx / merge;
  std::mt19937 rng(404);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<float> in(ny * nx * dim);
  for (float& x : in) x = dist(rng);

  std::vector<float> ref_m(py * px * dim * merge * merge);
  for (int my = 0; my < py; ++my) {
    for (int mx = 0; mx < px; ++mx) {
      int m = my * px + mx;
      for (int c = 0; c < dim; ++c) {
        for (int dy = 0; dy < merge; ++dy) {
          for (int dx = 0; dx < merge; ++dx) {
            ref_m[m * dim * 4 + c * 4 + dy * 2 + dx] =
                in[((my * merge + dy) * nx + (mx * merge + dx)) * dim + c];
          }
        }
      }
    }
  }

  float *d_in = nullptr, *d_m = nullptr;
  (void)hipMalloc(&d_in, in.size() * sizeof(float));
  (void)hipMalloc(&d_m, ref_m.size() * sizeof(float));
  (void)hipMemcpy(d_in, in.data(), in.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  Check(LaunchPixtralSpatialMerge(d_in, d_m, ny, nx, dim, merge, s),
        "spatial merge launch");
  std::vector<float> got_m(ref_m.size());
  (void)hipStreamSynchronize(s);
  (void)hipMemcpy(got_m.data(), d_m, got_m.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipFree(d_in);
  (void)hipFree(d_m);

  const float err_m = MaxAbsErr(got_m, ref_m);
  std::printf("  PixtralSpatialMerge max_err = %.3e\n", err_m);
  Check(err_m == 0.0f, "spatial merge exact");

  // InsertImgBreak: py=3, px=4 -> 3*4 + 2 = 14 rows
  constexpr int by = 3, bx = 4, d_text = 32;
  constexpr int out_rows = by * bx + (by - 1);
  std::vector<float> proj(by * bx * d_text);
  std::vector<float> brk(d_text);
  for (float& x : proj) x = dist(rng);
  for (float& x : brk) x = dist(rng);

  std::vector<float> ref_b(out_rows * d_text);
  int dst_r = 0;
  for (int r = 0; r < by; ++r) {
    for (int c = 0; c < bx; ++c) {
      std::copy_n(&proj[(r * bx + c) * d_text], d_text,
                  &ref_b[dst_r * d_text]);
      ++dst_r;
    }
    if (r + 1 < by) {
      std::copy_n(brk.data(), d_text, &ref_b[dst_r * d_text]);
      ++dst_r;
    }
  }
  Check(dst_r == out_rows, "img_break row count");

  float *d_p = nullptr, *d_brk = nullptr, *d_out = nullptr;
  (void)hipMalloc(&d_p, proj.size() * sizeof(float));
  (void)hipMalloc(&d_brk, brk.size() * sizeof(float));
  (void)hipMalloc(&d_out, ref_b.size() * sizeof(float));
  (void)hipMemcpy(d_p, proj.data(), proj.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(d_brk, brk.data(), brk.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  Check(LaunchInsertImgBreak(d_p, d_brk, d_out, by, bx, d_text, s),
        "img_break launch");
  std::vector<float> got_b(ref_b.size());
  (void)hipStreamSynchronize(s);
  (void)hipMemcpy(got_b.data(), d_out, got_b.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipFree(d_p);
  (void)hipFree(d_brk);
  (void)hipFree(d_out);

  const float err_b = MaxAbsErr(got_b, ref_b);
  std::printf("  InsertImgBreak     max_err = %.3e\n", err_b);
  Check(err_b == 0.0f, "img_break exact");
}

void TestActivations(hipStream_t s) {
  constexpr std::size_t N = 4096;
  std::mt19937 rng(505);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
  std::vector<float> a(N), b(N), ref_swi(N), ref_gelu(N);
  for (std::size_t i = 0; i < N; ++i) {
    a[i] = dist(rng);
    b[i] = dist(rng);
    ref_swi[i] = static_cast<float>((double(a[i]) / (1.0 + std::exp(-double(a[i])))) *
                                    double(b[i]));
    ref_gelu[i] = static_cast<float>(
        0.5 * double(a[i]) * (1.0 + std::erf(double(a[i]) / std::sqrt(2.0))));
  }
  float *d_a = nullptr, *d_b = nullptr, *d_o = nullptr;
  (void)hipMalloc(&d_a, N * sizeof(float));
  (void)hipMalloc(&d_b, N * sizeof(float));
  (void)hipMalloc(&d_o, N * sizeof(float));
  (void)hipMemcpy(d_a, a.data(), N * sizeof(float), hipMemcpyHostToDevice);
  (void)hipMemcpy(d_b, b.data(), N * sizeof(float), hipMemcpyHostToDevice);

  Check(LaunchSwiGlu(d_a, d_b, d_o, N, s), "swiglu launch");
  std::vector<float> got(N);
  (void)hipStreamSynchronize(s);
  (void)hipMemcpy(got.data(), d_o, N * sizeof(float), hipMemcpyDeviceToHost);
  const float err_swi = MaxAbsErr(got, ref_swi);
  std::printf("  SwiGlu             max_err = %.3e\n", err_swi);
  Check(err_swi < 1e-5f, "swiglu parity");

  Check(LaunchGelu(d_a, d_o, N, s), "gelu launch");
  (void)hipStreamSynchronize(s);
  (void)hipMemcpy(got.data(), d_o, N * sizeof(float), hipMemcpyDeviceToHost);
  const float err_gelu = MaxAbsErr(got, ref_gelu);
  std::printf("  Gelu               max_err = %.3e\n", err_gelu);
  Check(err_gelu < 1e-5f, "gelu parity");

  (void)hipFree(d_a);
  (void)hipFree(d_b);
  (void)hipFree(d_o);
}

}  // namespace

int main() {
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count <= 0) {
    std::fprintf(stderr, "No HIP device; skipping vision kernel test\n");
    return 77;
  }
  hipStream_t s = nullptr;
  if (hipStreamCreate(&s) != hipSuccess) return 1;
  std::printf("Running nemochonk Pixtral vision kernel tests...\n");
  TestPatchIm2Col(s);
  TestRope2D(s);
  TestBidirectionalAttn(s);
  TestSpatialMergeAndImgBreak(s);
  TestActivations(s);
  (void)hipStreamDestroy(s);
  if (g_failures == 0) {
    std::printf("ALL VISION KERNEL TESTS PASSED!\n");
    return 0;
  }
  std::fprintf(stderr, "%d vision kernel test failures\n", g_failures);
  return 1;
}
