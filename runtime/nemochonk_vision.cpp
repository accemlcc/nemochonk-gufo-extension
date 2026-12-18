#include "runtime/nemochonk_vision.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sha256.hpp>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "kernels/rocm/nemochonk_kernels.h"
#include "kernels/rocm/nemochonk_vision.h"

namespace gufo::models::nemochonk {
namespace {

struct CubicFilter {
  int idx[4];
  float w[4];
};

// Exact OpenCV cv2.INTER_CUBIC (a = -0.75) filter matching llama.cpp mtmd-image.cpp.
std::vector<CubicFilter> BuildOpenCvCubicFilters(int in_len, int out_len) {
  std::vector<CubicFilter> result(out_len);
  const double scale = static_cast<double>(in_len) / static_cast<double>(out_len);
  constexpr float a = -0.75f;
  for (int i = 0; i < out_len; ++i) {
    const float pos = static_cast<float>((i + 0.5) * scale - 0.5);
    const int base = static_cast<int>(std::floor(pos));
    const float x = pos - static_cast<float>(base);
    const float y = 1.0f - x;
    auto& f = result[i];
    for (int j = 0; j < 4; ++j) {
      f.idx[j] = std::max(0, std::min(base + j - 1, in_len - 1));
    }
    f.w[0] = a * x * y * y;
    f.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    f.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
    f.w[3] = 1.0f - f.w[0] - f.w[1] - f.w[2];
  }
  return result;
}

std::array<float, 3> ReadFloat3(const core::GgufReader& r, std::string_view key,
                                std::array<float, 3> fallback) {
  const auto* mv = r.FindMetadata(key);
  if (mv == nullptr) return fallback;
  if (const auto* dv = std::get_if<std::vector<double>>(&mv->value)) {
    if (dv->size() >= 3) {
      return {static_cast<float>((*dv)[0]), static_cast<float>((*dv)[1]),
              static_cast<float>((*dv)[2])};
    }
  }
  return fallback;
}

struct DenseUp {
  const core::GgufTensorInfo* info{nullptr};
  const void** dst{nullptr};
};

bool QueueVis(const core::GgufReader& r, const std::string& name,
              core::GgmlType expect, std::vector<DenseUp>* list,
              const void** dst, std::string* error) {
  const auto* t = r.FindTensor(name);
  if (t == nullptr) {
    if (error) *error = "nemochonk vision: missing tensor " + name;
    return false;
  }
  if (!t->sized || t->type != expect) {
    if (error) {
      *error = "nemochonk vision: unexpected type for " + name + ": " +
               std::string(core::ToString(t->type));
    }
    return false;
  }
  list->push_back({t, dst});
  return true;
}

}  // namespace

VisionEncoder::~VisionEncoder() {
  if (hipblas_) (void)hipblasDestroy(reinterpret_cast<hipblasHandle_t>(hipblas_));
  if (stream_) (void)hipStreamDestroy(stream_);
  for (void* p : owned_allocs_) {
    if (p) (void)hipFree(p);
  }
}

std::unique_ptr<VisionEncoder> VisionEncoder::Load(
    const std::filesystem::path& mmproj_path, std::uint32_t expected_d_text,
    std::string* error) {
  auto reader = core::GgufReader::OpenFile(mmproj_path, error);
  if (!reader) return nullptr;

  if (reader->GetMetadataString("clip.projector_type").value_or("") !=
      "pixtral") {
    if (error) *error = "nemochonk vision: mmproj projector_type is not pixtral";
    return nullptr;
  }

  std::unique_ptr<VisionEncoder> enc(new VisionEncoder());
  enc->cfg_.image_size =
      reader->GetMetadataUint32("clip.vision.preproc_image_size")
          .value_or(reader->GetMetadataUint32("clip.vision.image_size")
                        .value_or(1540));
  enc->cfg_.patch_size =
      reader->GetMetadataUint32("clip.vision.patch_size").value_or(14);
  enc->cfg_.spatial_merge_size =
      reader->GetMetadataUint32("clip.vision.spatial_merge_size").value_or(2);
  enc->cfg_.d_vit =
      reader->GetMetadataUint32("clip.vision.embedding_length").value_or(2048);
  enc->cfg_.d_ff =
      reader->GetMetadataUint32("clip.vision.feed_forward_length")
          .value_or(6144);
  enc->cfg_.n_blocks =
      reader->GetMetadataUint32("clip.vision.block_count").value_or(30);
  enc->cfg_.n_heads =
      reader->GetMetadataUint32("clip.vision.attention.head_count").value_or(16);
  enc->cfg_.d_text =
      reader->GetMetadataUint32("clip.vision.projection_dim").value_or(3072);
  enc->cfg_.rms_eps =
      reader->GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon")
          .value_or(1e-5f);
  enc->cfg_.rope_theta =
      reader->GetMetadataFloat32("clip.rope.freq_base").value_or(10000.0f);
  enc->cfg_.mean =
      ReadFloat3(*reader, "clip.vision.image_mean", enc->cfg_.mean);
  enc->cfg_.std_dev =
      ReadFloat3(*reader, "clip.vision.image_std", enc->cfg_.std_dev);

  if (enc->cfg_.patch_size == 0 || enc->cfg_.spatial_merge_size == 0 ||
      enc->cfg_.image_size < enc->cfg_.patch_size * enc->cfg_.spatial_merge_size ||
      enc->cfg_.d_vit == 0 || enc->cfg_.d_ff == 0 || enc->cfg_.n_blocks == 0 ||
      enc->cfg_.n_heads == 0 || (enc->cfg_.d_vit % enc->cfg_.n_heads) != 0 ||
      ((enc->cfg_.d_vit / enc->cfg_.n_heads) % 2u) != 0 ||
      enc->cfg_.d_text == 0) {
    if (error) *error = "nemochonk vision: invalid mmproj dimensions";
    return nullptr;
  }
  if (expected_d_text != 0 && enc->cfg_.d_text != expected_d_text) {
    if (error) *error = "nemochonk vision: mmproj projection_dim mismatch";
    return nullptr;
  }

  enc->identity_ = core::GgufIdentityHex(*reader);

  std::vector<DenseUp> uploads;
  auto q_f32 = [&](const std::string& n, const float** dst) {
    return QueueVis(*reader, n, core::GgmlType::kF32, &uploads,
                    reinterpret_cast<const void**>(dst), error);
  };
  auto q_bf16 = [&](const std::string& n, const std::uint16_t** dst) {
    return QueueVis(*reader, n, core::GgmlType::kBF16, &uploads,
                    reinterpret_cast<const void**>(dst), error);
  };

  if (!q_f32("v.patch_embd.weight", &enc->patch_embd_) ||
      !q_f32("v.pre_ln.weight", &enc->pre_ln_) ||
      !q_f32("mm.input_norm.weight", &enc->mm_input_norm_) ||
      !q_f32("mm.patch_merger.weight", &enc->mm_patch_merger_) ||
      !q_bf16("mm.1.weight", &enc->mm_1_) ||
      !q_bf16("mm.2.weight", &enc->mm_2_) ||
      !q_f32("v.token_embd.img_break", &enc->img_break_)) {
    return nullptr;
  }

  enc->blocks_.resize(enc->cfg_.n_blocks);
  for (std::uint32_t i = 0; i < enc->cfg_.n_blocks; ++i) {
    const std::string p = "v.blk." + std::to_string(i) + ".";
    auto& b = enc->blocks_[i];
    if (!q_f32(p + "ln1.weight", &b.ln1) ||
        !q_f32(p + "ln2.weight", &b.ln2) ||
        !q_bf16(p + "attn_q.weight", &b.wq) ||
        !q_bf16(p + "attn_k.weight", &b.wk) ||
        !q_bf16(p + "attn_v.weight", &b.wv) ||
        !q_bf16(p + "attn_out.weight", &b.wo) ||
        !q_bf16(p + "ffn_gate.weight", &b.ffn_gate) ||
        !q_bf16(p + "ffn_up.weight", &b.ffn_up) ||
        !q_bf16(p + "ffn_down.weight", &b.ffn_down)) {
      return nullptr;
    }
  }

  auto uploader =
      gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), error);
  if (!uploader) return nullptr;

  std::size_t total_bytes = 0;
  for (auto& u : uploads) {
    void* dev = nullptr;
    if (gufo::hip::AllocateDeviceOrManaged(&dev, u.info->size_bytes) !=
        hipSuccess) {
      if (error) {
        *error = "nemochonk vision: GPU alloc failed for " +
                 std::string(u.info->name);
      }
      return nullptr;
    }
    enc->owned_allocs_.push_back(dev);
    *u.dst = dev;
    total_bytes += u.info->size_bytes;
    if (!uploader->CopyMapped(u.info->data, u.info->size_bytes, dev, error)) {
      return nullptr;
    }
  }
  if (!uploader->Finish(error)) return nullptr;

  if (hipStreamCreate(&enc->stream_) != hipSuccess) {
    if (error) *error = "nemochonk vision: hipStreamCreate failed";
    return nullptr;
  }
  hipblasHandle_t blas = nullptr;
  if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS) {
    if (error) *error = "nemochonk vision: hipblasCreate failed";
    return nullptr;
  }
  enc->hipblas_ = blas;
  enc->resident_bytes_ = total_bytes;
  return enc;
}

PreprocessedImage VisionEncoder::Preprocess(
    std::span<const std::uint8_t> encoded_bytes, bool low_detail) const {
  const core::Image decoded = core::DecodeImage(encoded_bytes);
  const int src_w = static_cast<int>(decoded.width);
  const int src_h = static_cast<int>(decoded.height);
  if (src_w <= 0 || src_h <= 0) {
    throw std::invalid_argument("nemochonk vision: empty image");
  }

  const int max_edge =
      low_detail ? std::min<int>(560, static_cast<int>(cfg_.image_size))
                 : static_cast<int>(cfg_.image_size);
  const int align = static_cast<int>(cfg_.patch_size * cfg_.spatial_merge_size);

  int dst_w = src_w;
  int dst_h = src_h;
  const double ratio =
      static_cast<double>(std::max(src_w, src_h)) / static_cast<double>(max_edge);
  if (ratio > 1.0) {
    dst_w = std::max(1, static_cast<int>(std::nearbyint(src_w / ratio)));
    dst_h = std::max(1, static_cast<int>(std::nearbyint(src_h / ratio)));
  }
  // Align up to patch_size * spatial_merge_size (28), capped at max_edge.
  dst_w = std::min(max_edge, ((dst_w + align - 1) / align) * align);
  dst_h = std::min(max_edge, ((dst_h + align - 1) / align) * align);
  dst_w = std::max(align, dst_w);
  dst_h = std::max(align, dst_h);

  PreprocessedImage out;
  out.width = dst_w;
  out.height = dst_h;
  out.merged_x = (dst_w / static_cast<int>(cfg_.patch_size)) /
                 static_cast<int>(cfg_.spatial_merge_size);
  out.merged_y = (dst_h / static_cast<int>(cfg_.patch_size)) /
                 static_cast<int>(cfg_.spatial_merge_size);
  out.token_count = static_cast<std::size_t>(out.merged_x) * out.merged_y +
                    static_cast<std::size_t>(out.merged_y - 1);
  out.chw.resize(static_cast<std::size_t>(3) * dst_h * dst_w);

  const auto* px = decoded.pixels.data();
  const std::size_t plane = static_cast<std::size_t>(dst_h) * dst_w;

  if (src_w == dst_w && src_h == dst_h) {
    for (std::size_t idx = 0; idx < plane; ++idx) {
      const std::uint8_t* p = px + idx * 3u;
      for (int c = 0; c < 3; ++c) {
        out.chw[c * plane + idx] =
            (static_cast<float>(p[c]) / 255.0f - cfg_.mean[c]) / cfg_.std_dev[c];
      }
    }
  } else {
    const auto cols = BuildOpenCvCubicFilters(src_w, dst_w);
    const auto rows = BuildOpenCvCubicFilters(src_h, dst_h);
    for (int y = 0; y < dst_h; ++y) {
      const auto& rf = rows[y];
      for (int x = 0; x < dst_w; ++x) {
        const auto& cf = cols[x];
        float rgb[3] = {0.0f, 0.0f, 0.0f};
        for (int j = 0; j < 4; ++j) {
          const std::uint8_t* row_p =
              px + static_cast<std::size_t>(rf.idx[j]) * src_w * 3u;
          for (int i = 0; i < 4; ++i) {
            const float w = cf.w[i] * rf.w[j];
            const std::uint8_t* p =
                row_p + static_cast<std::size_t>(cf.idx[i]) * 3u;
            rgb[0] += p[0] * w;
            rgb[1] += p[1] * w;
            rgb[2] += p[2] * w;
          }
        }
        const std::size_t idx = static_cast<std::size_t>(y) * dst_w + x;
        for (int c = 0; c < 3; ++c) {
          out.chw[c * plane + idx] =
              (rgb[c] / 255.0f - cfg_.mean[c]) / cfg_.std_dev[c];
        }
      }
    }
  }

  crypto::Sha256Hasher hash;
  const std::uint8_t detail_tag = low_detail ? 1u : 0u;
  hash.Update(std::span<const std::uint8_t>(&detail_tag, 1));
  hash.Update(encoded_bytes);
  out.digest = hash.Finish();
  return out;
}

std::shared_ptr<const DeviceVisionRows> VisionEncoder::Encode(
    const PreprocessedImage& img, std::string* error) {
  const int patch = static_cast<int>(cfg_.patch_size);
  const int merge = static_cast<int>(cfg_.spatial_merge_size);
  const int ny = img.height / patch;
  const int nx = img.width / patch;
  const int n_patches = ny * nx;
  const int D = static_cast<int>(cfg_.d_vit);
  const int FF = static_cast<int>(cfg_.d_ff);
  const int Dtext = static_cast<int>(cfg_.d_text);
  const int head_dim = D / static_cast<int>(cfg_.n_heads);
  const int n_merged = img.merged_x * img.merged_y;

  std::vector<void*> temps;
  auto cleanup = [&]() {
    for (void* p : temps) {
      if (p) (void)hipFree(p);
    }
  };
  auto alloc_tmp = [&]<typename T>(T** dst, std::size_t n) -> bool {
    void* p = nullptr;
    if (gufo::hip::AllocateDevice(&p, n * sizeof(T)) != hipSuccess) {
      if (error) *error = "nemochonk vision: scratch allocation failed";
      return false;
    }
    temps.push_back(p);
    *dst = static_cast<T*>(p);
    return true;
  };

  float *d_chw = nullptr, *d_patches = nullptr, *d_x = nullptr, *d_norm = nullptr;
  float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_attn = nullptr, *d_upd = nullptr;
  float *d_gate = nullptr, *d_up = nullptr;
  float *d_merged = nullptr, *d_proj0 = nullptr, *d_proj1 = nullptr, *d_proj2 = nullptr;
  std::uint16_t* d_bf16 = nullptr;

  const std::size_t p_dim = static_cast<std::size_t>(3) * patch * patch;
  if (!alloc_tmp(&d_chw, img.chw.size()) ||
      !alloc_tmp(&d_patches, static_cast<std::size_t>(n_patches) * p_dim) ||
      !alloc_tmp(&d_x, static_cast<std::size_t>(n_patches) * D) ||
      !alloc_tmp(&d_norm, static_cast<std::size_t>(n_patches) * D) ||
      !alloc_tmp(&d_q, static_cast<std::size_t>(n_patches) * D) ||
      !alloc_tmp(&d_k, static_cast<std::size_t>(n_patches) * D) ||
      !alloc_tmp(&d_v, static_cast<std::size_t>(n_patches) * D) ||
      !alloc_tmp(&d_attn, static_cast<std::size_t>(n_patches) * D) ||
      !alloc_tmp(&d_upd, static_cast<std::size_t>(n_patches) * D) ||
      !alloc_tmp(&d_gate, static_cast<std::size_t>(n_patches) * FF) ||
      !alloc_tmp(&d_up, static_cast<std::size_t>(n_patches) * FF) ||
      !alloc_tmp(&d_merged,
                 static_cast<std::size_t>(n_merged) * D * merge * merge) ||
      !alloc_tmp(&d_proj0, static_cast<std::size_t>(n_merged) * D) ||
      !alloc_tmp(&d_proj1, static_cast<std::size_t>(n_merged) * Dtext) ||
      !alloc_tmp(&d_proj2, static_cast<std::size_t>(n_merged) * Dtext) ||
      !alloc_tmp(&d_bf16,
                 static_cast<std::size_t>(n_patches) *
                     std::max(D, std::max(FF, Dtext)))) {
    cleanup();
    return nullptr;
  }

  auto result = std::make_shared<DeviceVisionRows>();
  result->rows = img.token_count;
  result->width = cfg_.d_text;
  void* out_raw = nullptr;
  if (gufo::hip::AllocateDevice(&out_raw,
                                result->rows * result->width * sizeof(float)) !=
      hipSuccess) {
    cleanup();
    if (error) *error = "nemochonk vision: output allocation failed";
    return nullptr;
  }
  result->d_ptr = static_cast<float*>(out_raw);

  // 1. Upload CHW image -> patch im2col -> patch_embd linear -> pre_ln RMSNorm
  if (hipMemcpyAsync(d_chw, img.chw.data(), img.chw.size() * sizeof(float),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      !vision_kernels::LaunchPixtralPatchIm2Col(d_chw, d_patches, img.height,
                                                img.width, patch, stream_) ||
      !kernels::LaunchF32Linear(hipblas_, patch_embd_, d_patches, d_x, n_patches,
                                static_cast<int>(p_dim), D, false, stream_) ||
      !kernels::LaunchRmsNorm(d_x, pre_ln_, d_x, n_patches, D, cfg_.rms_eps,
                              stream_)) {
    cleanup();
    if (error) *error = "nemochonk vision: patch embedding failed";
    return nullptr;
  }

  // 2. 30 Pixtral ViT transformer blocks
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
  for (std::uint32_t bi = 0; bi < cfg_.n_blocks; ++bi) {
    const auto& b = blocks_[bi];
    if (!kernels::LaunchRmsNorm(d_x, b.ln1, d_norm, n_patches, D, cfg_.rms_eps,
                                stream_) ||
        !kernels::LaunchBf16Linear(hipblas_, b.wq, d_norm, d_q, d_bf16,
                                   n_patches, D, D, false, stream_) ||
        !kernels::LaunchBf16Linear(hipblas_, b.wk, d_norm, d_k, d_bf16,
                                   n_patches, D, D, false, stream_) ||
        !kernels::LaunchBf16Linear(hipblas_, b.wv, d_norm, d_v, d_bf16,
                                   n_patches, D, D, false, stream_) ||
        !vision_kernels::LaunchPixtralRope2D(d_q, d_k, ny, nx,
                                             static_cast<int>(cfg_.n_heads),
                                             head_dim, cfg_.rope_theta,
                                             stream_) ||
        !vision_kernels::LaunchPixtralBidirectionalAttn(
            d_q, d_k, d_v, d_attn, n_patches, static_cast<int>(cfg_.n_heads),
            head_dim, attn_scale, stream_) ||
        !kernels::LaunchBf16Linear(hipblas_, b.wo, d_attn, d_upd, d_bf16,
                                   n_patches, D, D, false, stream_) ||
        !kernels::LaunchAddF32(d_x, d_upd, d_x,
                               static_cast<std::size_t>(n_patches) * D,
                               stream_) ||
        !kernels::LaunchRmsNorm(d_x, b.ln2, d_norm, n_patches, D, cfg_.rms_eps,
                                stream_) ||
        !kernels::LaunchBf16Linear(hipblas_, b.ffn_gate, d_norm, d_gate, d_bf16,
                                   n_patches, D, FF, false, stream_) ||
        !kernels::LaunchBf16Linear(hipblas_, b.ffn_up, d_norm, d_up, d_bf16,
                                   n_patches, D, FF, false, stream_) ||
        !vision_kernels::LaunchSwiGlu(d_gate, d_up, d_gate,
                                      static_cast<std::size_t>(n_patches) * FF,
                                      stream_) ||
        !kernels::LaunchBf16Linear(hipblas_, b.ffn_down, d_gate, d_upd, d_bf16,
                                   n_patches, FF, D, false, stream_) ||
        !kernels::LaunchAddF32(d_x, d_upd, d_x,
                               static_cast<std::size_t>(n_patches) * D,
                               stream_)) {
      cleanup();
      if (error) {
        *error = "nemochonk vision: ViT block " + std::to_string(bi) + " failed";
      }
      return nullptr;
    }
  }

  // 3. Patch Merger + GELU Projector + [IMG_BREAK] insertion
  if (!kernels::LaunchRmsNorm(d_x, mm_input_norm_, d_norm, n_patches, D,
                              cfg_.rms_eps, stream_) ||
      !vision_kernels::LaunchPixtralSpatialMerge(d_norm, d_merged, ny, nx, D,
                                                 merge, stream_) ||
      !kernels::LaunchF32Linear(hipblas_, mm_patch_merger_, d_merged, d_proj0,
                                n_merged, D * merge * merge, D, false,
                                stream_) ||
      !kernels::LaunchBf16Linear(hipblas_, mm_1_, d_proj0, d_proj1, d_bf16,
                                 n_merged, D, Dtext, false, stream_) ||
      !vision_kernels::LaunchGelu(d_proj1, d_proj1,
                                  static_cast<std::size_t>(n_merged) * Dtext,
                                  stream_) ||
      !kernels::LaunchBf16Linear(hipblas_, mm_2_, d_proj1, d_proj2, d_bf16,
                                 n_merged, Dtext, Dtext, false, stream_) ||
      !vision_kernels::LaunchInsertImgBreak(d_proj2, img_break_, result->d_ptr,
                                            img.merged_y, img.merged_x, Dtext,
                                            stream_) ||
      hipStreamSynchronize(stream_) != hipSuccess) {
    cleanup();
    if (error) *error = "nemochonk vision: projector/img_break failed";
    return nullptr;
  }

  cleanup();
  return result;
}

}  // namespace gufo::models::nemochonk
