#pragma once

#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/image.hpp>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace gufo::models::nemochonk {

struct VisionConfig {
  std::uint32_t image_size{1540};
  std::uint32_t patch_size{14};
  std::uint32_t spatial_merge_size{2};
  std::uint32_t d_vit{2048};
  std::uint32_t d_ff{6144};
  std::uint32_t n_blocks{30};
  std::uint32_t n_heads{16};
  std::uint32_t d_text{3072};
  float rms_eps{1e-5f};
  float rope_theta{10000.0f};
  std::array<float, 3> mean{0.48145467f, 0.45782751f, 0.40821072f};
  std::array<float, 3> std_dev{0.26862955f, 0.26130259f, 0.27577710f};
};

struct PreprocessedImage {
  int width{0};
  int height{0};
  int merged_x{0};
  int merged_y{0};
  std::size_t token_count{0};
  std::vector<float> chw;  // [3, height, width] normalized F32
  std::array<std::uint8_t, 32> digest{};
};

struct DeviceVisionRows {
  float* d_ptr{nullptr};
  std::size_t rows{0};
  std::size_t width{0};
  ~DeviceVisionRows() {
    if (d_ptr) (void)hipFree(d_ptr);
  }
  DeviceVisionRows() = default;
  DeviceVisionRows(const DeviceVisionRows&) = delete;
  DeviceVisionRows& operator=(const DeviceVisionRows&) = delete;
};

class VisionEncoder {
public:
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  [[nodiscard]] static std::unique_ptr<VisionEncoder> Load(
      const std::filesystem::path& mmproj_path, std::uint32_t expected_d_text,
      std::string* error);

  [[nodiscard]] const VisionConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] std::size_t resident_bytes() const noexcept {
    return resident_bytes_;
  }
  [[nodiscard]] const std::string& identity() const noexcept {
    return identity_;
  }

  /// Decodes PNG/JPEG/WebP, applies OpenCV bicubic longest-edge resize (1540,
  /// round-half-even, aligned to patch_size * spatial_merge_size = 28), and normalizes.
  [[nodiscard]] PreprocessedImage Preprocess(
      std::span<const std::uint8_t> encoded_bytes, bool low_detail = false) const;

  /// Encodes a preprocessed image on GPU -> [token_count, d_text] F32 device rows.
  [[nodiscard]] std::shared_ptr<const DeviceVisionRows> Encode(
      const PreprocessedImage& img, std::string* error);

private:
  struct VitBlock {
    const float* ln1{nullptr};
    const float* ln2{nullptr};
    const std::uint16_t* wq{nullptr};
    const std::uint16_t* wk{nullptr};
    const std::uint16_t* wv{nullptr};
    const std::uint16_t* wo{nullptr};
    const std::uint16_t* ffn_gate{nullptr};
    const std::uint16_t* ffn_up{nullptr};
    const std::uint16_t* ffn_down{nullptr};
  };

  VisionEncoder() = default;

  VisionConfig cfg_;
  std::string identity_;
  std::size_t resident_bytes_{0};
  std::vector<void*> owned_allocs_;
  hipStream_t stream_{nullptr};
  void* hipblas_{nullptr};

  const float* patch_embd_{nullptr};
  const float* pre_ln_{nullptr};
  std::vector<VitBlock> blocks_;
  const float* mm_input_norm_{nullptr};
  const float* mm_patch_merger_{nullptr};
  const std::uint16_t* mm_1_{nullptr};
  const std::uint16_t* mm_2_{nullptr};
  const float* img_break_{nullptr};
};

}  // namespace gufo::models::nemochonk
