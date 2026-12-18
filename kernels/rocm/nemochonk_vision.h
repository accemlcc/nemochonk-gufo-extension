#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::models::nemochonk::vision_kernels {

// Extracts [n_patches_y * n_patches_x, 3 * patch * patch] F32 from CHW [3, H, W] F32.
// Channel-major order inside each patch matches GGUF v.patch_embd.weight {14, 14, 3, 2048}:
// index = (c * patch + dy) * patch + dx.
bool LaunchPixtralPatchIm2Col(const float* img_chw, float* patches_out, int h,
                              int w, int patch_size, hipStream_t stream);

// Applies Pixtral 2D RoPE in-place to Q and K ([n_patches, n_heads, head_dim=128]).
// First half [0..63]: pos_h with even frequencies (theta^(-4p/128)), adjacent pairs.
// Second half [64..127]: pos_w with odd frequencies (theta^(-(4p+2)/128)), adjacent pairs.
bool LaunchPixtralRope2D(float* q, float* k, int n_patches_y, int n_patches_x,
                         int n_heads, int head_dim, float theta,
                         hipStream_t stream);

// Bidirectional multi-head self-attention for Pixtral ViT (head_dim=128, n_heads=16).
bool LaunchPixtralBidirectionalAttn(const float* q, const float* k,
                                    const float* v, float* out, int n_patches,
                                    int n_heads, int head_dim, float scale,
                                    hipStream_t stream);

// SwiGLU: out[i] = silu(gate[i]) * up[i].
bool LaunchSwiGlu(const float* gate, const float* up, float* out, std::size_t n,
                  hipStream_t stream);

// Exact GELU: out[i] = 0.5 * x * (1 + erf(x / sqrt(2))).
bool LaunchGelu(const float* x, float* out, std::size_t n, hipStream_t stream);

// Unfolds [ny, nx, dim] -> [ny/merge * nx/merge, dim * merge * merge] in
// (c * merge * merge + dy * merge + dx) order matching Pixtral im2col patch_merger.
bool LaunchPixtralSpatialMerge(const float* in, float* out, int ny, int nx,
                               int dim, int merge, hipStream_t stream);

// Inserts img_break [d_text] after every merged row 0 .. py-2:
// in: [py * px, d_text], out: [py * px + (py - 1), d_text].
bool LaunchInsertImgBreak(const float* in, const float* img_break, float* out,
                          int py, int px, int d_text, hipStream_t stream);

}  // namespace gufo::models::nemochonk::vision_kernels
