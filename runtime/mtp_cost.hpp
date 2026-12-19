#pragma once

#include <cmath>
#include <cstdint>

namespace gufo::models::nemochonk {

enum class DenseQuantMode : std::uint8_t {
  kBf16 = 0,  // Original BF16 dense projections (~8.45 GB/tok)
  kQ8 = 1,    // On-the-fly Q8_0 SoA on all BF16 projections + lm_head (~4.49 GB/tok)
  kQ4 = 2,    // On-the-fly Q4_0 SoA on GDP/Dense/Shared + Q8_0 on MQA/Latent/lm_head (~2.65 GB/tok)
};

struct MtpCostParams {
  float row_cost;
  float step_cost;
  float gamma;
};

struct MtpCostState {
  float e{1.0f};
  float p{1.0f};
  float c{1.0f};
};

inline MtpCostParams DefaultMtpCostParams(DenseQuantMode mode) noexcept {
  switch (mode) {
    case DenseQuantMode::kQ4:
      return {0.180f, 0.067f, 1.3f};
    case DenseQuantMode::kQ8:
      return {0.135f, 0.048f, 1.3f};
    case DenseQuantMode::kBf16:
      return {0.088f, 0.032f, 1.3f};
  }
  return {0.180f, 0.067f, 1.3f};
}

inline bool MtpCostKeep(const MtpCostParams& cfg, float conf,
                        MtpCostState* st) noexcept {
  st->c += cfg.step_cost;
  if (!(std::isfinite(conf) && conf >= 0.0f && conf <= 1.0f)) {
    return false;
  }
  const float p_next = st->p * std::pow(conf, cfg.gamma);
  if (!((st->e + p_next) * st->c > st->e * (st->c + cfg.row_cost))) {
    return false;
  }
  st->e += p_next;
  st->p = p_next;
  st->c += cfg.row_cost;
  return true;
}

inline bool MtpCostMore(const MtpCostParams& cfg, float conf,
                        const MtpCostState& st) noexcept {
  if (!(std::isfinite(conf) && conf >= 0.0f && conf <= 1.0f)) {
    return false;
  }
  const float p_next = st.p * std::pow(conf, cfg.gamma);
  return (st.e + p_next) * st.c > st.e * (st.c + cfg.row_cost + cfg.step_cost);
}

}  // namespace gufo::models::nemochonk
