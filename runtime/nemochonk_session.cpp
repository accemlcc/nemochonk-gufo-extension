#include "runtime/mtp_cost.hpp"
#include "runtime/nemochonk_runtime.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace gufo::models::nemochonk {

std::unique_ptr<Session> Session::Create(const Model& model,
                                         std::shared_ptr<ForwardEngine> engine,
                                         std::uint32_t max_ctx, bool enable_mtp,
                                         std::string* error,
                                         KvCacheMode kv_mode) {
  auto st = SessionState::Create(model, max_ctx, error, kv_mode, enable_mtp);
  if (!st) return nullptr;
  return std::unique_ptr<Session>(
      new Session(model, std::move(engine), std::move(st), enable_mtp));
}

bool Session::Reset(std::string* error) {
  const bool reset_ok = state_->Reset(engine_->stream());
  const bool sync_ok = (hipStreamSynchronize(engine_->stream()) == hipSuccess);
  if (!reset_ok || !sync_ok) {
    if (error) *error = "nemochonk: Session::Reset HIP failure";
    return false;
  }
  history_.clear();
  last_logits_.clear();
  verify_tokens_.clear();
  verify_logits_.clear();
  verify_start_pos_ = 0;
  return true;
}

std::int32_t* Session::BeginRestore(std::uint32_t n_tokens) {
  history_.assign(n_tokens, 0);
  last_logits_.resize(model_.config().vocab_size, 0.0f);
  verify_tokens_.clear();
  verify_logits_.clear();
  return history_.data();
}

void Session::CommitRestore(std::uint32_t pos, std::uint32_t mtp_pos) {
  state_->pos = pos;
  state_->mtp_pos = mtp_pos;
  history_.resize(pos);
}

bool Session::Prompt(std::span<const std::int32_t> tokens, std::string* error) {
  if (tokens.empty()) return true;
  const std::uint32_t start = state_->pos;
  const std::uint32_t count = static_cast<std::uint32_t>(tokens.size());
  NotifyWrite(false, start, start + count);
  if (enable_mtp_) {
    const std::uint32_t mtp_first = (start > 0) ? (start - 1) : 0;
    const std::uint32_t mtp_end =
        (start + count > 0) ? (start + count - 1) : 0;
    if (mtp_first < mtp_end) NotifyWrite(true, mtp_first, mtp_end);
  }

  const auto& cfg = model_.config();
  const std::size_t D = cfg.d_model;

  // Process in chunks of kPrefillMax so MTP KV cache stays synced with trunk hidden states.
  for (std::size_t off = 0; off < tokens.size(); off += kPrefillMax) {
    const std::size_t chunk = std::min(kPrefillMax, tokens.size() - off);
    const bool is_last = (off + chunk == tokens.size());
    const std::uint32_t chunk_pos0 = state_->pos;

    float* h_buf = engine_->d_prefill_hidden_buf();
    const bool have_prev_h = (chunk_pos0 > 0);
    if (enable_mtp_ && have_prev_h) {
      // Save prev_last_hidden into slot 0 of h_buf before ForwardTrunk overwrites state_->last_hidden!
      if (hipMemcpyAsync(h_buf, state_->last_hidden, D * sizeof(float),
                         hipMemcpyDeviceToDevice,
                         engine_->stream()) != hipSuccess) {
        if (error) *error = "nemochonk: failed to save prev_h for MTP";
        return false;
      }
    }

    float* trunk_h_dst = enable_mtp_ ? (have_prev_h ? (h_buf + D) : h_buf) : nullptr;
    if (!engine_->ForwardTrunk(
            state_.get(), tokens.subspan(off, chunk), false,
            is_last ? &last_logits_ : nullptr, trunk_h_dst, error, false,
            images_.get())) {
      return false;
    }

    if (enable_mtp_) {
      // Feed MTP (blk.40):
      //   If chunk_pos0 == 0: pair tokens[1 .. chunk-1] with h[0 .. chunk-2] (chunk - 1 tokens)
      //   If chunk_pos0 > 0:  pair tokens[0 .. chunk-1] with [prev_h, h[0 .. chunk-2]] (chunk tokens)
      const std::size_t mtp_n = have_prev_h ? chunk : (chunk > 0 ? chunk - 1 : 0);
      if (mtp_n > 0) {
        const auto mtp_toks =
            have_prev_h ? tokens.subspan(off, chunk)
                        : tokens.subspan(off + 1, chunk - 1);
        if (!engine_->ForwardMtp(state_.get(), mtp_toks, h_buf, false, nullptr,
                                 nullptr, error, images_.get())) {
          return false;
        }
      }
    }
  }

  history_.insert(history_.end(), tokens.begin(), tokens.end());
  return true;
}

bool Session::Step(std::int32_t token, std::string* error) {
  const std::uint32_t start = state_->pos;
  NotifyWrite(false, start, start + 1);

  if (enable_mtp_ && start > 0) {
    NotifyWrite(true, start - 1, start);
    // Advance MTP at mtp_pos == start - 1 with (token, prev_last_hidden)
    std::int32_t one[1] = {token};
    if (!engine_->ForwardMtp(state_.get(), one, state_->last_hidden, false,
                             nullptr, nullptr, error)) {
      return false;
    }
  }

  std::int32_t one[1] = {token};
  if (!engine_->ForwardTrunk(state_.get(), one, false, &last_logits_, nullptr,
                             error, false, nullptr)) {
    return false;
  }
  history_.push_back(token);
  return true;
}

bool Session::DraftMtp(std::int32_t anchor_token, std::uint32_t max_drafts,
                       std::vector<std::int32_t>* proposals, std::string* error,
                       float conf_floor, MtpPolicy policy,
                       std::uint32_t draft_vocab_override) {
  proposals->clear();
  if (!enable_mtp_ || max_drafts == 0 || state_->pos == 0) return true;

  const std::uint32_t saved_mtp_pos = state_->mtp_pos;
  const std::uint32_t room =
      (state_->max_ctx > state_->pos + 1)
          ? (state_->max_ctx - state_->pos - 1)
          : 0u;
  const std::uint32_t steps =
      std::min<std::uint32_t>({max_drafts, room, static_cast<std::uint32_t>(kVerifyMax - 1)});
  if (steps == 0) return true;
  NotifyWrite(true, saved_mtp_pos, saved_mtp_pos + steps);

  const std::size_t D = model_.config().d_model;
  float* h_ping = engine_->d_mtp_h_scratch();
  float* h_pong = h_ping + D;
  const float* h_in = state_->last_hidden;
  std::int32_t cur_tok = anchor_token;
  const std::int32_t eos = model_.tokenizer().eos();

  const MtpCostParams cost_cfg = DefaultMtpCostParams(model_.dense_quant());
  MtpCostState cost_st{};
  float prefix_prob = 1.0f;
  for (std::uint32_t s = 0; s < steps; ++s) {
    float* h_out = (s % 2 == 0) ? h_ping : h_pong;
    std::int32_t best_id = 0;
    float prob = 0.0f;
    if (!engine_->ForwardMtpGreedy(state_.get(), cur_tok, h_in,
                                   (s + 1 < steps) ? h_out : nullptr, &best_id,
                                   &prob, error, draft_vocab_override)) {
      state_->mtp_pos = saved_mtp_pos;
      return false;
    }
    if (policy == MtpPolicy::kCost) {
      if (!MtpCostKeep(cost_cfg, prob, &cost_st)) break;
      proposals->push_back(best_id);
      if (best_id == eos) break;
      if (!MtpCostMore(cost_cfg, prob, cost_st)) break;
      cur_tok = best_id;
      h_in = h_out;
      continue;
    }
    // Only a contiguous prefix can be accepted. In conservative mode,
    // decide whether another GPU pass is worth paying for separately
    // from whether this proposal is worth verifying.
    const bool conservative = policy == MtpPolicy::kConservative;
    prefix_prob = conservative ? prefix_prob * prob : prob;
    if (s > 0 && prefix_prob < conf_floor) break;
    proposals->push_back(best_id);
    if (best_id == eos) break;
    if (conservative ? prefix_prob < 0.90f
                     : (s == 0 && prob < conf_floor * 0.85f))
      break;
    cur_tok = best_id;
    h_in = h_out;
  }

  // Rewind MTP KV pointer; Keep() will commit true trunk hidden states!
  state_->mtp_pos = saved_mtp_pos;
  return true;
}

bool Session::VerifyTokens(std::span<const std::int32_t> tokens,
                           std::string* error) {
  if (tokens.empty() || tokens.size() > kVerifyMax) {
    if (error) *error = "nemochonk: VerifyTokens count out of range";
    return false;
  }
  const std::uint32_t start = state_->pos;
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  NotifyWrite(false, start, start + n);

  const std::size_t D = model_.config().d_model;
  float* vh = engine_->d_verify_hidden_buf();
  // Save prev_last_hidden at slot 0 before ForwardTrunk overwrites state_->last_hidden!
  if (start > 0) {
    if (hipMemcpyAsync(vh, state_->last_hidden, D * sizeof(float),
                       hipMemcpyDeviceToDevice,
                       engine_->stream()) != hipSuccess) {
      if (error) *error = "nemochonk: VerifyTokens failed to save prev_h";
      return false;
    }
  }

  verify_start_pos_ = start;
  verify_tokens_.assign(tokens.begin(), tokens.end());

  // Run ONE multi-token trunk forward, recording per-token GDP states + all logits + all hidden states!
  if (!engine_->ForwardTrunk(state_.get(), tokens, true, &verify_logits_,
                             vh + D, error, true, nullptr)) {
    return false;
  }
  return true;
}

std::span<const float> Session::PassLogits(std::uint32_t index) const {
  const std::size_t V = model_.config().vocab_size;
  return std::span<const float>(verify_logits_.data() +
                                    static_cast<std::size_t>(index) * V,
                                V);
}

bool Session::Keep(std::uint32_t kept, std::string* error) {
  if (kept == 0 || kept > verify_tokens_.size()) {
    if (error) *error = "nemochonk: Keep count out of range";
    return false;
  }
  const std::uint32_t n = static_cast<std::uint32_t>(verify_tokens_.size());
  const std::size_t D = model_.config().d_model;
  const std::size_t V = model_.config().vocab_size;
  float* vh = engine_->d_verify_hidden_buf();

  // If partial accept, restore EXACT per-token GDP conv & ssm state from step `kept - 1`!
  if (kept < n) {
    if (!engine_->RestoreGdpStep(state_.get(), static_cast<int>(kept - 1),
                                 error)) {
      return false;
    }
  }

  // Rewind trunk MQA position to verify_start_pos_ + kept and update last_hidden + last_logits!
  state_->pos = verify_start_pos_ + kept;
  if (hipMemcpyAsync(state_->last_hidden,
                     vh + static_cast<std::size_t>(kept) * D,
                     D * sizeof(float), hipMemcpyDeviceToDevice,
                     engine_->stream()) != hipSuccess) {
    if (error) *error = "nemochonk: Keep failed to update last_hidden";
    return false;
  }
  last_logits_.assign(verify_logits_.begin() + static_cast<std::size_t>(kept - 1) * V,
                      verify_logits_.begin() + static_cast<std::size_t>(kept) * V);

  // Sync MTP KV cache with the `kept` accepted tokens & TRUE trunk hidden states [prev_h, h_0 .. h_{kept-2}]!
  if (enable_mtp_ && verify_start_pos_ > 0) {
    NotifyWrite(true, verify_start_pos_ - 1, verify_start_pos_ - 1 + kept);
    if (!engine_->ForwardMtp(
            state_.get(),
            std::span<const std::int32_t>(verify_tokens_.data(), kept), vh,
            false, nullptr, nullptr, error)) {
      return false;
    }
  } else {
    if (hipStreamSynchronize(engine_->stream()) != hipSuccess) {
      if (error) *error = "nemochonk: Keep sync failed";
      return false;
    }
  }

  history_.insert(history_.end(), verify_tokens_.begin(),
                  verify_tokens_.begin() + kept);
  verify_tokens_.clear();
  return true;
}

}  // namespace gufo::models::nemochonk
