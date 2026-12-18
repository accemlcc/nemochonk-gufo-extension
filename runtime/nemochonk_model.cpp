#include "runtime/nemochonk_runtime.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace gufo::models::nemochonk {
namespace {

constexpr std::uint16_t kGgmlTypeMxfp4 = 39;

std::vector<std::uint32_t> ReadUintArray(const core::GgufReader& r,
                                         std::string_view key,
                                         std::size_t count,
                                         std::uint32_t fallback) {
  std::vector<std::uint32_t> out(count, fallback);
  const auto* mv = r.FindMetadata(key);
  if (mv == nullptr) return out;
  if (const auto* u64 = std::get_if<std::vector<std::uint64_t>>(&mv->value)) {
    for (std::size_t i = 0; i < std::min(count, u64->size()); ++i)
      out[i] = static_cast<std::uint32_t>((*u64)[i]);
  } else if (const auto* i64 =
                 std::get_if<std::vector<std::int64_t>>(&mv->value)) {
    for (std::size_t i = 0; i < std::min(count, i64->size()); ++i)
      out[i] = static_cast<std::uint32_t>((*i64)[i]);
  } else if (const auto* sv = std::get_if<std::uint64_t>(&mv->value)) {
    std::fill(out.begin(), out.end(), static_cast<std::uint32_t>(*sv));
  }
  return out;
}

bool ParseConfig(const core::GgufReader& r, Config* cfg, std::string* error) {
  if (r.GetMetadataString("general.architecture").value_or("") != "nemochonk") {
    if (error) *error = "nemochonk: GGUF architecture is not nemochonk";
    return false;
  }
  cfg->block_count = r.GetMetadataUint32("nemochonk.block_count").value_or(0);
  cfg->nextn_layers =
      r.GetMetadataUint32("nemochonk.nextn_predict_layers").value_or(0);
  if (cfg->block_count == 0 || cfg->block_count <= cfg->nextn_layers) {
    if (error) *error = "nemochonk: invalid block_count / nextn_predict_layers";
    return false;
  }
  cfg->n_layer = cfg->block_count - cfg->nextn_layers;
  cfg->context_length =
      r.GetMetadataUint32("nemochonk.context_length").value_or(1048576);
  cfg->d_model =
      r.GetMetadataUint32("nemochonk.embedding_length").value_or(3072);
  cfg->vocab_size =
      r.GetMetadataUint32("nemochonk.vocab_size").value_or(262144);

  cfg->n_head =
      r.GetMetadataUint32("nemochonk.attention.head_count").value_or(16);
  cfg->head_dim =
      r.GetMetadataUint32("nemochonk.attention.key_length").value_or(256);

  cfg->indexer_n_head =
      r.GetMetadataUint32("nemochonk.attention.indexer.head_count").value_or(4);
  cfg->indexer_head_size =
      r.GetMetadataUint32("nemochonk.attention.indexer.key_length")
          .value_or(128);
  cfg->indexer_top_k =
      r.GetMetadataUint32("nemochonk.attention.indexer.top_k").value_or(2048);

  cfg->ssm_conv_kernel =
      r.GetMetadataUint32("nemochonk.ssm.conv_kernel").value_or(4);
  cfg->ssm_n_group =
      r.GetMetadataUint32("nemochonk.ssm.group_count").value_or(24);
  cfg->ssm_d_state =
      r.GetMetadataUint32("nemochonk.ssm.state_size").value_or(128);
  cfg->ssm_d_inner =
      r.GetMetadataUint32("nemochonk.ssm.inner_size").value_or(1536);
  cfg->ssm_v_head_dim = cfg->ssm_d_inner / cfg->ssm_n_group;
  cfg->ssm_householder_count = 3;
  cfg->ssm_decay_min =
      r.GetMetadataFloat32("nemochonk.ssm.decay_min").value_or(0.0f);

  cfg->hc_mult =
      r.GetMetadataUint32("nemochonk.hyper_connection.count").value_or(3);
  cfg->rms_eps =
      r.GetMetadataFloat32("nemochonk.attention.layer_norm_rms_epsilon")
          .value_or(1e-5f);
  cfg->ln_eps =
      r.GetMetadataFloat32("nemochonk.attention.layer_norm_epsilon")
          .value_or(1e-6f);
  cfg->relu_clamp = 16.0f;

  cfg->n_expert = r.GetMetadataUint32("nemochonk.expert_count").value_or(512);
  cfg->n_expert_used =
      r.GetMetadataUint32("nemochonk.expert_used_count").value_or(10);
  cfg->n_expert_shared =
      r.GetMetadataUint32("nemochonk.expert_shared_count").value_or(1);
  cfg->moe_latent_size =
      r.GetMetadataUint32("nemochonk.moe_latent_size").value_or(768);
  cfg->expert_weights_scale =
      r.GetMetadataFloat32("nemochonk.expert_weights_scale").value_or(3.16f);
  cfg->expert_weights_norm =
      r.GetMetadataBool("nemochonk.expert_weights_norm").value_or(true);
  cfg->router_bias_on_logits =
      (r.GetMetadataString("nemochonk.router_bias_space").value_or("score") ==
       "logit");

  cfg->n_head_kv = ReadUintArray(r, "nemochonk.attention.head_count_kv",
                                 cfg->block_count, 0);
  cfg->n_ff =
      ReadUintArray(r, "nemochonk.feed_forward_length", cfg->block_count, 0);
  cfg->n_ff_exp = ReadUintArray(r, "nemochonk.expert_feed_forward_length",
                                cfg->block_count, 0);

  cfg->is_gdp.resize(cfg->block_count, false);
  cfg->gdp_slot.assign(cfg->block_count, -1);
  cfg->mqa_slot.assign(cfg->block_count, -1);
  cfg->n_gdp_layers = 0;
  cfg->n_mqa_layers = 0;
  for (std::uint32_t il = 0; il < cfg->n_layer; ++il) {
    cfg->is_gdp[il] = (cfg->n_head_kv[il] == 0);
    if (cfg->is_gdp[il]) {
      cfg->gdp_slot[il] = static_cast<int>(cfg->n_gdp_layers++);
    } else {
      cfg->mqa_slot[il] = static_cast<int>(cfg->n_mqa_layers++);
    }
  }
  for (std::uint32_t il = cfg->n_layer; il < cfg->block_count; ++il) {
    cfg->is_gdp[il] = false;
    cfg->mqa_slot[il] = static_cast<int>(cfg->n_mqa_layers);
  }
  return true;
}

struct DenseUpload {
  const core::GgufTensorInfo* info{nullptr};
  const void** dst_ptr{nullptr};
};

struct Mxfp4Upload {
  const core::GgufTensorInfo* info{nullptr};
  std::size_t n_blocks{0};
  kernels::Mxfp4SoA* dst{nullptr};
};

bool QueueTyped(const core::GgufReader& r, const std::string& name,
                core::GgmlType expect_type, bool required,
                std::vector<DenseUpload>* list, const void** dst,
                std::string* error) {
  const auto* t = r.FindTensor(name);
  if (t == nullptr) {
    if (!required) return true;
    if (error) *error = "nemochonk: missing required tensor " + name;
    return false;
  }
  if (!t->sized || t->type != expect_type) {
    if (error) {
      *error = "nemochonk: tensor " + name + " has type " +
               std::string(core::ToString(t->type)) + " (expected " +
               std::string(core::ToString(expect_type)) + ")";
    }
    return false;
  }
  list->push_back({t, dst});
  return true;
}

bool QueueMxfp4(const core::GgufReader& r, const std::string& name,
                std::vector<Mxfp4Upload>* list, kernels::Mxfp4SoA* dst,
                std::string* error) {
  const auto* t = r.FindTensor(name);
  if (t == nullptr) {
    if (error) *error = "nemochonk: missing required MXFP4 tensor " + name;
    return false;
  }
  const auto raw_type = static_cast<std::uint16_t>(t->type);
  if (raw_type != kGgmlTypeMxfp4) {
    if (error) {
      *error = "nemochonk: expected MXFP4 (type 39) for " + name + ", got " +
               std::to_string(raw_type);
    }
    return false;
  }
  const std::uint64_t elems = t->ElementCount();
  if (elems == 0 || (elems % 32u) != 0) {
    if (error) *error = "nemochonk: invalid MXFP4 element count for " + name;
    return false;
  }
  const std::size_t n_blocks = static_cast<std::size_t>(elems / 32u);
  const std::size_t exact_bytes = n_blocks * 17u;
  if (t->size_bytes < exact_bytes) {
    if (error) *error = "nemochonk: truncated MXFP4 tensor " + name;
    return false;
  }
  list->push_back({t, n_blocks, dst});
  return true;
}

}  // namespace

Model::~Model() {
  for (void* p : owned_allocs_) {
    if (p != nullptr) (void)hipFree(p);
  }
}

std::unique_ptr<Model> Model::Load(const std::filesystem::path& gguf_path,
                                   std::string* error) {
  core::GgufOpenOptions opts{};
  opts.allow_unsized_tensors = true;
  auto reader = core::GgufReader::OpenFile(gguf_path, error, opts);
  if (reader == nullptr) return nullptr;

  std::unique_ptr<Model> model(new Model());
  if (!ParseConfig(*reader, &model->config_, error)) return nullptr;

  model->tokenizer_ = Tokenizer::Load(*reader, error);
  if (model->tokenizer_ == nullptr) return nullptr;

  const auto& cfg = model->config_;
  std::vector<DenseUpload> dense_uploads;
  std::vector<Mxfp4Upload> mxfp4_uploads;
  dense_uploads.reserve(cfg.block_count * 26 + 8);
  mxfp4_uploads.reserve(cfg.block_count * 2);

  auto q_f32 = [&](const std::string& name, const float** dst,
                   bool req = true) {
    return QueueTyped(*reader, name, core::GgmlType::kF32, req, &dense_uploads,
                      reinterpret_cast<const void**>(dst), error);
  };
  auto q_bf16 = [&](const std::string& name, const std::uint16_t** dst,
                    bool req = true) {
    return QueueTyped(*reader, name, core::GgmlType::kBF16, req, &dense_uploads,
                      reinterpret_cast<const void**>(dst), error);
  };

  if (!q_bf16("token_embd.weight", &model->tok_embd_) ||
      !q_bf16("output.weight", &model->output_) ||
      !q_f32("output_norm.weight", &model->output_norm_) ||
      !q_f32("hc_head_read.weight", &model->hc_head_read_)) {
    return nullptr;
  }

  auto queue_layer = [&](std::uint32_t il, bool is_mtp,
                         LayerWeights* L) -> bool {
    const std::string p = "blk." + std::to_string(il) + ".";
    L->is_gdp = cfg.is_gdp[il];
    L->is_mtp = is_mtp;
    L->is_moe = cfg.n_ff_exp[il] > 0;
    L->has_ffn = (cfg.n_ff[il] > 0) || L->is_moe;

    if (!q_f32(p + "attn_norm.weight", &L->attn_norm)) return false;
    if (is_mtp) {
      if (!q_bf16(p + "nextn.eh_proj.weight", &L->eh_proj) ||
          !q_f32(p + "nextn.enorm.weight", &L->enorm) ||
          !q_f32(p + "nextn.hnorm.weight", &L->hnorm) ||
          !q_f32(p + "nextn.shared_head_norm.weight", &L->shared_head_norm)) {
        return false;
      }
    } else {
      if (!q_f32(p + "hc_attn_read.weight", &L->hc_attn_read) ||
          !q_f32(p + "hc_attn_write.weight", &L->hc_attn_write) ||
          !q_f32(p + "hc_attn_mix.weight", &L->hc_attn_mix)) {
        return false;
      }
    }

    if (L->is_gdp) {
      if (!q_bf16(p + "attn_q.weight", &L->wq) ||
          !q_bf16(p + "attn_k.weight", &L->wk) ||
          !q_bf16(p + "attn_v.weight", &L->wv) ||
          !q_bf16(p + "attn_output.weight", &L->wo) ||
          !q_bf16(p + "attn_gate.weight", &L->wg) ||
          !q_bf16(p + "ssm_alpha.weight", &L->ssm_alpha) ||
          !q_bf16(p + "ssm_beta.weight", &L->ssm_beta) ||
          !q_f32(p + "ssm_conv1d.weight", &L->ssm_conv1d) ||
          !q_f32(p + "ssm_a.weight", &L->ssm_a) ||
          !q_f32(p + "ssm_dt.bias", &L->ssm_dt_b) ||
          !q_f32(p + "ssm_norm.weight", &L->ssm_norm)) {
        return false;
      }
    } else {
      if (!q_bf16(p + "attn_q.weight", &L->wq) ||
          !q_bf16(p + "attn_k.weight", &L->wk) ||
          !q_bf16(p + "attn_v.weight", &L->wv) ||
          !q_bf16(p + "attn_output.weight", &L->wo) ||
          !q_f32(p + "indexer.q_norm.weight", &L->idx_q_norm) ||
          !q_f32(p + "indexer.q_norm.bias", &L->idx_q_norm_b) ||
          !q_f32(p + "indexer.k_norm.weight", &L->idx_k_norm) ||
          !q_f32(p + "indexer.k_norm.bias", &L->idx_k_norm_b) ||
          !q_bf16(p + "indexer.attn_q_b.weight", &L->idx_q_b) ||
          !q_bf16(p + "indexer.attn_k.weight", &L->idx_k) ||
          !q_f32(p + "indexer.proj.weight", &L->idx_proj)) {
        return false;
      }
    }

    if (!L->has_ffn) return true;

    if (!q_f32(p + "ffn_norm.weight", &L->ffn_norm)) return false;
    if (!is_mtp) {
      if (!q_f32(p + "hc_ffn_read.weight", &L->hc_ffn_read) ||
          !q_f32(p + "hc_ffn_write.weight", &L->hc_ffn_write) ||
          !q_f32(p + "hc_ffn_mix.weight", &L->hc_ffn_mix)) {
        return false;
      }
    }

    if (!L->is_moe) {
      if (!q_bf16(p + "ffn_up.weight", &L->ffn_up) ||
          !q_bf16(p + "ffn_down.weight", &L->ffn_down)) {
        return false;
      }
    } else {
      if (!is_mtp && !q_f32(p + "hc_moe_read.weight", &L->hc_moe_read))
        return false;
      if (!q_f32(p + "ffn_pre_exp_norm.weight", &L->ffn_pre_exp_norm, !is_mtp) ||
          !q_f32(p + "ffn_gate_inp.weight", &L->ffn_gate_inp) ||
          !q_f32(p + "exp_probs_b.bias", &L->exp_probs_b) ||
          !q_f32(p + "ffn_routed_norm.weight", &L->ffn_routed_norm) ||
          !q_bf16(p + "ffn_latent_down.weight", &L->ffn_latent_down) ||
          !q_bf16(p + "ffn_latent_up.weight", &L->ffn_latent_up) ||
          !q_bf16(p + "ffn_up_shexp.weight", &L->ffn_up_shexp) ||
          !q_bf16(p + "ffn_down_shexp.weight", &L->ffn_down_shexp) ||
          !QueueMxfp4(*reader, p + "ffn_up_exps.weight", &mxfp4_uploads,
                      &L->ffn_up_exps, error) ||
          !QueueMxfp4(*reader, p + "ffn_down_exps.weight", &mxfp4_uploads,
                      &L->ffn_down_exps, error)) {
        return false;
      }
    }
    return true;
  };

  model->layers_.resize(cfg.n_layer);
  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    if (!queue_layer(il, false, &model->layers_[il])) return nullptr;
  }
  if (cfg.nextn_layers > 0 &&
      reader->HasTensor("blk." + std::to_string(cfg.n_layer) +
                        ".nextn.eh_proj.weight")) {
    model->has_mtp_ = true;
    if (!queue_layer(cfg.n_layer, true, &model->mtp_layer_)) return nullptr;
  }

  // Upload dense (F32 + BF16) tensors via Gufo's staged WeightUpload.
  auto uploader =
      gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), error);
  if (uploader == nullptr) return nullptr;

  std::size_t total_bytes = 0;
  for (auto& u : dense_uploads) {
    void* dev = nullptr;
    const hipError_t herr =
        gufo::hip::AllocateDeviceOrManaged(&dev, u.info->size_bytes);
    if (herr != hipSuccess) {
      if (error) {
        *error = std::string("nemochonk: GPU allocation failed for ") +
                 std::string(u.info->name) + ": " + hipGetErrorString(herr);
      }
      return nullptr;
    }
    model->owned_allocs_.push_back(dev);
    *u.dst_ptr = dev;
    total_bytes += u.info->size_bytes;
    if (!uploader->CopyMapped(u.info->data, u.info->size_bytes, dev, error)) {
      return nullptr;
    }
  }
  if (!uploader->Finish(error)) return nullptr;

  // Upload & GPU-repack MXFP4 tensors from AoS (17 B/blk) -> aligned SoA (16 B qs + 1 B scale).
  std::size_t max_aos_bytes = 0;
  for (const auto& m : mxfp4_uploads) {
    max_aos_bytes = std::max(max_aos_bytes, m.n_blocks * 17u);
  }
  void* staging = nullptr;
  if (max_aos_bytes > 0) {
    const hipError_t herr =
        gufo::hip::AllocateDeviceOrManaged(&staging, max_aos_bytes);
    if (herr != hipSuccess) {
      if (error) {
        *error = std::string("nemochonk: failed to alloc MXFP4 staging (") +
                 std::to_string(max_aos_bytes >> 20) +
                 " MiB): " + hipGetErrorString(herr);
      }
      return nullptr;
    }
  }

  for (std::size_t mi = 0; mi < mxfp4_uploads.size(); ++mi) {
    auto& m = mxfp4_uploads[mi];
    const std::size_t qs_bytes = m.n_blocks * 16u;
    const std::size_t sc_bytes = m.n_blocks;
    const std::size_t aos_bytes = m.n_blocks * 17u;
    void* d_qs = nullptr;
    void* d_sc = nullptr;
    if (gufo::hip::AllocateDeviceOrManaged(&d_qs, qs_bytes) != hipSuccess ||
        gufo::hip::AllocateDeviceOrManaged(&d_sc, sc_bytes) != hipSuccess) {
      if (d_qs) (void)hipFree(d_qs);
      if (d_sc) (void)hipFree(d_sc);
      if (staging) (void)hipFree(staging);
      if (error) {
        *error = "nemochonk: GPU allocation failed for MXFP4 " +
                 std::string(m.info->name);
      }
      return nullptr;
    }
    model->owned_allocs_.push_back(d_qs);
    model->owned_allocs_.push_back(d_sc);
    m.dst->qs = static_cast<const std::uint8_t*>(d_qs);
    m.dst->scales = static_cast<const std::uint8_t*>(d_sc);
    total_bytes += qs_bytes + sc_bytes;

    // Stream AoS bytes from disk via WeightUpload into GPU staging, then repack on GPU!
    auto stage_up =
        gufo::hip::WeightUpload::Create(reader->GetMappedRegions(), error);
    if (!stage_up || !stage_up->CopyMapped(m.info->data, aos_bytes, staging, error) ||
        !stage_up->Finish(error) ||
        !kernels::LaunchRepackMxfp4AoSToSoA(
            static_cast<const std::uint8_t*>(staging),
            static_cast<std::uint8_t*>(d_qs), static_cast<std::uint8_t*>(d_sc),
            m.n_blocks, nullptr) ||
        hipDeviceSynchronize() != hipSuccess) {
      if (staging) (void)hipFree(staging);
      if (error && error->empty()) {
        *error = "nemochonk: MXFP4 upload/repack failed for " +
                 std::string(m.info->name);
      }
      return nullptr;
    }
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    if (staging) (void)hipFree(staging);
    if (error) *error = "nemochonk: GPU sync after MXFP4 upload failed";
    return nullptr;
  }
  if (staging) (void)hipFree(staging);

  // Build fast Q4 SoA shadow copy of output.weight (~453 MB) for MTP greedy
  // drafting ONLY. Cuts MTP lm_head latency ~3.5x while VerifyTokens/Trunk keep
  // exact BF16 output.weight (100% mathematically identical tokens!).
  if (model->has_mtp_ && model->output_ != nullptr &&
      (cfg.d_model % 32u) == 0u) {
    const std::size_t total_blocks =
        static_cast<std::size_t>(cfg.vocab_size) * (cfg.d_model / 32u);
    void* d_q4_qs = nullptr;
    void* d_q4_sc = nullptr;
    if (gufo::hip::AllocateDeviceOrManaged(&d_q4_qs, total_blocks * 16u) ==
            hipSuccess &&
        gufo::hip::AllocateDeviceOrManaged(
            &d_q4_sc, total_blocks * sizeof(std::uint16_t)) == hipSuccess) {
      model->owned_allocs_.push_back(d_q4_qs);
      model->owned_allocs_.push_back(d_q4_sc);
      model->output_draft_q4_.qs = static_cast<std::uint8_t*>(d_q4_qs);
      model->output_draft_q4_.scales = static_cast<std::uint16_t*>(d_q4_sc);
      if (!kernels::LaunchQuantizeBf16ToQ4SoA(
              model->output_, model->output_draft_q4_,
              static_cast<int>(cfg.vocab_size), static_cast<int>(cfg.d_model),
              nullptr) ||
          hipDeviceSynchronize() != hipSuccess) {
        model->output_draft_q4_ = {};
      } else {
        total_bytes += total_blocks * (16u + sizeof(std::uint16_t));
      }
    } else {
      if (d_q4_qs) (void)hipFree(d_q4_qs);
      if (d_q4_sc) (void)hipFree(d_q4_sc);
    }
  }

  model->weight_bytes_ = total_bytes;
  return model;
}

}  // namespace gufo::models::nemochonk
