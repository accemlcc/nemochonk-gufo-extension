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
  if (cfg->d_model == 0 || (cfg->d_model % 32u) != 0 || cfg->vocab_size == 0 ||
      cfg->context_length < 2 || cfg->n_head == 0 || cfg->head_dim != 256 ||
      cfg->indexer_n_head == 0 || cfg->indexer_head_size == 0 ||
      cfg->indexer_head_size > 128 || cfg->indexer_top_k == 0 ||
      cfg->ssm_conv_kernel < 2 || cfg->ssm_n_group == 0 ||
      cfg->ssm_d_state == 0 || cfg->ssm_d_inner == 0 ||
      (cfg->ssm_d_inner % cfg->ssm_n_group) != 0) {
    if (error) *error = "nemochonk: invalid GGUF model dimensions";
    return false;
  }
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
  if (cfg->hc_mult != 3 || cfg->n_expert == 0 || cfg->n_expert > 512 ||
      cfg->n_expert_used == 0 || cfg->n_expert_used > cfg->n_expert ||
      cfg->moe_latent_size == 0 || (cfg->moe_latent_size % 32u) != 0) {
    if (error) *error = "nemochonk: invalid GGUF MoE / HC dimensions";
    return false;
  }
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
  kernels::DenseWeight* dst_dw{nullptr};
  kernels::DenseWeight::Kind target_kind{kernels::DenseWeight::Kind::kBf16};
  bool is_output_head{false};
  void* temp_bf16{nullptr};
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
  list->push_back({t, dst, nullptr, kernels::DenseWeight::Kind::kBf16, false,
                   nullptr});
  return true;
}

bool QueueDenseWeight(const core::GgufReader& r, const std::string& name,
                      bool required, kernels::DenseWeight::Kind target_kind,
                      bool is_output_head, std::vector<DenseUpload>* list,
                      kernels::DenseWeight* dst, std::string* error) {
  const auto* t = r.FindTensor(name);
  if (t == nullptr) {
    if (!required) return true;
    if (error) *error = "nemochonk: missing required tensor " + name;
    return false;
  }
  if (!t->sized || t->type != core::GgmlType::kBF16) {
    if (error) {
      *error = "nemochonk: tensor " + name + " has type " +
               std::string(core::ToString(t->type)) + " (expected BF16)";
    }
    return false;
  }
  auto eff_kind = target_kind;
  if (eff_kind != kernels::DenseWeight::Kind::kBf16 &&
      (t->dimensions.size() < 2 || (t->dimensions[0] % 32u) != 0u)) {
    eff_kind = kernels::DenseWeight::Kind::kBf16;
  }
  list->push_back({t, nullptr, dst, eff_kind, is_output_head, nullptr});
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

std::unique_ptr<Model> Model::CreateSyntheticForTest(
    Config cfg, bool has_mtp, DenseQuantMode dense_quant) {
  std::unique_ptr<Model> model(new Model());
  model->config_ = std::move(cfg);
  model->has_mtp_ = has_mtp;
  model->dense_quant_ = dense_quant;
  return model;
}

std::unique_ptr<Model> Model::Load(const std::filesystem::path& gguf_path,
                                   std::string* error,
                                   DenseQuantMode dense_quant,
                                   std::uint32_t mtp_draft_vocab,
                                   bool enable_mtp_draft_head) {
  core::GgufOpenOptions opts{};
  opts.allow_unsized_tensors = true;
  auto reader = core::GgufReader::OpenFile(gguf_path, error, opts);
  if (reader == nullptr) return nullptr;

  std::unique_ptr<Model> model(new Model());
  model->dense_quant_ = dense_quant;
  if (!ParseConfig(*reader, &model->config_, error)) return nullptr;

  model->tokenizer_ = Tokenizer::Load(*reader, error);
  if (model->tokenizer_ == nullptr) return nullptr;

  const auto& cfg = model->config_;
  std::vector<DenseUpload> dense_uploads;
  std::vector<Mxfp4Upload> mxfp4_uploads;
  dense_uploads.reserve(cfg.block_count * 26 + 8);
  mxfp4_uploads.reserve(cfg.block_count * 2);

  auto kind_for = [&](bool allow_q4) {
    if (dense_quant == DenseQuantMode::kBf16) {
      return kernels::DenseWeight::Kind::kBf16;
    }
    if (dense_quant == DenseQuantMode::kQ4 && allow_q4) {
      return kernels::DenseWeight::Kind::kQ4SoA;
    }
    return kernels::DenseWeight::Kind::kQ8SoA;
  };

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
  auto q_dw = [&](const std::string& name, kernels::DenseWeight* dst,
                  bool allow_q4, bool req = true, bool is_output_head = false) {
    return QueueDenseWeight(*reader, name, req, kind_for(allow_q4),
                            is_output_head, &dense_uploads, dst, error);
  };

  if (!q_bf16("token_embd.weight", &model->tok_embd_) ||
      !q_dw("output.weight", &model->output_, /*allow_q4=*/false, true, true) ||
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
      if (!q_dw(p + "nextn.eh_proj.weight", &L->eh_proj, false) ||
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
      if (!q_dw(p + "attn_q.weight", &L->wq, /*allow_q4=*/true) ||
          !q_dw(p + "attn_k.weight", &L->wk, /*allow_q4=*/true) ||
          !q_dw(p + "attn_v.weight", &L->wv, /*allow_q4=*/true) ||
          !q_dw(p + "attn_output.weight", &L->wo, /*allow_q4=*/true) ||
          !q_dw(p + "attn_gate.weight", &L->wg, /*allow_q4=*/true) ||
          !q_dw(p + "ssm_alpha.weight", &L->ssm_alpha, /*allow_q4=*/false) ||
          !q_dw(p + "ssm_beta.weight", &L->ssm_beta, /*allow_q4=*/false) ||
          !q_f32(p + "ssm_conv1d.weight", &L->ssm_conv1d) ||
          !q_f32(p + "ssm_a.weight", &L->ssm_a) ||
          !q_f32(p + "ssm_dt.bias", &L->ssm_dt_b) ||
          !q_f32(p + "ssm_norm.weight", &L->ssm_norm)) {
        return false;
      }
    } else {
      if (!q_dw(p + "attn_q.weight", &L->wq, /*allow_q4=*/false) ||
          !q_dw(p + "attn_k.weight", &L->wk, /*allow_q4=*/false) ||
          !q_dw(p + "attn_v.weight", &L->wv, /*allow_q4=*/false) ||
          !q_dw(p + "attn_output.weight", &L->wo, /*allow_q4=*/false) ||
          !q_f32(p + "indexer.q_norm.weight", &L->idx_q_norm) ||
          !q_f32(p + "indexer.q_norm.bias", &L->idx_q_norm_b) ||
          !q_f32(p + "indexer.k_norm.weight", &L->idx_k_norm) ||
          !q_f32(p + "indexer.k_norm.bias", &L->idx_k_norm_b) ||
          !q_dw(p + "indexer.attn_q_b.weight", &L->idx_q_b, /*allow_q4=*/false) ||
          !q_dw(p + "indexer.attn_k.weight", &L->idx_k, /*allow_q4=*/false) ||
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
      if (!q_dw(p + "ffn_up.weight", &L->ffn_up, true) ||
          !q_dw(p + "ffn_down.weight", &L->ffn_down, true)) {
        return false;
      }
    } else {
      if (!is_mtp && !q_f32(p + "hc_moe_read.weight", &L->hc_moe_read))
        return false;
      if (!q_f32(p + "ffn_pre_exp_norm.weight", &L->ffn_pre_exp_norm, !is_mtp) ||
          !q_f32(p + "ffn_gate_inp.weight", &L->ffn_gate_inp) ||
          !q_f32(p + "exp_probs_b.bias", &L->exp_probs_b) ||
          !q_f32(p + "ffn_routed_norm.weight", &L->ffn_routed_norm) ||
          !q_dw(p + "ffn_latent_down.weight", &L->ffn_latent_down, false) ||
          !q_dw(p + "ffn_latent_up.weight", &L->ffn_latent_up, false) ||
          !q_dw(p + "ffn_up_shexp.weight", &L->ffn_up_shexp, true) ||
          !q_dw(p + "ffn_down_shexp.weight", &L->ffn_down_shexp, true) ||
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

  std::vector<void*> temp_bf16_allocs;
  auto free_temps = [&]() {
    for (void* p : temp_bf16_allocs) {
      if (p) (void)hipFree(p);
    }
    temp_bf16_allocs.clear();
  };

  std::size_t total_bytes = 0;
  const std::uint16_t* output_bf16_ptr = nullptr;
  for (auto& u : dense_uploads) {
    void* dev = nullptr;
    const hipError_t herr =
        gufo::hip::AllocateDeviceOrManaged(&dev, u.info->size_bytes);
    if (herr != hipSuccess) {
      free_temps();
      if (error) {
        *error = std::string("nemochonk: GPU allocation failed for ") +
                 std::string(u.info->name) + ": " + hipGetErrorString(herr);
      }
      return nullptr;
    }
    if (u.is_output_head) {
      output_bf16_ptr = static_cast<const std::uint16_t*>(dev);
    }
    if (u.dst_dw != nullptr &&
        u.target_kind != kernels::DenseWeight::Kind::kBf16) {
      u.temp_bf16 = dev;
      temp_bf16_allocs.push_back(dev);
    } else {
      model->owned_allocs_.push_back(dev);
      total_bytes += u.info->size_bytes;
      if (u.dst_dw != nullptr) {
        *u.dst_dw = kernels::DenseWeight::FromBf16(
            static_cast<const std::uint16_t*>(dev));
      } else if (u.dst_ptr != nullptr) {
        *u.dst_ptr = dev;
      }
    }
    if (!uploader->CopyMapped(u.info->data, u.info->size_bytes, dev, error)) {
      free_temps();
      return nullptr;
    }
  }
  if (!uploader->Finish(error)) {
    free_temps();
    return nullptr;
  }

  // Build fast Q4 SoA shortlist shadow copy of output.weight for MTP greedy
  // drafting BEFORE freeing any temporary BF16 output.weight buffer!
  if (enable_mtp_draft_head && model->has_mtp_ && output_bf16_ptr != nullptr &&
      (cfg.d_model % 32u) == 0u) {
    const std::uint32_t draft_vocab =
        (mtp_draft_vocab == 0u || mtp_draft_vocab > cfg.vocab_size)
            ? cfg.vocab_size
            : mtp_draft_vocab;
    const std::size_t total_blocks =
        static_cast<std::size_t>(draft_vocab) * (cfg.d_model / 32u);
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
              output_bf16_ptr, model->output_draft_q4_,
              static_cast<int>(draft_vocab), static_cast<int>(cfg.d_model),
              nullptr) ||
          hipDeviceSynchronize() != hipSuccess) {
        model->output_draft_q4_ = {};
        model->output_draft_vocab_ = 0;
      } else {
        model->output_draft_vocab_ = draft_vocab;
        total_bytes += total_blocks * (16u + sizeof(std::uint16_t));
      }
    } else {
      if (d_q4_qs) (void)hipFree(d_q4_qs);
      if (d_q4_sc) (void)hipFree(d_q4_sc);
    }
  }

  // On-the-fly GPU quantization of BF16 dense projections to Q8_0 / Q4_0 SoA,
  // freeing temporary BF16 buffers immediately before MXFP4 upload!
  if (!temp_bf16_allocs.empty()) {
    for (auto& u : dense_uploads) {
      if (u.temp_bf16 == nullptr || u.dst_dw == nullptr) continue;
      const int in_dim = static_cast<int>(u.info->dimensions[0]);
      const int out_dim = static_cast<int>(u.info->ElementCount() / in_dim);
      const std::size_t total_blocks =
          static_cast<std::size_t>(out_dim) * static_cast<std::size_t>(in_dim >> 5);
      const std::size_t qs_bytes =
          (u.target_kind == kernels::DenseWeight::Kind::kQ8SoA)
              ? (total_blocks * 32u)
              : (total_blocks * 16u);
      const std::size_t sc_bytes = total_blocks * sizeof(std::uint16_t);
      void* d_qs = nullptr;
      void* d_sc = nullptr;
      if (gufo::hip::AllocateDeviceOrManaged(&d_qs, qs_bytes) != hipSuccess ||
          gufo::hip::AllocateDeviceOrManaged(&d_sc, sc_bytes) != hipSuccess) {
        if (d_qs) (void)hipFree(d_qs);
        if (d_sc) (void)hipFree(d_sc);
        free_temps();
        if (error) {
          *error = "nemochonk: GPU allocation failed for quantized " +
                   std::string(u.info->name);
        }
        return nullptr;
      }
      model->owned_allocs_.push_back(d_qs);
      model->owned_allocs_.push_back(d_sc);
      total_bytes += qs_bytes + sc_bytes;

      const auto* bf16_src = static_cast<const std::uint16_t*>(u.temp_bf16);
      bool ok = false;
      if (u.target_kind == kernels::DenseWeight::Kind::kQ8SoA) {
        kernels::Q8SoA q8{static_cast<std::int8_t*>(d_qs),
                          static_cast<std::uint16_t*>(d_sc)};
        ok = kernels::LaunchQuantizeBf16ToQ8SoA(bf16_src, q8, out_dim, in_dim,
                                                nullptr);
        *u.dst_dw = kernels::DenseWeight::FromQ8(q8);
      } else {
        kernels::Q4SoA q4{static_cast<std::uint8_t*>(d_qs),
                          static_cast<std::uint16_t*>(d_sc)};
        ok = kernels::LaunchQuantizeBf16ToQ4SoA(bf16_src, q4, out_dim, in_dim,
                                                nullptr);
        *u.dst_dw = kernels::DenseWeight::FromQ4(q4);
      }
      if (!ok) {
        free_temps();
        if (error) {
          *error = "nemochonk: GPU quantization failed for " +
                   std::string(u.info->name);
        }
        return nullptr;
      }
    }
    if (hipDeviceSynchronize() != hipSuccess) {
      free_temps();
      if (error) *error = "nemochonk: GPU sync after dense quantization failed";
      return nullptr;
    }
    free_temps();
  }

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

    // Stream AoS bytes from disk via the shared WeightUpload into GPU staging,
    // then repack on GPU!
    if (!uploader->CopyMapped(m.info->data, aos_bytes, staging, error) ||
        !uploader->Finish(error) ||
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

  model->weight_bytes_ = total_bytes;
  return model;
}

}  // namespace gufo::models::nemochonk
