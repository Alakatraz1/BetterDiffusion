#include "betterdiff/formats/model_inspector.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <map>

namespace fs = std::filesystem;

namespace betterdiff::formats {

std::string ModelInspector::arch_to_string(ModelArch arch) {
  switch (arch) {
    case ModelArch::FLUX_1: return "FLUX.1";
    case ModelArch::FLUX_2: return "FLUX.2";
    case ModelArch::QWEN_IMAGE: return "Qwen-Image";
    case ModelArch::SD3_5: return "SD3.5";
    case ModelArch::SDXL: return "SDXL";
    case ModelArch::SD1_5: return "SD1.5";
    case ModelArch::WAN_2_1: return "Wan2.1";
    case ModelArch::KREA_2: return "Krea-2";
    case ModelArch::CHROMA: return "Chroma";
    case ModelArch::COMPONENT_VAE: return "VAE";
    case ModelArch::COMPONENT_CLIP: return "CLIP";
    case ModelArch::COMPONENT_T5: return "T5-XXL";
    case ModelArch::COMPONENT_QWEN_VL: return "Qwen2.5-VL";
    case ModelArch::COMPONENT_LORA: return "LoRA";
    default: return "UNKNOWN";
  }
}

std::string ModelInspector::dtype_to_short_tag(WeightDType dtype) {
  return GetWeightTypeTraits(dtype).name;
}

ModelInspection ModelInspector::inspect_tensors(const std::vector<TensorInfo>& tensors,
                                                const std::string& path) {
  ModelInspection info;
  info.path = path;
  if (!path.empty()) {
    info.filename = fs::path(path).filename().string();
  }
  info.tensor_count = tensors.size();

  std::map<WeightDType, size_t> bytes_by_dtype;
  bool has_double_blocks = false;
  bool has_single_blocks = false;
  bool has_flux2_modulation = false;
  bool has_joint_blocks = false;
  bool has_qwen_dit = false;
  bool has_unet_blocks = false;
  bool has_sdxl_adm = false;
  bool has_wan_dit = false;
  bool has_lora_keys = false;
  bool has_lokr_keys = false;
  bool has_krea2_dit = false;
  bool has_chroma_dit = false;
  bool has_nvfp4 = false;
  bool has_scaled_fp8 = false;
  bool has_vae_decoder = false;
  bool has_wan_vae = false;
  int vae_conv_in_ch = 0;
  bool has_t5_encoder = false;
  bool has_t5_layer1_rel = false;
  int64_t t5_vocab_rows = 0;
  bool has_qwen_vl = false;
  bool has_qwen3_4b = false;
  bool has_clip_l = false;
  bool has_clip_g = false;
  bool lora_has_krea2 = false;
  bool lora_has_chroma = false;
  bool lora_has_flux = false;
  bool lora_has_wan = false;
  bool lora_has_sdxl = false;
  bool lora_has_unet = false;
  int max_double_idx = -1;
  int max_single_idx = -1;

  for (const auto& t : tensors) {
    info.file_size_bytes += t.byte_size;
    // Weight dominant dtype by large matrices (>= 4 KB) so FP32 1D norms don't skew quant tag.
    if (t.byte_size >= 4096) {
      bytes_by_dtype[t.dtype] += t.byte_size;
    }

    const std::string& n = t.name;
    if (n == "v_pred" || n.find(".v_pred") != std::string::npos || n == "model_sampling.v_pred") {
      info.is_v_pred = true;
    }
    if (n == "ztsnr" || n.find("zero_terminal_snr") != std::string::npos) {
      info.is_ztsnr = true;
    }
    if (n.find("lora_up") != std::string::npos || n.find("lora_down") != std::string::npos ||
        n.find(".lora_A.") != std::string::npos || n.find(".lora_B.") != std::string::npos ||
        n.find(".lokr_w1") != std::string::npos || n.find(".lokr_w2") != std::string::npos ||
        n.find(".hada_w1_a") != std::string::npos) {
      has_lora_keys = true;
      if (n.find(".lokr_w1") != std::string::npos || n.find(".lokr_w2") != std::string::npos) {
        has_lokr_keys = true;
      }
      if (n.find("txtfusion.") != std::string::npos || n.find("txtfusion_") != std::string::npos ||
          n.find("attn.wq.") != std::string::npos || n.find("_attn_wq") != std::string::npos ||
          n.find("mlp.gate.") != std::string::npos || n.find("_mlp_gate") != std::string::npos) {
        lora_has_krea2 = true;
      }
      if (n.find("distilled_guidance_layer") != std::string::npos) {
        lora_has_chroma = true;
      }
      if (n.find("double_blocks.") != std::string::npos ||
          n.find("single_blocks.") != std::string::npos) {
        lora_has_flux = true;
      }
      if (n.find("self_attn.q") != std::string::npos || n.find("cross_attn.q") != std::string::npos) {
        lora_has_wan = true;
      }
      if (n.find("lora_unet") != std::string::npos || n.find("unet.") != std::string::npos) {
        lora_has_unet = true;
        if (n.find("label_emb") != std::string::npos || n.find("add_embedding") != std::string::npos ||
            (n.find("attn2_to_k") != std::string::npos && t.shape.size() == 2 && t.shape[1] == 2048) ||
            (n.find("attn2.to_k") != std::string::npos && t.shape.size() == 2 && t.shape[1] == 2048) ||
            n.find("transformer_blocks_2") != std::string::npos) {
          lora_has_sdxl = true;
        }
      }
    }
    if (n.find("distilled_guidance_layer.norms.0.") != std::string::npos ||
        n.find("distilled_guidance_layer.in_proj.weight") != std::string::npos ||
        n.find("distilled_guidance_layer.0.norms.0.") != std::string::npos) {
      has_chroma_dit = true;
    }
    if (n == "scaled_fp8" ||
        (n.size() > 13 && n.compare(n.size() - 13, 13, ".scale_weight") == 0)) {
      has_scaled_fp8 = true;
    }
    if (n.find("blocks.0.attn.wq.weight") != std::string::npos ||
        n.find("txtfusion.refiner_blocks.") != std::string::npos ||
        n == "txtmlp.1.weight") {
      has_krea2_dit = true;
    }
    if (n.find("weight_scale_2") != std::string::npos) {
      has_nvfp4 = true;
    }
    if (n.find("double_blocks.") != std::string::npos) {
      has_double_blocks = true;
      size_t pos = n.find("double_blocks.") + 14;
      int idx = std::atoi(n.c_str() + pos);
      max_double_idx = std::max(max_double_idx, idx);
    }
    if (n.find("single_blocks.") != std::string::npos) {
      has_single_blocks = true;
      size_t pos = n.find("single_blocks.") + 14;
      int idx = std::atoi(n.c_str() + pos);
      max_single_idx = std::max(max_single_idx, idx);
    }
    if (n.find("guidance_in.") != std::string::npos) {
      info.is_flux_guidance_embed = true;
    }
    if (n.find("double_stream_modulation_img") != std::string::npos ||
        n.find("flux2") != std::string::npos) {
      has_flux2_modulation = true;
    }
    if (n.find("joint_blocks.") != std::string::npos ||
        n.find("context_embedder.") != std::string::npos) {
      has_joint_blocks = true;
    }
    if (n.find("txt_norm.weight") != std::string::npos ||
        (n.find("transformer_blocks.") != std::string::npos &&
         n.find("img_mlp.") != std::string::npos)) {
      has_qwen_dit = true;
    }
    if (n.find("blocks.0.self_attn.q.weight") != std::string::npos ||
        n.find("blocks.0.cross_attn.q.weight") != std::string::npos ||
        n == "patch_embedding.weight" ||
        n == "model.diffusion_model.patch_embedding.weight") {
      has_wan_dit = true;
    }
    if ((n == "patch_embedding.weight" || n == "model.diffusion_model.patch_embedding.weight") &&
        t.shape.size() >= 2) {
      info.dit_hidden_dim = static_cast<int>(t.shape[0]);
      info.wan_in_dim = static_cast<int>(t.shape[1]);
      info.is_wan_i2v = (info.wan_in_dim >= 32);
    }
    if (n.find("cross_attn.k_img.") != std::string::npos) {
      info.is_wan_i2v = true;
    }
    if (n.find("label_emb.") != std::string::npos ||
        n.find("add_embedding.") != std::string::npos) {
      has_sdxl_adm = true;
    }
    if (n.find("input_blocks.") != std::string::npos ||
        n.find("down_blocks.") != std::string::npos ||
        n.find("output_blocks.") != std::string::npos) {
      has_unet_blocks = true;
      if ((n.find("attn2.to_k.weight") != std::string::npos ||
           n.find("attn2_to_k.weight") != std::string::npos) &&
          t.shape.size() == 2) {
        info.unet_context_dim = static_cast<int>(t.shape[1]);
        if (info.unet_context_dim == 2048) {
          has_sdxl_adm = true;
        }
      }
    }
    if (n.find("decoder.upsamples.0.") != std::string::npos ||
        (n == "conv2.weight" && t.shape.size() >= 2 && t.shape[0] == 16)) {
      has_vae_decoder = true;
      has_wan_vae = true;
    }
    if ((n == "decoder.conv_in.weight" || n == "first_stage_model.decoder.conv_in.weight" ||
         n == "vae.decoder.conv_in.weight") &&
        t.shape.size() >= 2) {
      has_vae_decoder = true;
      vae_conv_in_ch = static_cast<int>(t.shape[1]);
    }
    if (n.find("first_stage_model.decoder") != std::string::npos ||
        (n.rfind("decoder.", 0) == 0 && !has_unet_blocks)) {
      has_vae_decoder = true;
    }
    if (n.find("cond_stage_model.") != std::string::npos ||
        n.find("conditioner.embedders.0") != std::string::npos ||
        n.find("text_model.encoder.layers.") != std::string::npos) {
      has_clip_l = true;
    }
    if (n.find("conditioner.embedders.1") != std::string::npos ||
        (n.find("text_projection") != std::string::npos && t.shape.size() == 2 &&
         t.shape[0] == 1280)) {
      has_clip_g = true;
    }
    if (n.find("encoder.block.0.layer.0.SelfAttention") != std::string::npos ||
        n.find("enc.blk.0.attn_q") != std::string::npos ||
        n.find("t5xxl") != std::string::npos ||
        (n == "blk.0.attn_q.weight" && n.find("attn_rel_b") == std::string::npos)) {
      // Distinguish GGUF T5/UMT5 via shared/token_embd or attn_rel_b below
    }
    if (n.find("encoder.block.0.layer.0.SelfAttention") != std::string::npos ||
        n.find("enc.blk.0.attn_q") != std::string::npos ||
        n.find("attn_rel_b.weight") != std::string::npos ||
        n.find("t5xxl") != std::string::npos) {
      has_t5_encoder = true;
    }
    if (n.find("blk.1.attn_rel_b") != std::string::npos ||
        n.find("encoder.block.1.layer.0.SelfAttention.relative_attention_bias") != std::string::npos) {
      has_t5_layer1_rel = true;
    }
    if ((n == "shared.weight" || n == "token_embd.weight" || n == "encoder.embed_tokens.weight") &&
        t.shape.size() >= 2) {
      t5_vocab_rows = std::max(t5_vocab_rows, t.shape[0]);
    }
    if (n.find("model.layers.0.self_attn.q_proj") != std::string::npos ||
        n.find("language_model.model.layers.0.self_attn.q_proj") != std::string::npos ||
        n.find("visual.blocks.") != std::string::npos ||
        n.find("blk.0.attn_q_norm.weight") != std::string::npos ||
        n.find("model.layers.0.self_attn.q_norm.weight") != std::string::npos ||
        n.find("language_model.model.layers.0.self_attn.q_norm.weight") != std::string::npos) {
      has_qwen_vl = true;
    }
    if (n.find("blk.0.attn_q_norm.weight") != std::string::npos ||
        n.find("model.layers.0.self_attn.q_norm.weight") != std::string::npos ||
        n.find("language_model.model.layers.0.self_attn.q_norm.weight") != std::string::npos) {
      has_qwen3_4b = true;
    }
    if ((n == "img_in.weight" || n == "model.diffusion_model.img_in.weight") &&
        t.shape.size() == 2) {
      info.dit_hidden_dim = static_cast<int>(t.shape[0]);
    }
  }

  if (!info.filename.empty()) {
    std::string lower = info.filename;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("vpred") != std::string::npos || lower.find("v-pred") != std::string::npos ||
        lower.find("v_pred") != std::string::npos) {
      info.is_v_pred = true;
      if (lower.find("noob") != std::string::npos || lower.find("ztsnr") != std::string::npos) {
        info.is_ztsnr = true;
      }
    }
    if (lower.find("ztsnr") != std::string::npos) {
      info.is_ztsnr = true;
    }
    if (lower.find("umt5") != std::string::npos && !has_wan_dit) {
      has_t5_encoder = true;
    }
    if ((lower.find("qwen3") != std::string::npos || lower.find("qwen_3") != std::string::npos ||
         lower.find("qwen2.5") != std::string::npos ||
         lower.find("qwen-vl") != std::string::npos || lower.find("qwenvl") != std::string::npos) &&
        !has_qwen_dit && !has_krea2_dit) {
      has_qwen_vl = true;
      if (lower.find("qwen3") != std::string::npos || lower.find("qwen_3") != std::string::npos) {
        has_qwen3_4b = true;
      }
    }
  }

  if (bytes_by_dtype.empty() && !tensors.empty()) {
    info.dominant_dtype = tensors.front().dtype;
  } else {
    size_t best = 0;
    for (const auto& [dt, sz] : bytes_by_dtype) {
      if (sz > best) {
        best = sz;
        info.dominant_dtype = dt;
      }
    }
  }

  info.has_bundled_vae = has_vae_decoder;
  info.has_bundled_clip_l = has_clip_l;
  info.has_bundled_clip_g = has_clip_g;
  info.has_bundled_t5 = has_t5_encoder;
  info.is_scaled_fp8 = has_scaled_fp8;
  info.num_double_blocks = max_double_idx >= 0 ? (max_double_idx + 1) : 0;
  info.num_single_blocks = max_single_idx >= 0 ? (max_single_idx + 1) : 0;

  if (has_lora_keys) {
    info.arch = ModelArch::COMPONENT_LORA;
    if (lora_has_krea2) info.lora_target_arch = "Krea-2";
    else if (lora_has_chroma) info.lora_target_arch = "Chroma";
    else if (lora_has_flux) info.lora_target_arch = "FLUX.1";
    else if (lora_has_wan) info.lora_target_arch = "Wan2.1";
    else if (lora_has_unet) info.lora_target_arch = lora_has_sdxl ? "SDXL" : "SD1.5";
  } else if (has_wan_dit) {
    info.arch = ModelArch::WAN_2_1;
  } else if (has_krea2_dit) {
    info.arch = ModelArch::KREA_2;
    if (has_nvfp4) {
      info.dominant_dtype = WeightDType::NVFP4;
    }
  } else if (has_chroma_dit) {
    info.arch = ModelArch::CHROMA;
  } else if (has_double_blocks && has_single_blocks) {
    info.arch = (has_flux2_modulation || info.dit_hidden_dim >= 4096) ? ModelArch::FLUX_2
                                                                      : ModelArch::FLUX_1;
  } else if (has_qwen_dit) {
    info.arch = ModelArch::QWEN_IMAGE;
  } else if (has_joint_blocks) {
    info.arch = ModelArch::SD3_5;
  } else if (has_unet_blocks) {
    info.arch = has_sdxl_adm ? ModelArch::SDXL : ModelArch::SD1_5;
  } else if (has_t5_encoder) {
    info.arch = ModelArch::COMPONENT_T5;
    const bool is_umt5 = has_t5_layer1_rel || (t5_vocab_rows >= 200000);
    info.encoder_kind = is_umt5 ? "umt5-xxl" : "t5-xxl";
    if (!info.filename.empty()) {
      std::string lower = info.filename;
      std::transform(lower.begin(), lower.end(), lower.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (lower.find("umt5") != std::string::npos) info.encoder_kind = "umt5-xxl";
    }
  } else if (has_qwen_vl || has_qwen3_4b) {
    info.arch = ModelArch::COMPONENT_QWEN_VL;
    info.encoder_kind = has_qwen3_4b ? "qwen3-4b" : "qwen2.5-vl";
  } else if (has_clip_l || has_clip_g) {
    info.arch = ModelArch::COMPONENT_CLIP;
    info.encoder_kind = has_clip_g ? "clip-g" : "clip-l";
  } else if (has_vae_decoder) {
    info.arch = ModelArch::COMPONENT_VAE;
    if (has_wan_vae) info.vae_kind = "wan-3d-16ch";
    else if (vae_conv_in_ch == 16) info.vae_kind = "flux-16ch";
    else info.vae_kind = "kl-4ch";
  }

  if (info.arch == ModelArch::UNKNOWN) {
    info.display_tag =
        "[UNKNOWN " + dtype_to_short_tag(info.dominant_dtype) + "]";
    info.unsupported_reason = "Unrecognized tensor layout / unsupported model architecture.";
  } else if (info.arch == ModelArch::COMPONENT_LORA && has_lokr_keys) {
    info.display_tag = "[LoKr " + dtype_to_short_tag(info.dominant_dtype) + "]";
  } else if (info.is_scaled_fp8 && info.dominant_dtype == WeightDType::FP8_E4M3) {
    info.display_tag = "[" + arch_to_string(info.arch) + " FP8-Scaled]";
  } else if (info.is_scaled_fp8) {
    info.display_tag =
        "[" + arch_to_string(info.arch) + " " + dtype_to_short_tag(info.dominant_dtype) + " FP8-Scaled]";
  } else {
    info.display_tag =
        "[" + arch_to_string(info.arch) + " " + dtype_to_short_tag(info.dominant_dtype) + "]";
  }
  return info;
}

ModelInspection ModelInspector::inspect_file(const std::string& path) {
  ModelTensorStore store;
  store.add_file(path);
  auto res = inspect_tensors(store.tensors(), path);
  store.close_all();
  return res;
}

ModelInspector::DirectoryCatalog ModelInspector::scan_directory(const std::string& dir_path) {
  DirectoryCatalog cat;
  if (dir_path.empty() || !fs::exists(dir_path)) {
    return cat;
  }

  for (const auto& entry : fs::recursive_directory_iterator(
           dir_path, fs::directory_options::skip_permission_denied)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    std::string ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext != ".gguf" && ext != ".safetensors") {
      continue;
    }
    try {
      ModelInspection mi = inspect_file(entry.path().string());
      switch (mi.arch) {
        case ModelArch::FLUX_1:
        case ModelArch::FLUX_2:
        case ModelArch::QWEN_IMAGE:
        case ModelArch::SD3_5:
        case ModelArch::SDXL:
        case ModelArch::SD1_5:
        case ModelArch::WAN_2_1:
        case ModelArch::KREA_2:
        case ModelArch::CHROMA:
          cat.checkpoints.push_back(std::move(mi));
          break;
        case ModelArch::COMPONENT_LORA:
          cat.loras.push_back(std::move(mi));
          break;
        case ModelArch::COMPONENT_VAE:
          cat.companion_vaes.push_back(std::move(mi));
          break;
        case ModelArch::COMPONENT_CLIP:
        case ModelArch::COMPONENT_T5:
        case ModelArch::COMPONENT_QWEN_VL:
          cat.companion_encoders.push_back(std::move(mi));
          break;
        default:
          cat.unsupported.push_back(std::move(mi));
          break;
      }
    } catch (const std::exception& e) {
      ModelInspection bad;
      bad.path = entry.path().string();
      bad.filename = entry.path().filename().string();
      std::error_code ec;
      bad.file_size_bytes = entry.file_size(ec);
      bad.display_tag = "[Unreadable]";
      bad.unsupported_reason = e.what();
      cat.unsupported.push_back(std::move(bad));
    } catch (...) {
      ModelInspection bad;
      bad.path = entry.path().string();
      bad.filename = entry.path().filename().string();
      std::error_code ec;
      bad.file_size_bytes = entry.file_size(ec);
      bad.display_tag = "[Unreadable]";
      bad.unsupported_reason = "Failed to parse model header.";
      cat.unsupported.push_back(std::move(bad));
    }
  }

  auto sort_by_name = [](const ModelInspection& a, const ModelInspection& b) {
    return a.filename < b.filename;
  };
  std::sort(cat.checkpoints.begin(), cat.checkpoints.end(), sort_by_name);
  std::sort(cat.loras.begin(), cat.loras.end(), sort_by_name);
  std::sort(cat.companion_vaes.begin(), cat.companion_vaes.end(), sort_by_name);
  std::sort(cat.companion_encoders.begin(), cat.companion_encoders.end(), sort_by_name);
  std::sort(cat.unsupported.begin(), cat.unsupported.end(), sort_by_name);
  return cat;
}

}  // namespace betterdiff::formats
