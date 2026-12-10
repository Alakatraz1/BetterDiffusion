#pragma once

#include "betterdiff/formats/safetensors_parser.hpp"

#include <string>
#include <vector>

namespace betterdiff::formats {

enum class ModelArch {
  UNKNOWN = 0,
  FLUX_1,
  FLUX_2,
  QWEN_IMAGE,
  SD3_5,
  SDXL,
  SD1_5,
  WAN_2_1,
  KREA_2,
  CHROMA,
  COMPONENT_VAE,
  COMPONENT_CLIP,
  COMPONENT_T5,
  COMPONENT_QWEN_VL,
  COMPONENT_LORA
};

struct ModelInspection {
  std::string path;
  std::string filename;
  std::string display_tag;  // e.g. "[FLUX.1 Q4_K]", "[SDXL Q4_K]", "[SD1.5 FP16]"
  ModelArch arch = ModelArch::UNKNOWN;
  WeightDType dominant_dtype = WeightDType::F16;
  size_t file_size_bytes = 0;
  size_t tensor_count = 0;
  bool has_bundled_vae = false;
  bool has_bundled_clip_l = false;
  bool has_bundled_clip_g = false;
  bool has_bundled_t5 = false;
  bool is_flux_guidance_embed = false;  // FLUX.1-dev (true) vs FLUX.1-schnell (false)
  bool is_scaled_fp8 = false;
  bool is_v_pred = false;
  bool is_ztsnr = false;
  bool is_wan_i2v = false;
  int wan_in_dim = 0;
  int unet_context_dim = 0;
  int dit_hidden_dim = 0;
  int num_double_blocks = 0;
  int num_single_blocks = 0;
  std::string vae_kind;          // "kl-4ch" | "flux-16ch" | "wan-3d-16ch"
  std::string encoder_kind;      // "clip-l" | "clip-g" | "t5-xxl" | "umt5-xxl" | "qwen2.5-vl" | "qwen3-4b"
  std::string lora_target_arch;  // "Krea-2" | "Chroma" | "FLUX.1" | "SDXL" | "SD1.5" | "Wan2.1"
  std::string unsupported_reason;
};

class ModelInspector {
 public:
  static ModelInspection inspect_file(const std::string& path);
  static ModelInspection inspect_tensors(const std::vector<TensorInfo>& tensors,
                                         const std::string& path = "");

  static std::string arch_to_string(ModelArch arch);
  static std::string dtype_to_short_tag(WeightDType dtype);

  // Scans directory for .gguf and .safetensors checkpoints, separating primary diffusion
  // models from companion encoders/VAEs/LoRAs.
  struct DirectoryCatalog {
    std::vector<ModelInspection> checkpoints;
    std::vector<ModelInspection> loras;
    std::vector<ModelInspection> companion_vaes;
    std::vector<ModelInspection> companion_encoders;
    std::vector<ModelInspection> unsupported;
  };
  static DirectoryCatalog scan_directory(const std::string& dir_path);
};

}  // namespace betterdiff::formats
