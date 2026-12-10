#pragma once

#include "betterdiff/core/arena.hpp"
#include "betterdiff/cuda/cuda_context.cuh"
#include "betterdiff/cuda/ping_pong_streamer.cuh"
#include "betterdiff/formats/model_inspector.hpp"
#include "betterdiff/pipelines/teacache.hpp"
#include "betterdiff/tokenizers/bpe_tokenizer.hpp"
#include "betterdiff/tokenizers/spm_tokenizer.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace betterdiff::pipelines {

enum class SamplerType {
  FLOWMATCH_EULER = 0,
  EULER = 1,
  DPMPP_2M_KARRAS = 2,
  LCM = 3,
  DPMPP_2M_SDE = 4,
  UNIPC = 5,
  EULER_A = 6
};

SamplerType ParseSamplerName(const std::string& name);
std::string SamplerToString(SamplerType s);

cuda::QuantMode ParseQuantMode(const std::string& name);
std::string QuantModeToString(cuda::QuantMode q);

enum class PredictionType {
  AUTO = 0,
  EPS = 1,
  V_PRED = 2
};

PredictionType ParsePredictionType(const std::string& name);
std::string PredictionTypeToString(PredictionType p);

struct LoraSpec {
  std::string path;
  float strength = 1.0f;
};

struct GenerationRequest {
  std::string model_path;
  std::string vae_path;
  std::string clip_l_path;
  std::string clip_g_path;
  std::string t5_path;
  std::string qwen_vl_path;
  std::string lora_path;
  float lora_strength = 1.0f;
  std::vector<LoraSpec> extra_loras;

  std::string prompt = "a cinematic landscape at golden hour, ultra detailed, 8k";
  std::string negative_prompt = "";
  int width = 512;
  int height = 512;
  int steps = 20;
  float cfg_scale = 7.0f;
  int64_t seed = 42;
  int clip_skip = 1;
  SamplerType sampler = SamplerType::EULER;
  cuda::QuantMode quant_mode = cuda::QuantMode::AUTO;
  bool cfg_zero_last_steps = false;
  bool enable_teacache = false;
  float teacache_thresh = 0.16f;
  bool live_preview = false;
  bool force_ping_pong = false;  // Used by tests to force double-buffered streaming on small models

  // img2img / Inpainting / 1-Click Hires.Fix parameters
  std::string init_image_path;
  std::string mask_image_path;
  std::vector<uint8_t> init_image_rgb8;
  int init_w = 0;
  int init_h = 0;
  std::vector<uint8_t> mask_luma8;
  int mask_w = 0;
  int mask_h = 0;
  float denoise_strength = 0.75f;
  bool hires_fix = false;
  float hires_scale = 1.5f;
  int hires_steps = 12;
  float hires_denoise = 0.5f;

  // Group 1 v-prediction / Zero-Terminal-SNR overrides (Illustrious / NoobAI v-pred)
  PredictionType prediction_type = PredictionType::AUTO;
  int zero_terminal_snr = -1;  // -1 = auto, 0 = off, 1 = on

  // Wan 2.1 Video Generation parameters (T2V & I2V)
  int num_frames = 17;       // 1 + 4*k (e.g. 17, 33, 49, 81)
  int fps = 16;
  float flow_shift = 5.0f;
  std::string out_video_path;

  // Swappable Text Encoder / Prompt Conditioning Controls (Krea-2 / Qwen-Image)
  std::string system_prompt;
  bool raw_prompt = false;

  // 2026 Detail-Injecting SR Controls (Detail Daemon + LSRNA spatial noise scaling)
  float detail_daemon_amount = 0.0f;
  float detail_daemon_start = 0.2f;
  float detail_daemon_end = 0.85f;
  std::vector<float> rna_noise_scale_map;  // Optional [lat_h * lat_w] per-cell multiplier
};

struct StepProgress {
  int step = 0;
  int total_steps = 20;
  double iterations_per_sec = 0.0;
  bool teacache_skipped = false;
  int preview_w = 0;
  int preview_h = 0;
  std::vector<uint8_t> preview_rgb8;  // Optional thumbnail transferred on stream_d2h
};

using ProgressCallback = std::function<void(const StepProgress&)>;

struct GenerationResult {
  bool success = false;
  bool aborted = false;
  std::string error_message;
  int width = 0;
  int height = 0;
  int64_t resolved_seed = 0;
  std::vector<uint8_t> rgb8;  // Interleaved [height, width, 3]

  // Stage timing & hardware efficiency metrics
  double stage1_encode_ms = 0.0;
  double stage2_denoise_ms = 0.0;
  double stage3_vae_ms = 0.0;
  double total_ms = 0.0;
  double avg_it_per_sec = 0.0;
  bool prompt_cache_hit = false;
  int teacache_skipped_steps = 0;
  size_t peak_vram_arena_bytes = 0;
  uint64_t pcie_streamed_bytes = 0;
  std::string video_mp4_path;
  int video_frame_count = 0;
  size_t adapted_layers_count = 0;
};

// Host-side cached prompt conditioning (and optional VAE-encoded init latents) produced by Stage 1.
struct CachedConditioning {
  std::vector<uint16_t> cond_context_fp16;    // [seq_len, context_dim]
  std::vector<uint16_t> uncond_context_fp16;  // [seq_len, context_dim]
  std::vector<float> cond_pooled_fp32;        // [pooled_dim] (SDXL / FLUX / SD3.5)
  std::vector<float> uncond_pooled_fp32;      // [pooled_dim]
  std::vector<float> init_latents_fp32;       // Optional [lat_c * lat_h * lat_w] for img2img/inpaint
  int seq_len = 77;
  int context_dim = 768;
  int pooled_dim = 0;
};

// Thread-safe LRU-bounded Prompt Embedding Cache in RAM (0 ms Stage 1 on cache hit).
class PromptEmbeddingCache {
 public:
  bool lookup(const std::string& cache_key, CachedConditioning& out) const;
  void insert(const std::string& cache_key, CachedConditioning cond);
  void clear();

 private:
  static constexpr size_t kMaxEntries = 32;
  mutable std::mutex mutex_;
  std::unordered_map<std::string, CachedConditioning> entries_;
  std::vector<std::string> order_;
};

// Abstract 3-Stage Isolated Diffusion Execution Pipeline:
//   Stage 1 (Encode) -> Wipe VramArena -> Stage 2 (Denoise) -> Wipe VramArena -> Stage 3 (Tiled VAE)
class PipelineBase {
 public:
  PipelineBase(cuda::CudaContext& ctx, core::VramArena& vram, core::PinnedHostArena& pinned);
  virtual ~PipelineBase();

  virtual formats::ModelArch arch() const noexcept = 0;

  // Executes strict 3-stage isolated inference.
  GenerationResult execute(formats::ModelTensorStore& store,
                           const formats::ModelTensorStore* lora_store,
                           const GenerationRequest& req, ProgressCallback progress_cb = nullptr);

  void clear_prompt_cache() { prompt_cache_.clear(); }

  static std::vector<float> build_ztsnr_sigmas(int steps, std::vector<float>& timesteps_out);
  static float apply_detail_daemon_sigma(float sigma_next, float step_frac, float amount,
                                         float start = 0.2f, float end = 0.85f);

 protected:
  // Stage 1: Streams text encoder(s), writes embeddings to CachedConditioning in host RAM.
  virtual CachedConditioning run_stage1_encode(formats::ModelTensorStore& store,
                                               const GenerationRequest& req) = 0;

  // Stage 2: Runs DiT/UNet denoising inside reclaimed VramArena, outputs denoised latents to host.
  virtual void run_stage2_denoise(formats::ModelTensorStore& store,
                                  const formats::ModelTensorStore* lora_store,
                                  const GenerationRequest& req, const CachedConditioning& cond,
                                  std::vector<float>& host_latents_out, int& lat_c, int& lat_h,
                                  int& lat_w, int& teacache_skips_out,
                                  uint64_t& pcie_bytes_out, ProgressCallback progress_cb) = 0;

  // Stage 3: Decodes latents in overlapping 512x512 tiles (< 600 MB VRAM) into RGB8 output.
  virtual void run_stage3_tiled_vae(formats::ModelTensorStore& store, const GenerationRequest& req,
                                    const std::vector<float>& host_latents, int lat_c, int lat_h,
                                    int lat_w, std::vector<uint8_t>& rgb8_out);

  // Shared GPU Text Encoders & Tiled VAE Decoder primitives:
  struct ClipEncoderConfig {
    std::string prefix;  // Auto-detected if empty
    int hidden_dim = 768;
    int num_layers = 12;
    int num_heads = 12;
    int intermediate_dim = 3072;
    bool quick_gelu = true;
    bool has_text_projection = false;
    int clip_skip = 1;
    int32_t pad_token_id = 49407;
    bool apply_final_ln = true;
  };

  void execute_clip_encoder_gpu(formats::ModelTensorStore& store, const ClipEncoderConfig& cfg,
                                const tokenizers::EncodedPromptTokens& toks,
                                std::vector<float>& hidden_out_f32,
                                std::vector<float>& pooled_out_f32);

  void execute_t5_encoder_gpu(formats::ModelTensorStore& store, const std::vector<int32_t>& ids,
                              std::vector<float>& hidden_out_f32, size_t valid_len = 0,
                              bool zero_pad_output = false);

  void execute_kl_vae_decoder_gpu(formats::ModelTensorStore& store,
                                  const std::vector<float>& host_latents, int lat_c, int lat_h,
                                  int lat_w, float scale_factor, float shift_factor,
                                  bool has_post_quant_conv, std::vector<uint8_t>& rgb8_out);

  void execute_kl_vae_encoder_gpu(formats::ModelTensorStore& store, const uint8_t* rgb8,
                                  int img_w, int img_h, float scale_factor, float shift_factor,
                                  std::vector<float>& host_latents_out, int& lat_c, int& lat_h,
                                  int& lat_w);

  // Deterministic Gaussian noise & noise schedule builders:
  static void fill_deterministic_randn(std::vector<float>& buf, int64_t seed);
  static std::vector<float> build_karras_sigmas(int steps, float sigma_min = 0.0291675f,
                                                float sigma_max = 14.614642f, float rho = 7.0f);
  static std::vector<float> build_linear_quad_sigmas(int steps, std::vector<float>& timesteps_out);
  static float sigma_to_ddpm_timestep(float sigma);
  static std::vector<float> build_flowmatch_sigmas(int steps, int image_seq_len,
                                                   bool dynamic_shift);

  void emit_live_preview(const float* d_latents, int lat_c, int lat_h, int lat_w, bool is_flux_16ch,
                         StepProgress& prog);

  void set_video_output(const std::string& mp4_path, int frame_count) {
    last_video_mp4_path_ = mp4_path;
    last_video_frame_count_ = frame_count;
  }

  void set_adapted_layers_count(size_t count) { last_adapted_layers_count_ = count; }

  cuda::CudaContext& ctx_;
  core::VramArena& vram_;
  core::PinnedHostArena& pinned_;
  PromptEmbeddingCache prompt_cache_;
  uint8_t* preview_pinned_buf_ = nullptr;
  size_t preview_pinned_cap_ = 0;
  cudaEvent_t preview_event_ = nullptr;
  std::string last_video_mp4_path_;
  int last_video_frame_count_ = 0;
  size_t last_adapted_layers_count_ = 0;
};

// Factory that instantiates the appropriate hardware-native pipeline from ModelArch.
std::unique_ptr<PipelineBase> CreatePipelineForArch(formats::ModelArch arch,
                                                    cuda::CudaContext& ctx,
                                                    core::VramArena& vram,
                                                    core::PinnedHostArena& pinned);

}  // namespace betterdiff::pipelines
