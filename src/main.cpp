#include "betterdiff/core/arena.hpp"
#include "betterdiff/core/lifecycle.hpp"
#include "betterdiff/core/telemetry.hpp"
#include "betterdiff/cuda/cuda_context.cuh"
#include "betterdiff/cuda/ping_pong_streamer.cuh"
#include "betterdiff/formats/model_inspector.hpp"
#include "betterdiff/pipelines/pipeline_base.hpp"
#include "betterdiff/pipelines/upscale_pipeline.hpp"
#include "betterdiff/server/http_ws_server.hpp"
#include "betterdiff/server/png_encoder.hpp"

#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

namespace {

void PrintUsage(const char* argv0) {
  std::cout << "BetterDiffusion (betterdiff) — Hardware-Native C++20/CUDA Inference Engine\n\n"
            << "Usage:\n"
            << "  Studio Server Mode:\n"
            << "    " << argv0 << " --models-dir <dir> [--port 7860] [--idle-unload-sec 300]\n\n"
            << "  Headless Single-Shot CLI Mode:\n"
            << "    " << argv0 << " --model <path.gguf|.safetensors> -p \"<prompt>\" -o out.png "
            << "[options]\n\n"
            << "Options:\n"
            << "  --model, -m <path>         Primary diffusion checkpoint (.gguf / .safetensors)\n"
            << "  --vae <path>               Optional companion VAE decoder file\n"
            << "  --clip-l <path>            Optional companion CLIP-L text encoder\n"
            << "  --clip-g <path>            Optional companion OpenCLIP-G text encoder\n"
            << "  --t5xxl, --umt5 <path>   Optional companion T5-XXL / UMT5-XXL text encoder\n"
            << "  --qwen-vl <path>           Optional companion Qwen2.5-VL / Qwen3-4B encoder\n"
            << "  --system-prompt <text>     Custom Krea-2 / Qwen text encoder system prompt\n"
            << "  --raw-prompt               Bypass system prompt wrapper in Krea-2 encoder\n"
            << "  --lora <path[:strength]>   Optional LoRA adapter (repeatable, 0 MB VRAM)\n"
            << "  --lora-strength <float>    Default LoRA multiplier (default: 1.0)\n"
            << "  --quant <mode>             auto | fp16 | fp8 | q4_k (default: auto)\n"
            << "  --v-pred                   Force v-prediction sampling\n"
            << "  --ztsnr                    Force Zero-Terminal-SNR noise schedule\n"
            << "  --frames <int>             Video frames for Wan 2.1 (default: 17)\n"
            << "  --fps <int>                Video FPS for MP4 export (default: 16)\n"
            << "  --shift <float>            FlowMatch shift for Wan 2.1 (default: 5.0)\n"
            << "  --out-video <file.mp4>     Run headless CLI & save H.264 MP4 output\n"
            << "  --cfg-zero                 Drop uncond on final 25% steps (~1.3x speedup)\n"
            << "  --init-image <file.png>    Input PNG for img2img or inpainting\n"
            << "  --mask-image <file.png>    Mask PNG for inpainting (white = inpaint)\n"
            << "  --denoise <float>          img2img denoising strength 0..1 (default: 0.75)\n"
            << "  --hires-fix                Enable 2-pass latent/pixel Hires.Fix upscaling\n"
            << "  --hires-scale <float>      Hires.Fix upscale factor (default: 1.5)\n"
            << "  --hires-steps <int>        Hires.Fix pass-2 steps (default: 12)\n"
            << "  --hires-denoise <float>    Hires.Fix pass-2 denoise strength (default: 0.5)\n"
            << "  --upscale <in.png>         Run tiled upscaler headlessly on input PNG\n"
            << "  --upscale-mode <mode>      clean | detail (2026 HiWave+RNA+DD, default: clean)\n"
            << "  --upscale-method <m>       lanczos3_cas | lanczos3_ar | bicubic | neural\n"
            << "  --upscale-model <path>     Neural SR .safetensors (RRDBNet / SPAN)\n"
            << "  --upscale-scale <float>    Upscale factor 1.25..4.0 (default: 2.0)\n"
            << "  --sharpen <float>          FidelityFX CAS strength 0..1 (default: 0.35)\n"
            << "  --tile-size <int>          Tile size for tiled upscaling (default: 768)\n"
            << "  --tile-overlap <int>       Tile overlap in pixels (default: 128)\n"
            << "  --detail-daemon <float>    2026 Detail Daemon amount 0..1 (default: 0.35)\n"
            << "  --wavelet-lock <float>     HiWave 2D Haar LF structure lock 0..1 (default: 0.65)\n"
            << "  --rna-strength <float>     LSRNA gradient-adaptive noise 0..1 (default: 0.40)\n"
            << "  --seam-fix                 Optional extra pass on tile borders\n"
            << "  --models-dir <dir>         Directory scanned for Studio UI checkpoints\n"
            << "  --output-dir <dir>         Directory to auto-save Studio PNG outputs\n"
            << "  --output, -o <file.png>    Run headless CLI generation & save PNG to path\n"
            << "  --prompt, -p <text>        Positive text prompt\n"
            << "  --negative, -n <text>      Negative text prompt\n"
            << "  --width, -W <int>          Image width in pixels (default: 512)\n"
            << "  --height, -H <int>         Image height in pixels (default: 512)\n"
            << "  --steps <int>              Sampling steps (default: 20)\n"
            << "  --cfg <float>              Classifier-Free Guidance scale (default: 7.0)\n"
            << "  --sampler <name>           Euler | Euler a | DPM++ 2M Karras | DPM++ 2M SDE | UniPC | FlowMatch Euler | LCM\n"
            << "  --seed, -s <int64>         RNG seed (-1 for random, default: 42)\n"
            << "  --clip-skip <int>          CLIP layer skip (default: 1)\n"
            << "  --teacache                 Enable TeaCache adaptive residual step skipping\n"
            << "  --teacache-thresh <float>  TeaCache relative-L1 threshold (default: 0.16)\n"
            << "  --host <ip>                HTTP bind address (default: 0.0.0.0)\n"
            << "  --port <uint16>            HTTP/WebSocket port (default: 7860)\n"
            << "  --idle-unload-sec <sec>    Auto-unload & purge VRAM after idle (default: 300)\n"
            << "  --vram-reserve-mb <mb>     OS compositor VRAM safety buffer (default: 350)\n"
            << "  --max-vram-mb <mb>         Enforce strict VRAM slab ceiling (0 = auto)\n"
            << "  --device <id>              CUDA GPU device index (default: 0)\n"
            << "  --clear-cache              Delete quantized .bdq SSD cache files & exit\n"
            << "  --no-disk-cache            Skip writing/reading .bdq SSD cache files\n"
            << "  --help, -h                 Show this help message\n";
}

}  // namespace

int main(int argc, char** argv) {
  betterdiff::server::ServerConfig srv_cfg;
  betterdiff::pipelines::GenerationRequest cli_req;
  betterdiff::pipelines::UpscaleRequest cli_up_req;
  bool cli_denoise_set = false;
  std::string cli_out_png;
  size_t vram_reserve_mb = 350;
  size_t max_vram_mb = 0;
  int device_id = 0;
  bool serve_explicit = false;
  bool clear_cache = false;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next_val = [&]() -> std::string {
      if (i + 1 >= argc) {
        throw std::runtime_error("Missing value for argument: " + arg);
      }
      return argv[++i];
    };

    if (arg == "--help" || arg == "-h") {
      PrintUsage(argv[0]);
      return 0;
    } else if (arg == "--model" || arg == "-m") {
      cli_req.model_path = srv_cfg.default_model_path = next_val();
    } else if (arg == "--vae") {
      cli_req.vae_path = srv_cfg.default_vae_path = next_val();
    } else if (arg == "--clip-l") {
      cli_req.clip_l_path = srv_cfg.default_clip_l_path = next_val();
    } else if (arg == "--clip-g") {
      cli_req.clip_g_path = srv_cfg.default_clip_g_path = next_val();
    } else if (arg == "--t5xxl" || arg == "--umt5") {
      cli_req.t5_path = srv_cfg.default_t5_path = next_val();
    } else if (arg == "--qwen-vl") {
      cli_req.qwen_vl_path = srv_cfg.default_qwen_vl_path = next_val();
    } else if (arg == "--system-prompt") {
      cli_req.system_prompt = next_val();
    } else if (arg == "--raw-prompt") {
      cli_req.raw_prompt = true;
    } else if (arg == "--lora") {
      std::string lv = next_val();
      size_t col = lv.rfind(':');
      if (col != std::string::npos && col > 1) {
        try {
          float str = std::stof(lv.substr(col + 1));
          lv = lv.substr(0, col);
          cli_req.extra_loras.push_back({lv, str});
          continue;
        } catch (...) {
        }
      }
      if (cli_req.lora_path.empty()) {
        cli_req.lora_path = lv;
      } else {
        cli_req.extra_loras.push_back({lv, cli_req.lora_strength});
      }
    } else if (arg == "--lora-strength") {
      cli_req.lora_strength = std::stof(next_val());
    } else if (arg == "--quant") {
      cli_req.quant_mode = betterdiff::pipelines::ParseQuantMode(next_val());
    } else if (arg == "--v-pred") {
      cli_req.prediction_type = betterdiff::pipelines::PredictionType::V_PRED;
    } else if (arg == "--ztsnr") {
      cli_req.zero_terminal_snr = 1;
    } else if (arg == "--frames") {
      cli_req.num_frames = std::max(1, std::stoi(next_val()));
    } else if (arg == "--fps") {
      cli_req.fps = std::max(1, std::stoi(next_val()));
    } else if (arg == "--shift") {
      cli_req.flow_shift = std::stof(next_val());
    } else if (arg == "--out-video") {
      cli_req.out_video_path = next_val();
    } else if (arg == "--cfg-zero") {
      cli_req.cfg_zero_last_steps = true;
    } else if (arg == "--init-image") {
      cli_req.init_image_path = next_val();
    } else if (arg == "--mask-image") {
      cli_req.mask_image_path = next_val();
    } else if (arg == "--denoise") {
      cli_req.denoise_strength = std::stof(next_val());
      cli_denoise_set = true;
    } else if (arg == "--hires-fix") {
      cli_req.hires_fix = true;
    } else if (arg == "--hires-scale") {
      cli_req.hires_scale = std::stof(next_val());
    } else if (arg == "--hires-steps") {
      cli_req.hires_steps = std::stoi(next_val());
    } else if (arg == "--hires-denoise") {
      cli_req.hires_denoise = std::stof(next_val());
    } else if (arg == "--upscale") {
      cli_up_req.src_image_path = next_val();
    } else if (arg == "--upscale-mode") {
      std::string m = next_val();
      cli_up_req.mode = (m == "detail" || m == "detail_inject")
                            ? betterdiff::pipelines::UpscaleMode::DETAIL_INJECT
                            : betterdiff::pipelines::UpscaleMode::CLEAN_FAST;
    } else if (arg == "--upscale-method") {
      std::string m = next_val();
      if (m == "lanczos3_ar") cli_up_req.clean_method = betterdiff::pipelines::CleanUpscaleMethod::LANCZOS3_AR;
      else if (m == "bicubic") cli_up_req.clean_method = betterdiff::pipelines::CleanUpscaleMethod::BICUBIC;
      else if (m == "neural" || m == "neural_sr") cli_up_req.clean_method = betterdiff::pipelines::CleanUpscaleMethod::NEURAL_SR;
      else cli_up_req.clean_method = betterdiff::pipelines::CleanUpscaleMethod::LANCZOS3_CAS;
    } else if (arg == "--upscale-model") {
      cli_up_req.upscaler_model_path = next_val();
      cli_up_req.clean_method = betterdiff::pipelines::CleanUpscaleMethod::NEURAL_SR;
    } else if (arg == "--upscale-scale") {
      cli_up_req.scale = std::stof(next_val());
    } else if (arg == "--sharpen") {
      cli_up_req.sharpen = std::stof(next_val());
    } else if (arg == "--tile-size") {
      cli_up_req.tile_size = std::stoi(next_val());
    } else if (arg == "--tile-overlap") {
      cli_up_req.tile_overlap = std::stoi(next_val());
    } else if (arg == "--detail-daemon") {
      cli_up_req.detail_daemon = std::stof(next_val());
    } else if (arg == "--wavelet-lock") {
      cli_up_req.wavelet_lock = std::stof(next_val());
    } else if (arg == "--rna-strength") {
      cli_up_req.rna_strength = std::stof(next_val());
    } else if (arg == "--seam-fix") {
      cli_up_req.seam_fix = true;
    } else if (arg == "--models-dir") {
      srv_cfg.models_dir = next_val();
      serve_explicit = true;
    } else if (arg == "--output-dir") {
      srv_cfg.output_dir = next_val();
    } else if (arg == "--output" || arg == "-o") {
      cli_out_png = next_val();
    } else if (arg == "--prompt" || arg == "-p") {
      cli_req.prompt = next_val();
    } else if (arg == "--negative" || arg == "-n") {
      cli_req.negative_prompt = next_val();
    } else if (arg == "--width" || arg == "-W") {
      cli_req.width = std::stoi(next_val());
    } else if (arg == "--height" || arg == "-H") {
      cli_req.height = std::stoi(next_val());
    } else if (arg == "--steps") {
      cli_req.steps = std::stoi(next_val());
    } else if (arg == "--cfg") {
      cli_req.cfg_scale = std::stof(next_val());
    } else if (arg == "--sampler") {
      cli_req.sampler = betterdiff::pipelines::ParseSamplerName(next_val());
    } else if (arg == "--seed" || arg == "-s") {
      cli_req.seed = std::stoll(next_val());
    } else if (arg == "--clip-skip") {
      cli_req.clip_skip = std::stoi(next_val());
    } else if (arg == "--teacache") {
      cli_req.enable_teacache = true;
    } else if (arg == "--teacache-thresh") {
      cli_req.teacache_thresh = std::stof(next_val());
    } else if (arg == "--host") {
      srv_cfg.host = next_val();
    } else if (arg == "--port") {
      srv_cfg.port = static_cast<uint16_t>(std::stoi(next_val()));
      serve_explicit = true;
    } else if (arg == "--serve") {
      serve_explicit = true;
    } else if (arg == "--idle-unload-sec") {
      srv_cfg.idle_unload_sec = static_cast<uint32_t>(std::stoul(next_val()));
    } else if (arg == "--vram-reserve-mb") {
      vram_reserve_mb = static_cast<size_t>(std::stoull(next_val()));
    } else if (arg == "--max-vram-mb") {
      max_vram_mb = static_cast<size_t>(std::stoull(next_val()));
    } else if (arg == "--device") {
      device_id = std::stoi(next_val());
    } else if (arg == "--clear-cache") {
      clear_cache = true;
    } else if (arg == "--no-disk-cache") {
#if defined(_WIN32)
      _putenv_s("BETTERDIFF_NO_DISK_CACHE", "1");
#else
      setenv("BETTERDIFF_NO_DISK_CACHE", "1", 1);
#endif
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      PrintUsage(argv[0]);
      return 1;
    }
  }

  if (clear_cache) {
    const auto st = betterdiff::cuda::PingPongStreamer::clear_bdq_cache();
    std::cout << "[betterdiff] Cleared " << st.file_count << " .bdq cache file(s) ("
              << std::fixed << std::setprecision(1)
              << (static_cast<double>(st.total_bytes) / (1024.0 * 1024.0))
              << " MB freed) in " << betterdiff::cuda::PingPongStreamer::bdq_cache_dir()
              << "\n";
    if (!serve_explicit && cli_out_png.empty() && cli_req.out_video_path.empty() &&
        cli_up_req.src_image_path.empty() && cli_req.model_path.empty()) {
      return 0;
    }
  }

  try {
    betterdiff::core::VramArena::Config vcfg;
    vcfg.device_id = device_id;
    vcfg.os_reserve_bytes = vram_reserve_mb * 1024ULL * 1024ULL;
    vcfg.max_cap_bytes = max_vram_mb * 1024ULL * 1024ULL;

    betterdiff::core::VramArena vram(vcfg);
    betterdiff::core::PinnedHostArena pinned;
    betterdiff::core::ContextGuard guard(&vram, &pinned, /*reset_device_on_exit=*/true);
    betterdiff::cuda::CudaContext ctx(device_id);

    const auto snap = betterdiff::core::TelemetryMonitor::instance().sample(device_id);
    std::cout << "[betterdiff] GPU: " << snap.gpu_name << " (sm_" << ctx.sm_version() << ") | "
              << std::fixed << std::setprecision(2) << snap.vram_total_gb << " GB Total VRAM\n";

    // Headless Upscale CLI Mode when --upscale <in.png> and -o <out.png> are provided
    if (!cli_up_req.src_image_path.empty() && !cli_out_png.empty() && !serve_explicit) {
      cli_up_req.base_gen = cli_req;
      if (cli_denoise_set) cli_up_req.denoise_strength = cli_req.denoise_strength;
      betterdiff::pipelines::UpscalePipeline upscaler(ctx, vram, pinned);
      auto ures = upscaler.execute(
          cli_up_req, nullptr, nullptr, [](const betterdiff::pipelines::UpscaleProgress& up) {
            std::cout << "\r[betterdiff] Upscale Tile " << up.tile_index << "/" << up.total_tiles
                      << " Step " << up.step << "/" << up.total_steps << std::flush;
          });
      std::cout << "\n";
      if (!ures.success) {
        std::cerr << "[betterdiff] Upscale failed: " << ures.error_message << "\n";
        return 1;
      }
      if (fs::path(cli_out_png).has_parent_path()) {
        fs::create_directories(fs::path(cli_out_png).parent_path());
      }
      betterdiff::server::PngEncoder::write_rgb8_to_file(cli_out_png, ures.rgb8.data(), ures.width,
                                                         ures.height);
      std::cout << "[betterdiff] Upscaled " << cli_out_png << " (" << ures.width << "x"
                << ures.height << ", " << ures.tiles_processed << " tiles) in " << std::fixed
                << std::setprecision(1) << ures.total_ms << " ms [PeakArena="
                << (ures.peak_vram_arena_bytes / (1024 * 1024)) << " MB]\n";
      return 0;
    }

    // Headless Single-Shot CLI Mode when -o / --out-video is provided without --serve
    if ((!cli_out_png.empty() || !cli_req.out_video_path.empty()) && !serve_explicit) {
      if (cli_req.model_path.empty()) {
        std::cerr << "[betterdiff] Error: --model <checkpoint> is required with -o / --out-video\n";
        return 1;
      }

      betterdiff::formats::ModelTensorStore store;
      store.add_file(cli_req.model_path);
      const auto info =
          betterdiff::formats::ModelInspector::inspect_tensors(store.tensors(), cli_req.model_path);
      std::cout << "[betterdiff] Loaded " << info.filename << " " << info.display_tag << " ("
                << info.tensor_count << " tensors)\n";

      betterdiff::formats::ModelTensorStore lora_store;
      const betterdiff::formats::ModelTensorStore* lora_ptr = nullptr;
      if (!cli_req.lora_path.empty()) {
        lora_store.add_file(cli_req.lora_path);
        lora_ptr = &lora_store;
      }

      auto pipe = betterdiff::pipelines::CreatePipelineForArch(info.arch, ctx, vram, pinned);
      auto res = pipe->execute(
          store, lora_ptr, cli_req, [](const betterdiff::pipelines::StepProgress& p) {
            std::cout << "\r[betterdiff] Step " << p.step << "/" << p.total_steps << " ("
                      << std::fixed << std::setprecision(2) << p.iterations_per_sec << " it/s)"
                      << (p.teacache_skipped ? " [TeaCache skip]" : "               ")
                      << std::flush;
          });
      std::cout << "\n";

      if (!res.success) {
        std::cerr << "[betterdiff] Generation failed: " << res.error_message << "\n";
        return 1;
      }

      betterdiff::server::PngMetadata meta;
      meta.prompt = cli_req.prompt;
      meta.negative_prompt = cli_req.negative_prompt;
      meta.sampler = betterdiff::pipelines::SamplerToString(cli_req.sampler);
      meta.model_name = info.filename;
      meta.steps = cli_req.steps;
      meta.cfg_scale = cli_req.cfg_scale;
      meta.seed = res.resolved_seed;
      meta.width = res.width;
      meta.height = res.height;
      meta.teacache = cli_req.enable_teacache;

      if (!cli_out_png.empty()) {
        if (fs::path(cli_out_png).has_parent_path()) {
          fs::create_directories(fs::path(cli_out_png).parent_path());
        }
        if (!betterdiff::server::PngEncoder::write_rgb8_to_file(cli_out_png, res.rgb8.data(),
                                                                res.width, res.height, &meta)) {
          std::cerr << "[betterdiff] Failed to write PNG output to: " << cli_out_png << "\n";
          return 1;
        }
      }

      std::cout << "[betterdiff] Saved "
                << (!res.video_mp4_path.empty() ? res.video_mp4_path : cli_out_png)
                << " (" << res.width << "x" << res.height
                << (res.video_frame_count > 0
                        ? (", " + std::to_string(res.video_frame_count) + " frames")
                        : "")
                << ") in " << std::fixed << std::setprecision(1) << res.total_ms
                << " ms [Stage1=" << res.stage1_encode_ms << "ms, Stage2=" << res.stage2_denoise_ms
                << "ms (" << std::setprecision(2) << res.avg_it_per_sec
                << " it/s), Stage3=" << std::setprecision(1) << res.stage3_vae_ms
                << "ms, PeakArena=" << (res.peak_vram_arena_bytes / (1024 * 1024)) << " MB"
                << (res.adapted_layers_count > 0
                        ? (", AdaptedLayers=" + std::to_string(res.adapted_layers_count))
                        : "")
                << "]\n";

      store.close_all();
      lora_store.close_all();
      return 0;
    }

    // Studio Web UI + A1111 REST + 10 Hz WebSocket Server Mode
    if (srv_cfg.models_dir.empty()) {
      if (!srv_cfg.default_model_path.empty()) {
        srv_cfg.models_dir = fs::path(srv_cfg.default_model_path).parent_path().string();
      } else {
        srv_cfg.models_dir = "./models";
      }
    }
    if (srv_cfg.output_dir.empty()) {
      srv_cfg.output_dir = "./outputs";
    }
    std::error_code ec;
    fs::create_directories(srv_cfg.models_dir, ec);
    fs::create_directories(srv_cfg.output_dir, ec);

    betterdiff::server::HttpWsServer server(srv_cfg, ctx, vram, pinned);
    server.start();
    const std::string display_host = (srv_cfg.host == "0.0.0.0") ? "localhost" : srv_cfg.host;
    std::cout << "[betterdiff] Studio UI & REST/WS API listening at http://" << display_host << ":"
              << server.bound_port() << " (models: " << srv_cfg.models_dir
              << ", outputs: " << srv_cfg.output_dir << ")\n"
              << "[betterdiff] Idle auto-unload: " << srv_cfg.idle_unload_sec
              << "s | Press Ctrl+C for zero-leak shutdown.\n";
    server.run_blocking();
  } catch (const std::exception& ex) {
    std::cerr << "[betterdiff] Fatal error: " << ex.what() << "\n";
    return 1;
  }
  return 0;
}
