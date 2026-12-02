#include "betterdiff/core/arena.hpp"
#include "betterdiff/core/lifecycle.hpp"
#include "betterdiff/cuda/cuda_context.cuh"
#include "betterdiff/cuda/kernels_norms_acts.cuh"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/formats/gguf_parser.hpp"
#include "betterdiff/formats/model_inspector.hpp"
#include "betterdiff/pipelines/pipeline_base.hpp"
#include "betterdiff/server/http_ws_server.hpp"

#include <arpa/inet.h>
#include <csignal>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

#define BD_CHECK(cond, msg)                                                                   \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << std::endl;  \
      return 1;                                                                               \
    }                                                                                         \
  } while (0)

namespace {

// Builds a complete, mathematically valid 3-stage FLUX.1 Q4_K GGUF checkpoint on disk
// (including CLIP-L, T5-XXL, Double-Stream + Single-Stream MMDiT blocks, and 16-ch KL-VAE)
// so we can verify end-to-end 3-stage Ping-Pong execution, TeaCache, HTTP /api/unload, and SIGINT!
void WriteSyntheticFlux3StageGguf(const std::string& path) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.04f, 0.04f);

  struct OwnedTensor {
    std::string name;
    betterdiff::formats::WeightDType dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };
  std::vector<OwnedTensor> owned;

  auto add_f32 = [&](const std::string& name, const std::vector<int64_t>& shape, float init_scale,
                     bool ones = false) {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    std::vector<float> buf(static_cast<size_t>(n));
    for (float& v : buf) v = ones ? 1.0f : (dist(rng) * init_scale);
    OwnedTensor ot{name, betterdiff::formats::WeightDType::F32, shape,
                   std::vector<uint8_t>(buf.size() * sizeof(float))};
    std::memcpy(ot.bytes.data(), buf.data(), ot.bytes.size());
    owned.push_back(std::move(ot));
  };

  auto add_q4k = [&](const std::string& name, int64_t rows, int64_t cols_mult256) {
    std::vector<float> f(static_cast<size_t>(rows * cols_mult256));
    for (float& v : f) v = dist(rng);
    const size_t nblocks = static_cast<size_t>(rows * (cols_mult256 / 256));
    std::vector<betterdiff::cuda::BlockQ4_K> qb(nblocks);
    for (int64_t r = 0; r < rows; ++r) {
      betterdiff::cuda::QuantizeRowQ4_K(f.data() + r * cols_mult256,
                                        qb.data() + r * (cols_mult256 / 256), cols_mult256);
    }
    OwnedTensor ot{name,
                   betterdiff::formats::WeightDType::Q4_K,
                   {rows, cols_mult256},
                   std::vector<uint8_t>(qb.size() * sizeof(betterdiff::cuda::BlockQ4_K))};
    std::memcpy(ot.bytes.data(), qb.data(), ot.bytes.size());
    owned.push_back(std::move(ot));
  };

  // --- Stage 1A: CLIP-L (D=768, 2 layers) ---
  add_f32("text_model.embeddings.token_embedding.weight", {49408, 768}, 0.02f);
  add_f32("text_model.embeddings.position_embedding.weight", {77, 768}, 0.02f);
  for (int l = 0; l < 2; ++l) {
    const std::string lp = "text_model.encoder.layers." + std::to_string(l);
    add_f32(lp + ".layer_norm1.weight", {768}, 1.0f, true);
    add_f32(lp + ".layer_norm1.bias", {768}, 0.0f);
    add_q4k(lp + ".self_attn.q_proj.weight", 768, 768);
    add_f32(lp + ".self_attn.q_proj.bias", {768}, 0.0f);
    add_q4k(lp + ".self_attn.k_proj.weight", 768, 768);
    add_f32(lp + ".self_attn.k_proj.bias", {768}, 0.0f);
    add_q4k(lp + ".self_attn.v_proj.weight", 768, 768);
    add_f32(lp + ".self_attn.v_proj.bias", {768}, 0.0f);
    add_q4k(lp + ".self_attn.out_proj.weight", 768, 768);
    add_f32(lp + ".self_attn.out_proj.bias", {768}, 0.0f);
    add_f32(lp + ".layer_norm2.weight", {768}, 1.0f, true);
    add_f32(lp + ".layer_norm2.bias", {768}, 0.0f);
    add_q4k(lp + ".mlp.fc1.weight", 3072, 768);
    add_f32(lp + ".mlp.fc1.bias", {3072}, 0.0f);
    add_q4k(lp + ".mlp.fc2.weight", 768, 3072);
    add_f32(lp + ".mlp.fc2.bias", {768}, 0.0f);
  }
  add_f32("text_model.final_layer_norm.weight", {768}, 1.0f, true);
  add_f32("text_model.final_layer_norm.bias", {768}, 0.0f);

  // --- Stage 1B: T5 Encoder (D=512, 2 layers) ---
  add_f32("shared.weight", {512, 512}, 0.02f);
  for (int l = 0; l < 2; ++l) {
    const std::string tp = "encoder.block." + std::to_string(l);
    add_f32(tp + ".layer.0.layer_norm.weight", {512}, 1.0f, true);
    add_q4k(tp + ".layer.0.SelfAttention.q.weight", 512, 512);
    add_q4k(tp + ".layer.0.SelfAttention.k.weight", 512, 512);
    add_q4k(tp + ".layer.0.SelfAttention.v.weight", 512, 512);
    add_q4k(tp + ".layer.0.SelfAttention.o.weight", 512, 512);
    add_f32(tp + ".layer.1.layer_norm.weight", {512}, 1.0f, true);
    add_q4k(tp + ".layer.1.DenseReluDense.wi_0.weight", 1024, 512);
    add_q4k(tp + ".layer.1.DenseReluDense.wi_1.weight", 1024, 512);
    add_q4k(tp + ".layer.1.DenseReluDense.wo.weight", 512, 1024);
  }
  add_f32("encoder.final_layer_norm.weight", {512}, 1.0f, true);

  // --- Stage 2: FLUX.1 MMDiT (D=512, 3 double_blocks + 3 single_blocks in Q4_K) ---
  const int D = 512;
  add_f32("img_in.weight", {D, 64}, 0.05f);
  add_f32("img_in.bias", {D}, 0.0f);
  add_q4k("txt_in.weight", D, 512);
  add_f32("txt_in.bias", {D}, 0.0f);

  add_q4k("time_in.in_layer.weight", D, 256);
  add_f32("time_in.in_layer.bias", {D}, 0.0f);
  add_q4k("time_in.out_layer.weight", D, D);
  add_f32("time_in.out_layer.bias", {D}, 0.0f);

  add_q4k("vector_in.in_layer.weight", D, 768);
  add_f32("vector_in.in_layer.bias", {D}, 0.0f);
  add_q4k("vector_in.out_layer.weight", D, D);
  add_f32("vector_in.out_layer.bias", {D}, 0.0f);

  add_q4k("guidance_in.in_layer.weight", D, 256);
  add_f32("guidance_in.in_layer.bias", {D}, 0.0f);
  add_q4k("guidance_in.out_layer.weight", D, D);
  add_f32("guidance_in.out_layer.bias", {D}, 0.0f);

  for (int i = 0; i < 3; ++i) {
    const std::string bp = "double_blocks." + std::to_string(i);
    add_q4k(bp + ".img_mod.lin.weight", 6 * D, D);
    add_f32(bp + ".img_mod.lin.bias", {6 * D}, 0.0f);
    add_q4k(bp + ".img_attn.qkv.weight", 3 * D, D);
    add_f32(bp + ".img_attn.qkv.bias", {3 * D}, 0.0f);
    add_f32(bp + ".img_attn.norm.query_norm.scale", {128}, 1.0f, true);
    add_f32(bp + ".img_attn.norm.key_norm.scale", {128}, 1.0f, true);
    add_q4k(bp + ".img_attn.proj.weight", D, D);
    add_f32(bp + ".img_attn.proj.bias", {D}, 0.0f);
    add_q4k(bp + ".img_mlp.0.weight", 2 * D, D);
    add_f32(bp + ".img_mlp.0.bias", {2 * D}, 0.0f);
    add_q4k(bp + ".img_mlp.2.weight", D, 2 * D);
    add_f32(bp + ".img_mlp.2.bias", {D}, 0.0f);

    add_q4k(bp + ".txt_mod.lin.weight", 6 * D, D);
    add_f32(bp + ".txt_mod.lin.bias", {6 * D}, 0.0f);
    add_q4k(bp + ".txt_attn.qkv.weight", 3 * D, D);
    add_f32(bp + ".txt_attn.qkv.bias", {3 * D}, 0.0f);
    add_f32(bp + ".txt_attn.norm.query_norm.scale", {128}, 1.0f, true);
    add_f32(bp + ".txt_attn.norm.key_norm.scale", {128}, 1.0f, true);
    add_q4k(bp + ".txt_attn.proj.weight", D, D);
    add_f32(bp + ".txt_attn.proj.bias", {D}, 0.0f);
    add_q4k(bp + ".txt_mlp.0.weight", 2 * D, D);
    add_f32(bp + ".txt_mlp.0.bias", {2 * D}, 0.0f);
    add_q4k(bp + ".txt_mlp.2.weight", D, 2 * D);
    add_f32(bp + ".txt_mlp.2.bias", {D}, 0.0f);
  }

  for (int i = 0; i < 3; ++i) {
    const std::string sp = "single_blocks." + std::to_string(i);
    add_q4k(sp + ".modulation.lin.weight", 3 * D, D);
    add_f32(sp + ".modulation.lin.bias", {3 * D}, 0.0f);
    add_q4k(sp + ".linear1.weight", 5 * D, D);
    add_f32(sp + ".linear1.bias", {5 * D}, 0.0f);
    add_q4k(sp + ".linear2.weight", D, 3 * D);
    add_f32(sp + ".linear2.bias", {D}, 0.0f);
    add_f32(sp + ".norm.query_norm.scale", {128}, 1.0f, true);
    add_f32(sp + ".norm.key_norm.scale", {128}, 1.0f, true);
  }

  add_q4k("final_layer.adaLN_modulation.1.weight", 2 * D, D);
  add_f32("final_layer.adaLN_modulation.1.bias", {2 * D}, 0.0f);
  add_q4k("final_layer.linear.weight", 64, D);
  add_f32("final_layer.linear.bias", {64}, 0.0f);

  // --- Stage 3: 16-Channel KL-VAE Decoder (compact channels 64 -> 64 -> 64 -> 32 -> 32) ---
  auto add_vae_res = [&](const std::string& p, int ci, int co) {
    add_f32(p + ".norm1.weight", {ci}, 1.0f, true);
    add_f32(p + ".norm1.bias", {ci}, 0.0f);
    add_f32(p + ".conv1.weight", {co, ci, 3, 3}, 0.02f);
    add_f32(p + ".conv1.bias", {co}, 0.0f);
    add_f32(p + ".norm2.weight", {co}, 1.0f, true);
    add_f32(p + ".norm2.bias", {co}, 0.0f);
    add_f32(p + ".conv2.weight", {co, co, 3, 3}, 0.02f);
    add_f32(p + ".conv2.bias", {co}, 0.0f);
    if (ci != co) {
      add_f32(p + ".nin_shortcut.weight", {co, ci, 1, 1}, 0.02f);
      add_f32(p + ".nin_shortcut.bias", {co}, 0.0f);
    }
  };

  add_f32("decoder.conv_in.weight", {64, 16, 3, 3}, 0.05f);
  add_f32("decoder.conv_in.bias", {64}, 0.0f);
  add_vae_res("decoder.mid.block_1", 64, 64);
  add_f32("decoder.mid.attn_1.norm.weight", {64}, 1.0f, true);
  add_f32("decoder.mid.attn_1.norm.bias", {64}, 0.0f);
  add_f32("decoder.mid.attn_1.q.weight", {64, 64, 1, 1}, 0.05f);
  add_f32("decoder.mid.attn_1.q.bias", {64}, 0.0f);
  add_f32("decoder.mid.attn_1.k.weight", {64, 64, 1, 1}, 0.05f);
  add_f32("decoder.mid.attn_1.k.bias", {64}, 0.0f);
  add_f32("decoder.mid.attn_1.v.weight", {64, 64, 1, 1}, 0.05f);
  add_f32("decoder.mid.attn_1.v.bias", {64}, 0.0f);
  add_f32("decoder.mid.attn_1.proj_out.weight", {64, 64, 1, 1}, 0.05f);
  add_f32("decoder.mid.attn_1.proj_out.bias", {64}, 0.0f);
  add_vae_res("decoder.mid.block_2", 64, 64);

  const int stage_ci[4] = {64, 64, 64, 32};
  const int stage_co[4] = {64, 64, 32, 32};
  for (int s = 0; s < 4; ++s) {
    const std::string up = "decoder.up." + std::to_string(3 - s);
    add_vae_res(up + ".block.0", stage_ci[s], stage_co[s]);
    add_vae_res(up + ".block.1", stage_co[s], stage_co[s]);
    add_vae_res(up + ".block.2", stage_co[s], stage_co[s]);
    if (s < 3) {
      add_f32(up + ".upsample.conv.weight", {stage_co[s], stage_co[s], 3, 3}, 0.02f);
      add_f32(up + ".upsample.conv.bias", {stage_co[s]}, 0.0f);
    }
  }
  add_f32("decoder.norm_out.weight", {32}, 1.0f, true);
  add_f32("decoder.norm_out.bias", {32}, 0.0f);
  add_f32("decoder.conv_out.weight", {3, 32, 3, 3}, 0.05f);
  add_f32("decoder.conv_out.bias", {3}, 0.0f);

  std::vector<betterdiff::formats::GgufParser::RawTensorWrite> raw_writes;
  raw_writes.reserve(owned.size());
  for (const auto& ot : owned) {
    raw_writes.push_back({ot.name, ot.dtype, ot.shape, ot.bytes.data(), ot.bytes.size()});
  }
  betterdiff::formats::GgufParser::write_gguf_v3(path, {{"general.architecture", "flux"}},
                                                 raw_writes);
}

std::string SendHttpSimple(uint16_t port, const std::string& method, const std::string& path,
                           const std::string& json_body = "") {
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(fd);
    return "";
  }
  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1\r\n"
      << "Content-Type: application/json\r\n"
      << "Content-Length: " << json_body.size() << "\r\n"
      << "Connection: close\r\n\r\n"
      << json_body;
  const std::string s = req.str();
  ::send(fd, s.data(), s.size(), 0);

  std::string resp;
  char buf[4096];
  for (;;) {
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return resp;
}

}  // namespace

int main() {
  // Record exact pre-load free VRAM baseline!
  BD_CUDA_CHECK(cudaSetDevice(0));
  BD_CUDA_CHECK(cudaFree(nullptr));
  BD_CUDA_CHECK(cudaDeviceSynchronize());

  size_t baseline_free = 0, total_vram = 0;
  BD_CUDA_CHECK(cudaMemGetInfo(&baseline_free, &total_vram));
  std::cout << "[Baseline] Pre-load CUDA free VRAM = " << baseline_free << " bytes ("
            << (baseline_free / (1024 * 1024)) << " MB / " << (total_vram / (1024 * 1024))
            << " MB)\n";

  const fs::path tmp_dir = fs::temp_directory_path() / "betterdiff_unit_e2e";
  fs::create_directories(tmp_dir);
  const std::string gguf_path = (tmp_dir / "flux_3stage_q4k.gguf").string();
  WriteSyntheticFlux3StageGguf(gguf_path);

  // ==========================================================================
  // 1. End-to-End 3-Stage Ping-Pong Execution within Strict 3.6 GB VRAM Ceiling
  // ==========================================================================
  {
    betterdiff::core::VramArena::Config vcfg;
    vcfg.device_id = 0;
    vcfg.max_cap_bytes = 3686ULL * 1024ULL * 1024ULL;  // Strict 3.60 GB VRAM ceiling!

    betterdiff::core::VramArena vram(vcfg);
    betterdiff::core::PinnedHostArena pinned;
    betterdiff::core::ContextGuard guard(&vram, &pinned, false);
    betterdiff::cuda::CudaContext ctx(0);

    betterdiff::formats::ModelTensorStore store;
    store.add_file(gguf_path);
    auto insp = betterdiff::formats::ModelInspector::inspect_tensors(store.tensors(), gguf_path);
    BD_CHECK(insp.arch == betterdiff::formats::ModelArch::FLUX_1, "Expected FLUX.1 architecture");

    auto pipe = betterdiff::pipelines::CreatePipelineForArch(insp.arch, ctx, vram, pinned);

    betterdiff::pipelines::GenerationRequest req;
    req.model_path = gguf_path;
    req.prompt = "futuristic neon skyline at dusk";
    req.width = 256;
    req.height = 256;
    req.steps = 10;
    req.cfg_scale = 3.5f;
    req.seed = 42;
    req.sampler = betterdiff::pipelines::SamplerType::FLOWMATCH_EULER;
    req.enable_teacache = true;
    req.teacache_thresh = 0.75f;
    req.force_ping_pong = true;  // Forces double-buffered Slot_A/Slot_B async PCIe streaming!

    auto res1 = pipe->execute(store, nullptr, req);
    BD_CHECK(res1.success, "End-to-end 3-stage FLUX Ping-Pong execution failed: " +
                               res1.error_message);
    BD_CHECK(res1.rgb8.size() == 256 * 256 * 3, "Decoded RGB8 dimensions mismatch");
    BD_CHECK(res1.pcie_streamed_bytes > 0, "Expected non-zero async PCIe ping-pong streamed bytes");
    BD_CHECK(res1.teacache_skipped_steps > 0, "Expected TeaCache adaptive step skips > 0");
    BD_CHECK(res1.peak_vram_arena_bytes <= vcfg.max_cap_bytes,
             "Peak VramArena exceeded 3.6 GB ceiling!");
    BD_CHECK(vram.malloc_call_count() == 1,
             "Expected exactly 1 cudaMalloc for master slab!");

    // Second generation with tweaked seed: verify Prompt Embedding Cache hit (0ms Stage 1) and
    // STILL only 1 cudaMalloc call across multi-image generation!
    req.seed = 99;
    auto res2 = pipe->execute(store, nullptr, req);
    BD_CHECK(res2.success, "Second warm generation failed");
    BD_CHECK(res2.prompt_cache_hit, "Expected PromptEmbeddingCache hit on second run");
    BD_CHECK(vram.malloc_call_count() == 1,
             "Zero cudaMalloc calls permitted inside generation loop!");
    std::cout << "[Pass] 3-Stage Ping-Pong E2E: streamed="
              << (res1.pcie_streamed_bytes / 1024) << " KB, TeaCache skips="
              << res1.teacache_skipped_steps
              << ", peak_arena=" << (res1.peak_vram_arena_bytes / (1024 * 1024))
              << " MB, cudaMalloc_count=" << vram.malloc_call_count() << "\n";

    // ========================================================================
    // 2. Test HTTP Server Multi-Image Generation + POST /api/unload Byte-Exact VRAM Restoration
    // ========================================================================
    store.close_all();
    betterdiff::server::ServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;  // Ephemeral OS port
    scfg.default_model_path = gguf_path;
    scfg.idle_unload_sec = 0;

    betterdiff::server::HttpWsServer srv(scfg, ctx, vram, pinned);
    srv.start();
    const uint16_t port = srv.bound_port();
    BD_CHECK(port > 0, "Failed to bind ephemeral HTTP port");

    const std::string gen_resp = SendHttpSimple(
        port, "POST", "/sdapi/v1/txt2img",
        "{\"prompt\":\"cyberpunk alley\",\"width\":128,\"height\":128,\"steps\":3,\"seed\":7}");
    BD_CHECK(gen_resp.find("\"images\":[\"") != std::string::npos,
             "POST /sdapi/v1/txt2img did not return base64 PNG image");

    const std::string unload_resp = SendHttpSimple(port, "POST", "/api/unload", "{}");
    BD_CHECK(unload_resp.find("\"vram_purged\":true") != std::string::npos,
             "POST /api/unload failed");

    // Re-query CUDA free VRAM after POST /api/unload (re-establishing minimal primary context to
    // call cudaMemGetInfo) AND verify server STILL generates a fresh image cleanly AFTER unload!
    BD_CUDA_CHECK(cudaSetDevice(0));
    BD_CUDA_CHECK(cudaFree(nullptr));
    size_t after_unload_free = 0, dummy_tot = 0;
    BD_CUDA_CHECK(cudaMemGetInfo(&after_unload_free, &dummy_tot));
    std::cout << "[VRAM Check] Pre-load Baseline=" << baseline_free
              << " B, After POST /api/unload=" << after_unload_free << " B\n";
    BD_CHECK(after_unload_free >= baseline_free,
             "Residual VRAM leaked after POST /api/unload!");

    // Verify seamless re-load & generation AFTER POST /api/unload!
    const std::string regen_resp = SendHttpSimple(
        port, "POST", "/sdapi/v1/txt2img",
        "{\"prompt\":\"sunrise ocean\",\"width\":128,\"height\":128,\"steps\":2,\"seed\":11}");
    BD_CHECK(regen_resp.find("\"images\":[\"") != std::string::npos,
             "Generation after POST /api/unload failed!");

    srv.stop();
  }

  BD_CUDA_CHECK(cudaSetDevice(0));
  BD_CUDA_CHECK(cudaFree(nullptr));
  size_t after_scope_free = 0, dummy_tot_scope = 0;
  BD_CUDA_CHECK(cudaMemGetInfo(&after_scope_free, &dummy_tot_scope));
  std::cout << "[VRAM Check] Pre-context Baseline=" << baseline_free
            << " B, After Context Teardown=" << after_scope_free << " B\n";
  BD_CHECK(after_scope_free >= baseline_free, "Residual VRAM leaked after CudaContext teardown!");

  // ==========================================================================
  // 3. Test SIGINT Child Process Hard Teardown & Byte-for-Byte VRAM Restoration
  // ==========================================================================
  {
    pid_t pid = ::fork();
    BD_CHECK(pid >= 0, "fork() failed");
    if (pid == 0) {
      // Launch actual `betterdiff` binary in server mode
      ::execl(BETTERDIFF_BIN_PATH, BETTERDIFF_BIN_PATH, "--model", gguf_path.c_str(), "--host",
              "127.0.0.1", "--port", "18971", nullptr);
      std::_Exit(127);
    }

    // Wait for child server to listen, trigger a generation so its master VRAM slab is allocated,
    // then send SIGINT and verify clean 0-leak exit!
    bool ready = false;
    for (int attempt = 0; attempt < 30; ++attempt) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      std::string st = SendHttpSimple(18971, "GET", "/api/status");
      if (st.find("\"telemetry\"") != std::string::npos) {
        ready = true;
        break;
      }
    }
    BD_CHECK(ready, "Child betterdiff server failed to start");

    std::string r = SendHttpSimple(
        18971, "POST", "/api/generate",
        "{\"prompt\":\"mountain lake\",\"width\":128,\"height\":128,\"steps\":2}");
    BD_CHECK(r.find("\"images\"") != std::string::npos, "Child generation failed");

    ::kill(pid, SIGINT);
    int wstatus = 0;
    ::waitpid(pid, &wstatus, 0);

    BD_CUDA_CHECK(cudaDeviceSynchronize());
    size_t after_sigint_free = 0, dummy_tot = 0;
    BD_CUDA_CHECK(cudaMemGetInfo(&after_sigint_free, &dummy_tot));
    std::cout << "[VRAM Check] Baseline=" << baseline_free
              << " B, After Child SIGINT=" << after_sigint_free << " B\n";
    BD_CHECK(after_sigint_free >= baseline_free, "Residual VRAM leaked after SIGINT!");
  }

  fs::remove_all(tmp_dir);
  std::cout << "[PASS] All 3-Stage Ping-Pong, 3.6GB Ceiling, Unload & SIGINT Zero-Leak tests!\n";
  return 0;
}
