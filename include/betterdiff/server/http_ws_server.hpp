#pragma once

#include "betterdiff/core/arena.hpp"
#include "betterdiff/cuda/cuda_context.cuh"
#include "betterdiff/formats/model_inspector.hpp"
#include "betterdiff/pipelines/pipeline_base.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace betterdiff::server {

struct ServerConfig {
  std::string host = "0.0.0.0";
  uint16_t port = 7860;
  std::string models_dir = "";
  std::string default_model_path = "";
  std::string default_vae_path = "";
  std::string default_clip_l_path = "";
  std::string default_clip_g_path = "";
  std::string default_t5_path = "";
  std::string default_qwen_vl_path = "";
  std::string output_dir = "";
  uint32_t idle_unload_sec = 300;
};

// Scratch-built Event-Driven (epoll / kqueue / poll) HTTP/1.1 + RFC-6455 WebSocket Server.
// Serves:
//   - GET  /                    (Embedded Single-File Studio UI)
//   - GET  /ws                  (10 Hz Live Telemetry & Latent Preview WebSocket)
//   - GET  /api/models          (Auto-inspected checkpoints & LoRAs)
//   - GET  /api/status          (Live GPU/VRAM/PCIe telemetry JSON)
//   - POST /api/generate        (Studio generation route)
//   - POST /api/interrupt       (Mid-step cancellation)
//   - POST /api/unload          (Instant model unload & byte-for-byte VRAM purge)
//   - GET  /sdapi/v1/sd-models  (Automatic1111 REST compatibility)
//   - POST /sdapi/v1/txt2img    (Automatic1111 REST compatibility)
//   - POST /sdapi/v1/interrupt  (Automatic1111 REST compatibility)
class HttpWsServer {
 public:
  HttpWsServer(const ServerConfig& cfg, cuda::CudaContext& ctx, core::VramArena& vram,
               core::PinnedHostArena& pinned);
  ~HttpWsServer();

  HttpWsServer(const HttpWsServer&) = delete;
  HttpWsServer& operator=(const HttpWsServer&) = delete;

  // Starts server listener and background 10 Hz WebSocket telemetry loop.
  void start();
  void run_blocking();
  void stop() noexcept;

  uint16_t bound_port() const noexcept { return bound_port_; }

  // Programmatic model unload (used by POST /api/unload, idle watchdog, and unit tests).
  void unload_active_model() noexcept;

 private:
  void accept_and_event_loop();
  void telemetry_broadcast_loop();
  void handle_http_client(int client_fd, const std::string& raw_req);
  void broadcast_ws_text(const std::string& json_payload);

  std::string handle_get_models_json(bool a1111_format);
  std::string handle_get_status_json();
  std::string handle_post_generate_json(const std::string& body, bool a1111_format,
                                        int& http_status_out);
  std::string handle_post_upscale_json(const std::string& body, bool a1111_format,
                                       int& http_status_out);

  void ensure_model_loaded_locked(const std::string& model_path, const std::string& lora_path);

  ServerConfig cfg_;
  cuda::CudaContext& ctx_;
  core::VramArena& vram_;
  core::PinnedHostArena& pinned_;

  int listen_fd_ = -1;
  uint16_t bound_port_ = 0;
  uint64_t unload_cb_id_ = 0;
  std::atomic<bool> running_{false};
  std::thread accept_thread_;
  std::thread telemetry_thread_;

  std::mutex ws_mutex_;
  std::vector<int> ws_clients_;

  std::mutex engine_mutex_;
  std::string loaded_model_path_;
  std::string loaded_model_tag_;
  std::string loaded_lora_path_;
  formats::ModelInspection loaded_inspection_;
  formats::ModelTensorStore model_store_;
  formats::ModelTensorStore lora_store_;
  std::unique_ptr<pipelines::PipelineBase> active_pipeline_;
};

// RFC-3174 SHA-1 + RFC-6455 WebSocket Accept Key helper (exposed for unit testing).
std::string ComputeWebSocketAcceptKey(const std::string& client_key);

}  // namespace betterdiff::server
