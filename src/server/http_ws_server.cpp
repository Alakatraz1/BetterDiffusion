#include "betterdiff/server/http_ws_server.hpp"

#include "betterdiff/core/lifecycle.hpp"
#include "betterdiff/core/telemetry.hpp"
#include "betterdiff/core/thread_pool.hpp"
#include "betterdiff/pipelines/upscale_pipeline.hpp"
#include "betterdiff/server/png_encoder.hpp"
#include "embedded_web_ui.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#if defined(__linux__)
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/epoll.h>
#include <sys/socket.h>
#include <unistd.h>
#elif defined(__APPLE__) || defined(__FreeBSD__)
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/event.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace betterdiff::server {

// ============================================================================
// Scratch-Built SHA-1 (RFC 3174) for RFC-6455 WebSocket Handshake
// ============================================================================

namespace {

inline uint32_t Rol32(uint32_t v, int bits) noexcept { return (v << bits) | (v >> (32 - bits)); }

std::array<uint8_t, 20> Sha1Digest(const uint8_t* msg, size_t len) noexcept {
  uint32_t h0 = 0x67452301u;
  uint32_t h1 = 0xEFCDAB89u;
  uint32_t h2 = 0x98BADCFEu;
  uint32_t h3 = 0x10325476u;
  uint32_t h4 = 0xC3D2E1F0u;

  std::vector<uint8_t> padded(msg, msg + len);
  padded.push_back(0x80u);
  while ((padded.size() % 64) != 56) {
    padded.push_back(0x00u);
  }
  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
  for (int i = 7; i >= 0; --i) {
    padded.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
  }

  for (size_t chunk = 0; chunk < padded.size(); chunk += 64) {
    uint32_t w[80];
    for (int i = 0; i < 16; ++i) {
      const uint8_t* p = padded.data() + chunk + i * 4;
      w[i] = (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
             (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
    }
    for (int i = 16; i < 80; ++i) {
      w[i] = Rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }

    uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
    for (int i = 0; i < 80; ++i) {
      uint32_t f = 0, k = 0;
      if (i < 20) {
        f = (b & c) | ((~b) & d);
        k = 0x5A827999u;
      } else if (i < 40) {
        f = b ^ c ^ d;
        k = 0x6ED9EBA1u;
      } else if (i < 60) {
        f = (b & c) | (b & d) | (c & d);
        k = 0x8F1BBCDCu;
      } else {
        f = b ^ c ^ d;
        k = 0xCA62C1D6u;
      }
      uint32_t temp = Rol32(a, 5) + f + e + k + w[i];
      e = d;
      d = c;
      c = Rol32(b, 30);
      b = a;
      a = temp;
    }
    h0 += a;
    h1 += b;
    h2 += c;
    h3 += d;
    h4 += e;
  }

  std::array<uint8_t, 20> out{};
  const uint32_t hs[5] = {h0, h1, h2, h3, h4};
  for (int i = 0; i < 5; ++i) {
    out[i * 4 + 0] = static_cast<uint8_t>((hs[i] >> 24) & 0xFFu);
    out[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFFu);
    out[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8) & 0xFFu);
    out[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFFu);
  }
  return out;
}

std::string JsonEscape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c >= 0x20) out.push_back(static_cast<char>(c));
        break;
    }
  }
  return out;
}

// Lightweight JSON field extractors for REST request bodies
std::string ExtractJsonString(const std::string& json, const std::string& key,
                              const std::string& def = "") {
  const std::string pat = "\"" + key + "\"";
  size_t pos = json.find(pat);
  if (pos == std::string::npos) return def;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string::npos) return def;
  ++pos;
  while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
  if (pos >= json.size() || json[pos] != '"') return def;
  ++pos;
  std::string out;
  while (pos < json.size()) {
    char c = json[pos++];
    if (c == '"') return out;
    if (c == '\\' && pos < json.size()) {
      char e = json[pos++];
      if (e == 'n') out.push_back('\n');
      else if (e == 't') out.push_back('\t');
      else if (e == 'r') out.push_back('\r');
      else out.push_back(e);
    } else {
      out.push_back(c);
    }
  }
  return def;
}

double ExtractJsonNumber(const std::string& json, const std::string& key, double def) {
  const std::string pat = "\"" + key + "\"";
  size_t pos = json.find(pat);
  if (pos == std::string::npos) return def;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string::npos) return def;
  ++pos;
  while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
  if (pos < json.size() && json[pos] == '"') ++pos;
  char* endp = nullptr;
  double val = std::strtod(json.c_str() + pos, &endp);
  return (endp != json.c_str() + pos) ? val : def;
}

bool ExtractJsonBool(const std::string& json, const std::string& key, bool def) {
  const std::string pat = "\"" + key + "\"";
  size_t pos = json.find(pat);
  if (pos == std::string::npos) return def;
  pos = json.find(':', pos + pat.size());
  if (pos == std::string::npos) return def;
  ++pos;
  while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
  if (json.compare(pos, 4, "true") == 0) return true;
  if (json.compare(pos, 5, "false") == 0) return false;
  return def;
}

bool SendAll(int fd, const void* data, size_t len) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t sent = 0;
  while (sent < len) {
#ifdef MSG_NOSIGNAL
    ssize_t n = ::send(fd, ptr + sent, len - sent, MSG_NOSIGNAL);
#else
    ssize_t n = ::send(fd, ptr + sent, len - sent, 0);
#endif
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

std::vector<uint8_t> BuildWsTextFrame(const std::string& payload) {
  std::vector<uint8_t> frame;
  const size_t len = payload.size();
  frame.reserve(len + 10);
  frame.push_back(0x81u);  // FIN=1, opcode=1 (text)
  if (len <= 125) {
    frame.push_back(static_cast<uint8_t>(len));
  } else if (len <= 65535) {
    frame.push_back(126u);
    frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
    frame.push_back(static_cast<uint8_t>(len & 0xFFu));
  } else {
    frame.push_back(127u);
    for (int i = 7; i >= 0; --i) {
      frame.push_back(static_cast<uint8_t>((static_cast<uint64_t>(len) >> (i * 8)) & 0xFFu));
    }
  }
  frame.insert(frame.end(), payload.begin(), payload.end());
  return frame;
}

void SendHttpResponse(int fd, int status_code, const std::string& content_type, const void* body,
                      size_t body_len) {
  std::string status_text = "OK";
  if (status_code == 400) status_text = "Bad Request";
  else if (status_code == 404) status_text = "Not Found";
  else if (status_code == 409) status_text = "Conflict";
  else if (status_code == 500) status_text = "Internal Server Error";

  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body_len << "\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      << "Access-Control-Allow-Headers: Content-Type\r\n"
      << "Connection: close\r\n\r\n";
  const std::string hstr = hdr.str();
  if (SendAll(fd, hstr.data(), hstr.size()) && body != nullptr && body_len > 0) {
    SendAll(fd, body, body_len);
  }
}

}  // namespace

std::string ComputeWebSocketAcceptKey(const std::string& client_key) {
  const std::string concat = client_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
  const auto digest = Sha1Digest(reinterpret_cast<const uint8_t*>(concat.data()), concat.size());
  return PngEncoder::base64_encode(digest.data(), digest.size());
}

HttpWsServer::HttpWsServer(const ServerConfig& cfg, cuda::CudaContext& ctx, core::VramArena& vram,
                           core::PinnedHostArena& pinned)
    : cfg_(cfg), ctx_(ctx), vram_(vram), pinned_(pinned) {
  unload_cb_id_ = core::LifecycleManager::instance().register_unload_callback([this]() {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    active_pipeline_.reset();
    lora_store_.close_all();
    model_store_.close_all();
    loaded_model_path_.clear();
    loaded_model_tag_.clear();
    loaded_lora_path_.clear();
  });
}

HttpWsServer::~HttpWsServer() {
  core::LifecycleManager::instance().unregister_unload_callback(unload_cb_id_);
  stop();
}

void HttpWsServer::unload_active_model() noexcept {
  core::LifecycleManager::instance().unload_and_purge();
}

void HttpWsServer::start() {
  if (running_.load()) return;

  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    throw std::runtime_error("Failed to create HTTP listening socket");
  }
  int opt = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(cfg_.port);
  addr.sin_addr.s_addr =
      (cfg_.host == "0.0.0.0" || cfg_.host.empty()) ? INADDR_ANY : ::inet_addr(cfg_.host.c_str());

  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error("Failed to bind server to port " + std::to_string(cfg_.port));
  }

  sockaddr_in bound{};
  socklen_t blen = sizeof(bound);
  if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
    bound_port_ = ntohs(bound.sin_port);
  } else {
    bound_port_ = cfg_.port;
  }

  if (::listen(listen_fd_, 64) < 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    throw std::runtime_error("Failed to listen on HTTP socket");
  }

  // Non-blocking listen socket for epoll loop
  int flags = ::fcntl(listen_fd_, F_GETFL, 0);
  ::fcntl(listen_fd_, F_SETFL, flags | O_NONBLOCK);

  running_.store(true);
  if (cfg_.idle_unload_sec > 0) {
    core::LifecycleManager::instance().start_idle_watchdog(cfg_.idle_unload_sec);
  }

  accept_thread_ = std::thread([this]() { accept_and_event_loop(); });
  telemetry_thread_ = std::thread([this]() { telemetry_broadcast_loop(); });
}

void HttpWsServer::run_blocking() {
  if (!running_.load()) {
    start();
  }
  while (running_.load() && core::LifecycleManager::instance().received_signal() == 0) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  stop();
}

void HttpWsServer::stop() noexcept {
  if (!running_.exchange(false)) {
    return;
  }
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (accept_thread_.joinable()) {
    accept_thread_.join();
  }
  if (telemetry_thread_.joinable()) {
    telemetry_thread_.join();
  }
  {
    std::lock_guard<std::mutex> lock(ws_mutex_);
    for (int fd : ws_clients_) {
      ::shutdown(fd, SHUT_RDWR);
      ::close(fd);
    }
    ws_clients_.clear();
  }
}

void HttpWsServer::accept_and_event_loop() {
#if defined(__linux__)
  int epfd = ::epoll_create1(0);
  if (epfd < 0) return;

  epoll_event ev{};
  ev.events = EPOLLIN;
  ev.data.fd = listen_fd_;
  ::epoll_ctl(epfd, EPOLL_CTL_ADD, listen_fd_, &ev);

  epoll_event events[32];
  while (running_.load() && core::LifecycleManager::instance().received_signal() == 0) {
    int nfds = ::epoll_wait(epfd, events, 32, 100);
    for (int i = 0; i < nfds; ++i) {
      if (events[i].data.fd == listen_fd_) {
        for (;;) {
          sockaddr_in caddr{};
          socklen_t clen = sizeof(caddr);
          int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&caddr), &clen);
          if (cfd < 0) break;

          int nodelay = 1;
          ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

          // Dispatch HTTP/WS connection handling to thread pool so long /api/generate calls never
          // block /api/interrupt, /api/status, or UI asset requests!
          std::thread([this, cfd]() {
            std::string req_buf;
            req_buf.reserve(4096);
            char chunk[4096];
            size_t header_end = std::string::npos;
            size_t content_len = 0;

            while (true) {
              ssize_t n = ::recv(cfd, chunk, sizeof(chunk), 0);
              if (n <= 0) break;
              req_buf.append(chunk, static_cast<size_t>(n));
              if (header_end == std::string::npos) {
                header_end = req_buf.find("\r\n\r\n");
                if (header_end != std::string::npos) {
                  // Case-insensitive Content-Length lookup
                  std::string hdr_lower = req_buf.substr(0, header_end);
                  std::transform(hdr_lower.begin(), hdr_lower.end(), hdr_lower.begin(),
                                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                  size_t cl_pos = hdr_lower.find("content-length:");
                  if (cl_pos != std::string::npos) {
                    content_len = static_cast<size_t>(
                        std::strtoull(hdr_lower.c_str() + cl_pos + 15, nullptr, 10));
                  }
                }
              }
              if (header_end != std::string::npos &&
                  req_buf.size() >= header_end + 4 + content_len) {
                break;
              }
              if (req_buf.size() > 16ULL * 1024ULL * 1024ULL) break;
            }

            if (!req_buf.empty()) {
              handle_http_client(cfd, req_buf);
            } else {
              ::close(cfd);
            }
          }).detach();
        }
      }
    }
  }
  ::close(epfd);
#endif
}

void HttpWsServer::broadcast_ws_text(const std::string& json_payload) {
  const auto frame = BuildWsTextFrame(json_payload);
  std::lock_guard<std::mutex> lock(ws_mutex_);
  for (auto it = ws_clients_.begin(); it != ws_clients_.end();) {
    if (!SendAll(*it, frame.data(), frame.size())) {
      ::close(*it);
      it = ws_clients_.erase(it);
    } else {
      ++it;
    }
  }
}

void HttpWsServer::telemetry_broadcast_loop() {
  // 10 Hz (100 ms) live WebSocket telemetry stream
  while (running_.load()) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    bool any_clients = false;
    {
      std::lock_guard<std::mutex> lock(ws_mutex_);
      any_clients = !ws_clients_.empty();
    }
    if (!any_clients) continue;
    broadcast_ws_text(handle_get_status_json());
  }
}

std::string HttpWsServer::handle_get_status_json() {
  const auto snap = core::TelemetryMonitor::instance().sample(ctx_.device_id());
  std::ostringstream ss;
  ss << "{\"type\":\"telemetry\""
     << ",\"gpu_name\":\"" << JsonEscape(snap.gpu_name) << "\""
     << ",\"gpu_util\":" << snap.gpu_util_percent
     << ",\"vram_used_gb\":" << std::fixed << std::setprecision(2) << snap.vram_used_gb
     << ",\"vram_total_gb\":" << std::fixed << std::setprecision(2) << snap.vram_total_gb
     << ",\"pcie_gbs\":" << std::fixed << std::setprecision(2) << snap.pcie_bandwidth_gbs
     << ",\"temp_c\":" << snap.temperature_c
     << ",\"cpu_util\":" << std::fixed << std::setprecision(1) << snap.cpu_util_percent
     << ",\"rss_mb\":" << snap.rss_ram_mb
     << ",\"busy\":" << (core::LifecycleManager::instance().is_busy() ? "true" : "false")
     << ",\"loaded_model\":\"" << JsonEscape(loaded_model_path_) << "\""
     << ",\"loaded_tag\":\"" << JsonEscape(loaded_model_tag_) << "\"}";
  return ss.str();
}

std::string HttpWsServer::handle_get_models_json(bool a1111_format) {
  auto cat = formats::ModelInspector::scan_directory(cfg_.models_dir);
  if (!cfg_.default_model_path.empty() && fs::exists(cfg_.default_model_path)) {
    bool present = false;
    for (const auto& c : cat.checkpoints) {
      if (c.path == cfg_.default_model_path) {
        present = true;
        break;
      }
    }
    if (!present) {
      try {
        cat.checkpoints.insert(cat.checkpoints.begin(),
                               formats::ModelInspector::inspect_file(cfg_.default_model_path));
      } catch (...) {
      }
    }
  }

  std::ostringstream ss;
  if (a1111_format) {
    ss << "[";
    for (size_t i = 0; i < cat.checkpoints.size(); ++i) {
      if (i > 0) ss << ",";
      const auto& m = cat.checkpoints[i];
      ss << "{\"title\":\"" << JsonEscape(m.filename + " " + m.display_tag) << "\""
         << ",\"model_name\":\"" << JsonEscape(m.filename) << "\""
         << ",\"filename\":\"" << JsonEscape(m.path) << "\"}";
    }
    ss << "]";
    return ss.str();
  }

  ss << "{\"checkpoints\":[";
  for (size_t i = 0; i < cat.checkpoints.size(); ++i) {
    if (i > 0) ss << ",";
    const auto& m = cat.checkpoints[i];
    const char* media_type = (m.arch == formats::ModelArch::WAN_2_1) ? "video" : "image";
    ss << "{\"path\":\"" << JsonEscape(m.path) << "\""
       << ",\"filename\":\"" << JsonEscape(m.filename) << "\""
       << ",\"tag\":\"" << JsonEscape(m.display_tag) << "\""
       << ",\"arch\":\"" << JsonEscape(formats::ModelInspector::arch_to_string(m.arch)) << "\""
       << ",\"media_type\":\"" << media_type << "\""
       << ",\"dtype\":\"" << JsonEscape(formats::ModelInspector::dtype_to_short_tag(m.dominant_dtype)) << "\""
       << ",\"has_vae\":" << (m.has_bundled_vae ? "true" : "false")
       << ",\"has_clip_l\":" << (m.has_bundled_clip_l ? "true" : "false")
       << ",\"has_clip_g\":" << (m.has_bundled_clip_g ? "true" : "false")
       << ",\"has_t5\":" << (m.has_bundled_t5 ? "true" : "false")
       << ",\"is_flux_dev\":" << (m.is_flux_guidance_embed ? "true" : "false")
       << ",\"is_v_pred\":" << (m.is_v_pred ? "true" : "false")
       << ",\"is_ztsnr\":" << (m.is_ztsnr ? "true" : "false")
       << ",\"is_i2v\":" << (m.is_wan_i2v ? "true" : "false")
       << ",\"is_scaled_fp8\":" << (m.is_scaled_fp8 ? "true" : "false")
       << ",\"size_mb\":" << (m.file_size_bytes / (1024 * 1024)) << "}";
  }
  ss << "],\"loras\":[";
  for (size_t i = 0; i < cat.loras.size(); ++i) {
    if (i > 0) ss << ",";
    const auto& l = cat.loras[i];
    ss << "{\"path\":\"" << JsonEscape(l.path) << "\""
       << ",\"filename\":\"" << JsonEscape(l.filename) << "\""
       << ",\"tag\":\"" << JsonEscape(l.display_tag) << "\""
       << ",\"target_arch\":\"" << JsonEscape(l.lora_target_arch) << "\""
       << ",\"size_mb\":" << (l.file_size_bytes / (1024 * 1024)) << "}";
  }
  ss << "],\"vaes\":[";
  for (size_t i = 0; i < cat.companion_vaes.size(); ++i) {
    if (i > 0) ss << ",";
    const auto& v = cat.companion_vaes[i];
    ss << "{\"path\":\"" << JsonEscape(v.path) << "\""
       << ",\"filename\":\"" << JsonEscape(v.filename) << "\""
       << ",\"tag\":\"" << JsonEscape(v.display_tag) << "\""
       << ",\"vae_kind\":\"" << JsonEscape(v.vae_kind) << "\""
       << ",\"size_mb\":" << (v.file_size_bytes / (1024 * 1024)) << "}";
  }
  ss << "],\"encoders\":[";
  for (size_t i = 0; i < cat.companion_encoders.size(); ++i) {
    if (i > 0) ss << ",";
    const auto& e = cat.companion_encoders[i];
    ss << "{\"path\":\"" << JsonEscape(e.path) << "\""
       << ",\"filename\":\"" << JsonEscape(e.filename) << "\""
       << ",\"arch\":\"" << JsonEscape(formats::ModelInspector::arch_to_string(e.arch)) << "\""
       << ",\"encoder_kind\":\"" << JsonEscape(e.encoder_kind) << "\""
       << ",\"tag\":\"" << JsonEscape(e.display_tag) << "\""
       << ",\"size_mb\":" << (e.file_size_bytes / (1024 * 1024)) << "}";
  }
  ss << "],\"unsupported\":[";
  for (size_t i = 0; i < cat.unsupported.size(); ++i) {
    if (i > 0) ss << ",";
    const auto& u = cat.unsupported[i];
    ss << "{\"path\":\"" << JsonEscape(u.path) << "\""
       << ",\"filename\":\"" << JsonEscape(u.filename) << "\""
       << ",\"tag\":\"" << JsonEscape(u.display_tag) << "\""
       << ",\"reason\":\"" << JsonEscape(u.unsupported_reason) << "\""
       << ",\"size_mb\":" << (u.file_size_bytes / (1024 * 1024)) << "}";
  }
  ss << "],\"upscalers\":[";
  {
    std::vector<fs::path> up_files;
    const fs::path base_dir =
        cfg_.models_dir.empty() ? fs::path("models") : fs::path(cfg_.models_dir);
    for (const fs::path& dir : {base_dir / "upscalers", base_dir / "ESRGAN"}) {
      std::error_code ec;
      if (fs::exists(dir, ec) && fs::is_directory(dir, ec)) {
        for (const auto& entry : fs::directory_iterator(dir, ec)) {
          if (!entry.is_regular_file()) continue;
          auto ext = entry.path().extension().string();
          std::transform(ext.begin(), ext.end(), ext.begin(),
                         [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
          if (ext == ".safetensors") up_files.push_back(entry.path());
        }
      }
    }
    std::sort(up_files.begin(), up_files.end());
    for (size_t i = 0; i < up_files.size(); ++i) {
      if (i > 0) ss << ",";
      std::string arch_tag = "NeuralSR";
      uint64_t fsz = 0;
      try {
        fsz = fs::file_size(up_files[i]);
        formats::ModelTensorStore st;
        st.add_file(up_files[i].string());
        arch_tag = pipelines::DetectUpscalerArchTag(st);
        st.close_all();
      } catch (...) {
      }
      ss << "{\"path\":\"" << JsonEscape(up_files[i].string()) << "\""
         << ",\"filename\":\"" << JsonEscape(up_files[i].filename().string()) << "\""
         << ",\"arch\":\"" << JsonEscape(arch_tag) << "\""
         << ",\"size_mb\":" << (fsz / (1024 * 1024)) << "}";
    }
  }
  ss << "],\"defaults\":{"
     << "\"vae\":\"" << JsonEscape(cfg_.default_vae_path) << "\""
     << ",\"t5\":\"" << JsonEscape(cfg_.default_t5_path) << "\""
     << ",\"clip_l\":\"" << JsonEscape(cfg_.default_clip_l_path) << "\""
     << ",\"clip_g\":\"" << JsonEscape(cfg_.default_clip_g_path) << "\""
     << ",\"qwen_vl\":\"" << JsonEscape(cfg_.default_qwen_vl_path) << "\"}"
     << ",\"active_model\":\"" << JsonEscape(loaded_model_path_) << "\"}";
  return ss.str();
}

void HttpWsServer::ensure_model_loaded_locked(const std::string& model_path,
                                              const std::string& lora_path) {
  if (model_path != loaded_model_path_) {
    active_pipeline_.reset();
    model_store_.close_all();
    vram_.reset_stage();
    pinned_.reset();

    model_store_.add_file(model_path);
    loaded_inspection_ = formats::ModelInspector::inspect_tensors(model_store_.tensors(), model_path);
    active_pipeline_ =
        pipelines::CreatePipelineForArch(loaded_inspection_.arch, ctx_, vram_, pinned_);
    loaded_model_path_ = model_path;
    loaded_model_tag_ = loaded_inspection_.display_tag;
  }

  if (lora_path != loaded_lora_path_) {
    lora_store_.close_all();
    loaded_lora_path_.clear();
    if (!lora_path.empty() && fs::exists(lora_path)) {
      lora_store_.add_file(lora_path);
      loaded_lora_path_ = lora_path;
    }
  }
}

std::string HttpWsServer::handle_post_generate_json(const std::string& body, bool /*a1111_format*/,
                                                    int& http_status_out) {
  core::LifecycleManager::instance().touch_activity();
  std::lock_guard<std::mutex> lock(engine_mutex_);

  pipelines::GenerationRequest req;
  req.model_path = ExtractJsonString(body, "model", cfg_.default_model_path);
  if (req.model_path.empty()) {
    req.model_path = ExtractJsonString(body, "sd_model_checkpoint", loaded_model_path_);
  }
  if (req.model_path.empty()) {
    auto cat = formats::ModelInspector::scan_directory(cfg_.models_dir);
    if (!cat.checkpoints.empty()) {
      req.model_path = cat.checkpoints.front().path;
    }
  }
  if (req.model_path.empty()) {
    http_status_out = 400;
    return "{\"error\":\"No model checkpoint specified or discovered in --models-dir\"}";
  }

  req.vae_path = ExtractJsonString(body, "vae_path", "");
  if (req.vae_path.empty()) req.vae_path = cfg_.default_vae_path;
  req.clip_l_path = ExtractJsonString(body, "clip_l_path", "");
  if (req.clip_l_path.empty()) req.clip_l_path = cfg_.default_clip_l_path;
  req.clip_g_path = ExtractJsonString(body, "clip_g_path", "");
  if (req.clip_g_path.empty()) req.clip_g_path = cfg_.default_clip_g_path;
  req.t5_path = ExtractJsonString(body, "t5_path", "");
  if (req.t5_path.empty()) req.t5_path = cfg_.default_t5_path;
  req.qwen_vl_path = ExtractJsonString(body, "qwen_vl_path", "");
  if (req.qwen_vl_path.empty()) req.qwen_vl_path = cfg_.default_qwen_vl_path;
  req.lora_path = ExtractJsonString(body, "lora", "");
  req.lora_strength = static_cast<float>(ExtractJsonNumber(body, "lora_strength", 1.0));

  req.prompt = ExtractJsonString(body, "prompt", "a scenic mountain valley at sunrise");
  req.negative_prompt = ExtractJsonString(body, "negative_prompt", "");
  req.system_prompt = ExtractJsonString(body, "system_prompt", "");
  req.raw_prompt = ExtractJsonBool(body, "raw_prompt", false);
  req.steps = std::clamp(static_cast<int>(ExtractJsonNumber(body, "steps", 20.0)), 1, 150);
  req.cfg_scale = static_cast<float>(ExtractJsonNumber(body, "cfg_scale", 7.0));
  req.width = std::clamp(static_cast<int>(ExtractJsonNumber(body, "width", 512.0)), 64, 2048);
  req.height = std::clamp(static_cast<int>(ExtractJsonNumber(body, "height", 512.0)), 64, 2048);
  req.seed = static_cast<int64_t>(ExtractJsonNumber(body, "seed", -1.0));
  req.clip_skip = std::clamp(static_cast<int>(ExtractJsonNumber(body, "clip_skip", 1.0)), 1, 4);

  std::string sampler_str = ExtractJsonString(body, "sampler_name", "");
  if (sampler_str.empty()) sampler_str = ExtractJsonString(body, "sampler", "Euler");
  req.sampler = pipelines::ParseSamplerName(sampler_str);
  std::string quant_str = ExtractJsonString(body, "quant_mode", "auto");
  req.quant_mode = pipelines::ParseQuantMode(quant_str);
  req.cfg_zero_last_steps = ExtractJsonBool(body, "cfg_zero", false);
  req.enable_teacache = ExtractJsonBool(body, "teacache", false);
  req.teacache_thresh = static_cast<float>(ExtractJsonNumber(body, "teacache_thresh", 0.16));
  req.live_preview = ExtractJsonBool(body, "live_preview", true);

  req.denoise_strength = static_cast<float>(ExtractJsonNumber(body, "denoise_strength", 0.75));
  req.hires_fix = ExtractJsonBool(body, "hires_fix", false);
  req.hires_scale = static_cast<float>(ExtractJsonNumber(body, "hires_scale", 1.5));
  req.hires_steps = std::clamp(static_cast<int>(ExtractJsonNumber(body, "hires_steps", 12.0)), 2, 80);
  req.hires_denoise = static_cast<float>(ExtractJsonNumber(body, "hires_denoise", 0.5));
  req.prediction_type =
      pipelines::ParsePredictionType(ExtractJsonString(body, "prediction_type", "auto"));
  if (body.find("\"zero_terminal_snr\"") != std::string::npos) {
    req.zero_terminal_snr = ExtractJsonBool(body, "zero_terminal_snr", false) ? 1 : 0;
  }
  req.num_frames = std::clamp(static_cast<int>(ExtractJsonNumber(body, "num_frames", 17.0)), 1, 161);
  req.fps = std::clamp(static_cast<int>(ExtractJsonNumber(body, "fps", 16.0)), 1, 60);
  req.flow_shift = static_cast<float>(ExtractJsonNumber(body, "flow_shift", 5.0));
  if (!cfg_.output_dir.empty()) {
    fs::create_directories(cfg_.output_dir);
    const auto vts = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::system_clock::now().time_since_epoch())
                         .count();
    req.out_video_path =
        (fs::path(cfg_.output_dir) / ("betterdiff_vid_" + std::to_string(vts) + ".mp4")).string();
  }

  // Decode optional base64 init image and mask PNGs for Studio img2img & Canvas Inpainting
  std::string init_b64 = ExtractJsonString(body, "init_image_b64", "");
  if (!init_b64.empty()) {
    auto png_bytes = PngEncoder::base64_decode(init_b64);
    std::vector<uint8_t> init_alpha;
    if (!PngEncoder::decode_png_from_memory(png_bytes.data(), png_bytes.size(),
                                            req.init_image_rgb8, init_alpha, req.init_w,
                                            req.init_h)) {
      http_status_out = 400;
      return "{\"error\":\"Invalid PNG payload in init_image_b64\"}";
    }
  }
  std::string mask_b64 = ExtractJsonString(body, "mask_image_b64", "");
  if (!mask_b64.empty()) {
    auto png_bytes = PngEncoder::base64_decode(mask_b64);
    std::vector<uint8_t> mrgb, malpha;
    if (PngEncoder::decode_png_from_memory(png_bytes.data(), png_bytes.size(), mrgb, malpha,
                                           req.mask_w, req.mask_h)) {
      const size_t npix = static_cast<size_t>(req.mask_w) * req.mask_h;
      req.mask_luma8.resize(npix);
      for (size_t i = 0; i < npix; ++i) {
        // Canvas alpha-painted strokes or bright white RGB both map to mask = 255 (inpaint region)
        uint8_t rgb_luma = static_cast<uint8_t>(
            (static_cast<int>(mrgb[i * 3 + 0]) + mrgb[i * 3 + 1] + mrgb[i * 3 + 2]) / 3);
        uint8_t a_val = (!malpha.empty()) ? malpha[i] : rgb_luma;
        req.mask_luma8[i] = (!malpha.empty()) ? a_val : rgb_luma;
      }
    }
  }

  // Parse optional Multi-LoRA stack array: "loras":[{"path":"...","strength":0.8},...]
  if (size_t lpos = body.find("\"loras\""); lpos != std::string::npos) {
    size_t lb = body.find('[', lpos);
    size_t rb = (lb != std::string::npos) ? body.find(']', lb) : std::string::npos;
    if (lb != std::string::npos && rb != std::string::npos) {
      req.lora_path.clear();
      req.lora_strength = 1.0f;
      req.extra_loras.clear();
      std::string arr = body.substr(lb + 1, rb - lb - 1);
      size_t cur = 0;
      while (cur < arr.size()) {
        size_t o0 = arr.find('{', cur);
        if (o0 == std::string::npos) break;
        size_t o1 = arr.find('}', o0);
        if (o1 == std::string::npos) break;
        std::string obj = arr.substr(o0, o1 - o0 + 1);
        std::string lp = ExtractJsonString(obj, "path", "");
        float ls = static_cast<float>(ExtractJsonNumber(obj, "strength", 1.0));
        if (!lp.empty()) {
          if (req.lora_path.empty()) {
            req.lora_path = lp;
            req.lora_strength = ls;
          } else {
            req.extra_loras.push_back({lp, ls});
          }
        }
        cur = o1 + 1;
      }
    }
  }

  try {
    ensure_model_loaded_locked(req.model_path, req.lora_path);
  } catch (const std::exception& e) {
    http_status_out = 500;
    return std::string("{\"error\":\"") + JsonEscape(e.what()) + "\"}";
  }

  const formats::ModelTensorStore* lora_ptr = loaded_lora_path_.empty() ? nullptr : &lora_store_;

  auto result = active_pipeline_->execute(
      model_store_, lora_ptr, req, [this](const pipelines::StepProgress& prog) {
        std::ostringstream ps;
        ps << "{\"type\":\"progress\""
           << ",\"step\":" << prog.step << ",\"total_steps\":" << prog.total_steps
           << ",\"it_s\":" << std::fixed << std::setprecision(2) << prog.iterations_per_sec
           << ",\"teacache_skipped\":" << (prog.teacache_skipped ? "true" : "false");
        if (!prog.preview_rgb8.empty()) {
          auto png_prev = PngEncoder::encode_rgb8_to_memory(prog.preview_rgb8.data(),
                                                            prog.preview_w, prog.preview_h);
          ps << ",\"preview_b64\":\""
             << PngEncoder::base64_encode(png_prev.data(), png_prev.size()) << "\"";
        }
        ps << "}";
        broadcast_ws_text(ps.str());
      });

  if (result.aborted) {
    http_status_out = 200;
    return "{\"aborted\":true,\"images\":[]}";
  }
  if (!result.success) {
    http_status_out = 500;
    return std::string("{\"error\":\"") + JsonEscape(result.error_message) + "\"}";
  }

  PngMetadata meta;
  meta.prompt = req.prompt;
  meta.negative_prompt = req.negative_prompt;
  meta.sampler = pipelines::SamplerToString(req.sampler);
  meta.model_name = fs::path(req.model_path).filename().string();
  meta.steps = req.steps;
  meta.cfg_scale = req.cfg_scale;
  meta.seed = result.resolved_seed;
  meta.width = result.width;
  meta.height = result.height;
  meta.teacache = req.enable_teacache;

  const auto png_bytes = PngEncoder::encode_rgb8_to_memory(result.rgb8.data(), result.width,
                                                           result.height, &meta);
  if (!cfg_.output_dir.empty()) {
    fs::create_directories(cfg_.output_dir);
    const auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    const fs::path out_file =
        fs::path(cfg_.output_dir) /
        ("betterdiff_" + std::to_string(ts) + "_s" + std::to_string(result.resolved_seed) + ".png");
    PngEncoder::write_rgb8_to_file(out_file.string(), result.rgb8.data(), result.width,
                                   result.height, &meta);
  }

  const std::string b64 = PngEncoder::base64_encode(png_bytes.data(), png_bytes.size());
  const std::string info_str = meta.format_a1111_parameters();

  http_status_out = 200;
  std::ostringstream out;
  out << "{\"images\":[\"" << b64 << "\"]"
      << ",\"seed\":" << result.resolved_seed
      << ",\"info\":\"" << JsonEscape(info_str) << "\"";
  if (!result.video_mp4_path.empty()) {
    out << ",\"video_url\":\"/api/video/"
        << JsonEscape(fs::path(result.video_mp4_path).filename().string()) << "\""
        << ",\"video_frames\":" << result.video_frame_count
        << ",\"video_fps\":" << req.fps;
  }
  out << ",\"metrics\":{"
      << "\"total_ms\":" << std::fixed << std::setprecision(1) << result.total_ms
      << ",\"stage1_ms\":" << result.stage1_encode_ms
      << ",\"stage2_ms\":" << result.stage2_denoise_ms
      << ",\"stage3_ms\":" << result.stage3_vae_ms
      << ",\"it_s\":" << std::setprecision(2) << result.avg_it_per_sec
      << ",\"prompt_cache_hit\":" << (result.prompt_cache_hit ? "true" : "false")
      << ",\"teacache_skips\":" << result.teacache_skipped_steps
      << ",\"adapted_layers\":" << result.adapted_layers_count << "}"
      << ",\"parameters\":{\"prompt\":\"" << JsonEscape(req.prompt) << "\",\"seed\":"
      << result.resolved_seed << ",\"steps\":" << req.steps << ",\"width\":" << result.width
      << ",\"height\":" << result.height << "}}";
  return out.str();
}

std::string HttpWsServer::handle_post_upscale_json(const std::string& body, bool a1111_format,
                                                    int& http_status_out) {
  core::LifecycleManager::instance().touch_activity();
  std::lock_guard<std::mutex> lock(engine_mutex_);

  std::string img_b64 = ExtractJsonString(body, "init_image", "");
  if (img_b64.empty()) img_b64 = ExtractJsonString(body, "image", "");
  if (img_b64.empty()) img_b64 = ExtractJsonString(body, "init_image_b64", "");
  if (size_t b64_pos = img_b64.find(";base64,"); b64_pos != std::string::npos) {
    img_b64 = img_b64.substr(b64_pos + 8);
  } else if (size_t b64_pos2 = img_b64.find("base64,"); b64_pos2 != std::string::npos) {
    img_b64 = img_b64.substr(b64_pos2 + 7);
  }
  if (img_b64.empty()) {
    http_status_out = 400;
    return "{\"error\":\"Missing PNG image payload in init_image\"}";
  }

  auto raw_png = PngEncoder::base64_decode(img_b64);
  std::vector<uint8_t> alpha;
  pipelines::UpscaleRequest ureq;
  if (!PngEncoder::decode_png_from_memory(raw_png.data(), raw_png.size(), ureq.src_rgb8, alpha,
                                          ureq.src_w, ureq.src_h)) {
    http_status_out = 400;
    return "{\"error\":\"Invalid PNG payload in init_image\"}";
  }

  std::string mode_str = ExtractJsonString(body, "upscale_mode", a1111_format ? "clean" : "clean");
  if (mode_str == "detail_inject" || mode_str == "detail" || mode_str == "sota") {
    ureq.mode = pipelines::UpscaleMode::DETAIL_INJECT;
  } else {
    ureq.mode = pipelines::UpscaleMode::CLEAN_FAST;
  }

  std::string method_str = ExtractJsonString(body, "clean_method", "lanczos3_cas");
  if (method_str == "lanczos3_ar") ureq.clean_method = pipelines::CleanUpscaleMethod::LANCZOS3_AR;
  else if (method_str == "bicubic") ureq.clean_method = pipelines::CleanUpscaleMethod::BICUBIC;
  else if (method_str == "neural_sr" || method_str == "neural")
    ureq.clean_method = pipelines::CleanUpscaleMethod::NEURAL_SR;
  else ureq.clean_method = pipelines::CleanUpscaleMethod::LANCZOS3_CAS;

  ureq.upscaler_model_path = ExtractJsonString(body, "upscaler_model", "");
  if (!ureq.upscaler_model_path.empty() && method_str == "neural_sr") {
    ureq.clean_method = pipelines::CleanUpscaleMethod::NEURAL_SR;
  }
  ureq.scale = static_cast<float>(
      ExtractJsonNumber(body, "scale", ExtractJsonNumber(body, "upscaling_resize", 2.0)));
  ureq.target_w = static_cast<int>(ExtractJsonNumber(body, "target_w", 0.0));
  ureq.target_h = static_cast<int>(ExtractJsonNumber(body, "target_h", 0.0));
  ureq.sharpen = static_cast<float>(ExtractJsonNumber(body, "sharpen", 0.35));
  ureq.tile_size = std::clamp(static_cast<int>(ExtractJsonNumber(body, "tile_size", 768.0)), 128, 1024);
  ureq.tile_overlap = std::clamp(static_cast<int>(ExtractJsonNumber(body, "tile_overlap", 128.0)), 0, 256);
  ureq.denoise_strength =
      std::clamp(static_cast<float>(ExtractJsonNumber(body, "denoise_strength", 0.35)), 0.05f, 0.90f);
  ureq.detail_daemon =
      std::clamp(static_cast<float>(ExtractJsonNumber(body, "detail_daemon", 0.35)), 0.0f, 1.0f);
  ureq.wavelet_lock =
      std::clamp(static_cast<float>(ExtractJsonNumber(body, "wavelet_lock", 0.65)), 0.0f, 1.0f);
  ureq.rna_strength =
      std::clamp(static_cast<float>(ExtractJsonNumber(body, "rna_strength", 0.40)), 0.0f, 1.0f);
  ureq.seam_fix = ExtractJsonBool(body, "seam_fix", false);

  const formats::ModelTensorStore* diff_ptr = nullptr;
  const formats::ModelTensorStore* lora_ptr = nullptr;
  if (ureq.mode == pipelines::UpscaleMode::DETAIL_INJECT) {
    auto& bg = ureq.base_gen;
    bg.model_path = ExtractJsonString(body, "model", cfg_.default_model_path);
    if (bg.model_path.empty()) bg.model_path = loaded_model_path_;
    if (bg.model_path.empty()) {
      auto cat = formats::ModelInspector::scan_directory(cfg_.models_dir);
      for (const auto& c : cat.checkpoints) {
        if (c.arch != formats::ModelArch::WAN_2_1) {
          bg.model_path = c.path;
          break;
        }
      }
    }
    if (bg.model_path.empty()) {
      http_status_out = 400;
      return "{\"error\":\"No image checkpoint available for Detail-Inject Upscale\"}";
    }
    bg.vae_path = ExtractJsonString(body, "vae_path", cfg_.default_vae_path);
    bg.clip_l_path = ExtractJsonString(body, "clip_l_path", cfg_.default_clip_l_path);
    bg.clip_g_path = ExtractJsonString(body, "clip_g_path", cfg_.default_clip_g_path);
    bg.t5_path = ExtractJsonString(body, "t5_path", cfg_.default_t5_path);
    bg.qwen_vl_path = ExtractJsonString(body, "qwen_vl_path", cfg_.default_qwen_vl_path);
    bg.lora_path = ExtractJsonString(body, "lora", "");
    bg.lora_strength = static_cast<float>(ExtractJsonNumber(body, "lora_strength", 1.0));
    bg.prompt = ExtractJsonString(body, "prompt", "high detail, crisp natural skin pores, ultra sharp");
    bg.negative_prompt = ExtractJsonString(body, "negative_prompt", "");
    bg.system_prompt = ExtractJsonString(body, "system_prompt", "");
    bg.raw_prompt = ExtractJsonBool(body, "raw_prompt", false);
    bg.steps = std::clamp(static_cast<int>(ExtractJsonNumber(body, "steps", 12.0)), 2, 60);
    bg.cfg_scale = static_cast<float>(ExtractJsonNumber(body, "cfg_scale", 5.0));
    bg.seed = static_cast<int64_t>(ExtractJsonNumber(body, "seed", 42.0));
    bg.clip_skip = std::clamp(static_cast<int>(ExtractJsonNumber(body, "clip_skip", 1.0)), 1, 4);
    std::string sampler_str = ExtractJsonString(body, "sampler", "");
    if (!sampler_str.empty()) bg.sampler = pipelines::ParseSamplerName(sampler_str);
    bg.quant_mode = pipelines::ParseQuantMode(ExtractJsonString(body, "quant_mode", "auto"));
    bg.enable_teacache = ExtractJsonBool(body, "teacache", false);
    bg.teacache_thresh = static_cast<float>(ExtractJsonNumber(body, "teacache_thresh", 0.16));
    bg.cfg_zero_last_steps = ExtractJsonBool(body, "cfg_zero", false);
    bg.live_preview = false;

    if (size_t lpos = body.find("\"loras\""); lpos != std::string::npos) {
      size_t lb = body.find('[', lpos);
      size_t rb = (lb != std::string::npos) ? body.find(']', lb) : std::string::npos;
      if (lb != std::string::npos && rb != std::string::npos) {
        bg.lora_path.clear();
        bg.extra_loras.clear();
        std::string arr = body.substr(lb + 1, rb - lb - 1);
        size_t cur = 0;
        while (cur < arr.size()) {
          size_t o0 = arr.find('{', cur);
          if (o0 == std::string::npos) break;
          size_t o1 = arr.find('}', o0);
          if (o1 == std::string::npos) break;
          std::string obj = arr.substr(o0, o1 - o0 + 1);
          std::string lp = ExtractJsonString(obj, "path", "");
          float ls = static_cast<float>(ExtractJsonNumber(obj, "strength", 1.0));
          if (!lp.empty()) {
            if (bg.lora_path.empty()) {
              bg.lora_path = lp;
              bg.lora_strength = ls;
            } else {
              bg.extra_loras.push_back({lp, ls});
            }
          }
          cur = o1 + 1;
        }
      }
    }

    try {
      ensure_model_loaded_locked(bg.model_path, bg.lora_path);
    } catch (const std::exception& e) {
      http_status_out = 500;
      return std::string("{\"error\":\"") + JsonEscape(e.what()) + "\"}";
    }
    if (loaded_inspection_.arch == formats::ModelArch::SD1_5 ||
        loaded_inspection_.arch == formats::ModelArch::SDXL) {
      if (sampler_str.empty() || bg.sampler == pipelines::SamplerType::FLOWMATCH_EULER) {
        bg.sampler = pipelines::SamplerType::DPMPP_2M_KARRAS;
      }
      if (loaded_inspection_.arch == formats::ModelArch::SDXL &&
          body.find("\"clip_skip\"") == std::string::npos) {
        bg.clip_skip = 2;
      }
    } else if (loaded_inspection_.arch == formats::ModelArch::KREA_2 ||
               loaded_inspection_.arch == formats::ModelArch::CHROMA ||
               loaded_inspection_.arch == formats::ModelArch::FLUX_1 ||
               loaded_inspection_.arch == formats::ModelArch::FLUX_2 ||
               loaded_inspection_.arch == formats::ModelArch::SD3_5 ||
               loaded_inspection_.arch == formats::ModelArch::QWEN_IMAGE) {
      bg.sampler = pipelines::SamplerType::FLOWMATCH_EULER;
    }
    diff_ptr = &model_store_;
    lora_ptr = loaded_lora_path_.empty() ? nullptr : &lora_store_;
  }

  pipelines::UpscalePipeline upscaler(ctx_, vram_, pinned_);
  auto ures = upscaler.execute(
      ureq, diff_ptr, lora_ptr, [this](const pipelines::UpscaleProgress& up) {
        std::ostringstream ps;
        ps << "{\"type\":\"upscale_progress\""
           << ",\"stage\":" << up.stage
           << ",\"tile\":" << up.tile_index
           << ",\"total_tiles\":" << up.total_tiles
           << ",\"step\":" << up.step
           << ",\"total_steps\":" << up.total_steps
           << ",\"it_s\":" << std::fixed << std::setprecision(2) << up.iterations_per_sec << "}";
        broadcast_ws_text(ps.str());
      });

  if (ures.aborted) {
    http_status_out = 200;
    return "{\"aborted\":true,\"images\":[]}";
  }
  if (!ures.success) {
    http_status_out = 500;
    return std::string("{\"error\":\"") + JsonEscape(ures.error_message) + "\"}";
  }

  PngMetadata meta;
  meta.prompt = ureq.base_gen.prompt;
  meta.negative_prompt = ureq.base_gen.negative_prompt;
  meta.model_name = ureq.mode == pipelines::UpscaleMode::DETAIL_INJECT
                        ? fs::path(ureq.base_gen.model_path).filename().string()
                        : (ureq.upscaler_model_path.empty()
                               ? "CUDA-Lanczos3-CAS"
                               : fs::path(ureq.upscaler_model_path).filename().string());
  meta.steps = ureq.mode == pipelines::UpscaleMode::DETAIL_INJECT ? ureq.base_gen.steps : 1;
  meta.cfg_scale = ureq.base_gen.cfg_scale;
  meta.seed = ureq.base_gen.seed;
  meta.width = ures.width;
  meta.height = ures.height;

  const auto png_bytes =
      PngEncoder::encode_rgb8_to_memory(ures.rgb8.data(), ures.width, ures.height, &meta);
  if (!cfg_.output_dir.empty()) {
    fs::create_directories(cfg_.output_dir);
    const auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    const fs::path out_file =
        fs::path(cfg_.output_dir) / ("betterdiff_up_" + std::to_string(ts) + ".png");
    PngEncoder::write_rgb8_to_file(out_file.string(), ures.rgb8.data(), ures.width, ures.height,
                                   &meta);
  }

  const std::string b64 = PngEncoder::base64_encode(png_bytes.data(), png_bytes.size());
  http_status_out = 200;
  if (a1111_format) {
    return "{\"image\":\"" + b64 + "\",\"html_info\":\"\"}";
  }
  std::ostringstream out;
  out << "{\"images\":[\"" << b64 << "\"]"
      << ",\"image\":\"data:image/png;base64," << b64 << "\""
      << ",\"width\":" << ures.width
      << ",\"height\":" << ures.height
      << ",\"tiles\":" << ures.tiles_processed
      << ",\"mode\":\"" << (ureq.mode == pipelines::UpscaleMode::DETAIL_INJECT ? "detail_inject" : "clean") << "\""
      << ",\"metrics\":{"
      << "\"total_ms\":" << std::fixed << std::setprecision(1) << ures.total_ms
      << ",\"stage1_ms\":" << ures.stage1_ms
      << ",\"stage2_ms\":" << ures.stage2_ms
      << ",\"stage3_ms\":" << ures.stage3_ms
      << ",\"peak_vram_mb\":" << (ures.peak_vram_arena_bytes / (1024 * 1024)) << "}}";
  return out.str();
}

void HttpWsServer::handle_http_client(int client_fd, const std::string& raw_req) {
  const size_t line_end = raw_req.find("\r\n");
  if (line_end == std::string::npos) {
    ::close(client_fd);
    return;
  }
  std::istringstream first_line(raw_req.substr(0, line_end));
  std::string method, path;
  first_line >> method >> path;
  const size_t qpos = path.find('?');
  if (qpos != std::string::npos) {
    path = path.substr(0, qpos);
  }

  const size_t hdr_end = raw_req.find("\r\n\r\n");
  const std::string headers = (hdr_end != std::string::npos) ? raw_req.substr(0, hdr_end) : raw_req;
  const std::string body = (hdr_end != std::string::npos) ? raw_req.substr(hdr_end + 4) : "";

  if (method == "OPTIONS") {
    SendHttpResponse(client_fd, 200, "text/plain", "", 0);
    ::close(client_fd);
    return;
  }

  // RFC-6455 WebSocket Upgrade on /ws
  if (method == "GET" && path == "/ws") {
    std::string ws_key;
    std::istringstream hss(headers);
    std::string hline;
    while (std::getline(hss, hline)) {
      std::string low = hline;
      std::transform(low.begin(), low.end(), low.begin(),
                     [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      if (low.rfind("sec-websocket-key:", 0) == 0) {
        ws_key = hline.substr(18);
        while (!ws_key.empty() &&
               (ws_key.front() == ' ' || ws_key.front() == '\t')) {
          ws_key.erase(ws_key.begin());
        }
        while (!ws_key.empty() &&
               (ws_key.back() == '\r' || ws_key.back() == '\n' || ws_key.back() == ' ')) {
          ws_key.pop_back();
        }
      }
    }
    if (!ws_key.empty()) {
      const std::string accept_key = ComputeWebSocketAcceptKey(ws_key);
      std::ostringstream resp;
      resp << "HTTP/1.1 101 Switching Protocols\r\n"
           << "Upgrade: websocket\r\n"
           << "Connection: Upgrade\r\n"
           << "Sec-WebSocket-Accept: " << accept_key << "\r\n\r\n";
      const std::string rstr = resp.str();
      if (SendAll(client_fd, rstr.data(), rstr.size())) {
        {
          std::lock_guard<std::mutex> lock(ws_mutex_);
          ws_clients_.push_back(client_fd);
        }
        // Keep WebSocket alive until client disconnects or sends Close frame (opcode 0x8)
        uint8_t buf[512];
        while (running_.load()) {
          ssize_t n = ::recv(client_fd, buf, sizeof(buf), 0);
          if (n <= 0) break;
          const uint8_t opcode = buf[0] & 0x0Fu;
          if (opcode == 0x8u) break;  // Close frame
          if (opcode == 0x9u) {       // Ping -> Pong
            uint8_t pong[2] = {0x8Au, 0x00u};
            SendAll(client_fd, pong, 2);
          }
        }
        std::lock_guard<std::mutex> lock(ws_mutex_);
        ws_clients_.erase(std::remove(ws_clients_.begin(), ws_clients_.end(), client_fd),
                          ws_clients_.end());
      }
    }
    ::close(client_fd);
    return;
  }

  if (method == "GET" && (path == "/" || path == "/index.html")) {
    SendHttpResponse(client_fd, 200, "text/html; charset=utf-8",
                     embedded::kIndexHtmlData, embedded::kIndexHtmlSize);
    ::close(client_fd);
    return;
  }

  if (method == "GET" && path == "/api/status") {
    std::string j = handle_get_status_json();
    SendHttpResponse(client_fd, 200, "application/json", j.data(), j.size());
    ::close(client_fd);
    return;
  }

  if (method == "GET" && (path == "/api/models" || path == "/sdapi/v1/sd-models")) {
    std::string j = handle_get_models_json(path == "/sdapi/v1/sd-models");
    SendHttpResponse(client_fd, 200, "application/json", j.data(), j.size());
    ::close(client_fd);
    return;
  }

  if (method == "POST" && (path == "/api/interrupt" || path == "/sdapi/v1/interrupt")) {
    core::LifecycleManager::instance().request_abort();
    const std::string ok = "{\"interrupted\":true}";
    SendHttpResponse(client_fd, 200, "application/json", ok.data(), ok.size());
    ::close(client_fd);
    return;
  }

  if (method == "POST" && path == "/api/unload") {
    unload_active_model();
    const std::string ok = "{\"unloaded\":true,\"vram_purged\":true}";
    SendHttpResponse(client_fd, 200, "application/json", ok.data(), ok.size());
    ::close(client_fd);
    return;
  }

  if (method == "GET" && path == "/api/cache") {
    const auto st = cuda::PingPongStreamer::inspect_bdq_cache();
    std::ostringstream js;
    js << "{\"files\":" << st.file_count << ",\"total_mb\":" << std::fixed << std::setprecision(1)
       << (static_cast<double>(st.total_bytes) / (1024.0 * 1024.0))
       << ",\"dir\":\"" << JsonEscape(cuda::PingPongStreamer::bdq_cache_dir()) << "\"}";
    const std::string j = js.str();
    SendHttpResponse(client_fd, 200, "application/json", j.data(), j.size());
    ::close(client_fd);
    return;
  }

  if (method == "POST" && path == "/api/cache/clear") {
    std::lock_guard<std::mutex> lock(engine_mutex_);
    const auto cleared = cuda::PingPongStreamer::clear_bdq_cache();
    std::ostringstream js;
    js << "{\"cleared\":true,\"files_removed\":" << cleared.file_count
       << ",\"freed_mb\":" << std::fixed << std::setprecision(1)
       << (static_cast<double>(cleared.total_bytes) / (1024.0 * 1024.0)) << "}";
    const std::string j = js.str();
    SendHttpResponse(client_fd, 200, "application/json", j.data(), j.size());
    ::close(client_fd);
    return;
  }

  if (method == "POST" &&
      (path == "/api/generate" || path == "/sdapi/v1/txt2img" || path == "/sdapi/v1/img2img")) {
    int status_code = 200;
    std::string resp = handle_post_generate_json(
        body, path == "/sdapi/v1/txt2img" || path == "/sdapi/v1/img2img", status_code);
    SendHttpResponse(client_fd, status_code, "application/json", resp.data(), resp.size());
    ::close(client_fd);
    return;
  }

  if (method == "POST" &&
      (path == "/api/upscale" || path == "/sdapi/v1/extra-single-image")) {
    int status_code = 200;
    std::string resp =
        handle_post_upscale_json(body, path == "/sdapi/v1/extra-single-image", status_code);
    SendHttpResponse(client_fd, status_code, "application/json", resp.data(), resp.size());
    ::close(client_fd);
    return;
  }

  if (method == "GET" && path.rfind("/api/video/", 0) == 0) {
    const std::string fname = path.substr(11);
    if (fname.empty() || fname.find("..") != std::string::npos ||
        fname.find('/') != std::string::npos || fname.find('\\') != std::string::npos) {
      SendHttpResponse(client_fd, 400, "application/json", "{\"error\":\"Invalid filename\"}", 28);
      ::close(client_fd);
      return;
    }
    const fs::path vpath = fs::path(cfg_.output_dir.empty() ? "./outputs" : cfg_.output_dir) / fname;
    std::ifstream vf(vpath, std::ios::binary | std::ios::ate);
    if (!vf.is_open()) {
      SendHttpResponse(client_fd, 404, "application/json", "{\"error\":\"Video not found\"}", 27);
      ::close(client_fd);
      return;
    }
    const size_t total_size = static_cast<size_t>(vf.tellg());
    vf.seekg(0);

    std::string hdr_low = headers;
    std::transform(hdr_low.begin(), hdr_low.end(), hdr_low.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    size_t r_pos = hdr_low.find("range: bytes=");
    bool send_partial = false;
    size_t range_start = 0;
    size_t range_end = (total_size > 0) ? (total_size - 1) : 0;
    if (r_pos != std::string::npos && total_size > 0) {
      size_t val_start = r_pos + 13;
      size_t dash = hdr_low.find('-', val_start);
      size_t eol = hdr_low.find('\r', val_start);
      if (dash != std::string::npos && (eol == std::string::npos || dash < eol)) {
        const std::string s_part = hdr_low.substr(val_start, dash - val_start);
        const std::string e_part =
            (eol != std::string::npos) ? hdr_low.substr(dash + 1, eol - dash - 1)
                                       : hdr_low.substr(dash + 1);
        if (!s_part.empty()) {
          range_start = static_cast<size_t>(std::strtoull(s_part.c_str(), nullptr, 10));
          if (!e_part.empty() && std::isdigit(static_cast<unsigned char>(e_part[0]))) {
            range_end = static_cast<size_t>(std::strtoull(e_part.c_str(), nullptr, 10));
          } else {
            range_end = total_size - 1;
          }
          if (range_start < total_size) {
            range_end = std::min(range_end, total_size - 1);
            if (range_start <= range_end) {
              send_partial = true;
            }
          }
        }
      }
    }

    const size_t send_len =
        (total_size == 0) ? 0 : (send_partial ? (range_end - range_start + 1) : total_size);
    std::vector<char> vbytes(send_len);
    if (send_len > 0) {
      if (send_partial) {
        vf.seekg(static_cast<std::streamoff>(range_start));
      }
      vf.read(vbytes.data(), static_cast<std::streamsize>(send_len));
    }

    std::ostringstream hdr;
    if (send_partial) {
      hdr << "HTTP/1.1 206 Partial Content\r\n"
          << "Content-Range: bytes " << range_start << "-" << range_end << "/" << total_size
          << "\r\n";
    } else {
      hdr << "HTTP/1.1 200 OK\r\n";
    }
    hdr << "Content-Type: video/mp4\r\n"
        << "Accept-Ranges: bytes\r\n"
        << "Content-Length: " << send_len << "\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Range\r\n"
        << "Connection: close\r\n\r\n";
    const std::string hstr = hdr.str();
    if (SendAll(client_fd, hstr.data(), hstr.size()) && send_len > 0) {
      SendAll(client_fd, vbytes.data(), send_len);
    }
    ::close(client_fd);
    return;
  }

  const std::string not_found = "{\"error\":\"Route not found\"}";
  SendHttpResponse(client_fd, 404, "application/json", not_found.data(), not_found.size());
  ::close(client_fd);
}

}  // namespace betterdiff::server
