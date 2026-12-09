#include "betterdiff/server/video_encoder.hpp"

#include "betterdiff/server/png_encoder.hpp"

#include <filesystem>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace betterdiff::server {

bool VideoEncoder::encode_mp4(const std::vector<std::vector<uint8_t>>& frames_rgb8, int width,
                              int height, int fps, const std::string& out_mp4_path,
                              std::string* error_out) {
  if (frames_rgb8.empty() || width <= 0 || height <= 0 || out_mp4_path.empty()) {
    if (error_out) *error_out = "Empty frame list or invalid video dimensions";
    return false;
  }
  const size_t expected_bytes = static_cast<size_t>(width) * height * 3;
  for (size_t i = 0; i < frames_rgb8.size(); ++i) {
    if (frames_rgb8[i].size() != expected_bytes) {
      if (error_out) *error_out = "Frame buffer size mismatch";
      return false;
    }
  }

  fs::path out_p(out_mp4_path);
  if (out_p.has_parent_path()) {
    fs::create_directories(out_p.parent_path());
  }

#if !defined(_WIN32)
  // Pipe raw RGB24 directly to host ffmpeg via fork/execvp (zero shell involvement).
  int pipefd[2];
  if (::pipe(pipefd) == 0) {
    pid_t pid = ::fork();
    if (pid == 0) {
      ::close(pipefd[1]);
      ::dup2(pipefd[0], STDIN_FILENO);
      ::close(pipefd[0]);
      std::string size_arg = std::to_string(width) + "x" + std::to_string(height);
      std::string fps_arg = std::to_string(std::max(1, fps));
      const char* argv[] = {
          "ffmpeg",       "-y",          "-loglevel", "error",      "-f",      "rawvideo",
          "-pix_fmt",     "rgb24",       "-s",        size_arg.c_str(), "-r",   fps_arg.c_str(),
          "-i",           "pipe:0",      "-c:v",      "libx264",    "-pix_fmt", "yuv420p",
          "-crf",         "18",          "-preset",   "medium",     "-movflags", "+faststart",
          out_mp4_path.c_str(), nullptr};
      ::execvp("ffmpeg", const_cast<char* const*>(argv));
      ::_exit(127);
    } else if (pid > 0) {
      ::close(pipefd[0]);
      bool write_ok = true;
      for (const auto& frame : frames_rgb8) {
        size_t off = 0;
        while (off < frame.size()) {
          ssize_t n = ::write(pipefd[1], frame.data() + off, frame.size() - off);
          if (n <= 0) {
            write_ok = false;
            break;
          }
          off += static_cast<size_t>(n);
        }
        if (!write_ok) break;
      }
      ::close(pipefd[1]);
      int status = 0;
      ::waitpid(pid, &status, 0);
      if (write_ok && WIFEXITED(status) && WEXITSTATUS(status) == 0 && fs::exists(out_mp4_path)) {
        return true;
      }
    } else {
      ::close(pipefd[0]);
      ::close(pipefd[1]);
    }
  }
#endif

  // Pure-C++ fallback: write numbered PNG sequence next to out_mp4_path
  fs::path stem_dir = out_p.parent_path() / (out_p.stem().string() + "_frames");
  fs::create_directories(stem_dir);
  for (size_t i = 0; i < frames_rgb8.size(); ++i) {
    char name[32];
    std::snprintf(name, sizeof(name), "frame_%04zu.png", i);
    PngEncoder::write_rgb8_to_file((stem_dir / name).string(), frames_rgb8[i].data(), width, height);
  }
  if (error_out) {
    *error_out = "ffmpeg unavailable; saved PNG sequence to " + stem_dir.string();
  }
  return false;
}

}  // namespace betterdiff::server
