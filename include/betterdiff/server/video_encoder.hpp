#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace betterdiff::server {

// Zero-linked-library MP4 muxer piping raw RGB24 frames to host ffmpeg (libx264/yuv420p),
// with pure-C++ numbered PNG sequence fallback when ffmpeg is absent.
class VideoEncoder {
 public:
  static bool encode_mp4(const std::vector<std::vector<uint8_t>>& frames_rgb8, int width,
                         int height, int fps, const std::string& out_mp4_path,
                         std::string* error_out = nullptr);
};

}  // namespace betterdiff::server
