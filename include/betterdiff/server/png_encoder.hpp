#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace betterdiff::server {

struct PngMetadata {
  std::string prompt;
  std::string negative_prompt;
  std::string sampler = "Euler";
  std::string model_name;
  int steps = 20;
  float cfg_scale = 7.0f;
  int64_t seed = 42;
  int width = 512;
  int height = 512;
  bool teacache = false;

  std::string format_a1111_parameters() const;
};

// Scratch-built RFC-1950 / RFC-1951 LZ77 + Fixed-Huffman DEFLATE + PNG Chunk Writer.
// Zero external dependency on zlib or libpng.
class PngEncoder {
 public:
  // Encodes interleaved RGB8 [height * width * 3] into a valid compressed PNG buffer in memory,
  // embedding A1111-compatible `tEXt` ("parameters") metadata when provided.
  static std::vector<uint8_t> encode_rgb8_to_memory(const uint8_t* rgb8, int width, int height,
                                                    const PngMetadata* metadata = nullptr);

  static bool write_rgb8_to_file(const std::string& path, const uint8_t* rgb8, int width,
                                 int height, const PngMetadata* metadata = nullptr);

  static uint32_t crc32(const uint8_t* data, size_t len) noexcept;
  static uint32_t adler32(const uint8_t* data, size_t len) noexcept;
  static std::vector<uint8_t> zlib_compress(const uint8_t* data, size_t len);
  static std::vector<uint8_t> zlib_decompress(const uint8_t* data, size_t len);
  static std::string base64_encode(const uint8_t* data, size_t len);
  static std::vector<uint8_t> base64_decode(const std::string& b64);

  // Scratch PNG decoder supporting 8-bit Gray, RGB, Palette, Gray+Alpha, and RGBA images.
  static bool decode_png_from_memory(const uint8_t* data, size_t len,
                                     std::vector<uint8_t>& rgb8_out,
                                     std::vector<uint8_t>& alpha_out, int& width_out,
                                     int& height_out);
  static bool decode_png_from_file(const std::string& path, std::vector<uint8_t>& rgb8_out,
                                   std::vector<uint8_t>& alpha_out, int& width_out,
                                   int& height_out);
};

std::vector<uint8_t> ResizeRgb8Bilinear(const uint8_t* src, int src_w, int src_h, int dst_w,
                                        int dst_h);
std::vector<uint8_t> ResizeMaskBilinear(const uint8_t* src, int src_w, int src_h, int dst_w,
                                        int dst_h);

}  // namespace betterdiff::server
