#include "betterdiff/server/png_encoder.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace betterdiff::server {

std::string PngMetadata::format_a1111_parameters() const {
  std::ostringstream ss;
  ss << prompt << "\n";
  if (!negative_prompt.empty()) {
    ss << "Negative prompt: " << negative_prompt << "\n";
  }
  ss << "Steps: " << steps << ", Sampler: " << sampler << ", CFG scale: " << std::fixed
     << std::setprecision(1) << cfg_scale << ", Seed: " << seed << ", Size: " << width << "x"
     << height;
  if (!model_name.empty()) {
    ss << ", Model: " << model_name;
  }
  if (teacache) {
    ss << ", TeaCache: enabled";
  }
  ss << ", Version: betterdiff-1.0";
  return ss.str();
}

namespace {

const std::array<uint32_t, 256>& GetCrc32Table() noexcept {
  static const std::array<uint32_t, 256> table = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t n = 0; n < 256; ++n) {
      uint32_t c = n;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[n] = c;
    }
    return t;
  }();
  return table;
}

// LSB-first bit writer required by RFC-1951 DEFLATE.
class DeflateBitWriter {
 public:
  explicit DeflateBitWriter(std::vector<uint8_t>& out) : out_(out) {}

  // Writes `nbits` LSB-first (used for block headers and extra bits).
  void write_bits_lsb(uint32_t val, int nbits) {
    bit_buf_ |= (static_cast<uint64_t>(val) << bit_count_);
    bit_count_ += nbits;
    flush_bytes();
  }

  // Writes a Huffman code of `nbits` MSB-first into the LSB-first stream.
  void write_huffman_msb(uint32_t code, int nbits) {
    uint32_t rev = 0;
    for (int i = 0; i < nbits; ++i) {
      rev = (rev << 1) | ((code >> i) & 1u);
    }
    write_bits_lsb(rev, nbits);
  }

  void write_fixed_sym(int sym) {
    if (sym <= 143) {
      write_huffman_msb(static_cast<uint32_t>(0x30 + sym), 8);
    } else if (sym <= 255) {
      write_huffman_msb(static_cast<uint32_t>(0x190 + (sym - 144)), 9);
    } else if (sym <= 279) {
      write_huffman_msb(static_cast<uint32_t>(sym - 256), 7);
    } else {
      write_huffman_msb(static_cast<uint32_t>(0xC0 + (sym - 280)), 8);
    }
  }

  void write_length_dist(int length, int dist) {
    // Length symbol (257..285) per RFC-1951 Section 3.2.5
    static constexpr int kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13, 15,  17, 19,  23, 27,
                                         31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static constexpr int kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                          2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    int lcode = 28;
    for (int i = 0; i < 28; ++i) {
      if (length < kLenBase[i + 1]) {
        lcode = i;
        break;
      }
    }
    write_fixed_sym(257 + lcode);
    if (kLenExtra[lcode] > 0) {
      write_bits_lsb(static_cast<uint32_t>(length - kLenBase[lcode]), kLenExtra[lcode]);
    }

    // Distance symbol (0..29) per RFC-1951 Section 3.2.5
    static constexpr int kDistBase[30] = {1,    2,    3,    4,    5,    7,    9,    13,   17,   25,
                                          33,   49,   65,   97,   129,  193,  257,  385,  513,  769,
                                          1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static constexpr int kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                           6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    int dcode = 29;
    for (int i = 0; i < 29; ++i) {
      if (dist < kDistBase[i + 1]) {
        dcode = i;
        break;
      }
    }
    write_huffman_msb(static_cast<uint32_t>(dcode), 5);
    if (kDistExtra[dcode] > 0) {
      write_bits_lsb(static_cast<uint32_t>(dist - kDistBase[dcode]), kDistExtra[dcode]);
    }
  }

  void finish_byte_align() {
    if (bit_count_ > 0) {
      out_.push_back(static_cast<uint8_t>(bit_buf_ & 0xFFu));
      bit_buf_ = 0;
      bit_count_ = 0;
    }
  }

 private:
  void flush_bytes() {
    while (bit_count_ >= 8) {
      out_.push_back(static_cast<uint8_t>(bit_buf_ & 0xFFu));
      bit_buf_ >>= 8;
      bit_count_ -= 8;
    }
  }

  std::vector<uint8_t>& out_;
  uint64_t bit_buf_ = 0;
  int bit_count_ = 0;
};

inline uint8_t PaethPredictor(int a, int b, int c) noexcept {
  int p = a + b - c;
  int pa = std::abs(p - a);
  int pb = std::abs(p - b);
  int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return static_cast<uint8_t>(a);
  if (pb <= pc) return static_cast<uint8_t>(b);
  return static_cast<uint8_t>(c);
}

void WriteBe32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

void AppendPngChunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* payload,
                    size_t len) {
  WriteBe32(out, static_cast<uint32_t>(len));
  const size_t crc_start = out.size();
  out.insert(out.end(), reinterpret_cast<const uint8_t*>(type),
             reinterpret_cast<const uint8_t*>(type) + 4);
  if (payload != nullptr && len > 0) {
    out.insert(out.end(), payload, payload + len);
  }
  const uint32_t crc = PngEncoder::crc32(out.data() + crc_start, 4 + len);
  WriteBe32(out, crc);
}

}  // namespace

uint32_t PngEncoder::crc32(const uint8_t* data, size_t len) noexcept {
  const auto& table = GetCrc32Table();
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    c = table[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
  }
  return c ^ 0xFFFFFFFFu;
}

uint32_t PngEncoder::adler32(const uint8_t* data, size_t len) noexcept {
  constexpr uint32_t kModAdler = 65521u;
  uint32_t a = 1;
  uint32_t b = 0;
  size_t i = 0;
  while (i < len) {
    size_t chunk = std::min<size_t>(5552, len - i);
    for (size_t j = 0; j < chunk; ++j) {
      a += data[i + j];
      b += a;
    }
    a %= kModAdler;
    b %= kModAdler;
    i += chunk;
  }
  return (b << 16) | a;
}

std::vector<uint8_t> PngEncoder::zlib_compress(const uint8_t* data, size_t len) {
  std::vector<uint8_t> z;
  z.reserve(len / 2 + 128);

  // ZLIB RFC-1950 header: CMF = 0x78 (Deflate, 32K window), FLG = 0x9C ((0x78*256 + 0x9C) % 31 == 0)
  z.push_back(0x78u);
  z.push_back(0x9Cu);

  DeflateBitWriter bw(z);
  // Final block (BFINAL=1), Fixed Huffman codes (BTYPE=01 -> 1 in 2 LSB bits)
  bw.write_bits_lsb(1u, 1);
  bw.write_bits_lsb(1u, 2);

  // Fast 32K-window hash-chain LZ77 match finder
  constexpr size_t kHashBits = 15;
  constexpr size_t kHashSize = 1u << kHashBits;
  std::vector<int32_t> head(kHashSize, -1);
  std::vector<int32_t> prev(32768, -1);

  auto hash3 = [&](size_t p) -> uint32_t {
    uint32_t v = (static_cast<uint32_t>(data[p]) << 16) |
                 (static_cast<uint32_t>(data[p + 1]) << 8) | static_cast<uint32_t>(data[p + 2]);
    return (v * 2654435761u) >> (32 - kHashBits);
  };

  size_t pos = 0;
  while (pos < len) {
    int best_len = 0;
    int best_dist = 0;

    if (pos + 3 <= len) {
      const uint32_t h = hash3(pos);
      int32_t cand = head[h];
      prev[pos & 32767] = cand;
      head[h] = static_cast<int32_t>(pos);

      int chain_steps = 0;
      const int max_match = static_cast<int>(std::min<size_t>(258, len - pos));
      while (cand >= 0 && (static_cast<int64_t>(pos) - cand) <= 32768 && chain_steps < 24) {
        ++chain_steps;
        const size_t cpos = static_cast<size_t>(cand);
        if (data[cpos + best_len] == data[pos + best_len] && data[cpos] == data[pos]) {
          int mlen = 0;
          while (mlen < max_match && data[cpos + mlen] == data[pos + mlen]) {
            ++mlen;
          }
          if (mlen >= 3 && mlen > best_len) {
            best_len = mlen;
            best_dist = static_cast<int>(pos - cpos);
            if (best_len >= 128) break;
          }
        }
        cand = prev[cpos & 32767];
      }
    }

    if (best_len >= 3) {
      bw.write_length_dist(best_len, best_dist);
      for (int k = 1; k < best_len; ++k) {
        if (pos + k + 3 <= len) {
          uint32_t hk = hash3(pos + k);
          prev[(pos + k) & 32767] = head[hk];
          head[hk] = static_cast<int32_t>(pos + k);
        }
      }
      pos += static_cast<size_t>(best_len);
    } else {
      bw.write_fixed_sym(static_cast<int>(data[pos]));
      ++pos;
    }
  }

  bw.write_fixed_sym(256);  // End-of-block symbol
  bw.finish_byte_align();

  WriteBe32(z, adler32(data, len));
  return z;
}

std::vector<uint8_t> PngEncoder::encode_rgb8_to_memory(const uint8_t* rgb8, int width, int height,
                                                       const PngMetadata* metadata) {
  if (rgb8 == nullptr || width <= 0 || height <= 0) {
    return {};
  }

  const size_t stride = static_cast<size_t>(width) * 3;
  std::vector<uint8_t> filtered(static_cast<size_t>(height) * (stride + 1));

  // Apply PNG Filter Type 4 (Paeth) per scanline for crisp lossless compression ratio.
  for (int y = 0; y < height; ++y) {
    const uint8_t* cur = rgb8 + static_cast<size_t>(y) * stride;
    const uint8_t* up = (y > 0) ? (rgb8 + static_cast<size_t>(y - 1) * stride) : nullptr;
    uint8_t* dst = filtered.data() + static_cast<size_t>(y) * (stride + 1);
    dst[0] = 4;  // Paeth filter byte
    for (size_t x = 0; x < stride; ++x) {
      int a = (x >= 3) ? cur[x - 3] : 0;
      int b = (up != nullptr) ? up[x] : 0;
      int c = (up != nullptr && x >= 3) ? up[x - 3] : 0;
      dst[1 + x] = static_cast<uint8_t>(cur[x] - PaethPredictor(a, b, c));
    }
  }

  std::vector<uint8_t> idat_payload = zlib_compress(filtered.data(), filtered.size());

  std::vector<uint8_t> png;
  png.reserve(idat_payload.size() + 512);

  // 8-byte PNG signature
  static constexpr uint8_t kPngSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  png.insert(png.end(), kPngSig, kPngSig + 8);

  // IHDR chunk (13 bytes)
  std::vector<uint8_t> ihdr;
  ihdr.reserve(13);
  WriteBe32(ihdr, static_cast<uint32_t>(width));
  WriteBe32(ihdr, static_cast<uint32_t>(height));
  ihdr.push_back(8);  // 8-bit depth
  ihdr.push_back(2);  // Color type 2 = Truecolor RGB
  ihdr.push_back(0);  // Compression = Deflate
  ihdr.push_back(0);  // Filter = Adaptive
  ihdr.push_back(0);  // Interlace = None
  AppendPngChunk(png, "IHDR", ihdr.data(), ihdr.size());

  // Optional A1111 `tEXt` ("parameters\0<text>") metadata chunk
  if (metadata != nullptr) {
    std::string params = metadata->format_a1111_parameters();
    std::vector<uint8_t> text_chunk;
    const std::string keyword = "parameters";
    text_chunk.insert(text_chunk.end(), keyword.begin(), keyword.end());
    text_chunk.push_back(0);
    text_chunk.insert(text_chunk.end(), params.begin(), params.end());
    AppendPngChunk(png, "tEXt", text_chunk.data(), text_chunk.size());
  }

  // IDAT chunk
  AppendPngChunk(png, "IDAT", idat_payload.data(), idat_payload.size());

  // IEND chunk
  AppendPngChunk(png, "IEND", nullptr, 0);
  return png;
}

bool PngEncoder::write_rgb8_to_file(const std::string& path, const uint8_t* rgb8, int width,
                                    int height, const PngMetadata* metadata) {
  auto bytes = encode_rgb8_to_memory(rgb8, width, height, metadata);
  if (bytes.empty()) return false;
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) return false;
  out.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  return out.good();
}

std::string PngEncoder::base64_encode(const uint8_t* data, size_t len) {
  static constexpr char kAlphabet[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + 2) / 3) * 4);

  size_t i = 0;
  while (i + 3 <= len) {
    uint32_t triple = (static_cast<uint32_t>(data[i]) << 16) |
                      (static_cast<uint32_t>(data[i + 1]) << 8) | static_cast<uint32_t>(data[i + 2]);
    out.push_back(kAlphabet[(triple >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(triple >> 12) & 0x3Fu]);
    out.push_back(kAlphabet[(triple >> 6) & 0x3Fu]);
    out.push_back(kAlphabet[triple & 0x3Fu]);
    i += 3;
  }

  if (i < len) {
    uint32_t rem = static_cast<uint32_t>(data[i]) << 16;
    if (i + 1 < len) rem |= static_cast<uint32_t>(data[i + 1]) << 8;
    out.push_back(kAlphabet[(rem >> 18) & 0x3Fu]);
    out.push_back(kAlphabet[(rem >> 12) & 0x3Fu]);
    out.push_back((i + 1 < len) ? kAlphabet[(rem >> 6) & 0x3Fu] : '=');
    out.push_back('=');
  }
  return out;
}

}  // namespace betterdiff::server
