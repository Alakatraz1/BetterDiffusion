#include "betterdiff/server/png_encoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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

std::vector<uint8_t> PngEncoder::base64_decode(const std::string& b64) {
  std::string clean = b64;
  if (auto comma = clean.find("base64,"); comma != std::string::npos) {
    clean = clean.substr(comma + 7);
  }
  static const auto dec_tab = []() {
    std::array<int8_t, 256> t{};
    t.fill(-1);
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; ++i) t[static_cast<unsigned char>(a[i])] = static_cast<int8_t>(i);
    return t;
  }();
  std::vector<uint8_t> out;
  out.reserve((clean.size() * 3) / 4);
  uint32_t val = 0;
  int valb = -8;
  for (unsigned char c : clean) {
    if (c == '=') break;
    int8_t d = dec_tab[c];
    if (d < 0) continue;
    val = (val << 6) + static_cast<uint32_t>(d);
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<uint8_t>((val >> valb) & 0xFFu));
      valb -= 8;
    }
  }
  return out;
}

namespace {

class InflateBitReader {
 public:
  InflateBitReader(const uint8_t* data, size_t len) : data_(data), len_(len) {}

  bool ensure(int nbits) {
    while (bit_count_ < nbits) {
      if (pos_ >= len_) return false;
      bit_buf_ |= static_cast<uint64_t>(data_[pos_++]) << bit_count_;
      bit_count_ += 8;
    }
    return true;
  }

  uint32_t read_bits(int nbits) {
    if (nbits == 0) return 0;
    if (!ensure(nbits)) {
      eof_ = true;
      return 0;
    }
    uint32_t v = static_cast<uint32_t>(bit_buf_ & ((1ULL << nbits) - 1ULL));
    bit_buf_ >>= nbits;
    bit_count_ -= nbits;
    return v;
  }

  void align_byte() {
    int drop = bit_count_ & 7;
    bit_buf_ >>= drop;
    bit_count_ -= drop;
  }

  bool read_raw_bytes(uint8_t* dst, size_t n) {
    align_byte();
    while (bit_count_ >= 8 && n > 0) {
      *dst++ = static_cast<uint8_t>(bit_buf_ & 0xFFu);
      bit_buf_ >>= 8;
      bit_count_ -= 8;
      --n;
    }
    if (pos_ + n > len_) {
      eof_ = true;
      return false;
    }
    if (n > 0) {
      std::memcpy(dst, data_ + pos_, n);
      pos_ += n;
    }
    return true;
  }

  bool ok() const noexcept { return !eof_; }
  size_t byte_pos() const noexcept { return pos_ - static_cast<size_t>(bit_count_ >> 3); }

 private:
  const uint8_t* data_;
  size_t len_;
  size_t pos_ = 0;
  uint64_t bit_buf_ = 0;
  int bit_count_ = 0;
  bool eof_ = false;
};

struct InflateHuffTree {
  static constexpr int kMaxBits = 15;
  int count[kMaxBits + 1]{};
  std::vector<int> symbols;

  bool build(const int* lengths, int num_syms) {
    std::memset(count, 0, sizeof(count));
    int max_len = 0;
    for (int i = 0; i < num_syms; ++i) {
      if (lengths[i] < 0 || lengths[i] > kMaxBits) return false;
      if (lengths[i] > 0) {
        ++count[lengths[i]];
        max_len = std::max(max_len, lengths[i]);
      }
    }
    if (max_len == 0) return true;
    int offs[kMaxBits + 1]{};
    for (int l = 1; l < kMaxBits; ++l) {
      offs[l + 1] = offs[l] + count[l];
    }
    symbols.assign(offs[kMaxBits] + count[kMaxBits], 0);
    for (int s = 0; s < num_syms; ++s) {
      if (lengths[s] != 0) {
        symbols[offs[lengths[s]]++] = s;
      }
    }
    return true;
  }

  int decode(InflateBitReader& br) const {
    int code = 0;
    int first = 0;
    int index = 0;
    for (int len = 1; len <= kMaxBits; ++len) {
      code |= static_cast<int>(br.read_bits(1));
      if (!br.ok()) return -1;
      int cnt = count[len];
      if (code - cnt < first) {
        int idx = index + (code - first);
        return (idx >= 0 && idx < static_cast<int>(symbols.size())) ? symbols[idx] : -1;
      }
      index += cnt;
      first += cnt;
      first <<= 1;
      code <<= 1;
    }
    return -1;
  }
};

uint32_t ReadBe32(const uint8_t* p) noexcept {
  return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
         (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

}  // namespace

std::vector<uint8_t> PngEncoder::zlib_decompress(const uint8_t* data, size_t len) {
  if (data == nullptr || len < 6) return {};
  uint8_t cmf = data[0], flg = data[1];
  if ((cmf & 0x0Fu) != 8u || ((static_cast<uint16_t>(cmf) * 256u + flg) % 31u) != 0u) {
    return {};
  }
  size_t hdr_len = (flg & 0x20u) ? 6 : 2;
  if (len <= hdr_len + 4) return {};

  InflateBitReader br(data + hdr_len, len - hdr_len - 4);
  std::vector<uint8_t> out;

  static constexpr int kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13, 15,  17, 19,  23, 27,
                                       31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
  static constexpr int kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                        2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
  static constexpr int kDistBase[30] = {1,    2,    3,    4,    5,    7,    9,    13,   17,   25,
                                        33,   49,   65,   97,   129,  193,  257,  385,  513,  769,
                                        1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
  static constexpr int kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                         6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

  uint32_t bfinal = 0;
  do {
    bfinal = br.read_bits(1);
    uint32_t btype = br.read_bits(2);
    if (!br.ok()) return {};

    if (btype == 0) {
      uint8_t hdr[4];
      if (!br.read_raw_bytes(hdr, 4)) return {};
      uint16_t blen = static_cast<uint16_t>(hdr[0]) | (static_cast<uint16_t>(hdr[1]) << 8);
      uint16_t nlen = static_cast<uint16_t>(hdr[2]) | (static_cast<uint16_t>(hdr[3]) << 8);
      if (static_cast<uint16_t>(~blen) != nlen) return {};
      size_t old_sz = out.size();
      out.resize(old_sz + blen);
      if (!br.read_raw_bytes(out.data() + old_sz, blen)) return {};
    } else if (btype == 1 || btype == 2) {
      InflateHuffTree lit_tree, dist_tree;
      if (btype == 1) {
        int lit_len[288], dist_len[32];
        for (int i = 0; i <= 143; ++i) lit_len[i] = 8;
        for (int i = 144; i <= 255; ++i) lit_len[i] = 9;
        for (int i = 256; i <= 279; ++i) lit_len[i] = 7;
        for (int i = 280; i <= 287; ++i) lit_len[i] = 8;
        for (int i = 0; i < 32; ++i) dist_len[i] = 5;
        lit_tree.build(lit_len, 288);
        dist_tree.build(dist_len, 32);
      } else {
        int hlit = static_cast<int>(br.read_bits(5)) + 257;
        int hdist = static_cast<int>(br.read_bits(5)) + 1;
        int hclen = static_cast<int>(br.read_bits(4)) + 4;
        if (!br.ok() || hlit > 286 || hdist > 30) return {};
        static constexpr int kClOrder[19] = {16, 17, 18, 0, 8,  7, 9,  6, 10, 5,
                                             11, 4,  12, 3, 13, 2, 14, 1, 15};
        int cl_len[19]{};
        for (int i = 0; i < hclen; ++i) cl_len[kClOrder[i]] = static_cast<int>(br.read_bits(3));
        InflateHuffTree cl_tree;
        if (!br.ok() || !cl_tree.build(cl_len, 19)) return {};

        std::vector<int> all_len(static_cast<size_t>(hlit + hdist), 0);
        int idx = 0;
        while (idx < hlit + hdist) {
          int sym = cl_tree.decode(br);
          if (sym < 0) return {};
          if (sym < 16) {
            all_len[idx++] = sym;
          } else {
            int rep = 0, val = 0;
            if (sym == 16) {
              if (idx == 0) return {};
              val = all_len[idx - 1];
              rep = 3 + static_cast<int>(br.read_bits(2));
            } else if (sym == 17) {
              val = 0;
              rep = 3 + static_cast<int>(br.read_bits(3));
            } else {
              val = 0;
              rep = 11 + static_cast<int>(br.read_bits(7));
            }
            if (!br.ok() || idx + rep > hlit + hdist) return {};
            for (int r = 0; r < rep; ++r) all_len[idx++] = val;
          }
        }
        if (!lit_tree.build(all_len.data(), hlit) || !dist_tree.build(all_len.data() + hlit, hdist)) {
          return {};
        }
      }

      for (;;) {
        int sym = lit_tree.decode(br);
        if (sym < 0) return {};
        if (sym < 256) {
          out.push_back(static_cast<uint8_t>(sym));
        } else if (sym == 256) {
          break;
        } else {
          int lidx = sym - 257;
          if (lidx >= 29) return {};
          int mlen = kLenBase[lidx] + static_cast<int>(br.read_bits(kLenExtra[lidx]));
          int dsym = dist_tree.decode(br);
          if (!br.ok() || dsym < 0 || dsym >= 30) return {};
          int dist = kDistBase[dsym] + static_cast<int>(br.read_bits(kDistExtra[dsym]));
          if (!br.ok() || dist <= 0 || static_cast<size_t>(dist) > out.size()) return {};
          for (int k = 0; k < mlen; ++k) {
            out.push_back(out[out.size() - static_cast<size_t>(dist)]);
          }
        }
      }
    } else {
      return {};
    }
  } while (!bfinal);

  return out;
}

bool PngEncoder::decode_png_from_memory(const uint8_t* data, size_t len,
                                        std::vector<uint8_t>& rgb8_out,
                                        std::vector<uint8_t>& alpha_out, int& width_out,
                                        int& height_out) {
  static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
  if (data == nullptr || len < 33 || std::memcmp(data, kSig, 8) != 0) return false;

  int width = 0, height = 0, bit_depth = 0, color_type = -1, interlace = 0;
  std::vector<uint8_t> palette;
  std::vector<uint8_t> idat;

  size_t pos = 8;
  while (pos + 12 <= len) {
    uint32_t clen = ReadBe32(data + pos);
    const char* ctype = reinterpret_cast<const char*>(data + pos + 4);
    pos += 8;
    if (pos + clen + 4 > len) return false;
    const uint8_t* cdata = data + pos;

    if (std::memcmp(ctype, "IHDR", 4) == 0 && clen >= 13) {
      width = static_cast<int>(ReadBe32(cdata));
      height = static_cast<int>(ReadBe32(cdata + 4));
      bit_depth = cdata[8];
      color_type = cdata[9];
      interlace = cdata[12];
    } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
      palette.assign(cdata, cdata + clen);
    } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
      idat.insert(idat.end(), cdata, cdata + clen);
    } else if (std::memcmp(ctype, "IEND", 4) == 0) {
      break;
    }
    pos += clen + 4;
  }

  if (width <= 0 || height <= 0 || bit_depth != 8 || interlace != 0 || idat.empty()) return false;
  int bpp = 0;
  switch (color_type) {
    case 0: bpp = 1; break;  // Gray
    case 2: bpp = 3; break;  // RGB
    case 3: bpp = 1; break;  // Palette
    case 4: bpp = 2; break;  // Gray+Alpha
    case 6: bpp = 4; break;  // RGBA
    default: return false;
  }

  std::vector<uint8_t> raw = zlib_decompress(idat.data(), idat.size());
  const size_t stride = static_cast<size_t>(width) * bpp;
  if (raw.size() < static_cast<size_t>(height) * (stride + 1)) return false;

  std::vector<uint8_t> recon(static_cast<size_t>(height) * stride, 0);
  for (int y = 0; y < height; ++y) {
    const uint8_t* src = raw.data() + static_cast<size_t>(y) * (stride + 1);
    uint8_t ftype = src[0];
    const uint8_t* in = src + 1;
    uint8_t* dst = recon.data() + static_cast<size_t>(y) * stride;
    const uint8_t* up = (y > 0) ? (recon.data() + static_cast<size_t>(y - 1) * stride) : nullptr;
    for (size_t x = 0; x < stride; ++x) {
      int a = (x >= static_cast<size_t>(bpp)) ? dst[x - bpp] : 0;
      int b = up ? up[x] : 0;
      int c = (up && x >= static_cast<size_t>(bpp)) ? up[x - bpp] : 0;
      uint8_t val = in[x];
      if (ftype == 1) val = static_cast<uint8_t>(val + a);
      else if (ftype == 2) val = static_cast<uint8_t>(val + b);
      else if (ftype == 3) val = static_cast<uint8_t>(val + ((a + b) >> 1));
      else if (ftype == 4) val = static_cast<uint8_t>(val + PaethPredictor(a, b, c));
      else if (ftype != 0) return false;
      dst[x] = val;
    }
  }

  const size_t npix = static_cast<size_t>(width) * height;
  rgb8_out.resize(npix * 3);
  alpha_out.clear();
  bool has_alpha = (color_type == 4 || color_type == 6);
  if (has_alpha) alpha_out.resize(npix);

  for (size_t i = 0; i < npix; ++i) {
    if (color_type == 0) {
      rgb8_out[i * 3 + 0] = rgb8_out[i * 3 + 1] = rgb8_out[i * 3 + 2] = recon[i];
    } else if (color_type == 2) {
      rgb8_out[i * 3 + 0] = recon[i * 3 + 0];
      rgb8_out[i * 3 + 1] = recon[i * 3 + 1];
      rgb8_out[i * 3 + 2] = recon[i * 3 + 2];
    } else if (color_type == 3) {
      size_t pi = static_cast<size_t>(recon[i]) * 3;
      if (pi + 2 < palette.size()) {
        rgb8_out[i * 3 + 0] = palette[pi + 0];
        rgb8_out[i * 3 + 1] = palette[pi + 1];
        rgb8_out[i * 3 + 2] = palette[pi + 2];
      }
    } else if (color_type == 4) {
      rgb8_out[i * 3 + 0] = rgb8_out[i * 3 + 1] = rgb8_out[i * 3 + 2] = recon[i * 2];
      alpha_out[i] = recon[i * 2 + 1];
    } else if (color_type == 6) {
      rgb8_out[i * 3 + 0] = recon[i * 4 + 0];
      rgb8_out[i * 3 + 1] = recon[i * 4 + 1];
      rgb8_out[i * 3 + 2] = recon[i * 4 + 2];
      alpha_out[i] = recon[i * 4 + 3];
    }
  }
  width_out = width;
  height_out = height;
  return true;
}

bool PngEncoder::decode_png_from_file(const std::string& path, std::vector<uint8_t>& rgb8_out,
                                      std::vector<uint8_t>& alpha_out, int& width_out,
                                      int& height_out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f.is_open()) return false;
  auto sz = f.tellg();
  if (sz <= 0) return false;
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(buf.data()), sz);
  return decode_png_from_memory(buf.data(), buf.size(), rgb8_out, alpha_out, width_out, height_out);
}

std::vector<uint8_t> ResizeRgb8Bilinear(const uint8_t* src, int src_w, int src_h, int dst_w,
                                        int dst_h) {
  std::vector<uint8_t> out(static_cast<size_t>(dst_w) * dst_h * 3);
  if (src == nullptr || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return out;
  for (int y = 0; y < dst_h; ++y) {
    float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(src_h) / dst_h - 0.5f;
    int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, src_h - 1);
    int y1 = std::min(y0 + 1, src_h - 1);
    float fy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
    for (int x = 0; x < dst_w; ++x) {
      float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(src_w) / dst_w - 0.5f;
      int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, src_w - 1);
      int x1 = std::min(x0 + 1, src_w - 1);
      float fx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
      for (int c = 0; c < 3; ++c) {
        float v00 = src[(y0 * src_w + x0) * 3 + c];
        float v01 = src[(y0 * src_w + x1) * 3 + c];
        float v10 = src[(y1 * src_w + x0) * 3 + c];
        float v11 = src[(y1 * src_w + x1) * 3 + c];
        float v = (v00 * (1.0f - fx) + v01 * fx) * (1.0f - fy) +
                  (v10 * (1.0f - fx) + v11 * fx) * fy;
        out[(y * dst_w + x) * 3 + c] = static_cast<uint8_t>(std::clamp(v + 0.5f, 0.0f, 255.0f));
      }
    }
  }
  return out;
}

std::vector<uint8_t> ResizeMaskBilinear(const uint8_t* src, int src_w, int src_h, int dst_w,
                                        int dst_h) {
  std::vector<uint8_t> out(static_cast<size_t>(dst_w) * dst_h);
  if (src == nullptr || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return out;
  for (int y = 0; y < dst_h; ++y) {
    float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(src_h) / dst_h - 0.5f;
    int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, src_h - 1);
    int y1 = std::min(y0 + 1, src_h - 1);
    float fy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
    for (int x = 0; x < dst_w; ++x) {
      float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(src_w) / dst_w - 0.5f;
      int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, src_w - 1);
      int x1 = std::min(x0 + 1, src_w - 1);
      float fx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
      float v00 = src[y0 * src_w + x0], v01 = src[y0 * src_w + x1];
      float v10 = src[y1 * src_w + x0], v11 = src[y1 * src_w + x1];
      float v = (v00 * (1.0f - fx) + v01 * fx) * (1.0f - fy) +
                (v10 * (1.0f - fx) + v11 * fx) * fy;
      out[y * dst_w + x] = static_cast<uint8_t>(std::clamp(v + 0.5f, 0.0f, 255.0f));
    }
  }
  return out;
}

}  // namespace betterdiff::server
