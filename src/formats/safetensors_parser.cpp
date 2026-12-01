#include "betterdiff/formats/safetensors_parser.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace betterdiff::formats {

namespace {

WeightDType ParseSafetensorsDType(const std::string& s) {
  if (s == "F32") return WeightDType::F32;
  if (s == "F16") return WeightDType::F16;
  if (s == "BF16") return WeightDType::BF16;
  if (s == "F8_E4M3" || s == "FP8_E4M3") return WeightDType::FP8_E4M3;
  if (s == "I8") return WeightDType::I8;
  if (s == "U8") return WeightDType::U8;
  if (s == "I16") return WeightDType::I16;
  if (s == "I32") return WeightDType::I32;
  if (s == "I64") return WeightDType::I64;
  if (s == "F64") return WeightDType::F64;
  return WeightDType::UNKNOWN;
}

std::string ToSafetensorsDTypeStr(WeightDType dt) {
  switch (dt) {
    case WeightDType::F32: return "F32";
    case WeightDType::F16: return "F16";
    case WeightDType::BF16: return "BF16";
    case WeightDType::FP8_E4M3: return "F8_E4M3";
    case WeightDType::I8: return "I8";
    case WeightDType::U8: return "U8";
    case WeightDType::I32: return "I32";
    case WeightDType::I64: return "I64";
    default: return "F32";
  }
}

// Fast recursive-descent JSON lexer/parser tailored for Safetensors headers.
class SafetensorsJsonReader {
 public:
  SafetensorsJsonReader(const char* src, size_t len) : src_(src), len_(len) {}

  void parse_root(std::unordered_map<std::string, std::string>& meta_out,
                  std::vector<TensorInfo>& tensors_out) {
    skip_ws();
    expect('{');
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      return;
    }

    for (;;) {
      skip_ws();
      std::string key = parse_string();
      skip_ws();
      expect(':');
      skip_ws();

      if (key == "__metadata__") {
        parse_metadata_obj(meta_out);
      } else {
        tensors_out.push_back(parse_tensor_obj(key));
      }

      skip_ws();
      char c = peek();
      if (c == ',') {
        ++pos_;
        continue;
      }
      if (c == '}') {
        ++pos_;
        break;
      }
      throw std::runtime_error("Malformed Safetensors JSON root at byte " + std::to_string(pos_));
    }
  }

 private:
  void skip_ws() {
    while (pos_ < len_ && std::isspace(static_cast<unsigned char>(src_[pos_]))) {
      ++pos_;
    }
  }

  char peek() const {
    if (pos_ >= len_) {
      throw std::runtime_error("Unexpected end of Safetensors JSON header");
    }
    return src_[pos_];
  }

  void expect(char expected) {
    char c = peek();
    if (c != expected) {
      throw std::runtime_error(std::string("Expected '") + expected + "' but found '" + c +
                               "' in Safetensors JSON");
    }
    ++pos_;
  }

  std::string parse_string() {
    expect('"');
    std::string out;
    while (pos_ < len_) {
      char c = src_[pos_++];
      if (c == '"') {
        return out;
      }
      if (c == '\\') {
        if (pos_ >= len_) {
          throw std::runtime_error("Unterminated escape in Safetensors JSON string");
        }
        char esc = src_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u':
            if (pos_ + 4 <= len_) {
              pos_ += 4;
              out.push_back('?');
            }
            break;
          default: out.push_back(esc); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("Unterminated string in Safetensors JSON");
  }

  uint64_t parse_uint64() {
    skip_ws();
    uint64_t val = 0;
    bool any = false;
    while (pos_ < len_ && std::isdigit(static_cast<unsigned char>(src_[pos_]))) {
      val = val * 10 + static_cast<uint64_t>(src_[pos_++] - '0');
      any = true;
    }
    if (!any) {
      throw std::runtime_error("Expected integer in Safetensors JSON");
    }
    return val;
  }

  void skip_value() {
    skip_ws();
    char c = peek();
    if (c == '"') {
      (void)parse_string();
    } else if (c == '{') {
      ++pos_;
      skip_ws();
      if (peek() == '}') {
        ++pos_;
        return;
      }
      for (;;) {
        (void)parse_string();
        skip_ws();
        expect(':');
        skip_value();
        skip_ws();
        if (peek() == ',') {
          ++pos_;
          skip_ws();
        } else {
          expect('}');
          break;
        }
      }
    } else if (c == '[') {
      ++pos_;
      skip_ws();
      if (peek() == ']') {
        ++pos_;
        return;
      }
      for (;;) {
        skip_value();
        skip_ws();
        if (peek() == ',') {
          ++pos_;
          skip_ws();
        } else {
          expect(']');
          break;
        }
      }
    } else {
      while (pos_ < len_ && src_[pos_] != ',' && src_[pos_] != '}' && src_[pos_] != ']' &&
             !std::isspace(static_cast<unsigned char>(src_[pos_]))) {
        ++pos_;
      }
    }
  }

  void parse_metadata_obj(std::unordered_map<std::string, std::string>& meta_out) {
    expect('{');
    skip_ws();
    if (peek() == '}') {
      ++pos_;
      return;
    }
    for (;;) {
      skip_ws();
      std::string k = parse_string();
      skip_ws();
      expect(':');
      skip_ws();
      if (peek() == '"') {
        meta_out[k] = parse_string();
      } else {
        skip_value();
      }
      skip_ws();
      if (peek() == ',') {
        ++pos_;
      } else {
        expect('}');
        break;
      }
    }
  }

  TensorInfo parse_tensor_obj(const std::string& name) {
    TensorInfo ti;
    ti.name = name;
    expect('{');
    skip_ws();
    uint64_t begin_off = 0;
    uint64_t end_off = 0;

    if (peek() != '}') {
      for (;;) {
        skip_ws();
        std::string field = parse_string();
        skip_ws();
        expect(':');
        skip_ws();
        if (field == "dtype") {
          ti.dtype = ParseSafetensorsDType(parse_string());
        } else if (field == "shape") {
          expect('[');
          skip_ws();
          if (peek() != ']') {
            for (;;) {
              ti.shape.push_back(static_cast<int64_t>(parse_uint64()));
              skip_ws();
              if (peek() == ',') {
                ++pos_;
              } else {
                break;
              }
            }
          }
          expect(']');
        } else if (field == "data_offsets") {
          expect('[');
          begin_off = parse_uint64();
          skip_ws();
          expect(',');
          end_off = parse_uint64();
          skip_ws();
          expect(']');
        } else {
          skip_value();
        }
        skip_ws();
        if (peek() == ',') {
          ++pos_;
        } else {
          expect('}');
          break;
        }
      }
    } else {
      ++pos_;
    }

    if (ti.shape.empty()) {
      ti.shape.push_back(1);
    }
    if (end_off < begin_off) {
      throw std::runtime_error("Invalid Safetensors data_offsets for tensor: " + name);
    }
    ti.byte_offset = static_cast<size_t>(begin_off);
    ti.byte_size = static_cast<size_t>(end_off - begin_off);
    return ti;
  }

  const char* src_ = nullptr;
  size_t len_ = 0;
  size_t pos_ = 0;
};

}  // namespace

void SafetensorsParser::open(const std::string& path) {
  close();
  file_.open(path);
  if (file_.size() < 8) {
    file_.close();
    throw std::runtime_error("Safetensors file too small: " + path);
  }

  uint64_t hdr_len = 0;
  std::memcpy(&hdr_len, file_.data(), sizeof(uint64_t));
  if (hdr_len == 0 || hdr_len > 128ULL * 1024ULL * 1024ULL || 8 + hdr_len > file_.size()) {
    file_.close();
    throw std::runtime_error("Invalid Safetensors header size in: " + path);
  }

  header_size_ = static_cast<size_t>(hdr_len);
  data_base_offset_ = 8 + header_size_;

  SafetensorsJsonReader reader(reinterpret_cast<const char*>(file_.data() + 8), header_size_);
  reader.parse_root(metadata_, tensors_);

  for (size_t i = 0; i < tensors_.size(); ++i) {
    auto& ti = tensors_[i];
    const size_t abs_off = data_base_offset_ + ti.byte_offset;
    if (abs_off + ti.byte_size > file_.size()) {
      file_.close();
      throw std::runtime_error("Safetensors tensor '" + ti.name + "' exceeds file bounds");
    }
    ti.byte_offset = abs_off;
    ti.data = file_.data() + abs_off;
    tensor_index_[ti.name] = i;
  }
}

void SafetensorsParser::close() noexcept {
  metadata_.clear();
  tensors_.clear();
  tensor_index_.clear();
  file_.close();
}

const TensorInfo* SafetensorsParser::find_tensor(const std::string& name) const noexcept {
  auto it = tensor_index_.find(name);
  if (it == tensor_index_.end()) {
    return nullptr;
  }
  return &tensors_[it->second];
}

void SafetensorsParser::write_safetensors(
    const std::string& out_path, const std::unordered_map<std::string, std::string>& meta,
    const std::vector<GgufParser::RawTensorWrite>& tensors) {
  std::ostringstream json;
  json << "{";
  bool first = true;
  if (!meta.empty()) {
    json << "\"__metadata__\":{";
    bool mf = true;
    for (const auto& [k, v] : meta) {
      if (!mf) json << ",";
      mf = false;
      json << "\"" << k << "\":\"" << v << "\"";
    }
    json << "}";
    first = false;
  }

  size_t cur_offset = 0;
  std::vector<size_t> sizes;
  sizes.reserve(tensors.size());
  for (const auto& t : tensors) {
    if (!first) json << ",";
    first = false;
    size_t sz = t.byte_size > 0 ? t.byte_size : ComputeTensorByteSize(t.dtype, t.shape);
    sizes.push_back(sz);
    json << "\"" << t.name << "\":{\"dtype\":\"" << ToSafetensorsDTypeStr(t.dtype)
         << "\",\"shape\":[";
    for (size_t i = 0; i < t.shape.size(); ++i) {
      if (i > 0) json << ",";
      json << t.shape[i];
    }
    json << "],\"data_offsets\":[" << cur_offset << "," << (cur_offset + sz) << "]}";
    cur_offset += sz;
  }
  json << "}";

  std::string hdr = json.str();
  while (hdr.size() % 8 != 0) {
    hdr.push_back(' ');
  }

  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    throw std::runtime_error("Cannot open Safetensors output file: " + out_path);
  }
  uint64_t hdr_len = hdr.size();
  out.write(reinterpret_cast<const char*>(&hdr_len), sizeof(uint64_t));
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  for (size_t i = 0; i < tensors.size(); ++i) {
    out.write(static_cast<const char*>(tensors[i].data), static_cast<std::streamsize>(sizes[i]));
  }
}

// ============================================================================
// ModelTensorStore
// ============================================================================

void ModelTensorStore::add_file(const std::string& path, const std::string& optional_prefix) {
  auto ends_with = [](const std::string& str, const std::string& suffix) {
    if (str.size() < suffix.size()) return false;
    return std::equal(suffix.rbegin(), suffix.rend(), str.rbegin(), [](char a, char b) {
      return std::tolower(static_cast<unsigned char>(a)) ==
             std::tolower(static_cast<unsigned char>(b));
    });
  };

  const std::vector<TensorInfo>* src_tensors = nullptr;
  if (ends_with(path, ".gguf")) {
    auto parser = std::make_unique<GgufParser>();
    parser->open(path);
    src_tensors = &parser->tensors();
    gguf_files_.push_back(std::move(parser));
  } else {
    auto parser = std::make_unique<SafetensorsParser>();
    parser->open(path);
    src_tensors = &parser->tensors();
    st_files_.push_back(std::move(parser));
  }

  for (const auto& t : *src_tensors) {
    TensorInfo copy = t;
    if (!optional_prefix.empty()) {
      copy.name = optional_prefix + copy.name;
    }
    total_bytes_ += copy.byte_size;
    index_[copy.name] = all_tensors_.size();
    all_tensors_.push_back(std::move(copy));
  }
}

void ModelTensorStore::close_all() noexcept {
  index_.clear();
  all_tensors_.clear();
  total_bytes_ = 0;
  for (auto& g : gguf_files_) {
    g->close();
  }
  gguf_files_.clear();
  for (auto& s : st_files_) {
    s->close();
  }
  st_files_.clear();
}

const TensorInfo* ModelTensorStore::find(const std::string& name) const noexcept {
  auto it = index_.find(name);
  if (it != index_.end()) {
    return &all_tensors_[it->second];
  }
  return nullptr;
}

const TensorInfo* ModelTensorStore::find_any(
    const std::vector<std::string>& candidates) const noexcept {
  for (const auto& c : candidates) {
    if (const auto* ptr = find(c)) {
      return ptr;
    }
  }
  return nullptr;
}

}  // namespace betterdiff::formats
