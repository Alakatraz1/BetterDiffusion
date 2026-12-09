#include "betterdiff/formats/gguf_parser.hpp"

#include "betterdiff/core/lifecycle.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <stdexcept>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace betterdiff::formats {

TypeTraits GetWeightTypeTraits(WeightDType dtype) noexcept {
  switch (dtype) {
    case WeightDType::F32: return {1, 4, "FP32"};
    case WeightDType::F16: return {1, 2, "FP16"};
    case WeightDType::BF16: return {1, 2, "BF16"};
    case WeightDType::FP8_E4M3: return {1, 1, "FP8"};
    case WeightDType::Q4_0: return {32, 18, "Q4_0"};
    case WeightDType::Q4_1: return {32, 20, "Q4_1"};
    case WeightDType::Q5_0: return {32, 22, "Q5_0"};
    case WeightDType::Q5_1: return {32, 24, "Q5_1"};
    case WeightDType::Q8_0: return {32, 34, "Q8_0"};
    case WeightDType::Q8_1: return {32, 36, "Q8_1"};
    case WeightDType::Q2_K: return {256, 84, "Q2_K"};
    case WeightDType::Q3_K: return {256, 110, "Q3_K"};
    case WeightDType::Q4_K: return {256, 144, "Q4_K"};
    case WeightDType::Q5_K: return {256, 176, "Q5_K"};
    case WeightDType::Q6_K: return {256, 210, "Q6_K"};
    case WeightDType::Q8_K: return {256, 292, "Q8_K"};
    case WeightDType::I8: return {1, 1, "I8"};
    case WeightDType::U8: return {1, 1, "U8"};
    case WeightDType::NVFP4: return {16, 9, "NVFP4"};
    case WeightDType::I16: return {1, 2, "I16"};
    case WeightDType::I32: return {1, 4, "I32"};
    case WeightDType::I64: return {1, 8, "I64"};
    case WeightDType::F64: return {1, 8, "F64"};
    default: return {1, 4, "UNKNOWN"};
  }
}

size_t ComputeTensorByteSize(WeightDType dtype, const std::vector<int64_t>& shape) {
  if (shape.empty()) {
    return 0;
  }
  const TypeTraits tr = GetWeightTypeTraits(dtype);
  const int64_t inner = shape.back();
  int64_t outer = 1;
  for (size_t i = 0; i + 1 < shape.size(); ++i) {
    outer *= shape[i];
  }
  if (tr.block_elements == 1) {
    return static_cast<size_t>(outer * inner) * tr.block_bytes;
  }
  const size_t blocks_per_row =
      (static_cast<size_t>(inner) + tr.block_elements - 1) / tr.block_elements;
  return static_cast<size_t>(outer) * blocks_per_row * tr.block_bytes;
}

// ============================================================================
// MmapFile
// ============================================================================

MmapFile::~MmapFile() { close(); }

MmapFile::MmapFile(MmapFile&& other) noexcept
    : path_(std::move(other.path_)), addr_(other.addr_), size_(other.size_), fd_(other.fd_) {
  other.addr_ = nullptr;
  other.size_ = 0;
  other.fd_ = -1;
}

MmapFile& MmapFile::operator=(MmapFile&& other) noexcept {
  if (this != &other) {
    close();
    path_ = std::move(other.path_);
    addr_ = other.addr_;
    size_ = other.size_;
    fd_ = other.fd_;
    other.addr_ = nullptr;
    other.size_ = 0;
    other.fd_ = -1;
  }
  return *this;
}

void MmapFile::open(const std::string& path) {
  close();
#if !defined(_WIN32)
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) {
    throw std::runtime_error("Failed to open model file: " + path);
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    throw std::runtime_error("Failed to stat non-empty model file: " + path);
  }
  size_t sz = static_cast<size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
  if (ptr == MAP_FAILED) {
    ::close(fd);
    throw std::runtime_error("mmap failed for model file: " + path);
  }
  ::madvise(ptr, sz, MADV_SEQUENTIAL);
  path_ = path;
  addr_ = ptr;
  size_ = sz;
  fd_ = fd;
  core::LifecycleManager::instance().register_mmap(addr_, size_, fd_);
#else
  throw std::runtime_error("Win32 CreateFileMapping not compiled in Linux target");
#endif
}

void MmapFile::close() noexcept {
  if (addr_ != nullptr) {
    core::LifecycleManager::instance().unregister_mmap(addr_);
#if !defined(_WIN32)
    ::munmap(addr_, size_);
    if (fd_ >= 0) {
      ::close(fd_);
    }
#endif
    addr_ = nullptr;
    size_ = 0;
    fd_ = -1;
    path_.clear();
  }
}

// ============================================================================
// GgufParser
// ============================================================================

namespace {

enum class GgufMetaType : uint32_t {
  UINT8 = 0,
  INT8 = 1,
  UINT16 = 2,
  INT16 = 3,
  UINT32 = 4,
  INT32 = 5,
  FLOAT32 = 6,
  BOOL = 7,
  STRING = 8,
  ARRAY = 9,
  UINT64 = 10,
  INT64 = 11,
  FLOAT64 = 12
};

class BinaryCursor {
 public:
  BinaryCursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}

  size_t pos() const noexcept { return pos_; }
  void ensure(size_t n) const {
    if (pos_ + n > size_) {
      throw std::runtime_error("Unexpected EOF while parsing GGUF header");
    }
  }

  template <typename T>
  T read() {
    ensure(sizeof(T));
    T val{};
    std::memcpy(&val, base_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return val;
  }

  std::string read_string(uint32_t version) {
    uint64_t len = (version >= 3) ? read<uint64_t>() : static_cast<uint64_t>(read<uint32_t>());
    ensure(static_cast<size_t>(len));
    std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<size_t>(len));
    pos_ += static_cast<size_t>(len);
    return s;
  }

  void skip_meta_value(GgufMetaType type, uint32_t version) {
    switch (type) {
      case GgufMetaType::UINT8:
      case GgufMetaType::INT8:
      case GgufMetaType::BOOL:
        ensure(1);
        pos_ += 1;
        break;
      case GgufMetaType::UINT16:
      case GgufMetaType::INT16:
        ensure(2);
        pos_ += 2;
        break;
      case GgufMetaType::UINT32:
      case GgufMetaType::INT32:
      case GgufMetaType::FLOAT32:
        ensure(4);
        pos_ += 4;
        break;
      case GgufMetaType::UINT64:
      case GgufMetaType::INT64:
      case GgufMetaType::FLOAT64:
        ensure(8);
        pos_ += 8;
        break;
      case GgufMetaType::STRING:
        (void)read_string(version);
        break;
      case GgufMetaType::ARRAY: {
        auto elem_type = static_cast<GgufMetaType>(read<uint32_t>());
        uint64_t count =
            (version >= 3) ? read<uint64_t>() : static_cast<uint64_t>(read<uint32_t>());
        for (uint64_t i = 0; i < count; ++i) {
          skip_meta_value(elem_type, version);
        }
        break;
      }
      default:
        throw std::runtime_error("Unsupported GGUF metadata type: " +
                                 std::to_string(static_cast<uint32_t>(type)));
    }
  }

  GgufMetaScalar read_meta_value(GgufMetaType type, uint32_t version) {
    switch (type) {
      case GgufMetaType::UINT8: return read<uint8_t>();
      case GgufMetaType::INT8: return read<int8_t>();
      case GgufMetaType::UINT16: return read<uint16_t>();
      case GgufMetaType::INT16: return read<int16_t>();
      case GgufMetaType::UINT32: return read<uint32_t>();
      case GgufMetaType::INT32: return read<int32_t>();
      case GgufMetaType::FLOAT32: return read<float>();
      case GgufMetaType::BOOL: return static_cast<bool>(read<uint8_t>() != 0);
      case GgufMetaType::STRING: return read_string(version);
      case GgufMetaType::UINT64: return read<uint64_t>();
      case GgufMetaType::INT64: return read<int64_t>();
      case GgufMetaType::FLOAT64: return read<double>();
      case GgufMetaType::ARRAY: {
        auto elem_type = static_cast<GgufMetaType>(read<uint32_t>());
        uint64_t count =
            (version >= 3) ? read<uint64_t>() : static_cast<uint64_t>(read<uint32_t>());
        if (elem_type == GgufMetaType::STRING) {
          std::vector<std::string> arr;
          arr.reserve(static_cast<size_t>(count));
          for (uint64_t i = 0; i < count; ++i) {
            arr.push_back(read_string(version));
          }
          return arr;
        }
        if (elem_type == GgufMetaType::FLOAT32) {
          std::vector<float> arr(static_cast<size_t>(count));
          ensure(arr.size() * sizeof(float));
          std::memcpy(arr.data(), base_ + pos_, arr.size() * sizeof(float));
          pos_ += arr.size() * sizeof(float);
          return arr;
        }
        if (elem_type == GgufMetaType::INT32) {
          std::vector<int32_t> arr(static_cast<size_t>(count));
          ensure(arr.size() * sizeof(int32_t));
          std::memcpy(arr.data(), base_ + pos_, arr.size() * sizeof(int32_t));
          pos_ += arr.size() * sizeof(int32_t);
          return arr;
        }
        for (uint64_t i = 0; i < count; ++i) {
          skip_meta_value(elem_type, version);
        }
        return static_cast<uint64_t>(count);
      }
      default:
        throw std::runtime_error("Unknown GGUF metadata type id: " +
                                 std::to_string(static_cast<uint32_t>(type)));
    }
  }

 private:
  const uint8_t* base_ = nullptr;
  size_t size_ = 0;
  size_t pos_ = 0;
};

size_t AlignOffset(size_t offset, size_t alignment) noexcept {
  if (alignment <= 1) {
    return offset;
  }
  return (offset + alignment - 1) & ~(alignment - 1);
}

}  // namespace

void GgufParser::open(const std::string& path) {
  close();
  file_.open(path);

  BinaryCursor cur(file_.data(), file_.size());
  cur.ensure(4);
  if (std::memcmp(file_.data(), "GGUF", 4) != 0) {
    file_.close();
    throw std::runtime_error("Invalid GGUF magic header in: " + path);
  }
  (void)cur.read<uint32_t>();  // "GGUF"
  version_ = cur.read<uint32_t>();
  if (version_ < 2 || version_ > 3) {
    file_.close();
    throw std::runtime_error("Unsupported GGUF version " + std::to_string(version_) + " in " +
                             path);
  }

  const uint64_t n_tensors =
      (version_ >= 3) ? cur.read<uint64_t>() : static_cast<uint64_t>(cur.read<uint32_t>());
  const uint64_t n_kv =
      (version_ >= 3) ? cur.read<uint64_t>() : static_cast<uint64_t>(cur.read<uint32_t>());

  alignment_ = 32;
  for (uint64_t i = 0; i < n_kv; ++i) {
    std::string key = cur.read_string(version_);
    auto val_type = static_cast<GgufMetaType>(cur.read<uint32_t>());
    GgufMetaScalar val = cur.read_meta_value(val_type, version_);
    if (key == "general.alignment") {
      if (auto* u32 = std::get_if<uint32_t>(&val)) {
        alignment_ = std::max<size_t>(1, *u32);
      } else if (auto* u64 = std::get_if<uint64_t>(&val)) {
        alignment_ = std::max<size_t>(1, static_cast<size_t>(*u64));
      }
    }
    metadata_.emplace(std::move(key), std::move(val));
  }

  tensors_.reserve(static_cast<size_t>(n_tensors));
  for (uint64_t i = 0; i < n_tensors; ++i) {
    TensorInfo ti;
    ti.name = cur.read_string(version_);
    const uint32_t n_dims = cur.read<uint32_t>();
    if (n_dims > 8) {
      throw std::runtime_error("Invalid GGUF tensor n_dims=" + std::to_string(n_dims));
    }
    std::vector<int64_t> ne(n_dims);
    for (uint32_t d = 0; d < n_dims; ++d) {
      ne[d] = (version_ >= 3) ? static_cast<int64_t>(cur.read<uint64_t>())
                              : static_cast<int64_t>(cur.read<uint32_t>());
    }
    // Reverse GGUF [innermost, ..., outermost] -> PyTorch [outermost, ..., innermost].
    ti.shape.assign(ne.rbegin(), ne.rend());
    if (ti.shape.empty()) {
      ti.shape.push_back(1);
    }

    const uint32_t raw_type = cur.read<uint32_t>();
    ti.dtype = static_cast<WeightDType>(raw_type);
    const uint64_t rel_offset = cur.read<uint64_t>();
    ti.byte_offset = static_cast<size_t>(rel_offset);
    ti.byte_size = ComputeTensorByteSize(ti.dtype, ti.shape);
    tensors_.push_back(std::move(ti));
  }

  data_offset_ = AlignOffset(cur.pos(), alignment_);
  for (size_t i = 0; i < tensors_.size(); ++i) {
    auto& ti = tensors_[i];
    const size_t abs_off = data_offset_ + ti.byte_offset;
    if (abs_off + ti.byte_size > file_.size()) {
      throw std::runtime_error("GGUF tensor '" + ti.name + "' exceeds file size bounds");
    }
    ti.byte_offset = abs_off;
    ti.data = file_.data() + abs_off;
    tensor_index_[ti.name] = i;
  }
}

void GgufParser::close() noexcept {
  metadata_.clear();
  tensors_.clear();
  tensor_index_.clear();
  file_.close();
}

std::string GgufParser::get_string(const std::string& key, const std::string& fallback) const {
  auto it = metadata_.find(key);
  if (it == metadata_.end()) {
    return fallback;
  }
  if (const auto* s = std::get_if<std::string>(&it->second)) {
    return *s;
  }
  return fallback;
}

int64_t GgufParser::get_int(const std::string& key, int64_t fallback) const {
  auto it = metadata_.find(key);
  if (it == metadata_.end()) {
    return fallback;
  }
  if (const auto* v = std::get_if<uint32_t>(&it->second)) return static_cast<int64_t>(*v);
  if (const auto* v = std::get_if<int32_t>(&it->second)) return static_cast<int64_t>(*v);
  if (const auto* v = std::get_if<uint64_t>(&it->second)) return static_cast<int64_t>(*v);
  if (const auto* v = std::get_if<int64_t>(&it->second)) return *v;
  return fallback;
}

float GgufParser::get_float(const std::string& key, float fallback) const {
  auto it = metadata_.find(key);
  if (it == metadata_.end()) {
    return fallback;
  }
  if (const auto* v = std::get_if<float>(&it->second)) return *v;
  if (const auto* v = std::get_if<double>(&it->second)) return static_cast<float>(*v);
  return fallback;
}

const TensorInfo* GgufParser::find_tensor(const std::string& name) const noexcept {
  auto it = tensor_index_.find(name);
  if (it == tensor_index_.end()) {
    return nullptr;
  }
  return &tensors_[it->second];
}

void GgufParser::write_gguf_v3(const std::string& out_path,
                               const std::vector<std::pair<std::string, std::string>>& string_kv,
                               const std::vector<RawTensorWrite>& tensors) {
  std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    throw std::runtime_error("Cannot open GGUF output path: " + out_path);
  }

  auto write_pod = [&](const auto& v) {
    out.write(reinterpret_cast<const char*>(&v), sizeof(v));
  };
  auto write_str = [&](const std::string& s) {
    uint64_t len = s.size();
    write_pod(len);
    out.write(s.data(), static_cast<std::streamsize>(s.size()));
  };

  out.write("GGUF", 4);
  write_pod(static_cast<uint32_t>(3));
  write_pod(static_cast<uint64_t>(tensors.size()));
  write_pod(static_cast<uint64_t>(string_kv.size()));

  for (const auto& [k, v] : string_kv) {
    write_str(k);
    write_pod(static_cast<uint32_t>(GgufMetaType::STRING));
    write_str(v);
  }

  constexpr size_t kAlign = 32;
  size_t running_rel_offset = 0;
  std::vector<size_t> rel_offsets;
  rel_offsets.reserve(tensors.size());

  for (const auto& t : tensors) {
    write_str(t.name);
    uint32_t ndims = static_cast<uint32_t>(t.shape.size());
    write_pod(ndims);
    // Write reversed GGUF ne[0..ndims-1]
    for (auto it = t.shape.rbegin(); it != t.shape.rend(); ++it) {
      write_pod(static_cast<uint64_t>(*it));
    }
    write_pod(static_cast<uint32_t>(t.dtype));
    running_rel_offset = AlignOffset(running_rel_offset, kAlign);
    rel_offsets.push_back(running_rel_offset);
    write_pod(static_cast<uint64_t>(running_rel_offset));
    size_t bsz = t.byte_size > 0 ? t.byte_size : ComputeTensorByteSize(t.dtype, t.shape);
    running_rel_offset += bsz;
  }

  size_t header_end = static_cast<size_t>(out.tellp());
  size_t aligned_data_start = AlignOffset(header_end, kAlign);
  const std::vector<char> zeros(kAlign, 0);
  if (aligned_data_start > header_end) {
    out.write(zeros.data(), static_cast<std::streamsize>(aligned_data_start - header_end));
  }

  size_t written_rel = 0;
  for (size_t i = 0; i < tensors.size(); ++i) {
    if (rel_offsets[i] > written_rel) {
      out.write(zeros.data(), static_cast<std::streamsize>(rel_offsets[i] - written_rel));
      written_rel = rel_offsets[i];
    }
    size_t bsz = tensors[i].byte_size > 0
                     ? tensors[i].byte_size
                     : ComputeTensorByteSize(tensors[i].dtype, tensors[i].shape);
    out.write(static_cast<const char*>(tensors[i].data), static_cast<std::streamsize>(bsz));
    written_rel += bsz;
  }
}

}  // namespace betterdiff::formats
