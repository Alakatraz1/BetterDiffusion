#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace betterdiff::formats {

// Unified Weight Data Type covering GGUF (GGML) quantized types & Safetensors IEEE/FP8 types.
enum class WeightDType : uint32_t {
  F32 = 0,
  F16 = 1,
  Q4_0 = 2,
  Q4_1 = 3,
  Q5_0 = 6,
  Q5_1 = 7,
  Q8_0 = 8,
  Q8_1 = 9,
  Q2_K = 10,
  Q3_K = 11,
  Q4_K = 12,
  Q5_K = 13,
  Q6_K = 14,
  Q8_K = 15,
  I8 = 24,
  I16 = 25,
  I32 = 26,
  I64 = 27,
  F64 = 28,
  BF16 = 30,
  FP8_E4M3 = 100,
  U8 = 101,
  NVFP4 = 102,
  UNKNOWN = 999
};

struct TypeTraits {
  size_t block_elements = 1;
  size_t block_bytes = 4;
  const char* name = "UNKNOWN";
};

TypeTraits GetWeightTypeTraits(WeightDType dtype) noexcept;
size_t ComputeTensorByteSize(WeightDType dtype, const std::vector<int64_t>& shape);

// Zero-copy view of a tensor inside a memory-mapped GGUF or Safetensors file.
// `shape` is always normalized to PyTorch / row-major convention [outermost, ..., innermost].
struct TensorInfo {
  std::string name;
  WeightDType dtype = WeightDType::F32;
  std::vector<int64_t> shape;  // [N, K] for Linear, [C_out, C_in, Kh, Kw] for Conv2d
  size_t byte_offset = 0;      // Offset from file base (or data section in GGUF resolved to file)
  size_t byte_size = 0;
  const void* data = nullptr;  // Direct zero-copy mmap pointer

  int64_t numel() const noexcept {
    if (shape.empty()) {
      return 0;
    }
    int64_t n = 1;
    for (int64_t d : shape) {
      n *= d;
    }
    return n;
  }
};

// RAII Zero-Copy POSIX/Win32 Memory-Mapped File registered with LifecycleManager.
class MmapFile {
 public:
  MmapFile() = default;
  ~MmapFile();

  MmapFile(const MmapFile&) = delete;
  MmapFile& operator=(const MmapFile&) = delete;
  MmapFile(MmapFile&& other) noexcept;
  MmapFile& operator=(MmapFile&& other) noexcept;

  void open(const std::string& path);
  void close() noexcept;

  bool is_open() const noexcept { return addr_ != nullptr; }
  const uint8_t* data() const noexcept { return static_cast<const uint8_t*>(addr_); }
  size_t size() const noexcept { return size_; }
  const std::string& path() const noexcept { return path_; }

 private:
  std::string path_;
  void* addr_ = nullptr;
  size_t size_ = 0;
  int fd_ = -1;
};

using GgufMetaScalar =
    std::variant<uint8_t, int8_t, uint16_t, int16_t, uint32_t, int32_t, float, bool, std::string,
                 uint64_t, int64_t, double, std::vector<std::string>, std::vector<float>,
                 std::vector<int32_t>>;

// Scratch-built Zero-Copy GGUF v2/v3 Binary Reader (and synthetic test GGUF writer).
class GgufParser {
 public:
  GgufParser() = default;
  ~GgufParser() = default;

  void open(const std::string& path);
  void close() noexcept;

  bool is_open() const noexcept { return file_.is_open(); }
  uint32_t version() const noexcept { return version_; }
  size_t alignment() const noexcept { return alignment_; }
  size_t data_offset() const noexcept { return data_offset_; }
  const std::string& path() const noexcept { return file_.path(); }

  const std::unordered_map<std::string, GgufMetaScalar>& metadata() const noexcept {
    return metadata_;
  }
  std::string get_string(const std::string& key, const std::string& fallback = "") const;
  int64_t get_int(const std::string& key, int64_t fallback = 0) const;
  float get_float(const std::string& key, float fallback = 0.0f) const;

  const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
  const TensorInfo* find_tensor(const std::string& name) const noexcept;

  // Helper to write a valid GGUF v3 file from raw tensor buffers (used by tests & tools).
  struct RawTensorWrite {
    std::string name;
    WeightDType dtype = WeightDType::F32;
    std::vector<int64_t> shape;  // [outermost, ..., innermost]
    const void* data = nullptr;
    size_t byte_size = 0;
  };
  static void write_gguf_v3(const std::string& out_path,
                            const std::vector<std::pair<std::string, std::string>>& string_kv,
                            const std::vector<RawTensorWrite>& tensors);

 private:
  MmapFile file_;
  uint32_t version_ = 0;
  size_t alignment_ = 32;
  size_t data_offset_ = 0;
  std::unordered_map<std::string, GgufMetaScalar> metadata_;
  std::vector<TensorInfo> tensors_;
  std::unordered_map<std::string, size_t> tensor_index_;
};

}  // namespace betterdiff::formats
