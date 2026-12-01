#pragma once

#include "betterdiff/formats/gguf_parser.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace betterdiff::formats {

// Scratch-built Zero-Copy Safetensors Reader (JSON header parser + aligned mmap tensor views).
class SafetensorsParser {
 public:
  SafetensorsParser() = default;
  ~SafetensorsParser() = default;

  void open(const std::string& path);
  void close() noexcept;

  bool is_open() const noexcept { return file_.is_open(); }
  const std::string& path() const noexcept { return file_.path(); }
  size_t header_size() const noexcept { return header_size_; }

  const std::unordered_map<std::string, std::string>& metadata() const noexcept {
    return metadata_;
  }
  const std::vector<TensorInfo>& tensors() const noexcept { return tensors_; }
  const TensorInfo* find_tensor(const std::string& name) const noexcept;

  // Helper to serialize a valid .safetensors file (used by tests).
  static void write_safetensors(const std::string& out_path,
                                const std::unordered_map<std::string, std::string>& meta,
                                const std::vector<GgufParser::RawTensorWrite>& tensors);

 private:
  MmapFile file_;
  size_t header_size_ = 0;
  size_t data_base_offset_ = 0;
  std::unordered_map<std::string, std::string> metadata_;
  std::vector<TensorInfo> tensors_;
  std::unordered_map<std::string, size_t> tensor_index_;
};

// Unified Multi-File / Multi-Format Tensor Store supporting seamless lookup across
// primary checkpoint (.gguf or .safetensors) + optional external encoders/VAE files.
class ModelTensorStore {
 public:
  ModelTensorStore() = default;
  ~ModelTensorStore() = default;

  void add_file(const std::string& path, const std::string& optional_prefix = "");
  void close_all() noexcept;

  bool empty() const noexcept { return all_tensors_.empty(); }
  size_t total_bytes() const noexcept { return total_bytes_; }
  const std::vector<TensorInfo>& tensors() const noexcept { return all_tensors_; }

  const TensorInfo* find(const std::string& name) const noexcept;
  // Tries multiple candidate naming conventions (e.g. CompVis vs Diffusers vs GGUF stripped prefix)
  const TensorInfo* find_any(const std::vector<std::string>& candidates) const noexcept;

  const std::vector<std::unique_ptr<GgufParser>>& gguf_files() const noexcept {
    return gguf_files_;
  }
  const std::vector<std::unique_ptr<SafetensorsParser>>& safetensors_files() const noexcept {
    return st_files_;
  }

 private:
  std::vector<std::unique_ptr<GgufParser>> gguf_files_;
  std::vector<std::unique_ptr<SafetensorsParser>> st_files_;
  std::vector<TensorInfo> all_tensors_;
  std::unordered_map<std::string, size_t> index_;
  size_t total_bytes_ = 0;
};

}  // namespace betterdiff::formats
