#pragma once

#include "betterdiff/formats/gguf_parser.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace betterdiff::tokenizers {

enum class BpeFlavor { CLIP, QWEN2_5 };

struct EncodedPromptTokens {
  std::vector<int32_t> ids;
  std::vector<float> weights;  // A1111-style (word:1.2) per-token emphasis multipliers
  int eos_position = 0;
};

// Scratch-Built Byte-Level BPE Tokenizer for CLIP-L, CLIP-G, and Qwen2.5-VL.
class BpeTokenizer {
 public:
  explicit BpeTokenizer(BpeFlavor flavor = BpeFlavor::CLIP);

  // Loads vocabulary & merge rules from vocab.json + merges.txt (files or in-memory strings).
  bool load_vocab_and_merges(const std::string& vocab_json_path, const std::string& merges_path);
  bool load_vocab_and_merges_from_memory(const std::string& vocab_json,
                                         const std::string& merges_txt);

  // Decompresses & loads the OpenAI CLIP BPE vocab/merges embedded in the binary.
  bool load_embedded_clip();

  // Loads vocabulary & merge rules from a HuggingFace unified tokenizer.json file.
  bool load_hf_tokenizer_json(const std::string& tokenizer_json_path);

  // Loads vocabulary & merge rules embedded inside a GGUF file's metadata.
  bool load_from_gguf(const formats::GgufParser& gguf);

  // Initializes deterministic byte-level fallback vocabulary when running synthetic tests.
  void init_synthetic_fallback();

  bool is_loaded() const noexcept { return !token_to_id_.empty(); }
  size_t vocab_size() const noexcept { return token_to_id_.size(); }

  // Encodes text into padded CLIP sequence (default 77 tokens, pad_id=49407 for SD1.5/CLIP-L or
  // pad_id=0 for SDXL CLIP-G) or variable-length Qwen2.5 chat-templated sequence.
  EncodedPromptTokens encode(const std::string& prompt, size_t max_length = 77,
                             int32_t custom_pad_id = -1) const;

 private:
  std::vector<std::string> bpe_word(const std::string& encoded_word) const;
  std::string bytes_to_bpe_unicode(const std::string& raw) const;

  BpeFlavor flavor_;
  int32_t bos_id_ = 49406;
  int32_t eos_id_ = 49407;
  int32_t unk_id_ = 49407;
  int32_t pad_id_ = 49407;

  std::unordered_map<std::string, int32_t> token_to_id_;
  std::unordered_map<std::string, int32_t> merge_ranks_;
  std::vector<std::string> byte_encoder_;  // 256 byte -> UTF-8 string map
};

}  // namespace betterdiff::tokenizers
