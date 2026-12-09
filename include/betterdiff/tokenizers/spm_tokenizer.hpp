#pragma once

#include "betterdiff/formats/gguf_parser.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace betterdiff::tokenizers {

// Scratch-Built T5-XXL SentencePiece Unigram Viterbi Tokenizer.
// Supports loading from:
//   1. Native Google SentencePiece `spiece.model` (via scratch Protobuf wire-format reader)
//   2. HuggingFace `tokenizer.json` Unigram model
//   3. GGUF `tokenizer.ggml.tokens` + `tokenizer.ggml.scores` metadata
class SpmTokenizer {
 public:
  SpmTokenizer();

  bool load_spiece_model(const std::string& spiece_model_path);
  bool load_hf_tokenizer_json(const std::string& tokenizer_json_path);
  bool load_from_gguf(const formats::GgufParser& gguf);
  void init_synthetic_fallback();

  bool is_loaded() const noexcept { return !pieces_.empty(); }
  size_t vocab_size() const noexcept { return pieces_.size(); }

  // Segments text via exact Viterbi max-likelihood dynamic programming and pads/truncates to
  // max_length (default 256 or 512 for FLUX / SD3.5 / Wan 2.1 UMT5-XXL).
  std::vector<int32_t> encode(const std::string& text, size_t max_length = 256,
                              bool pad_to_max = true,
                              size_t* valid_len_out = nullptr) const;

 private:
  struct Piece {
    std::string text;
    float score = -10.0f;
    int32_t id = 0;
  };

  std::vector<Piece> pieces_;
  std::unordered_map<std::string, int32_t> piece_to_id_;
  size_t max_piece_bytes_ = 1;
  int32_t pad_id_ = 0;
  int32_t eos_id_ = 1;
  int32_t unk_id_ = 2;
};

}  // namespace betterdiff::tokenizers
