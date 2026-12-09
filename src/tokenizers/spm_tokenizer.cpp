#include "betterdiff/tokenizers/spm_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>

namespace betterdiff::tokenizers {

namespace {

constexpr const char* kSpSpace = "\xe2\x96\x81";  // '▁'

uint64_t ReadVarint(const uint8_t* data, size_t size, size_t& pos) {
  uint64_t val = 0;
  int shift = 0;
  while (pos < size && shift < 64) {
    uint8_t b = data[pos++];
    val |= static_cast<uint64_t>(b & 0x7Fu) << shift;
    if ((b & 0x80u) == 0) break;
    shift += 7;
  }
  return val;
}

void SkipProtoField(const uint8_t* data, size_t size, size_t& pos, uint32_t wire_type) {
  switch (wire_type) {
    case 0: (void)ReadVarint(data, size, pos); break;
    case 1: pos = std::min(size, pos + 8); break;
    case 2: {
      uint64_t len = ReadVarint(data, size, pos);
      pos = std::min(size, pos + static_cast<size_t>(len));
      break;
    }
    case 5: pos = std::min(size, pos + 4); break;
    default: pos = size; break;
  }
}

std::string NormalizeT5Text(const std::string& raw) {
  std::string out;
  out.reserve(raw.size() + 16);
  bool prev_space = true;
  for (unsigned char c : raw) {
    if (std::isspace(c)) {
      if (!prev_space) {
        out += kSpSpace;
        prev_space = true;
      }
    } else {
      if (out.empty()) {
        out += kSpSpace;
      }
      out.push_back(static_cast<char>(c));
      prev_space = false;
    }
  }
  return out;
}

}  // namespace

SpmTokenizer::SpmTokenizer() = default;

bool SpmTokenizer::load_spiece_model(const std::string& spiece_model_path) {
  std::ifstream f(spiece_model_path, std::ios::binary);
  if (!f.is_open()) return false;
  std::vector<uint8_t> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (buf.empty()) return false;

  pieces_.clear();
  piece_to_id_.clear();
  pieces_.reserve(260000);
  piece_to_id_.reserve(260000);
  max_piece_bytes_ = 1;
  pad_id_ = 0;
  eos_id_ = 1;
  unk_id_ = 2;

  size_t pos = 0;
  int32_t id = 0;
  while (pos < buf.size()) {
    uint64_t tag = ReadVarint(buf.data(), buf.size(), pos);
    uint32_t field_num = static_cast<uint32_t>(tag >> 3);
    uint32_t wire_type = static_cast<uint32_t>(tag & 7u);

    // ModelProto field 1: repeated SentencePiece pieces (wire_type = 2 length-delimited)
    if (field_num == 1 && wire_type == 2) {
      uint64_t msg_len = ReadVarint(buf.data(), buf.size(), pos);
      size_t msg_end = std::min(buf.size(), pos + static_cast<size_t>(msg_len));

      Piece p;
      p.id = id++;
      p.score = 0.0f;
      while (pos < msg_end) {
        uint64_t sub_tag = ReadVarint(buf.data(), msg_end, pos);
        uint32_t sf = static_cast<uint32_t>(sub_tag >> 3);
        uint32_t sw = static_cast<uint32_t>(sub_tag & 7u);
        if (sf == 1 && sw == 2) {
          uint64_t slen = ReadVarint(buf.data(), msg_end, pos);
          size_t clamped = std::min(msg_end - pos, static_cast<size_t>(slen));
          p.text.assign(reinterpret_cast<const char*>(buf.data() + pos), clamped);
          pos += clamped;
        } else if (sf == 2 && sw == 5 && pos + 4 <= msg_end) {
          std::memcpy(&p.score, buf.data() + pos, sizeof(float));
          pos += 4;
        } else {
          SkipProtoField(buf.data(), msg_end, pos, sw);
        }
      }
      pos = msg_end;
      max_piece_bytes_ = std::max(max_piece_bytes_, p.text.size());
      piece_to_id_[p.text] = p.id;
      pieces_.push_back(std::move(p));
    } else {
      SkipProtoField(buf.data(), buf.size(), pos, wire_type);
    }
  }

  if (auto it = piece_to_id_.find("<pad>"); it != piece_to_id_.end()) pad_id_ = it->second;
  if (auto it = piece_to_id_.find("</s>"); it != piece_to_id_.end()) eos_id_ = it->second;
  if (auto it = piece_to_id_.find("<unk>"); it != piece_to_id_.end()) unk_id_ = it->second;
  return !pieces_.empty();
}

bool SpmTokenizer::load_hf_tokenizer_json(const std::string& tokenizer_json_path) {
  std::ifstream f(tokenizer_json_path);
  if (!f.is_open()) return false;
  std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  size_t vocab_pos = content.find("\"vocab\"");
  if (vocab_pos == std::string::npos) return false;
  size_t arr_pos = content.find('[', vocab_pos);
  if (arr_pos == std::string::npos) return false;

  pieces_.clear();
  piece_to_id_.clear();
  max_piece_bytes_ = 1;

  size_t pos = arr_pos + 1;
  int32_t id = 0;
  while (pos < content.size()) {
    while (pos < content.size() &&
           (std::isspace(static_cast<unsigned char>(content[pos])) || content[pos] == ',')) {
      ++pos;
    }
    if (pos >= content.size() || content[pos] == ']') break;
    if (content[pos] != '[') break;
    ++pos;
    while (pos < content.size() && content[pos] != '"') ++pos;
    if (pos >= content.size()) break;
    ++pos;
    std::string tok;
    while (pos < content.size()) {
      char c = content[pos++];
      if (c == '"') break;
      if (c == '\\' && pos < content.size()) {
        char e = content[pos++];
        if (e == 'u' && pos + 4 <= content.size()) {
          uint32_t cp =
              static_cast<uint32_t>(std::strtoul(content.substr(pos, 4).c_str(), nullptr, 16));
          pos += 4;
          if (cp == 0x2581u) {
            tok += kSpSpace;
          } else if (cp < 0x80u) {
            tok.push_back(static_cast<char>(cp));
          }
        } else {
          tok.push_back(e);
        }
      } else {
        tok.push_back(c);
      }
    }
    while (pos < content.size() && (content[pos] == ',' || std::isspace(static_cast<unsigned char>(content[pos])))) {
      ++pos;
    }
    char* endp = nullptr;
    float score = std::strtof(content.c_str() + pos, &endp);
    if (endp != content.c_str() + pos) {
      pos = static_cast<size_t>(endp - content.c_str());
    }
    while (pos < content.size() && content[pos] != ']') ++pos;
    if (pos < content.size()) ++pos;

    Piece p{tok, score, id++};
    max_piece_bytes_ = std::max(max_piece_bytes_, p.text.size());
    piece_to_id_[p.text] = p.id;
    pieces_.push_back(std::move(p));
  }
  return !pieces_.empty();
}

bool SpmTokenizer::load_from_gguf(const formats::GgufParser& gguf) {
  const auto& meta = gguf.metadata();
  auto tok_it = meta.find("tokenizer.ggml.tokens");
  if (tok_it == meta.end()) return false;
  const auto* tok_vec = std::get_if<std::vector<std::string>>(&tok_it->second);
  if (tok_vec == nullptr || tok_vec->empty()) return false;

  const std::vector<float>* scores_vec = nullptr;
  if (auto sc_it = meta.find("tokenizer.ggml.scores"); sc_it != meta.end()) {
    scores_vec = std::get_if<std::vector<float>>(&sc_it->second);
  }

  pieces_.clear();
  piece_to_id_.clear();
  max_piece_bytes_ = 1;
  pad_id_ = 0;
  eos_id_ = 1;
  unk_id_ = 2;
  pieces_.reserve(tok_vec->size());

  for (size_t i = 0; i < tok_vec->size(); ++i) {
    Piece p;
    p.id = static_cast<int32_t>(i);
    p.text = (*tok_vec)[i];
    p.score = (scores_vec != nullptr && i < scores_vec->size()) ? (*scores_vec)[i] : -5.0f;
    max_piece_bytes_ = std::max(max_piece_bytes_, p.text.size());
    piece_to_id_[p.text] = p.id;
    pieces_.push_back(std::move(p));
  }
  if (auto it = piece_to_id_.find("<pad>"); it != piece_to_id_.end()) pad_id_ = it->second;
  if (auto it = piece_to_id_.find("</s>"); it != piece_to_id_.end()) eos_id_ = it->second;
  if (auto it = piece_to_id_.find("<unk>"); it != piece_to_id_.end()) unk_id_ = it->second;
  return true;
}

void SpmTokenizer::init_synthetic_fallback() {
  pieces_.clear();
  piece_to_id_.clear();
  auto add = [&](const std::string& s, float score) {
    int32_t id = static_cast<int32_t>(pieces_.size());
    max_piece_bytes_ = std::max(max_piece_bytes_, s.size());
    piece_to_id_[s] = id;
    pieces_.push_back(Piece{s, score, id});
  };
  add("<pad>", 0.0f);
  add("</s>", 0.0f);
  add("<unk>", -20.0f);
  add(kSpSpace, -2.0f);
  for (int c = 33; c <= 126; ++c) {
    add(std::string(1, static_cast<char>(c)), -4.0f);
    add(std::string(kSpSpace) + static_cast<char>(c), -3.5f);
  }
}

std::vector<int32_t> SpmTokenizer::encode(const std::string& text, size_t max_length,
                                          bool pad_to_max, size_t* valid_len_out) const {
  std::vector<int32_t> out;
  out.reserve(max_length);

  const std::string norm = NormalizeT5Text(text);
  if (!norm.empty() && !pieces_.empty()) {
    const size_t n = norm.size();
    constexpr float kNegInf = -1e30f;
    std::vector<float> best_score(n + 1, kNegInf);
    std::vector<size_t> best_prev(n + 1, 0);
    std::vector<int32_t> best_id(n + 1, unk_id_);
    best_score[0] = 0.0f;

    for (size_t i = 0; i < n;) {
      if (best_score[i] > kNegInf * 0.5f) {
        const size_t max_len = std::min(max_piece_bytes_, n - i);
        bool matched_any = false;
        for (size_t len = 1; len <= max_len; ++len) {
          auto it = piece_to_id_.find(norm.substr(i, len));
          if (it != piece_to_id_.end()) {
            matched_any = true;
            const int32_t pid = it->second;
            const float cand = best_score[i] + pieces_[pid].score;
            if (cand > best_score[i + len]) {
              best_score[i + len] = cand;
              best_prev[i + len] = i;
              best_id[i + len] = pid;
            }
          }
        }
        if (!matched_any) {
          unsigned char lead = static_cast<unsigned char>(norm[i]);
          char hex_tok[8];
          std::snprintf(hex_tok, sizeof(hex_tok), "<0x%02X>", static_cast<unsigned>(lead));
          auto bit = piece_to_id_.find(hex_tok);
          if (bit != piece_to_id_.end()) {
            const float cand = best_score[i] - 15.0f;
            if (cand > best_score[i + 1]) {
              best_score[i + 1] = cand;
              best_prev[i + 1] = i;
              best_id[i + 1] = bit->second;
            }
          } else {
            size_t step = 1;
            if ((lead & 0xE0u) == 0xC0u) step = 2;
            else if ((lead & 0xF0u) == 0xE0u) step = 3;
            else if ((lead & 0xF8u) == 0xF0u) step = 4;
            step = std::min(step, n - i);
            const float cand = best_score[i] - 25.0f;
            if (cand > best_score[i + step]) {
              best_score[i + step] = cand;
              best_prev[i + step] = i;
              best_id[i + step] = unk_id_;
            }
          }
        }
      }
      unsigned char c = static_cast<unsigned char>(norm[i]);
      size_t char_len = 1;
      if ((c & 0xE0u) == 0xC0u) char_len = 2;
      else if ((c & 0xF0u) == 0xE0u) char_len = 3;
      else if ((c & 0xF8u) == 0xF0u) char_len = 4;
      size_t step = std::min(char_len, n - i);
      if (best_score[i + 1] > kNegInf * 0.5f && step > 1) {
        i += 1;
      } else {
        i += step;
      }
    }

    // Backtrack optimal Viterbi path.
    std::vector<int32_t> rev_ids;
    size_t cur = n;
    while (cur > 0) {
      rev_ids.push_back(best_id[cur]);
      cur = best_prev[cur];
    }
    for (auto it = rev_ids.rbegin(); it != rev_ids.rend(); ++it) {
      if (out.size() + 1 >= max_length) break;
      out.push_back(*it);
    }
  }

  out.push_back(eos_id_);
  if (valid_len_out != nullptr) {
    *valid_len_out = out.size();
  }
  if (pad_to_max) {
    while (out.size() < max_length) {
      out.push_back(pad_id_);
    }
  }
  return out;
}

}  // namespace betterdiff::tokenizers
