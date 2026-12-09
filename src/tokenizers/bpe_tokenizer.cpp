#include "betterdiff/tokenizers/bpe_tokenizer.hpp"

#include "betterdiff/server/png_encoder.hpp"
#include "embedded_clip_bpe.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>

namespace betterdiff::tokenizers {

namespace {

std::string CodepointToUtf8(uint32_t cp) {
  std::string out;
  if (cp <= 0x7Fu) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFu) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFFu) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return out;
}

// Splits UTF-8 string into individual UTF-8 character strings.
std::vector<std::string> SplitUtf8Chars(const std::string& s) {
  std::vector<std::string> chars;
  size_t i = 0;
  while (i < s.size()) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    if ((c & 0x80u) == 0) len = 1;
    else if ((c & 0xE0u) == 0xC0u) len = 2;
    else if ((c & 0xF0u) == 0xE0u) len = 3;
    else if ((c & 0xF8u) == 0xF0u) len = 4;
    len = std::min(len, s.size() - i);
    chars.push_back(s.substr(i, len));
    i += len;
  }
  return chars;
}

// Decodes JSON string escapes including \uXXXX surrogates.
bool ReadNextJsonString(const std::string& src, size_t& pos, std::string& out) {
  while (pos < src.size() && src[pos] != '"') {
    ++pos;
  }
  if (pos >= src.size()) return false;
  ++pos;  // skip opening '"'
  out.clear();
  while (pos < src.size()) {
    char c = src[pos++];
    if (c == '"') return true;
    if (c == '\\' && pos < src.size()) {
      char esc = src[pos++];
      switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
          if (pos + 4 <= src.size()) {
            uint32_t cp =
                static_cast<uint32_t>(std::strtoul(src.substr(pos, 4).c_str(), nullptr, 16));
            pos += 4;
            out += CodepointToUtf8(cp);
          }
          break;
        }
        default: out.push_back(esc); break;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

// Parses A1111 prompt emphasis segments like "(masterpiece:1.3), sharp focus"
struct WeightedSegment {
  std::string text;
  float weight = 1.0f;
};

std::vector<WeightedSegment> ParseWeightedPrompt(const std::string& prompt) {
  std::vector<WeightedSegment> segs;
  std::string cur;
  float cur_weight = 1.0f;
  std::vector<float> weight_stack;

  for (size_t i = 0; i < prompt.size(); ++i) {
    char c = prompt[i];
    if (c == '\\' && i + 1 < prompt.size()) {
      cur.push_back(prompt[++i]);
      continue;
    }
    if (c == '(') {
      if (!cur.empty()) {
        segs.push_back({cur, cur_weight});
        cur.clear();
      }
      // Look ahead for explicit ":weight)" before nested '('
      size_t close_p = prompt.find(')', i + 1);
      size_t nested_p = prompt.find('(', i + 1);
      float mult = 1.1f;
      if (close_p != std::string::npos && (nested_p == std::string::npos || close_p < nested_p)) {
        size_t colon = prompt.rfind(':', close_p);
        if (colon != std::string::npos && colon > i) {
          char* endp = nullptr;
          float parsed = std::strtof(prompt.c_str() + colon + 1, &endp);
          if (endp == prompt.c_str() + close_p && parsed > 0.0f && parsed <= 5.0f) {
            segs.push_back({prompt.substr(i + 1, colon - (i + 1)), cur_weight * parsed});
            i = close_p;
            continue;
          }
        }
      }
      weight_stack.push_back(cur_weight);
      cur_weight *= mult;
    } else if (c == ')' && !weight_stack.empty()) {
      if (!cur.empty()) {
        segs.push_back({cur, cur_weight});
        cur.clear();
      }
      cur_weight = weight_stack.back();
      weight_stack.pop_back();
    } else {
      cur.push_back(c);
    }
  }
  if (!cur.empty()) {
    segs.push_back({cur, cur_weight});
  }
  if (segs.empty()) {
    segs.push_back({"", 1.0f});
  }
  return segs;
}

std::vector<std::string> PreTokenizeClip(const std::string& text) {
  std::vector<std::string> words;
  std::string lower;
  lower.reserve(text.size());
  for (unsigned char c : text) {
    lower.push_back(static_cast<char>(std::tolower(c)));
  }

  size_t i = 0;
  while (i < lower.size()) {
    unsigned char c = static_cast<unsigned char>(lower[i]);
    if (std::isspace(c)) {
      ++i;
      continue;
    }
    if (std::isalpha(c)) {
      size_t start = i;
      while (i < lower.size() && std::isalpha(static_cast<unsigned char>(lower[i]))) {
        ++i;
      }
      words.push_back(lower.substr(start, i - start));
    } else if (std::isdigit(c)) {
      // CLIP regex splits individual digits [0-9]
      words.push_back(lower.substr(i, 1));
      ++i;
    } else if ((c & 0x80u) != 0) {
      size_t start = i;
      while (i < lower.size() && (static_cast<unsigned char>(lower[i]) & 0x80u) != 0) {
        ++i;
      }
      words.push_back(lower.substr(start, i - start));
    } else {
      words.push_back(lower.substr(i, 1));
      ++i;
    }
  }
  return words;
}

std::vector<std::string> PreTokenizeQwen(const std::string& text) {
  std::vector<std::string> chunks;
  size_t i = 0;
  while (i < text.size()) {
    std::string tok;
    if (text[i] == ' ' && i + 1 < text.size() && !std::isspace(static_cast<unsigned char>(text[i + 1]))) {
      tok.push_back(text[i++]);
    }
    if (i >= text.size()) {
      if (!tok.empty()) chunks.push_back(tok);
      break;
    }
    unsigned char c = static_cast<unsigned char>(text[i]);
    if (std::isalpha(c) || (c & 0x80u) != 0) {
      while (i < text.size() && (std::isalpha(static_cast<unsigned char>(text[i])) ||
                                 (static_cast<unsigned char>(text[i]) & 0x80u) != 0)) {
        tok.push_back(text[i++]);
      }
    } else if (std::isdigit(c)) {
      tok.push_back(text[i++]);
    } else if (std::isspace(c)) {
      while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) {
        tok.push_back(text[i++]);
      }
    } else {
      tok.push_back(text[i++]);
    }
    chunks.push_back(std::move(tok));
  }
  return chunks;
}

}  // namespace

BpeTokenizer::BpeTokenizer(BpeFlavor flavor) : flavor_(flavor), byte_encoder_(256) {
  if (flavor_ == BpeFlavor::QWEN2_5) {
    bos_id_ = 151644;  // <|im_start|>
    eos_id_ = 151645;  // <|im_end|>
    unk_id_ = 151643;
    pad_id_ = 151643;
  }

  // Exact GPT-2 / OpenAI CLIP bytes_to_unicode bijection.
  std::vector<bool> direct(256, false);
  for (int b = 33; b <= 126; ++b) direct[b] = true;
  for (int b = 161; b <= 172; ++b) direct[b] = true;
  for (int b = 174; b <= 255; ++b) direct[b] = true;

  uint32_t extra = 0;
  for (int b = 0; b < 256; ++b) {
    uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + extra++);
    byte_encoder_[b] = CodepointToUtf8(cp);
  }
}

std::string BpeTokenizer::bytes_to_bpe_unicode(const std::string& raw) const {
  std::string out;
  out.reserve(raw.size() * 2);
  for (unsigned char b : raw) {
    out += byte_encoder_[b];
  }
  return out;
}

bool BpeTokenizer::load_vocab_and_merges_from_memory(const std::string& vcontent,
                                                     const std::string& merges_txt) {
  token_to_id_.clear();
  size_t pos = 0;
  while (pos < vcontent.size()) {
    std::string key;
    if (!ReadNextJsonString(vcontent, pos, key)) break;
    while (pos < vcontent.size() && (std::isspace(static_cast<unsigned char>(vcontent[pos])) ||
                                     vcontent[pos] == ':')) {
      ++pos;
    }
    char* endp = nullptr;
    long id = std::strtol(vcontent.c_str() + pos, &endp, 10);
    if (endp != vcontent.c_str() + pos) {
      token_to_id_[key] = static_cast<int32_t>(id);
      pos = static_cast<size_t>(endp - vcontent.c_str());
    }
  }

  if (!merges_txt.empty()) {
    merge_ranks_.clear();
    std::istringstream ms(merges_txt);
    std::string line;
    int32_t rank = 0;
    while (std::getline(ms, line)) {
      if (line.empty() || line[0] == '#') continue;
      size_t sp = line.find(' ');
      if (sp == std::string::npos) continue;
      std::string second = line.substr(sp + 1);
      while (!second.empty() && (second.back() == '\r' || second.back() == '\n')) {
        second.pop_back();
      }
      merge_ranks_[line.substr(0, sp) + "\t" + second] = rank++;
    }
  }

  if (auto it = token_to_id_.find("<|startoftext|>"); it != token_to_id_.end()) bos_id_ = it->second;
  if (auto it = token_to_id_.find("<|endoftext|>"); it != token_to_id_.end()) {
    eos_id_ = it->second;
    unk_id_ = it->second;
    if (flavor_ == BpeFlavor::CLIP) pad_id_ = it->second;
  }
  return !token_to_id_.empty();
}

bool BpeTokenizer::load_vocab_and_merges(const std::string& vocab_json_path,
                                         const std::string& merges_path) {
  std::ifstream vf(vocab_json_path);
  if (!vf.is_open()) return false;
  std::string vcontent((std::istreambuf_iterator<char>(vf)), std::istreambuf_iterator<char>());
  std::string mcontent;
  std::ifstream mf(merges_path);
  if (mf.is_open()) {
    mcontent.assign((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
  }
  return load_vocab_and_merges_from_memory(vcontent, mcontent);
}

bool BpeTokenizer::load_embedded_clip() {
  if (flavor_ != BpeFlavor::CLIP) return false;
  auto raw = server::PngEncoder::zlib_decompress(embedded::kClipBpeZlibData,
                                                 embedded::kClipBpeZlibSize);
  if (raw.empty()) return false;
  auto it = std::find(raw.begin(), raw.end(), 0);
  if (it == raw.end()) return false;
  std::string vocab_json(reinterpret_cast<const char*>(raw.data()),
                         static_cast<size_t>(it - raw.begin()));
  std::string merges_txt(reinterpret_cast<const char*>(&(*it) + 1),
                         static_cast<size_t>(raw.end() - it - 1));
  return load_vocab_and_merges_from_memory(vocab_json, merges_txt);
}

bool BpeTokenizer::load_hf_tokenizer_json(const std::string& tokenizer_json_path) {
  std::ifstream tf(tokenizer_json_path);
  if (!tf.is_open()) return false;
  std::string content((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());

  size_t vocab_pos = content.find("\"vocab\"");
  if (vocab_pos == std::string::npos) return false;
  size_t brace_pos = content.find('{', vocab_pos);
  if (brace_pos == std::string::npos) return false;

  token_to_id_.clear();
  size_t pos = brace_pos + 1;
  while (pos < content.size()) {
    while (pos < content.size() &&
           (std::isspace(static_cast<unsigned char>(content[pos])) || content[pos] == ',')) {
      ++pos;
    }
    if (pos < content.size() && content[pos] == '}') {
      ++pos;
      break;
    }
    std::string key;
    if (!ReadNextJsonString(content, pos, key)) break;
    while (pos < content.size() &&
           (std::isspace(static_cast<unsigned char>(content[pos])) || content[pos] == ':')) {
      ++pos;
    }
    char* endp = nullptr;
    long id = std::strtol(content.c_str() + pos, &endp, 10);
    if (endp != content.c_str() + pos) {
      token_to_id_[key] = static_cast<int32_t>(id);
      pos = static_cast<size_t>(endp - content.c_str());
    } else {
      break;
    }
  }

  size_t merges_pos = content.find("\"merges\"", pos);
  if (merges_pos != std::string::npos) {
    size_t arr_pos = content.find('[', merges_pos);
    if (arr_pos != std::string::npos) {
      merge_ranks_.clear();
      size_t mpos = arr_pos + 1;
      int32_t rank = 0;
      while (mpos < content.size()) {
        while (mpos < content.size() &&
               (std::isspace(static_cast<unsigned char>(content[mpos])) || content[mpos] == ',')) {
          ++mpos;
        }
        if (mpos < content.size() && content[mpos] == ']') break;
        if (content[mpos] == '[') {
          ++mpos;
          std::string a, b;
          if (!ReadNextJsonString(content, mpos, a)) break;
          if (!ReadNextJsonString(content, mpos, b)) break;
          while (mpos < content.size() && content[mpos] != ']') ++mpos;
          if (mpos < content.size()) ++mpos;
          merge_ranks_[a + "\t" + b] = rank++;
        } else {
          std::string pair;
          if (!ReadNextJsonString(content, mpos, pair)) break;
          size_t sp = pair.find(' ');
          if (sp != std::string::npos) {
            merge_ranks_[pair.substr(0, sp) + "\t" + pair.substr(sp + 1)] = rank++;
          }
        }
      }
    }
  }
  return !token_to_id_.empty();
}

bool BpeTokenizer::load_from_gguf(const formats::GgufParser& gguf) {
  const auto& meta = gguf.metadata();
  auto tok_it = meta.find("tokenizer.ggml.tokens");
  if (tok_it == meta.end()) return false;
  const auto* tok_vec = std::get_if<std::vector<std::string>>(&tok_it->second);
  if (tok_vec == nullptr || tok_vec->empty()) return false;

  token_to_id_.clear();
  for (size_t i = 0; i < tok_vec->size(); ++i) {
    token_to_id_[(*tok_vec)[i]] = static_cast<int32_t>(i);
  }

  merge_ranks_.clear();
  if (auto m_it = meta.find("tokenizer.ggml.merges"); m_it != meta.end()) {
    if (const auto* m_vec = std::get_if<std::vector<std::string>>(&m_it->second)) {
      for (size_t i = 0; i < m_vec->size(); ++i) {
        const std::string& line = (*m_vec)[i];
        size_t sp = line.find(' ');
        if (sp != std::string::npos) {
          merge_ranks_[line.substr(0, sp) + "\t" + line.substr(sp + 1)] = static_cast<int32_t>(i);
        }
      }
    }
  }
  return true;
}

void BpeTokenizer::init_synthetic_fallback() {
  token_to_id_.clear();
  merge_ranks_.clear();
  int32_t next_id = 0;
  for (int b = 0; b < 256; ++b) {
    token_to_id_[byte_encoder_[b]] = next_id++;
    token_to_id_[byte_encoder_[b] + "</w>"] = next_id++;
  }
  token_to_id_["<|startoftext|>"] = bos_id_;
  token_to_id_["<|endoftext|>"] = eos_id_;
}

std::vector<std::string> BpeTokenizer::bpe_word(const std::string& encoded_word) const {
  std::vector<std::string> symbols = SplitUtf8Chars(encoded_word);
  if (symbols.empty()) return symbols;
  if (flavor_ == BpeFlavor::CLIP) {
    symbols.back() += "</w>";
  }
  if (symbols.size() == 1 || merge_ranks_.empty()) {
    return symbols;
  }

  while (symbols.size() > 1) {
    int32_t best_rank = std::numeric_limits<int32_t>::max();
    size_t best_idx = symbols.size();
    for (size_t i = 0; i + 1 < symbols.size(); ++i) {
      auto it = merge_ranks_.find(symbols[i] + "\t" + symbols[i + 1]);
      if (it != merge_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_idx == symbols.size()) {
      break;
    }
    const std::string first = symbols[best_idx];
    const std::string second = symbols[best_idx + 1];
    std::vector<std::string> next_syms;
    next_syms.reserve(symbols.size());
    size_t i = 0;
    while (i < symbols.size()) {
      if (i + 1 < symbols.size() && symbols[i] == first && symbols[i + 1] == second) {
        next_syms.push_back(first + second);
        i += 2;
      } else {
        next_syms.push_back(std::move(symbols[i]));
        ++i;
      }
    }
    symbols = std::move(next_syms);
  }
  return symbols;
}

EncodedPromptTokens BpeTokenizer::encode(const std::string& prompt, size_t max_length,
                                         int32_t custom_pad_id) const {
  EncodedPromptTokens res;
  const int32_t eff_pad = (custom_pad_id >= 0) ? custom_pad_id : pad_id_;

  res.ids.reserve(max_length);
  res.weights.reserve(max_length);
  res.ids.push_back(bos_id_);
  res.weights.push_back(1.0f);

  const auto segments = ParseWeightedPrompt(prompt);
  for (const auto& seg : segments) {
    const auto words =
        (flavor_ == BpeFlavor::CLIP) ? PreTokenizeClip(seg.text) : PreTokenizeQwen(seg.text);
    for (const auto& w : words) {
      const std::string byte_str = bytes_to_bpe_unicode(w);
      const auto pieces = bpe_word(byte_str);
      for (const auto& p : pieces) {
        if (res.ids.size() + 1 >= max_length) break;
        auto it = token_to_id_.find(p);
        int32_t tid = (it != token_to_id_.end()) ? it->second : unk_id_;
        res.ids.push_back(tid);
        res.weights.push_back(seg.weight);
      }
      if (res.ids.size() + 1 >= max_length) break;
    }
    if (res.ids.size() + 1 >= max_length) break;
  }

  res.eos_position = static_cast<int>(res.ids.size());
  res.ids.push_back(eos_id_);
  res.weights.push_back(1.0f);

  while (res.ids.size() < max_length) {
    res.ids.push_back(eff_pad);
    res.weights.push_back(1.0f);
  }
  return res;
}

}  // namespace betterdiff::tokenizers
