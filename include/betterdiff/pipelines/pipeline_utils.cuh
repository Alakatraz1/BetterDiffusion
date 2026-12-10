#pragma once

#include "betterdiff/core/arena.hpp"
#include "betterdiff/cuda/cuda_context.cuh"
#include "betterdiff/cuda/kernels_norms_acts.cuh"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/cuda/ping_pong_streamer.cuh"
#include "betterdiff/formats/model_inspector.hpp"
#include "betterdiff/formats/safetensors_parser.hpp"
#include "betterdiff/pipelines/pipeline_base.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace betterdiff::pipelines {

namespace detail_fs = std::filesystem;

inline std::string LowerAsciiStr(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

inline std::string StripWeightSuffix(const std::string& name) {
  if (name.size() > 7 && name.compare(name.size() - 7, 7, ".weight") == 0) {
    return name.substr(0, name.size() - 7);
  }
  return name;
}

inline float ReadTensorScalarF32(const formats::TensorInfo* ti) {
  if (ti == nullptr || ti->data == nullptr || ti->byte_size == 0) return 1.0f;
  float v = 1.0f;
  cuda::DequantizeRowCpu(ti->data, ti->dtype, &v, 1);
  return (std::isfinite(v) && v != 0.0f) ? v : 1.0f;
}

inline const formats::TensorInfo* FindTensorOptionalPrefix(
    const formats::ModelTensorStore& store, const std::string& key,
    const std::string& opt_prefix = "model.diffusion_model.") {
  if (const auto* t = store.find(key)) return t;
  if (!opt_prefix.empty()) return store.find(opt_prefix + key);
  return nullptr;
}

// Unified linear tensor descriptor supporting NVFP4, Scaled-FP8 (*.scale_weight / .weight_scale),
// F16, BF16, F32, and GGUF Q4_K..Q8_0 weights.
inline cuda::StreamTensorDesc MakeScaledLinearDesc(const std::string& key,
                                                   const formats::ModelTensorStore& store,
                                                   const std::string& base_name,
                                                   bool allow_missing = false) {
  cuda::StreamTensorDesc d;
  d.key = key;
  const auto* w = FindTensorOptionalPrefix(store, base_name + ".weight");
  if (w == nullptr) w = FindTensorOptionalPrefix(store, base_name);
  if (w == nullptr) {
    if (allow_missing) return d;
    throw std::runtime_error("Missing checkpoint tensor: " + base_name + ".weight");
  }

  const auto* ws1 = FindTensorOptionalPrefix(store, base_name + ".weight_scale");
  const auto* ws2 = FindTensorOptionalPrefix(store, base_name + ".weight_scale_2");
  if (w->dtype == formats::WeightDType::U8 && ws1 != nullptr && ws2 != nullptr &&
      w->shape.size() == 2) {
    const int64_t N = w->shape[0];
    const int64_t K = w->shape[1] * 2;
    d.dtype = formats::WeightDType::NVFP4;
    d.shape = {N, K};
    d.mmap_src = w->data;
    d.nvfp4_scale_src = ws1->data;
    d.nvfp4_out_rows = N;
    d.nvfp4_in_cols = K;
    d.byte_size = static_cast<size_t>(N * (K >> 1) + N * (K >> 4));
    d.weight_scale = ReadTensorScalarF32(ws2);
  } else {
    d.dtype = w->dtype;
    d.shape = w->shape;
    d.mmap_src = w->data;
    d.byte_size = w->byte_size;
    d.weight_scale = 1.0f;
    if (w->dtype == formats::WeightDType::FP8_E4M3) {
      const std::string stem = StripWeightSuffix(w->name);
      if (const auto* sc = store.find_any({stem + ".scale_weight", stem + ".weight_scale",
                                           w->name + "_scale", stem + ".scale"})) {
        d.weight_scale = ReadTensorScalarF32(sc);
      }
    }
  }
  return d;
}

inline cuda::StreamTensorDesc MakeRawStreamDesc(const std::string& key,
                                                const formats::TensorInfo* ti) {
  cuda::StreamTensorDesc d;
  d.key = key;
  if (ti != nullptr) {
    d.dtype = ti->dtype;
    d.shape = ti->shape;
    d.mmap_src = ti->data;
    d.byte_size = ti->byte_size;
    if (ti->dtype == formats::WeightDType::FP8_E4M3 && ti->byte_size > 0) {
      // Scale filled by MakeScaledLinearDesc if needed; default 1.0
      d.weight_scale = 1.0f;
    }
  }
  return d;
}

// Stages host bytes through PinnedHostArena so cudaMemcpyAsync never reads from stack/pageable RAM.
inline void UploadPinnedBytesAsync(core::PinnedHostArena& pinned, void* d_dst, const void* h_src,
                                   size_t bytes, cudaStream_t stream) {
  if (bytes == 0 || d_dst == nullptr || h_src == nullptr) return;
  void* h_pin = pinned.alloc(bytes, 64, true);
  std::memcpy(h_pin, h_src, bytes);
  BD_CUDA_CHECK(cudaMemcpyAsync(d_dst, h_pin, bytes, cudaMemcpyHostToDevice, stream));
}

template <typename T>
inline T* AllocAndUploadPinnedAsync(core::VramArena& vram, core::PinnedHostArena& pinned,
                                    const T* h_src, size_t count, cudaStream_t stream) {
  if (count == 0 || h_src == nullptr) return nullptr;
  T* d_dst = vram.alloc_typed<T>(count, 256);
  UploadPinnedBytesAsync(pinned, d_dst, h_src, count * sizeof(T), stream);
  return d_dst;
}

inline void* UploadRawArenaBatched(core::VramArena& vram, core::PinnedHostArena& pinned,
                                   const formats::TensorInfo* ti, cudaStream_t stream) {
  if (ti == nullptr || ti->data == nullptr || ti->byte_size == 0) return nullptr;
  void* d_ptr = vram.alloc(ti->byte_size, 256);
  UploadPinnedBytesAsync(pinned, d_ptr, ti->data, ti->byte_size, stream);
  return d_ptr;
}

inline float* UploadVecFp32ArenaBatched(core::VramArena& vram, core::PinnedHostArena& pinned,
                                        const formats::TensorInfo* ti, cudaStream_t stream) {
  if (ti == nullptr || ti->data == nullptr) return nullptr;
  const int64_t n = ti->numel();
  void* d_raw = UploadRawArenaBatched(vram, pinned, ti, stream);
  if (ti->dtype == formats::WeightDType::F32) return static_cast<float*>(d_raw);
  float* d_f32 = vram.alloc_typed<float>(static_cast<size_t>(n), 256);
  cuda::launch_dequantize_to_fp32(d_raw, ti->dtype, d_f32, n, stream);
  return d_f32;
}

// Type-safe companion resolver matching ModelArch + strict subtype ("flux-16ch", "wan-3d-16ch",
// "t5-xxl", "umt5-xxl", "qwen3-4b", "qwen2.5-vl", "clip-l", "clip-g").
inline std::string FindCompanionBySubtype(const std::string& explicit_path,
                                          const std::string& model_path,
                                          formats::ModelArch target_arch,
                                          const std::string& expected_subtype,
                                          const std::string& name_hint = "") {
  if (!explicit_path.empty() && detail_fs::exists(explicit_path)) {
    const auto mi = formats::ModelInspector::inspect_file(explicit_path);
    const std::string actual =
        (target_arch == formats::ModelArch::COMPONENT_VAE) ? mi.vae_kind : mi.encoder_kind;
    if (!expected_subtype.empty() && !actual.empty() && actual != expected_subtype) {
      throw std::runtime_error("Incompatible companion '" + mi.filename + "' (detected '" +
                               actual + "', expected '" + expected_subtype + "').");
    }
    return explicit_path;
  }

  std::vector<detail_fs::path> search_dirs;
  if (!model_path.empty()) {
    detail_fs::path mp(model_path);
    if (mp.has_parent_path()) {
      search_dirs.push_back(mp.parent_path());
      if (mp.parent_path().has_parent_path()) {
        search_dirs.push_back(mp.parent_path().parent_path());
      }
    }
  }
  search_dirs.push_back(detail_fs::current_path() / "models");

  std::string best_match;
  for (const auto& dir : search_dirs) {
    if (dir.empty() || !detail_fs::exists(dir)) continue;
    const auto cat = formats::ModelInspector::scan_directory(dir.string());
    const auto& list = (target_arch == formats::ModelArch::COMPONENT_VAE)
                           ? cat.companion_vaes
                           : cat.companion_encoders;
    for (const auto& m : list) {
      if (m.arch != target_arch) continue;
      const std::string actual =
          (target_arch == formats::ModelArch::COMPONENT_VAE) ? m.vae_kind : m.encoder_kind;
      if (!expected_subtype.empty() && !actual.empty() && actual != expected_subtype) continue;
      if (best_match.empty()) best_match = m.path;
      if (!name_hint.empty() && LowerAsciiStr(m.filename).find(name_hint) != std::string::npos) {
        return m.path;
      }
    }
    if (!best_match.empty()) return best_match;
  }
  return best_match;
}

struct CudaGraphRunner {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  ~CudaGraphRunner() { reset(); }
  CudaGraphRunner() = default;
  CudaGraphRunner(const CudaGraphRunner&) = delete;
  CudaGraphRunner& operator=(const CudaGraphRunner&) = delete;
  void reset() {
    if (exec != nullptr) {
      cudaGraphExecDestroy(exec);
      exec = nullptr;
    }
    if (graph != nullptr) {
      cudaGraphDestroy(graph);
      graph = nullptr;
    }
  }
  bool valid() const noexcept { return exec != nullptr; }
};

// Unified Runtime LoRA + LyCORIS LoKr Adapter Manager:
//   - Keeps adapter safetensors mmaps open across Stage 2
//   - Supports LoRA (lora_A/B, lora_down/up + optional .alpha)
//   - Supports direct & decomposed LoKr (lokr_w1/w2 and lokr_w1_a/b, lokr_w2_a/b)
//   - Keeps all small lokr_w1 [p, q] matrices resident in VRAM (0 H2D copies during denoising!)
class RuntimeAdapterManager {
 public:
  struct LoadedFile {
    std::unique_ptr<formats::ModelTensorStore> store;
    float strength = 1.0f;
  };

  struct AdapterOp {
    bool is_lokr = false;
    float strength = 1.0f;
    float scale = 1.0f;
    int rank = 0;
    int p = 0, q = 0, r = 0, s = 0;
    std::string key_a;  // In StreamBlockPack (or TensorInfo ptr if resident)
    std::string key_b;
    const formats::TensorInfo* ti_a = nullptr;
    const formats::TensorInfo* ti_b = nullptr;
    const formats::TensorInfo* ti_w2_extra = nullptr;  // optional w2_b for decomposed
    size_t w1_vram_float_offset = 0;
    std::vector<float> host_w1_f32;
    std::vector<uint16_t> host_w2_f16;  // populated only for decomposed LoKr w2
    size_t w2_vram_f16_offset = 0;
  };

  void add_adapters_from_request(const GenerationRequest& req) {
    auto push = [&](const std::string& p, float st) {
      if (p.empty() || !detail_fs::exists(p) || std::fabs(st) < 1e-6f) return;
      LoadedFile lf;
      lf.store = std::make_unique<formats::ModelTensorStore>();
      lf.store->add_file(p);
      lf.strength = st;
      files_.push_back(std::move(lf));
    };
    push(req.lora_path, req.lora_strength);
    for (const auto& ex : req.extra_loras) {
      if (ex.path != req.lora_path) push(ex.path, ex.strength);
    }
  }

  bool empty() const noexcept { return files_.empty(); }
  size_t file_count() const noexcept { return files_.size(); }
  int max_rank() const noexcept { return max_rank_; }
  size_t matched_count() const noexcept { return matched_count_; }

  void register_for_block(
      const std::string& layer_prefix, const std::vector<std::string>& targets,
      const std::vector<std::string>& alt_prefixes, std::vector<cuda::StreamTensorDesc>& descs,
      std::unordered_map<std::string, std::vector<AdapterOp>>& block_ops_out, int blk_tag,
      bool stream_into_block) {
    for (size_t fi = 0; fi < files_.size(); ++fi) {
      const auto& lf = files_[fi];
      for (const auto& tgt : targets) {
        std::vector<std::string> stems;
        stems.push_back("diffusion_model." + layer_prefix + "." + tgt);
        stems.push_back(layer_prefix + "." + tgt);
        for (const auto& ap : alt_prefixes) {
          stems.push_back(ap + "." + tgt);
        }

        auto find_sfx = [&](const char* sfx) -> const formats::TensorInfo* {
          for (const auto& st : stems) {
            if (const auto* t = lf.store->find(st + sfx)) return t;
          }
          return nullptr;
        };

        const auto* la = find_sfx(".lora_A.weight");
        if (!la) la = find_sfx(".lora_down.weight");
        const auto* lb = find_sfx(".lora_B.weight");
        if (!lb) lb = find_sfx(".lora_up.weight");
        if (la && lb && la->shape.size() == 2 && lb->shape.size() == 2) {
          AdapterOp op;
          op.is_lokr = false;
          op.strength = lf.strength;
          op.rank = static_cast<int>(la->shape[0]);
          max_rank_ = std::max(max_rank_, op.rank);
          float alpha = static_cast<float>(op.rank);
          if (const auto* al = find_sfx(".alpha")) {
            alpha = ReadTensorScalarF32(al);
          }
          op.scale = (op.rank > 0 ? alpha / static_cast<float>(op.rank) : 1.0f) * lf.strength;
          op.ti_a = la;
          op.ti_b = lb;
          if (stream_into_block) {
            op.key_a = "ad" + std::to_string(blk_tag) + "_" + std::to_string(fi) + "_" + tgt + "_a";
            op.key_b = "ad" + std::to_string(blk_tag) + "_" + std::to_string(fi) + "_" + tgt + "_b";
            descs.push_back(MakeRawStreamDesc(op.key_a, la));
            descs.push_back(MakeRawStreamDesc(op.key_b, lb));
          }
          block_ops_out[tgt].push_back(std::move(op));
          ++matched_count_;
          continue;
        }

        const auto* w1 = find_sfx(".lokr_w1");
        const auto* w1_a = find_sfx(".lokr_w1_a");
        const auto* w1_b = find_sfx(".lokr_w1_b");
        const auto* w2 = find_sfx(".lokr_w2");
        if ((w1 || (w1_a && w1_b)) && w2 && w2->shape.size() == 2) {
          AdapterOp op;
          op.is_lokr = true;
          op.strength = lf.strength;
          op.scale = lf.strength;
          if (w1 && w1->shape.size() == 2) {
            op.p = static_cast<int>(w1->shape[0]);
            op.q = static_cast<int>(w1->shape[1]);
            op.host_w1_f32.resize(static_cast<size_t>(op.p) * op.q);
            cuda::DequantizeRowCpu(w1->data, w1->dtype, op.host_w1_f32.data(), op.p * op.q);
          } else {
            // Reconstruct decomposed w1 = (w1_a @ w1_b) * (alpha / rank_a)
            op.p = static_cast<int>(w1_a->shape[0]);
            int ra = static_cast<int>(w1_a->shape[1]);
            op.q = static_cast<int>(w1_b->shape[1]);
            float alpha = static_cast<float>(ra);
            if (const auto* al = find_sfx(".alpha")) alpha = ReadTensorScalarF32(al);
            float sc = (ra > 0 ? alpha / static_cast<float>(ra) : 1.0f);
            std::vector<float> a(op.p * ra), b(ra * op.q);
            cuda::DequantizeRowCpu(w1_a->data, w1_a->dtype, a.data(), op.p * ra);
            cuda::DequantizeRowCpu(w1_b->data, w1_b->dtype, b.data(), ra * op.q);
            op.host_w1_f32.assign(static_cast<size_t>(op.p) * op.q, 0.0f);
            for (int i = 0; i < op.p; ++i) {
              for (int j = 0; j < op.q; ++j) {
                float s = 0.0f;
                for (int k = 0; k < ra; ++k) s += a[i * ra + k] * b[k * op.q + j];
                op.host_w1_f32[i * op.q + j] = s * sc;
              }
            }
          }
          op.r = static_cast<int>(w2->shape[0]);
          op.s = static_cast<int>(w2->shape[1]);
          op.ti_b = w2;
          op.w1_vram_float_offset = staged_w1_f32_.size();
          staged_w1_f32_.insert(staged_w1_f32_.end(), op.host_w1_f32.begin(), op.host_w1_f32.end());
          if (stream_into_block) {
            op.key_b =
                "ad" + std::to_string(blk_tag) + "_" + std::to_string(fi) + "_" + tgt + "_w2";
            descs.push_back(MakeRawStreamDesc(op.key_b, w2));
          }
          block_ops_out[tgt].push_back(std::move(op));
          ++matched_count_;
        }
      }
    }
  }

  void finalize_vram(core::VramArena& vram, core::PinnedHostArena& pinned, cudaStream_t stream) {
    if (!staged_w1_f32_.empty()) {
      d_all_w1_f32_ = AllocAndUploadPinnedAsync(vram, pinned, staged_w1_f32_.data(),
                                                staged_w1_f32_.size(), stream);
    } else {
      d_all_w1_f32_ = nullptr;
    }
  }

  void apply_streamed(const cuda::ActiveBlockView& view,
                      const std::unordered_map<std::string, std::vector<AdapterOp>>& block_ops,
                      const std::string& tgt, const __half* d_in, __half* d_out, __half* d_lora_tmp,
                      __half* d_lokr_scratch, int rows, int N_out, int K_in,
                      cudaStream_t stream) const {
    auto it = block_ops.find(tgt);
    if (it == block_ops.end()) return;
    for (const auto& op : it->second) {
      if (!op.is_lokr) {
        const auto* da = view.desc(op.key_a);
        const auto* db = view.desc(op.key_b);
        if (!da || !db) continue;
        cuda::launch_fused_quant_gemm_f16(d_in, view.ptr(op.key_a), da->dtype, nullptr,
                                          formats::WeightDType::F32, d_lora_tmp, rows, op.rank,
                                          K_in, stream);
        cuda::launch_fused_quant_gemm_f16(d_lora_tmp, view.ptr(op.key_b), db->dtype, nullptr,
                                          formats::WeightDType::F32, d_out, rows, N_out, op.rank,
                                          stream, cuda::GemmActivation::NONE, true, op.scale);
      } else {
        const auto* dw2 = view.desc(op.key_b);
        if (!dw2 || op.p * op.r != N_out || op.q * op.s != K_in || d_all_w1_f32_ == nullptr) {
          continue;
        }
        const float* d_w1 = d_all_w1_f32_ + op.w1_vram_float_offset;
        cuda::launch_lokr_left_contract_f16(d_in, d_w1, d_lokr_scratch, rows, op.p, op.q, op.s,
                                            stream);
        cuda::launch_fused_quant_gemm_f16(d_lokr_scratch, view.ptr(op.key_b), dw2->dtype, nullptr,
                                          formats::WeightDType::F32, d_out, rows * op.p, op.r, op.s,
                                          stream, cuda::GemmActivation::NONE, true, op.scale);
      }
    }
  }

  void close_all() {
    for (auto& f : files_) {
      if (f.store) f.store->close_all();
    }
    files_.clear();
  }

  const std::vector<LoadedFile>& files() const noexcept { return files_; }

 private:
  std::vector<LoadedFile> files_;
  std::vector<float> staged_w1_f32_;
  float* d_all_w1_f32_ = nullptr;
  int max_rank_ = 32;
  size_t matched_count_ = 0;
};

}  // namespace betterdiff::pipelines
