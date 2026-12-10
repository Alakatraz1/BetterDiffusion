#include "betterdiff/pipelines/krea2_pipeline.hpp"

#include "betterdiff/core/lifecycle.hpp"
#include "betterdiff/cuda/kernels_attention.cuh"
#include "betterdiff/cuda/kernels_norms_acts.cuh"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/cuda/kernels_vae.cuh"
#include "betterdiff/pipelines/pipeline_utils.cuh"
#include "betterdiff/pipelines/teacache.hpp"
#include "betterdiff/pipelines/wan_pipeline.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

namespace betterdiff::pipelines {

namespace {

// Krea-2 conditioning taps 12 intermediate layers of Qwen3-4B / Qwen3-VL-4B BEFORE each block executes.
constexpr std::array<int, 12> kKrea2TapLayers = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};

const formats::TensorInfo* FindKreaTensor(const formats::ModelTensorStore& store,
                                          const std::string& key) {
  return FindTensorOptionalPrefix(store, key);
}

cuda::StreamTensorDesc MakeKreaLinearDesc(const std::string& key,
                                          const formats::ModelTensorStore& store,
                                          const std::string& base_name) {
  return MakeScaledLinearDesc(key, store, base_name);
}

cuda::StreamTensorDesc MakeRawDesc(const std::string& key, const formats::TensorInfo* ti) {
  return MakeRawStreamDesc(key, ti);
}

// Uploads a zero-centered Krea-2 RMSNorm `.scale` vector (`weight = 1.0f + scale`) as FP32 on GPU.
float* UploadZeroCenteredNormWeight(core::VramArena& vram, core::PinnedHostArena& pinned,
                                    cuda::CudaContext& ctx, const formats::TensorInfo* ti,
                                    int expected_dim) {
  const int dim = (ti && !ti->shape.empty()) ? static_cast<int>(ti->numel()) : expected_dim;
  std::vector<float> host(static_cast<size_t>(dim), 1.0f);
  if (ti != nullptr && ti->data != nullptr) {
    cuda::DequantizeRowCpu(ti->data, ti->dtype, host.data(), dim);
    for (float& v : host) v += 1.0f;
  }
  const size_t bytes = host.size() * sizeof(float);
  void* h_p = pinned.alloc(bytes, 64, true);
  std::memcpy(h_p, host.data(), bytes);
  float* d_p = vram.alloc_typed<float>(host.size(), 256);
  BD_CUDA_CHECK(
      cudaMemcpyAsync(d_p, h_p, bytes, cudaMemcpyHostToDevice, ctx.stream_compute()));
  return d_p;
}

// Copies a `View` (StreamTensorDesc) zero-centered `.scale` tensor already on GPU -> FP32 + 1.0f.
__global__ void DequantScalePlusOneKernel(const uint8_t* __restrict__ src,
                                           formats::WeightDType dtype, float* __restrict__ dst,
                                           int n, bool add_one) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float v = 0.0f;
  if (dtype == formats::WeightDType::BF16) {
    uint32_t bits = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(src)[idx]) << 16;
    memcpy(&v, &bits, 4);
  } else if (dtype == formats::WeightDType::F16) {
    v = __half2float(reinterpret_cast<const __half*>(src)[idx]);
  } else {
    v = reinterpret_cast<const float*>(src)[idx];
  }
  dst[idx] = add_one ? (1.0f + v) : v;
}

void DequantToFp32MaybePlusOne(const void* d_src, formats::WeightDType dtype, float* d_dst, int n,
                                bool add_one, cudaStream_t stream) {
  DequantScalePlusOneKernel<<<(n + 255) / 256, 256, 0, stream>>>(
      static_cast<const uint8_t*>(d_src), dtype, d_dst, n, add_one);
  BD_CUDA_CHECK(cudaGetLastError());
}

// Rearranges [L, 12, D] (layerwise output) -> [L * D, 12] (for projector [1, 12] GEMM) as FP16.
__global__ void RearrangeLndToLdnF16Kernel(const __half* __restrict__ src, __half* __restrict__ dst,
                                           int L, int N_layers, int D) {
  int64_t total = static_cast<int64_t>(L) * N_layers * D;
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int d = static_cast<int>(idx % D);
  int64_t rem = idx / D;
  int n = static_cast<int>(rem % N_layers);
  int l = static_cast<int>(rem / N_layers);
  dst[(static_cast<int64_t>(l) * D + d) * N_layers + n] = src[idx];
}

// Compute out_mod[i] = tvec[i] + mod_lin[i] cleanly in FP32.
__global__ void AddModLinF32Kernel(const float* __restrict__ tvec, const uint8_t* __restrict__ mod_lin,
                                   formats::WeightDType dtype, float* __restrict__ out, int n) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float mv = 0.0f;
  if (dtype == formats::WeightDType::BF16) {
    uint32_t bits = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(mod_lin)[idx]) << 16;
    memcpy(&mv, &bits, 4);
  } else if (dtype == formats::WeightDType::F16) {
    mv = __half2float(reinterpret_cast<const __half*>(mod_lin)[idx]);
  } else {
    mv = reinterpret_cast<const float*>(mod_lin)[idx];
  }
  out[idx] = tvec[idx] + mv;
}

__global__ void KreaPatchifyKernel(const float* __restrict__ lat, __half* __restrict__ patches,
                                   int C, int H_lat, int W_lat, int h_p, int w_p) {
  const int64_t img_tokens = static_cast<int64_t>(h_p) * w_p;
  const int64_t total = img_tokens * C * 4;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int f = static_cast<int>(idx % (C * 4));
  const int tok = static_cast<int>(idx / (C * 4));
  const int py = tok / w_p;
  const int px = tok % w_p;
  const int c = f >> 2;
  const int sub = f & 3;
  const int dy = sub >> 1;
  const int dx = sub & 1;
  const int y = py * 2 + dy;
  const int x = px * 2 + dx;
  float val = (y < H_lat && x < W_lat)
                  ? lat[(static_cast<int64_t>(c) * H_lat + y) * W_lat + x]
                  : 0.0f;
  patches[idx] = __float2half(val);
}

__global__ void KreaUnpatchifyKernel(const __half* __restrict__ patches, float* __restrict__ out_lat,
                                     int C, int H_lat, int W_lat, int h_p, int w_p) {
  const int64_t total = static_cast<int64_t>(C) * H_lat * W_lat;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int x = static_cast<int>(idx % W_lat);
  const int rem = static_cast<int>(idx / W_lat);
  const int y = rem % H_lat;
  const int c = rem / H_lat;
  const int py = y >> 1;
  const int px = x >> 1;
  const int sub = ((y & 1) << 1) | (x & 1);
  const int tok = py * w_p + px;
  const int f = (c << 2) | sub;
  out_lat[idx] = __half2float(patches[static_cast<int64_t>(tok) * (C * 4) + f]);
}

}  // namespace

Krea2Pipeline::Krea2Pipeline(cuda::CudaContext& ctx, core::VramArena& vram,
                             core::PinnedHostArena& pinned)
    : PipelineBase(ctx, vram, pinned), qwen3_tokenizer_(tokenizers::BpeFlavor::QWEN2_5) {}

CachedConditioning Krea2Pipeline::run_stage1_encode(formats::ModelTensorStore& store,
                                                    const GenerationRequest& req) {
  const std::string qwen_file = FindCompanionBySubtype(
      req.qwen_vl_path, req.model_path, formats::ModelArch::COMPONENT_QWEN_VL, "qwen3-4b", "qwen3");

  formats::ModelTensorStore ext_qwen;
  formats::ModelTensorStore* qsrc = &store;
  if (!qwen_file.empty()) {
    ext_qwen.add_file(qwen_file);
    qsrc = &ext_qwen;
  }

  if (qsrc->find_any({"model.embed_tokens.weight", "language_model.model.embed_tokens.weight",
                      "token_embd.weight", "embed_tokens.weight"}) == nullptr) {
    throw std::runtime_error(
        "Qwen3-4B / Qwen3-VL-4B text encoder not found for Krea-2. Place a Qwen3-4B GGUF or "
        "Safetensors encoder in models/encoders/ or select one in Companions.");
  }

  bool tok_ok = false;
  for (const auto& g : qsrc->gguf_files()) {
    if (qwen3_tokenizer_.load_from_gguf(*g)) {
      tok_ok = true;
      break;
    }
  }
  if (!tok_ok) {
    fs::path dir = qwen_file.empty() ? fs::path(req.model_path).parent_path()
                                     : fs::path(qwen_file).parent_path();
    if (!dir.empty() && fs::exists(dir / "tokenizer.json")) {
      tok_ok = qwen3_tokenizer_.load_hf_tokenizer_json((dir / "tokenizer.json").string());
    }
    if (!tok_ok) {
      const auto cat = formats::ModelInspector::scan_directory((fs::current_path() / "models").string());
      for (const auto& enc : cat.companion_encoders) {
        if (enc.arch == formats::ModelArch::COMPONENT_QWEN_VL && enc.encoder_kind == "qwen3-4b" &&
            LowerAsciiStr(enc.filename).find(".gguf") != std::string::npos) {
          formats::ModelTensorStore tmp_tok;
          tmp_tok.add_file(enc.path);
          for (const auto& g : tmp_tok.gguf_files()) {
            if (qwen3_tokenizer_.load_from_gguf(*g)) {
              tok_ok = true;
              break;
            }
          }
          tmp_tok.close_all();
          if (tok_ok) break;
        }
      }
    }
    if (!tok_ok && !qwen3_tokenizer_.is_loaded()) {
      qwen3_tokenizer_.init_synthetic_fallback();
    }
  }

  // Configurable Krea-2 prompt template (supports Default / Custom System Prompt / Raw Prompt Bypass).
  auto build_krea2_tokens = [&](const std::string& prompt_text, std::vector<int32_t>& ids_out,
                                int& template_end_out) {
    auto encode_raw = [&](const std::string& s) {
      auto enc = qwen3_tokenizer_.encode(s, 512, 151643);
      std::vector<int32_t> piece;
      if (enc.eos_position > 1) {
        piece.assign(enc.ids.begin() + 1, enc.ids.begin() + enc.eos_position);
      }
      return piece;
    };

    auto usr_toks = encode_raw(prompt_text);
    const size_t max_user = 220;
    if (usr_toks.size() > max_user) usr_toks.resize(max_user);

    ids_out.clear();
    if (req.raw_prompt) {
      ids_out.push_back(151644);  // <|im_start|>
      ids_out.push_back(872);     // user
      ids_out.push_back(198);     // \n
      template_end_out = static_cast<int>(ids_out.size());
      ids_out.insert(ids_out.end(), usr_toks.begin(), usr_toks.end());
      ids_out.push_back(151645);  // <|im_end|>
      ids_out.push_back(198);     // \n
      ids_out.push_back(151644);  // <|im_start|>
      auto asst_toks = encode_raw("assistant\n");
      ids_out.insert(ids_out.end(), asst_toks.begin(), asst_toks.end());
      return;
    }

    const std::string default_sys =
        "Describe the image by detailing the color, shape, size, texture, quantity, text, "
        "spatial relationships of the objects and background:";
    const std::string sys_body =
        "system\n" + (req.system_prompt.empty() ? default_sys : req.system_prompt);
    auto sys_toks = encode_raw(sys_body);
    auto asst_toks = encode_raw("assistant\n");

    ids_out.push_back(151644);  // <|im_start|>
    ids_out.insert(ids_out.end(), sys_toks.begin(), sys_toks.end());
    ids_out.push_back(151645);  // <|im_end|>
    ids_out.push_back(198);     // \n
    ids_out.push_back(151644);  // <|im_start|>
    ids_out.push_back(872);     // user
    ids_out.push_back(198);     // \n
    template_end_out = static_cast<int>(ids_out.size());
    ids_out.insert(ids_out.end(), usr_toks.begin(), usr_toks.end());
    ids_out.push_back(151645);  // <|im_end|>
    ids_out.push_back(198);     // \n
    ids_out.push_back(151644);  // <|im_start|>
    ids_out.insert(ids_out.end(), asst_toks.begin(), asst_toks.end());
  };

  auto encode_qwen3_12taps = [&](const std::string& prompt_text,
                                 std::vector<uint16_t>& out_12_l_d_fp16, int& out_seq_trimmed,
                                 int& out_dim) {
    vram_.reset_stage();
    pinned_.reset();

    std::vector<int32_t> tok_ids;
    int template_end = 0;
    build_krea2_tokens(prompt_text, tok_ids, template_end);
    const int seq_len = static_cast<int>(tok_ids.size());
    out_seq_trimmed = std::max(1, seq_len - template_end);

    const auto* emb_w = qsrc->find_any({"model.embed_tokens.weight",
                                        "language_model.model.embed_tokens.weight",
                                        "token_embd.weight", "embed_tokens.weight"});
    const int D = static_cast<int>(emb_w->shape.back());  // 2560 in Qwen3-VL-4B
    out_dim = D;

    // Zero-VRAM host mmap embedding lookup (supports F16/BF16/F32/Q4_K/Q5_K/Q6_K/Q8_0).
    const int64_t vocab_size = emb_w->shape.size() >= 2 ? emb_w->shape[0] : 1;
    const size_t row_bytes = emb_w->byte_size / static_cast<size_t>(std::max<int64_t>(1, vocab_size));
    std::vector<uint16_t> h_x_init(static_cast<size_t>(seq_len) * D);
    std::vector<float> row_f32(static_cast<size_t>(D));
    for (int t = 0; t < seq_len; ++t) {
      const int64_t id = std::clamp<int64_t>(tok_ids[t], 0, vocab_size - 1);
      const uint8_t* src_row = static_cast<const uint8_t*>(emb_w->data) + static_cast<size_t>(id) * row_bytes;
      cuda::DequantizeRowCpu(src_row, emb_w->dtype, row_f32.data(), D);
      uint16_t* dst_row = h_x_init.data() + static_cast<size_t>(t) * D;
      for (int d = 0; d < D; ++d) dst_row[d] = cuda::FloatToFp16Bits(row_f32[d]);
    }

    cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
    int num_layers = 0;
    int q_dim = D;
    int kv_dim = 1024;
    int ffn_dim = 9728;
    int head_dim = 128;

    for (int l = 0; l < 48; ++l) {
      const std::string ls = std::to_string(l);
      const auto* ln1 = qsrc->find_any(
          {"model.layers." + ls + ".input_layernorm.weight",
           "language_model.model.layers." + ls + ".input_layernorm.weight",
           "blk." + ls + ".attn_norm.weight"});
      if (ln1 == nullptr) break;
      ++num_layers;

      const auto* qw = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.q_proj.weight",
           "language_model.model.layers." + ls + ".self_attn.q_proj.weight",
           "blk." + ls + ".attn_q.weight"});
      const auto* kw = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.k_proj.weight",
           "language_model.model.layers." + ls + ".self_attn.k_proj.weight",
           "blk." + ls + ".attn_k.weight"});
      const auto* vw = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.v_proj.weight",
           "language_model.model.layers." + ls + ".self_attn.v_proj.weight",
           "blk." + ls + ".attn_v.weight"});
      const auto* ow = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.o_proj.weight",
           "language_model.model.layers." + ls + ".self_attn.o_proj.weight",
           "blk." + ls + ".attn_output.weight"});
      const auto* qnw = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.q_norm.weight",
           "language_model.model.layers." + ls + ".self_attn.q_norm.weight",
           "blk." + ls + ".attn_q_norm.weight"});
      const auto* knw = qsrc->find_any(
          {"model.layers." + ls + ".self_attn.k_norm.weight",
           "language_model.model.layers." + ls + ".self_attn.k_norm.weight",
           "blk." + ls + ".attn_k_norm.weight"});
      const auto* ln2 = qsrc->find_any(
          {"model.layers." + ls + ".post_attention_layernorm.weight",
           "language_model.model.layers." + ls + ".post_attention_layernorm.weight",
           "blk." + ls + ".ffn_norm.weight"});
      const auto* gw = qsrc->find_any(
          {"model.layers." + ls + ".mlp.gate_proj.weight",
           "language_model.model.layers." + ls + ".mlp.gate_proj.weight",
           "blk." + ls + ".ffn_gate.weight"});
      const auto* uw = qsrc->find_any(
          {"model.layers." + ls + ".mlp.up_proj.weight",
           "language_model.model.layers." + ls + ".mlp.up_proj.weight",
           "blk." + ls + ".ffn_up.weight"});
      const auto* dw = qsrc->find_any(
          {"model.layers." + ls + ".mlp.down_proj.weight",
           "language_model.model.layers." + ls + ".mlp.down_proj.weight",
           "blk." + ls + ".ffn_down.weight"});

      if (qw && !qw->shape.empty()) q_dim = static_cast<int>(qw->shape[0]);
      if (kw && !kw->shape.empty()) kv_dim = static_cast<int>(kw->shape[0]);
      if (gw && !gw->shape.empty()) ffn_dim = static_cast<int>(gw->shape[0]);
      if (qnw && !qnw->shape.empty()) head_dim = static_cast<int>(qnw->shape[0]);

      std::vector<cuda::StreamTensorDesc> descs = {
          MakeRawDesc("ln1", ln1), MakeRawDesc("qw", qw), MakeRawDesc("kw", kw),
          MakeRawDesc("vw", vw),   MakeRawDesc("ow", ow), MakeRawDesc("ln2", ln2),
          MakeRawDesc("gw", gw),   MakeRawDesc("uw", uw), MakeRawDesc("dw", dw)};
      if (qnw) descs.push_back(MakeRawDesc("qnw", qnw));
      if (knw) descs.push_back(MakeRawDesc("knw", knw));
      streamer.add_block("qwen3_vl_" + ls, descs);
    }

    streamer.prepare(96ULL * 1024ULL * 1024ULL);
    streamer.prime_first_prefetch();

    const int num_q_heads = std::max(1, q_dim / head_dim);
    const int num_kv_heads = std::max(1, kv_dim / head_dim);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const float rope_theta = 5000000.0f;

    __half* d_x = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * D, 256);
    void* h_x_pin = pinned_.alloc(h_x_init.size() * sizeof(uint16_t), 64, true);
    std::memcpy(h_x_pin, h_x_init.data(), h_x_init.size() * sizeof(uint16_t));
    BD_CUDA_CHECK(cudaMemcpyAsync(d_x, h_x_pin, h_x_init.size() * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
    __half* d_norm = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * D, 256);
    __half* d_q = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * q_dim, 256);
    __half* d_k = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * kv_dim, 256);
    __half* d_v = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * kv_dim, 256);
    __half* d_attn = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * q_dim, 256);
    __half* d_gate = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * ffn_dim, 256);
    __half* d_up = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * ffn_dim, 256);
    __half* d_act = vram_.alloc_typed<__half>(static_cast<size_t>(seq_len) * ffn_dim, 256);
    float* d_ln_w = vram_.alloc_typed<float>(static_cast<size_t>(D), 256);
    float* d_qn_w = vram_.alloc_typed<float>(static_cast<size_t>(head_dim), 256);
    float* d_kn_w = vram_.alloc_typed<float>(static_cast<size_t>(head_dim), 256);

    const size_t trimmed_elems = static_cast<size_t>(out_seq_trimmed) * D;
    out_12_l_d_fp16.resize(12ULL * trimmed_elems);

    int tap_cursor = 0;
    for (int l = 0; l < num_layers; ++l) {
      // Krea-2 captures hidden_states[k] BEFORE block k executes (`intermediate_output`).
      if (tap_cursor < 12 && l == kKrea2TapLayers[tap_cursor]) {
        const size_t src_off = static_cast<size_t>(template_end) * D;
        BD_CUDA_CHECK(cudaMemcpyAsync(out_12_l_d_fp16.data() + tap_cursor * trimmed_elems,
                                      d_x + src_off, trimmed_elems * sizeof(uint16_t),
                                      cudaMemcpyDeviceToHost, ctx_.stream_compute()));
        ++tap_cursor;
      }

      auto view = streamer.acquire_block(static_cast<size_t>(l));
      cuda::launch_dequantize_to_fp32(view.ptr("ln1"), view.desc("ln1")->dtype, d_ln_w, D,
                                      ctx_.stream_compute());
      cuda::launch_rmsnorm_f16(d_x, d_ln_w, d_norm, seq_len, D, 1e-6f, ctx_.stream_compute());

      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("qw"), view.desc("qw")->dtype, nullptr,
                                        formats::WeightDType::F32, d_q, seq_len, q_dim, D,
                                        ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("kw"), view.desc("kw")->dtype, nullptr,
                                        formats::WeightDType::F32, d_k, seq_len, kv_dim, D,
                                        ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("vw"), view.desc("vw")->dtype, nullptr,
                                        formats::WeightDType::F32, d_v, seq_len, kv_dim, D,
                                        ctx_.stream_compute());

      if (view.has("qnw")) {
        cuda::launch_dequantize_to_fp32(view.ptr("qnw"), view.desc("qnw")->dtype, d_qn_w, head_dim,
                                        ctx_.stream_compute());
        cuda::launch_qk_rmsnorm_f16(d_q, d_qn_w, seq_len * num_q_heads, head_dim, 1e-6f,
                                    ctx_.stream_compute());
      }
      if (view.has("knw")) {
        cuda::launch_dequantize_to_fp32(view.ptr("knw"), view.desc("knw")->dtype, d_kn_w, head_dim,
                                        ctx_.stream_compute());
        cuda::launch_qk_rmsnorm_f16(d_k, d_kn_w, seq_len * num_kv_heads, head_dim, 1e-6f,
                                    ctx_.stream_compute());
      }

      // Text tokens have identical 3D M-RoPE positions (pos, pos, pos), identical to 1D RoPE.
      cuda::launch_rope_1d_inplace_f16(d_q, 1, seq_len, num_q_heads, head_dim, 0, rope_theta,
                                       ctx_.stream_compute());
      cuda::launch_rope_1d_inplace_f16(d_k, 1, seq_len, num_kv_heads, head_dim, 0, rope_theta,
                                       ctx_.stream_compute());

      cuda::launch_flash_attention_f16(d_q, d_k, d_v, d_attn, 1, seq_len, seq_len, num_q_heads,
                                       num_kv_heads, head_dim, attn_scale, /*is_causal=*/true,
                                       /*head_major=*/false, ctx_.stream_compute());

      cuda::launch_fused_quant_gemm_f16(d_attn, view.ptr("ow"), view.desc("ow")->dtype, nullptr,
                                        formats::WeightDType::F32, d_x, seq_len, D, q_dim,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, true);

      cuda::launch_dequantize_to_fp32(view.ptr("ln2"), view.desc("ln2")->dtype, d_ln_w, D,
                                      ctx_.stream_compute());
      cuda::launch_rmsnorm_f16(d_x, d_ln_w, d_norm, seq_len, D, 1e-6f, ctx_.stream_compute());

      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("gw"), view.desc("gw")->dtype, nullptr,
                                        formats::WeightDType::F32, d_gate, seq_len, ffn_dim, D,
                                        ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("uw"), view.desc("uw")->dtype, nullptr,
                                        formats::WeightDType::F32, d_up, seq_len, ffn_dim, D,
                                        ctx_.stream_compute());
      cuda::launch_swiglu_f16(d_gate, d_up, d_act, static_cast<int64_t>(seq_len) * ffn_dim,
                              ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_act, view.ptr("dw"), view.desc("dw")->dtype, nullptr,
                                        formats::WeightDType::F32, d_x, seq_len, D, ffn_dim,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, true);

      streamer.release_block(static_cast<size_t>(l));
      if (tap_cursor >= 12) break;  // After tapping layer 35, remaining blocks aren't needed!
    }

    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
  };

  CachedConditioning out;
  int seq_trimmed = 1, dim = 2560;
  encode_qwen3_12taps(req.prompt, out.cond_context_fp16, seq_trimmed, dim);
  out.seq_len = seq_trimmed;
  out.context_dim = dim;
  if (req.cfg_scale > 1.001f) {
    int neg_seq = 1, neg_dim = dim;
    encode_qwen3_12taps(req.negative_prompt, out.uncond_context_fp16, neg_seq, neg_dim);
    out.pooled_dim = neg_seq;
  }
  ext_qwen.close_all();
  return out;
}

void Krea2Pipeline::run_stage2_denoise(formats::ModelTensorStore& store,
                                       const formats::ModelTensorStore* /*lora_store*/,
                                       const GenerationRequest& req, const CachedConditioning& cond,
                                       std::vector<float>& host_latents_out, int& lat_c,
                                       int& lat_h, int& lat_w, int& teacache_skips_out,
                                       uint64_t& pcie_bytes_out, ProgressCallback progress_cb) {
  auto& lm = core::LifecycleManager::instance();
  pcie_bytes_out = 0;

  // Load primary + extra LoRA / LoKr adapters cleanly up front (covers both txtfusion & blocks)
  RuntimeAdapterManager adapters;
  adapters.add_adapters_from_request(req);
  size_t total_txtfusion_matched = 0;

  const int txt_dim = cond.context_dim > 0 ? cond.context_dim : 2560;
  const int features = 6144;
  const int dit_heads = 48;
  const int dit_kv_heads = 12;
  const int head_dim = 128;
  const int mlp_hidden = 16384;
  const int txt_heads = 20;
  const int txt_mlp_hidden = 6912;
  const int num_blocks = 28;
  const float rope_theta = 1000.0f;

  // --------------------------------------------------------------------------
  // Sub-stage 2A: Run TxtFusion (2 layerwise + projector + 2 refiner) + TxtMLP
  // once per prompt, save [L, 6144] FP16 in host RAM, then wipe Stage 2A VRAM!
  // --------------------------------------------------------------------------
  auto run_txtfusion_prompt = [&](const std::vector<uint16_t>& tap_12_l_d, int L,
                                  std::vector<uint16_t>& out_txt_6144_fp16) {
    vram_.reset_stage();
    pinned_.reset();

    // Transpose host [12, L, 2560] -> [L, 12, 2560] so batch = L, seq = 12
    std::vector<uint16_t> h_l_12_d(static_cast<size_t>(L) * 12 * txt_dim);
    const size_t ld_stride = static_cast<size_t>(L) * txt_dim;
    for (int l = 0; l < L; ++l) {
      for (int n = 0; n < 12; ++n) {
        const uint16_t* src = tap_12_l_d.data() + static_cast<size_t>(n) * ld_stride +
                              static_cast<size_t>(l) * txt_dim;
        uint16_t* dst =
            h_l_12_d.data() + (static_cast<size_t>(l) * 12 + n) * txt_dim;
        std::memcpy(dst, src, static_cast<size_t>(txt_dim) * sizeof(uint16_t));
      }
    }

    auto upload_desc_to_vram = [&](const cuda::StreamTensorDesc& d, float** scale_plus1 = nullptr) -> const void* {
      void* h = pinned_.alloc(d.byte_size, 64, true);
      if (d.dtype == formats::WeightDType::NVFP4 && d.nvfp4_scale_src != nullptr) {
        const size_t qb = static_cast<size_t>(d.nvfp4_out_rows) * (d.nvfp4_in_cols >> 1);
        std::memcpy(h, d.mmap_src, qb);
        cuda::UnswizzleNvfp4BlockScalesCpu(static_cast<const uint8_t*>(d.nvfp4_scale_src),
                                           static_cast<uint8_t*>(h) + qb, d.nvfp4_out_rows,
                                           d.nvfp4_in_cols >> 4);
      } else {
        std::memcpy(h, d.mmap_src, d.byte_size);
      }
      void* d_mem = vram_.alloc(d.byte_size, 256);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_mem, h, d.byte_size, cudaMemcpyHostToDevice,
                                    ctx_.stream_compute()));
      if (scale_plus1 != nullptr) {
        int nel = 1;
        for (int64_t s : d.shape) nel *= static_cast<int>(s);
        *scale_plus1 = vram_.alloc_typed<float>(static_cast<size_t>(nel), 256);
        DequantToFp32MaybePlusOne(d_mem, d.dtype, *scale_plus1, nel, true, ctx_.stream_compute());
      }
      return d_mem;
    };

    const int max_rows = std::max(L * 12, L);
    __half* d_x = vram_.alloc_typed<__half>(static_cast<size_t>(L) * 12 * txt_dim, 256);
    void* h_in = pinned_.alloc(h_l_12_d.size() * sizeof(uint16_t), 64, true);
    std::memcpy(h_in, h_l_12_d.data(), h_l_12_d.size() * sizeof(uint16_t));
    BD_CUDA_CHECK(cudaMemcpyAsync(d_x, h_in, h_l_12_d.size() * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));

    __half* d_norm = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_dim, 256);
    __half* d_q = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_dim, 256);
    __half* d_k = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_dim, 256);
    __half* d_v = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_dim, 256);
    __half* d_g = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_dim, 256);
    __half* d_attn = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_dim, 256);
    __half* d_mg = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_mlp_hidden, 256);
    __half* d_mu = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_mlp_hidden, 256);
    __half* d_ma = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_mlp_hidden, 256);

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    size_t txtfusion_matched = 0;
    auto run_txtfusion_blk = [&](const std::string& prefix, int B_cur, int S_cur) {
      const size_t blk_mark = vram_.mark();
      const int rows = B_cur * S_cur;
      float* d_pre_w = UploadZeroCenteredNormWeight(
          vram_, pinned_, ctx_, FindKreaTensor(store, prefix + ".prenorm.scale"), txt_dim);
      float* d_post_w = UploadZeroCenteredNormWeight(
          vram_, pinned_, ctx_, FindKreaTensor(store, prefix + ".postnorm.scale"), txt_dim);
      float* d_qn_w = UploadZeroCenteredNormWeight(
          vram_, pinned_, ctx_, FindKreaTensor(store, prefix + ".attn.qknorm.qnorm.scale"),
          head_dim);
      float* d_kn_w = UploadZeroCenteredNormWeight(
          vram_, pinned_, ctx_, FindKreaTensor(store, prefix + ".attn.qknorm.knorm.scale"),
          head_dim);

      auto wq = MakeKreaLinearDesc("wq", store, prefix + ".attn.wq");
      auto wk = MakeKreaLinearDesc("wk", store, prefix + ".attn.wk");
      auto wv = MakeKreaLinearDesc("wv", store, prefix + ".attn.wv");
      auto wg = MakeKreaLinearDesc("wg", store, prefix + ".attn.gate");
      auto wo = MakeKreaLinearDesc("wo", store, prefix + ".attn.wo");
      auto mg = MakeKreaLinearDesc("mg", store, prefix + ".mlp.gate");
      auto mu = MakeKreaLinearDesc("mu", store, prefix + ".mlp.up");
      auto md = MakeKreaLinearDesc("md", store, prefix + ".mlp.down");

      const void* d_wq = upload_desc_to_vram(wq);
      const void* d_wk = upload_desc_to_vram(wk);
      const void* d_wv = upload_desc_to_vram(wv);
      const void* d_wg = upload_desc_to_vram(wg);
      const void* d_wo = upload_desc_to_vram(wo);
      const void* d_mg_w = upload_desc_to_vram(mg);
      const void* d_mu_w = upload_desc_to_vram(mu);
      const void* d_md_w = upload_desc_to_vram(md);

      __half* d_tf_tmp = adapters.empty() ? nullptr : vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * 256, 256);
      __half* d_tf_lokr = adapters.empty() ? nullptr : vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * txt_mlp_hidden, 256);
      float* d_tf_w1 = adapters.empty() ? nullptr : vram_.alloc_typed<float>(256, 256);

      auto apply_tf_adapters = [&](const std::string& tgt, const __half* d_in, __half* d_out,
                                   int N_out, int K_in) {
        if (adapters.empty()) return;
        const std::string base = "diffusion_model." + prefix + "." + tgt;
        const std::string base2 = prefix + "." + tgt;
        for (const auto& ad : adapters.files()) {
          const auto* la = ad.store->find_any({base + ".lora_A.weight", base + ".lora_down.weight",
                                               base2 + ".lora_A.weight", base2 + ".lora_down.weight"});
          const auto* lb = ad.store->find_any({base + ".lora_B.weight", base + ".lora_up.weight",
                                               base2 + ".lora_B.weight", base2 + ".lora_up.weight"});
          if (la && lb && la->shape.size() == 2 && lb->shape.size() == 2) {
            ++txtfusion_matched;
            const int rank = static_cast<int>(la->shape[0]);
            if (rank > 256) d_tf_tmp = vram_.alloc_typed<__half>(static_cast<size_t>(max_rows) * rank, 256);
            float alpha = static_cast<float>(rank);
            if (const auto* al = ad.store->find_any({base + ".alpha", base2 + ".alpha"})) {
              alpha = ReadTensorScalarF32(al);
            }
            const float sc = (rank > 0 ? alpha / static_cast<float>(rank) : 1.0f) * ad.strength;
            const void* d_la = upload_desc_to_vram(MakeRawDesc("la", la));
            const void* d_lb = upload_desc_to_vram(MakeRawDesc("lb", lb));
            cuda::launch_fused_quant_gemm_f16(d_in, d_la, la->dtype, nullptr,
                                              formats::WeightDType::F32, d_tf_tmp, rows, rank, K_in,
                                              ctx_.stream_compute());
            cuda::launch_fused_quant_gemm_f16(d_tf_tmp, d_lb, lb->dtype, nullptr,
                                              formats::WeightDType::F32, d_out, rows, N_out, rank,
                                              ctx_.stream_compute(), cuda::GemmActivation::NONE,
                                              true, sc);
            continue;
          }
          const auto* w1 = ad.store->find_any({base + ".lokr_w1", base2 + ".lokr_w1"});
          const auto* w2 = ad.store->find_any({base + ".lokr_w2", base2 + ".lokr_w2"});
          if (w1 && w2 && w1->shape.size() == 2 && w2->shape.size() == 2) {
            const int p = static_cast<int>(w1->shape[0]);
            const int q = static_cast<int>(w1->shape[1]);
            const int r = static_cast<int>(w2->shape[0]);
            const int s = static_cast<int>(w2->shape[1]);
            if (p * r != N_out || q * s != K_in) continue;
            ++txtfusion_matched;
            std::vector<float> hw1(static_cast<size_t>(p) * q);
            cuda::DequantizeRowCpu(w1->data, w1->dtype, hw1.data(), p * q);
            UploadPinnedBytesAsync(pinned_, d_tf_w1, hw1.data(), hw1.size() * sizeof(float),
                                   ctx_.stream_compute());
            cuda::launch_lokr_left_contract_f16(d_in, d_tf_w1, d_tf_lokr, rows, p, q, s,
                                                ctx_.stream_compute());
            const void* d_w2 = upload_desc_to_vram(MakeRawDesc("w2", w2));
            cuda::launch_fused_quant_gemm_f16(d_tf_lokr, d_w2, w2->dtype, nullptr,
                                              formats::WeightDType::F32, d_out, rows * p, r, s,
                                              ctx_.stream_compute(), cuda::GemmActivation::NONE,
                                              true, ad.strength);
          }
        }
      };

      cuda::launch_rmsnorm_f16(d_x, d_pre_w, d_norm, rows, txt_dim, 1e-5f, ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_norm, d_wq, wq.dtype, nullptr, formats::WeightDType::F32,
                                        d_q, rows, txt_dim, txt_dim, ctx_.stream_compute(),
                                        cuda::GemmActivation::NONE, false, wq.weight_scale);
      apply_tf_adapters("attn.wq", d_norm, d_q, txt_dim, txt_dim);
      cuda::launch_fused_quant_gemm_f16(d_norm, d_wk, wk.dtype, nullptr, formats::WeightDType::F32,
                                        d_k, rows, txt_dim, txt_dim, ctx_.stream_compute(),
                                        cuda::GemmActivation::NONE, false, wk.weight_scale);
      apply_tf_adapters("attn.wk", d_norm, d_k, txt_dim, txt_dim);
      cuda::launch_fused_quant_gemm_f16(d_norm, d_wv, wv.dtype, nullptr, formats::WeightDType::F32,
                                        d_v, rows, txt_dim, txt_dim, ctx_.stream_compute(),
                                        cuda::GemmActivation::NONE, false, wv.weight_scale);
      apply_tf_adapters("attn.wv", d_norm, d_v, txt_dim, txt_dim);
      cuda::launch_fused_quant_gemm_f16(d_norm, d_wg, wg.dtype, nullptr, formats::WeightDType::F32,
                                        d_g, rows, txt_dim, txt_dim, ctx_.stream_compute(),
                                        cuda::GemmActivation::NONE, false, wg.weight_scale);
      apply_tf_adapters("attn.gate", d_norm, d_g, txt_dim, txt_dim);
      cuda::launch_qk_rmsnorm_f16(d_q, d_qn_w, rows * txt_heads, head_dim, 1e-5f,
                                  ctx_.stream_compute());
      cuda::launch_qk_rmsnorm_f16(d_k, d_kn_w, rows * txt_heads, head_dim, 1e-5f,
                                  ctx_.stream_compute());
      cuda::launch_flash_attention_f16(d_q, d_k, d_v, d_attn, B_cur, S_cur, S_cur, txt_heads,
                                       txt_heads, head_dim, attn_scale, false, false,
                                       ctx_.stream_compute());
      cuda::launch_sigmoid_mul_f16(d_attn, d_g, d_attn, static_cast<int64_t>(rows) * txt_dim,
                                   ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_attn, d_wo, wo.dtype, nullptr, formats::WeightDType::F32,
                                        d_x, rows, txt_dim, txt_dim, ctx_.stream_compute(),
                                        cuda::GemmActivation::NONE, true, wo.weight_scale);
      apply_tf_adapters("attn.wo", d_attn, d_x, txt_dim, txt_dim);

      cuda::launch_rmsnorm_f16(d_x, d_post_w, d_norm, rows, txt_dim, 1e-5f, ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_norm, d_mg_w, mg.dtype, nullptr, formats::WeightDType::F32,
                                        d_mg, rows, txt_mlp_hidden, txt_dim, ctx_.stream_compute(),
                                        cuda::GemmActivation::NONE, false, mg.weight_scale);
      apply_tf_adapters("mlp.gate", d_norm, d_mg, txt_mlp_hidden, txt_dim);
      cuda::launch_fused_quant_gemm_f16(d_norm, d_mu_w, mu.dtype, nullptr, formats::WeightDType::F32,
                                        d_mu, rows, txt_mlp_hidden, txt_dim, ctx_.stream_compute(),
                                        cuda::GemmActivation::NONE, false, mu.weight_scale);
      apply_tf_adapters("mlp.up", d_norm, d_mu, txt_mlp_hidden, txt_dim);
      cuda::launch_swiglu_f16(d_mg, d_mu, d_ma, static_cast<int64_t>(rows) * txt_mlp_hidden,
                              ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_ma, d_md_w, md.dtype, nullptr, formats::WeightDType::F32,
                                        d_x, rows, txt_dim, txt_mlp_hidden, ctx_.stream_compute(),
                                        cuda::GemmActivation::NONE, true, md.weight_scale);
      apply_tf_adapters("mlp.down", d_ma, d_x, txt_dim, txt_mlp_hidden);
      BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
      vram_.rollback(blk_mark);
    };

    run_txtfusion_blk("txtfusion.layerwise_blocks.0", L, 12);
    run_txtfusion_blk("txtfusion.layerwise_blocks.1", L, 12);

    // Project [L, 12, 2560] -> [L*2560, 12] @ projector[1, 12]^T -> [L, 2560]
    {
      const auto* proj_w = FindKreaTensor(store, "txtfusion.projector.weight");
      const void* d_proj_w = upload_desc_to_vram(MakeRawDesc("proj", proj_w));
      __half* d_ldn = vram_.alloc_typed<__half>(static_cast<size_t>(L) * txt_dim * 12, 256);
      const int64_t total = static_cast<int64_t>(L) * 12 * txt_dim;
      RearrangeLndToLdnF16Kernel<<<static_cast<int>((total + 255) / 256), 256, 0,
                                   ctx_.stream_compute()>>>(d_x, d_ldn, L, 12, txt_dim);
      BD_CUDA_CHECK(cudaGetLastError());
      cuda::launch_fused_quant_gemm_f16(d_ldn, d_proj_w, proj_w->dtype, nullptr,
                                        formats::WeightDType::F32, d_x, L * txt_dim, 1, 12,
                                        ctx_.stream_compute());
    }

    run_txtfusion_blk("txtfusion.refiner_blocks.0", 1, L);
    run_txtfusion_blk("txtfusion.refiner_blocks.1", 1, L);

    // txtmlp: RMSNorm(2560, 1+scale) -> Linear(2560->6144) -> GELU(tanh) -> Linear(6144->6144)
    float* d_tm0_w = UploadZeroCenteredNormWeight(vram_, pinned_, ctx_,
                                                  FindKreaTensor(store, "txtmlp.0.scale"), txt_dim);
    const auto* tm1_w = FindKreaTensor(store, "txtmlp.1.weight");
    const auto* tm1_b = FindKreaTensor(store, "txtmlp.1.bias");
    const auto* tm3_w = FindKreaTensor(store, "txtmlp.3.weight");
    const auto* tm3_b = FindKreaTensor(store, "txtmlp.3.bias");
    const void* d_tm1_w = upload_desc_to_vram(MakeRawDesc("tm1w", tm1_w));
    const void* d_tm1_b = upload_desc_to_vram(MakeRawDesc("tm1b", tm1_b));
    const void* d_tm3_w = upload_desc_to_vram(MakeRawDesc("tm3w", tm3_w));
    const void* d_tm3_b = upload_desc_to_vram(MakeRawDesc("tm3b", tm3_b));

    __half* d_tm_mid = vram_.alloc_typed<__half>(static_cast<size_t>(L) * features, 256);
    __half* d_tm_out = vram_.alloc_typed<__half>(static_cast<size_t>(L) * features, 256);
    cuda::launch_rmsnorm_f16(d_x, d_tm0_w, d_norm, L, txt_dim, 1e-5f, ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f16(d_norm, d_tm1_w, tm1_w->dtype, d_tm1_b, tm1_b->dtype,
                                      d_tm_mid, L, features, txt_dim, ctx_.stream_compute(),
                                      cuda::GemmActivation::GELU_TANH);
    cuda::launch_fused_quant_gemm_f16(d_tm_mid, d_tm3_w, tm3_w->dtype, d_tm3_b, tm3_b->dtype,
                                      d_tm_out, L, features, features, ctx_.stream_compute());

    out_txt_6144_fp16.resize(static_cast<size_t>(L) * features);
    BD_CUDA_CHECK(cudaMemcpyAsync(out_txt_6144_fp16.data(), d_tm_out,
                                  out_txt_6144_fp16.size() * sizeof(uint16_t),
                                  cudaMemcpyDeviceToHost, ctx_.stream_compute()));
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
    vram_.reset_stage();
    pinned_.reset();
    if (!adapters.empty() && txtfusion_matched > 0) {
      total_txtfusion_matched = std::max(total_txtfusion_matched, txtfusion_matched);
      std::cout << "[betterdiff] Krea-2 TxtFusion adapted layers: " << txtfusion_matched << "\n";
    }
  };

  const int pos_txtlen = std::max(1, cond.seq_len);
  std::vector<uint16_t> pos_txt_6144;
  run_txtfusion_prompt(cond.cond_context_fp16, pos_txtlen, pos_txt_6144);

  const bool use_cfg = (req.cfg_scale > 1.001f && !cond.uncond_context_fp16.empty());
  const int neg_txtlen = use_cfg ? std::max(1, cond.pooled_dim) : 0;
  std::vector<uint16_t> neg_txt_6144;
  if (use_cfg) {
    run_txtfusion_prompt(cond.uncond_context_fp16, neg_txtlen, neg_txt_6144);
  }

  // --------------------------------------------------------------------------
  // Sub-stage 2B: Main 28-block SingleStreamDiT (PingPongStreamer + Runtime LoRA/LoKr)
  // --------------------------------------------------------------------------
  vram_.reset_stage();
  pinned_.reset();

  // Spatial dimensions & padding to patch=2 (Wan 2.1 16-ch latent space, f8)
  lat_c = 16;
  lat_h = std::max(8, req.height / 8);
  lat_w = std::max(8, req.width / 8);
  const int h_p = (lat_h + 1) / 2;
  const int w_p = (lat_w + 1) / 2;
  const int img_tokens = h_p * w_p;
  const int max_txtlen = std::max(pos_txtlen, neg_txtlen);
  const int S_max = max_txtlen + img_tokens;

  // Upload tiny non-block weights (`first`, `tmlp`, `tproj`, `last`) permanently into Stage 2 VRAM.
  auto upload_small_tensor = [&](const formats::TensorInfo* ti, const void*& d_ptr_out,
                                 formats::WeightDType& dtype_out) {
    void* h = pinned_.alloc(ti->byte_size, 64, true);
    std::memcpy(h, ti->data, ti->byte_size);
    void* d = vram_.alloc(ti->byte_size, 256);
    BD_CUDA_CHECK(cudaMemcpyAsync(d, h, ti->byte_size, cudaMemcpyHostToDevice,
                                  ctx_.stream_compute()));
    d_ptr_out = d;
    dtype_out = ti->dtype;
  };

  const void *d_first_w = nullptr, *d_first_b = nullptr;
  const void *d_tmlp0_w = nullptr, *d_tmlp0_b = nullptr, *d_tmlp2_w = nullptr, *d_tmlp2_b = nullptr;
  const void *d_tproj_w = nullptr, *d_tproj_b = nullptr;
  const void *d_last_w = nullptr, *d_last_b = nullptr, *d_last_mod = nullptr;
  formats::WeightDType dt_fw{}, dt_fb{}, dt_t0w{}, dt_t0b{}, dt_t2w{}, dt_t2b{};
  formats::WeightDType dt_tpw{}, dt_tpb{}, dt_lw{}, dt_lb{}, dt_lmod{};

  upload_small_tensor(FindKreaTensor(store, "first.weight"), d_first_w, dt_fw);
  upload_small_tensor(FindKreaTensor(store, "first.bias"), d_first_b, dt_fb);
  upload_small_tensor(FindKreaTensor(store, "tmlp.0.weight"), d_tmlp0_w, dt_t0w);
  upload_small_tensor(FindKreaTensor(store, "tmlp.0.bias"), d_tmlp0_b, dt_t0b);
  upload_small_tensor(FindKreaTensor(store, "tmlp.2.weight"), d_tmlp2_w, dt_t2w);
  upload_small_tensor(FindKreaTensor(store, "tmlp.2.bias"), d_tmlp2_b, dt_t2b);
  upload_small_tensor(FindKreaTensor(store, "tproj.1.weight"), d_tproj_w, dt_tpw);
  upload_small_tensor(FindKreaTensor(store, "tproj.1.bias"), d_tproj_b, dt_tpb);
  upload_small_tensor(FindKreaTensor(store, "last.linear.weight"), d_last_w, dt_lw);
  upload_small_tensor(FindKreaTensor(store, "last.linear.bias"), d_last_b, dt_lb);
  upload_small_tensor(FindKreaTensor(store, "last.modulation.lin"), d_last_mod, dt_lmod);
  float* d_last_norm_w = UploadZeroCenteredNormWeight(
      vram_, pinned_, ctx_, FindKreaTensor(store, "last.norm.scale"), features);

  // Per-block adapter attachment map (using unified RuntimeAdapterManager + VRAM-resident w1)
  const std::vector<std::string> kAdapterTargets = {"attn.wq", "attn.wk", "attn.wv", "attn.gate",
                                                    "attn.wo", "mlp.gate", "mlp.up", "mlp.down"};
  std::vector<std::unordered_map<std::string, std::vector<RuntimeAdapterManager::AdapterOp>>>
      blk_adapters(num_blocks);

  // Register all 28 SingleStreamBlocks + any matching LoRA/LoKr weights into PingPongStreamer
  cuda::PingPongStreamer streamer(ctx_, vram_, pinned_);
  for (int i = 0; i < num_blocks; ++i) {
    const std::string p = "blocks." + std::to_string(i);
    std::vector<cuda::StreamTensorDesc> descs;
    descs.reserve(24);
    descs.push_back(MakeRawDesc("mod", FindKreaTensor(store, p + ".mod.lin")));
    descs.push_back(MakeRawDesc("prenorm", FindKreaTensor(store, p + ".prenorm.scale")));
    descs.push_back(MakeRawDesc("postnorm", FindKreaTensor(store, p + ".postnorm.scale")));
    descs.push_back(MakeRawDesc("qnorm", FindKreaTensor(store, p + ".attn.qknorm.qnorm.scale")));
    descs.push_back(MakeRawDesc("knorm", FindKreaTensor(store, p + ".attn.qknorm.knorm.scale")));
    descs.push_back(MakeKreaLinearDesc("wq", store, p + ".attn.wq"));
    descs.push_back(MakeKreaLinearDesc("wk", store, p + ".attn.wk"));
    descs.push_back(MakeKreaLinearDesc("wv", store, p + ".attn.wv"));
    descs.push_back(MakeKreaLinearDesc("wg", store, p + ".attn.gate"));
    descs.push_back(MakeKreaLinearDesc("wo", store, p + ".attn.wo"));
    descs.push_back(MakeKreaLinearDesc("mg", store, p + ".mlp.gate"));
    descs.push_back(MakeKreaLinearDesc("mu", store, p + ".mlp.up"));
    descs.push_back(MakeKreaLinearDesc("md", store, p + ".mlp.down"));

    adapters.register_for_block(p, kAdapterTargets, {}, descs, blk_adapters[i], i, true);
    streamer.add_block(p, descs);
  }
  adapters.finalize_vram(vram_, pinned_, ctx_.stream_compute());
  set_adapted_layers_count(total_txtfusion_matched + adapters.matched_count());
  if (!adapters.empty()) {
    std::cout << "[betterdiff] Krea-2 DiT adapted layers across 28 blocks: "
              << adapters.matched_count() << " (" << adapters.file_count() << " adapter file(s))\n";
  }

  // Reserve generous workspace for [S_max, 6144], [S_max, 16384], [S_max, 6144] attention, + TeaCache.
  const size_t act_reserve =
      static_cast<size_t>(S_max) * (6144ULL * 14ULL + mlp_hidden * 6ULL) + 96ULL * 1024ULL * 1024ULL;
  streamer.prepare(act_reserve, req.force_ping_pong, cuda::QuantMode::FP16);

  // Allocate reusable denoising workspace inside VramArena
  __half* d_txt_pos = vram_.alloc_typed<__half>(static_cast<size_t>(pos_txtlen) * features, 256);
  {
    void* h = pinned_.alloc(pos_txt_6144.size() * sizeof(uint16_t), 64, true);
    std::memcpy(h, pos_txt_6144.data(), pos_txt_6144.size() * sizeof(uint16_t));
    BD_CUDA_CHECK(cudaMemcpyAsync(d_txt_pos, h, pos_txt_6144.size() * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
  }
  __half* d_txt_neg = nullptr;
  if (use_cfg) {
    d_txt_neg = vram_.alloc_typed<__half>(static_cast<size_t>(neg_txtlen) * features, 256);
    void* h = pinned_.alloc(neg_txt_6144.size() * sizeof(uint16_t), 64, true);
    std::memcpy(h, neg_txt_6144.data(), neg_txt_6144.size() * sizeof(uint16_t));
    BD_CUDA_CHECK(cudaMemcpyAsync(d_txt_neg, h, neg_txt_6144.size() * sizeof(uint16_t),
                                  cudaMemcpyHostToDevice, ctx_.stream_compute()));
  }

  const size_t lat_numel = static_cast<size_t>(lat_c) * lat_h * lat_w;
  float* d_lat = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_vpred = vram_.alloc_typed<float>(lat_numel, 256);
  float* d_vuncond = use_cfg ? vram_.alloc_typed<float>(lat_numel, 256) : nullptr;
  __half* d_patches = vram_.alloc_typed<__half>(static_cast<size_t>(img_tokens) * 64, 256);
  __half* d_combined = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * features, 256);
  __half* d_norm = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * features, 256);
  __half* d_q = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * features, 256);
  __half* d_k = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * 1536, 256);
  __half* d_v = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * 1536, 256);
  __half* d_gate = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * features, 256);
  __half* d_attn = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * features, 256);
  __half* d_proj = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * features, 256);
  __half* d_mg = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * mlp_hidden, 256);
  __half* d_mu = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * mlp_hidden, 256);
  __half* d_ma = vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * mlp_hidden, 256);
  __half* d_ad_tmp =
      adapters.empty() ? nullptr
                       : vram_.alloc_typed<__half>(static_cast<size_t>(S_max) * adapters.max_rank(), 256);

  float* d_sigma_in = vram_.alloc_typed<float>(1, 256);
  float* d_temb_f32 = vram_.alloc_typed<float>(256, 256);
  __half* d_temb_f16 = vram_.alloc_typed<__half>(256, 256);
  __half* d_t_f16 = vram_.alloc_typed<__half>(features, 256);
  __half* d_t_gelu = vram_.alloc_typed<__half>(features, 256);
  __half* d_tvec_f16 = vram_.alloc_typed<__half>(features * 6, 256);
  float* d_t_f32 = vram_.alloc_typed<float>(features, 256);
  float* d_tvec_f32 = vram_.alloc_typed<float>(features * 6, 256);
  float* d_mod_f32 = vram_.alloc_typed<float>(features * 6, 256);
  float* d_last_mod_f32 = vram_.alloc_typed<float>(features * 2, 256);

  float* d_pre_w = vram_.alloc_typed<float>(features, 256);
  float* d_post_w = vram_.alloc_typed<float>(features, 256);
  float* d_qn_w = vram_.alloc_typed<float>(head_dim, 256);
  float* d_kn_w = vram_.alloc_typed<float>(head_dim, 256);

  int32_t* d_pos_ids_pos = vram_.alloc_typed<int32_t>(static_cast<size_t>(pos_txtlen + img_tokens) * 3, 256);
  int32_t* d_pos_ids_neg = use_cfg ? vram_.alloc_typed<int32_t>(static_cast<size_t>(neg_txtlen + img_tokens) * 3, 256) : nullptr;
  auto upload_pos_ids = [&](int tlen, int32_t* dst) {
    std::vector<int32_t> pos(static_cast<size_t>(tlen + img_tokens) * 3, 0);
    for (int py = 0; py < h_p; ++py) {
      for (int px = 0; px < w_p; ++px) {
        const size_t idx = (static_cast<size_t>(tlen) + py * w_p + px) * 3;
        pos[idx + 0] = 0;
        pos[idx + 1] = py;
        pos[idx + 2] = px;
      }
    }
    UploadPinnedBytesAsync(pinned_, dst, pos.data(), pos.size() * sizeof(int32_t),
                           ctx_.stream_compute());
  };
  upload_pos_ids(pos_txtlen, d_pos_ids_pos);
  if (use_cfg) upload_pos_ids(neg_txtlen, d_pos_ids_neg);

  // Exact ModelSamplingFlux (shift = 1.15f) sigma schedule from u = 1.0 down to 0.0
  int steps = std::max(1, req.steps);
  const float flux_shift = 1.15f;
  const float exp_shift = std::exp(flux_shift);
  std::vector<float> sigmas(static_cast<size_t>(steps) + 1, 0.0f);
  for (int s = 0; s < steps; ++s) {
    const float u = 1.0f - static_cast<float>(s) / static_cast<float>(steps);
    sigmas[s] = (u <= 0.0f) ? 0.0f : (exp_shift / (exp_shift + (1.0f / u - 1.0f)));
  }
  sigmas[steps] = 0.0f;

  const int start_step = 0;
  const bool has_init_lat = (cond.init_latents_fp32.size() == lat_numel);
  if (has_init_lat) {
    const float eff_den = std::clamp(req.denoise_strength, 0.05f, 1.0f);
    steps = std::max(3, static_cast<int>(std::round(static_cast<float>(steps) * eff_den)));
    const float u_start = eff_den / (exp_shift - (exp_shift - 1.0f) * eff_den);
    sigmas.assign(static_cast<size_t>(steps) + 1, 0.0f);
    for (int s = 0; s < steps; ++s) {
      const float u = u_start * (1.0f - static_cast<float>(s) / static_cast<float>(steps));
      sigmas[s] = (u <= 0.0f) ? 0.0f : (exp_shift / (exp_shift + (1.0f / u - 1.0f)));
    }
    sigmas[steps] = 0.0f;
  }

  // Initialize latent noise on host (standard normal x_T) or FlowMatch img2img blend -> GPU
  {
    std::mt19937_64 rng(static_cast<uint64_t>(req.seed >= 0 ? req.seed : 42));
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_noise(lat_numel);
    for (float& v : h_noise) v = dist(rng);
    if (has_init_lat) {
      const float s_start = sigmas[start_step];
      const size_t lat_hw_rna = static_cast<size_t>(lat_h) * lat_w;
      const bool has_rna = (req.rna_noise_scale_map.size() == lat_hw_rna);
      for (size_t i = 0; i < lat_numel; ++i) {
        const float rs = has_rna ? req.rna_noise_scale_map[i % lat_hw_rna] : 1.0f;
        h_noise[i] = (1.0f - s_start) * cond.init_latents_fp32[i] + s_start * h_noise[i] * rs;
      }
    }
    UploadPinnedBytesAsync(pinned_, d_lat, h_noise.data(), lat_numel * sizeof(float),
                           ctx_.stream_compute());
  }

  auto apply_adapters = [&](int blk_idx, const cuda::ActiveBlockView& view, const std::string& tgt,
                            const __half* d_in, __half* d_out, __half* d_lokr_scratch, int rows,
                            int N_out, int K_in) {
    adapters.apply_streamed(view, blk_adapters[blk_idx], tgt, d_in, d_out, d_ad_tmp,
                            d_lokr_scratch, rows, N_out, K_in, ctx_.stream_compute());
  };

  auto compute_t_emb_f32 = [&](float sigma_val) {
    const float t_scaled = sigma_val * 1000.0f;
    UploadPinnedBytesAsync(pinned_, d_sigma_in, &t_scaled, sizeof(float), ctx_.stream_compute());
    cuda::launch_timestep_embedding_f32(d_sigma_in, d_temb_f32, 1, 256, 10000.0f,
                                        ctx_.stream_compute());
    cuda::launch_fp32_to_fp16(d_temb_f32, d_temb_f16, 256, ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f16(d_temb_f16, d_tmlp0_w, dt_t0w, d_tmlp0_b, dt_t0b, d_t_gelu, 1,
                                      features, 256, ctx_.stream_compute(),
                                      cuda::GemmActivation::GELU_TANH);
    cuda::launch_fused_quant_gemm_f16(d_t_gelu, d_tmlp2_w, dt_t2w, d_tmlp2_b, dt_t2b, d_t_f16, 1,
                                      features, features, ctx_.stream_compute());
    cuda::launch_fp16_to_fp32(d_t_f16, d_t_f32, features, ctx_.stream_compute());
  };

  auto run_dit_pass = [&](float sigma_val, const __half* d_txt_cur, int tlen, const int32_t* d_pos,
                          float* d_out_v) {
    const int S = tlen + img_tokens;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    // Patchify + first
    KreaPatchifyKernel<<<static_cast<int>((static_cast<int64_t>(img_tokens) * 64 + 255) / 256), 256,
                         0, ctx_.stream_compute()>>>(d_lat, d_patches, lat_c, lat_h, lat_w, h_p,
                                                     w_p);
    BD_CUDA_CHECK(cudaGetLastError());
    BD_CUDA_CHECK(cudaMemcpyAsync(d_combined, d_txt_cur,
                                  static_cast<size_t>(tlen) * features * sizeof(__half),
                                  cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
    cuda::launch_fused_quant_gemm_f16(d_patches, d_first_w, dt_fw, d_first_b, dt_fb,
                                      d_combined + static_cast<size_t>(tlen) * features, img_tokens,
                                      features, 64, ctx_.stream_compute());

    // Timestep embedding + tmlp + tproj
    compute_t_emb_f32(sigma_val);
    cuda::launch_gelu_f16(d_t_f16, d_t_gelu, features, false, ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f16(d_t_gelu, d_tproj_w, dt_tpw, d_tproj_b, dt_tpb, d_tvec_f16, 1,
                                      features * 6, features, ctx_.stream_compute());
    cuda::launch_fp16_to_fp32(d_tvec_f16, d_tvec_f32, features * 6, ctx_.stream_compute());

    streamer.prime_first_prefetch();
    for (int i = 0; i < num_blocks; ++i) {
      auto view = streamer.acquire_block(static_cast<size_t>(i));

      const auto* mod_d = view.desc("mod");
      AddModLinF32Kernel<<<(features * 6 + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
          d_tvec_f32, static_cast<const uint8_t*>(view.ptr("mod")), mod_d->dtype, d_mod_f32,
          features * 6);
      BD_CUDA_CHECK(cudaGetLastError());

      const float* prescale = d_mod_f32;
      const float* preshift = d_mod_f32 + features;
      const float* pregate = d_mod_f32 + features * 2;
      const float* postscale = d_mod_f32 + features * 3;
      const float* postshift = d_mod_f32 + features * 4;
      const float* postgate = d_mod_f32 + features * 5;

      DequantToFp32MaybePlusOne(view.ptr("prenorm"), view.desc("prenorm")->dtype, d_pre_w, features,
                                true, ctx_.stream_compute());
      cuda::launch_adaln_rmsnorm_f16(d_combined, d_pre_w, prescale, preshift, d_norm, 1, S,
                                     features, 1e-5f, ctx_.stream_compute());

      const auto* wqd = view.desc("wq");
      const auto* wkd = view.desc("wk");
      const auto* wvd = view.desc("wv");
      const auto* wgd = view.desc("wg");
      const auto* wod = view.desc("wo");

      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("wq"), wqd->dtype, nullptr,
                                        formats::WeightDType::F32, d_q, S, features, features,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
                                        wqd->weight_scale);
      apply_adapters(i, view, "attn.wq", d_norm, d_q, d_mg, S, features, features);

      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("wk"), wkd->dtype, nullptr,
                                        formats::WeightDType::F32, d_k, S, 1536, features,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
                                        wkd->weight_scale);
      apply_adapters(i, view, "attn.wk", d_norm, d_k, d_mg, S, 1536, features);

      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("wv"), wvd->dtype, nullptr,
                                        formats::WeightDType::F32, d_v, S, 1536, features,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
                                        wvd->weight_scale);
      apply_adapters(i, view, "attn.wv", d_norm, d_v, d_mg, S, 1536, features);

      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("wg"), wgd->dtype, nullptr,
                                        formats::WeightDType::F32, d_gate, S, features, features,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
                                        wgd->weight_scale);
      apply_adapters(i, view, "attn.gate", d_norm, d_gate, d_mg, S, features, features);

      DequantToFp32MaybePlusOne(view.ptr("qnorm"), view.desc("qnorm")->dtype, d_qn_w, head_dim,
                                true, ctx_.stream_compute());
      DequantToFp32MaybePlusOne(view.ptr("knorm"), view.desc("knorm")->dtype, d_kn_w, head_dim,
                                true, ctx_.stream_compute());
      cuda::launch_qk_rmsnorm_f16(d_q, d_qn_w, S * dit_heads, head_dim, 1e-5f,
                                  ctx_.stream_compute());
      cuda::launch_qk_rmsnorm_f16(d_k, d_kn_w, S * dit_kv_heads, head_dim, 1e-5f,
                                  ctx_.stream_compute());

      cuda::launch_rope_3d_inplace_f16(d_q, d_pos, 1, S, dit_heads, head_dim, 32, 48, 48,
                                       rope_theta, ctx_.stream_compute());
      cuda::launch_rope_3d_inplace_f16(d_k, d_pos, 1, S, dit_kv_heads, head_dim, 32, 48, 48,
                                       rope_theta, ctx_.stream_compute());

      cuda::launch_flash_attention_f16(d_q, d_k, d_v, d_attn, 1, S, S, dit_heads, dit_kv_heads,
                                       head_dim, attn_scale, false, false, ctx_.stream_compute());
      cuda::launch_sigmoid_mul_f16(d_attn, d_gate, d_attn, static_cast<int64_t>(S) * features,
                                   ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_attn, view.ptr("wo"), wod->dtype, nullptr,
                                        formats::WeightDType::F32, d_proj, S, features, features,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
                                        wod->weight_scale);
      apply_adapters(i, view, "attn.wo", d_attn, d_proj, d_mg, S, features, features);
      cuda::launch_adaln_gated_add_f16(d_combined, d_proj, pregate, d_combined, 1, S, features,
                                       ctx_.stream_compute());

      // SwiGLU MLP
      DequantToFp32MaybePlusOne(view.ptr("postnorm"), view.desc("postnorm")->dtype, d_post_w,
                                features, true, ctx_.stream_compute());
      cuda::launch_adaln_rmsnorm_f16(d_combined, d_post_w, postscale, postshift, d_norm, 1, S,
                                     features, 1e-5f, ctx_.stream_compute());

      const auto* mgd = view.desc("mg");
      const auto* mud = view.desc("mu");
      const auto* mdd = view.desc("md");
      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("mg"), mgd->dtype, nullptr,
                                        formats::WeightDType::F32, d_mg, S, mlp_hidden, features,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
                                        mgd->weight_scale);
      apply_adapters(i, view, "mlp.gate", d_norm, d_mg, d_ma, S, mlp_hidden, features);

      cuda::launch_fused_quant_gemm_f16(d_norm, view.ptr("mu"), mud->dtype, nullptr,
                                        formats::WeightDType::F32, d_mu, S, mlp_hidden, features,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
                                        mud->weight_scale);
      apply_adapters(i, view, "mlp.up", d_norm, d_mu, d_ma, S, mlp_hidden, features);

      cuda::launch_swiglu_f16(d_mg, d_mu, d_ma, static_cast<int64_t>(S) * mlp_hidden,
                              ctx_.stream_compute());
      cuda::launch_fused_quant_gemm_f16(d_ma, view.ptr("md"), mdd->dtype, nullptr,
                                        formats::WeightDType::F32, d_proj, S, features, mlp_hidden,
                                        ctx_.stream_compute(), cuda::GemmActivation::NONE, false,
                                        mdd->weight_scale);
      apply_adapters(i, view, "mlp.down", d_ma, d_proj, d_mg, S, features, mlp_hidden);
      cuda::launch_adaln_gated_add_f16(d_combined, d_proj, postgate, d_combined, 1, S, features,
                                       ctx_.stream_compute());

      streamer.release_block(static_cast<size_t>(i));
    }

    // LastLayer on image slice [tlen .. tlen + img_tokens)
    AddModLinF32Kernel<<<(features + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
        d_t_f32, static_cast<const uint8_t*>(d_last_mod), dt_lmod, d_last_mod_f32, features);
    AddModLinF32Kernel<<<(features + 255) / 256, 256, 0, ctx_.stream_compute()>>>(
        d_t_f32,
        static_cast<const uint8_t*>(d_last_mod) +
            static_cast<size_t>(features) * formats::GetWeightTypeTraits(dt_lmod).block_bytes,
        dt_lmod, d_last_mod_f32 + features, features);
    BD_CUDA_CHECK(cudaGetLastError());

    const __half* d_img_final = d_combined + static_cast<size_t>(tlen) * features;
    cuda::launch_adaln_rmsnorm_f16(d_img_final, d_last_norm_w, d_last_mod_f32,
                                   d_last_mod_f32 + features, d_norm, 1, img_tokens, features,
                                   1e-5f, ctx_.stream_compute());
    cuda::launch_fused_quant_gemm_f16(d_norm, d_last_w, dt_lw, d_last_b, dt_lb, d_patches,
                                      img_tokens, 64, features, ctx_.stream_compute());
    KreaUnpatchifyKernel<<<static_cast<int>((lat_numel + 255) / 256), 256, 0,
                           ctx_.stream_compute()>>>(d_patches, d_out_v, lat_c, lat_h, lat_w, h_p,
                                                    w_p);
    BD_CUDA_CHECK(cudaGetLastError());
  };

  TeaCache teacache(req.teacache_thresh);
  teacache.configure(req.enable_teacache, req.teacache_thresh);
  teacache.reset(steps, lat_numel, vram_);
  for (int step = start_step; step < steps; ++step) {
    if (lm.is_abort_requested()) break;
    const auto t0 = std::chrono::steady_clock::now();
    const float sigma = sigmas[step];
    const float sigma_next = sigmas[step + 1];
    const float dt = sigma_next - sigma;
    const float step_frac = static_cast<float>(step - start_step) /
                            static_cast<float>(std::max(1, steps - start_step));
    const float sigma_model = (sigma > 0.0f && req.detail_daemon_amount > 1e-4f)
                                  ? apply_detail_daemon_sigma(sigma, step_frac,
                                                              req.detail_daemon_amount,
                                                              req.detail_daemon_start,
                                                              req.detail_daemon_end)
                                  : sigma;

    bool reused = false;
    if (req.enable_teacache) {
      compute_t_emb_f32(sigma_model);
      reused = teacache.should_skip_step(step, d_t_f32, features, ctx_.stream_compute());
    }

    if (reused) {
      teacache.apply_cached_output(d_vpred, lat_numel, ctx_.stream_compute());
    } else {
      run_dit_pass(sigma_model, d_txt_pos, pos_txtlen, d_pos_ids_pos, d_vpred);
      if (use_cfg) {
        if (req.cfg_zero_last_steps && step >= steps - 2) {
          cuda::launch_axpby_f32(1.0f, d_vpred, 0.0f, d_vpred, d_vpred, lat_numel,
                                 ctx_.stream_compute());
        } else {
          run_dit_pass(sigma_model, d_txt_neg, neg_txtlen, d_pos_ids_neg, d_vuncond);
          // v = uncond + cfg_scale * (cond - uncond)
          cuda::launch_axpby_f32(req.cfg_scale, d_vpred, 1.0f - req.cfg_scale, d_vuncond, d_vpred,
                                 lat_numel, ctx_.stream_compute());
        }
      }
      if (req.enable_teacache) {
        teacache.update_cache(d_vpred, lat_numel, ctx_.stream_compute());
      }
    }

    // FlowMatch Euler step: x = x + (sigma_next - sigma) * v
    cuda::launch_axpby_f32(1.0f, d_lat, dt, d_vpred, d_lat, lat_numel, ctx_.stream_compute());
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

    const double step_s =
        std::max(1e-6, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    if (progress_cb) {
      StepProgress prog;
      prog.step = step - start_step + 1;
      prog.total_steps = std::max(1, steps - start_step);
      prog.iterations_per_sec = 1.0 / step_s;
      prog.teacache_skipped = reused;
      if (req.live_preview) {
        emit_live_preview(d_lat, lat_c, lat_h, lat_w, /*is_flux_16ch=*/true, prog);
      }
      progress_cb(prog);
    }
  }

  host_latents_out.resize(lat_numel);
  BD_CUDA_CHECK(cudaMemcpyAsync(host_latents_out.data(), d_lat, lat_numel * sizeof(float),
                                cudaMemcpyDeviceToHost, ctx_.stream_d2h()));
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_d2h()));

  teacache_skips_out = teacache.skipped_steps();
  pcie_bytes_out = streamer.total_pcie_streamed_bytes();
  adapters.close_all();
}

void Krea2Pipeline::run_stage3_tiled_vae(formats::ModelTensorStore& /*store*/,
                                         const GenerationRequest& req,
                                         const std::vector<float>& host_latents, int lat_c,
                                         int lat_h, int lat_w, std::vector<uint8_t>& rgb8_out) {
  const std::string vae_file = FindCompanionBySubtype(
      req.vae_path, req.model_path, formats::ModelArch::COMPONENT_VAE, "wan-3d-16ch", "wan");
  std::vector<std::vector<uint8_t>> frames;
  DecodeWan21VaeLatents(ctx_, vram_, pinned_, vae_file, host_latents, lat_c, lat_h, lat_w,
                        /*num_frames=*/1, frames);
  if (!frames.empty()) {
    rgb8_out = std::move(frames[0]);
  }
}

}  // namespace betterdiff::pipelines
