#include "betterdiff/core/thread_pool.hpp"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/formats/gguf_parser.hpp"
#include "betterdiff/formats/model_inspector.hpp"
#include "betterdiff/formats/safetensors_parser.hpp"
#include "betterdiff/server/http_ws_server.hpp"
#include "betterdiff/server/png_encoder.hpp"
#include "betterdiff/tokenizers/bpe_tokenizer.hpp"
#include "betterdiff/tokenizers/spm_tokenizer.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;

#define BD_ASSERT(cond, msg)                                                                  \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " — " << (msg) << std::endl;  \
      return 1;                                                                               \
    }                                                                                         \
  } while (0)

int main() {
  const fs::path tmp_dir = fs::temp_directory_path() / "betterdiff_unit_formats";
  fs::create_directories(tmp_dir);

  // 1. Test Zero-Copy GGUF v3 Write + mmap Parse + Quantization Roundtrip
  {
    std::vector<float> orig_w(512);
    for (int i = 0; i < 512; ++i) {
      orig_w[i] = std::sin(static_cast<float>(i) * 0.07f) * 1.5f;
    }
    std::vector<betterdiff::cuda::BlockQ4_K> q4k_w(2);
    betterdiff::cuda::QuantizeRowQ4_K(orig_w.data(), q4k_w.data(), 512);

    const std::string gguf_path = (tmp_dir / "test_flux.gguf").string();
    betterdiff::formats::GgufParser::write_gguf_v3(
        gguf_path, {{"general.architecture", "flux"}},
        {{"double_blocks.0.img_attn.qkv.weight", betterdiff::formats::WeightDType::Q4_K, {2, 256},
          q4k_w.data(), q4k_w.size() * sizeof(betterdiff::cuda::BlockQ4_K)},
         {"single_blocks.0.linear1.weight", betterdiff::formats::WeightDType::Q4_K, {2, 256},
          q4k_w.data(), q4k_w.size() * sizeof(betterdiff::cuda::BlockQ4_K)},
         {"img_in.weight", betterdiff::formats::WeightDType::F32, {32, 16}, orig_w.data(),
          512 * sizeof(float)}});

    betterdiff::formats::GgufParser parser;
    parser.open(gguf_path);
    BD_ASSERT(parser.version() == 3, "GGUF version must be 3");
    BD_ASSERT(parser.get_string("general.architecture") == "flux", "GGUF string metadata mismatch");
    BD_ASSERT(parser.tensors().size() == 3, "GGUF tensor count mismatch");

    const auto* t = parser.find_tensor("double_blocks.0.img_attn.qkv.weight");
    BD_ASSERT(t != nullptr, "GGUF tensor lookup failed");
    BD_ASSERT(t->shape.size() == 2 && t->shape[0] == 2 && t->shape[1] == 256,
              "GGUF reversed->PyTorch shape normalization failed");

    auto insp = betterdiff::formats::ModelInspector::inspect_file(gguf_path);
    BD_ASSERT(insp.arch == betterdiff::formats::ModelArch::FLUX_1, "ModelInspector FLUX.1 failed");
    parser.close();
  }

  // 2. Test Zero-Copy Safetensors Write + JSON Header Parse + Inspector
  {
    std::vector<uint16_t> fp16_w(2048);
    for (int i = 0; i < 2048; ++i) {
      fp16_w[i] = betterdiff::cuda::FloatToFp16Bits(static_cast<float>(i % 17) * 0.1f);
    }
    const std::string st_path = (tmp_dir / "test_sdxl.safetensors").string();
    betterdiff::formats::SafetensorsParser::write_safetensors(
        st_path, {{"format", "pt"}},
        {{"model.diffusion_model.input_blocks.0.0.weight", betterdiff::formats::WeightDType::F16,
          {32, 4, 3, 3}, fp16_w.data(), 32 * 4 * 3 * 3 * sizeof(uint16_t)},
         {"model.diffusion_model.label_emb.0.0.weight", betterdiff::formats::WeightDType::F16,
          {32, 64}, fp16_w.data(), 32 * 64 * sizeof(uint16_t)}});

    betterdiff::formats::SafetensorsParser st;
    st.open(st_path);
    BD_ASSERT(st.tensors().size() == 2, "Safetensors tensor count mismatch");
    const auto* t = st.find_tensor("model.diffusion_model.label_emb.0.0.weight");
    BD_ASSERT(t != nullptr && t->dtype == betterdiff::formats::WeightDType::F16,
              "Safetensors dtype mismatch");

    auto insp = betterdiff::formats::ModelInspector::inspect_file(st_path);
    BD_ASSERT(insp.arch == betterdiff::formats::ModelArch::SDXL, "ModelInspector SDXL failed");
    BD_ASSERT(insp.display_tag == "[SDXL FP16]", "ModelInspector display_tag mismatch");
    st.close();
  }

  // 3. Test Scratch BPE & SentencePiece Viterbi Tokenizers
  {
    betterdiff::tokenizers::BpeTokenizer clip_tok(betterdiff::tokenizers::BpeFlavor::CLIP);
    clip_tok.init_synthetic_fallback();
    auto enc = clip_tok.encode("a (golden:1.3) sunset", 77);
    BD_ASSERT(enc.ids.size() == 77, "CLIP sequence must pad to 77 tokens");
    BD_ASSERT(enc.ids.front() == 49406, "CLIP BOS must be 49406");
    bool saw_weighted = false;
    for (float w : enc.weights) {
      if (std::fabs(w - 1.3f) < 1e-4f) saw_weighted = true;
    }
    BD_ASSERT(saw_weighted, "CLIP A1111 prompt emphasis weight parsing failed");

    betterdiff::tokenizers::SpmTokenizer spm_tok;
    spm_tok.init_synthetic_fallback();
    auto t5_ids = spm_tok.encode("cinematic portrait", 64, true);
    BD_ASSERT(t5_ids.size() == 64, "T5 sequence must pad to 64");
  }

  // 4. Test Scratch DEFLATE + PNG Chunk Encoder + RFC-6455 WebSocket SHA-1 Accept Key
  {
    std::vector<uint8_t> rgb(64 * 64 * 3);
    for (size_t i = 0; i < rgb.size(); ++i) rgb[i] = static_cast<uint8_t>((i * 13) & 0xFF);
    betterdiff::server::PngMetadata meta;
    meta.prompt = "unit test prompt";
    meta.seed = 12345;
    meta.width = 64;
    meta.height = 64;

    auto png = betterdiff::server::PngEncoder::encode_rgb8_to_memory(rgb.data(), 64, 64, &meta);
    BD_ASSERT(png.size() > 64, "PNG output unexpectedly empty");
    static constexpr uint8_t kSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    BD_ASSERT(std::memcmp(png.data(), kSig, 8) == 0, "Invalid PNG magic header");
    const std::string png_str(reinterpret_cast<const char*>(png.data()), png.size());
    BD_ASSERT(png_str.find("IHDR") != std::string::npos, "Missing IHDR chunk");
    BD_ASSERT(png_str.find("tEXtparameters") != std::string::npos, "Missing tEXt parameters chunk");
    BD_ASSERT(png_str.find("unit test prompt") != std::string::npos, "Missing embedded prompt");
    BD_ASSERT(png_str.find("IDAT") != std::string::npos, "Missing IDAT chunk");
    BD_ASSERT(png_str.find("IEND") != std::string::npos, "Missing IEND chunk");

    // Official RFC-6455 Section 1.3 WebSocket handshake test vector
    const std::string ws_accept =
        betterdiff::server::ComputeWebSocketAcceptKey("dGhlIHNhbXBsZSBub25jZQ==");
    BD_ASSERT(ws_accept == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
              "RFC-6455 WebSocket SHA-1 Accept key mismatch");

    // Round-trip decode PNG + Base64 + Embedded CLIP tokenizer (Inflate dynamic Huffman)
    auto b64 = betterdiff::server::PngEncoder::base64_encode(png.data(), png.size());
    auto raw_from_b64 = betterdiff::server::PngEncoder::base64_decode(b64);
    BD_ASSERT(raw_from_b64 == png, "Base64 encode/decode round-trip failed");
    std::vector<uint8_t> dec_rgb, dec_alpha;
    int dw = 0, dh = 0;
    BD_ASSERT(betterdiff::server::PngEncoder::decode_png_from_memory(
                  raw_from_b64.data(), raw_from_b64.size(), dec_rgb, dec_alpha, dw, dh),
              "PNG decode failed");
    BD_ASSERT(dw == 64 && dh == 64 && dec_rgb == rgb, "PNG pixel round-trip mismatch");

    betterdiff::tokenizers::BpeTokenizer emb_clip(betterdiff::tokenizers::BpeFlavor::CLIP);
    BD_ASSERT(emb_clip.load_embedded_clip(), "Embedded CLIP load_embedded_clip failed");
    auto emb_enc = emb_clip.encode("a cat", 77, 49407);
    BD_ASSERT(emb_enc.ids[0] == 49406 && emb_enc.ids[1] == 320 && emb_enc.ids[2] == 2368 &&
                  emb_enc.ids[3] == 49407,
              "Embedded CLIP exact BPE token IDs mismatch for 'a cat'");
  }

  // 5. Test Lock-Free ThreadPool parallel_for correctness
  {
    std::vector<int> vals(1000, 0);
    betterdiff::core::ThreadPool::global().parallel_for(0, vals.size(), [&](size_t a, size_t b) {
      for (size_t i = a; i < b; ++i) vals[i] = static_cast<int>(i * 2 + 1);
    });
    for (size_t i = 0; i < vals.size(); ++i) {
      BD_ASSERT(vals[i] == static_cast<int>(i * 2 + 1), "ThreadPool parallel_for mismatch");
    }
  }

  // 6. Wan 2.1 T2V/I2V & v-pred/ZTSNR ModelInspector detection + SpmTokenizer valid_len
  {
    std::vector<betterdiff::formats::TensorInfo> wan_t2v = {
        {"model.diffusion_model.patch_embedding.weight", betterdiff::formats::WeightDType::F32,
         {1536, 16, 1, 2, 2}, 0, 0, nullptr},
        {"model.diffusion_model.blocks.0.self_attn.q.weight", betterdiff::formats::WeightDType::F16,
         {1536, 1536}, 0, 0, nullptr},
    };
    auto mi_t2v = betterdiff::formats::ModelInspector::inspect_tensors(wan_t2v, "wan2.1_t2v_1.3B.safetensors");
    BD_ASSERT(mi_t2v.arch == betterdiff::formats::ModelArch::WAN_2_1 && !mi_t2v.is_wan_i2v &&
                  mi_t2v.wan_in_dim == 16,
              "Wan 2.1 T2V inspection mismatch");

    std::vector<betterdiff::formats::TensorInfo> wan_i2v = {
        {"patch_embedding.weight", betterdiff::formats::WeightDType::F16, {1536, 36, 1, 2, 2}, 0,
         0, nullptr},
        {"blocks.0.self_attn.q.weight", betterdiff::formats::WeightDType::F16, {1536, 1536}, 0, 0,
         nullptr},
    };
    auto mi_i2v = betterdiff::formats::ModelInspector::inspect_tensors(wan_i2v, "wan2.1_fun_inp.safetensors");
    BD_ASSERT(mi_i2v.arch == betterdiff::formats::ModelArch::WAN_2_1 && mi_i2v.is_wan_i2v &&
                  mi_i2v.wan_in_dim == 36,
              "Wan 2.1 I2V inspection mismatch");

    std::vector<betterdiff::formats::TensorInfo> noob_vpred = {
        {"model.diffusion_model.input_blocks.0.0.weight", betterdiff::formats::WeightDType::F16,
         {320, 4, 3, 3}, 0, 0, nullptr},
        {"model.diffusion_model.label_emb.0.0.weight", betterdiff::formats::WeightDType::F16,
         {1280, 2816}, 0, 0, nullptr},
        {"v_pred", betterdiff::formats::WeightDType::F32, {1}, 0, 4, nullptr},
        {"ztsnr", betterdiff::formats::WeightDType::F32, {1}, 0, 4, nullptr},
    };
    auto mi_vp = betterdiff::formats::ModelInspector::inspect_tensors(noob_vpred, "noobai_vpred.safetensors");
    BD_ASSERT(mi_vp.arch == betterdiff::formats::ModelArch::SDXL && mi_vp.is_v_pred &&
                  mi_vp.is_ztsnr,
              "v-pred/ZTSNR inspection mismatch");

    betterdiff::tokenizers::SpmTokenizer spm;
    spm.init_synthetic_fallback();
    size_t vlen = 0;
    auto spm_ids = spm.encode("hello", 64, true, &vlen);
    BD_ASSERT(spm_ids.size() == 64 && vlen > 1 && vlen < 64 && spm_ids[vlen - 1] == 1 &&
                  spm_ids[vlen] == 0,
              "SpmTokenizer valid_len/padding mismatch");

    std::vector<betterdiff::formats::TensorInfo> krea2_t = {
        {"blocks.0.attn.wq.weight", betterdiff::formats::WeightDType::U8, {6144, 3072}, 0, 0, nullptr},
        {"blocks.0.attn.wq.weight_scale_2", betterdiff::formats::WeightDType::F32, {}, 0, 4, nullptr},
        {"txtfusion.refiner_blocks.0.attn.wq.weight", betterdiff::formats::WeightDType::U8, {2560, 1280}, 0, 0, nullptr},
    };
    auto mi_krea2 = betterdiff::formats::ModelInspector::inspect_tensors(krea2_t, "krea2_turbo_nvfp4.safetensors");
    BD_ASSERT(mi_krea2.arch == betterdiff::formats::ModelArch::KREA_2 &&
                  mi_krea2.dominant_dtype == betterdiff::formats::WeightDType::NVFP4,
              "Krea-2 NVFP4 inspection mismatch");

    // 7. Chroma1-HD detection, Scaled-FP8, Companion Subtypes, LoRA target arch & SpmTokenizer GGUF
    std::vector<betterdiff::formats::TensorInfo> chroma_t = {
        {"distilled_guidance_layer.in_proj.weight", betterdiff::formats::WeightDType::BF16,
         {5120, 64}, 0, 0, nullptr},
        {"double_blocks.0.img_attn.qkv.weight", betterdiff::formats::WeightDType::FP8_E4M3,
         {9216, 3072}, 0, 0, nullptr},
        {"double_blocks.0.img_attn.qkv.scale_weight", betterdiff::formats::WeightDType::F32,
         {1}, 0, 4, nullptr},
        {"single_blocks.0.linear1.weight", betterdiff::formats::WeightDType::FP8_E4M3,
         {21504, 3072}, 0, 0, nullptr},
    };
    auto mi_chroma =
        betterdiff::formats::ModelInspector::inspect_tensors(chroma_t, "Chroma1-HD.safetensors");
    BD_ASSERT(mi_chroma.arch == betterdiff::formats::ModelArch::CHROMA && mi_chroma.is_scaled_fp8,
              "Chroma Scaled-FP8 inspection mismatch");

    std::vector<betterdiff::formats::TensorInfo> qwen3_enc = {
        {"model.embed_tokens.weight", betterdiff::formats::WeightDType::BF16, {151936, 2560}, 0, 0,
         nullptr},
        {"model.layers.0.self_attn.q_proj.weight", betterdiff::formats::WeightDType::BF16,
         {4096, 2560}, 0, 0, nullptr},
        {"model.layers.0.self_attn.q_norm.weight", betterdiff::formats::WeightDType::BF16,
         {128}, 0, 0, nullptr},
    };
    auto mi_q3 =
        betterdiff::formats::ModelInspector::inspect_tensors(qwen3_enc, "qwen_3_4b.safetensors");
    BD_ASSERT(mi_q3.arch == betterdiff::formats::ModelArch::COMPONENT_QWEN_VL &&
                  mi_q3.encoder_kind == "qwen3-4b",
              "Qwen3-4B subtype classification mismatch");

    std::vector<betterdiff::formats::TensorInfo> ae_vae = {
        {"decoder.conv_in.weight", betterdiff::formats::WeightDType::F32, {512, 16, 3, 3}, 0, 0,
         nullptr},
        {"encoder.conv_out.weight", betterdiff::formats::WeightDType::F32, {32, 512, 3, 3}, 0, 0,
         nullptr},
    };
    auto mi_ae = betterdiff::formats::ModelInspector::inspect_tensors(ae_vae, "ae.safetensors");
    BD_ASSERT(mi_ae.arch == betterdiff::formats::ModelArch::COMPONENT_VAE &&
                  mi_ae.vae_kind == "flux-16ch",
              "FLUX 16-ch VAE subtype classification mismatch");

    std::vector<betterdiff::formats::TensorInfo> lokr_krea = {
        {"lycoris_blocks_0_attn_wq.lokr_w1", betterdiff::formats::WeightDType::F32, {64, 64}, 0, 0,
         nullptr},
        {"lycoris_blocks_0_attn_wq.lokr_w2", betterdiff::formats::WeightDType::F32, {48, 48}, 0, 0,
         nullptr},
    };
    auto mi_lk =
        betterdiff::formats::ModelInspector::inspect_tensors(lokr_krea, "krea_style_lokr.safetensors");
    BD_ASSERT(mi_lk.arch == betterdiff::formats::ModelArch::COMPONENT_LORA &&
                  mi_lk.lora_target_arch == "Krea-2",
              "Krea-2 LoKr target_arch classification mismatch");
  }

  fs::remove_all(tmp_dir);
  std::cout << "[PASS] All GGUF/Safetensors/Inspector/Tokenizer/PNG/WebSocket/ThreadPool tests!\n";
  return 0;
}
