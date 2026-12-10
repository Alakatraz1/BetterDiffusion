#include "betterdiff/pipelines/upscale_pipeline.hpp"

#include "betterdiff/core/lifecycle.hpp"
#include "betterdiff/core/telemetry.hpp"
#include "betterdiff/cuda/kernels_norms_acts.cuh"
#include "betterdiff/cuda/kernels_quant.cuh"
#include "betterdiff/cuda/kernels_upscale.cuh"
#include "betterdiff/cuda/kernels_vae.cuh"
#include "betterdiff/pipelines/pipeline_utils.cuh"
#include "betterdiff/server/png_encoder.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace betterdiff::pipelines {
namespace {

struct TileRect {
  int x = 0;
  int y = 0;
  int w = 0;
  int h = 0;
};

std::vector<TileRect> BuildCoveringTileGrid(int full_w, int full_h, int tile_size, int overlap,
                                          int align_step) {
  const int tw = std::min(full_w, std::max(align_step, (tile_size / align_step) * align_step));
  const int th = std::min(full_h, std::max(align_step, (tile_size / align_step) * align_step));
  const int eff_ov_x = std::min(overlap, std::max(0, tw / 3));
  const int eff_ov_y = std::min(overlap, std::max(0, th / 3));
  const int stride_x = std::max(align_step, tw - eff_ov_x);
  const int stride_y = std::max(align_step, th - eff_ov_y);

  auto make_coords = [&](int full_dim, int t_dim, int stride) {
    std::vector<int> cs;
    if (full_dim <= t_dim) {
      cs.push_back(0);
      return cs;
    }
    for (int pos = 0;; pos += stride) {
      if (pos + t_dim >= full_dim) {
        int clamped = std::max(0, full_dim - t_dim);
        if (cs.empty() || cs.back() != clamped) cs.push_back(clamped);
        break;
      }
      cs.push_back(pos);
    }
    return cs;
  };

  std::vector<int> xs = make_coords(full_w, tw, stride_x);
  std::vector<int> ys = make_coords(full_h, th, stride_y);
  std::vector<TileRect> grid;
  grid.reserve(xs.size() * ys.size());
  for (int y : ys) {
    for (int x : xs) {
      grid.push_back(TileRect{x, y, tw, th});
    }
  }
  return grid;
}

void CropRgb8Rect(const uint8_t* src, int src_w, int /*src_h*/, int x, int y, int w, int h,
                  std::vector<uint8_t>& out) {
  out.resize(static_cast<size_t>(w) * h * 3);
  for (int r = 0; r < h; ++r) {
    std::memcpy(out.data() + static_cast<size_t>(r) * w * 3,
                src + (static_cast<size_t>(y + r) * src_w + x) * 3, static_cast<size_t>(w) * 3);
  }
}

void AccumulateTileCosine(const uint8_t* tile_rgb8, int tw, int th, int dst_x, int dst_y,
                          int full_w, int full_h, int ov_x, int ov_y, std::vector<float>& accum_rgb,
                          std::vector<float>& accum_w) {
  constexpr float kPi = 3.14159265358979323846f;
  const bool left_inner = (dst_x > 0 && ov_x > 0);
  const bool right_inner = (dst_x + tw < full_w && ov_x > 0);
  const bool top_inner = (dst_y > 0 && ov_y > 0);
  const bool bottom_inner = (dst_y + th < full_h && ov_y > 0);

  for (int r = 0; r < th; ++r) {
    float wy = 1.0f;
    if (top_inner && r < ov_y) {
      const float t = static_cast<float>(r + 1) / static_cast<float>(ov_y + 1);
      wy *= 0.5f * (1.0f - std::cos(kPi * t));
    }
    if (bottom_inner && (th - 1 - r) < ov_y) {
      const float t = static_cast<float>(th - r) / static_cast<float>(ov_y + 1);
      wy *= 0.5f * (1.0f - std::cos(kPi * t));
    }
    const size_t src_row = static_cast<size_t>(r) * tw;
    const size_t dst_row = static_cast<size_t>(dst_y + r) * full_w + dst_x;
    for (int c = 0; c < tw; ++c) {
      float wx = 1.0f;
      if (left_inner && c < ov_x) {
        const float t = static_cast<float>(c + 1) / static_cast<float>(ov_x + 1);
        wx *= 0.5f * (1.0f - std::cos(kPi * t));
      }
      if (right_inner && (tw - 1 - c) < ov_x) {
        const float t = static_cast<float>(tw - c) / static_cast<float>(ov_x + 1);
        wx *= 0.5f * (1.0f - std::cos(kPi * t));
      }
      const float w = std::max(1e-4f, wx * wy);
      const size_t sidx = (src_row + c) * 3;
      const size_t didx = dst_row + c;
      accum_rgb[didx * 3 + 0] += static_cast<float>(tile_rgb8[sidx + 0]) * w;
      accum_rgb[didx * 3 + 1] += static_cast<float>(tile_rgb8[sidx + 1]) * w;
      accum_rgb[didx * 3 + 2] += static_cast<float>(tile_rgb8[sidx + 2]) * w;
      accum_w[didx] += w;
    }
  }
}

void FinalizeFloatCanvasRgb8(const std::vector<float>& accum_rgb, const std::vector<float>& accum_w,
                             int w, int h, std::vector<uint8_t>& out_rgb8) {
  const size_t npix = static_cast<size_t>(w) * h;
  out_rgb8.resize(npix * 3);
  for (size_t i = 0; i < npix; ++i) {
    const float inv = (accum_w[i] > 1e-6f) ? (1.0f / accum_w[i]) : 1.0f;
    for (int ch = 0; ch < 3; ++ch) {
      const float v = std::clamp(accum_rgb[i * 3 + ch] * inv, 0.0f, 255.0f);
      out_rgb8[i * 3 + ch] = static_cast<uint8_t>(std::lround(v));
    }
  }
}

struct SrConvWeight {
  const formats::TensorInfo* w = nullptr;
  const formats::TensorInfo* b = nullptr;
  void* d_w = nullptr;
  void* d_b = nullptr;
  int c_out = 0;
  int c_in = 0;
  int kh = 3;
  int kw = 3;
};

void* UploadSrTensorRaw(core::VramArena& vram, core::PinnedHostArena& pinned,
                        cuda::CudaContext& ctx, const formats::TensorInfo* ti) {
  if (ti == nullptr || ti->byte_size == 0 || ti->data == nullptr) return nullptr;
  void* d = vram.alloc(ti->byte_size, 256);
  UploadPinnedBytesAsync(pinned, d, ti->data, ti->byte_size, ctx.stream_compute());
  return d;
}

SrConvWeight UploadSrConv(const formats::ModelTensorStore& store, const std::string& w_name,
                          const std::string& b_name, core::VramArena& vram,
                          core::PinnedHostArena& pinned, cuda::CudaContext& ctx) {
  SrConvWeight cw;
  cw.w = store.find(w_name);
  if (cw.w == nullptr) {
    throw std::runtime_error("Neural upscaler missing weight tensor: " + w_name);
  }
  cw.b = b_name.empty() ? nullptr : store.find(b_name);
  if (cw.w->shape.size() == 4) {
    cw.c_out = static_cast<int>(cw.w->shape[0]);
    cw.c_in = static_cast<int>(cw.w->shape[1]);
    cw.kh = static_cast<int>(cw.w->shape[2]);
    cw.kw = static_cast<int>(cw.w->shape[3]);
  }
  cw.d_w = UploadSrTensorRaw(vram, pinned, ctx, cw.w);
  cw.d_b = cw.b ? UploadSrTensorRaw(vram, pinned, ctx, cw.b) : nullptr;
  return cw;
}

}  // namespace

std::string DetectUpscalerArchTag(const formats::ModelTensorStore& store) {
  if (store.find("block_1.c1_r.weight") != nullptr ||
      store.find("block_1.c1_r.sk.weight") != nullptr) {
    return "SPAN";
  }
  if (store.find("body.0.rdb1.conv1.weight") != nullptr ||
      store.find("model.1.sub.0.RDB1.conv1.0.weight") != nullptr ||
      store.find("conv_first.weight") != nullptr ||
      store.find("model.0.weight") != nullptr) {
    return "RRDBNet";
  }
  return "NeuralSR";
}

UpscalePipeline::UpscalePipeline(cuda::CudaContext& ctx, core::VramArena& vram,
                                 core::PinnedHostArena& pinned)
    : ctx_(ctx), vram_(vram), pinned_(pinned) {}

void UpscalePipeline::compute_rna_map_gpu(const uint8_t* rgb8, int img_w, int img_h, int lat_w,
                                          int lat_h, float rna_strength,
                                          std::vector<float>& out_scale_map) {
  vram_.reset_stage();
  pinned_.reset();
  const size_t rgb_bytes = static_cast<size_t>(img_w) * img_h * 3;
  uint8_t* d_rgb = vram_.alloc_typed<uint8_t>(rgb_bytes, 256);
  float* d_map = vram_.alloc_typed<float>(static_cast<size_t>(lat_h) * lat_w, 256);
  UploadPinnedBytesAsync(pinned_, d_rgb, rgb8, rgb_bytes, ctx_.stream_compute());
  cuda::launch_rna_variance_map_f32(d_rgb, d_map, img_w, img_h, lat_w, lat_h, rna_strength,
                                    ctx_.stream_compute());
  out_scale_map.resize(static_cast<size_t>(lat_h) * lat_w);
  BD_CUDA_CHECK(cudaMemcpyAsync(out_scale_map.data(), d_map,
                                out_scale_map.size() * sizeof(float), cudaMemcpyDeviceToHost,
                                ctx_.stream_compute()));
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
  vram_.reset_stage();
  pinned_.reset();
}

void UpscalePipeline::apply_hiwave_lf_lock_gpu(const uint8_t* ref_rgb8, const uint8_t* gen_rgb8,
                                               int w, int h, float lf_lock, float hf_boost,
                                               std::vector<uint8_t>& out_rgb8) {
  if (lf_lock <= 1e-4f || (w % 4) != 0 || (h % 4) != 0) {
    out_rgb8.assign(gen_rgb8, gen_rgb8 + static_cast<size_t>(w) * h * 3);
    return;
  }

  vram_.reset_stage();
  pinned_.reset();
  const size_t rgb_bytes = static_cast<size_t>(w) * h * 3;
  const size_t nchw_elems = static_cast<size_t>(3) * w * h;
  const size_t b1_elems = static_cast<size_t>(3) * (w / 2) * (h / 2);
  const size_t b2_elems = static_cast<size_t>(3) * (w / 4) * (h / 4);

  uint8_t* d_ref_rgb = vram_.alloc_typed<uint8_t>(rgb_bytes, 256);
  uint8_t* d_gen_rgb = vram_.alloc_typed<uint8_t>(rgb_bytes, 256);
  float* d_ref_f32 = vram_.alloc_typed<float>(nchw_elems, 256);
  float* d_gen_f32 = vram_.alloc_typed<float>(nchw_elems, 256);

  float* d_ref_ll1 = vram_.alloc_typed<float>(b1_elems, 256);
  float* d_ref_lh1 = vram_.alloc_typed<float>(b1_elems, 256);
  float* d_ref_hl1 = vram_.alloc_typed<float>(b1_elems, 256);
  float* d_ref_hh1 = vram_.alloc_typed<float>(b1_elems, 256);

  float* d_gen_ll1 = vram_.alloc_typed<float>(b1_elems, 256);
  float* d_gen_lh1 = vram_.alloc_typed<float>(b1_elems, 256);
  float* d_gen_hl1 = vram_.alloc_typed<float>(b1_elems, 256);
  float* d_gen_hh1 = vram_.alloc_typed<float>(b1_elems, 256);

  float* d_ref_ll2 = vram_.alloc_typed<float>(b2_elems, 256);
  float* d_ref_lh2 = vram_.alloc_typed<float>(b2_elems, 256);
  float* d_ref_hl2 = vram_.alloc_typed<float>(b2_elems, 256);
  float* d_ref_hh2 = vram_.alloc_typed<float>(b2_elems, 256);

  float* d_gen_ll2 = vram_.alloc_typed<float>(b2_elems, 256);
  float* d_gen_lh2 = vram_.alloc_typed<float>(b2_elems, 256);
  float* d_gen_hl2 = vram_.alloc_typed<float>(b2_elems, 256);
  float* d_gen_hh2 = vram_.alloc_typed<float>(b2_elems, 256);

  UploadPinnedBytesAsync(pinned_, d_ref_rgb, ref_rgb8, rgb_bytes, ctx_.stream_compute());
  UploadPinnedBytesAsync(pinned_, d_gen_rgb, gen_rgb8, rgb_bytes, ctx_.stream_compute());
  cuda::launch_rgb8_to_nchw_f32(d_ref_rgb, d_ref_f32, h, w, ctx_.stream_compute());
  cuda::launch_rgb8_to_nchw_f32(d_gen_rgb, d_gen_f32, h, w, ctx_.stream_compute());

  // Level 1 2D Haar DWT
  cuda::launch_haar_dwt2d_f32(d_ref_f32, d_ref_ll1, d_ref_lh1, d_ref_hl1, d_ref_hh1, 3, h, w,
                              ctx_.stream_compute());
  cuda::launch_haar_dwt2d_f32(d_gen_f32, d_gen_ll1, d_gen_lh1, d_gen_hl1, d_gen_hh1, 3, h, w,
                              ctx_.stream_compute());

  // Level 2 2D Haar DWT on LL1
  cuda::launch_haar_dwt2d_f32(d_ref_ll1, d_ref_ll2, d_ref_lh2, d_ref_hl2, d_ref_hh2, 3, h / 2,
                              w / 2, ctx_.stream_compute());
  cuda::launch_haar_dwt2d_f32(d_gen_ll1, d_gen_ll2, d_gen_lh2, d_gen_hl2, d_gen_hh2, 3, h / 2,
                              w / 2, ctx_.stream_compute());

  // Lock coarse LL2 to Pass-0 reference structure & color; softly anchor LL1 via blend while
  // keeping HF bands (and optional micro-detail boost).
  const float hf2 = 1.0f + (hf_boost - 1.0f) * 0.5f;
  cuda::launch_wavelet_blend_f32(d_ref_ll2, d_gen_ll2, d_gen_lh2, d_gen_hl2, d_gen_hh2,
                                 static_cast<int>(b2_elems), lf_lock, hf2, ctx_.stream_compute());
  cuda::launch_haar_idwt2d_f32(d_gen_ll2, d_gen_lh2, d_gen_hl2, d_gen_hh2, d_gen_ll1, 3, h / 2,
                               w / 2, ctx_.stream_compute());

  cuda::launch_wavelet_blend_f32(d_ref_ll1, d_gen_ll1, d_gen_lh1, d_gen_hl1, d_gen_hh1,
                                 static_cast<int>(b1_elems), 0.25f * lf_lock, hf_boost,
                                 ctx_.stream_compute());
  cuda::launch_haar_idwt2d_f32(d_gen_ll1, d_gen_lh1, d_gen_hl1, d_gen_hh1, d_gen_f32, 3, h, w,
                               ctx_.stream_compute());

  cuda::launch_nchw_f32_to_rgb8(d_gen_f32, d_gen_rgb, h, w, ctx_.stream_compute());
  out_rgb8.resize(rgb_bytes);
  BD_CUDA_CHECK(cudaMemcpyAsync(out_rgb8.data(), d_gen_rgb, rgb_bytes, cudaMemcpyDeviceToHost,
                                ctx_.stream_compute()));
  BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

  vram_.reset_stage();
  pinned_.reset();
}

void UpscalePipeline::run_neural_sr_tiled_gpu(const uint8_t* src_rgb8, int src_w, int src_h,
                                              int dst_w, int dst_h, const std::string& model_path,
                                              int tile_size, std::vector<uint8_t>& out_rgb8,
                                              size_t& peak_vram_out,
                                              UpscaleProgressCallback progress_cb) {
  formats::ModelTensorStore sr_store;
  sr_store.add_file(model_path);
  const std::string arch_tag = DetectUpscalerArchTag(sr_store);

  vram_.reset_stage();
  pinned_.reset();

  const bool is_span = (arch_tag == "SPAN");
  int model_scale = 4;
  int nf = 64;

  // Inspect scale factor & channel count
  if (is_span) {
    const auto* c1 = sr_store.find("conv_1.weight");
    const auto* up = sr_store.find("upsampler.0.weight");
    if (c1 && c1->shape.size() == 4) nf = static_cast<int>(c1->shape[0]);
    if (up && up->shape.size() == 4) {
      const int oc = static_cast<int>(up->shape[0]);
      if (oc == 12) model_scale = 2;
      else if (oc == 27) model_scale = 3;
      else if (oc == 48) model_scale = 4;
    }
  } else {
    const bool legacy = (sr_store.find("model.0.weight") != nullptr);
    const auto* cf = sr_store.find(legacy ? "model.0.weight" : "conv_first.weight");
    if (cf && cf->shape.size() == 4) nf = static_cast<int>(cf->shape[0]);
    const bool has_up2 =
        sr_store.find(legacy ? "model.6.weight" : "conv_up2.weight") != nullptr;
    model_scale = has_up2 ? 4 : 2;
  }

  const int eff_tile = std::clamp((tile_size / 16) * 16, 128, 384);
  const int pad = 16;
  const std::vector<TileRect> tiles = BuildCoveringTileGrid(src_w, src_h, eff_tile, pad * 2, 1);

  const int native_w = src_w * model_scale;
  const int native_h = src_h * model_scale;
  std::vector<float> accum_rgb(static_cast<size_t>(native_w) * native_h * 3, 0.0f);
  std::vector<float> accum_w(static_cast<size_t>(native_w) * native_h, 0.0f);

  const size_t tile_mark = vram_.mark();
  const int total_tiles = static_cast<int>(tiles.size());

  auto run_conv = [&](const SrConvWeight& w, const __half* d_in, __half* d_out, int H, int W) {
    cuda::launch_conv2d_nchw_f16(
        d_in, w.d_w, w.w->dtype, w.d_b, w.b ? w.b->dtype : formats::WeightDType::F32, d_out, 1,
        w.c_in, H, W, w.c_out, w.kh, w.kw, 1, w.kh / 2, ctx_.stream_compute(), 1.0f);
  };

  // Preload weights into VramArena (~15-65 MB total for RRDBNet / SPAN)
  struct SpanBlockW {
    SrConvWeight c1, c2, c3;
    bool has_sk = false;
    SrConvWeight sk1, sk2, sk3;
  };
  std::vector<SpanBlockW> span_blocks;
  SrConvWeight span_conv1, span_conv2, span_cat, span_up;

  struct RdbW {
    SrConvWeight c[5];
  };
  struct RrdbW {
    RdbW rdb[3];
  };
  std::vector<RrdbW> rrdb_blocks;
  SrConvWeight rr_first, rr_body, rr_up1, rr_up2, rr_hr, rr_last;
  bool rr_has_up2 = false;

  if (is_span) {
    const bool sk_mode = (sr_store.find("block_1.c1_r.eval_conv.weight") != nullptr ||
                          sr_store.find("block_1.c1_r.sk.weight") != nullptr);
    auto load_conv3bn = [&](const std::string& p, bool& has_sk_out, SrConvWeight& eval_w,
                            SrConvWeight& sk_w) {
      if (sr_store.find(p + ".eval_conv.weight") != nullptr) {
        eval_w = UploadSrConv(sr_store, p + ".eval_conv.weight", p + ".eval_conv.bias", vram_,
                              pinned_, ctx_);
        has_sk_out = false;
      } else if (sk_mode && sr_store.find(p + ".sk.weight") != nullptr) {
        eval_w = UploadSrConv(sr_store, p + ".sk.weight", p + ".sk.bias", vram_, pinned_, ctx_);
        has_sk_out = false;
      } else {
        eval_w = UploadSrConv(sr_store, p + ".weight", p + ".bias", vram_, pinned_, ctx_);
        has_sk_out = false;
      }
      (void)sk_w;
    };
    bool tmp_sk = false;
    SrConvWeight tmp_skw;
    load_conv3bn("conv_1", tmp_sk, span_conv1, tmp_skw);
    for (int bi = 1;; ++bi) {
      const std::string bp = "block_" + std::to_string(bi);
      if (sr_store.find(bp + ".c1_r.weight") == nullptr &&
          sr_store.find(bp + ".c1_r.eval_conv.weight") == nullptr &&
          sr_store.find(bp + ".c1_r.sk.weight") == nullptr) {
        break;
      }
      SpanBlockW sb;
      load_conv3bn(bp + ".c1_r", sb.has_sk, sb.c1, sb.sk1);
      load_conv3bn(bp + ".c2_r", sb.has_sk, sb.c2, sb.sk2);
      load_conv3bn(bp + ".c3_r", sb.has_sk, sb.c3, sb.sk3);
      span_blocks.push_back(sb);
    }
    load_conv3bn("conv_2", tmp_sk, span_conv2, tmp_skw);
    span_cat = UploadSrConv(sr_store, "conv_cat.weight", "conv_cat.bias", vram_, pinned_, ctx_);
    span_up = UploadSrConv(sr_store, "upsampler.0.weight", "upsampler.0.bias", vram_, pinned_, ctx_);
  } else {
    const bool legacy = (sr_store.find("model.0.weight") != nullptr);
    rr_first = UploadSrConv(sr_store, legacy ? "model.0.weight" : "conv_first.weight",
                            legacy ? "model.0.bias" : "conv_first.bias", vram_, pinned_, ctx_);
    for (int bi = 0;; ++bi) {
      const std::string bprefix =
          legacy ? ("model.1.sub." + std::to_string(bi)) : ("body." + std::to_string(bi));
      if (sr_store.find(bprefix + (legacy ? ".RDB1.conv1.0.weight" : ".rdb1.conv1.weight")) ==
          nullptr) {
        break;
      }
      RrdbW blk;
      for (int ri = 0; ri < 3; ++ri) {
        const std::string rprefix = bprefix + (legacy ? (".RDB" + std::to_string(ri + 1))
                                                      : (".rdb" + std::to_string(ri + 1)));
        for (int ci = 0; ci < 5; ++ci) {
          const std::string wkey = rprefix + ".conv" + std::to_string(ci + 1) +
                                   (legacy ? ".0.weight" : ".weight");
          const std::string bkey =
              rprefix + ".conv" + std::to_string(ci + 1) + (legacy ? ".0.bias" : ".bias");
          blk.rdb[ri].c[ci] = UploadSrConv(sr_store, wkey, bkey, vram_, pinned_, ctx_);
        }
      }
      rrdb_blocks.push_back(blk);
    }
    const std::string body_p = legacy ? ("model.1.sub." + std::to_string(rrdb_blocks.size()))
                                      : "conv_body";
    rr_body = UploadSrConv(sr_store, body_p + ".weight", body_p + ".bias", vram_, pinned_, ctx_);
    rr_up1 = UploadSrConv(sr_store, legacy ? "model.3.weight" : "conv_up1.weight",
                          legacy ? "model.3.bias" : "conv_up1.bias", vram_, pinned_, ctx_);
    if (sr_store.find(legacy ? "model.6.weight" : "conv_up2.weight") != nullptr) {
      rr_has_up2 = true;
      rr_up2 = UploadSrConv(sr_store, legacy ? "model.6.weight" : "conv_up2.weight",
                            legacy ? "model.6.bias" : "conv_up2.bias", vram_, pinned_, ctx_);
    }
    const std::string hr_w = legacy ? (rr_has_up2 ? "model.8.weight" : "model.5.weight")
                                    : "conv_hr.weight";
    const std::string hr_b =
        legacy ? (rr_has_up2 ? "model.8.bias" : "model.5.bias") : "conv_hr.bias";
    const std::string last_w = legacy ? (rr_has_up2 ? "model.10.weight" : "model.7.weight")
                                      : "conv_last.weight";
    const std::string last_b =
        legacy ? (rr_has_up2 ? "model.10.bias" : "model.7.bias") : "conv_last.bias";
    rr_hr = UploadSrConv(sr_store, hr_w, hr_b, vram_, pinned_, ctx_);
    rr_last = UploadSrConv(sr_store, last_w, last_b, vram_, pinned_, ctx_);
  }

  const size_t weights_mark = vram_.mark();
  std::vector<uint8_t> tile_src_rgb, tile_out_rgb;

  for (int ti = 0; ti < total_tiles; ++ti) {
    if (core::LifecycleManager::instance().is_abort_requested()) break;
    const auto t0 = std::chrono::steady_clock::now();
    vram_.rollback(weights_mark);

    const TileRect& tr = tiles[ti];
    CropRgb8Rect(src_rgb8, src_w, src_h, tr.x, tr.y, tr.w, tr.h, tile_src_rgb);

    const int th = tr.h;
    const int tw = tr.w;
    const size_t hw = static_cast<size_t>(th) * tw;
    const int out_th = th * model_scale;
    const int out_tw = tw * model_scale;
    const size_t out_hw = static_cast<size_t>(out_th) * out_tw;

    uint8_t* d_in_rgb = vram_.alloc_typed<uint8_t>(hw * 3, 256);
    uint8_t* d_out_rgb = vram_.alloc_typed<uint8_t>(out_hw * 3, 256);
    UploadPinnedBytesAsync(pinned_, d_in_rgb, tile_src_rgb.data(), hw * 3, ctx_.stream_compute());

    __half* d_rgb_in_f16 = vram_.alloc_typed<__half>(3 * hw, 256);
    cuda::launch_rgb8_to_nchw_f16(d_in_rgb, d_rgb_in_f16, th, tw, ctx_.stream_compute());

    if (is_span) {
      __half* d_f0 = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);
      __half* d_cur = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);
      __half* d_b1 = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);
      __half* d_b2 = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);
      __half* d_b_last = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);
      __half* d_cat = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * 4 * hw, 256);
      __half* d_up_raw =
          vram_.alloc_typed<__half>(static_cast<size_t>(3 * model_scale * model_scale) * hw, 256);
      __half* d_out_f16 = vram_.alloc_typed<__half>(3 * out_hw, 256);

      const int64_t nf_hw = static_cast<int64_t>(nf) * hw;
      run_conv(span_conv1, d_rgb_in_f16, d_f0, th, tw);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_cur, d_f0, nf_hw * sizeof(__half), cudaMemcpyDeviceToDevice,
                                    ctx_.stream_compute()));
      const int nblk = static_cast<int>(span_blocks.size());
      for (int bi = 0; bi < nblk; ++bi) {
        const auto& sb = span_blocks[bi];
        run_conv(sb.c1, d_cur, d_b1, th, tw);
        cuda::launch_silu_f16(d_b1, d_b1, nf_hw, ctx_.stream_compute());
        run_conv(sb.c2, d_b1, d_b2, th, tw);
        cuda::launch_silu_f16(d_b2, d_b2, nf_hw, ctx_.stream_compute());
        run_conv(sb.c3, d_b2, d_b1, th, tw);
        cuda::launch_span_spab_attn_f16(d_cur, d_b1, d_cur, nf_hw, ctx_.stream_compute());
        if (bi == nblk - 2) {
          BD_CUDA_CHECK(cudaMemcpyAsync(d_b_last, d_cur, nf_hw * sizeof(__half),
                                        cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
        } else if (bi == 0) {
          BD_CUDA_CHECK(cudaMemcpyAsync(d_cat, d_f0, nf_hw * sizeof(__half), cudaMemcpyDeviceToDevice,
                                        ctx_.stream_compute()));
          BD_CUDA_CHECK(cudaMemcpyAsync(d_cat + nf_hw, d_cur, nf_hw * sizeof(__half),
                                        cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
        }
      }
      if (nblk < 2) {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_b_last, d_cur, nf_hw * sizeof(__half),
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      }
      run_conv(span_conv2, d_cur, d_b1, th, tw);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_cat + 2 * nf_hw, d_b1, nf_hw * sizeof(__half),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      BD_CUDA_CHECK(cudaMemcpyAsync(d_cat + 3 * nf_hw, d_b_last, nf_hw * sizeof(__half),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
      run_conv(span_cat, d_cat, d_cur, th, tw);
      run_conv(span_up, d_cur, d_up_raw, th, tw);
      cuda::launch_pixel_shuffle_f16(d_up_raw, d_out_f16, 3, th, tw, model_scale,
                                     ctx_.stream_compute());
      cuda::launch_nchw_f16_to_rgb8(d_out_f16, d_out_rgb, out_th, out_tw, ctx_.stream_compute());
    } else {
      // RRDBNet inference
      const int gc = rrdb_blocks.empty() ? 32 : rrdb_blocks[0].rdb[0].c[0].c_out;
      __half* d_fea = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);
      __half* d_trunk = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);
      __half* d_rrdb = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);
      __half* d_rdb_x = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);
      __half* d_dense = vram_.alloc_typed<__half>(static_cast<size_t>(nf + 4 * gc) * hw, 256);
      __half* d_g = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * hw, 256);

      const int64_t nf_hw = static_cast<int64_t>(nf) * hw;
      const int64_t gc_hw = static_cast<int64_t>(gc) * hw;
      run_conv(rr_first, d_rgb_in_f16, d_fea, th, tw);
      BD_CUDA_CHECK(cudaMemcpyAsync(d_trunk, d_fea, nf_hw * sizeof(__half),
                                    cudaMemcpyDeviceToDevice, ctx_.stream_compute()));

      for (const auto& blk : rrdb_blocks) {
        BD_CUDA_CHECK(cudaMemcpyAsync(d_rrdb, d_trunk, nf_hw * sizeof(__half),
                                      cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
        for (int ri = 0; ri < 3; ++ri) {
          BD_CUDA_CHECK(cudaMemcpyAsync(d_rdb_x, d_rrdb, nf_hw * sizeof(__half),
                                        cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
          BD_CUDA_CHECK(cudaMemcpyAsync(d_dense, d_rdb_x, nf_hw * sizeof(__half),
                                        cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
          size_t cat_elems = nf_hw;
          for (int ci = 0; ci < 4; ++ci) {
            run_conv(blk.rdb[ri].c[ci], d_dense, d_g, th, tw);
            cuda::launch_leaky_relu_f16(d_g, gc_hw, 0.2f, ctx_.stream_compute());
            BD_CUDA_CHECK(cudaMemcpyAsync(d_dense + cat_elems, d_g, gc_hw * sizeof(__half),
                                          cudaMemcpyDeviceToDevice, ctx_.stream_compute()));
            cat_elems += gc_hw;
          }
          run_conv(blk.rdb[ri].c[4], d_dense, d_g, th, tw);
          cuda::launch_add_scaled_f16(d_rrdb, d_g, d_rrdb, nf_hw, 0.2f, ctx_.stream_compute());
        }
        cuda::launch_add_scaled_f16(d_trunk, d_rrdb, d_trunk, nf_hw, 0.2f, ctx_.stream_compute());
      }

      run_conv(rr_body, d_trunk, d_g, th, tw);
      cuda::launch_add_scaled_f16(d_fea, d_g, d_trunk, nf_hw, 1.0f, ctx_.stream_compute());

      int cur_h = th * 2;
      int cur_w = tw * 2;
      __half* d_up_a = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * out_hw, 256);
      __half* d_up_b = vram_.alloc_typed<__half>(static_cast<size_t>(nf) * out_hw, 256);
      cuda::launch_upsample_nearest2x_nchw_f16(d_trunk, d_up_a, 1, nf, th, tw,
                                               ctx_.stream_compute());
      run_conv(rr_up1, d_up_a, d_up_b, cur_h, cur_w);
      cuda::launch_leaky_relu_f16(d_up_b, static_cast<int64_t>(nf) * cur_h * cur_w, 0.2f,
                                  ctx_.stream_compute());
      if (rr_has_up2) {
        cuda::launch_upsample_nearest2x_nchw_f16(d_up_b, d_up_a, 1, nf, cur_h, cur_w,
                                                 ctx_.stream_compute());
        cur_h *= 2;
        cur_w *= 2;
        run_conv(rr_up2, d_up_a, d_up_b, cur_h, cur_w);
        cuda::launch_leaky_relu_f16(d_up_b, static_cast<int64_t>(nf) * cur_h * cur_w, 0.2f,
                                    ctx_.stream_compute());
      }
      run_conv(rr_hr, d_up_b, d_up_a, cur_h, cur_w);
      cuda::launch_leaky_relu_f16(d_up_a, static_cast<int64_t>(nf) * cur_h * cur_w, 0.2f,
                                  ctx_.stream_compute());
      __half* d_out_f16 = vram_.alloc_typed<__half>(3 * out_hw, 256);
      run_conv(rr_last, d_up_a, d_out_f16, cur_h, cur_w);
      cuda::launch_nchw_f16_to_rgb8(d_out_f16, d_out_rgb, cur_h, cur_w, ctx_.stream_compute());
    }

    tile_out_rgb.resize(out_hw * 3);
    BD_CUDA_CHECK(cudaMemcpyAsync(tile_out_rgb.data(), d_out_rgb, out_hw * 3,
                                  cudaMemcpyDeviceToHost, ctx_.stream_compute()));
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));

    AccumulateTileCosine(tile_out_rgb.data(), out_tw, out_th, tr.x * model_scale,
                         tr.y * model_scale, native_w, native_h, pad * model_scale,
                         pad * model_scale, accum_rgb, accum_w);

    if (progress_cb) {
      const double ms = std::max(
          1.0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                   .count());
      UpscaleProgress p;
      p.stage = 2;
      p.tile_index = ti + 1;
      p.total_tiles = total_tiles;
      p.step = ti + 1;
      p.total_steps = total_tiles;
      p.iterations_per_sec = 1000.0 / ms;
      progress_cb(p);
    }
  }

  peak_vram_out = std::max(peak_vram_out, vram_.peak_used_bytes());
  vram_.rollback(tile_mark);
  vram_.reset_stage();
  pinned_.reset();
  sr_store.close_all();

  std::vector<uint8_t> native_rgb8;
  FinalizeFloatCanvasRgb8(accum_rgb, accum_w, native_w, native_h, native_rgb8);
  if (native_w == dst_w && native_h == dst_h) {
    out_rgb8 = std::move(native_rgb8);
  } else {
    size_t p2 = 0;
    run_clean_fast_gpu(native_rgb8.data(), native_w, native_h, dst_w, dst_h,
                       CleanUpscaleMethod::LANCZOS3_AR, "", 0.0f, tile_size, out_rgb8, p2,
                       nullptr);
    peak_vram_out = std::max(peak_vram_out, p2);
  }
}

void UpscalePipeline::run_clean_fast_gpu(const uint8_t* src_rgb8, int src_w, int src_h, int dst_w,
                                         int dst_h, CleanUpscaleMethod method,
                                         const std::string& upscaler_model_path, float sharpen,
                                         int neural_tile_size, std::vector<uint8_t>& out_rgb8,
                                         size_t& peak_vram_out,
                                         UpscaleProgressCallback progress_cb) {
  if (method == CleanUpscaleMethod::NEURAL_SR && !upscaler_model_path.empty()) {
    run_neural_sr_tiled_gpu(src_rgb8, src_w, src_h, dst_w, dst_h, upscaler_model_path,
                            neural_tile_size, out_rgb8, peak_vram_out, progress_cb);
  } else {
    vram_.reset_stage();
    pinned_.reset();
    const size_t src_bytes = static_cast<size_t>(src_w) * src_h * 3;
    const size_t dst_bytes = static_cast<size_t>(dst_w) * dst_h * 3;
    const size_t tmp_elems = static_cast<size_t>(src_h) * dst_w * 3;

    uint8_t* d_src = vram_.alloc_typed<uint8_t>(src_bytes, 256);
    uint8_t* d_dst = vram_.alloc_typed<uint8_t>(dst_bytes, 256);
    float* d_tmp = vram_.alloc_typed<float>(tmp_elems, 256);

    UploadPinnedBytesAsync(pinned_, d_src, src_rgb8, src_bytes, ctx_.stream_compute());
    if (method == CleanUpscaleMethod::BICUBIC) {
      cuda::launch_bicubic_rgb8(d_src, d_dst, d_tmp, src_w, src_h, dst_w, dst_h,
                                ctx_.stream_compute());
    } else {
      cuda::launch_lanczos3_ar_rgb8(d_src, d_dst, d_tmp, src_w, src_h, dst_w, dst_h, true,
                                    ctx_.stream_compute());
    }
    out_rgb8.resize(dst_bytes);
    BD_CUDA_CHECK(cudaMemcpyAsync(out_rgb8.data(), d_dst, dst_bytes, cudaMemcpyDeviceToHost,
                                  ctx_.stream_compute()));
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
    peak_vram_out = std::max(peak_vram_out, vram_.peak_used_bytes());
    vram_.reset_stage();
    pinned_.reset();
  }

  if ((method == CleanUpscaleMethod::LANCZOS3_CAS || method == CleanUpscaleMethod::NEURAL_SR) &&
      sharpen > 0.01f && !out_rgb8.empty()) {
    vram_.reset_stage();
    pinned_.reset();
    const size_t dst_bytes = static_cast<size_t>(dst_w) * dst_h * 3;
    uint8_t* d_in = vram_.alloc_typed<uint8_t>(dst_bytes, 256);
    uint8_t* d_out = vram_.alloc_typed<uint8_t>(dst_bytes, 256);
    UploadPinnedBytesAsync(pinned_, d_in, out_rgb8.data(), dst_bytes, ctx_.stream_compute());
    cuda::launch_cas_sharpen_rgb8(d_in, d_out, dst_w, dst_h, sharpen, ctx_.stream_compute());
    BD_CUDA_CHECK(cudaMemcpyAsync(out_rgb8.data(), d_out, dst_bytes, cudaMemcpyDeviceToHost,
                                  ctx_.stream_compute()));
    BD_CUDA_CHECK(cudaStreamSynchronize(ctx_.stream_compute()));
    peak_vram_out = std::max(peak_vram_out, vram_.peak_used_bytes());
    vram_.reset_stage();
    pinned_.reset();
  }
}

UpscaleResult UpscalePipeline::execute(const UpscaleRequest& req,
                                       const formats::ModelTensorStore* external_diff_store,
                                       const formats::ModelTensorStore* external_lora_store,
                                       UpscaleProgressCallback progress_cb) {
  UpscaleResult res;
  std::vector<uint8_t> src_rgb8 = req.src_rgb8;
  int src_w = req.src_w;
  int src_h = req.src_h;
  if (src_rgb8.empty() && !req.src_image_path.empty()) {
    std::vector<uint8_t> alpha;
    if (!server::PngEncoder::decode_png_from_file(req.src_image_path, src_rgb8, alpha, src_w,
                                                  src_h)) {
      res.error_message = "Failed to decode source PNG: " + req.src_image_path;
      return res;
    }
  }
  if (src_rgb8.empty() || src_w <= 0 || src_h <= 0) {
    res.error_message = "Upscale request missing valid source RGB8 image";
    return res;
  }

  const float eff_scale = std::clamp(req.scale, 1.0f, 4.0f);
  int dst_w = (req.target_w > 0) ? req.target_w
                                 : static_cast<int>(std::lround(static_cast<float>(src_w) * eff_scale));
  int dst_h = (req.target_h > 0) ? req.target_h
                                 : static_cast<int>(std::lround(static_cast<float>(src_h) * eff_scale));
  const int align = (req.mode == UpscaleMode::DETAIL_INJECT) ? 16 : 2;
  dst_w = std::max(64, (dst_w / align) * align);
  dst_h = std::max(64, (dst_h / align) * align);
  res.width = dst_w;
  res.height = dst_h;

  auto& lm = core::LifecycleManager::instance();
  lm.clear_abort();
  lm.set_busy(true);
  core::TelemetryMonitor::instance().set_compute_active(true);

  const auto t_total0 = std::chrono::steady_clock::now();
  try {
    ctx_.init();
    vram_.ensure_initialized();
    size_t peak_vram = 0;

    if (req.mode == UpscaleMode::CLEAN_FAST) {
      if (progress_cb) progress_cb(UpscaleProgress{1, 1, 1, 0, 1, 0.0});
      const auto t1 = std::chrono::steady_clock::now();
      run_clean_fast_gpu(src_rgb8.data(), src_w, src_h, dst_w, dst_h, req.clean_method,
                         req.upscaler_model_path, req.sharpen, req.tile_size, res.rgb8, peak_vram,
                         progress_cb);
      res.stage2_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t1)
                          .count();
      res.tiles_processed = 1;
      res.peak_vram_arena_bytes = peak_vram;
      res.total_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t_total0)
                         .count();
      if (progress_cb) progress_cb(UpscaleProgress{3, 1, 1, 1, 1, 0.0});
      res.aborted = lm.is_abort_requested();
      res.success = !res.aborted && !res.rgb8.empty();
      lm.set_busy(false);
      core::TelemetryMonitor::instance().set_compute_active(false);
      return res;
    }

    // =========================================================================
    // MODE 2: 2026 DETAIL-INJECTING GENERATIVE TILED SR (HiWave + LSRNA + DD)
    // =========================================================================
    if (progress_cb) progress_cb(UpscaleProgress{1, 0, 1, 0, 1, 0.0});
    const auto t_s1 = std::chrono::steady_clock::now();

    std::vector<uint8_t> pass0_rgb8;
    run_clean_fast_gpu(src_rgb8.data(), src_w, src_h, dst_w, dst_h, req.clean_method,
                       req.upscaler_model_path, 0.0f, 256, pass0_rgb8, peak_vram, nullptr);

    formats::ModelTensorStore local_diff_store;
    const formats::ModelTensorStore* diff_store = external_diff_store;
    if (diff_store == nullptr) {
      if (req.base_gen.model_path.empty()) {
        throw std::runtime_error("Detail-Inject Upscale requires a diffusion checkpoint path");
      }
      local_diff_store.add_file(req.base_gen.model_path);
      diff_store = &local_diff_store;
    }

    formats::ModelTensorStore local_lora_store;
    const formats::ModelTensorStore* lora_store = external_lora_store;
    if (lora_store == nullptr && !req.base_gen.lora_path.empty()) {
      local_lora_store.add_file(req.base_gen.lora_path);
      lora_store = &local_lora_store;
    }

    auto inspection =
        formats::ModelInspector::inspect_tensors(diff_store->tensors(), req.base_gen.model_path);
    auto pipeline = CreatePipelineForArch(inspection.arch, ctx_, vram_, pinned_);
    if (!pipeline) {
      throw std::runtime_error("Unsupported diffusion architecture for Detail-Inject Upscale: " +
                               formats::ModelInspector::arch_to_string(inspection.arch));
    }

    res.stage1_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_s1)
                        .count();

    const int eff_tile = std::clamp((req.tile_size / 16) * 16, 256, 1024);
    const int eff_overlap = std::clamp((req.tile_overlap / 16) * 16, 32, eff_tile / 3);
    const std::vector<TileRect> tiles =
        BuildCoveringTileGrid(dst_w, dst_h, eff_tile, eff_overlap, 16);
    const int num_tiles = static_cast<int>(tiles.size());

    std::vector<float> accum_rgb(static_cast<size_t>(dst_w) * dst_h * 3, 0.0f);
    std::vector<float> accum_w(static_cast<size_t>(dst_w) * dst_h, 0.0f);

    const auto t_s2 = std::chrono::steady_clock::now();
    std::vector<uint8_t> tile_ref_rgb8;
    std::vector<uint8_t> tile_hiwave_rgb8;
    const int64_t base_seed =
        (req.base_gen.seed >= 0) ? req.base_gen.seed : static_cast<int64_t>(42);
    const int est_eff_steps = std::max(
        1, static_cast<int>(std::ceil(req.base_gen.steps * std::clamp(req.denoise_strength, 0.05f, 1.0f))));

    for (int ti = 0; ti < num_tiles; ++ti) {
      if (lm.is_abort_requested()) {
        res.aborted = true;
        break;
      }
      const TileRect& tr = tiles[ti];
      CropRgb8Rect(pass0_rgb8.data(), dst_w, dst_h, tr.x, tr.y, tr.w, tr.h, tile_ref_rgb8);

      GenerationRequest tile_req = req.base_gen;
      tile_req.width = tr.w;
      tile_req.height = tr.h;
      tile_req.init_image_rgb8 = tile_ref_rgb8;
      tile_req.init_w = tr.w;
      tile_req.init_h = tr.h;
      tile_req.denoise_strength = std::clamp(req.denoise_strength, 0.05f, 0.90f);
      tile_req.detail_daemon_amount = std::clamp(req.detail_daemon, 0.0f, 1.0f);
      tile_req.seed = base_seed + static_cast<int64_t>(ti) * 9973;

      if (req.rna_strength > 0.01f) {
        compute_rna_map_gpu(tile_ref_rgb8.data(), tr.w, tr.h, tr.w / 8, tr.h / 8,
                            req.rna_strength, tile_req.rna_noise_scale_map);
      }

      auto wrapped_cb = [&](const StepProgress& sp) {
        if (!progress_cb) return;
        UpscaleProgress up;
        up.stage = 2;
        up.tile_index = ti + 1;
        up.total_tiles = num_tiles;
        up.step = ti * std::max(1, sp.total_steps) + sp.step;
        up.total_steps = std::max(1, num_tiles * std::max(1, sp.total_steps));
        up.iterations_per_sec = sp.iterations_per_sec;
        progress_cb(up);
      };

      // NOTE: pipeline->execute clears & resets abort_flag; save outer abort check cleanly
      GenerationResult tile_res = pipeline->execute(
          const_cast<formats::ModelTensorStore&>(*diff_store), lora_store, tile_req, wrapped_cb);
      peak_vram = std::max(peak_vram, tile_res.peak_vram_arena_bytes);
      if (tile_res.aborted) {
        res.aborted = true;
        break;
      }
      if (!tile_res.success || tile_res.rgb8.size() != tile_ref_rgb8.size()) {
        throw std::runtime_error("Detail-Inject tile " + std::to_string(ti + 1) +
                                 " failed: " + tile_res.error_message);
      }

      const float hf_boost = 1.0f + 0.12f * std::clamp(req.detail_daemon, 0.0f, 1.0f);
      apply_hiwave_lf_lock_gpu(tile_ref_rgb8.data(), tile_res.rgb8.data(), tr.w, tr.h,
                               std::clamp(req.wavelet_lock, 0.0f, 1.0f), hf_boost,
                               tile_hiwave_rgb8);

      AccumulateTileCosine(tile_hiwave_rgb8.data(), tr.w, tr.h, tr.x, tr.y, dst_w, dst_h,
                           eff_overlap, eff_overlap, accum_rgb, accum_w);
    }

    res.stage2_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_s2)
                        .count();

    if (!res.aborted) {
      const auto t_s3 = std::chrono::steady_clock::now();
      if (progress_cb) {
        progress_cb(UpscaleProgress{3, num_tiles, num_tiles, num_tiles * est_eff_steps,
                                    num_tiles * est_eff_steps, 0.0});
      }
      FinalizeFloatCanvasRgb8(accum_rgb, accum_w, dst_w, dst_h, res.rgb8);

      // Optional Seam-Fix pass along interior tile borders
      if (req.seam_fix && num_tiles > 1) {
        std::vector<uint8_t> pre_seam = res.rgb8;
        const int half_t = std::max(256, ((eff_tile / 2) / 16) * 16);
        std::vector<TileRect> seam_tiles;
        for (int ti = 1; ti < num_tiles; ++ti) {
          const auto& prev = tiles[ti - 1];
          const auto& cur = tiles[ti];
          if (cur.x > prev.x && cur.y == prev.y) {
            int sx = std::clamp(cur.x + eff_overlap / 2 - half_t / 2, 0, std::max(0, dst_w - half_t));
            seam_tiles.push_back(TileRect{sx, cur.y, std::min(half_t, dst_w), cur.h});
          } else if (cur.y > prev.y && cur.x == 0) {
            int sy = std::clamp(cur.y + eff_overlap / 2 - half_t / 2, 0, std::max(0, dst_h - half_t));
            seam_tiles.push_back(TileRect{0, sy, cur.w, std::min(half_t, dst_h)});
          }
        }
        std::vector<float> s_acc(accum_rgb.size(), 0.0f);
        std::vector<float> s_w(accum_w.size(), 0.0f);
        AccumulateTileCosine(pre_seam.data(), dst_w, dst_h, 0, 0, dst_w, dst_h, 0, 0, s_acc, s_w);
        for (size_t si = 0; si < seam_tiles.size(); ++si) {
          const TileRect& sr = seam_tiles[si];
          CropRgb8Rect(pre_seam.data(), dst_w, dst_h, sr.x, sr.y, sr.w, sr.h, tile_ref_rgb8);
          GenerationRequest sreq = req.base_gen;
          sreq.width = sr.w;
          sreq.height = sr.h;
          sreq.init_image_rgb8 = tile_ref_rgb8;
          sreq.init_w = sr.w;
          sreq.init_h = sr.h;
          sreq.denoise_strength = std::min(0.22f, std::clamp(req.denoise_strength, 0.05f, 0.5f));
          sreq.seed = base_seed + 77777 + static_cast<int64_t>(si) * 131;
          GenerationResult sr_res = pipeline->execute(
              const_cast<formats::ModelTensorStore&>(*diff_store), lora_store, sreq, nullptr);
          peak_vram = std::max(peak_vram, sr_res.peak_vram_arena_bytes);
          if (sr_res.success && sr_res.rgb8.size() == tile_ref_rgb8.size()) {
            apply_hiwave_lf_lock_gpu(tile_ref_rgb8.data(), sr_res.rgb8.data(), sr.w, sr.h,
                                     std::max(0.75f, req.wavelet_lock), 1.0f, tile_hiwave_rgb8);
            AccumulateTileCosine(tile_hiwave_rgb8.data(), sr.w, sr.h, sr.x, sr.y, dst_w, dst_h,
                                 std::min(96, sr.w / 3), std::min(96, sr.h / 3), s_acc, s_w);
          }
        }
        FinalizeFloatCanvasRgb8(s_acc, s_w, dst_w, dst_h, res.rgb8);
      }

      res.stage3_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t_s3)
                          .count();
      res.tiles_processed = num_tiles;
      res.success = !res.rgb8.empty();
    }

    res.peak_vram_arena_bytes = peak_vram;
    res.total_ms = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t_total0)
                       .count();
    vram_.reset_stage();
    pinned_.reset();
  } catch (const std::exception& e) {
    vram_.reset_stage();
    pinned_.reset();
    res.error_message = e.what();
    res.success = false;
  }

  lm.set_busy(false);
  core::TelemetryMonitor::instance().set_compute_active(false);
  return res;
}

}  // namespace betterdiff::pipelines
