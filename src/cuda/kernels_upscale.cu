#include "betterdiff/cuda/kernels_upscale.cuh"
#include "betterdiff/cuda/cuda_context.cuh"

#include <cmath>

namespace betterdiff::cuda {
namespace {

__device__ __forceinline__ float Lanczos3Weight(float x) {
  x = fabsf(x);
  if (x < 1e-6f) return 1.0f;
  if (x >= 3.0f) return 0.0f;
  constexpr float kPi = 3.14159265358979323846f;
  const float px = kPi * x;
  return (3.0f * sinf(px) * sinf(px / 3.0f)) / (px * px);
}

__device__ __forceinline__ float CatmullRomWeight(float x) {
  x = fabsf(x);
  if (x <= 1.0f) {
    return (1.5f * x - 2.5f) * x * x + 1.0f;
  }
  if (x < 2.0f) {
    return ((-0.5f * x + 2.5f) * x - 4.0f) * x + 2.0f;
  }
  return 0.0f;
}

__device__ __forceinline__ int ClampIdx(int idx, int limit) {
  return idx < 0 ? 0 : (idx >= limit ? limit - 1 : idx);
}

template <int kRadius, bool kLanczos>
__global__ void ResampleHorizRgbKernel(const uint8_t* __restrict__ src, float* __restrict__ tmp,
                                       int src_w, int src_h, int dst_w, bool anti_ringing) {
  const int dx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int sy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (dx >= dst_w || sy >= src_h) return;

  const float scale = static_cast<float>(src_w) / static_cast<float>(dst_w);
  const float fx = (static_cast<float>(dx) + 0.5f) * scale - 0.5f;
  const int ix = static_cast<int>(floorf(fx));

  float acc[3] = {0.0f, 0.0f, 0.0f};
  float wsum = 0.0f;
  float lo[3] = {255.0f, 255.0f, 255.0f};
  float hi[3] = {0.0f, 0.0f, 0.0f};

  const int row_off = sy * src_w * 3;
  for (int t = -kRadius + 1; t <= kRadius; ++t) {
    const int sx = ClampIdx(ix + t, src_w);
    const float w = kLanczos ? Lanczos3Weight(fx - static_cast<float>(ix + t))
                             : CatmullRomWeight(fx - static_cast<float>(ix + t));
    const int p_off = row_off + sx * 3;
    const float r = static_cast<float>(src[p_off + 0]);
    const float g = static_cast<float>(src[p_off + 1]);
    const float b = static_cast<float>(src[p_off + 2]);
    acc[0] += r * w;
    acc[1] += g * w;
    acc[2] += b * w;
    wsum += w;
    if (anti_ringing && (t == 0 || t == 1)) {
      lo[0] = fminf(lo[0], r);
      lo[1] = fminf(lo[1], g);
      lo[2] = fminf(lo[2], b);
      hi[0] = fmaxf(hi[0], r);
      hi[1] = fmaxf(hi[1], g);
      hi[2] = fmaxf(hi[2], b);
    }
  }

  const float inv = (fabsf(wsum) > 1e-6f) ? (1.0f / wsum) : 1.0f;
  const int out_off = (sy * dst_w + dx) * 3;
  for (int c = 0; c < 3; ++c) {
    float v = acc[c] * inv;
    if (anti_ringing) {
      v = fminf(fmaxf(v, lo[c]), hi[c]);
    }
    tmp[out_off + c] = fminf(fmaxf(v, 0.0f), 255.0f);
  }
}

template <int kRadius, bool kLanczos>
__global__ void ResampleVertRgbKernel(const float* __restrict__ tmp, uint8_t* __restrict__ dst,
                                      int dst_w, int src_h, int dst_h, bool anti_ringing) {
  const int dx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int dy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (dx >= dst_w || dy >= dst_h) return;

  const float scale = static_cast<float>(src_h) / static_cast<float>(dst_h);
  const float fy = (static_cast<float>(dy) + 0.5f) * scale - 0.5f;
  const int iy = static_cast<int>(floorf(fy));

  float acc[3] = {0.0f, 0.0f, 0.0f};
  float wsum = 0.0f;
  float lo[3] = {255.0f, 255.0f, 255.0f};
  float hi[3] = {0.0f, 0.0f, 0.0f};

  for (int t = -kRadius + 1; t <= kRadius; ++t) {
    const int sy = ClampIdx(iy + t, src_h);
    const float w = kLanczos ? Lanczos3Weight(fy - static_cast<float>(iy + t))
                             : CatmullRomWeight(fy - static_cast<float>(iy + t));
    const int t_off = (sy * dst_w + dx) * 3;
    const float r = tmp[t_off + 0];
    const float g = tmp[t_off + 1];
    const float b = tmp[t_off + 2];
    acc[0] += r * w;
    acc[1] += g * w;
    acc[2] += b * w;
    wsum += w;
    if (anti_ringing && (t == 0 || t == 1)) {
      lo[0] = fminf(lo[0], r);
      lo[1] = fminf(lo[1], g);
      lo[2] = fminf(lo[2], b);
      hi[0] = fmaxf(hi[0], r);
      hi[1] = fmaxf(hi[1], g);
      hi[2] = fmaxf(hi[2], b);
    }
  }

  const float inv = (fabsf(wsum) > 1e-6f) ? (1.0f / wsum) : 1.0f;
  const int out_off = (dy * dst_w + dx) * 3;
  for (int c = 0; c < 3; ++c) {
    float v = acc[c] * inv;
    if (anti_ringing) {
      v = fminf(fmaxf(v, lo[c]), hi[c]);
    }
    const int iv = __float2int_rn(fminf(fmaxf(v, 0.0f), 255.0f));
    dst[out_off + c] = static_cast<uint8_t>(iv);
  }
}

__global__ void CasSharpenRgb8Kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                     int w, int h, float strength) {
  const int x = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int y = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;

  const int xm1 = max(0, x - 1);
  const int xp1 = min(w - 1, x + 1);
  const int ym1 = max(0, y - 1);
  const int yp1 = min(h - 1, y + 1);

  const int idx_c = (y * w + x) * 3;
  const int idx_n = (ym1 * w + x) * 3;
  const int idx_s = (yp1 * w + x) * 3;
  const int idx_w = (y * w + xm1) * 3;
  const int idx_e = (y * w + xp1) * 3;

  // Peak sharpness scalar from FidelityFX CAS: map [0, 1] -> [-0.125, -0.200]
  const float peak = -1.0f / (8.0f - 3.0f * fminf(fmaxf(strength, 0.0f), 1.0f));
  const float blend = fminf(fmaxf(strength, 0.0f), 1.0f);

  for (int ch = 0; ch < 3; ++ch) {
    const float c = static_cast<float>(src[idx_c + ch]) * (1.0f / 255.0f);
    const float n = static_cast<float>(src[idx_n + ch]) * (1.0f / 255.0f);
    const float s = static_cast<float>(src[idx_s + ch]) * (1.0f / 255.0f);
    const float wv = static_cast<float>(src[idx_w + ch]) * (1.0f / 255.0f);
    const float ev = static_cast<float>(src[idx_e + ch]) * (1.0f / 255.0f);

    const float mn = fminf(c, fminf(fminf(n, s), fminf(wv, ev)));
    const float mx = fmaxf(c, fmaxf(fmaxf(n, s), fmaxf(wv, ev)));
    const float amp = sqrtf(fminf(mn, 1.0f - mx) / fmaxf(mx, 1e-5f));
    const float wt = amp * peak * blend;
    const float norm = 1.0f / (1.0f + 4.0f * wt);
    const float out_f = fminf(fmaxf((c + wt * (n + s + wv + ev)) * norm, 0.0f), 1.0f);
    dst[idx_c + ch] = static_cast<uint8_t>(__float2int_rn(out_f * 255.0f));
  }
}

template <typename T>
__global__ void Rgb8ToNchwKernel(const uint8_t* __restrict__ rgb, T* __restrict__ nchw, int H,
                                 int W) {
  const int64_t hw = static_cast<int64_t>(H) * W;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= hw) return;
  const int64_t p = idx * 3;
  const float r = static_cast<float>(rgb[p + 0]) * (1.0f / 255.0f);
  const float g = static_cast<float>(rgb[p + 1]) * (1.0f / 255.0f);
  const float b = static_cast<float>(rgb[p + 2]) * (1.0f / 255.0f);
  if constexpr (std::is_same_v<T, __half>) {
    nchw[0 * hw + idx] = __float2half(r);
    nchw[1 * hw + idx] = __float2half(g);
    nchw[2 * hw + idx] = __float2half(b);
  } else {
    nchw[0 * hw + idx] = r;
    nchw[1 * hw + idx] = g;
    nchw[2 * hw + idx] = b;
  }
}

template <typename T>
__global__ void NchwToRgb8Kernel(const T* __restrict__ nchw, uint8_t* __restrict__ rgb, int H,
                                 int W) {
  const int64_t hw = static_cast<int64_t>(H) * W;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= hw) return;
  float r, g, b;
  if constexpr (std::is_same_v<T, __half>) {
    r = __half2float(nchw[0 * hw + idx]);
    g = __half2float(nchw[1 * hw + idx]);
    b = __half2float(nchw[2 * hw + idx]);
  } else {
    r = nchw[0 * hw + idx];
    g = nchw[1 * hw + idx];
    b = nchw[2 * hw + idx];
  }
  const int64_t p = idx * 3;
  rgb[p + 0] = static_cast<uint8_t>(__float2int_rn(fminf(fmaxf(r, 0.0f), 1.0f) * 255.0f));
  rgb[p + 1] = static_cast<uint8_t>(__float2int_rn(fminf(fmaxf(g, 0.0f), 1.0f) * 255.0f));
  rgb[p + 2] = static_cast<uint8_t>(__float2int_rn(fminf(fmaxf(b, 0.0f), 1.0f) * 255.0f));
}

__global__ void HaarDwt2dF32Kernel(const float* __restrict__ in, float* __restrict__ ll,
                                   float* __restrict__ lh, float* __restrict__ hl,
                                   float* __restrict__ hh, int C, int H, int W) {
  const int H2 = H / 2;
  const int W2 = W / 2;
  const int wx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int hy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int c = static_cast<int>(blockIdx.z);
  if (c >= C || hy >= H2 || wx >= W2) return;

  const int64_t in_off = (static_cast<int64_t>(c) * H + hy * 2) * W + wx * 2;
  const float a = in[in_off];
  const float b = in[in_off + 1];
  const float c_v = in[in_off + W];
  const float d = in[in_off + W + 1];

  const int64_t out_idx = (static_cast<int64_t>(c) * H2 + hy) * W2 + wx;
  ll[out_idx] = 0.5f * (a + b + c_v + d);
  lh[out_idx] = 0.5f * (a + b - c_v - d);
  hl[out_idx] = 0.5f * (a - b + c_v - d);
  hh[out_idx] = 0.5f * (a - b - c_v + d);
}

__global__ void HaarIdwt2dF32Kernel(const float* __restrict__ ll, const float* __restrict__ lh,
                                    const float* __restrict__ hl, const float* __restrict__ hh,
                                    float* __restrict__ out, int C, int H, int W) {
  const int H2 = H / 2;
  const int W2 = W / 2;
  const int wx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int hy = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int c = static_cast<int>(blockIdx.z);
  if (c >= C || hy >= H2 || wx >= W2) return;

  const int64_t in_idx = (static_cast<int64_t>(c) * H2 + hy) * W2 + wx;
  const float vll = ll[in_idx];
  const float vlh = lh[in_idx];
  const float vhl = hl[in_idx];
  const float vhh = hh[in_idx];

  const int64_t out_off = (static_cast<int64_t>(c) * H + hy * 2) * W + wx * 2;
  out[out_off] = 0.5f * (vll + vlh + vhl + vhh);
  out[out_off + 1] = 0.5f * (vll + vlh - vhl - vhh);
  out[out_off + W] = 0.5f * (vll - vlh + vhl - vhh);
  out[out_off + W + 1] = 0.5f * (vll - vlh - vhl + vhh);
}

__global__ void WaveletBlendF32Kernel(const float* __restrict__ ref_ll, float* __restrict__ gen_ll,
                                      float* __restrict__ gen_lh, float* __restrict__ gen_hl,
                                      float* __restrict__ gen_hh, int numel_band, float lf_lock,
                                      float hf_boost) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= numel_band) return;
  gen_ll[idx] = lf_lock * ref_ll[idx] + (1.0f - lf_lock) * gen_ll[idx];
  gen_lh[idx] *= hf_boost;
  gen_hl[idx] *= hf_boost;
  gen_hh[idx] *= hf_boost;
}

__global__ void RnaVarianceMapKernel(const uint8_t* __restrict__ rgb,
                                     float* __restrict__ lat_scale, int img_w, int img_h,
                                     int lat_w, int lat_h, float rna_strength) {
  const int lx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int ly = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  if (lx >= lat_w || ly >= lat_h) return;

  const int x0 = (lx * img_w) / lat_w;
  const int x1 = max(x0 + 1, ((lx + 1) * img_w) / lat_w);
  const int y0 = (ly * img_h) / lat_h;
  const int y1 = max(y0 + 1, ((ly + 1) * img_h) / lat_h);

  auto luma = [&](int px, int py) -> float {
    const int cx = ClampIdx(px, img_w);
    const int cy = ClampIdx(py, img_h);
    const int o = (cy * img_w + cx) * 3;
    return (0.299f * rgb[o] + 0.587f * rgb[o + 1] + 0.114f * rgb[o + 2]) * (1.0f / 255.0f);
  };

  float grad_sum = 0.0f;
  int count = 0;
  for (int y = y0; y < y1; y += 2) {
    for (int x = x0; x < x1; x += 2) {
      const float gx = fabsf(luma(x + 1, y) - luma(x - 1, y));
      const float gy = fabsf(luma(x, y + 1) - luma(x, y - 1));
      grad_sum += gx + gy;
      ++count;
    }
  }
  const float mean_grad = (count > 0) ? (grad_sum / static_cast<float>(count)) : 0.0f;
  const float edge_score = fminf(fmaxf(mean_grad * 4.0f, 0.0f), 1.0f);
  const float raw = 1.0f + rna_strength * (0.35f * (1.0f - edge_score) - 0.15f * edge_score);
  lat_scale[ly * lat_w + lx] = fminf(fmaxf(raw, 0.75f), 1.40f);
}

__global__ void LeakyReluF16Kernel(__half* __restrict__ x, int64_t numel, float neg_slope) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= numel) return;
  const float v = __half2float(x[i]);
  x[i] = __float2half(v >= 0.0f ? v : v * neg_slope);
}

__global__ void AddScaledF16Kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                                   __half* __restrict__ out, int64_t numel, float scale_b) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= numel) return;
  out[i] = __float2half(__half2float(a[i]) + scale_b * __half2float(b[i]));
}

__global__ void SpanSpabAttnF16Kernel(const __half* __restrict__ in, const __half* __restrict__ feat,
                                      __half* __restrict__ out, int64_t numel) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= numel) return;
  const float fv = __half2float(feat[i]);
  const float iv = __half2float(in[i]);
  const float sim_att = (1.0f / (1.0f + expf(-fv))) - 0.5f;
  out[i] = __float2half((iv + fv) * sim_att);
}

__global__ void PixelShuffleF16Kernel(const __half* __restrict__ in, __half* __restrict__ out,
                                      int C_out, int H, int W, int r) {
  const int H_out = H * r;
  const int W_out = W * r;
  const int ow = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int oh = static_cast<int>(blockIdx.y) * blockDim.y + threadIdx.y;
  const int oc = static_cast<int>(blockIdx.z);
  if (oc >= C_out || oh >= H_out || ow >= W_out) return;

  const int ih = oh / r;
  const int rh = oh - ih * r;
  const int iw = ow / r;
  const int rw = ow - iw * r;
  const int ic = (oc * r + rh) * r + rw;
  out[(static_cast<int64_t>(oc) * H_out + oh) * W_out + ow] =
      in[(static_cast<int64_t>(ic) * H + ih) * W + iw];
}

}  // namespace

void launch_lanczos3_ar_rgb8(const uint8_t* d_src, uint8_t* d_dst, float* d_tmp_f32, int src_w,
                             int src_h, int dst_w, int dst_h, bool anti_ringing,
                             cudaStream_t stream) {
  dim3 blk(16, 16);
  dim3 grid_h((dst_w + 15) / 16, (src_h + 15) / 16);
  ResampleHorizRgbKernel<3, true><<<grid_h, blk, 0, stream>>>(
      d_src, d_tmp_f32, src_w, src_h, dst_w, anti_ringing);
  BD_CUDA_CHECK(cudaGetLastError());

  dim3 grid_v((dst_w + 15) / 16, (dst_h + 15) / 16);
  ResampleVertRgbKernel<3, true><<<grid_v, blk, 0, stream>>>(
      d_tmp_f32, d_dst, dst_w, src_h, dst_h, anti_ringing);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_bicubic_rgb8(const uint8_t* d_src, uint8_t* d_dst, float* d_tmp_f32, int src_w,
                         int src_h, int dst_w, int dst_h, cudaStream_t stream) {
  dim3 blk(16, 16);
  dim3 grid_h((dst_w + 15) / 16, (src_h + 15) / 16);
  ResampleHorizRgbKernel<2, false><<<grid_h, blk, 0, stream>>>(
      d_src, d_tmp_f32, src_w, src_h, dst_w, false);
  BD_CUDA_CHECK(cudaGetLastError());

  dim3 grid_v((dst_w + 15) / 16, (dst_h + 15) / 16);
  ResampleVertRgbKernel<2, false><<<grid_v, blk, 0, stream>>>(
      d_tmp_f32, d_dst, dst_w, src_h, dst_h, false);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_cas_sharpen_rgb8(const uint8_t* d_src, uint8_t* d_dst, int w, int h, float strength,
                             cudaStream_t stream) {
  dim3 blk(16, 16);
  dim3 grid((w + 15) / 16, (h + 15) / 16);
  CasSharpenRgb8Kernel<<<grid, blk, 0, stream>>>(d_src, d_dst, w, h, strength);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_rgb8_to_nchw_f32(const uint8_t* d_rgb, float* d_nchw, int H, int W, cudaStream_t stream) {
  const int64_t hw = static_cast<int64_t>(H) * W;
  Rgb8ToNchwKernel<float><<<static_cast<int>((hw + 255) / 256), 256, 0, stream>>>(
      d_rgb, d_nchw, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_nchw_f32_to_rgb8(const float* d_nchw, uint8_t* d_rgb, int H, int W, cudaStream_t stream) {
  const int64_t hw = static_cast<int64_t>(H) * W;
  NchwToRgb8Kernel<float><<<static_cast<int>((hw + 255) / 256), 256, 0, stream>>>(
      d_nchw, d_rgb, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_rgb8_to_nchw_f16(const uint8_t* d_rgb, __half* d_nchw, int H, int W,
                             cudaStream_t stream) {
  const int64_t hw = static_cast<int64_t>(H) * W;
  Rgb8ToNchwKernel<__half><<<static_cast<int>((hw + 255) / 256), 256, 0, stream>>>(
      d_rgb, d_nchw, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_nchw_f16_to_rgb8(const __half* d_nchw, uint8_t* d_rgb, int H, int W,
                             cudaStream_t stream) {
  const int64_t hw = static_cast<int64_t>(H) * W;
  NchwToRgb8Kernel<__half><<<static_cast<int>((hw + 255) / 256), 256, 0, stream>>>(
      d_nchw, d_rgb, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_haar_dwt2d_f32(const float* d_in, float* d_ll, float* d_lh, float* d_hl, float* d_hh,
                           int C, int H, int W, cudaStream_t stream) {
  dim3 blk(16, 16);
  dim3 grid((W / 2 + 15) / 16, (H / 2 + 15) / 16, C);
  HaarDwt2dF32Kernel<<<grid, blk, 0, stream>>>(d_in, d_ll, d_lh, d_hl, d_hh, C, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_haar_idwt2d_f32(const float* d_ll, const float* d_lh, const float* d_hl,
                            const float* d_hh, float* d_out, int C, int H, int W,
                            cudaStream_t stream) {
  dim3 blk(16, 16);
  dim3 grid((W / 2 + 15) / 16, (H / 2 + 15) / 16, C);
  HaarIdwt2dF32Kernel<<<grid, blk, 0, stream>>>(d_ll, d_lh, d_hl, d_hh, d_out, C, H, W);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_wavelet_blend_f32(const float* d_ref_ll, float* d_gen_ll, float* d_gen_lh,
                              float* d_gen_hl, float* d_gen_hh, int numel_band, float lf_lock,
                              float hf_boost, cudaStream_t stream) {
  WaveletBlendF32Kernel<<<(numel_band + 255) / 256, 256, 0, stream>>>(
      d_ref_ll, d_gen_ll, d_gen_lh, d_gen_hl, d_gen_hh, numel_band, lf_lock, hf_boost);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_rna_variance_map_f32(const uint8_t* d_rgb, float* d_lat_scale, int img_w, int img_h,
                                 int lat_w, int lat_h, float rna_strength, cudaStream_t stream) {
  dim3 blk(16, 16);
  dim3 grid((lat_w + 15) / 16, (lat_h + 15) / 16);
  RnaVarianceMapKernel<<<grid, blk, 0, stream>>>(
      d_rgb, d_lat_scale, img_w, img_h, lat_w, lat_h, rna_strength);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_leaky_relu_f16(__half* d_x, int64_t numel, float neg_slope, cudaStream_t stream) {
  LeakyReluF16Kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(
      d_x, numel, neg_slope);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_add_scaled_f16(const __half* d_a, const __half* d_b, __half* d_out, int64_t numel,
                           float scale_b, cudaStream_t stream) {
  AddScaledF16Kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(
      d_a, d_b, d_out, numel, scale_b);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_span_spab_attn_f16(const __half* d_in, const __half* d_feat, __half* d_out,
                               int64_t numel, cudaStream_t stream) {
  SpanSpabAttnF16Kernel<<<static_cast<int>((numel + 255) / 256), 256, 0, stream>>>(
      d_in, d_feat, d_out, numel);
  BD_CUDA_CHECK(cudaGetLastError());
}

void launch_pixel_shuffle_f16(const __half* d_in, __half* d_out, int C_out, int H, int W, int r,
                              cudaStream_t stream) {
  dim3 blk(16, 16);
  dim3 grid((W * r + 15) / 16, (H * r + 15) / 16, C_out);
  PixelShuffleF16Kernel<<<grid, blk, 0, stream>>>(d_in, d_out, C_out, H, W, r);
  BD_CUDA_CHECK(cudaGetLastError());
}

}  // namespace betterdiff::cuda
