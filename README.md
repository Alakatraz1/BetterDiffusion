# BetterDiffusion (`betterdiff`) v4.0

**A Hardware-Native C++20/CUDA Diffusion Inference Engine & Zero-Bloat Studio for Consumer GPUs**

[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)
[![Standard: C++20 / CUDA](https://img.shields.io/badge/C%2B%2B-20%20%7C%20CUDA-76B900.svg)](CMakeLists.txt)

`betterdiff` is a complete local image & video generation engine and embedded Automatic1111-style web studio written **100% from scratch in C++20 and CUDA C++**. It has **zero Python, zero PyTorch, zero Gradio, zero Node.js, and zero external tensor/image/library dependencies** (including an embedded OpenAI CLIP BPE tokenizer and scratch RFC-1951 PNG encoder/decoder), compiling into a single self-contained **`23 MB`** executable.

Engineered specifically for **4 GB to 8 GB VRAM consumer NVIDIA GPUs** (Turing `sm_75`, Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120`), `betterdiff` v4.0 combines deterministic single-slab VRAM management, strict 3-stage pipeline isolation, **zero-spill Ampere PTX `mma.sync.m16n8k16` quantized GEMMs (`STACK:0`)**, **async PCIe `PingPongStreamer` + GPU NVFP4 unswizzling**, **on-the-fly Auto-Quantization (`FP8_E4M3` / `Q4_K`) with mmap `.bdq` caching**, **CUDA Graph step replay**, **21.5x faster `T=1` Wan 2.1 2D VAE fast-path**, and **chunked Causal Conv3D VAE + 3D Axial RoPE** to run **Chroma1-HD (Scaled-FP8, zero CLIP-L)**, **FLUX.1 Krea-2 (NVFP4 + verified LoRA/LoKr & swappable Qwen3-4B encoder)**, **Wan 2.1 1.3B (T2V / I2V Video)**, **FLUX.1 Dev/Schnell**, **Qwen-Image**, **SD 3.5**, **SDXL (incl. Pony / Illustrious / NoobAI v-pred + Zero-Terminal-SNR + CLIP Skip 1-4)**, and **SD 1.5** with **0 MB residual VRAM leaks**.

---

## Architecture Overview

```mermaid
flowchart TB
    UI["Embedded Dark-Mode Studio UI (HTML5 + Vanilla ES2022)"] <-->|HTTP/1.1 + 10Hz RFC-6455 WebSocket| Server["Scratch epoll HTTP/WS Server & PNG/DEFLATE Encoder"]
    Server --> Engine["3-Stage Isolated Execution Engine (Zero Cross-Stage VRAM Coexistence)"]

    subgraph Engine["3-Stage Isolated Execution Engine"]
      direction LR
      S1["Stage 1: Text Encode\n(CLIP-L/G, UMT5-XXL, T5-XXL, Qwen2.5-VL)\n+ Host RAM Embedding Cache"] -->|"vram.reset_stage()"| S2["Stage 2: Denoise\n(Pinned + Ping-Pong Streamed\nWan 3D DiT / MMDiT / UNet + TeaCache)"]
      S2 -->|"vram.reset_stage()"| S3["Stage 3: Tiled 2D / Causal 3D VAE\n(Spatial Tiling + Temporal Cache,\nZero Cross-Stage Coexistence)"]
    end

    Engine --> Kernels["Native Multi-Arch CUDA Kernels (sm_75 / sm_86 / sm_89 / sm_120)"]
    subgraph Kernels["Native Multi-Arch CUDA Kernels"]
      K1["Fused Q4_K/Q5_K/Q6_K/Q8_0/FP8\nTensor Core WMMA GEMM"]
      K2["SRAM-Tiled Online-Softmax\nFlashAttention-2 (O(N) Mem)"]
      K3["Fused LayerNorm/RMSNorm/GroupNorm\n+ AdaLN + 3D RoPE + Implicit-IM2COL Conv2d"]
    end
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for a deep dive into `VramArena`, `PingPongStreamer`, and Tensor Core kernel design.

---

## Build & Quickstart

### Prerequisites
- Linux (x86_64) with NVIDIA Driver & CUDA Toolkit (`nvcc >= 12.0`)
- CMake `>= 3.24` and a C++20 compiler (`g++ >= 11` or `clang++ >= 15`)

### Compile in Release Mode
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
ctest --test-dir build --output-on-failure
```

### Launch the Studio Web UI & A1111-Compatible REST Server
```bash
./build/betterdiff --models-dir /path/to/models --port 7860 --idle-unload-sec 300
```
Open `http://localhost:7860` in your browser. Includes **Txt2Img / Img2Img / Canvas Brush Inpainting / Video (Wan 2.1 T2V & I2V)** tabs, **Draggable 2-Column Studio Resizer (`#colResizer`)**, **Strict Companion Subtype Filtering (`models/vae/`, `models/encoders/`)**, **Krea-2 Encoder Prompt Mode (`Default` / `Direct` / `Raw` / `Custom`)**, **CLIP Skip (`1-4`)**, **v-prediction + Zero-Terminal-SNR (`ZTSNR`)**, **1-Click Hires.Fix**, **Quantization (`Auto` / `FP16` / `FP8` / `Q4_K`)**, **4-Step Turbo Preset**, **CFG-Zero**, **TeaCache**, **Verified Multi-LoRA & LoKr** (`0 MB` VRAM host fusion), live 10 Hz GPU/VRAM telemetry, instant mid-step **Interrupt**, `.bdq` cache cleanup, and one-click **Unload / Purge VRAM**.

### Headless CLI Generation
```bash
./build/betterdiff \
  --model /path/to/sdxl_q4_k.gguf \
  --vae /path/to/sdxl_vae.safetensors \
  -p "cinematic alpine peaks at sunrise, dramatic clouds, 8k" \
  -W 1024 -H 1024 --steps 20 --cfg 7.0 --sampler euler --seed 42 \
  --teacache -o output.png
```

---

## Verified Hardware Benchmarks (RTX 3050 4 GB Laptop GPU, `sm_86`)

All benchmarks below were measured natively on an **NVIDIA GeForce RTX 3050 Laptop GPU** (`sm_86`, 3,770 MiB usable VRAM, 16 GB System RAM, CUDA 12.2, Release build with `--use_fast_math -O3`) using identical checkpoints, prompts, seeds (`42`), steps (`20`), CFG (`7.0`), and `Euler` sampler.

> **Raw Data & Reproducibility**: Full machine-readable JSON timings, per-stage breakdowns (`Stage1`/`Stage2`/`Stage3`), peak arena footprints, and reproduction commands are available in [`benchmarks/results_rtx3050_4gb.json`](benchmarks/results_rtx3050_4gb.json) and [`benchmarks/README.md`](benchmarks/README.md).

### 1. Head-to-Head Engine Comparison: BetterDiffusion vs ComfyUI vs Automatic1111

| Workload (`20 steps, CFG 7.0, Euler`) | **BetterDiffusion v2.0** (Exact 20 Steps) | **BetterDiffusion v2.0** (`--teacache --cfg-zero`) | **ComfyUI** (`--lowvram`) | **Automatic1111** (`--lowvram`) |
| :--- | :---: | :---: | :---: | :---: |
| **SD 1.5 FP16 (`512x512`)** — Cold CLI | **`10.50s`** (`3.35 it/s` step) | **`4.83s`** (`4.89s` TeaCache only) | `13.88s` (`4.63s` warm) | `25.27s` (`19.51s` warm) |
| **SD 1.5 FP16 (`768x768`)** — Cold CLI | **`19.02s`** (`1.25 it/s`) | **`11.02s`** (`2.49 it/s`) | `14.07s` (`12.84s` warm) | `34.05s` (`33.37s` warm) |
| **SD 1.5 FP16 (`1024x1024`)** — Cold CLI | **`38.57s`** (`0.60 it/s`) | **`21.36s`** (`1.23 it/s`) | `26.73s` (`25.42s` warm) | **OOM Crash** (`HTTP 500`) |
| **SDXL 1.0 Base (`6.94 GB`, `1024x1024`)** — Auto-FP8 (`.bdq`) | **`51.90s`** (`2,947 MB` Arena) | **`31.34s`** (**`17.16s`** 4-step `Euler a`) | `68.73s` | **Stalled / OOM** (`32 GiB` RAM+Swap) |
| **SDXL 1.0 Base (`6.94 GB`, `1024x1024`)** — `--quant q4_k` | — | **`31.97s`** warm / `36.49s` cold (**`2,045 MB`** Arena) | `68.73s` | **Stalled / OOM** |
| **Krea-2 NVFP4 (`768x768`, 8 steps, CFG 1.0)** — v4.0 (`STACK:0` + 2D VAE) | **`79.94s`** (`3,029 MB` Arena, VAE `1.59s`) | — | — | — |
| **Krea-2 NVFP4 + LoRA / LoKr (`768x768`, 8 steps, 256 layers)** — v4.0 | **`83.09s` LoRA / `101.63s` LoKr** (`MAE 16.25` / `43.56`) | — | — | — |
| **Chroma1-HD FP8-Scaled (`8.6 GB`, `768x768`, 16 steps, CFG 4.0)** — v4.0 | **`227.70s`** (`2,811 MB` Arena, zero CLIP-L) | — | — | — |
| **Wan 2.1 T2V 1.3B (`832x480`, 17f @ 16 FPS)** — Auto-FP8 (v3.0) | **`275.97s`** (`3,005 MB` Arena) | **`206.94s`** (`3,007 MB` Arena) | — | — |
| **Peak Arena / GPU VRAM (`nvidia-smi`)** | `1,800 – 3,210 MB` (flat cap) | `1,800 – 3,007 MB` (flat cap) | `2,476 – 3,148 MiB` | `1,764 – 3,702 MiB` (OOM @ 1024) |
| **Idle / Post-Unload GPU VRAM** | **`4 MiB` (~0 MB leak)** | **`4 MiB` (~0 MB leak)** | `2,698 – 3,146 MiB` held | `172 – 176 MiB` held |
| **Total Runtime Install Size** | **`23 MB`** (1 binary, 0 deps) | **`23 MB`** (1 binary, 0 deps) | `6.5 GB` (Python + PyTorch) | `5.3 GB` (Python + PyTorch) |

> **Key Low-VRAM Takeaways on 4 GB GPUs (v4.0):**
> - **Zero-Spill Ampere PTX GEMM (`STACK:0`) & 21.5x Faster Wan 2.1 VAE**: Eliminating a 64-byte register spill in `FusedQuantAmpereGemmKernel` (`BM=128, BN=64`, register-only IEEE-754 NVFP4 decode, `REG:92-96`, `STACK:0`, `SHARED:30720`) plus async `PingPongStreamer` + GPU NVFP4 unswizzling cut Krea-2 Stage 2 from `292.6s` to **`75.8s`**, while the `T=1` 2D VAE fast-path + tiled mid-attention slashed Krea-2 Stage 3 from `34.2s` to **`1.59s`** (**`79.94s`** total).
> - **Native Chroma1-HD (`8.6 GB`, `768x768`, Zero CLIP-L)** & **Verified LoRA / LoKr**: Dedicated `chroma_pipeline.cu` with Approximator timestep-to-modulation MLP and FP32 residual guards runs `Chroma1-HD` Scaled-FP8 in **`2,811 MB`** Arena; runtime LoRA (`MAE=16.25/255`) and Kronecker LoKr (`MAE=43.56/255`) adapt 256 Krea-2 layers, alongside a swappable Qwen3-4B encoder with `--raw-prompt` (`MAE=25.07/255`) / `--system-prompt`.
> - **2.87x faster cold CLI than ComfyUI** and **5.23x faster than Automatic1111** on SD 1.5 `512x512` (`4.83s`), plus **`21.36s`** at `1024x1024` (beating even ComfyUI's `26.73s` cold start).
> - **2.19x faster than ComfyUI on full `6.94 GB` SDXL 1.0 Base (`31.34s`)**: Auto-Quant (`FP8` -> `2.4 GB` `.bdq` cache / `Q4_K` -> `1.6 GB` `.bdq` cache) + 3-cycle bit-shift FP8 decode + **CUDA Graph step replay** eliminates PCIe streaming stalls during SDXL denoising and fits `1024x1024` SDXL inside a **`2,045 MB` Q4_K / `2,947 MB` FP8** arena (and **`35.50s`** for 8-step `1024x1024` in v4.0).
> - **End-to-End Studio Workflows**: SD 1.5 `img2img` (`512x512`, `denoise=0.65`) completes in **`9.10s`** using our scratch GPU KL-VAE Encoder, and `1-Click Hires.Fix` (`512 -> 768`) completes in **`19.92s`**.
> - **4 GB VRAM Video Generation (`Wan 2.1 1.3B`)**: Strict 3-stage isolation (`UMT5-XXL Q4_K_M` -> 30-block `Wan2.1` 3D DiT in Auto-FP8 -> chunked `Causal Conv3D` VAE) generates sharp `832x480` 17-frame MP4 clips in **`275.97s`** (exact UniPC, `3,005 MB` Peak Arena) or **`206.94s`** (`--teacache --cfg-zero`, `3,007 MB` Peak Arena) with zero swap on 16 GB system RAM.
> - **Zero Residual VRAM Leak & Zero External Files Required**: `POST /api/unload` and `SIGINT` restore GPU memory to **`4 MiB`** (`0 B` leaked in CTest), and embedded `clip_bpe_embedded.zlib` tokenizes prompts without external `vocab.json`/`merges.txt`.

### 2. Native Scratch CUDA Kernel Throughput & FP64 Numerical Parity

| Kernel (`sm_86`, Zero cuBLAS / Zero cuDNN) | Dimensions | Latency | Throughput | Weight / Arena Footprint | CPU FP64 Parity (`max_abs_err`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `FP16` WMMA GEMM (Double-Buffered `128x64x32`) | `1024 x 3072 x 3072` | **`1.72 ms`** | **`11.25 TFLOPS`** | `18.00 MB` | `9.68e-4` |
| Fused `Q8_0` WMMA GEMM | `1024 x 3072 x 3072` | **`2.00 ms`** | **`9.66 TFLOPS`** | `9.56 MB` (-46.9%) | `2.93e-4` |
| Fused `FP8_E4M3` WMMA GEMM | `1024 x 3072 x 3072` | **`2.21 ms`** | **`8.73 TFLOPS`** | `9.00 MB` (-50.0%) | `2.11e-5` |
| Fused `Q4_K` WMMA GEMM | `1024 x 3072 x 3072` | **`2.74 ms`** | **`7.06 TFLOPS`** | `5.06 MB` (-71.9%) | `3.91e-4` |
| Fused `Q6_K` WMMA GEMM | `1024 x 3072 x 3072` | **`2.87 ms`** | **`6.73 TFLOPS`** | `7.38 MB` (-59.0%) | `2.22e-4` |
| Fused `Q5_K` WMMA GEMM | `1024 x 3072 x 3072` | **`3.12 ms`** | **`6.20 TFLOPS`** | `6.19 MB` (-65.6%) | `3.03e-4` |
| Ampere FlashAttention-2 v2 (`mma.sync` + `cp.async`) | `N=1024, H=20, D=64` | **`0.65 ms`** | **`8.26 TFLOPS`** | `O(N)` SRAM-tiled | `2.25e-5` |
| Ampere FlashAttention-2 v2 (`mma.sync` + `cp.async`) | `N=1024, H=24, D=128` | **`3.18 ms`** | **`4.05 TFLOPS`** | `O(N)` SRAM-tiled | `2.61e-5` |
| Ampere FlashAttention-2 v2 (`mma.sync`, FP16) | `B=2, N=4096, H=8, D=40` | **`6.75 ms`** | **`6.36 TFLOPS`** | `O(N)` SRAM-tiled | `2.41e-5` |
| Scaled `FP8_E4M3` GEMM & Conv2d (`input_scale=0.03125`) | Parity vs FP64 | — | — | -50.0% VRAM | `9.60e-4` / `7.75e-7` |

### 3. End-to-End 3-Stage Lifecycle Verification (`test_lifecycle_and_ping_pong`)
- **Single-Slab `VramArena`**: `cudaMalloc` call count = **`1`** across multi-image generations (`0` allocations inside denoising loops); peak arena = **`323 MB`** (strictly under the `3.60 GB` ceiling).
- **Zero-Leak Reclamation**: Pre-load `cudaMemGetInfo` baseline (`3,870,490,624 B`) restored **byte-for-byte (`0 B` leaked)** after `POST /api/unload`, `CudaContext` teardown, and child-process `SIGINT`, with seamless model reload and generation verified immediately after `/api/unload`.
- **TeaCache & Prompt Cache**: Adaptive step skipping (`6 / 10` steps on synthetic FLUX.1, `10 / 20` steps on real SD 1.5, `8 / 20` steps on real SDXL) and `0.0 ms` Stage 1 `PromptEmbeddingCache` hit verified on warm runs.

---

## CLI Flags & REST API Reference

| Flag / Endpoint | Description |
| :--- | :--- |
| `--model, -m <path>` | Primary `.gguf` or `.safetensors` diffusion checkpoint |
| `--vae / --clip-l / --clip-g / --t5xxl / --umt5 / --qwen-vl` | Optional external VAE, T5-XXL / UMT5-XXL, Qwen2.5-VL / Qwen3-4B, or CLIP encoders |
| `--raw-prompt` / `--system-prompt <text>` | Bypass or customize the Krea-2 / Qwen text encoder system prompt wrapper |
| `--v-pred` / `--ztsnr` | Force v-prediction sampling / Zero-Terminal-SNR schedule |
| `--frames <n> --fps <n> --shift <f>` | Video frames (`17`), export FPS (`16`), and FlowMatch shift (`5.0`) for Wan 2.1 |
| `--out-video <file.mp4>` | Save headless Wan 2.1 video output as H.264 MP4 (via `ffmpeg`) |
| `--lora <path[:str]> [--lora ...]` | Repeatable Multi-LoRA host fusion (`0 MB` extra VRAM) |
| `--quant <auto\|fp16\|fp8\|q4_k>` | On-the-fly quantization & `.bdq` mmap disk caching (default `auto`) |
| `--cfg-zero` | Drop unconditional pass on final 25% steps (~1.3x speedup) |
| `--init-image / --mask-image / --denoise` | GPU KL-VAE `img2img` & mask inpainting (`0..1` denoise strength) |
| `--hires-fix [--hires-scale --hires-steps]` | 2-pass Hires.Fix upscaling (`--hires-denoise` configurable) |
| `--sampler <name>` | `Euler`, `Euler a`, `DPM++ 2M Karras`, `DPM++ 2M SDE`, `UniPC`, `FlowMatch Euler`, `LCM` |
| `--models-dir <dir> --port <p>` | Launch Studio UI scanning `<dir>` on port `<p>` |
| `--teacache --teacache-thresh <f>` | Enable adaptive residual step skipping (default `0.16`) |
| `--idle-unload-sec <sec>` | Auto-unmap files & purge VRAM slab after idle (`300`s) |
| `--vram-reserve-mb <mb>` | OS compositor VRAM safety buffer (default `350` MB) |
| `POST /sdapi/v1/txt2img` & `/img2img` | Automatic1111-compatible JSON generation endpoints |
| `GET /sdapi/v1/sd-models` | Automatic1111-compatible checkpoint discovery |
| `POST /api/unload` | Instant model unload & byte-for-byte VRAM reclamation |
| `POST /api/interrupt` | Mid-step generation abort with clean arena rewind |

---

## License
Released under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for kernel parity & formatting guidelines.
