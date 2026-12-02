# BetterDiffusion (`betterdiff`)

**A Hardware-Native C++20/CUDA Diffusion Inference Engine & Zero-Bloat Studio for Consumer GPUs**

[![License: MIT](https://img.shields.io/badge/License-MIT-orange.svg)](LICENSE)
[![Standard: C++20 / CUDA](https://img.shields.io/badge/C%2B%2B-20%20%7C%20CUDA-76B900.svg)](CMakeLists.txt)

`betterdiff` is a complete local image generation engine and embedded Automatic1111-style web studio written **100% from scratch in C++20 and CUDA C++**. It has **zero Python, zero PyTorch, zero Gradio, zero Node.js, and zero external tensor/image/HTTP library dependencies**, compiling into a single self-contained executable.

Engineered specifically for **4 GB to 8 GB VRAM consumer NVIDIA GPUs** (Turing `sm_75`, Ampere `sm_86`, Ada `sm_89`, Blackwell `sm_120`), `betterdiff` combines deterministic single-slab VRAM management, strict 3-stage pipeline isolation, double-buffered asynchronous PCIe weight streaming, and custom Tensor Core WMMA kernels to run **FLUX.1 / FLUX.2**, **Qwen-Image**, **SD 3.5**, **SDXL**, and **SD 1.5** at peak hardware saturation with **0 MB residual VRAM leaks**.

---

## Architecture Overview

```mermaid
flowchart TB
    UI["Embedded Dark-Mode Studio UI (HTML5 + Vanilla ES2022)"] <-->|HTTP/1.1 + 10Hz RFC-6455 WebSocket| Server["Scratch epoll HTTP/WS Server & PNG/DEFLATE Encoder"]
    Server --> Engine["3-Stage Isolated Execution Engine (Zero Cross-Stage VRAM Coexistence)"]

    subgraph Engine["3-Stage Isolated Execution Engine"]
      direction LR
      S1["Stage 1: Text Encode\n(CLIP-L/G, T5-XXL, Qwen2.5-VL)\n+ Host RAM Embedding Cache"] -->|"vram.reset_stage()"| S2["Stage 2: Denoise\n(Pinned + Ping-Pong Streamed\nMMDiT / UNet + TeaCache)"]
      S2 -->|"vram.reset_stage()"| S3["Stage 3: Spatial Tiled VAE\n(512x512 Tiles, 64px Feather,\n< 600 MB Peak VRAM)"]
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
Open `http://localhost:7860` in your browser. Includes live 10 Hz GPU/VRAM/PCIe WebSocket telemetry, live latent canvas previews, Turbo Cache (**TeaCache**), Zero-VRAM Host LoRA fusion, instant mid-step **Interrupt**, and one-click **Unload / Purge VRAM**.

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

| Workload (`20 steps, CFG 7.0, Euler`) | **BetterDiffusion** (Exact 20 Steps) | **BetterDiffusion + TeaCache** (`0.16`) | **ComfyUI** (`--lowvram`) | **Automatic1111** (`--lowvram`) |
| :--- | :---: | :---: | :---: | :---: |
| **SD 1.5 FP16 (`512x512`)** — Cold / Warm | **`9.25s`** / `8.97s` | **`5.62s`** / **`5.29s`** | `13.88s` / `4.63s` | `25.27s` / `19.51s` |
| **SD 1.5 FP16 (`768x768`)** — Cold / Warm | `26.06s` / `25.92s` | **`14.94s`** / `14.61s` | `14.07s` / `12.84s` | `34.05s` / `33.37s` (`3,702 MiB`) |
| **SD 1.5 FP16 (`1024x1024`)** — Cold / Warm | `61.72s` / `61.05s` | `34.63s` / `33.09s` | `26.73s` / `25.42s` | **OOM Crash** (`HTTP 500`) |
| **SDXL 1.0 Base (`6.94 GB`, `1024x1024`)** — Cold | **`63.88s`** | **`44.97s`** | `68.73s` | **Stalled / OOM** (`32 GiB` RAM+Swap) |
| **Peak GPU VRAM (`nvidia-smi`)** | `3,422 – 3,432 MiB` (flat cap) | `3,422 – 3,432 MiB` (flat cap) | `2,476 – 3,148 MiB` | `1,764 – 3,702 MiB` (OOM @ 1024) |
| **Idle / Post-Unload GPU VRAM** | **`4 MiB` (~0 MB leak)** | **`4 MiB` (~0 MB leak)** | `2,698 – 3,146 MiB` held | `172 – 176 MiB` held |
| **Total Runtime Install Size** | **`33 MB`** (1 binary, 0 deps) | **`33 MB`** (1 binary, 0 deps) | `6.5 GB` (Python + PyTorch) | `5.3 GB` (Python + PyTorch) |

> **Key Low-VRAM Takeaways on 4 GB GPUs:**
> - **2.5x faster cold start than ComfyUI** and **4.5x faster than Automatic1111** on SD 1.5 `512x512` (with TeaCache); **1.5x faster cold start than ComfyUI** on full `6.94 GB` FP16 SDXL 1.0 Base `1024x1024`.
> - **Zero OOMs & Zero Swap Thrashing**: Strict 3-stage VRAM isolation + double-buffered PCIe Ping-Pong streaming runs `6.94 GB` SDXL and `1024x1024` SD 1.5 cleanly within a flat `3.43 GB` slab, whereas Automatic1111 OOM-crashes on SD 1.5 `1024x1024` and exhausts 32 GiB RAM+Swap on SDXL.
> - **Zero Residual VRAM Leak**: `POST /api/unload` and `SIGINT` restore GPU memory to **`4 MiB`** (byte-exact `cudaMemGetInfo` parity in CTest), compared to ComfyUI retaining up to **`3,146 MiB`** idle.
> - **197x Smaller Footprint**: Ships as a single **`33 MB`** C++20/CUDA executable with embedded Studio Web UI versus **`6.5 GB`** (ComfyUI) and **`5.3 GB`** (Automatic1111).

### 2. Native Scratch CUDA Kernel Throughput & FP64 Numerical Parity

| Kernel (`sm_86`, Zero cuBLAS / Zero cuDNN) | Dimensions | Latency | Throughput | Weight / Arena Footprint | CPU FP64 Parity (`max_abs_err`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `FP16` WMMA GEMM (Double-Buffered `128x64x32`) | `1024 x 3072 x 3072` | **`1.72 ms`** | **`11.25 TFLOPS`** | `18.00 MB` | `9.68e-4` |
| Fused `Q8_0` WMMA GEMM | `1024 x 3072 x 3072` | **`2.00 ms`** | **`9.66 TFLOPS`** | `9.56 MB` (-46.9%) | `2.93e-4` |
| Fused `FP8_E4M3` WMMA GEMM | `1024 x 3072 x 3072` | **`2.21 ms`** | **`8.73 TFLOPS`** | `9.00 MB` (-50.0%) | `2.11e-5` |
| Fused `Q4_K` WMMA GEMM | `1024 x 3072 x 3072` | **`2.74 ms`** | **`7.06 TFLOPS`** | `5.06 MB` (-71.9%) | `3.91e-4` |
| Fused `Q6_K` WMMA GEMM | `1024 x 3072 x 3072` | **`2.87 ms`** | **`6.73 TFLOPS`** | `7.38 MB` (-59.0%) | `2.22e-4` |
| Fused `Q5_K` WMMA GEMM | `1024 x 3072 x 3072` | **`3.12 ms`** | **`6.20 TFLOPS`** | `6.19 MB` (-65.6%) | `3.03e-4` |
| Multi-Warp FlashAttention-2 (`FP16`) | `N=1024, H=20, D=64` | **`1.71 ms`** | **`3.15 TFLOPS`** | `O(N)` SRAM-tiled | `2.23e-5` |
| Multi-Warp FlashAttention-2 (`FP16`) | `N=1024, H=24, D=128` | **`5.13 ms`** | **`2.51 TFLOPS`** | `O(N)` SRAM-tiled | `2.72e-5` |
| Implicit-IM2COL WMMA Conv2d `3x3` (`FP16`) | `256 -> 256, 64x64` | **`0.85 ms`** | **`5.70 TFLOPS`** | `0 B` IM2COL buffer | `2.48e-4` |

### 3. End-to-End 3-Stage Lifecycle Verification (`test_lifecycle_and_ping_pong`)
- **Single-Slab `VramArena`**: `cudaMalloc` call count = **`1`** across multi-image generations (`0` allocations inside denoising loops); peak arena = **`323 MB`** (strictly under the `3.60 GB` ceiling).
- **Zero-Leak Reclamation**: Pre-load `cudaMemGetInfo` baseline (`3,870,490,624 B`) restored **byte-for-byte (`0 B` leaked)** after `POST /api/unload`, `CudaContext` teardown, and child-process `SIGINT`, with seamless model reload and generation verified immediately after `/api/unload`.
- **TeaCache & Prompt Cache**: Adaptive step skipping (`6 / 10` steps on synthetic FLUX.1, `10 / 20` steps on real SD 1.5, `8 / 20` steps on real SDXL) and `0.0 ms` Stage 1 `PromptEmbeddingCache` hit verified on warm runs.

---

## CLI Flags & REST API Reference

| Flag / Endpoint | Description |
| :--- | :--- |
| `--model, -m <path>` | Primary `.gguf` or `.safetensors` diffusion checkpoint |
| `--vae / --clip-l / --clip-g / --t5xxl` | Optional external VAE or text encoder files |
| `--lora <path> --lora-strength <f>` | Zero-VRAM host-fused LoRA adapter & strength |
| `--models-dir <dir> --port <p>` | Launch Studio UI scanning `<dir>` on port `<p>` |
| `--teacache --teacache-thresh <f>` | Enable adaptive residual step skipping (default `0.16`) |
| `--idle-unload-sec <sec>` | Auto-unmap files & purge VRAM slab after idle (`300`s) |
| `--vram-reserve-mb <mb>` | OS compositor VRAM safety buffer (default `350` MB) |
| `POST /sdapi/v1/txt2img` | Automatic1111-compatible JSON generation endpoint |
| `GET /sdapi/v1/sd-models` | Automatic1111-compatible checkpoint discovery |
| `POST /api/unload` | Instant model unload & byte-for-byte VRAM reclamation |
| `POST /api/interrupt` | Mid-step generation abort with clean arena rewind |

---

## License
Released under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for kernel parity & formatting guidelines.
