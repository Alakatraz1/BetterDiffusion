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

## Verified Hardware Benchmarks (RTX 3050 4 GB Laptop GPU)

*(Benchmark suite execution in progress — verified table will be populated upon Phase 2 completion.)*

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
