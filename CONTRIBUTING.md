# Contributing to BetterDiffusion (`betterdiff`)

Thank you for contributing to `betterdiff`! To keep the runtime ultra-fast, self-contained, and rock-solid on 4 GB–8 GB consumer GPUs, all pull requests must adhere to the engineering rules below.

---

## 1. Core Architectural Invariants

1. **Zero External Runtime Dependencies**:
   - Do **not** introduce Python, PyTorch, ONNX Runtime, OpenSSL, zlib, libpng, Boost, or external tensor libraries. Everything must compile into the single `betterdiff` executable using standard C++20 and the CUDA Toolkit (`nvcc` + `cudart`).
2. **Zero-Compute CPU Rule**:
   - Never add CPU fallback loops for neural network matrix multiplications or convolutions. All diffusion math runs on NVIDIA Tensor Cores / CUDA cores; the CPU acts strictly as an asynchronous DMA, tokenization, HTTP/WebSocket, and PNG encoding orchestrator.
3. **Zero `cudaMalloc` Inside Denoising Loops**:
   - All stage buffers must sub-allocate from `betterdiff::core::VramArena` (`alloc`, `mark`, `rollback`, `reset_stage`).
4. **Repository Hygiene**:
   - Never commit `.gguf`, `.safetensors`, `.png`, Python virtual environments, or benchmark sandboxes inside this repository. Keep external comparative benchmarks isolated in `/tmp/betterdiff_bench_sandbox/`.

---

## 2. Code Style & Formatting

We enforce Google-based C++20 / CUDA formatting (100-column limit, 2-space indent) defined in `.clang-format`.

Before submitting a PR, verify formatting across all headers, sources, and tests:

```bash
find include/betterdiff src tests \
  \( -name '*.hpp' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.cu' \) \
  -print0 | xargs -0 clang-format --dry-run --Werror
```

To auto-format in place:

```bash
find include/betterdiff src tests \
  \( -name '*.hpp' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.cu' \) \
  -print0 | xargs -0 clang-format -i
```

---

## 3. Building & Running Verification Tests

Compile in `Release` mode and run the full CTest verification suite:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j $(nproc)
ctest --test-dir build --output-on-failure -V
```

### Mandatory Test Gates for Kernel or Pipeline Changes
- **`test_formats_tokenizers_png`**: Validates GGUF v2/v3 & Safetensors `mmap` parsers, architecture auto-detection, BPE & SentencePiece Viterbi tokenizers, RFC-6455 WebSocket handshake, and DEFLATE/PNG chunk integrity.
- **`test_cuda_kernels_parity`**: Every quantized GEMM (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `FP8_E4M3`), FlashAttention-2 (`D = 40, 64, 128`, causal & bidirectional), and Implicit-IM2COL WMMA Conv2d kernel must maintain **`max_abs_err < 1e-2`** against FP64-accumulated CPU reference implementations.
- **`test_lifecycle_and_ping_pong`**: Verifies 3-stage ping-pong execution within a strict 3.6 GB VRAM ceiling, `cudaMalloc` call count == 1 across multi-image runs, and byte-for-byte `cudaMemGetInfo` VRAM restoration after `POST /api/unload` and `SIGINT`.
