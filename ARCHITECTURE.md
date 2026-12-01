# BetterDiffusion (`betterdiff`) — Systems & CUDA Architecture

`betterdiff` is a hardware-native C++20/CUDA diffusion inference engine built from scratch without Python, PyTorch, ONNX, or external tensor libraries. Every layer—from zero-copy binary model parsing (`.gguf` and `.safetensors`) to warp-tiled Tensor Core WMMA kernels and an `epoll` HTTP/1.1 + RFC-6455 WebSocket studio server—is compiled into a single self-contained binary.

---

## 1. Memory Hierarchy & Deterministic Zero-Leak Arenas

```mermaid
flowchart LR
    NVMe["NVMe Disk (.gguf / .safetensors)"] -->|Zero-Copy mmap| HostMap["OS Page Cache"]
    HostMap -->|Host LoRA Fusion + Staging| Pinned["PinnedHostArena (cudaHostAlloc WriteCombined)"]
    Pinned -->|stream_h2d cudaMemcpyAsync| PingPong["VramArena Master Slab (Single cudaMalloc)"]

    subgraph PingPong["VramArena Master Slab (Single cudaMalloc)"]
      direction TB
      Res["Permanently Pinned Blocks (0 .. K-1)"]
      SlotA["Ping-Pong Slot_A"]
      SlotB["Ping-Pong Slot_B"]
      Scratch["Stage Activation Scratchpad (O(1) mark/rollback)"]
    end
```

### `VramArena` (`include/betterdiff/core/arena.hpp`)
- Queries physical free GPU memory via `cudaMemGetInfo`, subtracts a strict **350 MB OS compositor safety reserve** (configurable via `--vram-reserve-mb`), and performs **one single `cudaMalloc`** for the active model session.
- All resident weights, double-buffered ping-pong slots, and activation tensors sub-allocate deterministically via 256-byte aligned pointer bumps (`alloc`, `mark`, `rollback`, `reset_stage`).
- **Zero `cudaMalloc` or `cudaFree` calls occur inside the denoising loop**, eliminating CUDA driver page-table thrashing and fragmentation.
- Calling `POST /api/unload`, clicking **Unload / Purge VRAM**, hitting `--idle-unload-sec` (default 300s), or sending `SIGINT`/`SIGTERM` invokes `LifecycleManager::unload_and_purge()`, releasing the master slab and restoring `cudaMemGetInfo` byte-for-byte to pre-load baseline.

---

## 2. Strict 3-Stage Pipeline Isolation

To run 12B–20B parameter architectures (FLUX.1/2, Qwen-Image, SD 3.5, SDXL) on **4 GB to 8 GB consumer GPUs** without OOM crashes, `PipelineBase::execute()` enforces zero cross-stage VRAM coexistence:

1. **Stage 1 — Text Encoding (`run_stage1_encode`)**:
   - Checks `PromptEmbeddingCache` in host RAM keyed by `(model, prompt, negative_prompt, clip_skip)`. Cache hits complete Stage 1 in **0.0 ms**.
   - On cache miss, streams CLIP-L, OpenCLIP-G, T5-XXL, or Qwen2.5-VL encoder layers sequentially through `VramArena`, copies the compact (~2–16 MB) prompt conditioning to host RAM, and executes `vram_.reset_stage()`—wiping **100%** of text encoder weights from VRAM.
2. **Stage 2 — Diffusion Denoising (`run_stage2_denoise`)**:
   - Reclaims 100% of `VramArena` for the DiT or UNet backbone.
   - Permanently pins blocks `0 .. K-1` in VRAM up to available budget and streams tail blocks `K .. N-1` over PCIe via `PingPongStreamer`.
   - Copies final denoised latents (~64–256 KB) to host RAM and wipes 100% of backbone weights from VRAM.
3. **Stage 3 — Spatial Tiled VAE Decode (`run_stage3_tiled_vae`)**:
   - Loads the compact VAE decoder (~160 MB) into `VramArena` and decodes latents in overlapping `64x64` latent tiles (`512x512` pixel tiles with `64 px` 2D linear/feather blending), guaranteeing `< 600 MB` peak VRAM even at `1024x1024`–`2048x2048` resolutions.

---

## 3. Asynchronous PCIe Ping-Pong Streaming (`ping_pong_streamer.cuh`)

```mermaid
sequenceDiagram
    participant H2D as stream_h2d (DMA)
    participant Ev as CUDA Fast Events
    participant Comp as stream_compute (SMs)

    H2D->>Ev: cudaMemcpyAsync(Block K -> Slot_A) + Record(ready_A)
    H2D->>Ev: cudaMemcpyAsync(Block K+1 -> Slot_B) + Record(ready_B)
    Ev->>Comp: StreamWaitEvent(ready_A)
    Comp->>Comp: Execute Fused Dequant-WMMA Kernels (Block K in Slot_A)
    Comp->>Ev: Record(free_A)
    Ev->>Comp: StreamWaitEvent(ready_B)
    par Overlap Compute & PCIe DMA
      Comp->>Comp: Execute Block K+1 in Slot_B
    and
      Ev->>H2D: StreamWaitEvent(free_A)
      H2D->>Ev: cudaMemcpyAsync(Block K+2 -> Slot_A) + Record(ready_A)
    end
```

- Uses non-blocking CUDA streams (`stream_compute` at highest hardware priority, `stream_h2d` for H2D prefetch, `stream_d2h` for live WebSocket latent previews).
-Synchronizes strictly on the GPU command processor via `cudaEventCreateWithFlags(..., cudaEventDisableTiming)` + `cudaStreamWaitEvent`, avoiding host-blocking `cudaDeviceSynchronize()` stalls between transformer blocks.
- **Zero-VRAM Host LoRA Fusion**: Low-rank adapters (`W' = W + scale * (up @ down)`) are fused into weight blocks on physical-core-pinned worker threads (`ThreadPool`) during host staging, consuming **0 bytes of additional VRAM**.

---

## 4. Custom Hardware-Native CUDA Kernels (`src/cuda/`)

- **Fused Dequantization + Tensor Core WMMA GEMM (`kernels_quant.cu`)**:
  - Supports GGUF (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q4_0`, `Q5_0`), `FP8_E4M3`, `FP16`, `BF16`, and `FP32`.
  - Compressed weights remain quantized across PCIe and in global VRAM, reducing memory bandwidth pressure by **50%–72%**.
  - Inside `FusedQuantWmmaGemmKernel` (`BM=64, BN=64, BK=32`, 4 warps/CTA), threads cooperatively decode 32-element sub-blocks in registers into bank-conflict-free shared memory (`LD_SMEM = 40`) immediately before `nvcuda::wmma::mma_sync` (`16x16x16` Tensor Core instructions with FP32 accumulation and fused SiLU/GELU/QuickGELU epilogues).
  - Small-batch projections (`M <= 8`, e.g., AdaLN modulation MLPs) automatically dispatch to a warp-per-row vectorized `FusedQuantGemvKernel` with `__shfl_down_sync` reductions.
- **Tiled FlashAttention-2 (`kernels_attention.cu`)**:
  - Warp-specialized (`Br=16, Bc=16`) SRAM-tiled online-softmax Tensor Core kernel supporting Self-Attention, Cross-Attention, Grouped-Query Attention (GQA), and Joint Multimodal Attention (MMDiT) directly on token-packed `[B, N, H, D]` tensors without global transpose passes and with strictly $O(N)$ memory complexity.
- **Implicit-IM2COL Tensor Core Conv2d (`kernels_vae.cu`)**:
  - Computes `1x1`, `2x2`, and `3x3` NCHW convolutions on Tensor Cores by gathering spatial neighborhoods on the fly into `smem_A` with **0 bytes of global IM2COL buffer overhead**, paired with exact power-of-two dynamic exponent scaling in Stage 3 to prevent IEEE FP16 overflow (`> 65504`) on unfixed SDXL 1.0 Base VAEs.
- **TeaCache Adaptive Step Skipping (`teacache.cu`)**:
  - Tracks polynomial-calibrated relative $L_1$ drift of modulated timestep embeddings across steps and reuses cached VRAM velocity/noise predictions when below threshold, cutting denoising wall-clock latency by **30%–45%**.
