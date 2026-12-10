# BetterDiffusion v4.0 Benchmarks & Raw Data

Machine-readable raw benchmark data is stored in [`results_rtx3050_4gb.json`](results_rtx3050_4gb.json) for both human inspection and automated agent analysis.

## Reproducing Locally

1. **Build in Release mode & verify numerical parity / zero-leak tests:**
   ```bash
   cmake -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j $(nproc)
   ctest --test-dir build --output-on-failure
   ./build/test_cuda_kernels_parity
   ```

2. **Run end-to-end SD 1.5 & SDXL v2.0 timings:**
   ```bash
   PROMPT="cinematic portrait of a young astronaut inside a sunlit orbital dome, sharp focus, 85mm lens, photorealistic"
   NEG="blurry, low quality, deformed, watermark"

   # SD 1.5 512x512 (Exact & TeaCache + CFG-Zero)
   ./build/betterdiff -m models/checkpoints/v1-5-pruned-emaonly-fp16.safetensors \
     -p "$PROMPT" -n "$NEG" -W 512 -H 512 --steps 20 --cfg 7.0 --sampler Euler -s 42 -o out_512.png
   ./build/betterdiff -m models/checkpoints/v1-5-pruned-emaonly-fp16.safetensors \
     -p "$PROMPT" -n "$NEG" -W 512 -H 512 --steps 20 --cfg 7.0 --sampler Euler -s 42 --teacache --cfg-zero -o out_512_fast.png

   # SDXL 1.0 Base 1024x1024 (Auto-Quant FP8, TeaCache + CFG-Zero, Q4_K, and 4-Step Preset)
   ./build/betterdiff -m models/checkpoints/sd_xl_base_1.0.safetensors --quant fp8 \
     -p "$PROMPT" -n "$NEG" -W 1024 -H 1024 --steps 20 --cfg 7.0 --sampler Euler -s 42 -o out_sdxl_fp8.png
   ./build/betterdiff -m models/checkpoints/sd_xl_base_1.0.safetensors --quant fp8 \
     -p "$PROMPT" -n "$NEG" -W 1024 -H 1024 --steps 20 --cfg 7.0 --sampler Euler -s 42 --teacache --cfg-zero -o out_sdxl_fast.png
   ./build/betterdiff -m models/checkpoints/sd_xl_base_1.0.safetensors --quant q4_k \
     -p "$PROMPT" -n "$NEG" -W 1024 -H 1024 --steps 20 --cfg 7.0 --sampler Euler -s 42 --teacache --cfg-zero -o out_sdxl_q4k.png
   ./build/betterdiff -m models/checkpoints/sd_xl_base_1.0.safetensors --quant fp8 \
     -p "$PROMPT" -n "$NEG" -W 1024 -H 1024 --steps 4 --cfg 1.8 --sampler "Euler a" -s 42 -o out_sdxl_4step.png

   # img2img & 1-Click Hires.Fix (512 -> 768)
   ./build/betterdiff -m models/checkpoints/v1-5-pruned-emaonly-fp16.safetensors \
     --init-image out_512.png --denoise 0.65 -p "cyberpunk neon astronaut" -s 77 -o out_img2img.png
   ./build/betterdiff -m models/checkpoints/v1-5-pruned-emaonly-fp16.safetensors \
     -p "$PROMPT" -n "$NEG" -W 512 -H 512 --steps 16 --hires-fix --hires-scale 1.5 --hires-steps 10 --hires-denoise 0.5 -s 42 -o out_hires.png

   # Wan 2.1 1.3B Text-to-Video (832x480, 17 frames @ 16 FPS, 4 GB VRAM)
   ./build/betterdiff -m /path/to/wan2.1_t2v_1.3B_fp16.safetensors \
     --umt5 /path/to/umt5-xxl-encoder-Q4_K_M.gguf \
     --vae /path/to/wan_2.1_vae.safetensors \
     -p "A cinematic drone shot gliding over misty emerald pine mountains at sunrise, golden sunbeams, crisp foliage" \
     -n "blurry, static, worst quality, low quality" \
     -W 832 -H 480 --frames 17 --fps 16 --steps 20 --cfg 5.0 --shift 5.0 \
     --sampler UniPC --quant auto -s 77 --out-video wan_exact.mp4

   # Krea-2 NVFP4 (768x768, 8 steps — Base, LoRA/LoKr, and --raw-prompt)
   ./build/betterdiff -m models/checkpoints/krea2_turbo_nvfp4.safetensors \
     -p "cinematic portrait in soft golden hour light, sharp focus" \
     -W 768 -H 768 --steps 8 --cfg 1.0 -s 42 -o krea2_base.png
   ./build/betterdiff -m models/checkpoints/krea2_turbo_nvfp4.safetensors \
     --lora models/loras/snofs_krea_v1_6.safetensors:1.0 --raw-prompt \
     -p "cinematic portrait in soft golden hour light, sharp focus" \
     -W 768 -H 768 --steps 8 --cfg 1.0 -s 42 -o krea2_lokr.png

   # Chroma1-HD Scaled-FP8 (768x768, 16 steps — Zero CLIP-L required)
   ./build/betterdiff -m models/checkpoints/Chroma1-HD-fp8_scaled_original_hybrid_large.safetensors \
     --t5xxl models/encoders/t5-v1_1-xxl-encoder-Q4_K_M.gguf \
     --vae models/vae/ae.safetensors \
     -p "cinematic portrait of a traveler at twilight, detailed lighting" \
     -W 768 -H 768 --steps 16 --cfg 4.0 -s 42 -o chroma_out.png
   ```

Each CLI run prints exact per-stage wall-clock latency (`Stage1`, `Stage2`, `Stage3`, `it/s`) and `PeakArena` directly to stdout. Note that `--quant auto` / `fp8` / `q4_k` builds a deterministic quantized mmap cache under `~/.cache/betterdiff/*.bdq` on first load for zero-overhead warm launches.
