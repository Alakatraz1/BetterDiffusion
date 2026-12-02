# BetterDiffusion Benchmarks & Raw Data

Machine-readable raw benchmark data is stored in [`results_rtx3050_4gb.json`](results_rtx3050_4gb.json) for both human inspection and automated agent analysis.

## Reproducing Locally

1. **Build in Release mode & verify numerical parity / zero-leak tests:**
   ```bash
   cmake -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j $(nproc)
   ctest --test-dir build --output-on-failure
   ```

2. **Run end-to-end SD 1.5 & SDXL timings (exact + TeaCache):**
   ```bash
   PROMPT="cinematic alpine valley at golden hour, volumetric sunlight, crisp details, 8k"
   NEG="blurry, watermark, low quality, deformed"

   # SD 1.5 512x512 (Exact & TeaCache)
   ./build/betterdiff -m models/checkpoints/v1-5-pruned-emaonly-fp16.safetensors \
     -p "$PROMPT" -n "$NEG" -W 512 -H 512 --steps 20 --cfg 7.0 --sampler euler -s 42 -o out_512.png
   ./build/betterdiff -m models/checkpoints/v1-5-pruned-emaonly-fp16.safetensors \
     -p "$PROMPT" -n "$NEG" -W 512 -H 512 --steps 20 --cfg 7.0 --sampler euler -s 42 --teacache -o out_512_tc.png

   # SDXL 1.0 Base 1024x1024 (Exact & TeaCache)
   ./build/betterdiff -m models/checkpoints/sd_xl_base_1.0.safetensors \
     -p "$PROMPT" -n "$NEG" -W 1024 -H 1024 --steps 20 --cfg 7.0 --sampler euler -s 42 -o out_sdxl.png
   ./build/betterdiff -m models/checkpoints/sd_xl_base_1.0.safetensors \
     -p "$PROMPT" -n "$NEG" -W 1024 -H 1024 --steps 20 --cfg 7.0 --sampler euler -s 42 --teacache -o out_sdxl_tc.png
   ```

Each CLI run prints exact per-stage wall-clock latency (`Stage1`, `Stage2`, `Stage3`, `it/s`) and `PeakArena` directly to stdout.
