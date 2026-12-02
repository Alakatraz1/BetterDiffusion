# BetterDiffusion Models Folder

Drop your downloaded `.safetensors` or `.gguf` model files into the folders below, then click **Refresh** in the BetterDiffusion Studio UI (or restart `./build/betterdiff`):

- **`models/checkpoints/`** — Main diffusion checkpoints (SD 1.5, SDXL, FLUX.1/2, SD 3.5, Qwen-Image).
  - For SD 1.5 / SDXL checkpoints, also place CLIP `vocab.json` and `merges.txt` (or `tokenizer.json`) alongside your checkpoint in `models/checkpoints/` for exact OpenAI CLIP tokenization.
- **`models/loras/`** — LoRA adapter `.safetensors` files (fused on host RAM with 0 MB extra VRAM).
- **`models/vae/`** — Optional standalone VAE `.safetensors` files.
- **`models/encoders/`** — Optional companion text encoders (`clip_l`, `clip_g`, `t5xxl`, `qwen_vl`).

> Note: Model weight files (`*.safetensors`, `*.gguf`, `*.ckpt`, etc.) are automatically ignored by `.gitignore`.
