# BetterDiffusion Models Folder

Drop your downloaded `.safetensors` or `.gguf` model files into the folders below, then click **Rescan** in the BetterDiffusion Studio UI (or restart `./start.sh`):

- **`models/checkpoints/`** — Image diffusion checkpoints (`SD 1.5`, `SDXL`, `FLUX.1/2`, `SD 3.5`, `Qwen-Image`).
  - For SD 1.5 / SDXL checkpoints, optional CLIP `vocab.json` / `merges.txt` (or `tokenizer.json`) can sit alongside them in `models/checkpoints/`, though OpenAI CLIP BPE is already embedded.
- **`models/video/`** — Video diffusion checkpoints (`Wan 2.1` T2V / I2V `.safetensors` or `.gguf`).
- **`models/vae/`** — Standalone VAE files for Image (`ae.safetensors`, SDXL VAE) and Video (`wan_2.1_vae.safetensors`).
- **`models/encoders/`** — Companion text encoders & tokenizers (`clip_l`, `clip_g`, `t5xxl`, `umt5-xxl-encoder-*.gguf`, `spiece.model`, `qwen_vl`).
- **`models/loras/`** — LoRA / LoKr adapter `.safetensors` files (fused on host RAM with 0 MB extra VRAM).

> Note: Model weight files (`*.safetensors`, `*.gguf`, `*.ckpt`, `*.model`, etc.) are automatically ignored by `.gitignore`.
