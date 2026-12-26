# relayvsr-worker

Dual-mode Runpod worker for the RelayVSR 4x upscale (batch 5 finish): ComfyUI + built-in RelayVSR nodes + weights baked in.

- **Pod mode** (`MODE_TO_RUN=pod`, default): boots ComfyUI headless, upscales `PACKS` (HF dataset `inputs/H3_<Name>_Loop.mp4` → `upscaled/H3_<Name>_Loop_2K_1440x2560_raw.mp4`), then **self-deletes the pod** via `DELETE https://api.runpod.io/v2/pods/$RUNPOD_POD_ID` (`RUNPOD_API_KEY` env).
- **Serverless mode** (`MODE_TO_RUN=serverless`): `runpod.serverless.start` handler (fallback).

Env: `MODE_TO_RUN` (pod|serverless), `PACKS` (comma list, default all 5), `HF_TOKEN`, `RUNPOD_API_KEY` (+ `RUNPOD_POD_ID` injected by Runpod).

Image: `ghcr.io/marc23gold/relayvsr-worker:v1` (built by GitHub Actions → GHCR, linux/amd64).

Workflow = same as `upscaleapp._workflow` (Modal): 360x640 input, RelayVSR 4x int8 convrot UNet, 1-step KSampler, VSRDecode (Flash VAE, detail 1.0), single-pass 646 frames — no chunking.
