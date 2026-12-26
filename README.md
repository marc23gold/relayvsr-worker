# relayvsr-worker

Dual-mode Runpod worker for the RelayVSR 4x upscale: ComfyUI + built-in RelayVSR nodes.

- **Pod mode** (`MODE_TO_RUN=pod`, default): boots ComfyUI headless, upscales `PACKS` (HF dataset `inputs/H3_<Name>_Loop.mp4` → `upscaled/H3_<Name>_Loop_2K_1440x2560_raw.mp4`), then **self-deletes the pod** via `DELETE https://api.runpod.io/v2/pods/$RUNPOD_POD_ID` (`RUNPOD_API_KEY` env).
- **CPU mode** (`MODE_TO_RUN=cpu`, image `cpu-v1`): finalize — HF raw 2K + base + loop wav → ffmpeg mux (loop wav AAC 192k 48k) → `qa_gates` (9 checks) → MEGA `/STORY_ROOM/RelayVSR` → `qa/<pack>.json` to HF → self-delete.
- **Serverless mode** (`MODE_TO_RUN=serverless`): `runpod.serverless.start` handler (fallback).

Env: `MODE_TO_RUN` (pod|cpu|serverless), `PACKS` (comma list, default all 5), `HF_TOKEN`, `RUNPOD_API_KEY` (+ `RUNPOD_POD_ID` injected by Runpod), `SPEED_GATE_S` (default 120; 0 disables — abort remaining packs if the first pack's `upscale_s` exceeds it).

Images: `ghcr.io/marc23gold/relayvsr-worker:v2` (GPU; Modal recipe — python:3.12-slim + comfy-cli + torch 2.14.1+cu130, `HF_XET_HIGH_PERFORMANCE=1`, weights fetched at boot from Comfy-Org/RelayVSR) and `:cpu-v1` (CPU finalize). Built by GitHub Actions → GHCR, linux/amd64.

## v2 (2026-12-26) — what changed vs v1

v1 (runpod/pytorch torch 2.13.0+cu129 + ComfyUI master + weights baked) measured **240–245 s/video** on Runpod vs **70–75 s** on Modal with the same workflow (3.3×). v2:

1. Exact Modal `comfy_image.py` stack: `python:3.12-slim` + `comfy install --fast-deps --nvidia` + `comfyui-gguf` + `torch==2.14.1 torchvision torchaudio` from cu130.
2. `HF_XET_HIGH_PERFORMANCE=1` (fast HF transfers — v1 had ~0.6–2.4 MB/s).
3. RelayVSR weights fetched at boot (`ensure_weights()` in `comfy_common.py`) instead of baked → smaller image, less billed pull time.
4. Speed gate (`SPEED_GATE_S`, default 120 s): after pack 1, `{"speed_gate": "pass"|"fail"}`; fail → abort remaining packs (pod self-deletes).
5. Per-pack `comfy_exec_s`: ComfyUI's own "Prompt executed in X seconds" from `/tmp/comfy_worker.log`, so slowdowns are attributable per pack.

Workflow = same as `upscaleapp._workflow` (Modal): 360x640 input, RelayVSR 4x int8 convrot UNet, 1-step KSampler, VSRDecode (Flash VAE, detail 1.0), single-pass 646 frames — no chunking.

## Spend gates

**Creating a pod costs money** ($1.69/h GPU, $0.07/h CPU). Any pod create must go through an explicit `ask` approval with the exact command and estimated cost (see `~/Projects/modal-inference/workflows/video/BATCH6_COST_PLAN.md`). Nothing in this repo creates pods by itself.
