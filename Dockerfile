# v2 — Modal-proven stack (batch 4 measured 70–75 s/video on RTX PRO 6000): debian_slim + comfy-cli + torch 2.14.1+cu130.
# v1 (runpod/pytorch torch 2.13.0+cu129 + ComfyUI master) measured 240–245 s/video on Runpod (3.3x slower).
# RelayVSR weights are NOT baked: fetched at boot from Comfy-Org/RelayVSR via HF xet (HF_XET_HIGH_PERFORMANCE=1)
# so the image stays small — image pull time is billed on Runpod pods.
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    MODE_TO_RUN=pod \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_XET_HIGH_PERFORMANCE=1 \
    DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg curl ca-certificates tar \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir comfy-cli huggingface-hub runpod

# Same install as Modal's comfy_image.py: comfy-cli ComfyUI (path /root/comfy/ComfyUI) + gguf node; then torch 2.14.1+cu130 for Blackwell sm_120
RUN comfy --skip-prompt install --fast-deps --nvidia \
    && comfy node install --exit-on-fail comfyui-gguf \
    && pip install --no-cache-dir --force-reinstall torch==2.14.1 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

COPY comfy_common.py handler.py pod_batch.py start.sh /
RUN chmod +x /start.sh

CMD ["/start.sh"]
