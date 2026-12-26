FROM runpod/pytorch:3.1.1-cu1290-torch2130-ubuntu2404

ENV PYTHONUNBUFFERED=1 \
    MODE_TO_RUN=pod \
    HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# ComfyUI master (built-in RelayVSR nodes: RelayVSRConditioning / VSRDecode) on the base torch (cu129, Blackwell-ready)
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI /root/comfy/ComfyUI \
    && pip install --no-cache-dir --break-system-packages -r /root/comfy/ComfyUI/requirements.txt \
    && pip install --no-cache-dir --break-system-packages huggingface_hub \
    && pip install --no-cache-dir --break-system-packages --ignore-installed cryptography runpod

# RelayVSR 4x weights (public HF: Comfy-Org/RelayVSR)
RUN python3 - <<'PY'
from huggingface_hub import hf_hub_download
m = "/root/comfy/ComfyUI/models"
for rel in ("diffusion_models/relayvsr_x4_int8_convrot.safetensors",
            "vae/relayvsr_flash_vae_x4_fp32.safetensors"):
    hf_hub_download(repo_id="Comfy-Org/RelayVSR", filename=rel, local_dir=m)
PY

COPY comfy_common.py handler.py pod_batch.py start.sh /
RUN chmod +x /start.sh

CMD ["/start.sh"]
