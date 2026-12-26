"""Shared helpers for the RelayVSR upscale worker (pod mode + serverless mode).

Same RelayVSR workflow as the Modal upscaleapp.py (measured 70-75 s/video on RTX PRO 6000):
  ffmpeg preprocess 480x864 -> crop 480x852 -> 360x640
  -> LoadVideo -> GetVideoComponents -> UNETLoader relayvsr_x4_int8_convrot
  -> VAELoader relayvsr_flash_vae_x4_fp32 -> RelayVSRConditioning
  -> KSampler (1 step, cfg 1.0, euler, simple, denoise 1.0)
  -> VSRDecode (detail 1.0) -> CreateVideo -> SaveVideo (mp4 h264)
Single pass over all 646 frames (no chunking).
"""
import json
import os
import re
import subprocess
import time
import urllib.parse
import urllib.request

COMFY = "/root/comfy/ComfyUI"
COMFY_URL = "http://127.0.0.1:8000"
LOG_PATH = "/tmp/comfy_worker.log"
HF_DATASET = os.environ.get("HF_DATASET", "Marcxime/h3-b5-transfer")
WEIGHTS_REPO = "Comfy-Org/RelayVSR"
WEIGHTS = (
    "diffusion_models/relayvsr_x4_int8_convrot.safetensors",
    "vae/relayvsr_flash_vae_x4_fp32.safetensors",
)

_ready = False


def _http(path, data=None, timeout=120):
    req = urllib.request.Request(
        COMFY_URL + path,
        data=(json.dumps(data).encode() if data is not None else None),
        headers=({"Content-Type": "application/json"} if data is not None else {}),
        method=("POST" if data is not None else "GET"),
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _log_tail(n=25):
    try:
        with open(LOG_PATH, "r", errors="replace") as f:
            return "".join(f.readlines()[-n:])
    except Exception as e:
        return f"(no log: {e})"


def ensure_weights():
    """Fetch RelayVSR weights at boot (not baked in the image — pull time is billed)."""
    m = f"{COMFY}/models"
    for rel in WEIGHTS:
        if not os.path.exists(f"{m}/{rel}"):
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=WEIGHTS_REPO, filename=rel, local_dir=m)


def _comfy_exec_s():
    """Last 'Prompt executed in X seconds' from the ComfyUI log (None if absent)."""
    try:
        with open(LOG_PATH, "r", errors="replace") as f:
            hits = re.findall(r"Prompt executed in ([\d.]+) seconds", f.read())
        return float(hits[-1]) if hits else None
    except Exception:
        return None


def boot():
    """Start headless ComfyUI once and wait for /system_stats (cold-start rule)."""
    global _ready
    if _ready:
        return
    ensure_weights()
    log = open(LOG_PATH, "wb")
    subprocess.Popen(
        ["python3", f"{COMFY}/main.py", "--listen", "127.0.0.1", "--port", "8000", "--disable-auto-launch"],
        stdout=log, stderr=subprocess.STDOUT,
    )
    t0 = time.time()
    while time.time() - t0 < 300:
        try:
            _http("/system_stats", timeout=5)
            break
        except Exception:
            time.sleep(1)
    else:
        raise RuntimeError(f"ComfyUI did not start within 300 s | log: {_log_tail()}")
    _ready = True


def workflow(pack, src_name):
    return {
        "1": {"class_type": "LoadVideo", "inputs": {"file": src_name}},
        "3": {"class_type": "GetVideoComponents", "inputs": {"video": ["1", 0]}},
        "4": {"class_type": "UNETLoader", "inputs": {"unet_name": "relayvsr_x4_int8_convrot.safetensors", "weight_dtype": "default"}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": "relayvsr_flash_vae_x4_fp32.safetensors"}},
        "6": {"class_type": "RelayVSRConditioning", "inputs": {"model": ["4", 0], "images": ["3", 0]}},
        "7": {"class_type": "KSampler", "inputs": {"model": ["4", 0], "positive": ["6", 0], "negative": ["6", 0], "latent_image": ["6", 1], "seed": 0, "steps": 1, "cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
        "8": {"class_type": "VSRDecode", "inputs": {"vae": ["5", 0], "samples": ["7", 0], "images": ["3", 0], "detail": 1.0}},
        "9": {"class_type": "CreateVideo", "inputs": {"images": ["8", 0], "fps": ["3", 2], "audio": ["3", 1], "bit_depth": "auto", "color_space": "sRGB", "chroma_subsampling": "auto", "codec": "none"}},
        "10": {"class_type": "SaveVideo", "inputs": {"video": ["9", 0], "filename_prefix": f"video/upscale_{pack}", "format": "mp4", "format.codec": "auto", "codec": "h264", "codec.encoding": "auto"}},
    }


def probe(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,nb_read_frames,duration,codec_name", "-of", "json", path],
        capture_output=True, text=True,
    )
    st = json.loads(r.stdout)["streams"][0]
    return {
        "width": st.get("width"), "height": st.get("height"), "fps": st.get("r_frame_rate"),
        "frames": int(st.get("nb_read_frames", 0)), "duration": float(st.get("duration", 0)),
        "codec": st.get("codec_name"),
    }


def run_upscale(pack, src_bytes):
    """Preprocess + RelayVSR 4x upscale via ComfyUI API. Returns (out_path, info)."""
    boot()
    t0 = time.time()
    src_path = f"{COMFY}/input/src_{pack}.mp4"
    with open(src_path, "wb") as f:
        f.write(src_bytes)
    pre_path = f"{COMFY}/input/upscale_src_{pack}.mp4"
    # 480x864 (5:9) -> crop to 9:16 (480x852) -> 360x640 (2K-native input; RelayVSR 4x -> 1440x2560)
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", src_path, "-vf", "crop=480:852:0:6,scale=360:640:flags=lanczos",
         "-c:v", "libx264", "-preset", "fast", "-crf", "12", "-pix_fmt", "yuv420p", "-an", pre_path],
        check=True,
    )
    wf = workflow(pack, f"upscale_src_{pack}.mp4")
    res = json.loads(_http("/prompt", {"prompt": wf, "client_id": "relayvsr-worker"}))
    pid = res["prompt_id"]
    t_submit = time.time()
    deadline = t_submit + 900
    gone = 0
    while True:
        h = json.loads(_http(f"/history/{pid}"))
        if pid in h:
            entry = h[pid]
            status = entry.get("status", {})
            if status.get("status_str") != "success" or not status.get("completed"):
                raise RuntimeError(f"upscale failed: {json.dumps(status)[:600]} | log: {_log_tail()}")
            break
        q = json.loads(_http("/queue"))
        in_q = any(item[1] == pid for item in q.get("queue_running", [])) or any(item[1] == pid for item in q.get("queue_pending", []))
        if not in_q:
            gone += 1
            if gone >= 3:
                raise RuntimeError(f"prompt {pid} vanished from queue (ComfyUI died / OOM?) | log: {_log_tail()}")
        else:
            gone = 0
        if time.time() > deadline:
            raise RuntimeError(f"timeout waiting for {pid} | log: {_log_tail()}")
        time.sleep(5)
    t_done = time.time()
    out_name, out_sub = None, "video"
    for _nid, o in entry.get("outputs", {}).items():
        for key in ("images", "videos", "gifs"):
            for item in o.get(key, []) or []:
                if isinstance(item, dict) and str(item.get("filename", "")).endswith(".mp4"):
                    out_name, out_sub = item["filename"], item.get("subfolder", "video")
    if not out_name:
        raise RuntimeError("no output mp4 in history")
    out_local = f"{COMFY}/output/{out_sub}/{out_name}" if out_sub else f"{COMFY}/output/{out_name}"
    if not os.path.exists(out_local):
        q = urllib.parse.urlencode({"filename": out_name, "subfolder": out_sub, "type": "output"})
        with open(out_local, "wb") as f:
            f.write(_http(f"/view?{q}", timeout=600))
    info = probe(out_local)
    return out_local, {
        "preprocess_s": round(t_submit - t0, 1), "upscale_s": round(t_done - t_submit, 1),
        "total_s": round(time.time() - t0, 1), "comfy_exec_s": _comfy_exec_s(), "probe": info,
    }
