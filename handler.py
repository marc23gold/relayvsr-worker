"""Serverless-mode handler (fallback; pod mode is the default via MODE_TO_RUN=pod).

Input: {"input": {"pack": "geometry", "name": "Geom", "video_url": "<hf url>"}}  (video_url optional —
falls back to the dataset's inputs/H3_<Name>_Loop.mp4)
"""
import os
import urllib.request

import runpod
from huggingface_hub import HfApi, hf_hub_download

import comfy_common as cc

NAMES = {
    "geometry": "Geom",
    "kaleidoscope": "Kaleido",
    "liquid": "Liquid",
    "vaporwave": "Vapor",
    "brazil_music": "Brazil",
}
TOKEN = os.environ.get("HF_TOKEN")
REPO = cc.HF_DATASET


def handler(event):
    inp = event["input"]
    pack = inp["pack"]
    name = inp.get("name") or NAMES.get(pack, pack.capitalize())
    cc.boot()
    if inp.get("video_url"):
        headers = {"Authorization": f"Bearer {TOKEN}"} if TOKEN and "huggingface" in inp["video_url"] else {}
        req = urllib.request.Request(inp["video_url"], headers=headers)
        with urllib.request.urlopen(req, timeout=300) as r:
            src = r.read()
    else:
        local = hf_hub_download(
            repo_id=REPO, filename=f"inputs/H3_{name}_Loop.mp4", repo_type="dataset",
            local_dir="/tmp/hf_in", token=TOKEN,
        )
        with open(local, "rb") as f:
            src = f.read()
    out_path, info = cc.run_upscale(pack, src)
    rel = f"upscaled/H3_{name}_Loop_2K_1440x2560_raw.mp4"
    HfApi(token=TOKEN).upload_file(path_or_fileobj=out_path, path_in_repo=rel, repo_id=REPO, repo_type="dataset")
    return {"pack": pack, "name": name, "hf_path": rel, "bytes": os.path.getsize(out_path), **info}


if __name__ == "__main__":
    cc.boot()  # boot once at worker start (cold-start rule)
    runpod.serverless.start({"handler": handler})
