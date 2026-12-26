"""Pod mode: process PACKS from the HF dataset -> RelayVSR 4x -> upload raw 2K mp4 to HF -> self-delete the pod.

Env:
  MODE_TO_RUN=pod
  PACKS          comma list of pack keys (default: all 5 batch-5 packs)
  HF_TOKEN       HF token (private dataset Marcxime/h3-b5-transfer)
  RUNPOD_API_KEY + RUNPOD_POD_ID (injected by Runpod) for the self-delete REST call
"""
import json
import os
import time
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

import comfy_common as cc

NAMES = {
    "geometry": "Geom",
    "kaleidoscope": "Kaleido",
    "liquid": "Liquid",
    "vaporwave": "Vapor",
    "brazil_music": "Brazil",
}
PACKS = [p.strip() for p in os.environ.get("PACKS", "").split(",") if p.strip()] or list(NAMES)
TOKEN = os.environ.get("HF_TOKEN")
REPO = cc.HF_DATASET


def log(obj):
    print(json.dumps(obj), flush=True)


def self_delete():
    """Hard stop: terminate this pod via the Runpod REST v2 API."""
    pod_id = os.environ.get("RUNPOD_POD_ID")
    api_key = os.environ.get("RUNPOD_API_KEY")
    if not pod_id or not api_key:
        log({"self_delete": "skipped", "reason": "missing RUNPOD_POD_ID or RUNPOD_API_KEY"})
        return
    try:
        req = urllib.request.Request(
            f"https://api.runpod.io/v2/pods/{pod_id}",
            method="DELETE",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read().decode("utf-8", "replace")[:300]
            log({"self_delete": "ok", "pod": pod_id, "status": r.status, "body": body})
    except Exception as e:
        log({"self_delete": "error", "pod": pod_id, "error": str(e)[:400]})


def main():
    t_start = time.time()
    log({"mode": "pod", "packs": PACKS, "dataset": REPO, "pod": os.environ.get("RUNPOD_POD_ID")})
    try:
        cc.boot()
        log({"comfy": "ready", "boot_s": round(time.time() - t_start, 1)})
        api = HfApi(token=TOKEN)
        ok = 0
        for pack in PACKS:
            name = NAMES.get(pack, pack.capitalize())
            t0 = time.time()
            try:
                local = hf_hub_download(
                    repo_id=REPO, filename=f"inputs/H3_{name}_Loop.mp4", repo_type="dataset",
                    local_dir="/tmp/hf_in", token=TOKEN,
                )
                with open(local, "rb") as f:
                    src = f.read()
                out_path, info = cc.run_upscale(pack, src)
                rel = f"upscaled/H3_{name}_Loop_2K_1440x2560_raw.mp4"
                api.upload_file(path_or_fileobj=out_path, path_in_repo=rel, repo_id=REPO, repo_type="dataset")
                log({"pack": pack, "name": name, "ok": True, "hf_path": rel,
                     "bytes": os.path.getsize(out_path), "secs": round(time.time() - t0, 1), **info})
                ok += 1
            except Exception as e:
                log({"pack": pack, "name": name, "ok": False, "error": str(e)[:600],
                     "secs": round(time.time() - t0, 1)})
        log({"done": True, "ok": ok, "of": len(PACKS), "total_s": round(time.time() - t_start, 1)})
    except Exception as e:
        log({"fatal": str(e)[:900]})
    finally:
        self_delete()


if __name__ == "__main__":
    main()
