"""CPU mode: finalize the 5 raw 2K mp4s from the HF dataset — loop-wav mux, QA gate, MEGA upload — then self-delete the pod.

Env:
  MODE_TO_RUN=cpu
  PACKS            comma list (default all 5)
  HF_TOKEN         HF token (private dataset Marcxime/h3-b5-transfer)
  RUNPOD_API_KEY + RUNPOD_POD_ID (injected by Runpod) for the self-delete REST call
  BLACK_OVERRIDE   comma list of packs allowed to fail black_check (default "liquid" — G5 accept)
"""
import json
import os
import re
import time
import urllib.request

from huggingface_hub import HfApi, hf_hub_download

import finalize_common as fc

NAMES = {
    "geometry": "Geom",
    "kaleidoscope": "Kaleido",
    "liquid": "Liquid",
    "vaporwave": "Vapor",
    "brazil_music": "Brazil",
}
PACKS = [p.strip() for p in os.environ.get("PACKS", "").split(",") if p.strip()] or list(NAMES)
BLACK_OVERRIDE = {p.strip() for p in os.environ.get("BLACK_OVERRIDE", "liquid").split(",") if p.strip()}
TOKEN = os.environ.get("HF_TOKEN")
REPO = os.environ.get("HF_DATASET", "Marcxime/h3-b5-transfer")


def log(obj):
    print(json.dumps(obj), flush=True)


def self_delete():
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


def hf_get(filename, local_dir):
    return hf_hub_download(repo_id=REPO, filename=filename, repo_type="dataset", local_dir=local_dir, token=TOKEN)


def main():
    t_start = time.time()
    log({"mode": "cpu", "packs": PACKS, "dataset": REPO, "pod": os.environ.get("RUNPOD_POD_ID"), "black_override": sorted(BLACK_OVERRIDE)})
    try:
        api = HfApi(token=TOKEN)
        session_tar = hf_get("state/megacmd_session.tar.gz", "/tmp/hf_session")
        who = fc.start_mega(session_tar)
        log({"mega": who[:200]})
        ok = 0
        for pack in PACKS:
            name = NAMES.get(pack, pack.capitalize())
            t0 = time.time()
            try:
                raw = hf_get(f"upscaled/H3_{name}_Loop_2K_1440x2560_raw.mp4", "/tmp/hf_raw")
                base = hf_get(f"inputs/H3_{name}_Loop.mp4", "/tmp/hf_base")
                loop = hf_get(f"loops/loop_{pack}.wav", "/tmp/hf_loops")
                out_path, info = fc.finalize_one(
                    pack, name, raw, loop, base, "/tmp/final",
                    black_override=(pack in BLACK_OVERRIDE),
                )
                checks = info["qa"]["checks"]
                mega = {}
                if all(checks.values()):
                    put = fc.mega("put", "-c", out_path, fc.MEGA_DIR + "/")
                    ls = fc.mega("ls", "-lh", f"{fc.MEGA_DIR}/{os.path.basename(out_path)}")
                    exp = fc.mega("export", "-a", "-f", f"{fc.MEGA_DIR}/{os.path.basename(out_path)}")
                    m = re.search(r"https?://\S+", exp)
                    mega = {"2k": {"put": put[-200:], "ls": ls, "link": m.group(0) if m else exp}}
                else:
                    mega = {"skipped": "QA failed"}
                doc = {"pack": pack, "name": name, "finalize_s": info["finalize_s"], "qa": info["qa"], "mega": mega}
                doc_path = f"/tmp/final/qa_{pack}.json"
                with open(doc_path, "w") as f:
                    json.dump(doc, f, indent=1)
                api.upload_file(path_or_fileobj=doc_path, path_in_repo=f"qa/{pack}.json", repo_id=REPO, repo_type="dataset")
                passed = all(checks.values())
                log({"pack": pack, "name": name, "ok": passed, "checks": checks,
                     "ssim": info["qa"]["2k"]["fidelity"]["ssim"], "psnr": info["qa"]["2k"]["fidelity"]["psnr"],
                     "seam": info["qa"]["seam_black"]["2k"]["seam"]["ratio"],
                     "black_luma": info["qa"]["seam_black"]["2k"]["black"]["min_luma"],
                     "audio_loop": info["qa"]["2k"]["audio_loop"],
                     "link": mega.get("2k", {}).get("link"),
                     "secs": round(time.time() - t0, 1)})
                ok += 1 if passed else 0
            except Exception as e:
                log({"pack": pack, "name": name, "ok": False, "error": str(e)[:600], "secs": round(time.time() - t0, 1)})
        log({"done": True, "ok": ok, "of": len(PACKS), "total_s": round(time.time() - t_start, 1)})
    except Exception as e:
        log({"fatal": str(e)[:900]})
    finally:
        self_delete()


if __name__ == "__main__":
    main()
