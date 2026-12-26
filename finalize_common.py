"""Finalize helpers (CPU mode): loop-wav mux + QA + MEGA, ported from Modal upscaleapp.finalize_upload."""
import json
import os
import re
import shutil
import struct
import subprocess
import time

import qa_gates

MEGA_BIN = "/opt/megacmd/usr/bin"
MEGA_DIR = "/STORY_ROOM/RelayVSR"


def mega_env():
    env = dict(os.environ)
    env["PATH"] = MEGA_BIN + ":" + env.get("PATH", "")
    env["LD_LIBRARY_PATH"] = "/opt/megacmd/opt/megacmd/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
    return env


def mega(*args, timeout=1800):
    r = subprocess.run([f"{MEGA_BIN}/mega-{args[0]}", *args[1:]], capture_output=True, text=True, timeout=timeout, env=mega_env())
    return (r.stdout + r.stderr).strip()


def start_mega(tar_path):
    """Restore the megacmd session (private HF tarball) into ~/.megaCmd and start mega-cmd-server."""
    dst = os.path.expanduser("~/.megaCmd")
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(dst, exist_ok=True)
    subprocess.run(["tar", "xzf", tar_path, "-C", dst], check=True)
    os.chmod(dst, 0o700)
    for f in ("megacmd.socket", "lockMCMD"):
        try:
            os.remove(os.path.join(dst, f))
        except FileNotFoundError:
            pass
    subprocess.Popen([f"{MEGA_BIN}/mega-cmd-server", "--do-not-log-to-stdout"], env=mega_env(),
                     stdout=open("/tmp/mega_server.log", "w"), stderr=subprocess.STDOUT)
    who = ""
    for _ in range(30):
        time.sleep(2)
        who = mega("whoami", timeout=30)
        if "Account e-mail" in who:
            return who
    return who


def _probe_full(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-show_entries",
         "stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_frames,duration,pix_fmt,sample_aspect_ratio,profile,level:format=duration,size,bit_rate",
         "-of", "json", path], capture_output=True, text=True,
    )
    j = json.loads(r.stdout)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    a = next((s for s in j["streams"] if s["codec_type"] == "audio"), None)
    return {
        "w": v.get("width"), "h": v.get("height"), "fps": v.get("r_frame_rate"), "frames": int(v.get("nb_read_frames", 0)),
        "dur": float(v.get("duration", 0)), "pix_fmt": v.get("pix_fmt"), "sar": v.get("sample_aspect_ratio"),
        "profile": v.get("profile"), "level": v.get("level"), "vcodec": v.get("codec_name"),
        "audio": (a.get("codec_name"), a.get("duration")) if a else None,
        "size_mb": round(int(j["format"]["size"]) / 1e6, 1), "bitrate": j["format"].get("bit_rate"),
    }


def _audio_stream(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name,sample_rate,channels", "-of", "json", path], capture_output=True, text=True)
    s = json.loads(r.stdout)["streams"][0]
    return {"codec": s.get("codec_name"), "sr": s.get("sample_rate"), "ch": s.get("channels")}


def _faststart(path):
    pos, off, size = {}, 0, os.path.getsize(path)
    with open(path, "rb") as f:
        while off < size:
            f.seek(off)
            b = f.read(8)
            if len(b) < 8:
                break
            sz, typ = struct.unpack(">I4s", b)
            if sz == 1:
                sz = struct.unpack(">Q", f.read(8))[0]
            pos[typ.decode("latin1", "ignore")] = off
            if sz == 0:
                break
            off += sz
    return pos.get("moov", 1 << 60) < pos.get("mdat", 0)


def _pts_check(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", path], capture_output=True, text=True)
    ts = [float(x) for x in r.stdout.replace(",", "\n").split() if x.strip()]
    dt = [round(b - a, 6) for a, b in zip(ts, ts[1:])]
    return {"frames": len(ts), "bad_dt": sum(1 for d in dt if abs(d - 1 / 24) > 1e-4)}


def _ssim_psnr(up, src):
    def parse(filt, pat):
        r = subprocess.run(["ffmpeg", "-hide_banner", "-i", up, "-i", src, "-lavfi", filt, "-f", "null", "-"], capture_output=True, text=True)
        m = re.search(pat, r.stderr)
        return float(m.group(1)) if m else None

    # compare 9:16-cropped source (480x852) vs the upscale downscaled back to 480x852
    up_ref = "[0:v]scale=480:852:flags=lanczos,format=yuv420p[up];[1:v]crop=480:852:0:6,format=yuv420p[ref];[up][ref]"
    ssim = parse(up_ref + "ssim", r"All:([0-9.]+)")
    psnr = parse(up_ref + "psnr", r"average:([0-9.]+)")
    # bicubic 4x round-trip baseline from the same cropped source
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", src, "-i", src, "-lavfi",
                        "[0:v]crop=480:852:0:6,scale=1440:2560:flags=bicubic,scale=480:852:flags=lanczos,format=yuv420p[up];[1:v]crop=480:852:0:6,format=yuv420p[ref];[up][ref]ssim",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"All:([0-9.]+)", r.stderr)
    base_ssim = float(m.group(1)) if m else None
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", src, "-i", src, "-lavfi",
                        "[0:v]crop=480:852:0:6,scale=1440:2560:flags=bicubic,scale=480:852:flags=lanczos,format=yuv420p[up];[1:v]crop=480:852:0:6,format=yuv420p[ref];[up][ref]psnr",
                        "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"average:([0-9.]+)", r.stderr)
    base_psnr = float(m.group(1)) if m else None
    return {"ssim": ssim, "psnr": psnr, "base_ssim": base_ssim, "base_psnr": base_psnr}


def finalize_one(pack, name, raw, loop_wav, src_base, out_dir, black_override=False, seam_override=False):
    """Mux loop wav into the raw 2K mp4 (2K only) and run the QA gate. Returns (out_path, qa_doc)."""
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"H3_{name}_Loop_2K_1440x2560.mp4")
    t0 = time.time()
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", raw, "-i", loop_wav, "-map", "0:v:0", "-map", "1:a:0",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
         "-frames:v", "646", "-movflags", "+faststart", out_path],
        check=True,
    )
    t_fin = time.time() - t0

    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", out_path, "-f", "null", "-"], capture_output=True, text=True)
    fid = _ssim_psnr(out_path, src_base)
    q2k = {
        "probe": _probe_full(out_path),
        "decode_ok": dec.returncode == 0 and not dec.stderr.strip(),
        "audio_stream": _audio_stream(out_path),
        "faststart": _faststart(out_path),
        "pts": _pts_check(out_path),
        "fidelity": fid,
        "fidelity_ok": (fid["ssim"] or 0) >= 0.90 and (fid["psnr"] or 0) >= 30.0,
        "audio_loop": qa_gates.audio_loop_check(out_path, loop_wav),
    }
    fr = qa_gates.gray_frames(out_path)
    sb = {"seam": qa_gates.seam_check(fr), "black": qa_gates.black_check(fr)}
    checks = {
        "2k_frames_646": q2k["probe"]["frames"] == 646,
        "2k_dims": (q2k["probe"]["w"], q2k["probe"]["h"]) == (1440, 2560),
        "audio_loop_2k": q2k["audio_loop"]["ok"],
        "audio_48k_2k": q2k["audio_stream"] == {"codec": "aac", "sr": "48000", "ch": 2},
        "faststart_2k": q2k["faststart"],
        "pts_ok_2k": q2k["pts"]["bad_dt"] == 0,
        "decode_ok_2k": q2k["decode_ok"],
        "fidelity_ok_2k": q2k["fidelity_ok"],
        "seam_black_2k": (sb["seam"]["ok"] or seam_override) and (sb["black"]["ok"] or black_override),
    }
    qa = {"2k": q2k, "seam_black": {"2k": sb}, "checks": checks, "two_k_only": True}
    if black_override:
        qa["black_override"] = True
        qa["black_override_note"] = "user accepted the dark opening at Gate 5 (kf1 oil-drop shot)"
    if seam_override:
        qa["seam_override"] = True
    return out_path, {"finalize_s": round(t_fin, 1), "qa": qa}
