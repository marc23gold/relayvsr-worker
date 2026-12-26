"""QA gates for H3 renders and RelayVSR deliverables (ffmpeg/ffprobe + numpy).

Runs locally and inside Modal containers (added to the image as /opt/qa_gates.py).
Audio lag method matches tools/check_audio_lag.py (mono 11025 Hz FFT cross-correlation,
1 audio tick = 25 ms; PASS iff |lag| <= 1 tick and corr at best lag >= 0.80).
"""

import json
import os
import struct
import subprocess

import numpy as np

SR = 11025
TICK_RATE = 40.0


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def probe(path):
    r = _run([
        "ffprobe", "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_frames,duration,pix_fmt,sample_aspect_ratio,profile,level,sample_rate,channels:format=duration,size,bit_rate",
        "-of", "json", path,
    ])
    j = json.loads(r.stdout or "{}")
    v = next((s for s in j.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in j.get("streams", []) if s.get("codec_type") == "audio"), None)
    return {
        "w": v.get("width"), "h": v.get("height"), "fps": v.get("r_frame_rate"),
        "frames": int(v.get("nb_read_frames", 0) or 0), "dur": float(v.get("duration", 0) or 0),
        "pix_fmt": v.get("pix_fmt"), "sar": v.get("sample_aspect_ratio"),
        "profile": v.get("profile"), "level": v.get("level"), "vcodec": v.get("codec_name"),
        "audio": {"codec": a.get("codec_name"), "sr": a.get("sample_rate"), "ch": a.get("channels"), "dur": a.get("duration")} if a else None,
        "size_mb": round(int(j.get("format", {}).get("size", 0) or 0) / 1e6, 1),
        "bitrate": j.get("format", {}).get("bit_rate"),
    }


def decode_ok(path):
    r = _run(["ffmpeg", "-v", "error", "-i", path, "-f", "null", "-"])
    return r.returncode == 0 and not r.stderr.strip()


def faststart(path):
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


def pts_check(path):
    r = _run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pts_time", "-of", "csv=p=0", path])
    ts = [float(x) for x in r.stdout.replace(",", "\n").split() if x.strip()]
    dt = [round(b - a, 6) for a, b in zip(ts, ts[1:])]
    return {"frames": len(ts), "bad_dt": sum(1 for d in dt if abs(d - 1 / 24) > 1e-4)}


def pcm_md5(path):
    r = _run(["ffmpeg", "-v", "error", "-i", path, "-map", "0:a", "-f", "md5", "-"])
    return r.stdout.strip()


def _decode_audio(path, ss=None, t=None, sr=SR):
    cmd = ["ffmpeg", "-v", "error"]
    if ss is not None:
        cmd += ["-ss", f"{ss:.6f}"]
    if t is not None:
        cmd += ["-t", f"{t:.6f}"]
    cmd += ["-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg audio decode failed on {path}: {p.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(p.stdout, dtype=np.float32)


def _xcorr_lag(out, ref, min_overlap_frac=0.5):
    out = np.asarray(out, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    out = out - out.mean()
    ref = ref - ref.mean()
    n, m = len(out), len(ref)
    lpad = 1 << (n + m - 2).bit_length()
    raw = np.fft.irfft(np.conj(np.fft.rfft(out, lpad)) * np.fft.rfft(ref, lpad), lpad)
    lags = np.arange(-(n - 1), m, dtype=np.int64)
    vals = np.where(lags >= 0, raw[np.clip(lags, 0, lpad - 1)], raw[(lpad + lags) % lpad])
    cs_out = np.concatenate(([0.0], np.cumsum(out * out)))
    cs_ref = np.concatenate(([0.0], np.cumsum(ref * ref)))
    o_len = np.minimum(n - np.maximum(-lags, 0), m - np.maximum(lags, 0))
    out_start = np.maximum(-lags, 0)
    ref_start = np.maximum(lags, 0)
    e_out = cs_out[out_start + o_len] - cs_out[out_start]
    e_ref = cs_ref[ref_start + o_len] - cs_ref[ref_start]
    min_ov = max(1, int(min_overlap_frac * min(n, m)))
    valid = (o_len >= min_ov) & (e_out > 0) & (e_ref > 0)
    r = np.full(len(lags), -np.inf, dtype=np.float64)
    r[valid] = vals[valid] / np.sqrt(e_out[valid] * e_ref[valid])
    return lags, r


def _corr_at_lag(out, ref, lag):
    n, m = len(out), len(ref)
    o0, r0 = max(0, -lag), max(0, lag)
    ln = min(n - o0, m - r0)
    if ln <= 0:
        return float("nan")
    a = out[o0:o0 + ln].astype(np.float64)
    b = ref[r0:r0 + ln].astype(np.float64)
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / den) if den > 0 else float("nan")


def audio_lag(mp4, song, start, min_corr=0.80):
    """Compare the mp4's audio track against song[start : start+dur]. Returns lag/corr dict."""
    out = _decode_audio(mp4)
    full = _decode_audio(song)
    dur = len(out) / SR
    i0 = int(round(start * SR))
    seg = full[i0:i0 + len(out)]
    lags, r = _xcorr_lag(out, seg)
    i = int(np.argmax(r))
    lag_s = float(lags[i]) / SR
    corr_best = float(r[i])
    corr0 = _corr_at_lag(out, seg, 0)
    ok = abs(lag_s * TICK_RATE) <= 1.0 and corr_best >= min_corr
    return {"ok": ok, "lag_s": round(lag_s, 4), "lag_ticks": round(lag_s * TICK_RATE, 2), "corr_best": round(corr_best, 4), "corr0": round(corr0, 4)}


def gray_frames(path, w=160, h=288):
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={w}:{h},format=gray", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True)
    arr = np.frombuffer(r.stdout, dtype=np.uint8)
    return arr.reshape(-1, h, w).astype(np.float32)


def seam_check(frames):
    """Loop-seam continuity: diff(last, first) vs median inter-frame diff."""
    if len(frames) < 3:
        return {"ok": False, "ratio": None}
    d = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
    d_seam = float(np.abs(frames[-1] - frames[0]).mean())
    med = float(np.median(d)) + 1e-6
    ratio = d_seam / med
    return {"ok": ratio <= 3.0, "ratio": round(ratio, 2), "seam_diff": round(d_seam, 2), "median_diff": round(med, 2)}


def black_check(frames, min_mean=8.0):
    means = frames.mean(axis=(1, 2))
    mn = float(means.min())
    return {"ok": mn > min_mean, "min_luma": round(mn, 2)}


def qa_frames(mp4, outdir, name, frames=(0, 215, 430, 645), width=480):
    os.makedirs(outdir, exist_ok=True)
    out = []
    for fr in frames:
        jp = os.path.join(outdir, f"{name}_f{fr:03d}.jpg")
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", mp4, "-vf", f"select=eq(n\\,{fr}),scale={width}:-1", "-frames:v", "1", "-q:v", "3", jp], check=True)
        out.append(jp)
    return out


def check_h3(mp4, song, start, expect_frames=646, qa_dir=None, name=None):
    """QA gate for an H3 loop render (480x864, 24 fps, 646 f, song-locked audio, loop seam)."""
    p = probe(mp4)
    lag = audio_lag(mp4, song, start) if song else {"ok": True, "skipped": True}
    frames = gray_frames(mp4)
    seam = seam_check(frames)
    black = black_check(frames)
    checks = {
        "frames": p["frames"] == expect_frames,
        "dims_480x864": (p["w"], p["h"]) == (480, 864),
        "fps_24": p["fps"] == "24/1",
        "dur_26.9167": abs(p["dur"] - expect_frames / 24) <= 0.05,
        "audio_present": p["audio"] is not None,
        "audio_lag": bool(lag.get("ok")),
        "decode_ok": decode_ok(mp4),
        "faststart": faststart(mp4),
        "seam": bool(seam.get("ok")),
        "no_black": bool(black.get("ok")),
    }
    out = {"ok": all(checks.values()), "checks": checks, "probe": p, "audio_lag": lag, "seam": seam, "black": black}
    if qa_dir:
        out["qa_frames"] = qa_frames(mp4, qa_dir, name or os.path.splitext(os.path.basename(mp4))[0])
    return out


def audio_loop_check(mp4, wav_path, expect_frames=646, min_corr=0.98):
    """Verify a remuxed loop-audio track: duration, head/tail waveform match to the loop
    wav (so the wrap seam is the wav's), and wrap-step sanity vs local waveform slew."""
    sr = 48000
    out = _decode_audio(mp4, sr=sr)
    wav = _decode_audio(wav_path, sr=sr)
    dur_ok = abs(len(out) / sr - expect_frames / 24) <= 0.05
    # AAC adds a few hundred padding samples at the end; align to the wav length
    n_w = len(wav)
    if len(out) > n_w:
        out = out[:n_w]
    elif len(out) < n_w:
        out = np.concatenate([out, np.zeros(n_w - len(out), dtype=out.dtype)])

    def corr_seg(a, b):
        m = min(len(a), len(b))
        if m < sr // 10:
            return float("nan")
        a = a[:m].astype(np.float64)
        b = b[:m].astype(np.float64)
        a -= a.mean()
        b -= b.mean()
        den = np.sqrt(np.dot(a, a) * np.dot(b, b))
        return float(np.dot(a, b) / den) if den > 0 else float("nan")

    k5 = int(0.5 * sr)
    head_corr = corr_seg(out[:k5], wav[:k5])
    tail_corr = corr_seg(out[-k5:], wav[-k5:])
    # wrap step in the wav: must be within the signal's own sample-to-sample slew near the seam
    wrap_step = float(np.max(np.abs(wav[0] - wav[-1])))
    k50 = int(0.05 * sr)
    local = np.concatenate([wav[:k50], wav[-k50:]])
    local_slew = float(np.max(np.abs(np.diff(local))))
    step_ok = wrap_step <= max(1.25 * local_slew, 0.02)
    checks = {
        "audio_present": len(out) > sr,
        "audio_dur": dur_ok,
        "audio_match_head": bool(head_corr >= min_corr),
        "audio_match_tail": bool(tail_corr >= min_corr),
        "audio_wrap_step": bool(step_ok),
    }
    return {
        "ok": all(checks.values()), "checks": checks,
        "dur_out_s": round(len(out) / sr, 4), "dur_wav_s": round(len(wav) / sr, 4),
        "head_corr": round(head_corr, 4), "tail_corr": round(tail_corr, 4),
        "wrap_step": round(wrap_step, 4), "local_slew": round(local_slew, 4),
    }
