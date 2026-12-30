"""
DVD VOB / VHS restoration engine for Vuze XR CUDA Render (Mode: VOB).

- Groups DVD Title Sets (`VTS_XX_1.VOB .. VTS_XX_N.VOB`) into a single logical movie
  and skips DVD menu VOBs (`VIDEO_TS.VOB`, `VTS_XX_0.VOB`).
- Detects true interlacing via `ffprobe` + `ffmpeg idet`:
    * 50i / 60i interlaced -> `bwdif=mode=1` true 50p / 60p (RIFE 2x FPS auto-disabled!)
    * 25p / 30p progressive -> RIFE 2x FPS allowed when enabled
    * >= 50 fps -> RIFE 2x FPS auto-disabled
- Restores VHS footage on GPU in optimal order:
    1) Deinterlace (`bwdif=mode=1`, true 50p/60p)
    2) VHS chroma denoise (bilateral UV + motion-gated temporal UV smoothing)
    3) Optional gentle FastDVDnet AI denoise at native SD resolution BEFORE upscale
    4) Optional RIFE v4.25 2x FPS (only for < 49 fps progressive VOBs)
    5) Optional SPAN 2x AI Upscale (`2xNomosUni_span_multijpg_ldl`, BT.601 -> BT.709, square pixel 4:3/16:9)
    6) Gentle CAS sharpen -> 10-bit HEVC (NVENC / VideoToolbox / libx265) + AAC 256k

Zero top-level torch import so the GUI can scan/probe VOB folders instantaneously.
"""

import os
import re
import sys
import platform
import json
import zlib
import math
import queue
import shutil
import struct
import threading
import subprocess
from fractions import Fraction

RE_VTS_PART = re.compile(r"^VTS_(\d{2})_(\d+)\.VOB$", re.IGNORECASE)
RE_IDET_SINGLE = re.compile(r"Single frame detection:\s*TFF:\s*(\d+)\s*BFF:\s*(\d+)\s*Progressive:\s*(\d+)\s*Undetermined:\s*(\d+)")
RE_IDET_MULTI = re.compile(r"Multi frame detection:\s*TFF:\s*(\d+)\s*BFF:\s*(\d+)\s*Progressive:\s*(\d+)\s*Undetermined:\s*(\d+)")
RE_GRAIN_TAG = re.compile(r"grain=v1:seed=(\d+):s=([\d.]+)")


def _parse_frac(s, default=(1, 1)):
    if not s or s in ("0/0", "N/A"):
        return Fraction(default[0], default[1])
    try:
        if ":" in s:
            a, b = s.split(":", 1)
            ia, ib = int(a), int(b)
            if ia > 0 and ib > 0:
                return Fraction(ia, ib)
        elif "/" in s:
            a, b = s.split("/", 1)
            ia, ib = int(a), int(b)
            if ia > 0 and ib > 0:
                return Fraction(ia, ib)
        else:
            val = float(s)
            if val > 0:
                return Fraction(val).limit_denominator(10000)
    except Exception:
        pass
    return Fraction(default[0], default[1])


def _even(n):
    v = int(round(n))
    return max(2, v - (v % 2))


def _concat_spec(vob_paths):
    if len(vob_paths) == 1:
        return vob_paths[0]
    return "concat:" + "|".join(vob_paths)


def _vob_input_fmt_args(path_or_paths):
    """Return ['-f', 'mpeg'] when a VOB/MPG does not start with an MPEG-PS pack header
    (e.g. DVD recorder prepended DVDVIDEO-VTS/IFO bytes or zero padding)."""
    first = path_or_paths[0] if isinstance(path_or_paths, (list, tuple)) else path_or_paths
    if not first or not isinstance(first, str):
        return []
    try:
        with open(first, "rb") as fh:
            head = fh.read(4)
        if head in (b"\x00\x00\x01\xba", b"\x00\x00\x01\xb3"):
            return []
        if os.path.splitext(first)[1].lower() in (".vob", ".mpg", ".mpeg"):
            return ["-f", "mpeg"]
    except OSError:
        pass
    return []


def resolve_vob_output_path(vob_info, out_stem, out_dir, use_upscale, use_interp):
    eff_fps = vob_info["out_fps_base"] * (2.0 if (use_interp and vob_info["can_rife"]) else 1.0)
    fps_lbl = f"{int(round(eff_fps))}p"
    res_tag = "_1080p" if (use_upscale and 500 <= vob_info["height"] < 600) else ("_2x" if use_upscale else "")
    return os.path.join(out_dir, f"{out_stem}_{fps_lbl}{res_tag}_hevc.mp4")


def _probe_vob_total_duration(vob_paths, fallback_dur=0.0):
    if not vob_paths:
        return float(fallback_dur or 0.0)
    if len(vob_paths) == 1 and fallback_dur and fallback_dur > 0:
        return float(fallback_dur)
    total = 0.0
    for vp in vob_paths:
        try:
            raw = subprocess.check_output(
                ["ffprobe", "-v", "error"] + _vob_input_fmt_args(vp) + ["-print_format", "json", "-show_format", vp],
                text=True,
                encoding="utf-8",
                errors="replace",
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
            d = json.loads(raw)
            dur = float((d.get("format") or {}).get("duration") or 0.0)
            if dur <= 0.0:
                return float(fallback_dur or 0.0)
            total += dur
        except Exception:
            return float(fallback_dur or 0.0)
    return total if total > 0.0 else float(fallback_dur or 0.0)


def _build_vob_encoder_config(use_cuda, bit10=True, cq=22, raw_hevc=False, gpu_idx=None):
    from vuze_cuda_render import _ffmpeg_has_encoder

    tag_args = [] if raw_hevc else ["-tag:v", "hvc1"]
    if use_cuda:
        if gpu_idx is None:
            try:
                eff_gpu = int(os.environ.get("VUZE_GPU_INDEX", "0"))
            except ValueError:
                eff_gpu = 0
        else:
            eff_gpu = int(gpu_idx)
        if bit10:
            in_pix_fmt = "p010le"
            out_pix_fmt = "p010le"
            profile_args = ["-profile:v", "main10"]
        else:
            in_pix_fmt = "yuv420p"
            out_pix_fmt = "yuv420p"
            profile_args = []
        v_enc_args = [
            "-c:v", "hevc_nvenc", "-gpu", str(eff_gpu), "-preset", "p6", "-tune", "hq",
        ] + profile_args + [
            "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
            "-multipass", "qres", "-spatial-aq", "1", "-aq-strength", "8",
            "-temporal-aq", "1", "-rc-lookahead", "32", "-b_ref_mode", "middle",
        ] + tag_args
    elif sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64") and _ffmpeg_has_encoder("hevc_videotoolbox"):
        vt_q = max(25, min(90, int(round(100 - cq * 1.8))))
        if bit10:
            in_pix_fmt = "p010le"
            out_pix_fmt = "p010le"
            v_enc_args = ["-c:v", "hevc_videotoolbox", "-profile:v", "main10", "-q:v", str(vt_q)] + tag_args
        else:
            in_pix_fmt = "yuv420p"
            out_pix_fmt = "yuv420p"
            v_enc_args = ["-c:v", "hevc_videotoolbox", "-q:v", str(vt_q)] + tag_args
    else:
        if bit10:
            in_pix_fmt = "yuv420p10le"
            out_pix_fmt = "yuv420p10le"
            v_enc_args = ["-c:v", "libx265", "-preset", "medium", "-crf", str(cq), "-profile:v", "main10"] + tag_args
        else:
            in_pix_fmt = "yuv420p"
            out_pix_fmt = "yuv420p"
            v_enc_args = ["-c:v", "libx265", "-preset", "medium", "-crf", str(cq)] + tag_args
    return in_pix_fmt, out_pix_fmt, v_enc_args


def scan_vob_directory(directory):
    """
    Scan a directory for DVD VOB files, skipping menu VOBs (`VIDEO_TS.VOB`, `VTS_XX_0.VOB`),
    and grouping `VTS_XX_1.VOB..N.VOB` by Title Set.
    Returns a list of dicts:
        name, out_stem, vob_paths, size_bytes, mtime, part_count
    """
    abs_dir = os.path.abspath(directory)
    base_name = os.path.basename(abs_dir)
    parent_name = os.path.basename(os.path.dirname(abs_dir))
    is_video_ts = (base_name.upper() == "VIDEO_TS")

    try:
        names = sorted(os.listdir(abs_dir), key=lambda s: s.lower())
    except OSError:
        return []

    vts_groups = {}
    standalone = []
    for fname in names:
        low = fname.lower()
        if not low.endswith(".vob"):
            continue
        full = os.path.join(abs_dir, fname)
        if not os.path.isfile(full):
            continue
        if low == "video_ts.vob":
            continue
        m = RE_VTS_PART.match(fname)
        if m:
            ts_id = m.group(1)
            part_idx = int(m.group(2))
            if part_idx == 0:
                continue  # menu VOB
            vts_groups.setdefault(ts_id, []).append((part_idx, full))
        else:
            standalone.append(full)

    results = []
    for ts_id in sorted(vts_groups.keys()):
        parts = sorted(vts_groups[ts_id], key=lambda item: item[0])
        paths = [p for _, p in parts]
        total_bytes = 0
        mtime = 0.0
        for idx, p in enumerate(paths):
            try:
                st = os.stat(p)
                total_bytes += int(st.st_size)
                if idx == 0:
                    mtime = float(st.st_mtime)
            except OSError:
                pass
        display_name = f"VTS_{ts_id} ({len(paths)} VOB)" if len(paths) > 1 else os.path.basename(paths[0])
        out_stem = f"{parent_name}_VTS_{ts_id}" if (is_video_ts and parent_name) else f"VTS_{ts_id}"
        results.append({
            "name": display_name,
            "out_stem": out_stem,
            "vob_paths": paths,
            "size_bytes": total_bytes,
            "mtime": mtime,
            "part_count": len(paths),
        })

    for p in standalone:
        try:
            st = os.stat(p)
            sz, mt = int(st.st_size), float(st.st_mtime)
        except OSError:
            sz, mt = 0, 0.0
        fname = os.path.basename(p)
        results.append({
            "name": fname,
            "out_stem": os.path.splitext(fname)[0],
            "vob_paths": [p],
            "size_bytes": sz,
            "mtime": mt,
            "part_count": 1,
        })

    return results


def _detect_bob_field_parity(vob_path, dur_first=0.0):
    """
    Determine true chronological field order ('tff' or 'bff') for an interlaced VOB
    by bob-deinterlacing short samples under both parities and comparing frame-to-frame
    MAD jitter (wrong parity creates alternating small/large jumps like 1,0,3,2,5,4).
    """
    import numpy as np

    if dur_first > 30.0:
        cand_ts = [min(dur_first * f, max(5.0, dur_first - 10.0)) for f in (0.07, 0.20, 0.45, 0.70)]
    elif dur_first > 6.0:
        cand_ts = [dur_first * 0.25, dur_first * 0.65]
    else:
        cand_ts = [0.0]

    def _probe_one(t_sec, accurate=False):
        scores = {}
        for par in ("tff", "bff"):
            cmd = ["ffmpeg", "-v", "error"]
            if not accurate and t_sec > 0.1:
                cmd += ["-ss", f"{t_sec:.2f}"]
            cmd += _vob_input_fmt_args(vob_path) + ["-i", vob_path]
            if accurate and t_sec > 0.1:
                cmd += ["-ss", f"{t_sec:.2f}"]
            cmd += [
                "-vf", f"bwdif=mode=1:parity={par}:deint=all,scale=160:120,format=gray",
                "-frames:v", "40", "-an", "-f", "rawvideo", "-",
            ]
            try:
                raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=15)
            except Exception:
                return None
            n = len(raw) // (160 * 120)
            if n < 10:
                return None
            F = np.frombuffer(raw[:n * 160 * 120], dtype=np.uint8).reshape(n, 120, 160).astype(np.float32)
            mads = np.mean(np.abs(F[1:] - F[:-1]), axis=(1, 2))
            active = mads[mads > 0.15]
            if len(active) < 8:
                return None
            jitter = float(np.mean(np.abs(active[1:] - active[:-1])))
            mean_m = float(np.mean(active))
            scores[par] = (jitter, mean_m)
        return scores

    tff_j = bff_j = 0.0
    tff_m = bff_m = 0.0
    hits = 0
    for ts in cand_ts:
        sc = _probe_one(ts, accurate=False)
        if sc is not None:
            tff_j += sc["tff"][0]
            bff_j += sc["bff"][0]
            tff_m += sc["tff"][1]
            bff_m += sc["bff"][1]
            hits += 1
            if hits >= 2 and min(tff_j, bff_j) > 0.05 and max(tff_j, bff_j) / min(tff_j, bff_j) >= 2.0:
                break

    if hits == 0:
        for ts in (120.0, 45.0, 10.0):
            if dur_first > 0.0 and ts >= dur_first:
                continue
            sc = _probe_one(ts, accurate=True)
            if sc is not None:
                tff_j += sc["tff"][0]
                bff_j += sc["bff"][0]
                tff_m += sc["tff"][1]
                bff_m += sc["bff"][1]
                hits += 1
                break

    if hits == 0:
        return None
    if tff_j < bff_j * 0.72 and tff_m <= bff_m * 1.05:
        return "tff"
    if bff_j < tff_j * 0.72 and bff_m <= tff_m * 1.05:
        return "bff"
    return None


def probe_vob_group(vob_paths):
    """Probe a single VOB or grouped DVD Title Set via ffprobe + ffmpeg idet."""
    if not vob_paths:
        raise ValueError("Empty vob_paths.")
    first = vob_paths[0]
    total_bytes = 0
    first_bytes = 1
    for i, p in enumerate(vob_paths):
        try:
            sz = os.path.getsize(p)
            total_bytes += sz
            if i == 0:
                first_bytes = max(sz, 1)
        except OSError:
            pass

    fmt_args = _vob_input_fmt_args(first)
    try:
        raw = subprocess.check_output(
            ["ffprobe", "-v", "error"] + fmt_args + [
                "-print_format", "json",
                "-show_streams", "-show_format", first,
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        if fmt_args:
            raise
        fmt_args = ["-f", "mpeg"]
        raw = subprocess.check_output(
            ["ffprobe", "-v", "error"] + fmt_args + [
                "-print_format", "json",
                "-show_streams", "-show_format", first,
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    data = json.loads(raw)
    v_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {first}")

    w = int(v_stream.get("width") or 720)
    h = int(v_stream.get("height") or 576)
    fps_frac = _parse_frac(v_stream.get("r_frame_rate") or v_stream.get("avg_frame_rate"), (25, 1))
    if float(fps_frac) <= 0.1 or float(fps_frac) > 240.0:
        fps_frac = _parse_frac(v_stream.get("avg_frame_rate"), (25, 1))
    fps = float(fps_frac)

    sar = _parse_frac(v_stream.get("sample_aspect_ratio"), (1, 1))
    dar = _parse_frac(v_stream.get("display_aspect_ratio"), (0, 1))
    if dar.numerator == 0:
        dar = Fraction(w, h) * sar

    field_order = str(v_stream.get("field_order") or "").strip().lower()
    dur_first = float((data.get("format") or {}).get("duration") or v_stream.get("duration") or 0.0)
    dur_est = dur_first * (float(total_bytes) / float(first_bytes)) if dur_first > 0 else 0.0

    # Quick idet check (120 frames from min(15s, 25% of first part))
    seek_t = min(15.0, max(0.0, dur_first * 0.25)) if dur_first > 4.0 else 0.0
    tff = bff = prog = undet = 0
    try:
        cmd_idet = ["ffmpeg", "-v", "info"]
        if seek_t > 0.1:
            cmd_idet += ["-ss", f"{seek_t:.2f}"]
        cmd_idet += fmt_args + ["-i", first, "-vf", "idet", "-frames:v", "120", "-an", "-f", "null", "-"]
        res_idet = subprocess.run(cmd_idet, capture_output=True, text=True, timeout=20)
        stderr_txt = res_idet.stderr or ""
        m_multi = list(RE_IDET_MULTI.finditer(stderr_txt))
        m_single = list(RE_IDET_SINGLE.finditer(stderr_txt))
        matches = m_multi if m_multi else m_single
        for mm in matches:
            tff += int(mm.group(1))
            bff += int(mm.group(2))
            prog += int(mm.group(3))
            undet += int(mm.group(4))
    except Exception:
        pass

    inter_votes = tff + bff
    if inter_votes + prog >= 10:
        is_interlaced = inter_votes > prog
    else:
        is_interlaced = field_order in ("tt", "bb", "tb", "bt")

    if is_interlaced:
        bob_parity = _detect_bob_field_parity(first, dur_first)
        if bob_parity in ("tff", "bff"):
            parity = bob_parity
        elif field_order in ("tt", "tb"):
            parity = "tff"
        elif field_order in ("bb", "bt"):
            parity = "bff"
        elif tff > bff:
            parity = "tff"
        elif bff > tff:
            parity = "bff"
        else:
            parity = "auto"
    else:
        if field_order in ("tt", "tb"):
            parity = "tff"
        elif field_order in ("bb", "bt"):
            parity = "bff"
        else:
            parity = "auto"

    out_fps_frac = (fps_frac * 2) if is_interlaced else fps_frac
    out_fps = float(out_fps_frac)
    can_rife = (not is_interlaced) and (fps < 49.0)
    default_upscale = (h < 600)

    is_pal = (abs(fps - 25.0) < 0.5 or abs(fps - 50.0) < 0.5)
    is_ntsc = (abs(fps - 29.97) < 0.5 or abs(fps - 59.94) < 0.5)
    std = "PAL " if is_pal else ("NTSC " if is_ntsc else "")
    if is_interlaced:
        hz = int(round(out_fps))
        ftype = f"{std}{hz}i VOB"
        fps_str_ui = f"{fps:.0f}i→{hz}" if abs(fps - round(fps)) < 0.05 else f"{fps:.2f}i→{hz}"
    else:
        hz = int(round(fps))
        ftype = f"{std}{hz}p VOB"
        fps_str_ui = f"{fps:.0f}" if abs(fps - round(fps)) < 0.05 else f"{fps:.2f}"

    return {
        "width": w,
        "height": h,
        "fps": fps,
        "fps_frac": fps_frac,
        "fps_str": f"{fps_frac.numerator}/{fps_frac.denominator}",
        "out_fps_base": out_fps,
        "out_fps_base_frac": out_fps_frac,
        "out_fps_base_str": f"{out_fps_frac.numerator}/{out_fps_frac.denominator}",
        "sar": sar,
        "dar": dar,
        "dar_float": float(dar),
        "field_order": field_order,
        "is_interlaced": is_interlaced,
        "parity": parity,
        "has_audio": (a_stream is not None),
        "duration_first": dur_first,
        "duration_est": dur_est,
        "can_rife": can_rife,
        "default_upscale": default_upscale,
        "ftype": ftype,
        "fps_str_ui": fps_str_ui,
        "total_bytes": total_bytes,
    }


def decode_vob_preview_rgb(vob_paths, max_w=1600, max_h=1200):
    """Extract one deinterlaced, DAR-corrected RGB frame from a VOB Title Set."""
    import numpy as np

    info = probe_vob_group(vob_paths)
    first = vob_paths[0]
    dur_first = info["duration_first"]
    seek_t = min(15.0, max(0.0, dur_first * 0.2)) if dur_first > 5.0 else 0.0

    # Square-pixel preview size respecting DAR
    disp_h = info["height"]
    disp_w = int(round(disp_h * info["dar_float"]))
    scale_f = min(max_w / max(disp_w, 1), max_h / max(disp_h, 1), 1.5)
    pw = _even(disp_w * scale_f)
    ph = _even(disp_h * scale_f)

    vf = f"bwdif=mode=0:parity={info['parity']}:deint=interlaced,scale={pw}:{ph}"
    cmd = ["ffmpeg", "-v", "error"]
    if seek_t > 0.1:
        cmd += ["-ss", f"{seek_t:.2f}"]
    cmd += _vob_input_fmt_args(first) + [
        "-i", first,
        "-vf", vf,
        "-frames:v", "1",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    expected = pw * ph * 3
    if len(raw) < expected:
        raise RuntimeError(f"Could not decode preview frame from {first} ({len(raw)}/{expected} bytes)")
    rgb_np = np.frombuffer(raw[:expected], dtype=np.uint8).reshape((ph, pw, 3)).copy()
    return rgb_np, disp_w, disp_h


def _resolve_target_size(src_w, src_h, dar_float, use_upscale):
    if use_upscale:
        target_h = 1080 if (500 <= src_h < 600) else (src_h * 2)
    else:
        target_h = src_h
    out_h = _even(target_h)
    out_w = _even(round(out_h * dar_float))
    return out_w, out_h


def _bt601_to_bt709_resize(y_batch, uv_batch, out_w, out_h, is_mps=False):
    import torch
    import torch.nn.functional as F

    out_dtype = y_batch.dtype
    work_dtype = out_dtype
    yf = y_batch.to(work_dtype)
    uv_up = F.interpolate(uv_batch.to(work_dtype) - 128.0, size=(yf.shape[2], yf.shape[3]), mode="bilinear", align_corners=False)
    un = uv_up[:, 0:1] * (1.0 / 224.0)
    vn = uv_up[:, 1:2] * (1.0 / 224.0)
    yn = (yf - 16.0) * (1.0 / 219.0)
    r = yn + 1.402 * vn
    g = yn - 0.344136 * un - 0.714136 * vn
    b = yn + 1.772 * un
    rgb = torch.cat((r, g, b), dim=1).clamp(0.0, 1.0)
    if rgb.shape[3] != out_w or rgb.shape[2] != out_h:
        rmode = "bilinear" if is_mps else "bicubic"
        rgb = F.interpolate(rgb, size=(out_h, out_w), mode=rmode, align_corners=False).clamp(0.0, 1.0)
    r2, g2, b2 = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y7 = 0.2126 * r2 + 0.7152 * g2 + 0.0722 * b2
    out_y = (16.0 + 219.0 * y7).clamp(0.0, 255.0)
    out_u = 128.0 + 224.0 * ((b2 - y7) / 1.8556)
    out_v = 128.0 + 224.0 * ((r2 - y7) / 1.5748)
    out_uv = F.avg_pool2d(torch.cat((out_u, out_v), dim=1), 2, stride=2).clamp(0.0, 255.0)
    return out_y.to(out_dtype), out_uv.to(out_dtype)


def _hash32_i64(x):
    """Bit-exact 32-bit SplitMix/Murmur finalizer using int64 (identical on CUDA, MPS, CPU)."""
    h = x & 0xFFFFFFFF
    if hasattr(h, "device") and h.device.type == "mps":
        h = ((h ^ (h // 65536)) * 0x7FEB352D) & 0xFFFFFFFF
        h = ((h ^ (h // 32768)) * 0x846CA68B) & 0xFFFFFFFF
        return (h ^ (h // 65536)) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    h = ((h ^ (h >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return (h ^ (h >> 16)) & 0xFFFFFFFF


def _make_grain_kernel_and_idx(h, w, device):
    import torch

    kernel = (
        torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=device, dtype=torch.float32) / 6.0
    ).view(1, 1, 3, 3)
    pix_idx = torch.arange(h * w, device=device, dtype=torch.int64).view(1, 1, h, w)
    return kernel, pix_idx


def _read_exact_into(stream, mv):
    """Read exactly len(mv) bytes into a writable buffer/memoryview without extra copies."""
    got = 0
    total = len(mv)
    while got < total:
        n = stream.readinto(mv[got:])
        if not n:
            return got
        got += n
    return got


def _deterministic_grain_field(pix_idx, frame_idx, seed, kernel_3x3, batch_size=1):
    """Generate deterministic cross-platform unit-std ~1.3px Gaussian grain [B,1,H,W]."""
    import torch
    import torch.nn.functional as F

    b = int(batch_size)
    if b <= 1:
        base = pix_idx + int(frame_idx) * 0x9E3779B1 + int(seed) * 0x85EBCA77
    else:
        f_idx_t = torch.arange(
            int(frame_idx), int(frame_idx) + b, device=pix_idx.device, dtype=torch.int64
        ).view(b, 1, 1, 1)
        base = pix_idx + f_idx_t * 0x9E3779B1 + int(seed) * 0x85EBCA77
    h1 = _hash32_i64(base ^ 0xA5A5A5A5)
    h2 = _hash32_i64((base + 0xC2B2AE3D) ^ 0x5A5A5A5A)
    u1 = ((h1.float() + 0.5) * (1.0 / 4294967296.0)).clamp(1e-7, 1.0 - 1e-7)
    u2 = (h2.float() + 0.5) * (1.0 / 4294967296.0)
    g = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos((2.0 * math.pi) * u2)
    return F.conv2d(g, kernel_3x3, padding=1)


def _midtone_grain_weight(yf):
    """Midtone bell weight: zero grain in pure black (<=16) and blown highlights (>=235)."""
    yn = ((yf - 16.0) * (1.0 / 219.0)).clamp(0.0, 1.0)
    return (4.0 * yn * (1.0 - yn)).clamp(0.0, 1.0).pow(0.75)


def _add_film_grain_luma(y_t, strength, kernel_3x3, pix_idx, frame_idx, seed):
    """Apply subtle, deterministic, midtone-weighted organic monochrome film grain (~1.3 px soft)."""
    g_soft = _deterministic_grain_field(pix_idx, frame_idx, seed, kernel_3x3, batch_size=y_t.shape[0]).to(y_t.dtype)
    w = _midtone_grain_weight(y_t)
    return (y_t + g_soft * (float(strength) * w)).clamp(0.0, 255.0)


class AdaptiveVhsDeflicker:
    """
    Streaming, scene-cut-aware, per-segment adaptive VHS chroma deflicker (v3):
      - `mode="auto"` (default): runs a lightweight localized 4–12 Hz FFT detector on a
        24x32 downsampled UV/Y buffer inside the 37-frame sliding window. Clean scenes
        are bypassed bit-for-bit untouched; flickering scenes ramp smoothly 0 -> 1.
      - `mode="on"`: forces the v3 filter on every frame.
      - `mode="off"`: disabled.

    Active frames apply:
      1) 37-frame (fps-scaled) blur-edge-gated + flash-deadzone temporal median on U/V.
      2) 23-frame (fps-scaled) low-frequency edge-gated luma flash offset (zero smearing).
      3) Flash-gated single-frame 3-tap horizontal PAL 4.43 MHz cross-luminance notch.
    """

    def __init__(self, device, fps=50.0, mode="auto", pix_dtype=None):
        from collections import deque
        import torch

        self.device = device
        self.fps = max(10.0, float(fps))
        self.mode = str(mode or "auto").strip().lower()
        if self.mode not in ("auto", "on", "off"):
            self.mode = "auto"
        self.use_cuda = (device.type == "cuda")
        self.pix_dtype = pix_dtype if pix_dtype is not None else (torch.float16 if self.use_cuda else torch.float32)
        self.aux_dtype = torch.float16 if self.use_cuda else torch.float32

        self.half_uv = max(7, min(18, int(round(0.36 * self.fps))))
        self.half_y = max(5, min(11, int(round(0.22 * self.fps))))
        self.win_size = 2 * self.half_uv + 1
        self.ramp_frames = max(6, int(round(0.24 * self.fps)))
        self.hold_max = max(25, int(round(2.5 * self.fps)))
        self.eval_step = max(6, int(round(0.20 * self.fps)))
        self.min_fft_frames = max(24, int(round(0.60 * self.fps)))
        self.cut_thresh = 15.0

        self.buf = deque()
        self._next_emit_pos = 0
        self._prev_yb = None
        self.alpha = 1.0 if self.mode == "on" else 0.0
        self.hold_left = 0
        self._consec_hits = 0
        self.eval_counter = 0
        self.flicker_detected = (self.mode == "on")

        self.total_frames = 0
        self.active_frames = 0
        self._raw_active_ranges = []

    def _compute_aux(self, y_t, uv_t):
        import torch
        import torch.nn.functional as F

        yf = y_t.to(self.aux_dtype)
        uvf = uv_t.to(self.aux_dtype)
        yuv = F.avg_pool2d(yf, kernel_size=2, stride=2)  # [1, 1, UH, UW]
        yb = F.avg_pool2d(yuv, kernel_size=5, stride=1, padding=2)  # [1, 1, UH, UW]
        pad = F.pad(yb, (1, 1, 1, 1), mode="replicate")
        gx = 0.5 * (pad[:, :, 1:-1, 2:] - pad[:, :, 1:-1, :-2])
        gy = 0.5 * (pad[:, :, 2:, 1:-1] - pad[:, :, :-2, 1:-1])
        gb = torch.sqrt(gx * gx + gy * gy + 1e-4)

        yb_2d = yb[0, 0]
        gb_2d = gb[0, 0]
        if self._prev_yb is None:
            cut_mad_t = torch.zeros((1,), device=yb_2d.device, dtype=self.aux_dtype)
        else:
            cut_mad_t = (yb_2d - self._prev_yb).abs().mean().reshape(1)
        self._prev_yb = yb_2d.detach()

        sm_packed_t = None
        if self.mode == "auto":
            # Keep FFT probes on GPU and lazily drain them in a single batched D2H copy
            if yuv.device.type == "mps" and (yuv.shape[2] % 24 != 0 or yuv.shape[3] % 32 != 0):
                sm_y_t = F.adaptive_avg_pool2d(yuv.cpu(), (24, 32)).to(yuv.device).reshape(-1)
                sm_uv_t = F.adaptive_avg_pool2d(uvf.cpu(), (24, 32)).to(yuv.device).reshape(-1)
            else:
                sm_y_t = F.adaptive_avg_pool2d(yuv, (24, 32)).reshape(-1)
                sm_uv_t = F.adaptive_avg_pool2d(uvf, (24, 32)).reshape(-1)
            sm_packed_t = torch.cat((sm_y_t, sm_uv_t), dim=0)
        return yb_2d, gb_2d, cut_mad_t, sm_packed_t

    def _resolve_pending_cpu(self):
        import torch

        pending_idxs = [k for k, e in enumerate(self.buf) if e[5] is None]
        if not pending_idxs:
            return
        mads_t = torch.stack([self.buf[k][9] for k in pending_idxs], dim=0)  # [M, 1]
        if self.mode == "auto":
            sms_t = torch.stack([self.buf[k][10] for k in pending_idxs], dim=0)  # [M, 3*24*32]
            packed_np = torch.cat((mads_t, sms_t), dim=1).float().cpu().numpy()
            n_cell = 24 * 32
            for row_i, k in enumerate(pending_idxs):
                row = packed_np[row_i]
                entry = self.buf[k]
                entry[5] = bool(row[0] > self.cut_thresh)
                entry[6] = row[1 : 1 + n_cell].reshape(24, 32)
                entry[7] = row[1 + n_cell : 1 + 2 * n_cell].reshape(24, 32)
                entry[8] = row[1 + 2 * n_cell : 1 + 3 * n_cell].reshape(24, 32)
                entry[9] = None
                entry[10] = None
        else:
            mad_np = mads_t.float().cpu().numpy()
            for row_i, k in enumerate(pending_idxs):
                entry = self.buf[k]
                entry[5] = bool(mad_np[row_i, 0] > self.cut_thresh)
                entry[9] = None
                entry[10] = None

    def _same_scene_bounds(self, c, half):
        self._resolve_pending_cpu()
        n = len(self.buf)
        lo = c
        lo_lim = max(0, c - half)
        while lo > lo_lim:
            if self.buf[lo][5]:  # cut_from_prev
                break
            lo -= 1
        hi = c + 1
        hi_lim = min(n, c + half + 1)
        while hi < hi_lim:
            if self.buf[hi][5]:  # cut_from_prev
                break
            hi += 1
        return lo, hi

    def _eval_flicker_window(self, c):
        import numpy as np

        self._resolve_pending_cpu()
        lo, hi = self._same_scene_bounds(c, self.half_uv)
        n = hi - lo
        if n < self.min_fft_frames:
            return False, 0, 0.0

        ys = np.stack([self.buf[k][6] for k in range(lo, hi)], axis=0)
        if float(np.abs(ys[1:] - ys[:-1]).mean(axis=(1, 2)).max()) > 12.0:
            return False, 0, 0.0
        us = np.stack([self.buf[k][7] for k in range(lo, hi)], axis=0)
        vs = np.stack([self.buf[k][8] for k in range(lo, hi)], axis=0)

        y0 = ys - ys.mean(axis=0, keepdims=True)
        u0 = us - us.mean(axis=0, keepdims=True)
        v0 = vs - vs.mean(axis=0, keepdims=True)

        freqs = np.fft.rfftfreq(n, d=1.0 / self.fps)
        band = (freqs >= 4.0) & (freqs <= 12.5)
        low = (freqs >= 0.8) & (freqs < 4.0)
        if not np.any(band):
            return False, 0, 0.0

        fy = np.fft.rfft(y0, axis=0)
        fu = np.fft.rfft(u0, axis=0)
        fv = np.fft.rfft(v0, axis=0)

        inv_n = 1.0 / float(n)
        uv_band_rms = np.sqrt(np.sum((np.abs(fu[band]) ** 2 + np.abs(fv[band]) ** 2), axis=0) * 2.0) * inv_n
        if np.any(low):
            uv_low_rms = np.sqrt(np.sum((np.abs(fu[low]) ** 2 + np.abs(fv[low]) ** 2), axis=0) * 2.0) * inv_n
            y_low_rms = np.sqrt(np.sum((np.abs(fy[low]) ** 2), axis=0) * 2.0) * inv_n
        else:
            uv_low_rms = 0.0
            y_low_rms = 0.0

        mask = (
            (uv_band_rms >= 3.5)
            & (uv_band_rms >= 0.75 * uv_low_rms)
            & (uv_band_rms / (y_low_rms + 3.0) >= 0.35)
        )
        n_blocks = int(mask.sum())
        if n_blocks < 12:
            return False, n_blocks, 0.0
        qual = np.sort(uv_band_rms[mask])[::-1]
        top38_mean = float(qual[:38].mean())
        return (top38_mean >= 4.0), n_blocks, top38_mean

    def _record_active(self, idx):
        if self._raw_active_ranges and idx == self._raw_active_ranges[-1][1] + 1:
            self._raw_active_ranges[-1][1] = idx
        else:
            self._raw_active_ranges.append([idx, idx])

    def _process_center(self, c):
        import torch
        import torch.nn.functional as F

        entry = self.buf[c]
        idx, y_c_t, uv_c_t = entry[0], entry[1], entry[2]

        if self.mode == "on":
            self.alpha = 1.0
        elif self.mode == "auto":
            if self.eval_counter == 0:
                hit, nb, top38 = self._eval_flicker_window(c)
                if hit:
                    self._consec_hits += 1
                    if self._consec_hits >= 2 or self.hold_left > 0 or (nb >= 20 and top38 >= 7.0):
                        self.hold_left = self.hold_max
                        self.flicker_detected = True
                else:
                    self._consec_hits = 0
            self.eval_counter = (self.eval_counter + 1) % self.eval_step
            if self.hold_left > 0:
                self.hold_left -= 1
                self.alpha = min(1.0, self.alpha + 1.0 / self.ramp_frames)
            else:
                self.alpha = max(0.0, self.alpha - 1.0 / self.ramp_frames)
        else:
            self.alpha = 0.0

        self.total_frames += 1
        if self.alpha <= 1e-4:
            return (idx, y_c_t, uv_c_t, False)

        seg_lo, seg_hi = self._same_scene_bounds(c, self.half_uv)
        if seg_hi - seg_lo < 3:
            return (idx, y_c_t, uv_c_t, False)

        self.active_frames += 1
        if self.alpha > 0.05:
            self._record_active(idx)

        # 1) Chroma 37-frame blur-edge-gated + flash-deadzone temporal median
        u_w = torch.stack([self.buf[k][2][0, 0] for k in range(seg_lo, seg_hi)], dim=0).to(self.pix_dtype)
        v_w = torch.stack([self.buf[k][2][0, 1] for k in range(seg_lo, seg_hi)], dim=0).to(self.pix_dtype)
        g_w = torch.stack([self.buf[k][4] for k in range(seg_lo, seg_hi)], dim=0).to(self.pix_dtype)
        yb_w = torch.stack([self.buf[k][3] for k in range(seg_lo, seg_hi)], dim=0).to(self.pix_dtype)

        med_u = u_w.median(dim=0).values
        med_v = v_w.median(dim=0).values
        med_g = g_w.median(dim=0).values
        med_yb = yb_w.median(dim=0).values

        ci = c - seg_lo
        u_c = u_w[ci]
        v_c = v_w[ci]
        g_c = g_w[ci]
        yb_c = yb_w[ci]

        ed = F.avg_pool2d((g_c - med_g).abs()[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
        dy_g = F.avg_pool2d((yb_c - med_yb).abs()[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
        dy_exc = torch.clamp(dy_g - 12.0, min=0.0)
        w_uv = torch.exp(-((ed / 6.0) ** 2) - ((dy_exc / 8.0) ** 2))
        u_f = w_uv * med_u + (1.0 - w_uv) * u_c
        v_f = w_uv * med_v + (1.0 - w_uv) * v_c

        # 2a) Low-freq Luma 23-frame edge-gated flash removal (smooth offset -> zero edge smearing)
        y_lo, y_hi = self._same_scene_bounds(c, self.half_y)
        ys_lo = y_lo - seg_lo
        ys_hi = y_hi - seg_lo
        if ys_lo == 0 and ys_hi == (seg_hi - seg_lo):
            med_gy = med_g
            med_yby = med_yb
        else:
            med_gy = g_w[ys_lo:ys_hi].median(dim=0).values
            med_yby = yb_w[ys_lo:ys_hi].median(dim=0).values

        edy = F.avg_pool2d((g_c - med_gy).abs()[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
        dyy = F.avg_pool2d((yb_c - med_yby).abs()[None, None], kernel_size=5, stride=1, padding=2)[0, 0]
        dyy_exc = torch.clamp(dyy - 12.0, min=0.0)
        w_y_uv = torch.exp(-((edy / 4.0) ** 2) - ((dyy_exc / 6.0) ** 2))
        dy_uv = torch.clamp(med_yby - yb_c, -14.0, 14.0) * w_y_uv * 0.90

        h_full, w_full = y_c_t.shape[2], y_c_t.shape[3]
        dy_full = F.interpolate(
            dy_uv[None, None], size=(h_full, w_full), mode="bilinear", align_corners=False
        )[0, 0]
        y_c_2d = y_c_t[0, 0].to(self.pix_dtype)
        y_base = torch.clamp(y_c_2d + dy_full, 0.0, 255.0)

        # 2b) Flash-gated single-frame 3-tap horizontal PAL cross-luminance notch
        chroma_delta = (u_c - u_f).abs() + (v_c - v_f).abs()
        chroma_delta = F.avg_pool2d(chroma_delta[None, None], kernel_size=3, stride=1, padding=1)[0, 0]
        flash_mask_uv = torch.clamp((chroma_delta - 3.0) / 10.0, 0.0, 1.0)
        flash_mask = F.interpolate(
            flash_mask_uv[None, None], size=(h_full, w_full), mode="bilinear", align_corners=False
        )[0, 0]
        y_pad = F.pad(y_base[None, None], (1, 1, 0, 0), mode="replicate")
        y_notch = (y_pad[:, :, :, :-2] + y_pad[:, :, :, 1:-1] + y_pad[:, :, :, 2:])[0, 0] / 3.0
        y_f = torch.clamp(flash_mask * y_notch + (1.0 - flash_mask) * y_base, 0.0, 255.0)

        if self.alpha < 0.999:
            a = float(self.alpha)
            y_out_2d = torch.clamp(a * y_f + (1.0 - a) * y_c_2d, 0.0, 255.0)
            u_out_2d = torch.clamp(a * u_f + (1.0 - a) * u_c, 0.0, 255.0)
            v_out_2d = torch.clamp(a * v_f + (1.0 - a) * v_c, 0.0, 255.0)
        else:
            y_out_2d = y_f
            u_out_2d = u_f.clamp(0.0, 255.0)
            v_out_2d = v_f.clamp(0.0, 255.0)

        y_out = y_out_2d[None, None].to(self.pix_dtype)
        uv_out = torch.stack((u_out_2d, v_out_2d), dim=0)[None].to(self.pix_dtype)
        return (idx, y_out, uv_out, True)

    def push(self, idx, y_t, uv_t):
        if self.mode == "off":
            self.total_frames += 1
            return [(idx, y_t, uv_t, False)]
        yb_2d, gb_2d, cut_mad_t, sm_packed_t = self._compute_aux(y_t, uv_t)
        self.buf.append([idx, y_t, uv_t, yb_2d, gb_2d, None, None, None, None, cut_mad_t, sm_packed_t])
        if len(self.buf) < self.half_uv + 1:
            return []
        res = self._process_center(self._next_emit_pos)
        if self._next_emit_pos < self.half_uv:
            self._next_emit_pos += 1
        else:
            self.buf.popleft()
        return [res]

    def flush(self):
        if self.mode == "off" or not self.buf:
            return []
        out = []
        n = len(self.buf)
        while self._next_emit_pos < n:
            out.append(self._process_center(self._next_emit_pos))
            self._next_emit_pos += 1
        self.buf.clear()
        self._next_emit_pos = 0
        return out

    def merged_segments(self):
        if not self._raw_active_ranges:
            return []
        gap = int(round(5.0 * self.fps))
        merged = [list(self._raw_active_ranges[0])]
        for st, en in self._raw_active_ranges[1:]:
            if st - merged[-1][1] <= gap:
                merged[-1][1] = en
            else:
                merged.append([st, en])
        return [(s, e) for s, e in merged]

    def summary_str(self):
        pct = (100.0 * self.active_frames / self.total_frames) if self.total_frames > 0 else 0.0
        n_seg = len(self.merged_segments())
        return (
            f"VHS Deflicker ({self.mode.upper()}): "
            f"{self.active_frames}/{self.total_frames} kepkocka ({pct:.1f}%, {n_seg} szakasz)"
        )


def render_vob_group(
    vob_paths,
    out_path,
    upscale=None,
    ai_denoise=False,
    interp=False,
    cq=22,
    bit10=True,
    sharpen=0.25,
    vhs_chroma_denoise=True,
    vhs_deflicker="auto",
    film_grain=None,
    grain_seed=None,
    ai_denoise_cb=None,
    cancel_event=None,
    max_seconds=None,
    start_frame=0,
    video_only_h265=False,
    grain_frame_offset=0,
    skip_first_rife_mid=False,
    progress_frame_offset=0,
    progress_total_override=None,
):
    """Restore & convert a DVD VOB Title Set (1 or more .VOB parts) into a single HEVC MP4 (or raw Annex-B HEVC part)."""
    import numpy as np
    import torch
    from vuze_cuda_render import _select_device, bilateral_denoise, cas_sharpen_luma

    info = probe_vob_group(vob_paths)
    src_w = info["width"]
    src_h = info["height"]
    is_interlaced = info["is_interlaced"]
    parity = info["parity"]
    dar_float = info["dar_float"]
    use_upscale = info["default_upscale"] if upscale is None else bool(upscale)
    use_rife = bool(interp) and info["can_rife"]
    is_sd = (src_h < 720)
    start_frame = max(0, int(start_frame or 0))
    grain_frame_offset = max(0, int(grain_frame_offset or 0))
    progress_frame_offset = max(0, int(progress_frame_offset or 0))

    out_w, out_h = _resolve_target_size(src_w, src_h, dar_float, use_upscale)
    base_fps_frac = info["out_fps_base_frac"]
    final_fps_frac = (base_fps_frac * 2) if use_rife else base_fps_frac
    out_fps_str = f"{final_fps_frac.numerator}/{final_fps_frac.denominator}"
    out_fps_val = float(final_fps_frac)

    dur_target = info["duration_est"]
    if max_seconds is not None and float(max_seconds) > 0:
        dur_target = min(dur_target, float(max_seconds)) if dur_target > 0 else float(max_seconds)
    est_in_frames = max(1, int(round(dur_target * float(base_fps_frac)))) if dur_target > 0 else 1
    max_base_frames = (
        int(round(float(max_seconds) * float(base_fps_frac)))
        if (max_seconds is not None and float(max_seconds) > 0)
        else None
    )
    if start_frame > 0 and max_base_frames is not None and start_frame >= max_base_frames:
        if video_only_h265:
            open(out_path, "wb").close()
        return {
            "out_path": out_path,
            "out_w": out_w,
            "out_h": out_h,
            "out_fps": out_fps_val,
            "out_frames": 0,
            "in_frames": 0,
            "ai_active": 0,
            "ai_total": 0,
            "used_rife": use_rife,
            "used_upscale": use_upscale,
            "grain_seed": int(grain_seed or 0),
            "grain_strength": 0.0,
        }

    print(
        f"VOB Mod: {info['ftype']} ({len(vob_paths)} resz) | {src_w}x{src_h} (DAR {info['dar']}) -> "
        f"{out_w}x{out_h} @ {out_fps_val:.2f} fps"
        + (f" [folytatas: {start_frame}. alap kepkockatol]" if start_frame > 0 else "")
    )
    if bool(interp) and not info["can_rife"]:
        if is_interlaced:
            print(f"RIFE 2x FPS: automatikusan kikapcsolva (valodi {info['out_fps_base']:.0f}p bwdif deinterlace!)")
        else:
            print(f"RIFE 2x FPS: automatikusan kikapcsolva (forras >= 50 fps: {info['fps']:.2f} fps)")

    device = _select_device()
    use_cuda = (device.type == "cuda")
    is_mps = (device.type == "mps")
    pix_dtype = torch.float16 if use_cuda else torch.float32

    df_mode = str(vhs_deflicker or "off").strip().lower()
    if df_mode not in ("auto", "on", "off"):
        df_mode = "auto"
    deflicker = (
        AdaptiveVhsDeflicker(device, fps=float(base_fps_frac), mode=df_mode, pix_dtype=pix_dtype)
        if df_mode in ("auto", "on")
        else None
    )

    # Gentle FastDVDnet at native SD resolution BEFORE upscale
    ai_denoiser = None
    if bool(ai_denoise):
        from vuze_fastdvdnet import AdaptiveFastDVDnet
        try:
            print("FastDVDnet AI denoise (VHS adaptiv: sigma=3.5..5.5, blend=0.55) betoltese...")
            ai_denoiser = AdaptiveFastDVDnet(
                device,
                is_360=False,
                min_sigma=3.5,
                max_sigma=5.5,
                detail_blend=0.55,
                force_active=False,
                allow_low_vram=True,
                eval_stride=4,
            )
        except Exception as exc:
            print(f"FIGYELEM: FastDVDnet kihagyva ({exc}).")
            ai_denoiser = None

    interpolator = None
    if use_rife:
        from vuze_rife import RifeInterpolator
        print("RIFE v4.25 2x FPS interpolator betoltese (scale=0.5)...")
        interpolator = RifeInterpolator(device, is_360=False, flow_scale=0.5)

    upscaler = None
    if use_upscale:
        from vuze_upscale import SpanUpscaler
        print("SPAN 2x AI upscaler betoltese (2xNomosUni_span_multijpg_ldl)...")
        upscaler = SpanUpscaler(device)

    # Encoder configuration (matches Vuze XR 10-bit HEVC quality)
    in_pix_fmt, out_pix_fmt, v_enc_args = _build_vob_encoder_config(
        use_cuda, bit10=bit10, cq=cq, raw_hevc=bool(video_only_h265)
    )

    sh_eff = (0.35 if use_upscale else 0.32) if (sharpen is None) else float(sharpen)
    if sharpen == 0.25 and use_upscale:
        sh_eff = 0.35
    elif sharpen == 0.25 and not use_upscale:
        sh_eff = 0.32

    grain_eff = (1.4 if use_upscale else 0.0) if (film_grain is None) else float(film_grain)
    grain_kernel = None
    grain_pix_idx = None
    grain_seed_eff = 0
    if grain_eff > 0.0:
        if grain_seed is None:
            grain_seed_eff = zlib.crc32(os.path.basename(out_path).encode("utf-8")) & 0x7FFFFFFF
            if grain_seed_eff == 0:
                grain_seed_eff = 199201
        else:
            grain_seed_eff = int(grain_seed) & 0x7FFFFFFF
        grain_kernel, grain_pix_idx = _make_grain_kernel_and_idx(out_h, out_w, device)

    grain_tag = f"grain=v1:seed={grain_seed_eff}:s={grain_eff:.2f}" if grain_eff > 0.0 else "grain=off"
    comment_str = (
        f"vuze_cuda_render | VOB/VHS | {info['ftype']} | {out_w}x{out_h} | "
        f"deflicker={df_mode} | upscale={'SPAN-2x' if upscaler is not None else 'bicubic'} | "
        f"cas={sh_eff:.2f} | {grain_tag} | https://github.com/hgabor47/vuzexr_cuda_render"
    )

    if use_cuda:
        vram_gb = torch.cuda.get_device_properties(device).total_memory / float(1024 ** 3)
        if out_w * out_h <= 2_500_000:
            finish_batch_size = 4 if vram_gb >= 10.0 else 2
        elif out_w * out_h <= 5_000_000:
            finish_batch_size = 2 if vram_gb >= 10.0 else 1
        else:
            finish_batch_size = 1
    else:
        finish_batch_size = 1

    print(
        f"Pipeline (VOB/VHS): {f'bwdif 50/60p ({parity})' if is_interlaced else 'progressziv'} | "
        f"Deflicker={df_mode.upper()} | "
        f"ChromaDN={'on' if vhs_chroma_denoise else 'off'} | "
        f"AI-DN={'FastDVDnet(3.5..5.5)' if ai_denoiser is not None else 'off'} | "
        f"RIFE={'2x' if interpolator is not None else 'off'} | "
        f"Upscale={'SPAN 2x' if upscaler is not None else 'bicubic'} | "
        f"CAS={sh_eff:.2f} | Grain={grain_eff:.2f}" + (f" (seed={grain_seed_eff})" if grain_eff > 0.0 else "") +
        f" | CQ={cq} | Batch={finish_batch_size} | {'10-bit' if bit10 else '8-bit'} ({in_pix_fmt})"
    )

    concat_in = _concat_spec(vob_paths)
    fmt_args = _vob_input_fmt_args(vob_paths)
    df_warmup = max(10, deflicker.half_uv + 5) if deflicker is not None else 10
    warmup_start = max(0, start_frame - df_warmup) if start_frame > 0 else 0
    dec_cmd = ["ffmpeg", "-v", "error", "-fflags", "+genpts+discardcorrupt"] + fmt_args + ["-i", concat_in]
    vf_parts = []
    if is_interlaced:
        vf_parts.append(f"bwdif=mode=1:parity={parity}:deint=all")
    vf_parts.append(f"scale={src_w}:{src_h}:flags=lanczos")
    if start_frame > 0:
        vf_parts.append(f"select=gte(n\\,{warmup_start})")
    if vf_parts:
        dec_cmd += ["-vf", ",".join(vf_parts)]
    if start_frame > 0:
        dec_cmd += ["-fps_mode", "passthrough"]
    elif max_seconds is not None and float(max_seconds) > 0:
        dec_cmd += ["-t", f"{float(max_seconds):.3f}"]
    dec_cmd += ["-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]

    if video_only_h265:
        enc_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", in_pix_fmt,
            "-s", f"{out_w}x{out_h}", "-r", out_fps_str,
            "-i", "-",
        ] + v_enc_args + [
            "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
            "-pix_fmt", out_pix_fmt,
            "-f", "hevc",
            out_path,
        ]
    else:
        enc_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", in_pix_fmt,
            "-s", f"{out_w}x{out_h}", "-r", out_fps_str,
            "-i", "-",
            "-fflags", "+genpts+discardcorrupt",
        ]
        if max_seconds is not None and float(max_seconds) > 0:
            enc_cmd += ["-t", f"{float(max_seconds):.3f}"]
        enc_cmd += fmt_args + ["-i", concat_in, "-map", "0:v:0", "-map", "1:a:0?"]
        enc_cmd += v_enc_args + [
            "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
            "-pix_fmt", out_pix_fmt,
            "-c:a", "aac", "-b:a", "256k",
            "-metadata", f"comment={comment_str}",
            "-movflags", "+faststart",
        ]
        if max_seconds is not None and float(max_seconds) > 0:
            enc_cmd += ["-shortest"]
        enc_cmd.append(out_path)

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    y_size = src_w * src_h
    uv_size = y_size // 4
    frame_bytes = y_size + 2 * uv_size

    out_y_elems = out_w * out_h
    out_uv_elems = (out_w // 2) * (out_h // 2)
    frame_out_elems = out_y_elems + 2 * out_uv_elems
    n_out_slots = 4

    stop_event = threading.Event()
    err_box = []

    if use_cuda:
        slot_dtype = torch.uint16 if in_pix_fmt in ("p010le", "yuv420p10le") else torch.uint8
        h_in_slots = [torch.empty(frame_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        h_in_mvs = [memoryview(t.numpy()) for t in h_in_slots]
        in_events = [None, None]
        in_slot_idx = 0

        h_out_slots = [
            torch.empty((finish_batch_size, frame_out_elems), dtype=slot_dtype, pin_memory=True)
            for _ in range(n_out_slots)
        ]
        h_out_nps = [t.numpy() for t in h_out_slots]
        q_free = queue.Queue(maxsize=n_out_slots)
        for _si in range(n_out_slots):
            q_free.put(_si)
        q_out = queue.Queue(maxsize=n_out_slots)

        def _writer():
            try:
                while True:
                    item = q_out.get()
                    if item is None:
                        break
                    slot_i, n_b, ev = item
                    ev.synchronize()
                    enc.stdin.write(memoryview(h_out_nps[slot_i][:n_b]).cast("B"))
                    q_free.put(slot_i)
            except Exception as exc:
                err_box.append(str(exc))
                stop_event.set()
            finally:
                try:
                    enc.stdin.close()
                except OSError:
                    pass
    else:
        q_free = None
        q_out = queue.Queue(maxsize=8)

        def _writer():
            try:
                while True:
                    item = q_out.get()
                    if item is None:
                        break
                    enc.stdin.write(item)
            except Exception as exc:
                err_box.append(str(exc))
                stop_event.set()
            finally:
                try:
                    enc.stdin.close()
                except OSError:
                    pass

    t_write = threading.Thread(target=_writer, daemon=True)
    t_write.start()

    out_frames = 0
    in_idx = warmup_start
    prev_y_ref = None
    prev_uv_ema = None
    valid_y_in = torch.ones((1, 1, src_h, src_w), device=device, dtype=torch.bool)
    valid_uv_in = torch.ones((1, 1, src_h // 2, src_w // 2), device=device, dtype=torch.bool)
    valid_y_out = torch.ones((1, 1, out_h, out_w), device=device, dtype=torch.bool)
    prog_total = int(progress_total_override) if (progress_total_override and int(progress_total_override) > 0) else est_in_frames
    pending_y = []
    pending_uv = []

    def _pack_batch_and_write(yb, uvb):
        nonlocal out_frames
        if stop_event.is_set():
            return False
        bsz = int(yb.shape[0])
        if in_pix_fmt == "p010le":
            y10 = torch.round(yb[:, 0].clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) * 64
            u10 = torch.round(uvb[:, 0].clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) * 64
            v10 = torch.round(uvb[:, 1].clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) * 64
            if use_cuda:
                y10, u10, v10 = y10.to(torch.uint16), u10.to(torch.uint16), v10.to(torch.uint16)
            uv10 = torch.stack((u10, v10), dim=-1).reshape(bsz, -1)
            packed = torch.cat((y10.reshape(bsz, -1), uv10), dim=1)
        elif in_pix_fmt == "yuv420p10le":
            y10 = torch.round(yb[:, 0].clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32)
            u10 = torch.round(uvb[:, 0].clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32)
            v10 = torch.round(uvb[:, 1].clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32)
            if use_cuda:
                y10, u10, v10 = y10.to(torch.uint16), u10.to(torch.uint16), v10.to(torch.uint16)
            packed = torch.cat((y10.reshape(bsz, -1), u10.reshape(bsz, -1), v10.reshape(bsz, -1)), dim=1)
        else:
            y8 = yb[:, 0].clamp(0.0, 255.0).to(torch.uint8)
            u8 = uvb[:, 0].clamp(0.0, 255.0).to(torch.uint8)
            v8 = uvb[:, 1].clamp(0.0, 255.0).to(torch.uint8)
            packed = torch.cat((y8.reshape(bsz, -1), u8.reshape(bsz, -1), v8.reshape(bsz, -1)), dim=1)

        if use_cuda:
            slot_i = None
            while not stop_event.is_set():
                try:
                    slot_i = q_free.get(timeout=0.5)
                    break
                except queue.Empty:
                    continue
            if slot_i is None:
                return False
            h_out_slots[slot_i][:bsz].copy_(packed, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record()
            while not stop_event.is_set():
                try:
                    q_out.put((slot_i, bsz, ev), timeout=0.5)
                    out_frames += bsz
                    return True
                except queue.Full:
                    continue
            return False

        if in_pix_fmt in ("p010le", "yuv420p10le"):
            raw_bytes = packed.cpu().numpy().astype(np.uint16, copy=False).tobytes()
        else:
            raw_bytes = packed.cpu().numpy().tobytes()
        while not stop_event.is_set():
            try:
                q_out.put(raw_bytes, timeout=0.5)
                out_frames += bsz
                return True
            except queue.Full:
                continue
        return False

    def _flush_finish_batch():
        if not pending_y:
            return True
        by = pending_y[0] if len(pending_y) == 1 else torch.cat(pending_y, dim=0)
        buv = pending_uv[0] if len(pending_uv) == 1 else torch.cat(pending_uv, dim=0)
        pending_y.clear()
        pending_uv.clear()

        if upscaler is not None:
            oy, ouv = upscaler.upscale_yuv(by, buv, out_wh=(out_w, out_h), src_bt601=is_sd)
        elif is_sd:
            oy, ouv = _bt601_to_bt709_resize(by, buv, out_w, out_h, is_mps=is_mps)
        else:
            import torch.nn.functional as F
            rmode = "bilinear" if is_mps else "bicubic"
            oy = F.interpolate(by.to(pix_dtype), size=(out_h, out_w), mode=rmode, align_corners=False).clamp(0.0, 255.0)
            ouv = F.interpolate(buv.to(pix_dtype), size=(out_h // 2, out_w // 2), mode="bilinear", align_corners=False).clamp(0.0, 255.0)

        if sh_eff > 0.0:
            oy = cas_sharpen_luma(oy.to(pix_dtype), valid_y_out, sh_eff)
        if grain_eff > 0.0 and grain_kernel is not None and grain_pix_idx is not None:
            oy = _add_film_grain_luma(
                oy, grain_eff, grain_kernel, grain_pix_idx, grain_frame_offset + out_frames, grain_seed_eff
            )
        return _pack_batch_and_write(oy, ouv)

    def _finish_frame(ry, ruv):
        pending_y.append(ry)
        pending_uv.append(ruv)
        if len(pending_y) >= finish_batch_size:
            return _flush_finish_batch()
        return True

    def _emit_with_optional_rife(r_idx, ry, ruv):
        if r_idx < start_frame:
            if interpolator is not None and r_idx == (start_frame - 1):
                interpolator.prime(ry, ruv)
            return True
        if interpolator is None:
            return _finish_frame(ry, ruv)
        if r_idx == 0:
            interpolator.prime(ry, ruv)
            return _finish_frame(ry, ruv)
        if start_frame > 0 and r_idx == start_frame:
            if skip_first_rife_mid or interpolator.prev_y is None:
                interpolator.prime(ry, ruv)
                return _finish_frame(ry, ruv)
        mid_y, mid_uv = interpolator.step(ry, ruv)
        return _finish_frame(mid_y, mid_uv) and _finish_frame(ry, ruv)

    def _process_restored_frame(f_idx, f_y, f_uv):
        nonlocal prev_y_ref, prev_uv_ema
        # 1) VHS chroma denoise (bilateral UV + pure-GPU motion-gated temporal UV smoothing)
        if vhs_chroma_denoise:
            f_uv = bilateral_denoise(f_uv, valid_uv_in, 0.45, is_chroma=True)
            fy_p = f_y.to(pix_dtype)
            if prev_y_ref is not None and prev_uv_ema is not None:
                fuv_p = f_uv.to(pix_dtype)
                mad_t = (fy_p - prev_y_ref).abs().mean()
                f_uv = torch.where(mad_t < 18.0, 0.72 * fuv_p + 0.28 * prev_uv_ema, fuv_p)
            prev_y_ref = fy_p
            prev_uv_ema = f_uv.to(pix_dtype)

        # 2) Optional gentle FastDVDnet at native SD resolution BEFORE upscale
        if ai_denoiser is None:
            return _emit_with_optional_rife(f_idx, f_y, f_uv)
        ready = ai_denoiser.push(f_idx, f_y, f_uv, valid_y_in, valid_uv_in, iso_val=None)
        for r_idx, r_y, r_uv, _rvy, _rvuv, _used_ai in ready:
            if not _emit_with_optional_rife(r_idx, r_y, r_uv):
                return False
        return True

    normal_eof = False
    cancelled = False
    try:
        with torch.no_grad():
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
                if start_frame > 0 and max_base_frames is not None and in_idx >= max_base_frames:
                    normal_eof = True
                    break
                if use_cuda:
                    s_in = in_slot_idx
                    if in_events[s_in] is not None:
                        in_events[s_in].synchronize()
                    n_read = _read_exact_into(dec.stdout, h_in_mvs[s_in])
                    if n_read < frame_bytes:
                        normal_eof = True
                        break
                    g_raw = h_in_slots[s_in].to(device, non_blocking=True)
                    ev_in = torch.cuda.Event()
                    ev_in.record()
                    in_events[s_in] = ev_in
                    in_slot_idx = s_in ^ 1
                    cur_y = g_raw[:y_size].view(1, 1, src_h, src_w).to(pix_dtype)
                    cur_uv = g_raw[y_size:].view(1, 2, src_h // 2, src_w // 2).to(pix_dtype)
                else:
                    raw = dec.stdout.read(frame_bytes)
                    if not raw or len(raw) < frame_bytes:
                        normal_eof = True
                        break
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    y_np = arr[:y_size].reshape((1, 1, src_h, src_w))
                    u_np = arr[y_size:y_size + uv_size].reshape((1, 1, src_h // 2, src_w // 2))
                    v_np = arr[y_size + uv_size:].reshape((1, 1, src_h // 2, src_w // 2))
                    cur_y = torch.from_numpy(y_np.copy()).to(device).to(pix_dtype)
                    cur_uv = torch.cat(
                        (
                            torch.from_numpy(u_np.copy()).to(device).to(pix_dtype),
                            torch.from_numpy(v_np.copy()).to(device).to(pix_dtype),
                        ),
                        dim=1,
                    )

                if deflicker is None:
                    if not _process_restored_frame(in_idx, cur_y, cur_uv):
                        break
                else:
                    aborted = False
                    for d_idx, d_y, d_uv, _d_act in deflicker.push(in_idx, cur_y, cur_uv):
                        if not _process_restored_frame(d_idx, d_y, d_uv):
                            aborted = True
                            break
                    if aborted:
                        break

                in_idx += 1
                emitted_base = in_idx - start_frame
                if emitted_base > 0 and emitted_base % 50 == 0:
                    dn_sfx = ""
                    if ai_denoiser is not None and ai_denoiser.frame_log:
                        _, sig_l, alp_l = ai_denoiser.frame_log[-1]
                        dn_sfx = f" | AI-DN ON (s={sig_l:.1f})" if (alp_l > 1e-4 and sig_l > 0.0) else " | AI-DN skip"
                        if ai_denoise_cb is not None:
                            ai_expected = max(prog_total, in_idx, start_frame + ai_denoiser.total_frames)
                            ai_samples = [(s, a) for _, s, a in ai_denoiser.frame_log]
                            if start_frame > 0:
                                ai_denoise_cb(
                                    ai_samples,
                                    ai_expected,
                                    ai_denoiser.active_frames,
                                    ai_denoiser.total_frames,
                                    ai_denoiser.avg_sigma(),
                                    False,
                                    start_frame,
                                )
                            else:
                                ai_denoise_cb(
                                    ai_samples,
                                    ai_expected,
                                    ai_denoiser.active_frames,
                                    ai_denoiser.total_frames,
                                    ai_denoiser.avg_sigma(),
                                    False,
                                )
                    shown_cur = (progress_frame_offset + out_frames) if (start_frame > 0 and progress_total_override) else in_idx
                    print(f"Renderelve: {shown_cur}/{max(prog_total, shown_cur)} kepkocka{dn_sfx}")

            if normal_eof and not stop_event.is_set():
                if deflicker is not None:
                    for d_idx, d_y, d_uv, _d_act in deflicker.flush():
                        if not _process_restored_frame(d_idx, d_y, d_uv):
                            break
                if ai_denoiser is not None and not stop_event.is_set():
                    for r_idx, r_y, r_uv, _rvy, _rvuv, _used_ai in ai_denoiser.flush():
                        if not _emit_with_optional_rife(r_idx, r_y, r_uv):
                            break
                    if ai_denoise_cb is not None:
                        ai_expected = max(prog_total, in_idx, start_frame + ai_denoiser.total_frames)
                        ai_samples = [(s, a) for _, s, a in ai_denoiser.frame_log]
                        if start_frame > 0:
                            ai_denoise_cb(
                                ai_samples,
                                ai_expected,
                                ai_denoiser.active_frames,
                                ai_denoiser.total_frames,
                                ai_denoiser.avg_sigma(),
                                True,
                                start_frame,
                            )
                        else:
                            ai_denoise_cb(
                                ai_samples,
                                ai_expected,
                                ai_denoiser.active_frames,
                                ai_denoiser.total_frames,
                                ai_denoiser.avg_sigma(),
                                True,
                            )
                if interpolator is not None and in_idx > start_frame and interpolator.prev_y is not None:
                    _finish_frame(interpolator.prev_y, interpolator.prev_uv)
                _flush_finish_batch()

            keep_partial_cancel = bool(cancelled and not video_only_h265 and out_frames >= 500)
            if keep_partial_cancel and not stop_event.is_set():
                _flush_finish_batch()
            if cancelled and not keep_partial_cancel:
                stop_event.set()
            while not stop_event.is_set():
                try:
                    q_out.put(None, timeout=0.5)
                    break
                except queue.Full:
                    continue
    finally:
        keep_partial_cancel = bool(cancelled and not video_only_h265 and out_frames >= 500)
        if (not normal_eof and not keep_partial_cancel) or err_box:
            stop_event.set()
        if dec.poll() is None and (not normal_eof):
            dec.terminate()
        t_write.join(timeout=120.0)
        if not normal_eof and not keep_partial_cancel:
            if enc.poll() is None:
                enc.terminate()
        try:
            dec.stdout.close()
        except OSError:
            pass
        rc_d = dec.wait()
        if keep_partial_cancel:
            try:
                rc_e = enc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                enc.terminate()
                rc_e = enc.wait()
        else:
            rc_e = enc.wait()

    if cancel_event is not None and cancel_event.is_set():
        if not video_only_h265 and out_frames >= 500 and os.path.isfile(out_path):
            print(f"Reszleges fajl megtartva ({out_frames} kepkocka) — a CONTINUE gombbal folytathato: {out_path}")
        elif os.path.isfile(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
        raise InterruptedError("Felhasznalo altal megszakitva.")
    if err_box:
        raise RuntimeError("; ".join(err_box))
    if rc_e != 0 or (rc_d != 0 and not (start_frame > 0 and max_base_frames is not None and normal_eof)):
        raise RuntimeError(f"FFmpeg hiba (dec={rc_d}, enc={rc_e})")

    if deflicker is not None:
        print(deflicker.summary_str())
    if ai_denoiser is not None:
        print(
            f"FastDVDnet AI denoise (VHS): {ai_denoiser.active_frames}/{ai_denoiser.total_frames} kepkocka "
            f"(avg sigma={ai_denoiser.avg_sigma():.1f}, vagas={ai_denoiser.cut_count})"
        )
    if interpolator is not None:
        print(
            f"RIFE v4.25 2x FPS: {interpolator.interp_count} interpolalt, "
            f"{interpolator.cut_count} vagas, {interpolator.static_count} statikus -> {out_frames} kepkocka"
        )
    print(f"Kesz: {out_path} ({out_frames} kepkocka)")
    return {
        "out_path": out_path,
        "out_w": out_w,
        "out_h": out_h,
        "out_fps": out_fps_val,
        "out_frames": out_frames,
        "in_frames": max(0, in_idx - start_frame),
        "ai_active": (ai_denoiser.active_frames if ai_denoiser is not None else 0),
        "ai_total": (ai_denoiser.total_frames if ai_denoiser is not None else 0),
        "used_rife": (interpolator is not None),
        "used_upscale": (upscaler is not None),
        "grain_seed": grain_seed_eff,
        "grain_strength": grain_eff,
        "deflicker_mode": df_mode,
        "deflicker_active": (deflicker.active_frames if deflicker is not None else 0),
        "deflicker_total": (deflicker.total_frames if deflicker is not None else 0),
    }


# ---------------------------------------------------------------------------
# In-place VOB Resume Engine (CONTINUE button)
# ---------------------------------------------------------------------------

_ANNEXB_START = b"\x00\x00\x00\x01"
_NVENC_SEI_SIG = b"\x00\x00\x00\x08\x4e\x01"
_HEVC_VCL_TYPES = frozenset(list(range(0, 10)) + list(range(16, 22)))
_HEVC_IRAP_TYPES = frozenset((19, 20, 21))


def _parse_hevc_nal_header(b0, b1):
    """Return (forbidden, nal_type, layer_id, tid) from 2-byte HEVC NAL header."""
    forbidden = (b0 >> 7) & 1
    nt = (b0 >> 1) & 0x3F
    layer_id = ((b0 & 1) << 5) | ((b1 >> 3) & 0x1F)
    tid = b1 & 0x07
    return forbidden, nt, layer_id, tid


def _is_valid_vcl_nal(b0, b1):
    forbidden, nt, layer_id, tid = _parse_hevc_nal_header(b0, b1)
    return forbidden == 0 and layer_id == 0 and tid >= 1 and nt in _HEVC_VCL_TYPES


def _parse_mp4_atoms_info(mp4_path):
    """Inspect top-level MP4 boxes to detect unfinalized ftyp+mdat files missing moov."""
    info = {
        "has_ftyp": False,
        "has_mdat": False,
        "has_moov": False,
        "mdat_offset": 0,
        "mdat_data_offset": 0,
        "mdat_size": 0,
        "file_size": 0,
    }
    try:
        file_size = os.path.getsize(mp4_path)
        info["file_size"] = file_size
        pos = 0
        with open(mp4_path, "rb") as fh:
            for _ in range(32):
                if pos + 8 > file_size:
                    break
                fh.seek(pos)
                hdr = fh.read(8)
                if len(hdr) < 8:
                    break
                size32, btype = struct.unpack(">I4s", hdr)
                bname = btype.decode("ascii", errors="ignore")
                hdr_len = 8
                if size32 == 1:
                    ext = fh.read(8)
                    if len(ext) < 8:
                        break
                    box_size = struct.unpack(">Q", ext)[0]
                    hdr_len = 16
                elif size32 == 0:
                    box_size = file_size - pos
                else:
                    box_size = size32
                if bname == "ftyp" and pos == 0:
                    info["has_ftyp"] = True
                elif bname == "moov":
                    info["has_moov"] = True
                elif bname == "mdat":
                    info["has_mdat"] = True
                    info["mdat_offset"] = pos
                    info["mdat_data_offset"] = pos + hdr_len
                    info["mdat_size"] = size32
                if size32 == 0 or box_size < hdr_len:
                    break
                pos += box_size
    except OSError:
        pass
    return info


def inspect_vob_output(vob_paths, out_path, upscale=None, interp=False, max_seconds=None):
    """
    Inspect a VOB output MP4 in SAVE DIR and classify its completion state:
      - "missing"
      - "complete"
      - "incomplete_valid"
      - "incomplete_unfinalized"
      - "incomplete_part1_ready"
      - "corrupt"
    """
    info = probe_vob_group(vob_paths)
    src_dur = _probe_vob_total_duration(vob_paths, info["duration_est"])
    if max_seconds is not None and float(max_seconds) > 0:
        src_dur = min(src_dur, float(max_seconds)) if src_dur > 0 else float(max_seconds)

    use_upscale = info["default_upscale"] if upscale is None else bool(upscale)
    use_rife = bool(interp) and info["can_rife"]
    out_w, out_h = _resolve_target_size(info["width"], info["height"], info["dar_float"], use_upscale)
    base_fps_frac = info["out_fps_base_frac"]
    final_fps_frac = (base_fps_frac * 2) if use_rife else base_fps_frac
    out_fps_str = f"{final_fps_frac.numerator}/{final_fps_frac.denominator}"
    out_fps_val = float(final_fps_frac)
    est_total_frames = max(1, int(round(src_dur * out_fps_val))) if src_dur > 0 else 1

    part1_path = out_path + ".part1.h265"
    out_dir = os.path.dirname(os.path.abspath(out_path)) or "."
    free_bytes = shutil.disk_usage(out_dir).free if os.path.isdir(out_dir) else 0

    state = "missing"
    file_size = 0
    out_dur = 0.0
    out_frames = 0
    mdat_data_offset = 0
    detail_msg = "No output file in SAVE DIR — use CONVERT."

    if os.path.isfile(out_path):
        file_size = os.path.getsize(out_path)
        probe_ok = False
        pdata = None
        try:
            raw = subprocess.check_output(
                [
                    "ffprobe", "-v", "error", "-print_format", "json",
                    "-show_streams", "-show_format", out_path,
                ],
                text=True,
                encoding="utf-8",
                errors="replace",
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
            pdata = json.loads(raw)
            vs = next((s for s in pdata.get("streams", []) if s.get("codec_type") == "video"), None)
            if vs is not None:
                probe_ok = True
                out_dur = float((pdata.get("format") or {}).get("duration") or vs.get("duration") or 0.0)
                nb_raw = vs.get("nb_frames")
                if nb_raw and str(nb_raw).isdigit():
                    out_frames = int(nb_raw)
                elif out_dur > 0:
                    out_frames = int(round(out_dur * out_fps_val))
        except Exception:
            probe_ok = False

        if probe_ok:
            if src_dur > 0 and out_dur > 0 and out_dur >= max(src_dur - 3.5, src_dur * 0.985):
                state = "complete"
                detail_msg = f"Complete ({out_dur:.1f}s / {src_dur:.1f}s, {file_size / (1024 ** 3):.2f} GB)"
            elif out_dur > 0:
                state = "incomplete_valid"
                detail_msg = f"Incomplete valid MP4 ({out_dur:.1f}s / {src_dur:.1f}s, ~{out_frames}/{est_total_frames} frames)"
            else:
                state = "corrupt"
                detail_msg = "Output MP4 has zero duration or unreadable video stream."
        else:
            atoms = _parse_mp4_atoms_info(out_path)
            if atoms["has_ftyp"] and atoms["has_mdat"] and file_size > 200_000:
                state = "incomplete_unfinalized"
                mdat_data_offset = atoms["mdat_data_offset"]
                detail_msg = (
                    f"Unfinalized MP4 (missing moov, mdat at {mdat_data_offset}, "
                    f"{file_size / (1024 ** 3):.2f} GB — likely disk-full/crash)"
                )
            else:
                state = "corrupt"
                detail_msg = f"Unreadable/corrupt output file ({file_size} bytes)."
    elif os.path.isfile(part1_path) and os.path.getsize(part1_path) > 100_000:
        state = "incomplete_part1_ready"
        file_size = os.path.getsize(part1_path)
        detail_msg = f"Recovered Part 1 H.265 ready ({file_size / (1024 ** 3):.2f} GB) — continuing Part 2 & mux."

    # Realistic in-place disk space estimate (never using external drives)
    cur_size = file_size
    if state == "incomplete_valid" and out_dur > 1.0 and src_dur > out_dur:
        bps = float(cur_size) / max(out_dur, 0.1)
        part2_bps = min(bps, 1_100_000.0 if out_h >= 900 else 450_000.0)
        est_part2_bytes = int(part2_bps * max(0.0, src_dur - out_dur))
        est_total_bytes = cur_size + est_part2_bytes
    elif state == "incomplete_unfinalized" and src_dur > 0:
        # Typical 1080p50 NVENC CQ22 ~0.8-1.0 MB/s (or 720x576 ~0.4 MB/s)
        fallback_bps = 950_000.0 if out_h >= 900 else 400_000.0
        est_done_dur = min(src_dur * 0.95, float(cur_size) / fallback_bps)
        est_total_bytes = max(cur_size, int(src_dur * fallback_bps)) if est_done_dur < 30.0 else int(cur_size * (src_dur / max(est_done_dur, 1.0)))
    elif state == "incomplete_part1_ready" and src_dur > 0:
        fallback_bps = 950_000.0 if out_h >= 900 else 400_000.0
        est_done_dur = min(src_dur * 0.95, float(cur_size) / fallback_bps)
        est_total_bytes = max(cur_size, int(src_dur * fallback_bps)) if est_done_dur < 30.0 else int(cur_size * (src_dur / max(est_done_dur, 1.0)))
    else:
        est_total_bytes = cur_size

    est_part2_bytes = max(0, est_total_bytes - cur_size)
    audio_est = int(src_dur * 34_000.0) if (info["has_audio"] and src_dur > 0) else 0
    margin = min(512_000_000, max(50_000_000, int(est_total_bytes * 0.05)))
    if state == "complete":
        needed_bytes = 0
    elif state == "incomplete_part1_ready":
        needed_bytes = est_part2_bytes + est_total_bytes + audio_est + margin
    else:
        # Peak 1: writing part1.h265 while broken MP4 is still on disk
        # Peak 2: after deleting broken MP4, writing part2.h265 + final muxed MP4
        peak1 = int(cur_size * 1.03) + margin
        peak2 = est_part2_bytes + est_total_bytes + audio_est + margin
        needed_bytes = max(peak1, peak2)

    return {
        "state": state,
        "out_path": out_path,
        "part1_path": part1_path,
        "src_duration": src_dur,
        "out_duration": out_dur,
        "est_total_frames": est_total_frames,
        "out_frames": out_frames,
        "file_size": file_size,
        "free_bytes": free_bytes,
        "needed_bytes": needed_bytes,
        "mdat_data_offset": mdat_data_offset,
        "out_w": out_w,
        "out_h": out_h,
        "out_fps_val": out_fps_val,
        "out_fps_str": out_fps_str,
        "info": info,
        "use_upscale": use_upscale,
        "use_rife": use_rife,
        "detail_msg": detail_msg,
    }


def _iter_annexb_nals(data):
    """Yield (start_idx, payload_idx, end_idx) for Annex-B start codes in bytes."""
    n = len(data)
    i = 0
    found = []
    while i < n - 3:
        p = data.find(b"\x00\x00\x01", i)
        if p < 0:
            break
        if p > 0 and data[p - 1] == 0:
            sc_start = p - 1
        else:
            sc_start = p
        found.append((sc_start, p + 3))
        i = p + 3
    for idx, (sc_start, pl_start) in enumerate(found):
        end = found[idx + 1][0] if (idx + 1 < len(found)) else n
        yield sc_start, pl_start, end


def _generate_hevc_param_sets(out_w, out_h, out_fps_str, use_cuda, bit10=True, cq=22):
    """Generate matching Annex-B VPS+SPS+PPS headers via a 5-frame black dummy encode."""
    _in_pf, out_pix_fmt, v_enc_args = _build_vob_encoder_config(
        use_cuda, bit10=bit10, cq=cq, raw_hevc=True
    )
    cmd = [
        "ffmpeg", "-v", "error",
        "-f", "lavfi", "-i", f"color=c=black:s={out_w}x{out_h}:r={out_fps_str}",
        "-frames:v", "5",
    ] + v_enc_args + [
        "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", out_pix_fmt,
        "-f", "hevc", "-",
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.PIPE, timeout=30)
    vps = sps = pps = None
    for _sc, pl, end in _iter_annexb_nals(raw):
        if pl >= end:
            continue
        _fb, nt, _lid, _tid = _parse_hevc_nal_header(raw[pl], raw[pl + 1]) if (pl + 1 < end) else (1, -1, 0, 0)
        if nt == 32 and vps is None:
            vps = raw[pl:end]
        elif nt == 33 and sps is None:
            sps = raw[pl:end]
        elif nt == 34 and pps is None:
            pps = raw[pl:end]
        if vps and sps and pps:
            break
    if not (vps and sps and pps):
        raise RuntimeError("Could not extract HEVC VPS/SPS/PPS headers from dummy encode.")
    return _ANNEXB_START + vps + _ANNEXB_START + sps + _ANNEXB_START + pps


def _scan_annexb_hevc_file(h265_path):
    """
    Scan an Annex-B .h265 file in 32 MB chunks and return:
      (hdr_bytes, idr_checkpoints, total_frames, file_size)
    where idr_checkpoints is a list of (byte_offset, frames_before_idr).
    """
    file_size = os.path.getsize(h265_path)
    idr_checkpoints = []
    total_frames = 0
    vps = sps = pps = None
    carry = b""
    base_off = 0
    chunk_size = 32 * 1024 * 1024
    last_was_idr = False
    pending_au_off = None

    with open(h265_path, "rb") as fh:
        eof = False
        while not eof:
            chunk = fh.read(chunk_size)
            if not chunk:
                eof = True
            buf = carry + chunk
            n = len(buf)
            positions = []
            i = 0
            while i < n - 3:
                p = buf.find(b"\x00\x00\x01", i)
                if p < 0:
                    break
                sc_start = (p - 1) if (p > 0 and buf[p - 1] == 0) else p
                positions.append((sc_start, p + 3))
                i = p + 3

            if not positions:
                if eof:
                    break
                keep = min(len(buf), 8)
                base_off += len(buf) - keep
                carry = buf[-keep:]
                continue

            limit = len(positions) if eof else max(0, len(positions) - 1)
            for idx in range(limit):
                sc_start, pl_start = positions[idx]
                end = positions[idx + 1][0] if (idx + 1 < len(positions)) else n
                if pl_start + 2 >= end:
                    continue
                nal_off = base_off + sc_start
                fb, nt, lid, tid = _parse_hevc_nal_header(buf[pl_start], buf[pl_start + 1])
                if fb != 0 or lid != 0:
                    continue
                if nt == 32 and vps is None:
                    vps = buf[pl_start:end]
                    if pending_au_off is None:
                        pending_au_off = nal_off
                elif nt == 33 and sps is None:
                    sps = buf[pl_start:end]
                    if pending_au_off is None:
                        pending_au_off = nal_off
                elif nt == 34 and pps is None:
                    pps = buf[pl_start:end]
                    if pending_au_off is None:
                        pending_au_off = nal_off
                elif nt in (32, 33, 34, 35, 39):
                    if pending_au_off is None:
                        pending_au_off = nal_off
                elif nt in _HEVC_VCL_TYPES and tid >= 1:
                    first_slice = (buf[pl_start + 2] >> 7) & 1
                    if first_slice == 1:
                        au_off = pending_au_off if pending_au_off is not None else nal_off
                        pending_au_off = None
                        if nt in _HEVC_IRAP_TYPES:
                            idr_checkpoints.append((au_off, total_frames))
                            last_was_idr = True
                        else:
                            last_was_idr = False
                        total_frames += 1

            if eof:
                break
            next_start = positions[limit][0]
            base_off += next_start
            carry = buf[next_start:]

    hdr_bytes = b""
    if vps and sps and pps:
        hdr_bytes = _ANNEXB_START + vps + _ANNEXB_START + sps + _ANNEXB_START + pps
    return hdr_bytes, idr_checkpoints, total_frames, file_size


def _verify_gop_and_last_frame(hdr_bytes, gop_bytes):
    """
    Decode a single closed HEVC GOP (preceded by hdr_bytes if missing) to 360x270 gray.
    Returns (ok, n_frames, last_gray_270x360, prev_gray_270x360, stderr_text).
    """
    import numpy as np

    prefix = b""
    if hdr_bytes and not gop_bytes.startswith(_ANNEXB_START):
        prefix = hdr_bytes
    elif hdr_bytes:
        # Check whether gop_bytes already starts with VPS (32)
        first_nals = list(_iter_annexb_nals(gop_bytes[:256]))
        has_vps = False
        for _sc, pl, end in first_nals:
            if pl + 1 < end:
                _fb, nt, _lid, _tid = _parse_hevc_nal_header(gop_bytes[pl], gop_bytes[pl + 1])
                if nt == 32:
                    has_vps = True
                    break
        if not has_vps:
            prefix = hdr_bytes

    cmd = [
        "ffmpeg", "-v", "error", "-f", "hevc", "-i", "-",
        "-vf", "scale=360:270", "-an", "-f", "rawvideo", "-pix_fmt", "gray", "-",
    ]
    res = subprocess.run(cmd, input=prefix + gop_bytes, capture_output=True, timeout=60)
    stderr_txt = (res.stderr or b"").decode("utf-8", errors="replace").strip()
    frame_sz = 360 * 270
    raw = res.stdout or b""
    n_frames = len(raw) // frame_sz
    if res.returncode != 0 or stderr_txt or n_frames < 1:
        return False, n_frames, None, None, stderr_txt
    last_gray = np.frombuffer(raw[(n_frames - 1) * frame_sz : n_frames * frame_sz], dtype=np.uint8).reshape(270, 360).copy()
    prev_gray = (
        np.frombuffer(raw[(n_frames - 2) * frame_sz : (n_frames - 1) * frame_sz], dtype=np.uint8).reshape(270, 360).copy()
        if n_frames >= 2
        else None
    )
    return True, n_frames, last_gray, prev_gray, ""


def _extract_unfinalized_hvcc_fallback(mp4_path, mdat_data_offset, part1_path, hdr_bytes, cancel_event=None):
    """Generic 4-byte BE length-prefixed HVCC NAL walker fallback for libx265 / VideoToolbox."""
    file_size = os.path.getsize(mp4_path)
    pos = mdat_data_offset
    idr_checkpoints = []
    frames = 0
    out_pos = 0
    have_idr = False
    pending = bytearray()

    with open(mp4_path, "rb") as src, open(part1_path, "wb") as dst:
        src.seek(pos)
        buf = src.read(64 * 1024 * 1024)
        eof = len(buf) == 0
        cur = 0
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Felhasznalo altal megszakitva.")
            if cur + 6 > len(buf):
                if eof:
                    break
                tail = buf[cur:]
                more = src.read(64 * 1024 * 1024)
                if not more:
                    eof = True
                    buf = tail
                else:
                    buf = tail + more
                cur = 0
                if cur + 6 > len(buf):
                    break
            ln = struct.unpack_from(">I", buf, cur)[0]
            if 2 <= ln <= 2_500_000 and cur + 4 + ln <= len(buf):
                fb, nt, lid, tid = _parse_hevc_nal_header(buf[cur + 4], buf[cur + 5])
                if fb == 0 and lid == 0 and (nt in (32, 33, 34, 35, 39, 40) or (nt in _HEVC_VCL_TYPES and tid >= 1)):
                    nal = buf[cur + 4 : cur + 4 + ln]
                    cur += 4 + ln
                    if nt in _HEVC_VCL_TYPES:
                        first_slice = (nal[2] >> 7) & 1 if len(nal) > 2 else 1
                        if first_slice == 1:
                            if nt in _HEVC_IRAP_TYPES:
                                idr_checkpoints.append((out_pos, frames))
                                dst.write(hdr_bytes)
                                out_pos += len(hdr_bytes)
                                have_idr = True
                            if have_idr:
                                if pending:
                                    dst.write(pending)
                                    out_pos += len(pending)
                                    pending.clear()
                                dst.write(_ANNEXB_START)
                                dst.write(nal)
                                out_pos += 4 + len(nal)
                                frames += 1
                            else:
                                pending.clear()
                        elif have_idr:
                            dst.write(_ANNEXB_START)
                            dst.write(nal)
                            out_pos += 4 + len(nal)
                    elif have_idr and nt in (35, 39, 40):
                        pending.extend(_ANNEXB_START)
                        pending.extend(nal)
                    continue
            cur += 1
    return idr_checkpoints, frames, out_pos


def extract_vob_part1_h265(insp, bit10=True, cq=22, cancel_event=None):
    """
    Losslessly extract Part 1 Annex-B H.265 into insp['part1_path'], truncate to the last
    verified closed IDR GOP, and return (n_part1, last_gray_270x360, prev_gray_270x360).
    """
    from vuze_cuda_render import _select_device

    state = insp["state"]
    mp4_path = insp["out_path"]
    part1_path = insp["part1_path"]
    out_w, out_h, out_fps_str = insp["out_w"], insp["out_h"], insp["out_fps_str"]

    if state == "incomplete_unfinalized":
        device = _select_device()
        use_cuda = (device.type == "cuda")
        print("Part 1 fejlec generalasa (VPS/SPS/PPS)...")
        hdr_bytes = _generate_hevc_param_sets(out_w, out_h, out_fps_str, use_cuda, bit10=bit10, cq=cq)
        mdat_off = int(insp["mdat_data_offset"])
        file_size = os.path.getsize(mp4_path)
        total_mdat = max(1, file_size - mdat_off)

        print(f"Part 1 kinyeres inditasa ({file_size / (1024 ** 3):.2f} GB)...")
        idr_checkpoints = []
        frames = 0
        out_pos = 0
        have_idr = False
        used_fallback = False
        last_pct_logged = -1
        read_pos = mdat_off
        chunk_size = 64 * 1024 * 1024
        carry = b""

        with open(mp4_path, "rb") as src, open(part1_path, "wb") as dst:
            src.seek(mdat_off)
            eof = False
            while not eof:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("Felhasznalo altal megszakitva.")
                chunk = src.read(chunk_size)
                if not chunk:
                    eof = True
                read_pos += len(chunk)
                buf = carry + chunk
                n = len(buf)
                cur = 0
                next_carry = b""

                while True:
                    idx = buf.find(_NVENC_SEI_SIG, cur)
                    if idx < 0:
                        if not eof:
                            next_carry = buf[-16:]
                        break
                    if idx + 18 > n:
                        if not eof:
                            next_carry = buf[idx:]
                        break
                    ln = struct.unpack_from(">I", buf, idx + 12)[0]
                    if not (16 <= ln <= 2_500_000) or not _is_valid_vcl_nal(buf[idx + 16], buf[idx + 17]):
                        cur = idx + 1
                        continue
                    au_end = idx + 16 + ln
                    if au_end > n:
                        if not eof:
                            next_carry = buf[idx:]
                        break

                    sei_nal = buf[idx + 4 : idx + 12]
                    vcl_nal = buf[idx + 16 : au_end]
                    _fb, nt, _lid, _tid = _parse_hevc_nal_header(vcl_nal[0], vcl_nal[1])

                    # Include any immediate continuation slices of the same picture
                    extra_nals = []
                    scan_end = au_end
                    while scan_end + 7 <= n:
                        ln2 = struct.unpack_from(">I", buf, scan_end)[0]
                        if 4 <= ln2 <= 2_500_000 and scan_end + 4 + ln2 <= n:
                            fb2, nt2, lid2, tid2 = _parse_hevc_nal_header(buf[scan_end + 4], buf[scan_end + 5])
                            if fb2 == 0 and lid2 == 0 and tid2 >= 1 and nt2 == nt and ((buf[scan_end + 6] >> 7) & 1) == 0:
                                extra_nals.append(buf[scan_end + 4 : scan_end + 4 + ln2])
                                scan_end += 4 + ln2
                                continue
                        break

                    if nt in _HEVC_IRAP_TYPES:
                        idr_checkpoints.append((out_pos, frames))
                        dst.write(hdr_bytes)
                        out_pos += len(hdr_bytes)
                        have_idr = True

                    if have_idr:
                        dst.write(_ANNEXB_START)
                        dst.write(sei_nal)
                        dst.write(_ANNEXB_START)
                        dst.write(vcl_nal)
                        out_pos += 8 + len(sei_nal) + len(vcl_nal)
                        for en in extra_nals:
                            dst.write(_ANNEXB_START)
                            dst.write(en)
                            out_pos += 4 + len(en)
                        frames += 1

                    cur = scan_end

                carry = next_carry
                pct = min(100, int((read_pos - mdat_off) * 100 / total_mdat))
                if pct >= last_pct_logged + 5 or (eof and pct == 100):
                    last_pct_logged = pct
                    print(f"Part 1 kinyeres: {pct}% ({frames} kepkocka)")

                # If first 16+ MB produced zero NVENC SEI hits, fall back to generic HVCC walking
                if frames == 0 and (read_pos - mdat_off) >= 16 * 1024 * 1024:
                    used_fallback = True
                    break

        if used_fallback:
            print("NVENC SEI alairas nem talalhato — altalanos HVCC NAL kinyeres fut...")
            idr_checkpoints, frames, out_pos = _extract_unfinalized_hvcc_fallback(
                mp4_path, mdat_off, part1_path, hdr_bytes, cancel_event=cancel_event
            )

        if frames < 1 or not idr_checkpoints:
            raise RuntimeError("Nem talalhato ep HEVC IDR kepkocka a serult MP4 fajlban.")

        # Truncate cleanly at the last verified closed GOP boundary
        with open(part1_path, "r+b") as fh:
            n_part1 = None
            last_gray = None
            prev_gray = None
            if len(idr_checkpoints) >= 2:
                for k in range(len(idr_checkpoints) - 1, 0, -1):
                    end_off, end_frames = idr_checkpoints[k]
                    start_off, start_frames = idr_checkpoints[k - 1]
                    if end_off <= start_off:
                        continue
                    fh.seek(start_off)
                    gop_bytes = fh.read(end_off - start_off)
                    ok, dec_n, lg, pg, err_s = _verify_gop_and_last_frame(hdr_bytes, gop_bytes)
                    if ok:
                        fh.truncate(end_off)
                        n_part1 = end_frames
                        last_gray = lg
                        prev_gray = pg
                        print(f"Part 1 ellenorizve: utolso zart GOP ({start_frames}..{end_frames}, {dec_n} kepkocka) OK, 0 hiba.")
                        break
                    print(f"FIGYELEM: GOP {start_frames}..{end_frames} serult ({err_s[:80]}), egy GOP-pal visszalepunk...")
            else:
                start_off, start_frames = idr_checkpoints[0]
                fh.seek(start_off)
                gop_bytes = fh.read()
                ok, dec_n, lg, pg, err_s = _verify_gop_and_last_frame(hdr_bytes, gop_bytes)
                if ok:
                    n_part1 = frames
                    last_gray = lg
                    prev_gray = pg
                    print(f"Part 1 ellenorizve: egyetlen GOP ({dec_n} kepkocka) OK, 0 hiba.")
            if n_part1 is None:
                raise RuntimeError("Nem sikerult ep HEVC GOP-ot ellenorizni a serult MP4 fajlban.")
        return n_part1, last_gray, prev_gray

    elif state == "incomplete_valid":
        print(f"Part 1 kinyeres (ervenyes reszleges MP4 -> Annex-B): {mp4_path}")
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", mp4_path,
            "-map", "0:v:0", "-c:v", "copy",
            "-bsf:v", "hevc_mp4toannexb",
            "-f", "hevc", part1_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            raise RuntimeError(f"Annex-B kinyeres sikertelen: {(res.stderr or '').strip()[:300]}")
        print("Part 1 kinyeres: 100%")
        # Fall through to shared Annex-B verification below
    elif state == "incomplete_part1_ready":
        print(f"Meglevo Part 1 H.265 ellenorzese: {part1_path}")
    else:
        raise RuntimeError(f"Nem folytathato allapot: {state}")

    hdr_bytes, idr_checkpoints, total_frames, file_size = _scan_annexb_hevc_file(part1_path)
    if total_frames < 1 or not idr_checkpoints:
        raise RuntimeError(f"Part 1 H.265 fajl ures vagy nem tartalmaz IDR kepkockat: {part1_path}")

    with open(part1_path, "r+b") as fh:
        # First try final GOP (idr_checkpoints[-1]..EOF), then step back to closed GOPs if needed
        candidates = [(idr_checkpoints[-1][0], idr_checkpoints[-1][1], file_size, total_frames)]
        for k in range(len(idr_checkpoints) - 1, 0, -1):
            candidates.append((idr_checkpoints[k - 1][0], idr_checkpoints[k - 1][1], idr_checkpoints[k][0], idr_checkpoints[k][1]))
        for start_off, start_frames, end_off, end_frames in candidates:
            if end_off <= start_off:
                continue
            fh.seek(start_off)
            gop_bytes = fh.read(end_off - start_off)
            ok, dec_n, lg, pg, err_s = _verify_gop_and_last_frame(hdr_bytes, gop_bytes)
            if ok:
                if end_off < file_size:
                    fh.truncate(end_off)
                print(f"Part 1 ellenorizve: {end_frames} kepkocka (utolso GOP {start_frames}..{end_frames}, {dec_n} dekodolva) OK, 0 hiba.")
                return end_frames, lg, pg
            print(f"FIGYELEM: GOP {start_frames}..{end_frames} hiba ({err_s[:80]}), visszalepunk...")

    raise RuntimeError(f"Nem sikerult ep HEVC GOP-ot talalni ebben a fajlban: {part1_path}")


def _frame_match_scores(ref_gray, cand_gray):
    """Return (combined_score, ncc, mad) between two 2D uint8 grayscale images."""
    import numpy as np

    a = ref_gray.astype(np.float32)
    b = cand_gray.astype(np.float32)
    mad = float(np.abs(a - b).mean())
    a0 = a - a.mean()
    b0 = b - b.mean()
    denom = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
    if denom < 1e-3:
        ncc = 1.0 if mad < 2.0 else 0.0
    else:
        ncc = float((a0 * b0).sum() / denom)
    # Combined metric handles both textured scenes (NCC) and dark/flat scenes (MAD)
    combined = ncc - 0.03 * mad
    return combined, ncc, mad


def find_vob_resume_frame(
    vob_paths,
    info,
    n_part1_est,
    last_gray,
    prev_gray=None,
    use_rife=False,
    search_radius=120,
    cancel_event=None,
):
    """
    Empirically match Part 1's last decoded frame against the source VOB stream
    (decoded with `-fps_mode passthrough` so indices match `render_vob_group(start_frame=...)`
    with exact 0-frame drift).
    Returns (n_resume_base_idx, skip_first_rife_mid, best_ncc, best_mad).
    """
    import numpy as np

    center = (n_part1_est // 2) if use_rife else max(0, n_part1_est - 1)
    concat_in = _concat_spec(vob_paths)
    is_interlaced = info["is_interlaced"]
    parity = info["parity"]
    frame_sz = 360 * 270

    def _search(radius):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Felhasznalo altal megszakitva.")
        lo = max(0, center - radius)
        hi = center + radius
        vf_parts = []
        if is_interlaced:
            vf_parts.append(f"bwdif=mode=1:parity={parity}:deint=all")
        vf_parts.append(f"select=between(n\\,{lo}\\,{hi})")
        vf_parts.append("scale=360:270")
        cmd = [
            "ffmpeg", "-v", "error", "-fflags", "+genpts+discardcorrupt",
        ] + _vob_input_fmt_args(vob_paths) + [
            "-i", concat_in,
            "-vf", ",".join(vf_parts),
            "-fps_mode", "passthrough",
            "-an", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
        raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=300)
        n_dec = len(raw) // frame_sz
        if n_dec < 1:
            raise RuntimeError(f"Nem sikerult kepkockat keresni a forras VOB-ban ({lo}..{hi}).")
        frames = np.frombuffer(raw[: n_dec * frame_sz], dtype=np.uint8).reshape(n_dec, 270, 360)

        best = (-1e9, -1, 0.0, 999.0)
        best_prev = (-1e9, -1, 0.0, 999.0)
        for j in range(n_dec):
            comb, ncc, mad = _frame_match_scores(last_gray, frames[j])
            if comb > best[0]:
                best = (comb, lo + j, ncc, mad)
            if prev_gray is not None:
                comb_p, ncc_p, mad_p = _frame_match_scores(prev_gray, frames[j])
                if comb_p > best_prev[0]:
                    best_prev = (comb_p, lo + j, ncc_p, mad_p)
        return best, best_prev

    print(f"Vagasopont pontos keresese a forras VOB-ban (kozpont={center}, sugar=+-{search_radius})...")
    best, best_prev = _search(search_radius)
    if best[2] < 0.85 and best[3] > 6.0 and search_radius < 600:
        print(f"Gyenge egyezes (NCC={best[2]:.3f}, MAD={best[3]:.2f}) — bovitett kereses (+-600 kepkocka)...")
        best, best_prev = _search(600)

    _comb, best_idx, best_ncc, best_mad = best
    skip_first_mid = False
    if use_rife and prev_gray is not None:
        _comb_p, prev_idx, prev_ncc, prev_mad = best_prev
        # If previous frame matches an original VOB frame significantly better than the last frame,
        # the last frame of Part 1 was a RIFE interpolated midpoint mid(prev_idx, prev_idx + 1).
        if (prev_mad + 1.5 < best_mad) or (prev_ncc - best_ncc > 0.04 and prev_ncc > 0.85):
            print(
                f"RIFE felezo kepkocka detektalva a Part 1 vegen: elozo eredeti={prev_idx} "
                f"(NCC={prev_ncc:.4f}, MAD={prev_mad:.2f}) -> folytatas {prev_idx + 1}-tol koztes kep nelkul."
            )
            best_idx = prev_idx
            best_ncc = prev_ncc
            best_mad = prev_mad
            skip_first_mid = True

    if best_ncc < 0.80 and best_mad > 5.0:
        raise RuntimeError(
            f"Nem talalhato megbizhato illesztesi pont a forras VOB-ban "
            f"(legjobb: idx={best_idx}, NCC={best_ncc:.3f}, MAD={best_mad:.2f})."
        )

    n_resume = best_idx + 1
    print(f"Pontos illesztes: Part 1 utolso kepkocka == forras[{best_idx}] (NCC={best_ncc:.4f}, MAD={best_mad:.2f}) -> folytatas: {n_resume}")
    return n_resume, skip_first_mid, best_ncc, best_mad


class _BitReader:
    def __init__(self, data):
        self.b = data
        self.n = len(data) * 8
        self.p = 0

    def u(self, k):
        v = 0
        for _ in range(k):
            if self.p >= self.n:
                return v << (k - 1)
            v = (v << 1) | ((self.b[self.p >> 3] >> (7 - (self.p & 7))) & 1)
            self.p += 1
        return v

    def ue(self):
        z = 0
        while self.p < self.n and self.u(1) == 0:
            z += 1
            if z > 32:
                return 0
        return ((1 << z) - 1) + (self.u(z) if z else 0)


def _strip_rbsp_epb(data):
    return data.replace(b"\x00\x00\x03", b"\x00\x00")


def _parse_hevc_sps_poc_params(nal):
    r = _BitReader(_strip_rbsp_epb(nal[2:]))
    r.u(4)  # sps_video_parameter_set_id
    max_sub = r.u(3)  # sps_max_sub_layers_minus1
    r.u(1)  # sps_temporal_id_nesting_flag
    # profile_tier_level(1, max_sub)
    r.u(2); r.u(1); r.u(5); r.u(32); r.u(48); r.u(8)
    sub_p = [r.u(1) for _ in range(max_sub)]
    sub_l = [r.u(1) for _ in range(max_sub)]
    if max_sub > 0:
        for _ in range(8 - max_sub):
            r.u(2)
    for i in range(max_sub):
        if sub_p[i]:
            r.u(88)
        if sub_l[i]:
            r.u(8)
    r.ue()  # sps_seq_parameter_set_id
    cf = r.ue()  # chroma_format_idc
    sep_plane = r.u(1) if cf == 3 else 0
    r.ue(); r.ue()  # pic_width, pic_height
    if r.u(1):  # conformance_window_flag
        r.ue(); r.ue(); r.ue(); r.ue()
    r.ue(); r.ue()  # bit_depth_luma/chroma
    log2_poc = r.ue() + 4
    return log2_poc, sep_plane


def _parse_hevc_pps_poc_params(nal):
    r = _BitReader(_strip_rbsp_epb(nal[2:]))
    r.ue(); r.ue()  # pps_id, sps_id
    dep = r.u(1)
    out_flag = r.u(1)
    extra_bits = r.u(3)
    return dep, out_flag, extra_bits


def _compute_hevc_ctts_from_files(h265_paths):
    """
    Parse HEVC Annex-B slice_pic_order_cnt_lsb across one or more part files (32 MB chunks)
    and return per-frame non-negative composition time offsets in frame-delta units.
    """
    log2_poc = 8
    sep_plane = 0
    out_flag = 0
    extra_bits = 0
    max_poc_lsb = 256
    prev_msb = 0
    prev_lsb = 0
    gops = []
    cur_gop = []
    chunk_size = 32 * 1024 * 1024

    for path in h265_paths:
        if not path or not os.path.isfile(path) or os.path.getsize(path) == 0:
            continue
        carry = b""
        with open(path, "rb") as fh:
            eof = False
            while not eof:
                chunk = fh.read(chunk_size)
                if not chunk:
                    eof = True
                buf = carry + chunk
                n = len(buf)
                positions = []
                i = 0
                while i < n - 3:
                    p = buf.find(b"\x00\x00\x01", i)
                    if p < 0:
                        break
                    sc_start = (p - 1) if (p > 0 and buf[p - 1] == 0) else p
                    positions.append((sc_start, p + 3))
                    i = p + 3

                if not positions:
                    if eof:
                        break
                    carry = buf[-8:]
                    continue

                limit = len(positions) if eof else max(0, len(positions) - 1)
                for idx in range(limit):
                    _sc, pl = positions[idx]
                    end = positions[idx + 1][0] if (idx + 1 < len(positions)) else n
                    if pl + 3 >= end:
                        continue
                    fb, nt, lid, tid = _parse_hevc_nal_header(buf[pl], buf[pl + 1])
                    if fb != 0 or lid != 0:
                        continue
                    if nt == 33:
                        log2_poc, sep_plane = _parse_hevc_sps_poc_params(buf[pl:end])
                        max_poc_lsb = 1 << log2_poc
                    elif nt == 34:
                        _dep, out_flag, extra_bits = _parse_hevc_pps_poc_params(buf[pl:end])
                    elif nt in _HEVC_VCL_TYPES and tid >= 1:
                        r = _BitReader(_strip_rbsp_epb(buf[pl + 2 : min(end, pl + 32)]))
                        if not r.u(1):  # first_slice_segment_in_pic_flag
                            continue
                        if 16 <= nt <= 23:
                            r.u(1)  # no_output_of_prior_pics_flag
                        r.ue()  # slice_pic_parameter_set_id
                        if extra_bits:
                            r.u(extra_bits)
                        r.ue()  # slice_type
                        if out_flag:
                            r.u(1)
                        if sep_plane:
                            r.u(2)
                        if nt in (19, 20):
                            if cur_gop:
                                gops.append(cur_gop)
                            cur_gop = []
                            prev_msb = 0
                            prev_lsb = 0
                            poc = 0
                        else:
                            lsb = r.u(log2_poc)
                            if lsb < prev_lsb and (prev_lsb - lsb) >= (max_poc_lsb // 2):
                                msb = prev_msb + max_poc_lsb
                            elif lsb > prev_lsb and (lsb - prev_lsb) > (max_poc_lsb // 2):
                                msb = prev_msb - max_poc_lsb
                            else:
                                msb = prev_msb
                            poc = msb + lsb
                            if tid == 1 and nt not in (0, 2, 4, 6, 7, 8, 9):
                                prev_msb, prev_lsb = msb, lsb
                        cur_gop.append(poc)

                if eof:
                    break
                carry = buf[positions[limit][0] :]

    if cur_gop:
        gops.append(cur_gop)
    if not gops:
        return []

    disp_offsets = []
    for g in gops:
        order = sorted(range(len(g)), key=lambda k: g[k])
        rank = [0] * len(g)
        for r_i, dec_k in enumerate(order):
            rank[dec_k] = r_i
        for dec_k in range(len(g)):
            disp_offsets.append(rank[dec_k] - dec_k)
    min_off = min(disp_offsets)
    shift = -min_off if min_off < 0 else 0
    return [d + shift for d in disp_offsets]


def _make_mp4_box(btype, payload):
    return struct.pack(">I4s", 8 + len(payload), btype) + payload


def _parse_mp4_children(buf):
    """Return list of [btype, payload_bytes] for all direct child boxes inside buf."""
    out = []
    pos = 0
    n = len(buf)
    while pos + 8 <= n:
        sz, bt = struct.unpack_from(">I4s", buf, pos)
        hl = 8
        if sz == 1:
            sz = struct.unpack_from(">Q", buf, pos + 8)[0]
            hl = 16
        elif sz == 0:
            sz = n - pos
        if sz < hl or pos + sz > n:
            raise RuntimeError(f"Invalid MP4 box {bt!r} at {pos} (sz={sz}, buf={n})")
        out.append([bt, buf[pos + hl : pos + sz]])
        pos += sz
    return out


def _serialize_mp4_children(children):
    return b"".join(_make_mp4_box(bt, pl) for bt, pl in children)


def _find_child(children, btype):
    for idx, (bt, pl) in enumerate(children):
        if bt == btype:
            return idx, pl
    return -1, None


def _build_ctts_payload(pred_cts, sample_delta):
    runs = []
    for c in pred_cts:
        off = int(c) * int(sample_delta)
        if runs and runs[-1][1] == off:
            runs[-1][0] += 1
        else:
            runs.append([1, off])
    parts = [struct.pack(">II", 0, len(runs))]  # version=0, flags=0, entry_count
    for cnt, off in runs:
        parts.append(struct.pack(">II", cnt, off))
    return b"".join(parts)


def _patch_chunk_offsets(moov_bytes, shift):
    """
    Add `shift` to every stco/co64 entry inside `moov_bytes`.
    Returns (new_moov_bytes, upgraded_to_co64).
    """
    upgraded = False

    def _walk(btype, payload):
        nonlocal upgraded
        if btype == b"stco":
            ver_flags, cnt = struct.unpack_from(">II", payload, 0)
            vals = list(struct.unpack_from(f">{cnt}I", payload, 8))
            new_vals = [v + shift for v in vals]
            if any(v > 0xFFFFFFFF for v in new_vals):
                upgraded = True
                return b"co64", struct.pack(">II", ver_flags, cnt) + struct.pack(f">{cnt}Q", *new_vals)
            return b"stco", struct.pack(">II", ver_flags, cnt) + struct.pack(f">{cnt}I", *new_vals)
        if btype == b"co64":
            ver_flags, cnt = struct.unpack_from(">II", payload, 0)
            vals = list(struct.unpack_from(f">{cnt}Q", payload, 8))
            new_vals = [v + shift for v in vals]
            return b"co64", struct.pack(">II", ver_flags, cnt) + struct.pack(f">{cnt}Q", *new_vals)
        if btype in (b"moov", b"trak", b"mdia", b"minf", b"stbl"):
            kids = _parse_mp4_children(payload)
            new_kids = []
            for k_bt, k_pl in kids:
                nbt, npl = _walk(k_bt, k_pl)
                new_kids.append([nbt, npl])
            return btype, _serialize_mp4_children(new_kids)
        return btype, payload

    _bt, new_payload = _walk(b"moov", moov_bytes[8:])
    return _make_mp4_box(b"moov", new_payload), upgraded


def _patch_mp4_ctts_elst_and_faststart(mp4_path, pred_cts, cancel_event=None):
    """
    Insert exact B-frame `ctts` + updated `elst` into an MP4 whose `moov` is at the end,
    then move `moov` right after `ftyp` in-place (zero extra disk space).
    """
    fsz = os.path.getsize(mp4_path)
    pos = 0
    ftyp_end = 0
    moov_off = -1
    moov_sz = 0
    with open(mp4_path, "rb") as fh:
        while pos + 8 <= fsz:
            fh.seek(pos)
            sz, bt = struct.unpack(">I4s", fh.read(8))
            hl = 8
            if sz == 1:
                sz = struct.unpack(">Q", fh.read(8))[0]
                hl = 16
            elif sz == 0:
                sz = fsz - pos
            if bt == b"ftyp" and pos == 0:
                ftyp_end = pos + sz
            elif bt == b"moov":
                moov_off = pos
                moov_sz = sz
            pos += sz
        if ftyp_end <= 0 or moov_off < ftyp_end or moov_off + moov_sz != fsz:
            raise RuntimeError(f"Unexpected MP4 layout for faststart patch (ftyp_end={ftyp_end}, moov={moov_off}+{moov_sz}, fsz={fsz}).")
        fh.seek(moov_off)
        moov_raw = fh.read(moov_sz)

    # Parse moov (handle 8-byte header; moov is always < 4 GB)
    moov_kids = _parse_mp4_children(moov_raw[8:])
    mvhd_idx, mvhd_pl = _find_child(moov_kids, b"mvhd")
    if mvhd_idx < 0:
        raise RuntimeError("Missing mvhd in MP4.")
    mvhd_ver = mvhd_pl[0]
    mvhd_ts_off = 20 if mvhd_ver == 1 else 12
    mvhd_dur_off = 24 if mvhd_ver == 1 else 16
    mvhd_timescale = struct.unpack_from(">I", mvhd_pl, mvhd_ts_off)[0]
    mvhd_dur = struct.unpack_from(">Q" if mvhd_ver == 1 else ">I", mvhd_pl, mvhd_dur_off)[0]

    has_bframes = bool(pred_cts) and any(c != 0 for c in pred_cts)
    if has_bframes:
        patched_video = False
        for t_idx, (t_bt, t_pl) in enumerate(moov_kids):
            if t_bt != b"trak":
                continue
            trak_kids = _parse_mp4_children(t_pl)
            mdia_idx, mdia_pl = _find_child(trak_kids, b"mdia")
            if mdia_idx < 0:
                continue
            mdia_kids = _parse_mp4_children(mdia_pl)
            hdlr_idx, hdlr_pl = _find_child(mdia_kids, b"hdlr")
            if hdlr_idx < 0 or hdlr_pl[8:12] != b"vide":
                continue

            mdhd_idx, mdhd_pl = _find_child(mdia_kids, b"mdhd")
            mdhd_ver = mdhd_pl[0]
            mdhd_timescale = struct.unpack_from(">I", mdhd_pl, 20 if mdhd_ver == 1 else 12)[0]

            minf_idx, minf_pl = _find_child(mdia_kids, b"minf")
            minf_kids = _parse_mp4_children(minf_pl)
            stbl_idx, stbl_pl = _find_child(minf_kids, b"stbl")
            stbl_kids = _parse_mp4_children(stbl_pl)

            stts_idx, stts_pl = _find_child(stbl_kids, b"stts")
            stts_cnt = struct.unpack_from(">I", stts_pl, 4)[0]
            if stts_cnt < 1:
                raise RuntimeError("Empty stts in video track.")
            _s_cnt0, sample_delta = struct.unpack_from(">II", stts_pl, 8)

            stsz_idx, stsz_pl = _find_child(stbl_kids, b"stsz")
            n_samples = struct.unpack_from(">I", stsz_pl, 8)[0]
            if len(pred_cts) != n_samples:
                raise RuntimeError(f"HEVC POC count ({len(pred_cts)}) != MP4 sample count ({n_samples}).")

            ctts_pl = _build_ctts_payload(pred_cts, sample_delta)
            ctts_idx, _ = _find_child(stbl_kids, b"ctts")
            if ctts_idx >= 0:
                stbl_kids[ctts_idx][1] = ctts_pl
            else:
                stss_idx, _ = _find_child(stbl_kids, b"stss")
                ins_at = (stss_idx + 1) if stss_idx >= 0 else (stts_idx + 1)
                stbl_kids.insert(ins_at, [b"ctts", ctts_pl])

            minf_kids[stbl_idx][1] = _serialize_mp4_children(stbl_kids)
            mdia_kids[minf_idx][1] = _serialize_mp4_children(minf_kids)
            trak_kids[mdia_idx][1] = _serialize_mp4_children(mdia_kids)

            # Update elst (media_time = pred_cts[0] * sample_delta so PTS_0 == 0)
            seg_dur = int(round((n_samples * sample_delta * mvhd_timescale) / max(mdhd_timescale, 1)))
            media_time = int(pred_cts[0]) * int(sample_delta)
            edts_idx, edts_pl = _find_child(trak_kids, b"edts")
            if seg_dur > 0xFFFFFFFF or media_time > 0x7FFFFFFF:
                elst_pl = struct.pack(">IIQqhh", 0x01000000, 1, seg_dur, media_time, 1, 0)
            else:
                elst_pl = struct.pack(">IIIihh", 0, 1, seg_dur, media_time, 1, 0)
            if edts_idx >= 0:
                edts_kids = _parse_mp4_children(edts_pl)
                elst_i, _ = _find_child(edts_kids, b"elst")
                if elst_i >= 0:
                    edts_kids[elst_i][1] = elst_pl
                else:
                    edts_kids.append([b"elst", elst_pl])
                trak_kids[edts_idx][1] = _serialize_mp4_children(edts_kids)
            else:
                tkhd_idx, _ = _find_child(trak_kids, b"tkhd")
                trak_kids.insert(tkhd_idx + 1, [b"edts", _make_mp4_box(b"elst", elst_pl)])

            # Update tkhd duration
            tkhd_idx, tkhd_pl = _find_child(trak_kids, b"tkhd")
            if tkhd_idx >= 0:
                tk_buf = bytearray(tkhd_pl)
                if tk_buf[0] == 1:
                    struct.pack_into(">Q", tk_buf, 28, seg_dur)
                else:
                    struct.pack_into(">I", tk_buf, 20, min(seg_dur, 0xFFFFFFFF))
                trak_kids[tkhd_idx][1] = bytes(tk_buf)

            # Update mvhd duration if needed
            if seg_dur > mvhd_dur:
                mv_buf = bytearray(mvhd_pl)
                if mvhd_ver == 1:
                    struct.pack_into(">Q", mv_buf, mvhd_dur_off, seg_dur)
                else:
                    struct.pack_into(">I", mv_buf, mvhd_dur_off, min(seg_dur, 0xFFFFFFFF))
                moov_kids[mvhd_idx][1] = bytes(mv_buf)

            moov_kids[t_idx][1] = _serialize_mp4_children(trak_kids)
            patched_video = True
            break
        if not patched_video:
            raise RuntimeError("Could not find video track in MP4 to patch ctts/elst.")

    base_moov = _make_mp4_box(b"moov", _serialize_mp4_children(moov_kids))
    # Compute final moov shifted offsets (handle stco -> co64 promotion if > 4 GB without double-shifting)
    shift = len(base_moov)
    new_moov = base_moov
    for _ in range(4):
        cand_moov, _upgraded = _patch_chunk_offsets(base_moov, shift)
        new_moov = cand_moov
        if len(cand_moov) == shift:
            break
        shift = len(cand_moov)
    if len(new_moov) != shift:
        raise RuntimeError(f"Could not converge MP4 moov size after chunk offset patching ({len(new_moov)} != {shift}).")

    # In-place faststart: shift [ftyp_end .. moov_off] forward by +shift from back to front
    body_start = ftyp_end
    body_end = moov_off
    blk = 16 * 1024 * 1024
    with open(mp4_path, "r+b") as fh:
        pos_w = body_end
        while pos_w > body_start:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("Felhasznalo altal megszakitva.")
            read_start = max(body_start, pos_w - blk)
            chunk_len = pos_w - read_start
            fh.seek(read_start)
            buf = fh.read(chunk_len)
            fh.seek(read_start + shift)
            fh.write(buf)
            pos_w = read_start
        fh.seek(body_start)
        fh.write(new_moov)
        fh.truncate(body_end + shift)


def mux_vob_h265_parts_with_audio(
    part1_h265,
    part2_h265,
    vob_paths,
    out_mp4_path,
    out_fps_str,
    comment_str,
    splice_frame_idx,
    out_fps_val,
    max_seconds=None,
    cancel_event=None,
):
    """
    Stream-concat part1.h265 + part2.h265 directly into FFmpeg stdin (zero duplicate full.h265),
    encode continuous AAC 256k audio from original VOBs, patch exact B-frame `ctts` + `elst` +
    in-place `faststart` (`moov` before `mdat`), verify 0 decode errors across the splice point,
    and atomically replace out_mp4_path.
    """
    concat_in = _concat_spec(vob_paths)
    tmp_mp4 = out_mp4_path + ".muxing.mp4"
    parts = [part1_h265]
    if part2_h265 and os.path.isfile(part2_h265) and os.path.getsize(part2_h265) > 0:
        parts.append(part2_h265)
    total_bytes = max(1, sum(os.path.getsize(p) for p in parts))

    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-r", out_fps_str, "-f", "hevc", "-i", "-",
        "-fflags", "+genpts+discardcorrupt",
    ] + _vob_input_fmt_args(vob_paths) + [
        "-i", concat_in,
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-tag:v", "hvc1",
        "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-c:a", "aac", "-b:a", "256k",
        "-metadata", f"comment={comment_str}",
    ]
    if max_seconds is not None and float(max_seconds) > 0:
        cmd += ["-t", f"{float(max_seconds):.3f}"]
    cmd.append(tmp_mp4)

    print(f"Muxing (stream pipe, nincs duplikalt temp fajl) -> {out_mp4_path}")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sent = 0
    last_pct = -1
    write_err = None
    try:
        for p in parts:
            with open(p, "rb") as fh:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        proc.terminate()
                        raise InterruptedError("Felhasznalo altal megszakitva.")
                    buf = fh.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    proc.stdin.write(buf)
                    sent += len(buf)
                    pct = min(100, int(sent * 100 / total_bytes))
                    if pct >= last_pct + 5 or pct == 100:
                        last_pct = pct
                        print(f"Muxing: {pct}%")
    except InterruptedError:
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.wait()
        if os.path.isfile(tmp_mp4):
            try:
                os.remove(tmp_mp4)
            except OSError:
                pass
        raise
    except Exception as exc:
        write_err = exc
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass

    stderr_txt = (proc.stderr.read() or b"").decode("utf-8", errors="replace").strip()
    rc = proc.wait()
    if write_err is not None or rc != 0:
        if os.path.isfile(tmp_mp4):
            try:
                os.remove(tmp_mp4)
            except OSError:
                pass
        msg = str(write_err) if write_err is not None else stderr_txt
        raise RuntimeError(f"Muxing hiba (rc={rc}): {msg[:400]}")

    # Compute exact B-frame CTTS from HEVC POCs and patch ctts + elst + in-place faststart
    print("B-frame PTS/DTS (ctts/elst) es faststart helyreallitasa...")
    pred_cts = _compute_hevc_ctts_from_files(parts)
    _patch_mp4_ctts_elst_and_faststart(tmp_mp4, pred_cts, cancel_event=cancel_event)

    # Verify splice window (6s centered on splice_frame_idx)
    splice_t = max(0.0, (float(splice_frame_idx) / max(out_fps_val, 1.0)) - 3.0)
    ver = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{splice_t:.2f}", "-i", tmp_mp4, "-t", "6.0", "-f", "null", "-"],
        capture_output=True,
        timeout=60,
    )
    ver_err = (ver.stderr or b"").decode("utf-8", errors="replace").strip()
    if ver.returncode != 0 or ver_err:
        raise RuntimeError(f"Vegso MP4 ellenorzes hibas az illesztesnel ({splice_t:.1f}s): {ver_err[:300]}")

    os.replace(tmp_mp4, out_mp4_path)
    print(f"Vegso MP4 ellenorizve es mentve (0 hiba az illesztesnel): {out_mp4_path}")
    return out_mp4_path


def continue_vob_group(
    vob_paths,
    out_path,
    upscale=None,
    ai_denoise=False,
    interp=False,
    cq=22,
    bit10=True,
    sharpen=0.25,
    vhs_chroma_denoise=True,
    vhs_deflicker="auto",
    film_grain=None,
    ai_denoise_cb=None,
    cancel_event=None,
    max_seconds=None,
):
    """
    Check an existing VOB output MP4 in SAVE DIR and resume in-place if incomplete.
    Never writes outside SAVE DIR.
    """
    insp = inspect_vob_output(vob_paths, out_path, upscale=upscale, interp=interp, max_seconds=max_seconds)
    state = insp["state"]
    print(f"Ellenorzes: {state} — {insp['detail_msg']}")

    if state == "complete":
        return {"status": "correct", "insp": insp}
    if state == "missing":
        return {"status": "missing", "insp": insp}
    if state == "corrupt":
        raise RuntimeError(insp["detail_msg"])

    free_b = insp["free_bytes"]
    need_b = insp["needed_bytes"]
    if free_b < need_b:
        short_gb = (need_b - free_b) / (1024 ** 3)
        raise RuntimeError(
            f"Nincs eleg szabad hely a SAVE DIR meghajtojan: "
            f"{free_b / (1024 ** 3):.2f} GB szabad, kb. {need_b / (1024 ** 3):.2f} GB kell "
            f"(szabadits fel meg legalabb {short_gb:.2f} GB helyet)."
        )

    part1_path = insp["part1_path"]
    part2_path = out_path + ".part2.h265"
    tmp_mux_path = out_path + ".muxing.mp4"
    if state != "incomplete_part1_ready" and os.path.isfile(part1_path):
        try:
            os.remove(part1_path)
        except OSError:
            pass
    for stale in (part2_path, tmp_mux_path):
        if os.path.isfile(stale):
            try:
                os.remove(stale)
            except OSError:
                pass

    n_part1, last_gray, prev_gray = extract_vob_part1_h265(
        insp, bit10=bit10, cq=cq, cancel_event=cancel_event
    )

    # Free the broken/incomplete MP4 immediately once part1.h265 is verified
    if state != "incomplete_part1_ready" and os.path.isfile(out_path):
        try:
            freed_sz = os.path.getsize(out_path)
            os.remove(out_path)
            print(f"Serult/reszleges MP4 torolve (felszabaditva {freed_sz / (1024 ** 3):.2f} GB): {out_path}")
        except OSError as exc:
            print(f"FIGYELEM: regi reszleges MP4 nem torolheto ({exc}); folytatas...")

    n_resume, skip_first_mid, match_corr, match_mad = find_vob_resume_frame(
        vob_paths,
        insp["info"],
        n_part1,
        last_gray,
        prev_gray=prev_gray,
        use_rife=insp["use_rife"],
        cancel_event=cancel_event,
    )

    orig_seed = zlib.crc32(os.path.basename(out_path).encode("utf-8")) & 0x7FFFFFFF
    if orig_seed == 0:
        orig_seed = 199201
    sh_eff = (0.35 if insp["use_upscale"] else 0.32) if (sharpen is None) else float(sharpen)
    if sharpen == 0.25 and insp["use_upscale"]:
        sh_eff = 0.35
    elif sharpen == 0.25 and not insp["use_upscale"]:
        sh_eff = 0.32
    grain_eff = (1.4 if insp["use_upscale"] else 0.0) if (film_grain is None) else float(film_grain)
    grain_tag = f"grain=v1:seed={orig_seed}:s={grain_eff:.2f}" if grain_eff > 0.0 else "grain=off"
    comment_str = (
        f"vuze_cuda_render | VOB | {insp['info']['ftype']} | {insp['out_w']}x{insp['out_h']} | "
        f"upscale={'SPAN-2x' if insp['use_upscale'] else 'bicubic'} | "
        f"cas={sh_eff:.2f} | {grain_tag} | https://github.com/hgabor47/vuzexr_cuda_render"
    )

    part2_res = render_vob_group(
        vob_paths,
        part2_path,
        upscale=insp["use_upscale"],
        ai_denoise=ai_denoise,
        interp=interp,
        cq=cq,
        bit10=bit10,
        sharpen=sharpen,
        vhs_chroma_denoise=vhs_chroma_denoise,
        vhs_deflicker=vhs_deflicker,
        film_grain=film_grain,
        grain_seed=orig_seed,
        ai_denoise_cb=ai_denoise_cb,
        cancel_event=cancel_event,
        max_seconds=max_seconds,
        start_frame=n_resume,
        video_only_h265=True,
        grain_frame_offset=n_part1,
        skip_first_rife_mid=skip_first_mid,
        progress_frame_offset=n_part1,
        progress_total_override=insp["est_total_frames"],
    )

    mux_vob_h265_parts_with_audio(
        part1_path,
        part2_path,
        vob_paths,
        out_path,
        insp["out_fps_str"],
        comment_str,
        splice_frame_idx=n_part1,
        out_fps_val=insp["out_fps_val"],
        max_seconds=max_seconds,
        cancel_event=cancel_event,
    )

    for tmp_p in (part1_path, part2_path):
        if os.path.isfile(tmp_p):
            try:
                os.remove(tmp_p)
            except OSError:
                pass

    return {
        "status": "continued",
        "out_path": out_path,
        "prev_state": state,
        "n_part1": n_part1,
        "n_resume": n_resume,
        "n_part2": part2_res["out_frames"],
        "total_frames": n_part1 + part2_res["out_frames"],
        "match_corr": match_corr,
        "match_mad": match_mad,
        "ai_active": part2_res.get("ai_active", 0),
        "ai_total": part2_res.get("ai_total", 0),
        "used_rife": part2_res.get("used_rife", False),
        "used_upscale": part2_res.get("used_upscale", False),
    }


def remove_deterministic_grain_mp4(in_mp4, out_mp4, cq=22, bit10=True, cancel_event=None):
    """
    Reverse deterministic `grain=v1:seed=<S>:s=<STR>` baked into an MP4 file using
    per-frame high-pass least-squares correlation (`beta = <hp_y, hp_m> / <hp_m, hp_m>`),
    so lossy HEVC attenuation is automatically compensated without creating inverse noise.
    """
    import numpy as np
    import torch
    import torch.nn.functional as F
    from vuze_cuda_render import _select_device, _ffmpeg_has_encoder

    raw = subprocess.check_output(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", in_mp4],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    pdata = json.loads(raw)
    vs = next((s for s in pdata.get("streams", []) if s.get("codec_type") == "video"), None)
    if vs is None:
        raise RuntimeError(f"No video stream in {in_mp4}")
    tags = (pdata.get("format") or {}).get("tags") or {}
    comment = str(tags.get("comment") or tags.get("COMMENT") or "")
    m = RE_GRAIN_TAG.search(comment)
    if not m:
        raise RuntimeError(f"No deterministic grain=v1 tag found in comment metadata: {comment!r}")
    seed = int(m.group(1))
    strength = float(m.group(2))

    w = int(vs["width"])
    h = int(vs["height"])
    fps_str = str(vs.get("r_frame_rate") or "50/1")
    nb_est = int(vs.get("nb_frames") or 0)

    device = _select_device()
    use_cuda = (device.type == "cuda")
    if use_cuda:
        gpu_idx = device.index if (device.type == "cuda" and device.index is not None) else 0
        in_pix_fmt = "p010le" if bit10 else "yuv420p"
        out_pix_fmt = in_pix_fmt
        prof = ["-profile:v", "main10"] if bit10 else []
        v_enc_args = [
            "-c:v", "hevc_nvenc", "-gpu", str(gpu_idx), "-preset", "p6", "-tune", "hq",
        ] + prof + [
            "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
            "-multipass", "qres", "-spatial-aq", "1", "-aq-strength", "8",
            "-temporal-aq", "1", "-rc-lookahead", "32", "-b_ref_mode", "middle",
            "-tag:v", "hvc1",
        ]
    elif sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64") and _ffmpeg_has_encoder("hevc_videotoolbox"):
        vt_q = max(25, min(90, int(round(100 - cq * 1.8))))
        in_pix_fmt = "p010le" if bit10 else "yuv420p"
        out_pix_fmt = in_pix_fmt
        prof = ["-profile:v", "main10"] if bit10 else []
        v_enc_args = ["-c:v", "hevc_videotoolbox"] + prof + ["-q:v", str(vt_q), "-tag:v", "hvc1"]
    else:
        in_pix_fmt = "yuv420p10le" if bit10 else "yuv420p"
        out_pix_fmt = in_pix_fmt
        prof = ["-profile:v", "main10"] if bit10 else []
        v_enc_args = ["-c:v", "libx265", "-preset", "medium", "-crf", str(cq), "-tag:v", "hvc1"] + prof

    dec_cmd = ["ffmpeg", "-v", "error", "-i", in_mp4, "-an", "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-"]
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", in_pix_fmt,
        "-s", f"{w}x{h}", "-r", fps_str,
        "-i", "-", "-i", in_mp4,
        "-map", "0:v:0", "-map", "1:a?",
    ] + v_enc_args + [
        "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
        "-pix_fmt", out_pix_fmt, "-c:a", "copy", "-movflags", "+faststart", out_mp4,
    ]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    y_elems = w * h
    uv_elems = (w // 2) * (h // 2)
    frame_bytes = (y_elems + 2 * uv_elems) * 2  # uint16 yuv420p10le

    kernel, pix_idx = _make_grain_kernel_and_idx(h, w, device)
    betas = []
    frame_idx = 0
    try:
        with torch.no_grad():
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    break
                raw_f = dec.stdout.read(frame_bytes)
                if not raw_f or len(raw_f) < frame_bytes:
                    break
                arr = np.frombuffer(raw_f, dtype=np.uint16)
                y10_np = arr[:y_elems].reshape((1, 1, h, w)).astype(np.float32) * 0.25
                u10_np = arr[y_elems:y_elems + uv_elems].reshape((h // 2, w // 2))
                v10_np = arr[y_elems + uv_elems:].reshape((h // 2, w // 2))

                yf = torch.from_numpy(y10_np).to(device)
                g_soft = _deterministic_grain_field(pix_idx, frame_idx, seed, kernel)
                m_field = _midtone_grain_weight(yf) * g_soft

                hp_y = yf - F.avg_pool2d(yf, 7, stride=1, padding=3)
                hp_m = m_field - F.avg_pool2d(m_field, 7, stride=1, padding=3)
                denom = float((hp_m * hp_m).sum().item())
                beta = float((hp_y * hp_m).sum().item()) / (denom + 1e-6) if denom > 1e-6 else 0.0
                beta = max(0.0, min(strength * 1.15, beta))
                betas.append(beta)

                y_clean = (yf - beta * m_field).clamp(0.0, 255.75)
                y10_out = torch.round(y_clean[0, 0] * 4.0).clamp(0.0, 1023.0).to(torch.int32)
                if in_pix_fmt == "p010le":
                    y_np_out = (y10_out * 64).cpu().numpy().astype(np.uint16)
                    u_np_out = (u10_np << 6).astype(np.uint16)
                    v_np_out = (v10_np << 6).astype(np.uint16)
                    uv_inter = np.empty((h // 2, w), dtype=np.uint16)
                    uv_inter[:, 0::2] = u_np_out
                    uv_inter[:, 1::2] = v_np_out
                    enc.stdin.write(y_np_out.tobytes())
                    enc.stdin.write(uv_inter.tobytes())
                elif in_pix_fmt == "yuv420p10le":
                    y_np_out = y10_out.cpu().numpy().astype(np.uint16)
                    enc.stdin.write(y_np_out.tobytes())
                    enc.stdin.write(u10_np.tobytes())
                    enc.stdin.write(v10_np.tobytes())
                else:
                    y8_out = y_clean[0, 0].clamp(0.0, 255.0).byte().cpu().numpy()
                    u8_out = (u10_np >> 2).astype(np.uint8)
                    v8_out = (v10_np >> 2).astype(np.uint8)
                    enc.stdin.write(y8_out.tobytes())
                    enc.stdin.write(u8_out.tobytes())
                    enc.stdin.write(v8_out.tobytes())

                frame_idx += 1
                if frame_idx % 100 == 0:
                    print(f"Degrain: {frame_idx}/{max(nb_est, frame_idx)} (beta={beta:.3f}/{strength:.2f})")
    finally:
        try:
            enc.stdin.close()
        except OSError:
            pass
        try:
            dec.stdout.close()
        except OSError:
            pass
        rc_d = dec.wait()
        rc_e = enc.wait()

    if rc_d != 0 or rc_e != 0:
        raise RuntimeError(f"FFmpeg degrain error (dec={rc_d}, enc={rc_e})")

    avg_beta = float(sum(betas) / len(betas)) if betas else 0.0
    removed_pct = (100.0 * avg_beta / strength) if strength > 1e-6 else 0.0
    print(f"Degrain kesz: {out_mp4} ({frame_idx} frame, seed={seed}, avg_beta={avg_beta:.3f}/{strength:.2f} = {removed_pct:.1f}%)")
    return {
        "frames": frame_idx,
        "seed": seed,
        "strength": strength,
        "avg_beta": avg_beta,
        "removed_pct": removed_pct,
    }
