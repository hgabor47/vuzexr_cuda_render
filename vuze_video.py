"""
Universal MKV / MOV / Video converter engine for Vuze XR CUDA Render (Mode: MKV/MOV).

Goal: convert mixed legacy & modern video files (.mkv, .mov, .mp4, .avi, .mpg, .mts, ...)
into universally playable 8-bit H.265 (Main, hvc1, yuv420p, BT.709 TV-range) +
AAC-LC (48 kHz stereo) + faststart MP4 files compatible with all modern browsers
(Chrome, Edge, Safari/iOS, Firefox) and Meta Quest 2 / Quest 3S.

Zero top-level torch/numpy imports so the GUI can scan/probe folders instantaneously.
"""

import os
import re
import sys
import platform
import json
import queue
import threading
import subprocess
from datetime import datetime, timezone
from fractions import Fraction

VIDEO_EXTS = (
    ".mkv", ".mov", ".mp4", ".m4v", ".avi", ".mpg", ".mpeg",
    ".mts", ".m2ts", ".wmv", ".3gp", ".flv", ".webm",
)

_RE_TZ_NO_COLON = re.compile(r"([+-]\d{2})(\d{2})$")
_FFMPEG_FILTER_CACHE = {}
_FFMPEG_ENC_CACHE = {}
_HAS_NVENC_CACHE = None

_V_LABELS = {
    "mjpeg": "MJPEG",
    "h264": "H264",
    "hevc": "HEVC",
    "mpeg4": "MP4V",
    "mpeg2video": "MPEG2",
    "mpeg1video": "MPEG1",
    "vp9": "VP9",
    "vp8": "VP8",
    "av1": "AV1",
    "wmv3": "WMV",
    "wmv2": "WMV",
    "wmv1": "WMV",
    "vc1": "VC1",
    "prores": "PROR",
    "theora": "THEO",
    "flv1": "FLV1",
    "h263": "H263",
    "dvvideo": "DV",
    "msmpeg4v3": "WMV",
}

_A_LABELS = {
    "aac": "AAC",
    "mp2": "MP2",
    "mp1": "MP1",
    "mp3": "MP3",
    "ac3": "AC3",
    "eac3": "EAC3",
    "dts": "DTS",
    "opus": "OPUS",
    "vorbis": "VORB",
    "flac": "FLAC",
    "wmav2": "WMA",
    "wmav1": "WMA",
    "amr_nb": "AMR",
    "amr_wb": "AMR",
    "alac": "ALAC",
}


def _parse_frac(s, default=(30, 1)):
    if not s or s in ("0/0", "N/A"):
        return Fraction(default[0], default[1])
    try:
        if ":" in str(s):
            a, b = str(s).split(":", 1)
            ia, ib = int(a), int(b)
            if ia > 0 and ib > 0:
                return Fraction(ia, ib)
        elif "/" in str(s):
            a, b = str(s).split("/", 1)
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


def _ffmpeg_has_filter(name):
    if name in _FFMPEG_FILTER_CACHE:
        return _FFMPEG_FILTER_CACHE[name]
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-filters"],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        ok = any(f" {name} " in line for line in out.splitlines())
    except Exception:
        ok = False
    _FFMPEG_FILTER_CACHE[name] = ok
    return ok


def _parse_iso_timestamp(val):
    if not val:
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    else:
        s = _RE_TZ_NO_COLON.sub(r"\1:\2", s)
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        ts = float(dt.timestamp())
        if ts > 0:
            return ts
    except ValueError:
        pass
    return None


def _extract_rotation(v_stream):
    rot = 0
    for sd in v_stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rot = int(round(float(sd["rotation"])))
                break
            except Exception:
                pass
    if rot == 0:
        tag_rot = (v_stream.get("tags") or {}).get("rotate")
        if tag_rot is not None:
            try:
                rot = int(round(float(tag_rot)))
            except Exception:
                pass
    rot = rot % 360
    if rot in (90, 180, 270):
        return rot
    # Snap near-right angles
    for ang in (90, 180, 270):
        if abs(rot - ang) <= 5:
            return ang
    return 0


def scan_video_directory(directory, recursive=False, exclude_dir=None):
    """
    Scan a directory for video files in VIDEO_EXTS.
    When recursive=True, walks subdirectories while skipping any folder named 'SAVE'
    (case-insensitive) and skipping exclude_dir if inside directory.
    """
    abs_dir = os.path.abspath(directory)
    excl_norm = os.path.normcase(os.path.abspath(exclude_dir)) if exclude_dir else None
    results = []

    if not recursive:
        try:
            names = sorted(os.listdir(abs_dir), key=lambda s: s.lower())
        except OSError:
            return []
        for fname in names:
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VIDEO_EXTS:
                continue
            full = os.path.join(abs_dir, fname)
            if not os.path.isfile(full):
                continue
            try:
                st = os.stat(full)
                sz, mt = int(st.st_size), float(st.st_mtime)
            except OSError:
                sz, mt = 0, 0.0
            results.append({
                "name": fname,
                "rel_path": fname,
                "path": full,
                "ext": ext,
                "size_bytes": sz,
                "mtime": mt,
            })
        return results

    for root, dirs, files in os.walk(abs_dir):
        kept_dirs = []
        for d in sorted(dirs, key=lambda s: s.lower()):
            if d.lower() == "save":
                continue
            d_abs = os.path.normcase(os.path.abspath(os.path.join(root, d)))
            if excl_norm and (d_abs == excl_norm or d_abs.startswith(excl_norm + os.sep)):
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(files, key=lambda s: s.lower()):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in VIDEO_EXTS:
                continue
            full = os.path.join(root, fname)
            if not os.path.isfile(full):
                continue
            try:
                st = os.stat(full)
                sz, mt = int(st.st_size), float(st.st_mtime)
            except OSError:
                sz, mt = 0, 0.0
            rel = os.path.relpath(full, abs_dir).replace("\\", "/")
            results.append({
                "name": rel,
                "rel_path": rel,
                "path": full,
                "ext": ext,
                "size_bytes": sz,
                "mtime": mt,
            })

    results.sort(key=lambda r: r["name"].lower())
    return results


def _audio_short_label(a_codec, has_audio):
    if not has_audio:
        return "NoAud"
    c = (a_codec or "").lower()
    if c.startswith("pcm_"):
        return "PCM"
    if c.startswith("adpcm_"):
        return "ADPCM"
    if c in _A_LABELS:
        return _A_LABELS[c]
    return c.upper()[:5] if c else "AUD"


def _video_short_label(v_codec):
    c = (v_codec or "").lower()
    if c in _V_LABELS:
        return _V_LABELS[c]
    return c.upper()[:5] if c else "VID"


def probe_video_file(path):
    """Probe any video file via a single ffprobe call and diagnose browser/Quest compatibility."""
    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_streams", "-show_format", path,
        ],
        text=True,
        encoding="utf-8",
        errors="replace",
        stderr=subprocess.DEVNULL,
        timeout=25,
    )
    data = json.loads(raw)
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    fmt_tags = fmt.get("tags") or {}

    v_stream = next(
        (
            s for s in streams
            if s.get("codec_type") == "video"
            and not ((s.get("disposition") or {}).get("attached_pic") == 1)
        ),
        None,
    )
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise RuntimeError(f"No video stream found in {path}")

    w = int(v_stream.get("width") or 0)
    h = int(v_stream.get("height") or 0)
    if w <= 0 or h <= 0:
        raise RuntimeError(f"Invalid video dimensions ({w}x{h}) in {path}")

    rotation = _extract_rotation(v_stream)
    sar = _parse_frac(v_stream.get("sample_aspect_ratio"), (1, 1))
    dar = _parse_frac(v_stream.get("display_aspect_ratio"), (0, 1))
    if dar.numerator == 0:
        dar = Fraction(w, h) * sar

    if rotation in (90, 270):
        disp_w, disp_h = h, w
        sar_eff = Fraction(sar.denominator, sar.numerator)
        dar_eff = Fraction(dar.denominator, dar.numerator)
    else:
        disp_w, disp_h = w, h
        sar_eff = sar
        dar_eff = dar
    dar_float = float(dar_eff)
    sar_float = float(sar_eff)

    # Prefer avg_frame_rate when sensible (handles VFR/container glitches like 49.983 fps)
    avg_fr = _parse_frac(v_stream.get("avg_frame_rate"), (0, 1))
    r_fr = _parse_frac(v_stream.get("r_frame_rate"), (0, 1))
    if 1.0 <= float(avg_fr) <= 240.0 and avg_fr.numerator > 0:
        fps_frac = avg_fr
    elif 1.0 <= float(r_fr) <= 240.0 and r_fr.numerator > 0:
        fps_frac = r_fr
    else:
        fps_frac = Fraction(30, 1)
    fps = float(fps_frac)
    if abs(fps - round(fps)) < 0.05:
        fps_str_ui = f"{int(round(fps))}"
    else:
        fps_str_ui = f"{fps:.2f}"

    field_order = str(v_stream.get("field_order") or "").strip().lower()
    is_interlaced = field_order in ("tt", "bb", "tb", "bt")
    color_trc = str(v_stream.get("color_transfer") or "").strip().lower()
    color_space = str(v_stream.get("color_space") or "").strip().lower()
    color_range = str(v_stream.get("color_range") or "").strip().lower()
    pix_fmt = str(v_stream.get("pix_fmt") or "").strip().lower()
    is_hdr = color_trc in ("arib-std-b67", "smpte2084")
    is_full_range = (color_range == "pc") or pix_fmt.startswith("yuvj")
    is_bt601 = (color_space in ("smpte170m", "bt470bg", "bt470m")) or (not color_space and h < 720)

    v_codec = str(v_stream.get("codec_name") or "").strip().lower()
    v_tag = str(v_stream.get("codec_tag_string") or "").strip()
    has_audio = (a_stream is not None)
    a_codec = str(a_stream.get("codec_name") or "").strip().lower() if has_audio else ""
    a_sr = int(a_stream.get("sample_rate") or 0) if has_audio else 0
    a_ch = int(a_stream.get("channels") or 0) if has_audio else 0

    dur = 0.0
    try:
        dur = float(fmt.get("duration") or v_stream.get("duration") or 0.0)
    except Exception:
        dur = 0.0
    est_frames = max(1, int(round(dur * fps))) if dur > 0 else 1

    # Capture timestamp from container tags -> fallback to file mtime
    capture_ts = None
    for k in ("creation_time", "com.apple.quicktime.creationdate", "DATE", "date"):
        if k in fmt_tags:
            capture_ts = _parse_iso_timestamp(fmt_tags[k])
            if capture_ts is not None:
                break
    if capture_ts is None:
        v_tags = v_stream.get("tags") or {}
        if "creation_time" in v_tags:
            capture_ts = _parse_iso_timestamp(v_tags["creation_time"])
    if capture_ts is None:
        try:
            capture_ts = float(os.path.getmtime(path))
        except OSError:
            capture_ts = 0.0

    ext = os.path.splitext(path)[1].lower()
    ext_up = ext.lstrip(".").upper() or "VID"

    audio_copy_ok = (not has_audio) or (
        a_codec == "aac" and a_sr in (44100, 48000) and 1 <= a_ch <= 2
    )
    video_ok_h265 = (
        ext == ".mp4"
        and v_codec == "hevc"
        and v_tag.lower() == "hvc1"
        and pix_fmt == "yuv420p"
        and not is_interlaced
        and not is_hdr
        and rotation == 0
    )
    video_browser_bad = (
        v_codec not in ("h264", "hevc")
        or pix_fmt not in ("yuv420p", "yuvj420p")
        or is_interlaced
        or (v_codec == "hevc" and v_tag.lower() != "hvc1")
    )
    audio_browser_bad = has_audio and (not audio_copy_ok)

    if video_ok_h265 and audio_copy_ok:
        fix_label = "OK"
    elif video_browser_bad and audio_browser_bad:
        fix_label = "Vid+Aud!"
    elif video_browser_bad:
        fix_label = "Video!"
    elif audio_browser_bad:
        fix_label = "Audio!"
    else:
        fix_label = "Remux/H265"

    v_lbl = _video_short_label(v_codec)
    a_lbl = _audio_short_label(a_codec, has_audio)
    ftype = f"{ext_up} {v_lbl}+{a_lbl}"
    can_rife = (not is_interlaced) and (fps < 49.0)

    return {
        "path": path,
        "ext": ext,
        "width": w,
        "height": h,
        "disp_w": disp_w,
        "disp_h": disp_h,
        "rotation": rotation,
        "sar": sar_eff,
        "sar_float": sar_float,
        "dar": dar_eff,
        "dar_float": dar_float,
        "fps": fps,
        "fps_frac": fps_frac,
        "fps_str": f"{fps_frac.numerator}/{fps_frac.denominator}",
        "fps_str_ui": fps_str_ui,
        "duration": dur,
        "est_frames": est_frames,
        "field_order": field_order,
        "is_interlaced": is_interlaced,
        "is_hdr": is_hdr,
        "is_full_range": is_full_range,
        "is_bt601": is_bt601,
        "color_space": color_space,
        "color_transfer": color_trc,
        "color_range": color_range,
        "pix_fmt": pix_fmt,
        "v_codec": v_codec,
        "v_tag": v_tag,
        "has_audio": has_audio,
        "a_codec": a_codec,
        "a_sr": a_sr,
        "a_ch": a_ch,
        "capture_ts": capture_ts,
        "audio_copy_ok": audio_copy_ok,
        "video_ok_h265": video_ok_h265,
        "video_browser_bad": video_browser_bad,
        "audio_browser_bad": audio_browser_bad,
        "ftype": ftype,
        "fix_label": fix_label,
        "can_rife": can_rife,
    }


def _resolve_video_base_and_target_size(vinfo, use_upscale=False):
    disp_w = vinfo["disp_w"]
    disp_h = vinfo["disp_h"]
    dar_float = vinfo["dar_float"]
    sar_float = vinfo["sar_float"]
    if abs(sar_float - 1.0) > 0.02:
        base_h = _even(disp_h)
        base_w = _even(round(base_h * dar_float))
    else:
        base_w = _even(disp_w)
        base_h = _even(disp_h)

    if use_upscale:
        target_h = 1080 if (500 <= disp_h < 600) else (base_h * 2)
        out_h = _even(target_h)
        out_w = _even(round(out_h * dar_float))
    else:
        out_w, out_h = base_w, base_h
    return base_w, base_h, out_w, out_h


def _build_norm_vf(vinfo, out_w, out_h):
    """Build FFmpeg video filter normalizing deinterlace, HDR, range, BT.601->BT.709, square pixels."""
    parts = []
    if vinfo["is_interlaced"]:
        parts.append("bwdif=mode=1:parity=auto:deint=interlaced")
    if vinfo["is_hdr"] and _ffmpeg_has_filter("zscale") and _ffmpeg_has_filter("tonemap"):
        parts.append(
            "zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1:1,format=yuv420p"
        )
    else:
        opts = ["flags=lanczos"]
        if vinfo["is_full_range"]:
            opts.append("in_range=full")
        if vinfo["is_bt601"]:
            opts.append("in_color_matrix=bt601")
        opts.append("out_range=tv")
        opts.append("out_color_matrix=bt709")
        parts.append(f"scale={out_w}:{out_h}:{':'.join(opts)},setsar=1:1,format=yuv420p")
    return ",".join(parts)


def decode_video_preview_rgb(path, max_w=1600, max_h=1200):
    """Extract one upright, deinterlaced, DAR-corrected RGB24 preview frame from any video."""
    import numpy as np

    vinfo = probe_video_file(path)
    base_w, base_h, _ow, _oh = _resolve_video_base_and_target_size(vinfo, use_upscale=False)
    scale_f = min(max_w / max(base_w, 1), max_h / max(base_h, 1), 1.0)
    pw = _even(base_w * scale_f)
    ph = _even(base_h * scale_f)
    dur = vinfo["duration"]
    seek_t = min(5.0, max(0.0, dur * 0.2)) if dur > 3.0 else 0.0

    vf_parts = []
    if vinfo["is_interlaced"]:
        vf_parts.append("bwdif=mode=0:parity=auto:deint=interlaced")
    vf_parts.append(f"scale={pw}:{ph}:flags=lanczos")
    cmd = ["ffmpeg", "-v", "error"]
    if seek_t > 0.1:
        cmd += ["-ss", f"{seek_t:.2f}"]
    cmd += [
        "-i", path,
        "-map", "0:v:0",
        "-vf", ",".join(vf_parts),
        "-frames:v", "1",
        "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=30)
    expected = pw * ph * 3
    if len(raw) < expected:
        raise RuntimeError(f"Could not decode preview frame from {path} ({len(raw)}/{expected} bytes)")
    rgb_np = np.frombuffer(raw[:expected], dtype=np.uint8).reshape((ph, pw, 3)).copy()
    return rgb_np, base_w, base_h


def resolve_video_output_path(vinfo, rel_path, out_dir, use_upscale=False, use_interp=False):
    """Build output .mp4 path under out_dir preserving any relative subdirectory."""
    rel_norm = (rel_path or os.path.basename(vinfo["path"])).replace("\\", "/")
    sub_dir = os.path.dirname(rel_norm)
    stem = os.path.splitext(os.path.basename(rel_norm))[0]
    tags = []
    if use_upscale:
        tags.append("_1080p" if (500 <= vinfo["disp_h"] < 600) else "_2x")
    if use_interp and vinfo["can_rife"]:
        tags.append("_2xfps")
    out_name = f"{stem}{''.join(tags)}_h265.mp4"
    target_dir = os.path.join(out_dir, sub_dir.replace("/", os.sep)) if sub_dir else out_dir
    return os.path.join(target_dir, out_name)


def _ffmpeg_has_encoder_fast(name):
    if name in _FFMPEG_ENC_CACHE:
        return _FFMPEG_ENC_CACHE[name]
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-v", "error", "-encoders"],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        ok = any(f" {name} " in line for line in out.splitlines())
    except Exception:
        ok = False
    _FFMPEG_ENC_CACHE[name] = ok
    return ok


def _has_nvenc_fast():
    """Detect NVIDIA NVENC without importing PyTorch or initializing CUDA."""
    global _HAS_NVENC_CACHE
    if _HAS_NVENC_CACHE is not None:
        return _HAS_NVENC_CACHE
    has_driver = False
    if sys.platform == "win32":
        nvcuda = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvcuda.dll")
        has_driver = os.path.isfile(nvcuda)
    elif sys.platform.startswith("linux"):
        try:
            r = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=5)
            has_driver = (r.returncode == 0)
        except Exception:
            has_driver = False
    _HAS_NVENC_CACHE = bool(has_driver and _ffmpeg_has_encoder_fast("hevc_nvenc"))
    return _HAS_NVENC_CACHE


def list_cuda_gpus_fast():
    """
    Enumerate NVIDIA CUDA GPUs in exact CUDA driver / PyTorch / FFmpeg `-gpu` order
    without importing PyTorch or initializing a CUDA context.
    Always returns [] on macOS or if CUDA driver is unavailable.
    """
    if sys.platform == "darwin":
        return []
    import ctypes

    try:
        if sys.platform == "win32":
            cuda = ctypes.WinDLL("nvcuda.dll")
        elif sys.platform.startswith("linux"):
            cuda = ctypes.CDLL("libcuda.so.1")
        else:
            return []
        if cuda.cuInit(0) != 0:
            return []
        cnt = ctypes.c_int(0)
        if cuda.cuDeviceGetCount(ctypes.byref(cnt)) != 0 or cnt.value <= 0:
            return []
        total_mem_fn = getattr(cuda, "cuDeviceTotalMem_v2", None) or getattr(cuda, "cuDeviceTotalMem", None)
        gpus = []
        for i in range(cnt.value):
            dev = ctypes.c_int(0)
            if cuda.cuDeviceGet(ctypes.byref(dev), i) != 0:
                continue
            buf = ctypes.create_string_buffer(256)
            if cuda.cuDeviceGetName(buf, 256, dev) == 0:
                full_name = buf.value.decode("utf-8", errors="replace").strip()
            else:
                full_name = f"CUDA GPU {i}"
            vram_gb = 0.0
            if total_mem_fn is not None:
                mem = ctypes.c_size_t(0)
                if total_mem_fn(ctypes.byref(mem), dev) == 0:
                    vram_gb = float(mem.value) / float(1024 ** 3)
            short = full_name.replace("NVIDIA GeForce ", "").replace("NVIDIA ", "").strip()
            gpus.append({
                "index": i,
                "name": full_name,
                "short_name": short,
                "vram_gb": vram_gb,
            })
        return gpus
    except Exception:
        return []


def get_selected_cuda_index():
    try:
        idx = int(os.environ.get("VUZE_GPU_INDEX", "0"))
    except ValueError:
        idx = 0
    return max(0, idx)


def set_selected_cuda_index(idx):
    val = max(0, int(idx))
    os.environ["VUZE_GPU_INDEX"] = str(val)
    return val


def _build_universal_hevc_args(use_cuda, cq=19):
    if use_cuda:
        gpu_idx = get_selected_cuda_index()
        return [
            "-c:v", "hevc_nvenc", "-gpu", str(gpu_idx), "-preset", "p6", "-tune", "hq",
            "-profile:v", "main",
            "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
            "-multipass", "qres", "-spatial-aq", "1", "-aq-strength", "8",
            "-temporal-aq", "1", "-rc-lookahead", "24", "-b_ref_mode", "middle",
            "-tag:v", "hvc1",
        ]
    if sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64") and _ffmpeg_has_encoder_fast("hevc_videotoolbox"):
        vt_q = max(25, min(90, int(round(100 - cq * 1.8))))
        return ["-c:v", "hevc_videotoolbox", "-profile:v", "main", "-q:v", str(vt_q), "-tag:v", "hvc1"]
    return ["-c:v", "libx265", "-preset", "medium", "-crf", str(cq + 1), "-profile:v", "main", "-tag:v", "hvc1"]


def _format_utc_iso(ts):
    if not ts or ts <= 0:
        return None
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def render_video_universal(
    in_path,
    out_path,
    upscale=False,
    ai_denoise=False,
    interp=False,
    cq=19,
    ai_denoise_cb=None,
    cancel_event=None,
):
    """
    Convert any video file into universally compatible 8-bit H.265 (Main, hvc1, yuv420p,
    BT.709 TV-range) + AAC-LC (48 kHz stereo) + faststart MP4.
    """
    vinfo = probe_video_file(in_path)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    use_upscale = bool(upscale)
    use_ai_denoise = bool(ai_denoise)
    use_rife = bool(interp) and vinfo["can_rife"]
    use_ai_path = use_upscale or use_ai_denoise or use_rife

    base_w, base_h, out_w, out_h = _resolve_video_base_and_target_size(vinfo, use_upscale=use_upscale)
    base_fps_frac = (vinfo["fps_frac"] * 2) if vinfo["is_interlaced"] else vinfo["fps_frac"]
    final_fps_frac = (base_fps_frac * 2) if use_rife else base_fps_frac
    out_fps_str = f"{final_fps_frac.numerator}/{final_fps_frac.denominator}"
    out_fps_val = float(final_fps_frac)
    est_frames = max(1, int(round(vinfo["duration"] * float(base_fps_frac)))) if vinfo["duration"] > 0 else vinfo["est_frames"]

    print(
        f"MKV/MOV Mod: {vinfo['ftype']} | {vinfo['width']}x{vinfo['height']}"
        + (f" (rot {vinfo['rotation']}°)" if vinfo["rotation"] else "")
        + f" -> {out_w}x{out_h} @ {out_fps_val:.2f} fps | H.265 Main hvc1 (8-bit) + "
        + ("No Audio" if not vinfo["has_audio"] else ("AAC copy" if (vinfo["audio_copy_ok"] and not use_ai_path) else "AAC-LC 48kHz"))
    )
    if bool(interp) and not vinfo["can_rife"]:
        if vinfo["is_interlaced"]:
            print("RIFE 2x FPS: automatikusan kikapcsolva (interlaced -> bwdif 2x deinterlace)")
        else:
            print(f"RIFE 2x FPS: automatikusan kikapcsolva (forras >= 50 fps: {vinfo['fps']:.2f} fps)")

    if not use_ai_path:
        device = None
        use_cuda = _has_nvenc_fast()
    else:
        from vuze_cuda_render import _select_device
        device = _select_device()
        use_cuda = (device.type == "cuda")
    v_enc_args = _build_universal_hevc_args(use_cuda, cq=cq)

    if not vinfo["has_audio"]:
        a_args = ["-an"]
    elif vinfo["audio_copy_ok"] and not use_ai_path:
        a_args = ["-c:a", "copy"]
    else:
        a_args = ["-c:a", "aac", "-profile:a", "aac_low", "-ar", "48000", "-ac", "2", "-b:a", "192k"]

    cap_ts = float(vinfo.get("capture_ts") or 0.0)
    iso_utc = _format_utc_iso(cap_ts)
    comment_str = (
        f"vuze_cuda_render | MKV/MOV | {vinfo['ftype']} | {out_w}x{out_h} | "
        f"H265-Main-hvc1 | https://github.com/hgabor47/vuzexr_cuda_render"
    )
    meta_args = ["-metadata", f"comment={comment_str}"]
    if iso_utc:
        meta_args += ["-metadata", f"creation_time={iso_utc}"]

    # ---------------- Fast direct FFmpeg GPU path ----------------
    if not use_ai_path:
        vf_str = _build_norm_vf(vinfo, out_w, out_h)
        cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-fflags", "+genpts+discardcorrupt",
            "-i", in_path,
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", vf_str,
            "-fps_mode", "passthrough",
        ] + v_enc_args + [
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709", "-color_range", "tv",
        ] + a_args + meta_args + [
            "-movflags", "+faststart",
            "-progress", "pipe:1",
            "-nostats",
            out_path,
        ]
        stderr_lines = []
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")

        def _drain_err():
            try:
                for ln in proc.stderr:
                    s = ln.strip()
                    if s:
                        stderr_lines.append(s)
            except Exception:
                pass

        t_err = threading.Thread(target=_drain_err, daemon=True)
        t_err.start()
        last_reported = -1
        out_frames = 0
        try:
            for line in proc.stdout:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    break
                line = line.strip()
                if line.startswith("frame="):
                    try:
                        out_frames = int(line.split("=", 1)[1].strip())
                    except ValueError:
                        continue
                    if out_frames >= last_reported + 50 or out_frames == est_frames:
                        last_reported = out_frames
                        print(f"Renderelve: {out_frames}/{max(est_frames, out_frames)} kepkocka")
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass
            rc = proc.wait()
            t_err.join(timeout=5.0)

        if cancel_event is not None and cancel_event.is_set():
            if os.path.isfile(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass
            raise InterruptedError("Felhasznalo altal megszakitva.")
        if rc != 0:
            err_msg = "; ".join(stderr_lines[-5:]) if stderr_lines else f"exit code {rc}"
            if os.path.isfile(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass
            raise RuntimeError(f"FFmpeg hiba: {err_msg}")

        if cap_ts > 0 and os.path.isfile(out_path):
            try:
                os.utime(out_path, (cap_ts, cap_ts))
            except OSError:
                pass
        print(f"Kesz: {out_path} ({out_frames} kepkocka)")
        return {
            "out_path": out_path,
            "out_w": out_w,
            "out_h": out_h,
            "out_fps": out_fps_val,
            "out_frames": out_frames,
            "ai_active": 0,
            "ai_total": 0,
            "used_rife": False,
            "used_upscale": False,
        }

    # ---------------- AI GPU path (FastDVDnet / RIFE / SPAN 2x) ----------------
    import numpy as np
    import torch
    import torch.nn.functional as F
    from vuze_cuda_render import cas_sharpen_luma

    is_mps = (device.type == "mps")
    pix_dtype = torch.float16 if use_cuda else torch.float32

    ai_denoiser = None
    if use_ai_denoise:
        from vuze_fastdvdnet import AdaptiveFastDVDnet
        try:
            print("FastDVDnet AI denoise betoltese...")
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

    dec_vf = _build_norm_vf(vinfo, base_w, base_h)
    dec_cmd = [
        "ffmpeg", "-v", "error", "-fflags", "+genpts+discardcorrupt",
        "-i", in_path, "-map", "0:v:0",
        "-vf", dec_vf, "-fps_mode", "passthrough",
        "-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ]
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p",
        "-s", f"{out_w}x{out_h}", "-r", out_fps_str,
        "-i", "-",
        "-fflags", "+genpts+discardcorrupt",
        "-i", in_path,
        "-map", "0:v:0", "-map", "1:a:0?",
    ] + v_enc_args + [
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709", "-color_range", "tv",
    ] + a_args + meta_args + [
        "-movflags", "+faststart",
        out_path,
    ]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)

    y_size = base_w * base_h
    uv_size = y_size // 4
    frame_bytes = y_size + 2 * uv_size

    out_y_elems = out_w * out_h
    out_uv_elems = (out_w // 2) * (out_h // 2)
    frame_out_elems = out_y_elems + 2 * out_uv_elems
    if use_cuda:
        vram_gb = torch.cuda.get_device_properties(device).total_memory / float(1024 ** 3)
        if out_w * out_h <= 2_200_000:
            finish_batch_size = 4 if vram_gb >= 10.0 else 2
        elif out_w * out_h <= 4_500_000:
            finish_batch_size = 2 if vram_gb >= 10.0 else 1
        else:
            finish_batch_size = 1
    else:
        finish_batch_size = 1
    n_out_slots = 4

    stop_event = threading.Event()
    err_box = []

    def _read_exact_into(stream, mv):
        got = 0
        total = len(mv)
        while got < total:
            n = stream.readinto(mv[got:])
            if not n:
                return got
            got += n
        return got

    if use_cuda:
        h_in_slots = [torch.empty(frame_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        h_in_mvs = [memoryview(t.numpy()) for t in h_in_slots]
        in_events = [None, None]
        in_slot_idx = 0

        h_out_slots = [
            torch.empty((finish_batch_size, frame_out_elems), dtype=torch.uint8, pin_memory=True)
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
    in_idx = 0
    valid_y_in = torch.ones((1, 1, base_h, base_w), device=device, dtype=torch.bool)
    valid_uv_in = torch.ones((1, 1, base_h // 2, base_w // 2), device=device, dtype=torch.bool)
    valid_y_out = torch.ones((1, 1, out_h, out_w), device=device, dtype=torch.bool)
    sh_eff = 0.25 if upscaler is not None else 0.0
    pending_y = []
    pending_uv = []

    def _pack_batch_and_write(yb, uvb):
        nonlocal out_frames
        if stop_event.is_set():
            return False
        bsz = int(yb.shape[0])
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
            # Input is already BT.709 TV-range from _build_norm_vf
            oy, ouv = upscaler.upscale_yuv(by, buv, out_wh=(out_w, out_h), src_bt601=False)
        elif by.shape[3] != out_w or by.shape[2] != out_h:
            rmode = "bilinear" if is_mps else "bicubic"
            oy = F.interpolate(by.to(pix_dtype), size=(out_h, out_w), mode=rmode, align_corners=False).clamp(0.0, 255.0)
            ouv = F.interpolate(buv.to(pix_dtype), size=(out_h // 2, out_w // 2), mode="bilinear", align_corners=False).clamp(0.0, 255.0)
        else:
            oy, ouv = by, buv
        if sh_eff > 0.0:
            oy = cas_sharpen_luma(oy.to(pix_dtype), valid_y_out, sh_eff)
        return _pack_batch_and_write(oy, ouv)

    def _finish_frame(ry, ruv):
        pending_y.append(ry)
        pending_uv.append(ruv)
        if len(pending_y) >= finish_batch_size:
            return _flush_finish_batch()
        return True

    def _emit_with_optional_rife(r_idx, ry, ruv):
        if interpolator is None:
            return _finish_frame(ry, ruv)
        if r_idx == 0:
            interpolator.prime(ry, ruv)
            return _finish_frame(ry, ruv)
        mid_y, mid_uv = interpolator.step(ry, ruv)
        return _finish_frame(mid_y, mid_uv) and _finish_frame(ry, ruv)

    normal_eof = False
    try:
        with torch.no_grad():
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    stop_event.set()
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
                    cur_y = g_raw[:y_size].view(1, 1, base_h, base_w).to(pix_dtype)
                    cur_uv = g_raw[y_size:].view(1, 2, base_h // 2, base_w // 2).to(pix_dtype)
                else:
                    raw = dec.stdout.read(frame_bytes)
                    if not raw or len(raw) < frame_bytes:
                        normal_eof = True
                        break
                    arr = np.frombuffer(raw, dtype=np.uint8)
                    y_np = arr[:y_size].reshape((1, 1, base_h, base_w))
                    u_np = arr[y_size : y_size + uv_size].reshape((1, 1, base_h // 2, base_w // 2))
                    v_np = arr[y_size + uv_size :].reshape((1, 1, base_h // 2, base_w // 2))
                    cur_y = torch.from_numpy(y_np.copy()).to(device).to(pix_dtype)
                    cur_uv = torch.cat(
                        (
                            torch.from_numpy(u_np.copy()).to(device).to(pix_dtype),
                            torch.from_numpy(v_np.copy()).to(device).to(pix_dtype),
                        ),
                        dim=1,
                    )
                if ai_denoiser is None:
                    if not _emit_with_optional_rife(in_idx, cur_y, cur_uv):
                        break
                else:
                    ready = ai_denoiser.push(in_idx, cur_y, cur_uv, valid_y_in, valid_uv_in, iso_val=None)
                    aborted = False
                    for r_idx, r_y, r_uv, _rvy, _rvuv, _used_ai in ready:
                        if not _emit_with_optional_rife(r_idx, r_y, r_uv):
                            aborted = True
                            break
                    if aborted:
                        break
                in_idx += 1
                if in_idx % 50 == 0:
                    dn_sfx = ""
                    if ai_denoiser is not None and ai_denoiser.frame_log:
                        _, sig_l, alp_l = ai_denoiser.frame_log[-1]
                        dn_sfx = f" | AI-DN ON (s={sig_l:.1f})" if (alp_l > 1e-4 and sig_l > 0.0) else " | AI-DN skip"
                        if ai_denoise_cb is not None:
                            ai_denoise_cb(
                                [(s, a) for _, s, a in ai_denoiser.frame_log],
                                max(est_frames, in_idx),
                                ai_denoiser.active_frames,
                                ai_denoiser.total_frames,
                                ai_denoiser.avg_sigma(),
                                False,
                            )
                    print(f"Renderelve: {in_idx}/{max(est_frames, in_idx)} kepkocka{dn_sfx}")

            if normal_eof and not stop_event.is_set():
                if ai_denoiser is not None:
                    for r_idx, r_y, r_uv, _rvy, _rvuv, _used_ai in ai_denoiser.flush():
                        if not _emit_with_optional_rife(r_idx, r_y, r_uv):
                            break
                    if ai_denoise_cb is not None:
                        ai_denoise_cb(
                            [(s, a) for _, s, a in ai_denoiser.frame_log],
                            max(in_idx, ai_denoiser.total_frames),
                            ai_denoiser.active_frames,
                            ai_denoiser.total_frames,
                            ai_denoiser.avg_sigma(),
                            True,
                        )
                if interpolator is not None and in_idx > 0 and interpolator.prev_y is not None:
                    _finish_frame(interpolator.prev_y, interpolator.prev_uv)
                _flush_finish_batch()

            while not stop_event.is_set():
                try:
                    q_out.put(None, timeout=0.5)
                    break
                except queue.Full:
                    continue
    finally:
        if not normal_eof or err_box:
            stop_event.set()
        t_write.join(timeout=120.0)
        if not normal_eof:
            for p in (dec, enc):
                if p.poll() is None:
                    p.terminate()
        try:
            dec.stdout.close()
        except OSError:
            pass
        rc_d = dec.wait()
        rc_e = enc.wait()

    if cancel_event is not None and cancel_event.is_set():
        if os.path.isfile(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
        raise InterruptedError("Felhasznalo altal megszakitva.")
    if err_box:
        raise RuntimeError("; ".join(err_box))
    if rc_d != 0 or rc_e != 0:
        raise RuntimeError(f"FFmpeg hiba (dec={rc_d}, enc={rc_e})")

    if cap_ts > 0 and os.path.isfile(out_path):
        try:
            os.utime(out_path, (cap_ts, cap_ts))
        except OSError:
            pass
    print(f"Kesz: {out_path} ({out_frames} kepkocka)")
    return {
        "out_path": out_path,
        "out_w": out_w,
        "out_h": out_h,
        "out_fps": out_fps_val,
        "out_frames": out_frames,
        "ai_active": (ai_denoiser.active_frames if ai_denoiser is not None else 0),
        "ai_total": (ai_denoiser.total_frames if ai_denoiser is not None else 0),
        "used_rife": (interpolator is not None),
        "used_upscale": (upscaler is not None),
    }
