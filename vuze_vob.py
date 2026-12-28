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
import json
import zlib
import math
import queue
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

    raw = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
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
        cmd_idet += ["-i", first, "-vf", "idet", "-frames:v", "120", "-an", "-f", "null", "-"]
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
        if tff > bff:
            parity = "tff"
        elif bff > tff:
            parity = "bff"
        else:
            parity = "auto"
    else:
        is_interlaced = field_order in ("tt", "bb", "tb", "bt")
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
    cmd += [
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
    yf = y_batch.float()
    uv_up = F.interpolate(uv_batch.float() - 128.0, size=(yf.shape[2], yf.shape[3]), mode="bilinear", align_corners=False)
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


def _deterministic_grain_field(pix_idx, frame_idx, seed, kernel_3x3):
    """Generate deterministic cross-platform unit-std ~1.3px Gaussian grain [1,1,H,W]."""
    import torch
    import torch.nn.functional as F

    base = pix_idx + int(frame_idx) * 0x9E3779B1 + int(seed) * 0x85EBCA77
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
    yf = y_t.float()
    g_soft = _deterministic_grain_field(pix_idx, frame_idx, seed, kernel_3x3)
    w = _midtone_grain_weight(yf)
    return (yf + g_soft * (float(strength) * w)).clamp(0.0, 255.0).to(y_t.dtype)


def render_vob_group(
    vob_paths,
    out_path,
    upscale=None,
    ai_denoise=False,
    interp=False,
    cq=17,
    bit10=True,
    sharpen=0.25,
    vhs_chroma_denoise=True,
    film_grain=None,
    grain_seed=None,
    ai_denoise_cb=None,
    cancel_event=None,
    max_seconds=None,
):
    """Restore & convert a DVD VOB Title Set (1 or more .VOB parts) into a single HEVC MP4."""
    import numpy as np
    import torch
    from vuze_cuda_render import _select_device, _ffmpeg_has_encoder, bilateral_denoise, cas_sharpen_luma

    info = probe_vob_group(vob_paths)
    src_w = info["width"]
    src_h = info["height"]
    is_interlaced = info["is_interlaced"]
    parity = info["parity"]
    dar_float = info["dar_float"]
    use_upscale = info["default_upscale"] if upscale is None else bool(upscale)
    use_rife = bool(interp) and info["can_rife"]
    is_sd = (src_h < 720)

    out_w, out_h = _resolve_target_size(src_w, src_h, dar_float, use_upscale)
    base_fps_frac = info["out_fps_base_frac"]
    final_fps_frac = (base_fps_frac * 2) if use_rife else base_fps_frac
    out_fps_str = f"{final_fps_frac.numerator}/{final_fps_frac.denominator}"
    out_fps_val = float(final_fps_frac)

    dur_target = info["duration_est"]
    if max_seconds is not None and float(max_seconds) > 0:
        dur_target = min(dur_target, float(max_seconds)) if dur_target > 0 else float(max_seconds)
    est_in_frames = max(1, int(round(dur_target * float(base_fps_frac)))) if dur_target > 0 else 1

    print(
        f"VOB Mod: {info['ftype']} ({len(vob_paths)} resz) | {src_w}x{src_h} (DAR {info['dar']}) -> "
        f"{out_w}x{out_h} @ {out_fps_val:.2f} fps"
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
    if use_cuda:
        if bit10:
            in_pix_fmt = "p010le"
            out_pix_fmt = "p010le"
            profile_args = ["-profile:v", "main10"]
        else:
            in_pix_fmt = "yuv420p"
            out_pix_fmt = "yuv420p"
            profile_args = []
        v_enc_args = [
            "-c:v", "hevc_nvenc", "-preset", "p6", "-tune", "hq",
        ] + profile_args + [
            "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
            "-multipass", "qres", "-spatial-aq", "1", "-aq-strength", "8",
            "-temporal-aq", "1", "-rc-lookahead", "32", "-b_ref_mode", "middle",
            "-tag:v", "hvc1",
        ]
    elif sys.platform == "darwin" and _ffmpeg_has_encoder("hevc_videotoolbox"):
        vt_q = max(25, min(90, int(round(100 - cq * 1.8))))
        if bit10:
            in_pix_fmt = "p010le"
            out_pix_fmt = "p010le"
            v_enc_args = ["-c:v", "hevc_videotoolbox", "-profile:v", "main10", "-q:v", str(vt_q), "-tag:v", "hvc1"]
        else:
            in_pix_fmt = "yuv420p"
            out_pix_fmt = "yuv420p"
            v_enc_args = ["-c:v", "hevc_videotoolbox", "-q:v", str(vt_q), "-tag:v", "hvc1"]
    else:
        if bit10:
            in_pix_fmt = "yuv420p10le"
            out_pix_fmt = "yuv420p10le"
            v_enc_args = ["-c:v", "libx265", "-preset", "medium", "-crf", str(cq), "-profile:v", "main10", "-tag:v", "hvc1"]
        else:
            in_pix_fmt = "yuv420p"
            out_pix_fmt = "yuv420p"
            v_enc_args = ["-c:v", "libx265", "-preset", "medium", "-crf", str(cq), "-tag:v", "hvc1"]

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
        f"vuze_cuda_render | VOB | {info['ftype']} | {out_w}x{out_h} | "
        f"upscale={'SPAN-2x' if upscaler is not None else 'bicubic'} | "
        f"cas={sh_eff:.2f} | {grain_tag} | https://github.com/hgabor47/vuzexr_cuda_render"
    )

    print(
        f"Pipeline (VOB): {'bwdif 50/60p' if is_interlaced else 'progressziv'} | "
        f"ChromaDN={'on' if vhs_chroma_denoise else 'off'} | "
        f"AI-DN={'FastDVDnet(3.5..5.5)' if ai_denoiser is not None else 'off'} | "
        f"RIFE={'2x' if interpolator is not None else 'off'} | "
        f"Upscale={'SPAN 2x' if upscaler is not None else 'bicubic'} | "
        f"CAS={sh_eff:.2f} | Grain={grain_eff:.2f}" + (f" (seed={grain_seed_eff})" if grain_eff > 0.0 else "") +
        f" | {'10-bit' if bit10 else '8-bit'} ({in_pix_fmt})"
    )

    concat_in = _concat_spec(vob_paths)
    dec_cmd = ["ffmpeg", "-v", "error", "-fflags", "+genpts+discardcorrupt", "-i", concat_in]
    if is_interlaced:
        dec_cmd += ["-vf", f"bwdif=mode=1:parity={parity}:deint=all"]
    if max_seconds is not None and float(max_seconds) > 0:
        dec_cmd += ["-t", f"{float(max_seconds):.3f}"]
    dec_cmd += ["-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]

    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", in_pix_fmt,
        "-s", f"{out_w}x{out_h}", "-r", out_fps_str,
        "-i", "-",
        "-fflags", "+genpts+discardcorrupt",
    ]
    if max_seconds is not None and float(max_seconds) > 0:
        enc_cmd += ["-t", f"{float(max_seconds):.3f}"]
    enc_cmd += ["-i", concat_in, "-map", "0:v:0", "-map", "1:a:0?"]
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

    q_out = queue.Queue(maxsize=8)
    stop_event = threading.Event()
    err_box = []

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
    prev_y_ref = None
    prev_uv_ema = None
    valid_y_in = torch.ones((1, 1, src_h, src_w), device=device, dtype=torch.bool)
    valid_uv_in = torch.ones((1, 1, src_h // 2, src_w // 2), device=device, dtype=torch.bool)
    valid_y_out = torch.ones((1, 1, out_h, out_w), device=device, dtype=torch.bool)

    def _pack_and_write(yb, uvb):
        nonlocal out_frames
        if stop_event.is_set():
            return False
        s_y = yb[0, 0]
        s_u = uvb[0, 0]
        s_v = uvb[0, 1]
        if in_pix_fmt == "p010le":
            y10 = (torch.round(s_y.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) << 6)
            u10 = (torch.round(s_u.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) << 6)
            v10 = (torch.round(s_v.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) << 6)
            if use_cuda:
                y10, u10, v10 = y10.to(torch.uint16), u10.to(torch.uint16), v10.to(torch.uint16)
            uv10 = torch.stack((u10, v10), dim=-1)
            raw_bytes = torch.cat((y10.reshape(-1), uv10.reshape(-1))).cpu().numpy().astype(np.uint16, copy=False).tobytes()
        elif in_pix_fmt == "yuv420p10le":
            y10 = torch.round(s_y.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32)
            u10 = torch.round(s_u.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32)
            v10 = torch.round(s_v.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32)
            if use_cuda:
                y10, u10, v10 = y10.to(torch.uint16), u10.to(torch.uint16), v10.to(torch.uint16)
            raw_bytes = torch.cat((y10.reshape(-1), u10.reshape(-1), v10.reshape(-1))).cpu().numpy().astype(np.uint16, copy=False).tobytes()
        else:
            y8 = s_y.clamp(0.0, 255.0).to(torch.uint8)
            u8 = s_u.clamp(0.0, 255.0).to(torch.uint8)
            v8 = s_v.clamp(0.0, 255.0).to(torch.uint8)
            raw_bytes = torch.cat((y8.reshape(-1), u8.reshape(-1), v8.reshape(-1))).cpu().numpy().tobytes()

        while not stop_event.is_set():
            try:
                q_out.put(raw_bytes, timeout=0.5)
                out_frames += 1
                return True
            except queue.Full:
                continue
        return False

    def _finish_frame(ry, ruv):
        # Upscale (SPAN 2x) or DAR resize, converting SD BT.601 -> HD BT.709
        if upscaler is not None:
            oy, ouv = upscaler.upscale_yuv(ry, ruv, out_wh=(out_w, out_h), src_bt601=is_sd)
        elif is_sd:
            oy, ouv = _bt601_to_bt709_resize(ry, ruv, out_w, out_h, is_mps=is_mps)
        else:
            import torch.nn.functional as F
            rmode = "bilinear" if is_mps else "bicubic"
            oy = F.interpolate(ry.float(), size=(out_h, out_w), mode=rmode, align_corners=False).clamp(0.0, 255.0).to(pix_dtype)
            ouv = F.interpolate(ruv.float(), size=(out_h // 2, out_w // 2), mode="bilinear", align_corners=False).clamp(0.0, 255.0).to(pix_dtype)

        if sh_eff > 0.0:
            oy = cas_sharpen_luma(oy.to(pix_dtype), valid_y_out, sh_eff)
        if grain_eff > 0.0 and grain_kernel is not None and grain_pix_idx is not None:
            oy = _add_film_grain_luma(oy, grain_eff, grain_kernel, grain_pix_idx, out_frames, grain_seed_eff)
        return _pack_and_write(oy, ouv)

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
                raw = dec.stdout.read(frame_bytes)
                if not raw:
                    normal_eof = True
                    break
                if len(raw) < frame_bytes:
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

                # 1) VHS chroma denoise (bilateral UV + motion-gated temporal UV smoothing)
                if vhs_chroma_denoise:
                    cur_uv = bilateral_denoise(cur_uv, valid_uv_in, 0.45, is_chroma=True)
                    if prev_y_ref is not None and prev_uv_ema is not None:
                        mad = float((cur_y.float() - prev_y_ref).abs().mean().item())
                        if mad < 18.0:
                            cur_uv = (0.72 * cur_uv.float() + 0.28 * prev_uv_ema).to(pix_dtype)
                    prev_y_ref = cur_y.float()
                    prev_uv_ema = cur_uv.float()

                # 2) Optional gentle FastDVDnet at native SD resolution BEFORE upscale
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
                                max(est_in_frames, in_idx),
                                ai_denoiser.active_frames,
                                ai_denoiser.total_frames,
                                ai_denoiser.avg_sigma(),
                                False,
                            )
                    print(f"Renderelve: {in_idx}/{max(est_in_frames, in_idx)} kepkocka{dn_sfx}")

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
        if stop_event.is_set() and not normal_eof:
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
        "in_frames": in_idx,
        "ai_active": (ai_denoiser.active_frames if ai_denoiser is not None else 0),
        "ai_total": (ai_denoiser.total_frames if ai_denoiser is not None else 0),
        "used_rife": (interpolator is not None),
        "used_upscale": (upscaler is not None),
        "grain_seed": grain_seed_eff,
        "grain_strength": grain_eff,
    }


def remove_deterministic_grain_mp4(in_mp4, out_mp4, cq=17, bit10=True, cancel_event=None):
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
        in_pix_fmt = "p010le" if bit10 else "yuv420p"
        out_pix_fmt = in_pix_fmt
        prof = ["-profile:v", "main10"] if bit10 else []
        v_enc_args = [
            "-c:v", "hevc_nvenc", "-preset", "p6", "-tune", "hq",
        ] + prof + [
            "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
            "-multipass", "qres", "-spatial-aq", "1", "-aq-strength", "8",
            "-temporal-aq", "1", "-rc-lookahead", "32", "-b_ref_mode", "middle",
            "-tag:v", "hvc1",
        ]
    elif sys.platform == "darwin" and _ffmpeg_has_encoder("hevc_videotoolbox"):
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
                    y_np_out = (y10_out << 6).cpu().numpy().astype(np.uint16)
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
