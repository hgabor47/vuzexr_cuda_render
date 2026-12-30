import os
import re
import sys
import glob
import json
import math
import time
import queue
import shutil
import struct
import argparse
import threading
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import yaml
import torch
import torch.nn.functional as F

def _select_device():
    if torch.cuda.is_available():
        try:
            idx = int(os.environ.get("VUZE_GPU_INDEX", "0"))
        except ValueError:
            idx = 0
        cnt = torch.cuda.device_count()
        if not (0 <= idx < cnt):
            idx = 0
        try:
            torch.cuda.set_device(idx)
        except Exception:
            idx = 0
        return torch.device(f"cuda:{idx}")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_app_dir():
    env_dir = os.environ.get("VUZE_APP_DIR")
    if env_dir:
        return os.path.abspath(env_dir)
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


DEFAULT_MASKS_DIR = os.path.join(get_app_dir(), "lens_masks")


# ---------------------------------------------------------------------------
# Profile loading & saving
# ---------------------------------------------------------------------------

def load_defect_profile(serial, lens_repair_arg="auto", masks_dir=DEFAULT_MASKS_DIR):
    """Load camera defect JSON profile or return None if disabled / not found in auto mode."""
    if not lens_repair_arg or str(lens_repair_arg).lower() == "off":
        return None
    if str(lens_repair_arg).lower() == "auto":
        if not serial:
            return None
        path = os.path.join(masks_dir, f"{serial}_defect.json")
        if not os.path.isfile(path):
            return None
    else:
        path = str(lens_repair_arg)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Lencsehiba profil nem talalhato: {path}")

    with open(path, "r", encoding="utf-8") as f:
        prof = json.load(f)
    prof["_base_dir"] = os.path.dirname(os.path.abspath(path))
    prof["_path"] = os.path.abspath(path)
    if not prof.get("defects"):
        return None
    print(f"Lencsehiba profil betoltve: {path} ({len(prof['defects'])} hiba)")
    return prof


def get_defect_count(serial, masks_dir=DEFAULT_MASKS_DIR):
    """Return the number of saved defects in serial's profile JSON (0 if missing/invalid)."""
    return len(list_defects(serial, masks_dir=masks_dir))


def list_defects(serial, masks_dir=DEFAULT_MASKS_DIR):
    """Return list of defect dicts from serial's profile JSON ([] if missing/invalid)."""
    if not serial:
        return []
    json_path = os.path.join(masks_dir, f"{serial}_defect.json")
    if not os.path.isfile(json_path):
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            prof = json.load(f)
        defects = prof.get("defects", [])
        return list(defects) if isinstance(defects, list) else []
    except Exception:
        return []


def has_defect_profile(serial, masks_dir=DEFAULT_MASKS_DIR):
    """Return True if a saved lens defect profile JSON exists for serial."""
    return get_defect_count(serial, masks_dir=masks_dir) > 0


def delete_defect_by_id(serial, defect_id=None, masks_dir=DEFAULT_MASKS_DIR):
    """
    Delete one saved defect by id (or all defects when defect_id is None).
    Deletes a mask PNG only when no remaining defect references it.
    Removes the JSON and preview PNG when no defects remain.
    """
    deleted = []
    if not serial:
        return deleted
    json_path = os.path.join(masks_dir, f"{serial}_defect.json")
    prev_name = f"{serial}_preview.png"
    prev_path = os.path.join(masks_dir, prev_name)

    if defect_id is None:
        mask_names = []
        if os.path.isfile(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    prof = json.load(f)
                for d in prof.get("defects", []):
                    mn = d.get("mask_png")
                    if mn:
                        mask_names.append(os.path.basename(mn))
            except Exception:
                pass
            os.remove(json_path)
            deleted.append(os.path.basename(json_path))

        for mn in set(mask_names):
            mp = os.path.join(masks_dir, mn)
            if os.path.isfile(mp):
                os.remove(mp)
                deleted.append(mn)

        if os.path.isfile(prev_path):
            os.remove(prev_path)
            deleted.append(prev_name)
        return deleted

    if not os.path.isfile(json_path):
        return deleted
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            prof = json.load(f)
    except Exception:
        return deleted

    defects = prof.get("defects", [])
    if not isinstance(defects, list):
        return deleted

    remaining = [d for d in defects if d.get("id") != defect_id]
    removed = [d for d in defects if d.get("id") == defect_id]
    if not removed:
        return deleted

    still_used = {os.path.basename(d["mask_png"]) for d in remaining if d.get("mask_png")}
    removed_masks = {os.path.basename(d["mask_png"]) for d in removed if d.get("mask_png")}
    for mn in removed_masks - still_used:
        mp = os.path.join(masks_dir, mn)
        if os.path.isfile(mp):
            os.remove(mp)
            deleted.append(mn)

    if not remaining:
        os.remove(json_path)
        deleted.append(os.path.basename(json_path))
        if os.path.isfile(prev_path):
            os.remove(prev_path)
            deleted.append(prev_name)
    else:
        prof["defects"] = remaining
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(prof, f, indent=2, ensure_ascii=False)
        deleted.append(f"{os.path.basename(json_path)}[{defect_id}]")

    return deleted


def delete_defect_profile(serial, masks_dir=DEFAULT_MASKS_DIR):
    """Delete saved defect JSON, referenced mask PNGs, and preview PNG for serial."""
    return delete_defect_by_id(serial, defect_id=None, masks_dir=masks_dir)


def compute_saved_fix_preview_points(
    path,
    serial,
    orig_w,
    orig_h,
    is_video=False,
    is_360=False,
    jpg_meta=None,
    masks_dir=DEFAULT_MASKS_DIR,
    is_raw_dual=False,
):
    """
    Pure-CPU projection of saved sensor_center_uv defect centers onto the opened preview image.
    Returns list of (px, py, defect_id) in original preview pixel coordinates.
    """
    if not serial or orig_w <= 0 or orig_h <= 0:
        return []
    json_path = os.path.join(masks_dir, f"{serial}_defect.json")
    if not os.path.isfile(json_path):
        return []
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            prof = json.load(f)
    except Exception:
        return []

    defects = prof.get("defects", [])
    if not defects:
        return []

    pts = []
    if not is_video and is_raw_dual:
        half_w = orig_w * 0.5
        half_h = float(orig_h)
        lcrp = (parse_crop_pair(jpg_meta.get("Lcrp")) if jpg_meta else None) or [0, 0]
        rcrp = (parse_crop_pair(jpg_meta.get("Rcrp")) if jpg_meta else None) or [0, 0]
        for d in defects:
            uv = d.get("sensor_center_uv")
            if not uv or len(uv) < 2:
                continue
            u_s, v_s = float(uv[0]), float(uv[1])
            if u_s == 0.0 and v_s == 0.0:
                continue
            cam_key = d.get("cam_key", "CAM_0")
            if cam_key == "CAM_0":
                px = u_s - rcrp[0]
                py = v_s - rcrp[1]
                if 0.0 <= px < half_w and 0.0 <= py < half_h:
                    pts.append((px, py, d.get("id", cam_key)))
            else:
                px = half_w + (u_s - lcrp[0])
                py = v_s - lcrp[1]
                if half_w <= px < orig_w and 0.0 <= py < half_h:
                    pts.append((px, py, d.get("id", cam_key)))
        return pts

    if not is_video:
        cali_txt = jpg_meta.get("Cali") if jpg_meta else None
        cam_set = parse_opencv_yaml_text(cali_txt) if cali_txt else None
        if not cam_set:
            return []
        for d in defects:
            uv = d.get("sensor_center_uv")
            if not uv or len(uv) < 2:
                continue
            u_s, v_s = float(uv[0]), float(uv[1])
            if u_s == 0.0 and v_s == 0.0:
                continue
            cam_key = d.get("cam_key", "CAM_0")
            if cam_key not in cam_set:
                continue
            damaged_eye = d.get("eye", "right")
            ray = _sensor_uv_to_rig_ray(u_s, v_s, cam_set[cam_key])
            lon = math.atan2(float(ray[0]), float(ray[2]))
            lat = math.asin(max(-1.0, min(1.0, float(-ray[1]))))
            if is_360:
                px = ((lon / (2.0 * math.pi) + 0.5) * orig_w - 0.5) % orig_w
                py = (0.5 - lat / math.pi) * orig_h - 0.5
            else:
                eye_w = orig_w * 0.5
                x_eye = (lon / math.pi + 0.5) * eye_w - 0.5
                px = (eye_w + x_eye) if damaged_eye == "right" else x_eye
                py = (0.5 - lat / math.pi) * orig_h - 0.5
            pts.append((px, py, d.get("id", cam_key)))
    else:
        try:
            atoms = _extract_vuze_atoms_local(path)
        except Exception:
            return []
        if not all(k in atoms for k in ("cali", "lcrp", "rcrp")):
            return []
        try:
            cam_set = parse_opencv_yaml_text(atoms["cali"].decode("utf-8", errors="ignore"))
            lcrp = [int(x) for x in atoms["lcrp"].decode().split()[:2]]
            rcrp = [int(x) for x in atoms["rcrp"].decode().split()[:2]]
            le, re_ = _resolve_eye_mapping_local(cam_set, lcrp, rcrp)
        except Exception:
            return []
        by_cam = {le["cam_key"]: le, re_["cam_key"]: re_}
        is_single = (orig_w == orig_h)
        sw = float(orig_w) if is_single else (orig_w * 0.5)
        for d in defects:
            uv = d.get("sensor_center_uv")
            if not uv or len(uv) < 2:
                continue
            u_s, v_s = float(uv[0]), float(uv[1])
            if u_s == 0.0 and v_s == 0.0:
                continue
            cam_key = d.get("cam_key", "CAM_0")
            entry = by_cam.get(cam_key)
            if entry is None:
                continue
            s_idx = int(entry["stream_idx"])
            if is_single and s_idx != 0:
                continue
            cx, cy = float(entry["crop"][0]), float(entry["crop"][1])
            px = (s_idx * sw) + (u_s - cx)
            py = v_s - cy
            pts.append((px, py, d.get("id", cam_key)))
    return pts


# ---------------------------------------------------------------------------
# Image & metadata I/O via ffmpeg / ffprobe / exiftool (no cv2/PIL required)
# ---------------------------------------------------------------------------

def probe_image_size(path):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height", "-of", "json", path,
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    s = data["streams"][0]
    return int(s["width"]), int(s["height"])


def read_rgb_image(path, w=None, h=None, seek_sec=None, stream_idx=None):
    if w is None or h is None:
        w, h = probe_image_size(path)
    cmd = ["ffmpeg", "-v", "error"]
    if seek_sec is not None:
        cmd += ["-ss", f"{seek_sec:.3f}"]
    cmd += ["-i", path]
    if stream_idx is not None:
        cmd += ["-map", f"0:v:{stream_idx}"]
    cmd += ["-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.check_output(cmd)
    expected = w * h * 3
    if len(raw) < expected:
        raise RuntimeError(f"Nem sikerult kiolvasni a kepkockat: {path} ({len(raw)} < {expected})")
    return np.frombuffer(raw[:expected], dtype=np.uint8).reshape(h, w, 3).copy()


def write_rgb_image(path, rgb_u8, jpeg_q=2):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w = rgb_u8.shape[:2]
    cmd = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-"]
    if os.path.splitext(path)[1].lower() in (".jpg", ".jpeg"):
        cmd += ["-q:v", str(jpeg_q)]
    cmd.append(path)
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.stdin.write(rgb_u8.tobytes())
    p.stdin.close()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg kepmentesi hiba (rc={rc}): {path}")


def read_gray_png(path, expected_w=None, expected_h=None):
    if expected_w is None or expected_h is None:
        w, h = probe_image_size(path)
    else:
        w, h = expected_w, expected_h
    raw = subprocess.check_output(
        ["ffmpeg", "-v", "error", "-i", path, "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    )
    arr = np.frombuffer(raw[:w * h], dtype=np.uint8).reshape(h, w).astype(np.float32) / 255.0
    return arr


def write_gray_png(path, gray_f01):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    h, w = gray_f01.shape[:2]
    u8 = np.clip(np.round(gray_f01 * 255.0), 0, 255).astype(np.uint8)
    p = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}", "-i", "-", path],
        stdin=subprocess.PIPE,
    )
    p.stdin.write(u8.tobytes())
    p.stdin.close()
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg maszkmentesi hiba (rc={rc}): {path}")


def find_exiftool():
    return shutil.which("exiftool") or shutil.which("exiftool.exe")


def read_jpg_metadata(jpg_path):
    exiftool = find_exiftool()
    if not exiftool:
        return {}
    cmd = [
        exiftool, "-j", "-n",
        "-XMP-app:Slno",
        "-XMP-app:Scfg",
        "-XMP-app:Pmod",
        "-XMP-app:Lcrp",
        "-XMP-app:Rcrp",
        "-XMP-exifEX:SerialNumber",
        "-XMP-exifEX:PhotographicSensitivity",
        "-ISO",
        "-XMP-app:Cali",
        "-XMP-GPano:PosePitchDegrees",
        "-XMP-GPano:PoseRollDegrees",
        "-XMP-GPano:FullPanoWidthPixels",
        "-XMP-GPano:CroppedAreaImageWidthPixels",
        "-ImageWidth", "-ImageHeight",
        jpg_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not res.stdout.strip():
        return {}
    try:
        items = json.loads(res.stdout)
        return items[0] if items else {}
    except json.JSONDecodeError:
        return {}


def read_jpg_metadata_batch(jpg_paths):
    """Read compact metadata for many JPGs in batched exiftool calls."""
    exiftool = find_exiftool()
    out = {}
    if not exiftool or not jpg_paths:
        return out
    chunk_sz = 50
    for i in range(0, len(jpg_paths), chunk_sz):
        chunk = list(jpg_paths[i:i + chunk_sz])
        cmd = [
            exiftool, "-j", "-n",
            "-XMP-app:Scfg",
            "-XMP-app:Slno",
            "-XMP-app:Pmod",
            "-XMP-app:Lcrp",
            "-XMP-app:Rcrp",
            "-XMP-exifEX:SerialNumber",
            "-XMP-GPano:FullPanoWidthPixels",
            "-XMP-GSpherical:Stitched",
            "-ImageWidth", "-ImageHeight",
        ] + chunk
        res = subprocess.run(cmd, capture_output=True, text=True)
        if not res.stdout.strip():
            continue
        try:
            items = json.loads(res.stdout)
        except json.JSONDecodeError:
            continue
        for item in items:
            sf = item.get("SourceFile")
            if sf:
                out[os.path.normcase(os.path.abspath(sf))] = item
    return out


def _normalize_vuze_cam_set(data):
    """Normalize Vuze XR calibration YAML across firmware V1/V2/V3 schemas."""
    if not isinstance(data, dict):
        raise ValueError("Invalid calibration YAML (expected mapping).")
    cam_set = data.get("CamModel_V2_Set")
    if not isinstance(cam_set, dict):
        cam_set = next(
            (v for v in data.values() if isinstance(v, dict) and "CAM_0" in v),
            None,
        )
    if not isinstance(cam_set, dict):
        raise ValueError(f"Missing CamModel_V2_Set / CAM_0 in calibration YAML (keys={list(data.keys())}).")

    warned_legacy = False
    for cfg in cam_set.values():
        if not isinstance(cfg, dict):
            continue
        for mk in ("K", "R", "t", "CamCenter"):
            val = cfg.get(mk)
            if isinstance(val, list):
                cfg[mk] = {"data": val}
        if "DistortionCoeffs_0" in cfg:
            for idx in range(1, 5):
                cfg.setdefault(f"DistortionCoeffs_{idx}", 0.0)
            cfg.setdefault("_fisheye_d6", 0.0)
            cfg.setdefault("_fisheye_d8", 0.0)
        else:
            raw_dc = cfg.get("DistortionCoeffs")
            if isinstance(raw_dc, dict):
                dc_vals = list(raw_dc.get("data") or [])
            elif isinstance(raw_dc, list):
                dc_vals = list(raw_dc)
            else:
                dc_vals = []
            dc = [float(dc_vals[i]) if i < len(dc_vals) else 0.0 for i in range(4)]
            # OpenCV fisheye: r_d = theta * (1 + d0*t^2 + d1*t^4 + d2*t^6 + d3*t^8)
            cfg["DistortionCoeffs_0"] = 1.0
            cfg["DistortionCoeffs_1"] = 0.0
            cfg["DistortionCoeffs_2"] = dc[0]
            cfg["DistortionCoeffs_3"] = 0.0
            cfg["DistortionCoeffs_4"] = dc[1]
            cfg["_fisheye_d6"] = dc[2]
            cfg["_fisheye_d8"] = dc[3]
            if not warned_legacy:
                ver = cfg.get("VERSION", "?")
                print(
                    f"INFO: Regebbi Vuze XR kalibracio (VERSION={ver}, nincs DistortionCoeffs_0) "
                    "-> OpenCV fisheye DistortionCoeffs fallback aktiv."
                )
                warned_legacy = True
    return cam_set


def parse_opencv_yaml_text(txt):
    txt = re.sub(r"^%YAML:.*$", "", txt, flags=re.MULTILINE)
    txt = txt.replace("!!opencv-matrix", "")
    return _normalize_vuze_cam_set(yaml.safe_load(txt))


# ---------------------------------------------------------------------------
# Tensor helpers & GPU 4-parameter planar disparity engine
# ---------------------------------------------------------------------------

def _gaussian_kernel_1d(sigma, device):
    sigma = max(float(sigma), 0.5)
    rad = max(int(round(3.0 * sigma)), 1)
    x = torch.arange(-rad, rad + 1, dtype=torch.float32, device=device)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return k, rad


def gaussian_blur(t, sigma):
    k, rad = _gaussian_kernel_1d(sigma, t.device)
    c = t.shape[1]
    kh = k.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    out = F.pad(t, (rad, rad, 0, 0), mode="replicate")
    out = F.conv2d(out, kh, groups=c)
    out = F.pad(out, (0, 0, rad, rad), mode="replicate")
    out = F.conv2d(out, kv, groups=c)
    return out


def gaussian_smooth_1d(arr, sigma):
    if len(arr) < 3 or sigma <= 0.0:
        return arr.copy()
    rad = max(int(round(3.0 * sigma)), 1)
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(arr, (rad, rad), mode="edge")
    return np.convolve(padded, k, mode="valid")


def to_luma(rgb):
    return 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]


def grad_mag(g):
    gp = F.pad(g, (1, 1, 1, 1), mode="replicate")
    gx = gp[:, :, 1:-1, 2:] - gp[:, :, 1:-1, :-2]
    gy = gp[:, :, 2:, 1:-1] - gp[:, :, :-2, 1:-1]
    return torch.sqrt(gx * gx + gy * gy + 1e-8)


def zncc_block_match(ref_g, src_g, x_off, y_off, dx_min, dx_max, dy_min, dy_max, win=15):
    """
    Search shift (dx, dy) so src[y_off + y + dy, x_off + x + dx] matches ref[y, x].
    Uses dy-row-batched zero-copy unfold over all valid dx shifts.
    Returns (dx_map, dy_map, best_corr) of shape [1, 1, Hr, Wr].
    """
    _, _, Hr, Wr = ref_g.shape
    _, _, Hs, Ws = src_g.shape
    win = max(3, int(win) | 1)
    pad = win // 2

    def bm(t):
        return F.avg_pool2d(F.pad(t, (pad, pad, pad, pad), mode="replicate"), win, stride=1)

    rm = bm(ref_g)
    r_std = torch.sqrt((bm(ref_g * ref_g) - rm * rm).clamp(min=1e-6))
    sm = bm(src_g)
    s_std = torch.sqrt((bm(src_g * src_g) - sm * sm).clamp(min=1e-6))

    best_corr = torch.full((1, 1, Hr, Wr), -2.0, device=ref_g.device)
    best_dx = torch.zeros_like(best_corr)
    best_dy = torch.zeros_like(best_corr)

    dy_vals = [dy for dy in range(dy_min, dy_max + 1) if 0 <= y_off + dy and y_off + dy + Hr <= Hs]
    dx_vals = [dx for dx in range(dx_min, dx_max + 1) if 0 <= x_off + dx and x_off + dx + Wr <= Ws]
    if not dy_vals or not dx_vals:
        return best_dx, best_dy, best_corr

    dx_lo, dx_hi = dx_vals[0], dx_vals[-1]
    sx0, sx1 = x_off + dx_lo, x_off + dx_hi + Wr
    dx_t = torch.arange(dx_lo, dx_hi + 1, device=ref_g.device, dtype=torch.float32)

    for dy in dy_vals:
        sy0 = y_off + dy
        sy1 = sy0 + Hr
        sc_b = src_g[:, :, sy0:sy1, sx0:sx1].unfold(3, Wr, 1).permute(3, 1, 2, 4, 0).squeeze(-1)
        scm_b = sm[:, :, sy0:sy1, sx0:sx1].unfold(3, Wr, 1).permute(3, 1, 2, 4, 0).squeeze(-1)
        scs_b = s_std[:, :, sy0:sy1, sx0:sx1].unfold(3, Wr, 1).permute(3, 1, 2, 4, 0).squeeze(-1)
        corr_b = (bm(ref_g * sc_b) - rm * scm_b) / (r_std * scs_b + 1e-6)
        row_c, row_ix = corr_b.max(dim=0, keepdim=True)
        better = row_c > best_corr
        best_corr = torch.where(better, row_c, best_corr)
        best_dx = torch.where(better, dx_t[row_ix], best_dx)
        best_dy = torch.where(better, float(dy), best_dy)

    return best_dx, best_dy, best_corr


def fit_planar_disparity_4p(
    roi_dmg_y,
    strip_hlth_y,
    x_off,
    y_off,
    defect_mask,
    damaged_eye="right",
    eye_size=3000,
    slope_reg=0.04,
):
    """
    Fit rigid 4-parameter planar disparity model in ROI pixel units:
        dx(xn, yn) = a + b * xn + c * yn,   dy(xn, yn) = d0
    Automatically adapts scale and search bounds for any eye_size (e.g. 720..3000)
    and supports both damaged_eye='right' (dx >= 0) and damaged_eye='left' (dx <= 0).
    Returns (a, b, c, d0, ring_corr_mean).
    """
    _, _, Hr, Wr = roi_dmg_y.shape
    scale_f = eye_size / 3000.0
    max_disp = max(12, int(round(136 * scale_f)))
    min_disp = max(4, int(round(12 * scale_f)))
    max_dy = max(4, int(round(24 * scale_f)))
    if damaged_eye == "right":
        dx_lo_px, dx_hi_px = -min_disp, max_disp
    else:
        dx_lo_px, dx_hi_px = -max_disp, min_disp

    # Choose adaptive coarse scale based on ROI size
    min_dim = min(Hr, Wr)
    if min_dim >= 320:
        c_scale = 4
    elif min_dim >= 160:
        c_scale = 2
    else:
        c_scale = 1

    if c_scale > 1:
        r_s = F.avg_pool2d(roi_dmg_y, c_scale, stride=c_scale)
        s_s = F.avg_pool2d(strip_hlth_y, c_scale, stride=c_scale)
        m_s = F.avg_pool2d(defect_mask, c_scale, stride=c_scale)
    else:
        r_s, s_s, m_s = roi_dmg_y, strip_hlth_y, defect_mask

    c_win = 15 if min(r_s.shape[2], r_s.shape[3]) >= 100 else (11 if min(r_s.shape[2], r_s.shape[3]) >= 50 else 7)
    c_pad = c_win // 2
    dx_s, dy_s, corr_s = zncc_block_match(
        r_s, s_s,
        x_off=int(round(x_off / c_scale)),
        y_off=int(round(y_off / c_scale)),
        dx_min=int(math.floor(dx_lo_px / c_scale)),
        dx_max=int(math.ceil(dx_hi_px / c_scale)),
        dy_min=int(math.floor(-max_dy / c_scale)),
        dy_max=int(math.ceil(max_dy / c_scale)),
        win=c_win,
    )
    rm_s = F.avg_pool2d(F.pad(r_s, (c_pad, c_pad, c_pad, c_pad), mode="replicate"), c_win, stride=1)
    r_std_s = torch.sqrt((F.avg_pool2d(F.pad(r_s * r_s, (c_pad, c_pad, c_pad, c_pad), mode="replicate"), c_win, stride=1) - rm_s * rm_s).clamp(min=1e-6))
    W_s = ((1.0 - m_s).clamp(0.0, 1.0) ** 3) * (((corr_s - 0.60) / 0.30).clamp(0.0, 1.0) ** 2) * (((r_std_s - 3.5) / 10.0).clamp(0.0, 1.0) ** 2)

    valid_s = W_s > 0.12
    if int(valid_s.sum().item()) > 8:
        dx0_px = float(torch.median(dx_s[valid_s]).item()) * c_scale
        dy0_px = float(torch.median(dy_s[valid_s]).item()) * c_scale
    else:
        dx0_px = float(torch.median(dx_s).item()) * c_scale
        dy0_px = float(torch.median(dy_s).item()) * c_scale

    # Fine pass at 1/2 scale (or full scale when ROI is small)
    f_scale = 2 if min_dim >= 200 else 1
    if f_scale > 1:
        r_h = F.avg_pool2d(roi_dmg_y, f_scale, stride=f_scale)
        s_h = F.avg_pool2d(strip_hlth_y, f_scale, stride=f_scale)
        m_h = F.avg_pool2d(defect_mask, f_scale, stride=f_scale)
    else:
        r_h, s_h, m_h = roi_dmg_y, strip_hlth_y, defect_mask

    Hh, Wh = r_h.shape[2], r_h.shape[3]
    Hs_h, Ws_h = s_h.shape[2], s_h.shape[3]
    dx_h0 = dx0_px / f_scale
    dy_h0 = dy0_px / f_scale

    dev = roi_dmg_y.device
    sr_x = 5 if f_scale == 2 else 4
    sr_y = 3
    Hp, Wp = Hh + 2 * sr_y, Wh + 2 * sr_x
    yy_p = torch.arange(Hp, device=dev, dtype=torch.float32) - float(sr_y)
    xx_p = torch.arange(Wp, device=dev, dtype=torch.float32) - float(sr_x)
    y_grid, x_grid = torch.meshgrid(yy_p, xx_p, indexing="ij")
    gx_p = 2.0 * (((x_off / f_scale) + dx_h0 + x_grid + 0.5) / Ws_h) - 1.0
    gy_p = 2.0 * (((y_off / f_scale) + dy_h0 + y_grid + 0.5) / Hs_h) - 1.0
    s_pad = F.grid_sample(
        s_h, torch.stack([gx_p, gy_p], dim=-1).unsqueeze(0),
        mode="bilinear", padding_mode="border", align_corners=False,
    )

    win_h = 15 if min(Hh, Wh) >= 120 else 9
    pad_h = win_h // 2

    def bm_h(t):
        return F.avg_pool2d(F.pad(t, (pad_h, pad_h, pad_h, pad_h), mode="replicate"), win_h, stride=1)

    rm_h = bm_h(r_h)
    r_std_h = torch.sqrt((bm_h(r_h * r_h) - rm_h * rm_h).clamp(min=1e-6))
    best_c_h = torch.full((1, 1, Hh, Wh), -2.0, device=dev)
    best_ddx = torch.zeros_like(best_c_h)
    best_ddy = torch.zeros_like(best_c_h)
    ddx_t = torch.arange(-sr_x, sr_x + 1, device=dev, dtype=torch.float32)

    for i_dy, ddy in enumerate(range(-sr_y, sr_y + 1)):
        sc_b = s_pad[:, :, i_dy:i_dy + Hh, :].unfold(3, Wh, 1).permute(3, 1, 2, 4, 0).squeeze(-1)
        scm_b = bm_h(sc_b)
        scs_b = torch.sqrt((bm_h(sc_b * sc_b) - scm_b * scm_b).clamp(min=1e-6))
        corr_b = (bm_h(r_h * sc_b) - rm_h * scm_b) / (r_std_h * scs_b + 1e-6)
        row_c, row_ix = corr_b.max(dim=0, keepdim=True)
        better = row_c > best_c_h
        best_c_h = torch.where(better, row_c, best_c_h)
        best_ddx = torch.where(better, ddx_t[row_ix], best_ddx)
        best_ddy = torch.where(better, float(ddy), best_ddy)

    if dev.type == "mps":
        dx_full_h = (dx_h0 + best_ddx)[0, 0].cpu().to(torch.float64) * f_scale
        dy_full_h = (dy_h0 + best_ddy)[0, 0].cpu().to(torch.float64) * f_scale
        corr_t = best_c_h[0, 0].cpu().to(torch.float64)
        std_t = r_std_h[0, 0].cpu().to(torch.float64)
        m_t = m_h[0, 0].cpu().to(torch.float64)
        fit_dev = torch.device("cpu")
    else:
        dx_full_h = (dx_h0 + best_ddx)[0, 0].to(torch.float64) * f_scale
        dy_full_h = (dy_h0 + best_ddy)[0, 0].to(torch.float64) * f_scale
        corr_t = best_c_h[0, 0].to(torch.float64)
        std_t = r_std_h[0, 0].to(torch.float64)
        m_t = m_h[0, 0].to(torch.float64)
        fit_dev = dev

    w_base = (
        ((1.0 - m_t.clamp(0.0, 1.0)) ** 3)
        * (((corr_t - 0.62) / 0.28).clamp(0.0, 1.0) ** 2)
        * (((std_t - 3.5) / 10.0).clamp(0.0, 1.0) ** 2)
        * (m_t < 0.12).to(torch.float64)
    )
    ring_mask = m_t < 0.10
    ring_corr = float(corr_t[ring_mask].mean().item()) if bool(ring_mask.any().item()) else 0.0

    sel = w_base > 0.02
    if int(sel.sum().item()) < 20:
        return dx0_px, 0.0, 0.0, dy0_px, ring_corr

    ys_n = (torch.arange(Hh, device=fit_dev, dtype=torch.float64) + 0.5) / Hh * 2.0 - 1.0
    xs_n = (torch.arange(Wh, device=fit_dev, dtype=torch.float64) + 0.5) / Wh * 2.0 - 1.0
    yng, xng = torch.meshgrid(ys_n, xs_n, indexing="ij")

    xv, yv = xng[sel], yng[sel]
    dxv, dyv, wv = dx_full_h[sel], dy_full_h[sel], w_base[sel]

    # 3-iteration Huber IRLS for constant dy = d0 (on GPU in float64)
    delta_y = max(0.75, 1.5 * scale_f)
    d0 = torch.median(dyv)
    for _ in range(3):
        res = (dyv - d0).abs()
        h_w = torch.where(res <= delta_y, torch.ones_like(res), delta_y / res.clamp(min=1e-6))
        ww = wv * h_w
        d0 = (ww * dyv).sum() / (ww.sum() + 1e-12)

    inl = (dyv - d0).abs() <= max(2.0, 4.0 * scale_f)
    if int(inl.sum().item()) >= 20:
        xv, yv, dxv, wv = xv[inl], yv[inl], dxv[inl], wv[inl]

    # 3-iteration Huber IRLS for dx(xn, yn) = a + b*xn + c*yn with ridge reg on slopes
    delta_x = max(1.0, 2.5 * scale_f)
    X = torch.stack([torch.ones_like(xv), xv, yv], dim=1)
    a = torch.median(dxv)
    b = torch.zeros((), device=fit_dev, dtype=torch.float64)
    c = torch.zeros((), device=fit_dev, dtype=torch.float64)
    for _ in range(3):
        res = (dxv - (a + b * xv + c * yv)).abs()
        h_w = torch.where(res <= delta_x, torch.ones_like(res), delta_x / res.clamp(min=1e-6))
        ww = wv * h_w
        w_sum = ww.sum()
        if float(w_sum.item()) < 1e-6:
            break
        XtW = (X * ww.unsqueeze(1)).T
        A = XtW @ X
        reg = slope_reg * w_sum
        A[1, 1] = A[1, 1] + reg
        A[2, 2] = A[2, 2] + reg
        try:
            sol = torch.linalg.solve(A, XtW @ dxv)
            a, b, c = sol[0], sol[1], sol[2]
        except RuntimeError:
            break

    b_lim = 30.0 * scale_f
    c_lim = 20.0 * scale_f
    b_val = max(-b_lim, min(b_lim, float(b.item())))
    c_val = max(-c_lim, min(c_lim, float(c.item())))
    return float(a.item()), b_val, c_val, float(d0.item()), ring_corr


def eval_planar_disparity(a, b, c, d0, Hr, Wr, device):
    ys_n = (torch.arange(Hr, device=device, dtype=torch.float32) + 0.5) / Hr * 2.0 - 1.0
    xs_n = (torch.arange(Wr, device=device, dtype=torch.float32) + 0.5) / Wr * 2.0 - 1.0
    yng, xng = torch.meshgrid(ys_n, xs_n, indexing="ij")
    dx_map = (a + b * xng + c * yng).unsqueeze(0).unsqueeze(0)
    dy_map = torch.full((1, 1, Hr, Wr), float(d0), device=device, dtype=torch.float32)
    return dx_map, dy_map


def warp_eye_to_roi(strip_hlth, x_off, y_off, dx_map, dy_map):
    _, _, Hr, Wr = dx_map.shape
    _, _, Hs, Ws = strip_hlth.shape
    yy, xx = torch.meshgrid(
        torch.arange(Hr, device=strip_hlth.device, dtype=torch.float32),
        torch.arange(Wr, device=strip_hlth.device, dtype=torch.float32),
        indexing="ij",
    )
    sx = x_off + xx + dx_map[0, 0]
    sy = y_off + yy + dy_map[0, 0]
    gx = 2.0 * ((sx + 0.5) / Ws) - 1.0
    gy = 2.0 * ((sy + 0.5) / Hs) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    gmode = "bilinear" if strip_hlth.device.type == "mps" else "bicubic"
    return F.grid_sample(strip_hlth, grid, mode=gmode, padding_mode="border", align_corners=False).clamp(0.0, 255.0)


# ---------------------------------------------------------------------------
# Fisheye <-> Equirectangular mask conversions (exact Newton-Raphson)
# ---------------------------------------------------------------------------

def _pose_rotation_matrix(pitch_deg, roll_deg):
    p = math.radians(float(pitch_deg or 0.0))
    r = math.radians(float(roll_deg or 0.0))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(p), -math.sin(p)], [0.0, math.sin(p), math.cos(p)]], dtype=np.float32)
    Rz = np.array([[math.cos(r), -math.sin(r), 0.0], [math.sin(r), math.cos(r), 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (Rz @ Rx).astype(np.float32)


def sensor_mask_from_equirect_roi(mask_eq_np, rx0, ry0, eye_size, cam_cfg, sensor_size, device, R_pose=None):
    """Invert exact forward distortion polynomial via 8-iter Newton-Raphson into full uncropped sensor space."""
    sw, sh = int(sensor_size[0]), int(sensor_size[1])
    K = np.array(cam_cfg["K"]["data"], dtype=np.float64).reshape(3, 3)
    R_cam = torch.tensor(np.array(cam_cfg["R"]["data"], dtype=np.float32).reshape(3, 3), device=device)
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    k0, k1, k2, k3, k4 = [float(cam_cfg[f"DistortionCoeffs_{i}"]) for i in range(5)]

    v_grid, u_grid = torch.meshgrid(
        torch.arange(sh, device=device, dtype=torch.float32),
        torch.arange(sw, device=device, dtype=torch.float32),
        indexing="ij",
    )
    dx = (u_grid - cx) / fx
    dy = (v_grid - cy) / fy
    r_d = torch.sqrt(dx * dx + dy * dy + 1e-12)

    th = r_d.clamp(0.0, 2.0)
    for _ in range(8):
        f_val = th * (k0 + th * (k1 + th * (k2 + th * (k3 + th * k4)))) - r_d
        f_der = k0 + th * (2.0 * k1 + th * (3.0 * k2 + th * (4.0 * k3 + th * 5.0 * k4)))
        th = (th - f_val / (f_der + 1e-8)).clamp(0.0, math.radians(115.0))

    f_res = (th * (k0 + th * (k1 + th * (k2 + th * (k3 + th * k4)))) - r_d).abs()
    valid_lens = (f_res < 0.02) & (th < math.radians(110.0))

    sin_th = torch.sin(th)
    d_lens = torch.stack([sin_th * (dx / r_d), sin_th * (dy / r_d), torch.cos(th)], dim=-1)
    d_eq = torch.matmul(d_lens, R_cam)  # lens -> rig
    if R_pose is not None:
        Rp = torch.tensor(R_pose, dtype=torch.float32, device=device)
        d_eq = torch.matmul(d_eq, Rp)  # rig -> posed equirect

    lon = torch.atan2(d_eq[..., 0], d_eq[..., 2])
    lat = torch.asin((-d_eq[..., 1]).clamp(-1.0, 1.0))
    x_eq = (lon / math.pi + 0.5) * eye_size - 0.5
    y_eq = (0.5 - lat / math.pi) * eye_size - 0.5

    mh, mw = mask_eq_np.shape
    gx = 2.0 * ((x_eq - rx0 + 0.5) / mw) - 1.0
    gy = 2.0 * ((y_eq - ry0 + 0.5) / mh) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    m_t = torch.from_numpy(mask_eq_np).unsqueeze(0).unsqueeze(0).to(device).float()
    sampled = F.grid_sample(m_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return sampled * valid_lens.float().unsqueeze(0).unsqueeze(0)


def crop_sensor_mask_for_video(sensor_mask_t, crop_xy, src_w, src_h):
    """Slice uncropped sensor mask (e.g. 3040x3040) to match video crop (e.g. 2880x2880)."""
    _, _, sh, sw = sensor_mask_t.shape
    cx, cy = int(crop_xy[0]), int(crop_xy[1])
    out = torch.zeros((1, 1, src_h, src_w), dtype=sensor_mask_t.dtype, device=sensor_mask_t.device)
    sx0, sy0 = max(0, cx), max(0, cy)
    sx1, sy1 = min(sw, cx + src_w), min(sh, cy + src_h)
    if sx1 > sx0 and sy1 > sy0:
        out[:, :, sy0 - cy:sy1 - cy, sx0 - cx:sx1 - cx] = sensor_mask_t[:, :, sy0:sy1, sx0:sx1]
    return out


def expand_360_sensor_mask(mask_t, expand_px=36.0):
    """Dilate + soften a 360 lens defect mask to cover outer optical scatter halos."""
    if mask_t is None or expand_px <= 0.0:
        return mask_t
    scale = min(mask_t.shape[2], mask_t.shape[3]) / 2880.0
    epx = float(expand_px) * scale
    m_ds = F.avg_pool2d(mask_t.float(), 4, stride=4)
    r_ds = max(1, int(round(epx / 4.0)))
    yy, xx = torch.meshgrid(
        torch.arange(-r_ds, r_ds + 1, device=mask_t.device, dtype=torch.float32),
        torch.arange(-r_ds, r_ds + 1, device=mask_t.device, dtype=torch.float32),
        indexing="ij",
    )
    disk = ((xx * xx + yy * yy) <= float(r_ds * r_ds) + 0.25).float().view(1, 1, 2 * r_ds + 1, 2 * r_ds + 1)
    dil = (F.conv2d((m_ds > 0.12).float(), disk, padding=r_ds) > 0.5).float()
    dil_soft = gaussian_blur(dil, max(1.5, r_ds * 1.25))
    up = F.interpolate(dil_soft, size=mask_t.shape[2:], mode="bilinear", align_corners=False)
    return torch.maximum(mask_t.float(), up).clamp(0.0, 1.0)


def project_sensor_mask_to_equirect(sensor_mask_t, eye_w, eye_h, cam_cfg, R_pose=None, device=None):
    """Project full uncropped sensor mask into equirectangular eye [eye_h, eye_w]."""
    if device is None:
        device = sensor_mask_t.device
    _, _, sh, sw = sensor_mask_t.shape
    u = (torch.arange(eye_w, device=device, dtype=torch.float32) + 0.5) / eye_w
    v = (torch.arange(eye_h, device=device, dtype=torch.float32) + 0.5) / eye_h
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    lon = (uu - 0.5) * math.pi
    lat = (0.5 - vv) * math.pi
    d_eq = torch.stack([torch.cos(lat) * torch.sin(lon), -torch.sin(lat), torch.cos(lat) * torch.cos(lon)], dim=-1)
    R_cam = np.array(cam_cfg["R"]["data"], dtype=np.float32).reshape(3, 3)
    R_tot = R_cam if R_pose is None else (R_cam @ R_pose)
    d = torch.matmul(d_eq, torch.tensor(R_tot.T, dtype=torch.float32, device=device))

    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    r_xy = torch.sqrt(x * x + y * y + 1e-12)
    th = torch.atan2(r_xy, z)
    k0, k1, k2, k3, k4 = [float(cam_cfg[f"DistortionCoeffs_{i}"]) for i in range(5)]
    r_d = th * (k0 + th * (k1 + th * (k2 + th * (k3 + th * k4))))
    sc = r_d / r_xy
    K = np.array(cam_cfg["K"]["data"], dtype=np.float64).reshape(3, 3)
    us = float(K[0, 0]) * x * sc + float(K[0, 2])
    vs = float(K[1, 1]) * y * sc + float(K[1, 2])
    gx = 2.0 * ((us + 0.5) / sw) - 1.0
    gy = 2.0 * ((vs + 0.5) / sh) - 1.0
    valid = (th <= math.radians(float(cam_cfg.get("Fov_deg", 108.0)))) & (us >= 0) & (us <= sw - 1) & (vs >= 0) & (vs <= sh - 1)
    oob = torch.tensor(-2.0, device=device)
    grid = torch.stack([torch.where(valid, gx, oob), torch.where(valid, gy, oob)], dim=-1).unsqueeze(0)
    return F.grid_sample(sensor_mask_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]


def project_sensor_mask_to_equirect_360(sensor_mask_t, out_w, out_h, cam_cfg, device=None):
    """Project full uncropped sensor mask into full 360 equirectangular [out_h, out_w] (un-leveled)."""
    if device is None:
        device = sensor_mask_t.device
    _, _, sh, sw = sensor_mask_t.shape
    u = (torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) / out_w
    v = (torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) / out_h
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    lon = (uu - 0.5) * (2.0 * math.pi)
    lat = (0.5 - vv) * math.pi
    d_eq = torch.stack([torch.cos(lat) * torch.sin(lon), -torch.sin(lat), torch.cos(lat) * torch.cos(lon)], dim=-1)
    R_cam = np.array(cam_cfg["R"]["data"], dtype=np.float32).reshape(3, 3)
    d = torch.matmul(d_eq, torch.tensor(R_cam.T, dtype=torch.float32, device=device))

    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    r_xy = torch.sqrt(x * x + y * y + 1e-12)
    th = torch.atan2(r_xy, z)
    k0, k1, k2, k3, k4 = [float(cam_cfg[f"DistortionCoeffs_{i}"]) for i in range(5)]
    r_d = th * (k0 + th * (k1 + th * (k2 + th * (k3 + th * k4))))
    sc = r_d / r_xy
    K = np.array(cam_cfg["K"]["data"], dtype=np.float64).reshape(3, 3)
    us = float(K[0, 0]) * x * sc + float(K[0, 2])
    vs = float(K[1, 1]) * y * sc + float(K[1, 2])
    gx = 2.0 * ((us + 0.5) / sw) - 1.0
    gy = 2.0 * ((vs + 0.5) / sh) - 1.0
    valid = (th <= math.radians(float(cam_cfg.get("Fov_deg", 108.0)))) & (us >= 0) & (us <= sw - 1) & (vs >= 0) & (vs <= sh - 1)
    oob = torch.tensor(-2.0, device=device)
    grid = torch.stack([torch.where(valid, gx, oob), torch.where(valid, gy, oob)], dim=-1).unsqueeze(0)
    return F.grid_sample(sensor_mask_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0, 0]


def detect_jpg_is_360(meta, img_w):
    """Detect whether a Vuze XR stitched JPG is 2D 360 mono (True) or 3D 180 SBS (False)."""
    scfg = str(meta.get("Scfg") or "").strip()
    if scfg == "360":
        return True
    if scfg == "180":
        return False
    full_w = meta.get("FullPanoWidthPixels")
    if full_w is not None:
        try:
            if abs(int(float(full_w)) - int(img_w)) <= 16:
                return True
        except (TypeError, ValueError):
            pass
    return False


def parse_crop_pair(val):
    """Parse Vuze XMP Lcrp/Rcrp crop string (e.g. '48 84 2880 2880') or sequence into [x0, y0]."""
    if val is None:
        return None
    if isinstance(val, (list, tuple)):
        parts = val
    else:
        s = str(val).strip()
        if not s:
            return None
        parts = s.split()
    if len(parts) < 2:
        return None
    try:
        return [int(float(parts[0])), int(float(parts[1]))]
    except (TypeError, ValueError):
        return None


def find_vuze_jp2_sibling(jpg_path):
    """Return full path to matching .JP2/.jp2 sibling file for a Vuze XR RAW photo, or None."""
    if not jpg_path:
        return None
    base, _ = os.path.splitext(jpg_path)
    for ext in (".JP2", ".jp2"):
        cand = base + ext
        if os.path.isfile(cand):
            return cand
    parent = os.path.dirname(jpg_path) or "."
    stem_low = os.path.basename(base).lower()
    try:
        for name in os.listdir(parent):
            n_stem, n_ext = os.path.splitext(name)
            if n_stem.lower() == stem_low and n_ext.lower() == ".jp2":
                cand = os.path.join(parent, name)
                if os.path.isfile(cand):
                    return cand
    except OSError:
        return None
    return None


def detect_jpg_is_raw_dual(meta, img_w=0, img_h=0):
    """Detect Vuze XR RAW dual-fisheye photo (Pmod=raw or square image with Lcrp+Rcrp)."""
    if not meta:
        return False
    pmod = str(meta.get("Pmod") or "").strip().lower()
    if pmod == "raw":
        return True
    lcrp = parse_crop_pair(meta.get("Lcrp"))
    rcrp = parse_crop_pair(meta.get("Rcrp"))
    if lcrp is not None and rcrp is not None:
        try:
            w = int(float(img_w or meta.get("ImageWidth") or 0))
            h = int(float(img_h or meta.get("ImageHeight") or 0))
        except (TypeError, ValueError):
            return False
        if w > 0 and h > 0 and abs(w - h) <= 16:
            return True
    return False


def compute_roi_from_mask(mask_2d, eye_w, eye_h, damaged_eye="right", eye_size_ref=3000):
    """Compute even-aligned compact ROI (damaged eye) and search strip (healthy eye)."""
    if isinstance(mask_2d, torch.Tensor):
        ys, xs = torch.nonzero(mask_2d > 0.02, as_tuple=True)
        if xs.numel() == 0:
            raise ValueError("A betoltott lencsemaszk ures (nincs >0.02 pixel).")
        bx0, bx1 = int(xs.min().item()), int(xs.max().item())
        by0, by1 = int(ys.min().item()), int(ys.max().item())
    else:
        ys, xs = np.nonzero(mask_2d > 0.02)
        if len(xs) == 0:
            raise ValueError("A betoltott lencsemaszk ures (nincs >0.02 pixel).")
        bx0, bx1 = int(xs.min()), int(xs.max())
        by0, by1 = int(ys.min()), int(ys.max())

    sf = eye_h / float(eye_size_ref)
    margin = max(24, int(round(100 * sf)))
    pad_disp = max(24, int(round(150 * sf)))
    pad_y = max(12, int(round(40 * sf)))

    def even_floor(v):
        return max(0, int(v) & ~1)

    def even_ceil(v, lim):
        return min(lim & ~1, (int(v) + 1) & ~1)

    rx0 = even_floor(bx0 - margin)
    rx1 = even_ceil(bx1 + margin, eye_w)
    ry0 = even_floor(by0 - margin)
    ry1 = even_ceil(by1 + margin, eye_h)

    if damaged_eye == "right":
        lx0 = even_floor(rx0 - max(8, int(round(20 * sf))))
        lx1 = even_ceil(rx1 + pad_disp, eye_w)
    else:
        lx0 = even_floor(rx0 - pad_disp)
        lx1 = even_ceil(rx1 + max(8, int(round(20 * sf))), eye_w)
    ly0 = even_floor(ry0 - pad_y)
    ly1 = even_ceil(ry1 + pad_y, eye_h)

    return (rx0, rx1, ry0, ry1), (lx0, lx1, ly0, ly1)


def _build_rect_grid(x0, x1, y0, y1, eye_size, cam_cfg, crop_xy, src_w, src_h, device):
    xs = (torch.arange(x0, x1, device=device, dtype=torch.float32) + 0.5) / eye_size
    ys = (torch.arange(y0, y1, device=device, dtype=torch.float32) + 0.5) / eye_size
    vv, uu = torch.meshgrid(ys, xs, indexing="ij")
    lon = (uu - 0.5) * math.pi
    lat = (0.5 - vv) * math.pi
    dirs = torch.stack([torch.cos(lat) * torch.sin(lon), -torch.sin(lat), torch.cos(lat) * torch.cos(lon)], dim=-1)
    R_cam = torch.tensor(np.array(cam_cfg["R"]["data"], dtype=np.float32).reshape(3, 3), device=device)
    K = np.array(cam_cfg["K"]["data"], dtype=np.float64).reshape(3, 3)
    d = torch.matmul(dirs, R_cam.T)
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    r_xy = torch.sqrt(x * x + y * y + 1e-12)
    th = torch.atan2(r_xy, z)
    k0, k1, k2, k3, k4 = [float(cam_cfg[f"DistortionCoeffs_{i}"]) for i in range(5)]
    r_d = th * (k0 + th * (k1 + th * (k2 + th * (k3 + th * k4))))
    sc = r_d / r_xy
    u = float(K[0, 0]) * x * sc + float(K[0, 2]) - crop_xy[0]
    v = float(K[1, 1]) * y * sc + float(K[1, 2]) - crop_xy[1]
    gx = 2.0 * ((u + 0.5) / src_w) - 1.0
    gy = 2.0 * ((v + 0.5) / src_h) - 1.0
    valid = (u >= 0) & (u <= src_w - 1) & (v >= 0) & (v <= src_h - 1)
    oob = torch.tensor(-2.0, device=device)
    return torch.stack([torch.where(valid, gx, oob), torch.where(valid, gy, oob)], dim=-1).unsqueeze(0)


def _rodrigues_rotate(d, rotvec):
    ang = torch.sqrt((rotvec * rotvec).sum(dim=-1, keepdim=True) + 1e-16)
    axis = rotvec / ang
    cos_a = torch.cos(ang)
    sin_a = torch.sin(ang)
    return d * cos_a + torch.cross(axis, d, dim=-1) * sin_a + axis * (axis * d).sum(dim=-1, keepdim=True) * (1.0 - cos_a)


def _project_single_eye_roi_grid(dirs_roi, cam_params, eye_idx, src_w, src_h, Rm_gpu, rs_gpu=None):
    R_cam = cam_params["R_cams"][eye_idx]
    d_rig = torch.matmul(dirs_roi, Rm_gpu.T)
    d_lens = torch.matmul(d_rig, R_cam.T)
    fx = cam_params["fx"][eye_idx, 0, 0]
    fy = cam_params["fy"][eye_idx, 0, 0]
    cx = cam_params["cx"][eye_idx, 0, 0]
    cy = cam_params["cy"][eye_idx, 0, 0]
    k0 = cam_params["k0"][eye_idx, 0, 0]
    k1 = cam_params["k1"][eye_idx, 0, 0]
    k2 = cam_params["k2"][eye_idx, 0, 0]
    k3 = cam_params["k3"][eye_idx, 0, 0]
    k4 = cam_params["k4"][eye_idx, 0, 0]
    max_th = cam_params["max_theta"][eye_idx, 0, 0]
    max_r = cam_params["max_r"][eye_idx, 0, 0]

    def proj(dl):
        x, y, z = dl[..., 0], dl[..., 1], dl[..., 2]
        r_xy = torch.sqrt(x * x + y * y + 1e-12)
        th = torch.atan2(r_xy, z)
        r_d = th * (k0 + th * (k1 + th * (k2 + th * (k3 + th * k4))))
        sc = r_d / r_xy
        dx_px = fx * x * sc
        dy_px = fy * y * sc
        return dx_px + cx, dy_px + cy, th, torch.sqrt(dx_px * dx_px + dy_px * dy_px)

    u, v, th, r_px = proj(d_lens)
    if rs_gpu is not None:
        n_rs = rs_gpu.shape[0]
        v_idx = (v / max(src_h - 1, 1)).clamp(0.0, 1.0) * (n_rs - 1)
        i0 = v_idx.long().clamp(0, n_rs - 2)
        frac = (v_idx - i0.float()).unsqueeze(-1)
        phi = rs_gpu[i0] * (1.0 - frac) + rs_gpu[i0 + 1] * frac
        d_rig_rs = _rodrigues_rotate(d_rig.unsqueeze(0), -phi.unsqueeze(0))[0]
        d_lens = torch.matmul(d_rig_rs, R_cam.T)
        u, v, th, r_px = proj(d_lens)

    gx = 2.0 * ((u + 0.5) / src_w) - 1.0
    gy = 2.0 * ((v + 0.5) / src_h) - 1.0
    valid = (th <= max_th) & (r_px <= max_r) & (u >= 0.0) & (u <= src_w - 1.0) & (v >= 0.0) & (v <= src_h - 1.0)
    oob = cam_params["oob_val"]
    return torch.stack([torch.where(valid, gx, oob), torch.where(valid, gy, oob)], dim=-1).unsqueeze(0)


# ---------------------------------------------------------------------------
# Video 2-pass integration API (called by vuze_cuda_render.py)
# ---------------------------------------------------------------------------

def prepare_video_repair(profile, cam_set, left_eye, right_eye, src_w, src_h, eye_size, device):
    base_dir = profile["_base_dir"]
    sensor_size = profile.get("sensor_size", [3040, 3040])
    states = []

    for d in profile["defects"]:
        mask_path = os.path.join(base_dir, d["mask_png"])
        if not os.path.isfile(mask_path):
            raise FileNotFoundError(f"Hianyzo lencsemaszk PNG: {mask_path}")
        sensor_np = read_gray_png(mask_path, int(sensor_size[0]), int(sensor_size[1]))
        sensor_t = torch.from_numpy(sensor_np).unsqueeze(0).unsqueeze(0).to(device).float()

        cam_key = d["cam_key"]
        if left_eye["cam_key"] == cam_key:
            dmg_idx, hlth_idx, damaged_eye, dmg_crop = 0, 1, "left", left_eye["crop"]
        elif right_eye["cam_key"] == cam_key:
            dmg_idx, hlth_idx, damaged_eye, dmg_crop = 1, 0, "right", right_eye["crop"]
        else:
            raise ValueError(f"Ismeretlen cam_key a profilban: {cam_key}")

        raw_mask = crop_sensor_mask_for_video(sensor_t, dmg_crop, src_w, src_h)
        mask_eq_init = project_sensor_mask_to_equirect(sensor_t, eye_size, eye_size, cam_set[cam_key], R_pose=None, device=device)
        roi_dmg, roi_hlth = compute_roi_from_mask(mask_eq_init, eye_size, eye_size, damaged_eye=damaged_eye)
        rx0, rx1, ry0, ry1 = roi_dmg
        lx0, lx1, ly0, ly1 = roi_hlth

        states.append({
            "id": d.get("id", cam_key),
            "cam_key": cam_key,
            "damaged_eye": damaged_eye,
            "dmg_idx": dmg_idx,
            "hlth_idx": hlth_idx,
            "raw_mask": raw_mask,
            "roi_dmg": roi_dmg,
            "roi_hlth": roi_hlth,
            "x_off": rx0 - lx0,
            "y_off": ry0 - ly0,
            "strength": float(d.get("strength", 1.15)),
            "slope_reg": float(d.get("slope_reg", 0.04)),
            "eye_size": eye_size,
            "p_sm": None,
            "dy_ema_illum": None,
            "duv_ema_illum": None,
        })
        print(
            f"  Lencsehiba '{d.get('id', cam_key)}' ({cam_key}, {damaged_eye} szem): "
            f"ROI=({rx0}:{rx1}, {ry0}:{ry1}) [{rx1-rx0}x{ry1-ry0}]"
        )
    return states


def track_video_4p_pass1(
    mp4_path,
    repair_states,
    left_eye,
    right_eye,
    dirs_y,
    cam_params,
    stab_mats,
    rs_rotvecs,
    src_w,
    src_h,
    nb_frames,
    use_cuda,
    device,
    stride=2,
):
    stride = max(1, int(stride))
    t0 = time.perf_counter()
    hw_dec = ["-hwaccel", "cuda"] if use_cuda else []
    dec_l = subprocess.Popen(
        ["ffmpeg", "-v", "error"] + hw_dec + [
            "-i", mp4_path, "-map", f"0:v:{left_eye['stream_idx']}",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        stdout=subprocess.PIPE,
    )
    dec_r = subprocess.Popen(
        ["ffmpeg", "-v", "error"] + hw_dec + [
            "-i", mp4_path, "-map", f"0:v:{right_eye['stream_idx']}",
            "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ],
        stdout=subprocess.PIPE,
    )

    frame_bytes = src_w * src_h
    samples = {i: [] for i in range(len(repair_states))}
    sample_indices = []
    roi_dirs = []
    for st in repair_states:
        rx0, rx1, ry0, ry1 = st["roi_dmg"]
        lx0, lx1, ly0, ly1 = st["roi_hlth"]
        roi_dirs.append((
            dirs_y[ry0:ry1, rx0:rx1].contiguous(),
            dirs_y[ly0:ly1, lx0:lx1].contiguous(),
        ))

    raw_cpu_slots = [torch.empty((2, frame_bytes), dtype=torch.uint8, pin_memory=use_cuda) for _ in range(2)]
    raw_cpu_nps = [s.numpy() for s in raw_cpu_slots]
    in_events = [None, None]
    q_in = queue.Queue(maxsize=4)
    stop_event = threading.Event()
    err_box = []
    total_box = [0]

    def _put_stop(item):
        while not stop_event.is_set():
            try:
                q_in.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _reader():
        r_idx = 0
        last_item = None
        last_pushed_idx = -1
        try:
            while not stop_event.is_set():
                bl = dec_l.stdout.read(frame_bytes)
                br = dec_r.stdout.read(frame_bytes)
                if len(bl) < frame_bytes or len(br) < frame_bytes:
                    break
                last_item = (r_idx, bl, br)
                if r_idx % stride == 0:
                    if not _put_stop(last_item):
                        return
                    last_pushed_idx = r_idx
                r_idx += 1
            total_box[0] = r_idx
            if last_item is not None and last_item[0] != last_pushed_idx:
                if not _put_stop(last_item):
                    return
            _put_stop(None)
        except Exception as e:
            err_box.append(f"Pass 1 olvaso szal hiba: {e}")
            stop_event.set()

    t_read = threading.Thread(target=_reader, daemon=True)
    t_read.start()
    normal_eof = False
    slot_seq = 0

    try:
        with torch.no_grad():
            while not stop_event.is_set():
                try:
                    item = q_in.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    normal_eof = True
                    break
                f_idx, bl, br = item
                in_slot = slot_seq & 1
                if use_cuda and in_events[in_slot] is not None:
                    in_events[in_slot].synchronize()
                raw_cpu_nps[in_slot][0] = np.frombuffer(bl, dtype=np.uint8)
                raw_cpu_nps[in_slot][1] = np.frombuffer(br, dtype=np.uint8)
                raw_gpu = raw_cpu_slots[in_slot].to(device, non_blocking=use_cuda)
                if use_cuda:
                    ev_in = torch.cuda.Event()
                    ev_in.record()
                    in_events[in_slot] = ev_in
                slot_seq += 1
                eyes_y = (
                    raw_gpu[0:1].view(1, 1, src_h, src_w).float(),
                    raw_gpu[1:2].view(1, 1, src_h, src_w).float(),
                )
                _track_one_frame_gpu(eyes_y, f_idx, src_w, src_h, repair_states, roi_dirs, cam_params, stab_mats, rs_rotvecs, device, samples)
                sample_indices.append(f_idx)
    finally:
        if not normal_eof or err_box:
            stop_event.set()
            for p in (dec_l, dec_r):
                if p.poll() is None:
                    p.terminate()
        t_read.join(timeout=10.0)
        rc_l = dec_l.wait()
        rc_r = dec_r.wait()

    if err_box:
        raise RuntimeError("; ".join(err_box))
    if rc_l != 0 or rc_r != 0:
        raise RuntimeError(f"Pass 1 FFmpeg hiba (dec_left={rc_l}, dec_right={rc_r})")
    total_frames = max(total_box[0], 1)
    idx_arr = np.array(sample_indices, dtype=np.float64)
    all_idx = np.arange(total_frames, dtype=np.float64)

    print(f"Pass 1 lencsekovetes kesz: {len(sample_indices)}/{total_frames} frame (stride={stride}, {time.perf_counter()-t0:.1f}s)")
    for i, st in enumerate(repair_states):
        raw = np.array(samples[i], dtype=np.float64)  # [M, 4]
        interp = np.column_stack([np.interp(all_idx, idx_arr, raw[:, k]) for k in range(4)])
        sm = np.column_stack([gaussian_smooth_1d(interp[:, k], sigma=12.0) for k in range(4)])
        st["p_sm"] = sm
        a_rms_r = float(np.sqrt(np.mean(np.diff(raw[:, 0]) ** 2))) if len(raw) > 1 else 0.0
        a_rms_s = float(np.sqrt(np.mean(np.diff(sm[:, 0]) ** 2))) if len(sm) > 1 else 0.0
        print(
            f"  {st['id']}: a={sm[:, 0].mean():+.2f} px (RMS {a_rms_r:.3f}->{a_rms_s:.4f}), "
            f"b={sm[:, 1].mean():+.2f}, c={sm[:, 2].mean():+.2f}, d0={sm[:, 3].mean():+.2f} px"
        )


def _track_one_frame_gpu(eyes_y, idx, src_w, src_h, repair_states, roi_dirs, cam_params, stab_mats, rs_rotvecs, device, samples):
    Rm_gpu = torch.from_numpy(stab_mats[min(idx, len(stab_mats) - 1)]).to(device)
    rs_gpu = torch.from_numpy(rs_rotvecs[min(idx, len(rs_rotvecs) - 1)]).to(device) if rs_rotvecs is not None else None

    for i, st in enumerate(repair_states):
        d_dmg, d_hlth = roi_dirs[i]
        g_d = _project_single_eye_roi_grid(d_dmg, cam_params, st["dmg_idx"], src_w, src_h, Rm_gpu, rs_gpu)
        g_h = _project_single_eye_roi_grid(d_hlth, cam_params, st["hlth_idx"], src_w, src_h, Rm_gpu, rs_gpu)
        roi_d = F.grid_sample(eyes_y[st["dmg_idx"]], g_d, mode="bilinear", padding_mode="zeros", align_corners=False)
        strip_h = F.grid_sample(eyes_y[st["hlth_idx"]], g_h, mode="bilinear", padding_mode="zeros", align_corners=False)
        mask_eq = F.grid_sample(st["raw_mask"], g_d, mode="bilinear", padding_mode="zeros", align_corners=False)
        a, b, c, d0, _ = fit_planar_disparity_4p(
            roi_d, strip_h, st["x_off"], st["y_off"], mask_eq,
            damaged_eye=st["damaged_eye"], eye_size=st["eye_size"], slope_reg=st["slope_reg"],
        )
        samples[i].append((a, b, c, d0))


def _track_one_frame(bl, br, idx, y_size, src_w, src_h, repair_states, dirs_y, cam_params, stab_mats, rs_rotvecs, device, samples):
    yl = torch.from_numpy(np.frombuffer(bl[:y_size], dtype=np.uint8).copy()).view(1, 1, src_h, src_w).to(device).float()
    yr = torch.from_numpy(np.frombuffer(br[:y_size], dtype=np.uint8).copy()).view(1, 1, src_h, src_w).to(device).float()
    roi_dirs = []
    for st in repair_states:
        rx0, rx1, ry0, ry1 = st["roi_dmg"]
        lx0, lx1, ly0, ly1 = st["roi_hlth"]
        roi_dirs.append((dirs_y[ry0:ry1, rx0:rx1], dirs_y[ly0:ly1, lx0:lx1]))
    _track_one_frame_gpu((yl, yr), idx, src_w, src_h, repair_states, roi_dirs, cam_params, stab_mats, rs_rotvecs, device, samples)


def apply_frame_repair_4p(ey, euv, g_y, idx, repair_states, strength_mult=1.0):
    """Apply smooth 4-param planar stereo defect repair in-place on GPU ey/euv tensors."""
    for st in repair_states:
        p_sm = st["p_sm"]
        a_s, b_s, c_s, d0_s = p_sm[min(idx, len(p_sm) - 1)]
        di, hi = st["dmg_idx"], st["hlth_idx"]
        rx0, rx1, ry0, ry1 = st["roi_dmg"]
        lx0, lx1, ly0, ly1 = st["roi_hlth"]
        Hr, Wr = ry1 - ry0, rx1 - rx0
        sf = st["eye_size"] / 2880.0
        sig_y = max(8.0, 45.0 * sf)
        sig_uv = max(4.0, 22.0 * sf)
        eff_str = st["strength"] * float(strength_mult)

        dx_map, dy_map = eval_planar_disparity(a_s, b_s, c_s, d0_s, Hr, Wr, ey.device)
        mask_eq = F.grid_sample(
            st["raw_mask"], g_y[di:di + 1, ry0:ry1, rx0:rx1, :],
            mode="bilinear", padding_mode="zeros", align_corners=False,
        )
        roi_d_y = ey[di:di + 1, :, ry0:ry1, rx0:rx1]
        strip_h_y = ey[hi:hi + 1, :, ly0:ly1, lx0:lx1]
        w_hlth_y = warp_eye_to_roi(strip_h_y, st["x_off"], st["y_off"], dx_map, dy_map)
        W_h = (mask_eq < 0.08).float()
        d_y_cur = (gaussian_blur((roi_d_y - w_hlth_y) * W_h, sig_y) / (gaussian_blur(W_h, sig_y) + 1e-4)).clamp(-35.0, 35.0)
        st["dy_ema_illum"] = d_y_cur if st["dy_ema_illum"] is None else (0.85 * st["dy_ema_illum"] + 0.15 * d_y_cur)
        alpha_y = (mask_eq * eff_str).clamp(0.0, 1.0)
        ey[di:di + 1, :, ry0:ry1, rx0:rx1] = roi_d_y * (1.0 - alpha_y) + (w_hlth_y + st["dy_ema_illum"]).clamp(0.0, 255.0) * alpha_y

        mask_uv = F.avg_pool2d(mask_eq, 2, stride=2)
        roi_d_uv = euv[di:di + 1, :, ry0 // 2:ry1 // 2, rx0 // 2:rx1 // 2]
        strip_h_uv = euv[hi:hi + 1, :, ly0 // 2:ly1 // 2, lx0 // 2:lx1 // 2]
        dx_uv = F.avg_pool2d(dx_map, 2, stride=2) * 0.5
        dy_uv = F.avg_pool2d(dy_map, 2, stride=2) * 0.5
        w_hlth_uv = warp_eye_to_roi(strip_h_uv, st["x_off"] // 2, st["y_off"] // 2, dx_uv, dy_uv)
        W_h_uv = (mask_uv < 0.08).float()
        d_uv_cur = (gaussian_blur((roi_d_uv - w_hlth_uv) * W_h_uv, sig_uv) / (gaussian_blur(W_h_uv, sig_uv) + 1e-4)).clamp(-20.0, 20.0)
        st["duv_ema_illum"] = d_uv_cur if st["duv_ema_illum"] is None else (0.85 * st["duv_ema_illum"] + 0.15 * d_uv_cur)
        alpha_uv = (mask_uv * eff_str).clamp(0.0, 1.0)
        euv[di:di + 1, :, ry0 // 2:ry1 // 2, rx0 // 2:rx1 // 2] = roi_d_uv * (1.0 - alpha_uv) + (w_hlth_uv + st["duv_ema_illum"]).clamp(0.0, 255.0) * alpha_uv


# ---------------------------------------------------------------------------
# 360 temporal defect repair (for rotating North-Lock videos)
# ---------------------------------------------------------------------------

def _equirect_xy_to_sensor_uv(x_eq, y_eq, eye_size, cam_cfg):
    """Exact algebraic inverse of _sensor_uv_to_rig_ray: equirect eye (x_eq, y_eq) -> uncropped sensor [u_s, v_s]."""
    lon = ((float(x_eq) + 0.5) / float(eye_size) - 0.5) * math.pi
    lat = (0.5 - (float(y_eq) + 0.5) / float(eye_size)) * math.pi
    d_rig = np.array([
        math.cos(lat) * math.sin(lon),
        -math.sin(lat),
        math.cos(lat) * math.cos(lon),
    ], dtype=np.float64)
    R_cam = np.array(cam_cfg["R"]["data"], dtype=np.float64).reshape(3, 3)
    d_lens = d_rig @ R_cam.T
    r_xy = math.hypot(float(d_lens[0]), float(d_lens[1]))
    th = math.atan2(r_xy, float(d_lens[2]))
    k0, k1, k2, k3, k4 = [float(cam_cfg[f"DistortionCoeffs_{i}"]) for i in range(5)]
    r_d = th * (k0 + th * (k1 + th * (k2 + th * (k3 + th * k4))))
    scale = (r_d / r_xy) if r_xy > 1e-12 else 0.0
    K = np.array(cam_cfg["K"]["data"], dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    u_s = cx + fx * float(d_lens[0]) * scale
    v_s = cy + fy * float(d_lens[1]) * scale
    return [round(float(u_s), 1), round(float(v_s), 1)]


def _sensor_uv_to_rig_ray(u_s, v_s, cam_cfg, R_cam_override=None):
    K = np.array(cam_cfg["K"]["data"], dtype=np.float64).reshape(3, 3)
    R_cam = np.array(R_cam_override, dtype=np.float64).reshape(3, 3) if R_cam_override is not None else np.array(cam_cfg["R"]["data"], dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    k0, k1, k2, k3, k4 = [float(cam_cfg[f"DistortionCoeffs_{i}"]) for i in range(5)]
    dx = (float(u_s) - cx) / fx
    dy = (float(v_s) - cy) / fy
    r_d = math.sqrt(dx * dx + dy * dy + 1e-12)
    th = min(max(r_d, 0.0), 2.0)
    for _ in range(8):
        f_val = th * (k0 + th * (k1 + th * (k2 + th * (k3 + th * k4)))) - r_d
        f_der = k0 + th * (2.0 * k1 + th * (3.0 * k2 + th * (4.0 * k3 + th * 5.0 * k4)))
        th = min(max(th - f_val / (f_der + 1e-8), 0.0), math.radians(115.0))
    sin_th = math.sin(th)
    d_lens = np.array([sin_th * (dx / r_d), sin_th * (dy / r_d), math.cos(th)], dtype=np.float64)
    d_rig = d_lens @ R_cam
    return d_rig / (np.linalg.norm(d_rig) + 1e-12)


def _tangent_basis_np(d_c):
    """Build orthonormal (e_u, e_v) tangent basis on unit sphere matching equirect (+lon right, -lat down)."""
    d_c = np.asarray(d_c, dtype=np.float64)
    d_c = d_c / (np.linalg.norm(d_c) + 1e-12)
    up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if abs(d_c[1]) < 0.98:
        e_u = np.cross(d_c, up)
    else:
        e_u = np.cross(d_c, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    e_u = e_u / (np.linalg.norm(e_u) + 1e-12)
    e_v = np.cross(d_c, e_u)
    e_v = e_v / (np.linalg.norm(e_v) + 1e-12)
    return e_u, e_v


def _build_tangent_rays(d_c, e_u, e_v, size_p, tan_max, device, scale_fov=1.0):
    """Build [size_p, size_p, 3] unit rays on local gnomonic tangent plane around d_c."""
    lin = ((torch.arange(size_p, device=device, dtype=torch.float32) + 0.5) / float(size_p) * 2.0 - 1.0) * float(scale_fov)
    vv, uu = torch.meshgrid(lin, lin, indexing="ij")
    dc_t = torch.tensor(d_c, device=device, dtype=torch.float32)
    eu_t = torch.tensor(e_u, device=device, dtype=torch.float32)
    ev_t = torch.tensor(e_v, device=device, dtype=torch.float32)
    rays = dc_t + (uu * float(tan_max)).unsqueeze(-1) * eu_t + (vv * float(tan_max)).unsqueeze(-1) * ev_t
    return rays / torch.linalg.norm(rays, dim=-1, keepdim=True).clamp(min=1e-9)


def _sample_donor_to_tangent(don_y_t, don_m_t, don, rays_3d, out_w, out_h):
    """Sample rolled donor equirect patch onto 3D tangent-plane rays."""
    lon = torch.atan2(rays_3d[..., 0], rays_3d[..., 2])
    lat = torch.asin((-rays_3d[..., 1]).clamp(-1.0, 1.0))
    x_eq = ((lon / (2.0 * math.pi) + 0.5) * float(out_w) + float(don["shift_x"])) % float(out_w)
    y_eq = (0.5 - lat / math.pi) * float(out_h)
    pw = float(don["rx1"] - don["rx0"])
    ph = float(don["ry1"] - don["ry0"])
    gx = 2.0 * ((x_eq - float(don["rx0"]) + 0.5) / pw) - 1.0
    gy = 2.0 * ((y_eq - float(don["ry0"]) + 0.5) / ph) - 1.0
    in_b = (gx.abs() <= 0.995) & (gy.abs() <= 0.995)
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    wy = F.grid_sample(don_y_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    wm = F.grid_sample(don_m_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    wm = torch.where(in_b.unsqueeze(0).unsqueeze(0), wm, torch.ones_like(wm))
    return wy, wm


def _make_tangent_match_ctx(device, p_trk=256, pad_t=64, tan_max=math.tan(math.radians(26.0))):
    """Precompute static GPU grids once for 100% vectorized Phase 1C tangent-plane matching."""
    p_src = p_trk + 2 * pad_t
    scale_fov = float(p_src) / float(p_trk)
    lin_src = ((torch.arange(p_src, device=device, dtype=torch.float32) + 0.5) / float(p_src) * 2.0 - 1.0) * (scale_fov * float(tan_max))
    vv_src, uu_src = torch.meshgrid(lin_src, lin_src, indexing="ij")

    dxs_165 = [float(dx) for _ in range(-5, 6) for dx in range(-7, 8)]
    dys_165 = [float(dy) for dy in range(-5, 6) for _ in range(-7, 8)]
    dx_grid_165 = torch.tensor(dxs_165, device=device, dtype=torch.float32)
    dy_grid_165 = torch.tensor(dys_165, device=device, dtype=torch.float32)

    h2 = p_trk // 2
    yy_128, xx_128 = torch.meshgrid(
        torch.arange(h2, device=device, dtype=torch.float32),
        torch.arange(h2, device=device, dtype=torch.float32),
        indexing="ij",
    )
    lin_n = (torch.arange(h2, device=device, dtype=torch.float32) + 0.5) / float(h2) * 2.0 - 1.0
    vng_128, ung_128 = torch.meshgrid(lin_n, lin_n, indexing="ij")

    ddxs = [float(dx) for _ in range(-4, 5, 2) for dx in range(-4, 5, 2)]
    ddys = [float(dy) for dy in range(-4, 5, 2) for _ in range(-4, 5, 2)]
    ddx_flat = torch.tensor(ddxs, device=device, dtype=torch.float32)
    ddy_flat = torch.tensor(ddys, device=device, dtype=torch.float32)

    lin_t = (torch.arange(p_trk, device=device, dtype=torch.float32) + 0.5) / float(p_trk) * 2.0 - 1.0
    vt_256, ut_256 = torch.meshgrid(lin_t, lin_t, indexing="ij")
    yy_256, xx_256 = torch.meshgrid(
        torch.arange(p_trk, device=device, dtype=torch.float32),
        torch.arange(p_trk, device=device, dtype=torch.float32),
        indexing="ij",
    )

    return {
        "p_trk": p_trk,
        "pad_t": pad_t,
        "p_src": p_src,
        "uu_src": uu_src.unsqueeze(-1),
        "vv_src": vv_src.unsqueeze(-1),
        "dx_grid_165": dx_grid_165,
        "dy_grid_165": dy_grid_165,
        "xx_128": xx_128.unsqueeze(0),
        "yy_128": yy_128.unsqueeze(0),
        "ung_128": ung_128,
        "vng_128": vng_128,
        "ddx_25": ddx_flat.view(25, 1, 1),
        "ddy_25": ddy_flat.view(25, 1, 1),
        "ddx_flat": ddx_flat,
        "ddy_flat": ddy_flat,
        "ut_256": ut_256,
        "vt_256": vt_256,
        "xx_256": xx_256,
        "yy_256": yy_256,
        "eye3": torch.eye(3, device=device, dtype=torch.float32),
    }


def _match_tangent_pair(
    y_tgt_t, m_tgt_t, don_y_t, don_m_t, don, d_c, e_u, e_v, out_w, out_h, device,
    p_trk=256, pad_t=64, tan_max=math.tan(math.radians(26.0)), ctx=None,
):
    """100% GPU-vectorized tangent-plane alignment and quality scoring (no Python shift loops, no NumPy IRLS)."""
    if ctx is None:
        ctx = _make_tangent_match_ctx(device, p_trk=p_trk, pad_t=pad_t, tan_max=tan_max)
    p_src = ctx["p_src"]

    # Fast tangent-plane ray construction on GPU
    dc_t = torch.tensor(d_c, device=device, dtype=torch.float32)
    eu_t = torch.tensor(e_u, device=device, dtype=torch.float32)
    ev_t = torch.tensor(e_v, device=device, dtype=torch.float32)
    rays_src = dc_t + ctx["uu_src"] * eu_t + ctx["vv_src"] * ev_t
    rays_src = rays_src / torch.linalg.norm(rays_src, dim=-1, keepdim=True).clamp(min=1e-9)
    src_y, src_m = _sample_donor_to_tangent(don_y_t, don_m_t, don, rays_src, out_w, out_h)

    # 1-shot GPU coarse ZNCC at 1/8 tangent resolution (32x32 vs 48x48, 165 shifts via strided unfold)
    r8 = F.avg_pool2d(y_tgt_t, 8, 8)
    s8 = F.avg_pool2d(src_y, 8, 8)
    m8 = F.avg_pool2d(m_tgt_t, 8, 8)
    k8 = r8.shape[2]
    off8 = pad_t // 8

    def bm8(t):
        return F.avg_pool2d(F.pad(t, (2, 2, 2, 2), mode="replicate"), 5, stride=1)

    rm8 = bm8(r8)
    rstd8 = torch.sqrt((bm8(r8 * r8) - rm8 * rm8).clamp(min=1e-6))
    sm8 = bm8(s8)
    sstd8 = torch.sqrt((bm8(s8 * s8) - sm8 * sm8).clamp(min=1e-6))

    s8_u = s8.unfold(2, k8, 1).unfold(3, k8, 1)[:, :, off8 - 5:off8 + 6, off8 - 7:off8 + 8, :, :].reshape(165, 1, k8, k8)
    sm_u = sm8.unfold(2, k8, 1).unfold(3, k8, 1)[:, :, off8 - 5:off8 + 6, off8 - 7:off8 + 8, :, :].reshape(165, 1, k8, k8)
    ss_u = sstd8.unfold(2, k8, 1).unfold(3, k8, 1)[:, :, off8 - 5:off8 + 6, off8 - 7:off8 + 8, :, :].reshape(165, 1, k8, k8)
    corr_165 = (bm8(r8 * s8_u) - rm8 * sm_u) / (rstd8 * ss_u + 1e-6)
    c8, best_idx8 = corr_165.max(dim=0, keepdim=True)
    dx8 = ctx["dx_grid_165"][best_idx8]
    dy8 = ctx["dy_grid_165"][best_idx8]

    good8 = (m8 < 0.10) & (c8 > 0.62)
    if int(good8.sum().item()) < 4:
        return 0.0, None, None
    dx0_px = float(torch.median(dx8[good8]).item()) * 8.0
    dy0_px = float(torch.median(dy8[good8]).item()) * 8.0

    # 1-shot GPU batched fine ZNCC at 1/2 tangent resolution (128x128 vs 192x192, 25 shifts)
    r2 = F.avg_pool2d(y_tgt_t, 2, 2)
    s2 = F.avg_pool2d(src_y, 2, 2)
    m2 = F.avg_pool2d(m_tgt_t, 2, 2)
    Hs, Ws = float(s2.shape[2]), float(s2.shape[3])

    def bm2(t):
        return F.avg_pool2d(F.pad(t, (4, 4, 4, 4), mode="replicate"), 9, stride=1)

    rm2 = bm2(r2)
    rstd2 = torch.sqrt((bm2(r2 * r2) - rm2 * rm2).clamp(min=1e-6))
    bx_25 = (pad_t + dx0_px) * 0.5 + ctx["xx_128"] + ctx["ddx_25"]
    by_25 = (pad_t + dy0_px) * 0.5 + ctx["yy_128"] + ctx["ddy_25"]
    gx_25 = 2.0 * ((bx_25 + 0.5) / Ws) - 1.0
    gy_25 = 2.0 * ((by_25 + 0.5) / Hs) - 1.0
    sc_25 = F.grid_sample(s2.expand(25, -1, -1, -1), torch.stack([gx_25, gy_25], dim=-1), mode="bilinear", padding_mode="border", align_corners=False)
    scm_25 = bm2(sc_25)
    scs_25 = torch.sqrt((bm2(sc_25 * sc_25) - scm_25 * scm_25).clamp(min=1e-6))
    corr_25 = (bm2(r2 * sc_25) - rm2 * scm_25) / (rstd2 * scs_25 + 1e-6)
    best_c, best_k = corr_25.max(dim=0, keepdim=True)
    dx_t = dx0_px + ctx["ddx_flat"][best_k[0, 0]] * 2.0
    dy_t = dy0_px + ctx["ddy_flat"][best_k[0, 0]] * 2.0

    # 100% GPU 3-DOF weighted Huber IRLS planar fit
    m_g = m2[0, 0]
    c_g = best_c[0, 0]
    s_g = rstd2[0, 0]
    w_t = (
        ((1.0 - m_g.clamp(0.0, 1.0)) ** 3)
        * (((c_g - 0.65) / 0.25).clamp(0.0, 1.0) ** 2)
        * (((s_g - 3.5) / 10.0).clamp(0.0, 1.0) ** 2)
        * (m_g < 0.10).float()
    )
    sel = w_t > 0.02
    if int(sel.sum().item()) < 24:
        return 0.0, None, None

    u_s = ctx["ung_128"][sel]
    v_s = ctx["vng_128"][sel]
    X = torch.stack([torch.ones_like(u_s), u_s, v_s], dim=1)
    wv = w_t[sel]
    eye3 = ctx["eye3"]

    def fit3_gpu(vals):
        p = torch.stack([torch.median(vals), vals.new_zeros(()), vals.new_zeros(())])
        for _ in range(3):
            res = (vals - X @ p).abs()
            hw = torch.where(res <= 2.0, torch.ones_like(res), 2.0 / res.clamp(min=1e-6))
            ww = wv * hw
            ws = ww.sum()
            XtW = (X * ww.unsqueeze(1)).T
            A = XtW @ X + 1e-4 * eye3
            A[1, 1] = A[1, 1] + 0.08 * ws
            A[2, 2] = A[2, 2] + 0.08 * ws
            rhs = XtW @ vals
            p = torch.linalg.solve(A, rhs)
        return p

    px_px = fit3_gpu(dx_t[sel])
    py_px = fit3_gpu(dy_t[sel])

    # Evaluate post-warp quality on target tangent patch (GPU)
    dx_m = px_px[0] + px_px[1] * ctx["ut_256"] + px_px[2] * ctx["vt_256"]
    dy_m = py_px[0] + py_px[1] * ctx["ut_256"] + py_px[2] * ctx["vt_256"]
    p_src_f = float(p_src)
    gx_w = 2.0 * ((pad_t + ctx["xx_256"] + dx_m + 0.5) / p_src_f) - 1.0
    gy_w = 2.0 * ((pad_t + ctx["yy_256"] + dy_m + 0.5) / p_src_f) - 1.0
    grid_w = torch.stack([gx_w, gy_w], dim=-1).unsqueeze(0)
    gmode = "bilinear" if src_y.device.type == "mps" else "bicubic"
    w_y = F.grid_sample(src_y, grid_w, mode=gmode, padding_mode="border", align_corners=False).clamp(0.0, 255.0)
    w_m = F.grid_sample(src_m, grid_w, mode="bilinear", padding_mode="border", align_corners=False)

    clean_don = (w_m < 0.08).float()
    W_h = (m_tgt_t < 0.08).float() * clean_don
    if float(W_h.sum().item()) < 80.0:
        return 0.0, None, None

    d_y = (gaussian_blur((y_tgt_t - w_y) * W_h, 20.0) / (gaussian_blur(W_h, 20.0) + 1e-4)).clamp(-35.0, 35.0)
    ring_b = W_h > 0.5
    a_r = y_tgt_t[ring_b]
    b_r = (w_y + d_y)[ring_b]
    std_a = float(a_r.std().item())
    std_b = float(b_r.std().item())
    if std_a < 1e-3 or std_b < 1e-3:
        post_corr = 0.0
    else:
        a_c = a_r - a_r.mean()
        b_c = b_r - b_r.mean()
        post_corr = float(((a_c * b_c).sum() / (torch.sqrt((a_c * a_c).sum() * (b_c * b_c).sum()).clamp(min=1e-6))).item())
    post_mae = float((a_r - b_r).abs().mean().item())
    q_corr = max(0.0, min(1.0, (post_corr - 0.76) / 0.14))
    scale_mae = max(20.0, 0.35 * std_a)
    q_mae = max(0.0, min(1.0, (scale_mae - post_mae) / (0.50 * scale_mae)))
    w_cur = q_corr * q_mae
    if w_cur <= 0.0:
        return 0.0, None, None
    inv_half = 2.0 / float(p_trk)
    px_norm = (px_px * inv_half).detach().cpu().numpy().astype(np.float64)
    py_norm = (py_px * inv_half).detach().cpu().numpy().astype(np.float64)
    if abs(float(px_norm[0])) > 0.20 or abs(float(py_norm[0])) > 0.20:
        return 0.0, None, None
    return float(w_cur), px_norm, py_norm


def _smoothstep01(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _donor_covers_frame(don, cx_i, cy_i, out_w, margin=320.0):
    x_r = (float(cx_i) + float(don["shift_x"])) % float(out_w)
    return (
        (float(don["rx0"]) + margin <= x_r <= float(don["rx1"]) - margin)
        and (float(don["ry0"]) + margin <= float(cy_i) <= float(don["ry1"]) - margin)
    )


def _tangent_warp_grid(dirs_band, d_c_t, e_u_t, e_v_t, px, py, tan_max, don, out_w, out_h):
    """Pure-GPU gnomonic tangent-plane warp grid with wide smoothstep edge feathering."""
    z_p = (dirs_band * d_c_t).sum(dim=-1)
    z_safe = z_p.clamp(min=0.1)
    u_n = (dirs_band * e_u_t).sum(dim=-1) / (z_safe * tan_max)
    v_n = (dirs_band * e_v_t).sum(dim=-1) / (z_safe * tan_max)
    u_don = u_n + (px[0] + px[1] * u_n + px[2] * v_n)
    v_don = v_n + (py[0] + py[1] * u_n + py[2] * v_n)
    r_don = d_c_t + (u_don * tan_max).unsqueeze(-1) * e_u_t + (v_don * tan_max).unsqueeze(-1) * e_v_t
    r_don = r_don / torch.linalg.norm(r_don, dim=-1, keepdim=True).clamp(min=1e-9)
    lon_d = torch.atan2(r_don[..., 0], r_don[..., 2])
    lat_d = torch.asin((-r_don[..., 1]).clamp(-1.0, 1.0))
    x_eq_d = ((lon_d / (2.0 * math.pi) + 0.5) * float(out_w) + float(don["shift_x"])) % float(out_w)
    y_eq_d = (0.5 - lat_d / math.pi) * float(out_h)
    pw = float(don["rx1"] - don["rx0"])
    ph = float(don["ry1"] - don["ry0"])
    gx_d = 2.0 * ((x_eq_d - float(don["rx0"]) + 0.5) / pw) - 1.0
    gy_d = 2.0 * ((y_eq_d - float(don["ry0"]) + 0.5) / ph) - 1.0
    valid_cone = (
        _smoothstep01((z_p - 0.35) / 0.15)
        * _smoothstep01((1.0 - u_n.abs()) / 0.22)
        * _smoothstep01((1.0 - v_n.abs()) / 0.22)
        * _smoothstep01((0.995 - gx_d.abs()) / 0.12)
        * _smoothstep01((0.995 - gy_d.abs()) / 0.12)
    )
    return torch.stack([gx_d, gy_d], dim=-1).unsqueeze(0), valid_cone.unsqueeze(0).unsqueeze(0)


def prepare_360_temporal_donors(
    mp4_path,
    defect_profile,
    cam_set,
    cam0,
    cam1,
    cam_params,
    raw_masks_360,
    dirs_uv,
    stab_mats,
    rs_rotvecs,
    inv_dist_360,
    src_w,
    src_h,
    out_w,
    out_h,
    fps,
    nb_frames,
    device,
    project_360_fn,
    blend_weights_fn,
    max_dt_sec=12.0,
    min_sep_deg=35.0,
    keyframe_step=10,
    track_stride=None,
):
    """2-pass 3D spherical tangent-plane temporal repair planner (single sequential NVDEC Pass 1)."""
    if defect_profile is None or nb_frames < 20 or len(stab_mats) < 2:
        return None

    t0 = time.perf_counter()
    cams_info = (cam0, cam1)
    max_dt_f = max(1, int(round(float(max_dt_sec) * fps)))
    short_dt_f = max(1, int(round(2.0 * fps)))
    reuse_short_f = max(1, int(round(0.35 * fps)))
    reuse_long_f = max(1, int(round(2.0 * fps)))
    cand_idx = np.arange(0, nb_frames, max(1, int(keyframe_step)))

    if track_stride is None:
        if nb_frames <= 300:
            track_stride = 1
        elif nb_frames <= 600:
            track_stride = 2
        elif nb_frames <= 2500:
            track_stride = 3
        else:
            track_stride = 4
    track_stride = max(1, int(track_stride))

    P_TRK = 256
    PAD_T = 64
    TAN_MAX = math.tan(math.radians(26.0))

    # --- Phase 1A: 3D trajectory & donor schedule (CPU, 0 ffmpeg calls) ---
    plans = []
    all_unique_donors = set()
    needed_track_frames = set()
    R_cams_cpu = cam_params["R_cams"].detach().cpu().numpy()

    for d in defect_profile.get("defects", []):
        ck = d.get("cam_key")
        if ck == cams_info[0]["cam_key"]:
            ci = 0
        elif ck == cams_info[1]["cam_key"]:
            ci = 1
        else:
            continue
        if raw_masks_360[ci] is None:
            continue
        uv_c = d.get("sensor_center_uv")
        if not uv_c or len(uv_c) < 2:
            continue

        d_def_rig = _sensor_uv_to_rig_ray(uv_c[0], uv_c[1], cam_set[ck], R_cam_override=R_cams_cpu[ci])
        d_world = np.empty((nb_frames, 3), dtype=np.float64)
        e_u_all = np.empty((nb_frames, 3), dtype=np.float64)
        e_v_all = np.empty((nb_frames, 3), dtype=np.float64)
        for i in range(nb_frames):
            dw = stab_mats[min(i, len(stab_mats) - 1)].T @ d_def_rig
            dw /= (np.linalg.norm(dw) + 1e-12)
            d_world[i] = dw
            e_u_all[i], e_v_all[i] = _tangent_basis_np(dw)

        lons = np.arctan2(d_world[:, 0], d_world[:, 2])
        lats = np.arcsin(np.clip(-d_world[:, 1], -1.0, 1.0))
        cx_all = ((lons / (2.0 * math.pi) + 0.5) * out_w) % out_w
        cy_all = (0.5 - lats / math.pi) * out_h

        d_cand = d_world[cand_idx]
        donor_pairs = np.full((nb_frames, 2), -1, dtype=np.int32)

        def _pick_dir_donor(i, mask_dir, prev_j):
            if not np.any(mask_dir):
                return -1
            sub_c = cand_idx[mask_dir]
            dots = np.clip(d_cand[mask_dir] @ d_world[i], -1.0, 1.0)
            angs = np.rad2deg(np.arccos(dots))
            sep_ok = angs >= float(min_sep_deg)
            if not np.any(sep_ok):
                return -1
            ok_idx = sub_c[sep_ok]
            dists = np.abs(ok_idx - i)
            best_pos = int(np.argmin(dists))
            best_j = int(ok_idx[best_pos])
            best_dt = int(dists[best_pos])
            if prev_j >= 0:
                prev_m = ok_idx == prev_j
                eff_tol = reuse_short_f if best_dt <= short_dt_f else reuse_long_f
                if np.any(prev_m) and abs(prev_j - i) <= best_dt + eff_tol:
                    return prev_j
            return best_j

        prev_past = -1
        prev_fut = -1
        for i in range(nb_frames):
            dt_signed = cand_idx - i
            past_mask = (dt_signed < 0) & ((-dt_signed) <= max_dt_f)
            fut_mask = (dt_signed > 0) & (dt_signed <= max_dt_f)
            jp = _pick_dir_donor(i, past_mask, prev_past)
            jf = _pick_dir_donor(i, fut_mask, prev_fut)
            prev_past = jp
            prev_fut = jf
            chosen = []
            if jp >= 0:
                chosen.append(jp)
            if jf >= 0 and jf != jp:
                chosen.append(jf)
            chosen.sort(key=lambda x: abs(x - i))
            for k_i, cj in enumerate(chosen[:2]):
                donor_pairs[i, k_i] = int(cj)

        has_any = (donor_pairs[:, 0] >= 0) | (donor_pairs[:, 1] >= 0)
        if not np.any(has_any):
            continue

        unique_donors = sorted(int(x) for x in set(donor_pairs[donor_pairs >= 0].tolist()))
        donor_bboxes = {}
        for j in unique_donors:
            tgt_i = np.nonzero((donor_pairs[:, 0] == j) | (donor_pairs[:, 1] == j))[0]
            ang_x = cx_all[tgt_i] * (2.0 * math.pi / out_w)
            cx_m = (math.atan2(float(np.sin(ang_x).mean()), float(np.cos(ang_x).mean())) % (2.0 * math.pi)) / (2.0 * math.pi) * out_w
            shift_x = (out_w // 2 - int(round(cx_m))) & ~1
            dx_wrap = (cx_all[tgt_i] - cx_m + 0.5 * out_w) % out_w - 0.5 * out_w
            max_dx_px = float(np.max(np.abs(dx_wrap))) if len(dx_wrap) else 0.0
            half_w = min(out_w // 2 - 2, max(720, int(math.ceil(max_dx_px)) + 640))
            rx0 = max(0, (out_w // 2 - half_w) & ~1)
            rx1 = min(out_w & ~1, (out_w // 2 + half_w) & ~1)
            ry0 = max(0, (int(np.floor(cy_all[tgt_i].min())) - 600) & ~1)
            ry1 = min(out_h & ~1, (int(np.ceil(cy_all[tgt_i].max())) + 600) & ~1)
            if rx1 - rx0 < 128 or ry1 - ry0 < 128:
                continue
            donor_bboxes[j] = (int(shift_x), int(rx0), int(rx1), int(ry0), int(ry1))
            all_unique_donors.add(j)

        if not donor_bboxes:
            continue

        track_frames = set(int(i) for i in range(0, nb_frames, track_stride) if has_any[i])
        if nb_frames - 1 > 0 and has_any[nb_frames - 1]:
            track_frames.add(nb_frames - 1)
        needed_track_frames.update(track_frames)
        plans.append({
            "id": d.get("id", ck),
            "cam_idx": ci,
            "strength": float(d.get("strength", 1.15)),
            "d_world": d_world,
            "e_u_all": e_u_all,
            "e_v_all": e_v_all,
            "cx_all": cx_all,
            "cy_all": cy_all,
            "lats": lats,
            "donor_pairs": donor_pairs,
            "donor_bboxes": donor_bboxes,
            "track_frames": sorted(track_frames),
            "donors": {},
            "target_patches": {},
        })

    if not plans:
        return None

    # --- Phase 1B: Single sequential NVDEC decode pass ---
    hw_dec = ["-hwaccel", "cuda"] if device.type == "cuda" else []
    ys = src_w * src_h
    frame_bytes = ys * 3 // 2
    dec0 = subprocess.Popen(
        ["ffmpeg", "-v", "error"] + hw_dec + [
            "-i", mp4_path, "-map", f"0:v:{cam0['stream_idx']}",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
        ],
        stdout=subprocess.PIPE,
    )
    dec1 = subprocess.Popen(
        ["ffmpeg", "-v", "error"] + hw_dec + [
            "-i", mp4_path, "-map", f"0:v:{cam1['stream_idx']}",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
        ],
        stdout=subprocess.PIPE,
    )

    try:
        with torch.no_grad(), ThreadPoolExecutor(max_workers=2) as pool:
            for fi in range(nb_frames):
                f0 = pool.submit(dec0.stdout.read, frame_bytes)
                f1 = pool.submit(dec1.stdout.read, frame_bytes)
                b0 = f0.result()
                b1 = f1.result()
                if len(b0) < frame_bytes or len(b1) < frame_bytes:
                    break

                need_don = fi in all_unique_donors
                need_trk = fi in needed_track_frames
                if not need_don and not need_trk:
                    continue

                y0_s = torch.from_numpy(np.frombuffer(b0[:ys], dtype=np.uint8).copy()).view(1, 1, src_h, src_w).to(device).float()
                y1_s = torch.from_numpy(np.frombuffer(b1[:ys], dtype=np.uint8).copy()).view(1, 1, src_h, src_w).to(device).float()
                Rm_gpu = torch.from_numpy(stab_mats[min(fi, len(stab_mats) - 1)]).to(device)
                rs_gpu = torch.from_numpy(rs_rotvecs[min(fi, len(rs_rotvecs) - 1)]).to(device) if rs_rotvecs is not None else None

                if need_don:
                    u0_s = torch.from_numpy(np.frombuffer(b0[ys:frame_bytes], dtype=np.uint8).copy()).view(1, 2, src_h // 2, src_w // 2).to(device).float() - 128.0
                    u1_s = torch.from_numpy(np.frombuffer(b1[ys:frame_bytes], dtype=np.uint8).copy()).view(1, 2, src_h // 2, src_w // 2).to(device).float() - 128.0
                    g_y_b, v_y_b, g_uv_b, th_uv_b, v_uv_b, vs_uv_b = project_360_fn(
                        dirs_uv, cam_params, src_w, src_h, Rm_gpu, rs_gpu, inv_dist=inv_dist_360
                    )
                    m0_uv = F.grid_sample(raw_masks_360[0], g_uv_b[0:1], mode="bilinear", padding_mode="zeros", align_corners=False) if raw_masks_360[0] is not None else None
                    m1_uv = F.grid_sample(raw_masks_360[1], g_uv_b[1:2], mode="bilinear", padding_mode="zeros", align_corners=False) if raw_masks_360[1] is not None else None
                    w0_uv, w1_uv, _ = blend_weights_fn(
                        th_uv_b[0:1], v_uv_b[0:1], vs_uv_b[0:1],
                        th_uv_b[1:2], v_uv_b[1:2], vs_uv_b[1:2],
                        feather_deg=5.0, mask0=m0_uv, mask1=m1_uv,
                    )
                    w0_y = F.interpolate(w0_uv, scale_factor=2, mode="bilinear", align_corners=False)
                    w1_y = F.interpolate(w1_uv, scale_factor=2, mode="bilinear", align_corners=False)

                    gmode = "bilinear" if y0_s.device.type == "mps" else "bicubic"
                    ey = F.grid_sample(torch.cat([y0_s, y1_s], dim=0), g_y_b, mode=gmode, padding_mode="zeros", align_corners=False)
                    euv = F.grid_sample(torch.cat([u0_s, u1_s], dim=0), g_uv_b, mode=gmode, padding_mode="zeros", align_corners=False).clamp(-128.0, 127.0) + 128.0
                    y0_e, y1_e = ey[0:1], ey[1:2]
                    uv0_e, uv1_e = euv[0:1], euv[1:2]

                    ov_uv = v_uv_b[0:1] & v_uv_b[1:2] & (m0_uv < 0.1 if m0_uv is not None else True) & (m1_uv < 0.1 if m1_uv is not None else True)
                    ov_f = ov_uv.float()
                    cnt = ov_f.sum()
                    if float(cnt.item()) > 0.5:
                        dy_c = (((F.avg_pool2d(y0_e, 2, 2) - F.avg_pool2d(y1_e, 2, 2)) * ov_f).sum() / cnt).clamp(-25.0, 25.0)
                        y0_e = y0_e - 0.5 * dy_c
                        y1_e = y1_e + 0.5 * dy_c
                        duv_c = (((uv0_e - uv1_e) * ov_f).sum(dim=(2, 3), keepdim=True) / cnt).clamp(-15.0, 15.0)
                        uv0_e = uv0_e - 0.5 * duv_c
                        uv1_e = uv1_e + 0.5 * duv_c

                    oy = (w0_y * y0_e + w1_y * y1_e).clamp(0.0, 255.0)
                    ouv = (w0_uv * uv0_e + w1_uv * uv1_e).clamp(0.0, 255.0)
                    m_don_uv = None
                    if m0_uv is not None:
                        m_don_uv = (m0_uv * w0_uv).clamp(0.0, 1.0)
                    if m1_uv is not None:
                        m1_w = (m1_uv * w1_uv).clamp(0.0, 1.0)
                        m_don_uv = m1_w if m_don_uv is None else torch.maximum(m_don_uv, m1_w)
                    m_don_y = F.interpolate(m_don_uv, scale_factor=2, mode="bilinear", align_corners=False) if m_don_uv is not None else torch.zeros_like(oy)

                    for pl in plans:
                        bb = pl["donor_bboxes"].get(fi)
                        if bb is None:
                            continue
                        sx, rx0, rx1, ry0, ry1 = bb
                        oy_r = torch.roll(oy[:, :, ry0:ry1, :], sx, dims=3)[:, :, :, rx0:rx1]
                        ouv_r = torch.roll(ouv[:, :, ry0 // 2:ry1 // 2, :], sx // 2, dims=3)[:, :, :, rx0 // 2:rx1 // 2]
                        m_r = torch.roll(m_don_y[:, :, ry0:ry1, :], sx, dims=3)[:, :, :, rx0:rx1]
                        pl["donors"][fi] = {
                            "y_u8": oy_r[0, 0].round().clamp(0, 255).to(torch.uint8).cpu().numpy(),
                            "uv_u8": ouv_r[0].round().clamp(0, 255).to(torch.uint8).cpu().numpy(),
                            "m_u8": (m_r[0, 0] * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy(),
                            "shift_x": sx, "rx0": rx0, "rx1": rx1, "ry0": ry0, "ry1": ry1,
                        }

                if need_trk:
                    for pl in plans:
                        row = pl["donor_pairs"][fi]
                        if (row[0] < 0 and row[1] < 0) or (fi % track_stride != 0 and fi != nb_frames - 1):
                            continue
                        rays_uv_t = _build_tangent_rays(pl["d_world"][fi], pl["e_u_all"][fi], pl["e_v_all"][fi], P_TRK // 2, TAN_MAX, device)
                        gy_t, _, guv_t, th_t, vuv_t, vs_t = project_360_fn(
                            rays_uv_t, cam_params, src_w, src_h, Rm_gpu, rs_gpu, inv_dist=inv_dist_360
                        )
                        m0_t = F.grid_sample(raw_masks_360[0], guv_t[0:1], mode="bilinear", padding_mode="zeros", align_corners=False) if raw_masks_360[0] is not None else None
                        m1_t = F.grid_sample(raw_masks_360[1], guv_t[1:2], mode="bilinear", padding_mode="zeros", align_corners=False) if raw_masks_360[1] is not None else None
                        w0_t, w1_t, _ = blend_weights_fn(
                            th_t[0:1], vuv_t[0:1], vs_t[0:1],
                            th_t[1:2], vuv_t[1:2], vs_t[1:2],
                            feather_deg=5.0, mask0=m0_t, mask1=m1_t,
                        )
                        w0_ty = F.interpolate(w0_t, scale_factor=2, mode="bilinear", align_corners=False)
                        w1_ty = F.interpolate(w1_t, scale_factor=2, mode="bilinear", align_corners=False)
                        ey_t = F.grid_sample(torch.cat([y0_s, y1_s], dim=0), gy_t, mode="bilinear", padding_mode="zeros", align_corners=False)
                        oy_t = (w0_ty * ey_t[0:1] + w1_ty * ey_t[1:2]).clamp(0.0, 255.0)
                        ci = pl["cam_idx"]
                        m_ci = (m0_t * w0_t) if ci == 0 else (m1_t * w1_t)
                        m_ci_y = F.interpolate(m_ci.clamp(0.0, 1.0), scale_factor=2, mode="bilinear", align_corners=False)
                        pl["target_patches"][fi] = (
                            oy_t[0, 0].round().clamp(0, 255).to(torch.uint8).cpu().numpy(),
                            (m_ci_y[0, 0] * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy(),
                        )
    finally:
        for p in (dec0, dec1):
            if p.poll() is None:
                p.terminate()
            try:
                p.stdout.close()
            except OSError:
                pass
            p.wait()

    t_dec = time.perf_counter() - t0

    # --- Phase 1C: 100% GPU-vectorized tangent-plane alignment & bidirectional smoothing ---
    match_ctx = _make_tangent_match_ctx(device, p_trk=P_TRK, pad_t=PAD_T, tan_max=TAN_MAX)
    states = []
    with torch.no_grad():
        for pl in plans:
            donors = pl["donors"]
            if not donors:
                continue
            gpu_don_tmp = {}
            tr_idx = []
            tr_w = []
            tr_j = []
            tr_px = []
            tr_py = []
            prev_j = -1

            def get_don_tmp(j):
                e = gpu_don_tmp.get(j)
                if e is None:
                    if len(gpu_don_tmp) >= 64:
                        gpu_don_tmp.pop(next(iter(gpu_don_tmp)), None)
                    dn = donors[j]
                    e = (
                        torch.from_numpy(dn["y_u8"]).unsqueeze(0).unsqueeze(0).to(device).float(),
                        torch.from_numpy(dn["m_u8"]).unsqueeze(0).unsqueeze(0).to(device).float() / 255.0,
                    )
                    gpu_don_tmp[j] = e
                return e

            for fi in pl["track_frames"]:
                tp = pl["target_patches"].get(fi)
                if tp is None:
                    continue
                row = pl["donor_pairs"][fi]
                cands = [int(x) for x in row if int(x) >= 0 and int(x) in donors]
                d_c = pl["d_world"][fi]
                e_u = pl["e_u_all"][fi]
                e_v = pl["e_v_all"][fi]
                prev_sticky = False
                if prev_j >= 0 and prev_j in donors and abs(prev_j - fi) <= max_dt_f:
                    ang_prev = math.degrees(math.acos(float(np.clip(pl["d_world"][prev_j] @ d_c, -1.0, 1.0))))
                    if ang_prev >= float(min_sep_deg) and _donor_covers_frame(donors[prev_j], pl["cx_all"][fi], pl["cy_all"][fi], out_w):
                        cands = [prev_j] + [x for x in cands if x != prev_j]
                        prev_sticky = True

                if not cands:
                    tr_idx.append(fi)
                    tr_w.append(0.0)
                    tr_j.append(-1)
                    tr_px.append(None)
                    tr_py.append(None)
                    prev_j = -1
                    continue

                yt_t = torch.from_numpy(tp[0]).unsqueeze(0).unsqueeze(0).to(device).float()
                mt_t = torch.from_numpy(tp[1]).unsqueeze(0).unsqueeze(0).to(device).float() / 255.0

                dy0, dm0 = get_don_tmp(cands[0])
                w0, px0, py0 = _match_tangent_pair(
                    yt_t, mt_t, dy0, dm0, donors[cands[0]], d_c, e_u, e_v, out_w, out_h, device,
                    p_trk=P_TRK, pad_t=PAD_T, tan_max=TAN_MAX, ctx=match_ctx,
                )
                best_j, best_w, best_px, best_py = cands[0], w0, px0, py0
                keep_thresh = 0.45 if prev_sticky else 0.60
                if best_w < keep_thresh and len(cands) > 1:
                    switch_bonus = 0.22 if (prev_sticky and best_w > 0.0) else 0.0
                    for alt_j in cands[1:]:
                        dy_a, dm_a = get_don_tmp(alt_j)
                        w_a, px_a, py_a = _match_tangent_pair(
                            yt_t, mt_t, dy_a, dm_a, donors[alt_j], d_c, e_u, e_v, out_w, out_h, device,
                            p_trk=P_TRK, pad_t=PAD_T, tan_max=TAN_MAX, ctx=match_ctx,
                        )
                        if w_a > best_w + switch_bonus:
                            best_j, best_w, best_px, best_py = alt_j, w_a, px_a, py_a
                            switch_bonus = 0.0

                tr_idx.append(fi)
                tr_w.append(best_w)
                if best_w > 0.0 and best_px is not None:
                    tr_j.append(best_j)
                    tr_px.append(best_px)
                    tr_py.append(best_py)
                    prev_j = best_j
                else:
                    tr_j.append(-1)
                    tr_px.append(None)
                    tr_py.append(None)
                    prev_j = -1

            # Free raw target patches immediately
            pl["target_patches"].clear()
            gpu_don_tmp.clear()

            if not tr_idx:
                continue

            tr_idx_np = np.array(tr_idx, dtype=np.float64)
            tr_w_np = np.array(tr_w, dtype=np.float64)
            all_i = np.arange(nb_frames, dtype=np.float64)
            w_raw = np.interp(all_i, tr_idx_np, tr_w_np)
            # Wider zero-phase bidirectional Gaussian smoothing + short/weak burst suppression
            w_smooth = gaussian_smooth_1d(w_raw, sigma=6.0)
            w_smooth[w_smooth < 0.03] = 0.0
            ri = 0
            while ri < nb_frames:
                if w_smooth[ri] < 0.03:
                    ri += 1
                    continue
                r_end = ri
                while r_end + 1 < nb_frames and w_smooth[r_end + 1] >= 0.03:
                    r_end += 1
                run_len = r_end - ri + 1
                run_max = float(np.max(w_smooth[ri:r_end + 1]))
                if run_len < 20 or run_max < 0.30:
                    w_smooth[ri:r_end + 1] = 0.0
                ri = r_end + 1

            # Group consecutive valid tracked frames sharing the same donor j into smoothed runs
            runs = []
            k = 0
            n_tr = len(tr_idx)
            while k < n_tr:
                jk = tr_j[k]
                if jk < 0:
                    k += 1
                    continue
                k_end = k
                while k_end + 1 < n_tr and tr_j[k_end + 1] == jk:
                    k_end += 1
                sub_fi = np.array(tr_idx[k:k_end + 1], dtype=np.float64)
                sub_px = np.array(tr_px[k:k_end + 1], dtype=np.float64)
                sub_py = np.array(tr_py[k:k_end + 1], dtype=np.float64)
                s_f = int(sub_fi[0])
                e_f = int(sub_fi[-1])
                f_lo = max(0, s_f - 12)
                f_hi = min(nb_frames - 1, e_f + 12)
                seg_i = np.arange(f_lo, f_hi + 1, dtype=np.float64)
                px_seg = np.column_stack([gaussian_smooth_1d(np.interp(seg_i, sub_fi, sub_px[:, c]), sigma=4.0) for c in range(3)])
                py_seg = np.column_stack([gaussian_smooth_1d(np.interp(seg_i, sub_fi, sub_py[:, c]), sigma=4.0) for c in range(3)])
                runs.append({
                    "j": int(jk), "start_f": s_f, "end_f": e_f,
                    "f_lo": f_lo, "f_hi": f_hi, "px": px_seg, "py": py_seg,
                })
                k = k_end + 1

            # Build per-frame donor entry lists with smooth 12-frame dual-donor crossfades
            frame_entries = [[] for _ in range(nb_frames)]
            for r in runs:
                for fi_abs in range(r["f_lo"], r["f_hi"] + 1):
                    idx_l = fi_abs - r["f_lo"]
                    if r["start_f"] <= fi_abs <= r["end_f"] or not frame_entries[fi_abs]:
                        px_t = (float(r["px"][idx_l, 0]), float(r["px"][idx_l, 1]), float(r["px"][idx_l, 2]))
                        py_t = (float(r["py"][idx_l, 0]), float(r["py"][idx_l, 1]), float(r["py"][idx_l, 2]))
                        frame_entries[fi_abs] = [(r["j"], px_t, py_t, 1.0)]

            cf = 6
            for r_i in range(len(runs) - 1):
                ra = runs[r_i]
                rb = runs[r_i + 1]
                if rb["start_f"] - ra["end_f"] <= track_stride + 2:
                    mid = (ra["end_f"] + rb["start_f"]) // 2
                    for f in range(max(ra["f_lo"], rb["f_lo"], mid - cf), min(ra["f_hi"], rb["f_hi"], mid + cf) + 1):
                        if w_smooth[f] < 0.03:
                            continue
                        t = (f - (mid - cf)) / float(2 * cf)
                        t = max(0.0, min(1.0, t))
                        s = t * t * (3.0 - 2.0 * t)
                        ia = f - ra["f_lo"]
                        ib = f - rb["f_lo"]
                        px_a = (float(ra["px"][ia, 0]), float(ra["px"][ia, 1]), float(ra["px"][ia, 2]))
                        py_a = (float(ra["py"][ia, 0]), float(ra["py"][ia, 1]), float(ra["py"][ia, 2]))
                        px_b = (float(rb["px"][ib, 0]), float(rb["px"][ib, 1]), float(rb["px"][ib, 2]))
                        py_b = (float(rb["py"][ib, 0]), float(rb["py"][ib, 1]), float(rb["py"][ib, 2]))
                        ents = []
                        if 1.0 - s > 0.01:
                            ents.append((ra["j"], px_a, py_a, 1.0 - s))
                        if s > 0.01:
                            ents.append((rb["j"], px_b, py_b, s))
                        if ents:
                            frame_entries[f] = ents

            frame_plan = [None] * nb_frames
            active_frames = 0
            for i in range(nb_frames):
                wi = float(w_smooth[i])
                ents = [e for e in frame_entries[i] if e[0] in donors]
                if wi < 0.03 or not ents:
                    continue
                cx_i = pl["cx_all"][i]
                cy_i = pl["cy_all"][i]
                lat_i = pl["lats"][i]
                shift_x_t = (out_w // 2 - int(round(cx_i))) & ~1
                half_x = min(out_w // 2 - 2, max(560, int(math.ceil(560.0 / max(math.cos(lat_i), 0.25))))) & ~1
                rx0_t = max(0, (out_w // 2 - half_x) & ~1)
                rx1_t = min(out_w & ~1, (out_w // 2 + half_x) & ~1)
                ry0_t = max(0, (int(math.floor(cy_i)) - 560) & ~1)
                ry1_t = min(out_h & ~1, (int(math.ceil(cy_i)) + 560) & ~1)
                if rx1_t - rx0_t < 64 or ry1_t - ry0_t < 64:
                    continue
                d_c_t = torch.tensor(pl["d_world"][i], device=device, dtype=torch.float32)
                e_u_t = torch.tensor(pl["e_u_all"][i], device=device, dtype=torch.float32)
                e_v_t = torch.tensor(pl["e_v_all"][i], device=device, dtype=torch.float32)
                frame_plan[i] = (
                    ents,
                    wi,
                    d_c_t, e_u_t, e_v_t,
                    int(shift_x_t), int(rx0_t), int(rx1_t), int(ry0_t), int(ry1_t),
                )
                active_frames += 1

            if active_frames > 0:
                states.append({
                    "id": pl["id"],
                    "cam_idx": pl["cam_idx"],
                    "strength": pl["strength"],
                    "donors": donors,
                    "frame_plan": frame_plan,
                    "tan_max": float(TAN_MAX),
                    "out_w": int(out_w),
                    "out_h": int(out_h),
                    "gpu_cache": {},
                })
                print(
                    f"360 temporalis Pass 1 ({pl['id']}): {active_frames}/{nb_frames} kepkocka (sima w>0.03), "
                    f"{len(donors)} donor (dekod={t_dec:.1f}s, ossz={time.perf_counter() - t0:.1f}s)"
                )

    return states if states else None


def _get_donor_gpu(st, j, don, device, need_uv=False):
    cache = st.setdefault("gpu_cache", {})
    entry = cache.get(j)
    if entry is None:
        if len(cache) >= 2:
            oldest_k = next(iter(cache))
            cache.pop(oldest_k, None)
        entry = {
            "y": torch.from_numpy(don["y_u8"]).unsqueeze(0).unsqueeze(0).to(device).float(),
            "m": torch.from_numpy(don["m_u8"]).unsqueeze(0).unsqueeze(0).to(device).float() / 255.0,
            "uv": None,
        }
        cache[j] = entry
    else:
        cache.pop(j)
        cache[j] = entry
    if need_uv and entry["uv"] is None:
        entry["uv"] = torch.from_numpy(don["uv_u8"]).unsqueeze(0).to(device).float()
    return entry


def _roi_soft_window(h, w, feather_px, device):
    wy_e = torch.minimum(
        torch.arange(h, device=device, dtype=torch.float32),
        torch.arange(h - 1, -1, -1, device=device, dtype=torch.float32),
    )
    wx_e = torch.minimum(
        torch.arange(w, device=device, dtype=torch.float32),
        torch.arange(w - 1, -1, -1, device=device, dtype=torch.float32),
    )
    wy_f = _smoothstep01(wy_e / float(feather_px))
    wx_f = _smoothstep01(wx_e / float(feather_px))
    return wy_f.view(1, 1, h, 1) * wx_f.view(1, 1, 1, w)


def apply_360_temporal_repair(out_y, out_uv, m_rems, idx, temporal_states, dirs_y, dirs_uv, repair_strength=1.0):
    """100% CPU-GPU sync-free 3D spherical tangent-plane temporal repair with soft edges & dual-donor crossfade."""
    if not temporal_states or repair_strength <= 0.0:
        return
    device = out_y.device
    y_dtype = out_y.dtype
    uv_dtype = out_uv.dtype

    for st in temporal_states:
        fp = st["frame_plan"]
        plan = fp[min(idx, len(fp) - 1)]
        m_rem = m_rems[st["cam_idx"]]
        if plan is None or m_rem is None:
            continue

        entries, w_smooth, d_c_t, e_u_t, e_v_t, sx, rx0, rx1, ry0, ry1 = plan
        eff_s = st["strength"] * float(repair_strength)
        tan_max = st["tan_max"]
        out_w, out_h = st["out_w"], st["out_h"]

        # --- Full-res Y patch (zero sync!) ---
        band_y = torch.roll(out_y[:, :, ry0:ry1, :], sx, dims=3)
        band_m = torch.roll(m_rem[:, :, ry0:ry1, :], sx, dims=3)
        dirs_band_y = torch.roll(dirs_y[ry0:ry1, :, :], sx, dims=1)[:, rx0:rx1, :]

        roi_d = band_y[:, :, :, rx0:rx1].float()
        m_roi = band_m[:, :, :, rx0:rx1].float()
        roi_win_y = _roi_soft_window(roi_d.shape[2], roi_d.shape[3], 64.0, device)

        num_y = None
        den_y = None
        for j, px, py, frac in entries:
            don = st["donors"][j]
            d_gpu = _get_donor_gpu(st, j, don, device, need_uv=True)
            grid_y, vc_y = _tangent_warp_grid(dirs_band_y, d_c_t, e_u_t, e_v_t, px, py, tan_max, don, out_w, out_h)
            wy_j = F.grid_sample(d_gpu["y"], grid_y, mode="bilinear", padding_mode="border", align_corners=False)
            wm_j = F.grid_sample(d_gpu["m"], grid_y, mode="bilinear", padding_mode="border", align_corners=False)
            c_j = _smoothstep01((0.30 - wm_j) / 0.26) * vc_y
            wc_j = float(frac) * c_j
            num_y = wc_j * wy_j if num_y is None else (num_y + wc_j * wy_j)
            den_y = wc_j if den_y is None else (den_y + wc_j)

        if len(entries) == 1:
            w_y = num_y / (den_y + 1e-4)
            clean_don = den_y.clamp(0.0, 1.0)
        else:
            w_y = num_y / (den_y + 1e-4)
            clean_don = den_y.clamp(0.0, 1.0)

        W_h = (m_roi < 0.08).float() * (clean_don > 0.5).float()
        d_y = (gaussian_blur((roi_d - w_y) * W_h, 45.0) / (gaussian_blur(W_h, 45.0) + 1e-4)).clamp(-35.0, 35.0)
        alpha_y = (m_roi * eff_s).clamp(0.0, 1.0) * w_smooth * clean_don * roi_win_y
        band_y[:, :, :, rx0:rx1] = (roi_d * (1.0 - alpha_y) + (w_y + d_y).clamp(0.0, 255.0) * alpha_y).to(y_dtype)
        out_y[:, :, ry0:ry1, :] = torch.roll(band_y, -sx, dims=3)

        # --- Half-res UV patch (zero sync!) ---
        ry0h, ry1h = ry0 // 2, ry1 // 2
        rx0h, rx1h = rx0 // 2, rx1 // 2
        sxh = sx // 2
        band_uv = torch.roll(out_uv[:, :, ry0h:ry1h, :], sxh, dims=3)
        dirs_band_uv = torch.roll(dirs_uv[ry0h:ry1h, :, :], sxh, dims=1)[:, rx0h:rx1h, :]

        roi_uv = band_uv[:, :, :, rx0h:rx1h].float()
        m_uv = F.avg_pool2d(m_roi, 2, 2)
        roi_win_uv = _roi_soft_window(roi_uv.shape[2], roi_uv.shape[3], 32.0, device)

        num_uv = None
        den_uv = None
        for j, px, py, frac in entries:
            don = st["donors"][j]
            d_gpu = _get_donor_gpu(st, j, don, device, need_uv=True)
            grid_uv, vc_uv = _tangent_warp_grid(dirs_band_uv, d_c_t, e_u_t, e_v_t, px, py, tan_max, don, out_w, out_h)
            wuv_j = F.grid_sample(d_gpu["uv"], grid_uv, mode="bilinear", padding_mode="border", align_corners=False)
            wm_j_uv = F.grid_sample(d_gpu["m"], grid_uv, mode="bilinear", padding_mode="border", align_corners=False)
            c_j_uv = _smoothstep01((0.30 - wm_j_uv) / 0.26) * vc_uv
            wc_j_uv = float(frac) * c_j_uv
            num_uv = wc_j_uv * wuv_j if num_uv is None else (num_uv + wc_j_uv * wuv_j)
            den_uv = wc_j_uv if den_uv is None else (den_uv + wc_j_uv)

        w_uv = num_uv / (den_uv + 1e-4)
        clean_uv = den_uv.clamp(0.0, 1.0)
        W_h_uv = (m_uv < 0.08).float() * (clean_uv > 0.5).float()
        d_uv = (gaussian_blur((roi_uv - w_uv) * W_h_uv, 22.0) / (gaussian_blur(W_h_uv, 22.0) + 1e-4)).clamp(-20.0, 20.0)
        alpha_uv = (m_uv * eff_s).clamp(0.0, 1.0) * w_smooth * clean_uv * roi_win_uv
        band_uv[:, :, :, rx0h:rx1h] = (roi_uv * (1.0 - alpha_uv) + (w_uv + d_uv).clamp(0.0, 255.0) * alpha_uv).to(uv_dtype)
        out_uv[:, :, ry0h:ry1h, :] = torch.roll(band_uv, -sxh, dims=3)


# ---------------------------------------------------------------------------
# Standalone CLI: interactive picker, calibrate, repair-jpg
# ---------------------------------------------------------------------------

def _pick_seed_interactive(preview_rgb):
    import tkinter as tk
    h, w = preview_rgb.shape[:2]
    scale = min(1.0, 1400.0 / w)
    dw, dh = int(round(w * scale)), int(round(h * scale))
    ppm_data = f"P6\n{dw} {dh}\n255\n".encode("ascii")
    p = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-",
         "-vf", f"scale={dw}:{dh}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    scaled_bytes, _ = p.communicate(preview_rgb.tobytes())
    picked = {}

    root = tk.Tk()
    root.title("Kattints a lencsefolt kozepere (ESC = megszakitas)")
    img_tk = tk.PhotoImage(data=ppm_data + scaled_bytes)
    canvas = tk.Canvas(root, width=dw, height=dh, cursor="crosshair")
    canvas.pack()
    canvas.create_image(0, 0, anchor="nw", image=img_tk)

    def on_click(ev):
        picked["x"] = int(round(ev.x / scale))
        picked["y"] = int(round(ev.y / scale))
        root.destroy()

    canvas.bind("<Button-1>", on_click)
    root.bind("<Escape>", lambda e: root.destroy())
    root.mainloop()
    if "x" not in picked:
        raise SystemExit("Megszakitva.")
    print(f"Kivalasztott kozeppont (teljes SBS): ({picked['x']}, {picked['y']})")
    return picked["x"], picked["y"]


def _extract_vuze_atoms_local(path):
    atoms = {}
    with open(path, "rb") as f:
        f.seek(0, 2)
        end = f.tell()

        def scan(start, stop):
            pos = start
            while pos + 8 <= stop:
                f.seek(pos)
                size, btype = struct.unpack(">I4s", f.read(8))
                hdr = 8
                if size == 1:
                    if pos + 16 > stop:
                        break
                    size = struct.unpack(">Q", f.read(8))[0]
                    hdr = 16
                elif size == 0:
                    size = stop - pos
                if size < hdr:
                    break
                box_end = min(pos + size, stop)
                name = btype.decode("ascii", errors="replace")
                if name in ("moov", "udta"):
                    scan(pos + hdr, box_end)
                elif name in ("cali", "lcrp", "rcrp", "slno", "modl"):
                    if box_end > pos + hdr:
                        f.seek(pos + hdr)
                        atoms[name] = f.read(box_end - (pos + hdr))
                pos = box_end

        scan(0, end)
    return atoms


def _get_cam_center_local(cfg):
    cc = cfg.get("CamCenter")
    if isinstance(cc, dict) and cc.get("data"):
        return np.array(cc["data"], dtype=np.float64).reshape(3)
    t_box = cfg.get("t") if isinstance(cfg.get("t"), dict) else cfg.get("T")
    r_box = cfg.get("R")
    if isinstance(t_box, dict) and t_box.get("data") and isinstance(r_box, dict) and r_box.get("data"):
        R = np.array(r_box["data"], dtype=np.float64).reshape(3, 3)
        t = np.array(t_box["data"], dtype=np.float64).reshape(3)
        return -(R.T @ t)
    return None


def _cam0_is_right_local(cam_set):
    c0 = _get_cam_center_local(cam_set["CAM_0"])
    c1 = _get_cam_center_local(cam_set["CAM_1"])
    if c0 is None or c1 is None or c0[0] == c1[0]:
        return True
    return float(c0[0]) > float(c1[0])


def _resolve_eye_mapping_local(cam_set, lcrp, rcrp):
    if _cam0_is_right_local(cam_set):
        return (
            {"stream_idx": 1, "cam_key": "CAM_1", "crop": lcrp},
            {"stream_idx": 0, "cam_key": "CAM_0", "crop": rcrp},
        )
    return (
        {"stream_idx": 0, "cam_key": "CAM_0", "crop": lcrp},
        {"stream_idx": 1, "cam_key": "CAM_1", "crop": rcrp},
    )


def _get_video_dur(path):
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration", "-show_entries", "format=duration", "-of", "json", path]
    data = json.loads(subprocess.check_output(cmd, text=True))
    s = data["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    num, den = map(int, s["r_frame_rate"].split("/"))
    fps = num / den
    nb = int(s["nb_frames"]) if str(s.get("nb_frames", "")).isdigit() else 0
    dur = nb / fps if nb > 0 else float(s.get("duration") or data.get("format", {}).get("duration") or 0.0)
    return w, h, fps, dur


def _auto_refine_jpg_mask_offset(roi_d_rgb, strip_h_rgb, x_off, y_off, mask_base, damaged_eye, eye_size):
    """
    Bounded auto-alignment of projected Vuze sensor mask to a stereo JPG
    (handles Vuze Studio/in-camera convergence shifts like -44 px in X).
    """
    with torch.no_grad():
        a, b, c, d0, ring_corr = fit_planar_disparity_4p(
            to_luma(roi_d_rgb), to_luma(strip_h_rgb), x_off, y_off, mask_base,
            damaged_eye=damaged_eye, eye_size=eye_size, slope_reg=0.04,
        )
        if ring_corr < 0.50:
            return 0.0, 0.0, False
        _, _, Hr, Wr = roi_d_rgb.shape
        dx_map, dy_map = eval_planar_disparity(a, b, c, d0, Hr, Wr, roi_d_rgb.device)
        wL = warp_eye_to_roi(strip_h_rgb, x_off, y_off, dx_map, dy_map)
        gD = gaussian_blur(grad_mag(to_luma(roi_d_rgb)), 6.0)
        gH = gaussian_blur(grad_mag(to_luma(wL)), 6.0)
        tex_w = ((gH - 5.0) / 14.0).clamp(0.0, 1.0)
        loss_s = (1.0 - gD / (gH + 2.0)).clamp(0.0, 1.0) * tex_w
        loss_s = gaussian_blur(loss_s, 10.0)
        # Cross-correlate downsampled mask_base with loss_s inside bounded shift window
        sc = 4
        m_s = F.avg_pool2d(mask_base, sc, stride=sc)
        l_s = F.avg_pool2d(loss_s, sc, stride=sc)
        m_n = m_s - m_s.mean()
        l_n = l_s - l_s.mean()
        sf = eye_size / 3000.0
        if damaged_eye == "right":
            sx_lo, sx_hi = int(round(-80 * sf / sc)), int(round(30 * sf / sc))
        else:
            sx_lo, sx_hi = int(round(-30 * sf / sc)), int(round(80 * sf / sc))
        sy_lo, sy_hi = int(round(-30 * sf / sc)), int(round(30 * sf / sc))

        best = (-1e9, 0, 0)
        vals = []
        _, _, hs, ws = m_n.shape
        for sy in range(sy_lo, sy_hi + 1):
            for sx in range(sx_lo, sx_hi + 1):
                y0_d, y1_d = max(0, sy), min(hs, hs + sy)
                x0_d, x1_d = max(0, sx), min(ws, ws + sx)
                y0_m, y1_m = max(0, -sy), min(hs, hs - sy)
                x0_m, x1_m = max(0, -sx), min(ws, ws - sx)
                if y1_d <= y0_d or x1_d <= x0_d:
                    continue
                score = float((l_n[:, :, y0_d:y1_d, x0_d:x1_d] * m_n[:, :, y0_m:y1_m, x0_m:x1_m]).mean().item())
                vals.append(score)
                if score > best[0]:
                    best = (score, sx * sc, sy * sc)

        if not vals:
            return 0.0, 0.0, False
        med_v = float(np.median(vals))
        std_v = float(np.std(vals)) + 1e-6
        snr = (best[0] - med_v) / std_v
        if snr < 1.2:
            return 0.0, 0.0, False
        return float(best[1]), float(best[2]), True


def _shift_mask_tensor(mask_t, sx, sy):
    _, _, H, W = mask_t.shape
    yy, xx = torch.meshgrid(
        torch.arange(H, device=mask_t.device, dtype=torch.float32),
        torch.arange(W, device=mask_t.device, dtype=torch.float32),
        indexing="ij",
    )
    gx = 2.0 * ((xx - sx + 0.5) / W) - 1.0
    gy = 2.0 * ((yy - sy + 0.5) / H) - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
    return F.grid_sample(mask_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def calibrate_defect_profile(inputs, seed_xy=None, samples=24, serial=None, strength=1.15, out_dir=None, ref_eye_size=None, append=False):
    """Calibrate lens defect mask and profile JSON from MP4 and/or 3D 180 SBS JPG files."""
    device = _select_device()
    if not inputs:
        raise ValueError("Nincs bemeneti fajl a kalibraciohoz.")

    mp4s = [p for p in inputs if p.lower().endswith((".mp4", ".mov"))]
    jpgs = [p for p in inputs if p.lower().endswith((".jpg", ".jpeg"))]

    # Load camera serial + calibration from first available MP4 or JPG
    cam_set = None
    sensor_size = [3040, 3040]
    eye_size = 3000

    if mp4s:
        atoms = _extract_vuze_atoms_local(mp4s[0])
        if not serial:
            serial = atoms.get("slno", b"").decode("ascii", errors="ignore").strip()
        cam_set = parse_opencv_yaml_text(atoms["cali"].decode("utf-8", errors="ignore"))
        sensor_size = [int(v) for v in cam_set["CAM_0"].get("StraightSrcImageSize", [3040, 3040])]
    elif jpgs:
        meta = read_jpg_metadata(jpgs[0])
        w_j, h_j = probe_image_size(jpgs[0])
        if detect_jpg_is_360(meta, w_j):
            raise ValueError("A foltkalibraciohoz 3D 180 SBS JPG vagy nyers MP4 szukseges (2D 360 JPG-n nincs masik szem).")
        if not serial:
            serial = str(meta.get("Slno") or meta.get("SerialNumber") or "GENERIC").strip()
        if meta.get("Cali"):
            cam_set = parse_opencv_yaml_text(meta["Cali"])
            sensor_size = [int(v) for v in cam_set["CAM_0"].get("StraightSrcImageSize", [3040, 3040])]
        eye_size = h_j

    if not serial:
        serial = "GENERIC"

    # Determine seed point (full SBS coordinates)
    if seed_xy is not None:
        seed_x, seed_y = int(round(seed_xy[0])), int(round(seed_xy[1]))
        if ref_eye_size is None:
            ref_eye_size = 3000 if (not jpgs or mp4s) else probe_image_size(jpgs[0])[1]
    else:
        first = inputs[0]
        if first.lower().endswith((".jpg", ".jpeg")):
            w0, h0 = probe_image_size(first)
            preview = read_rgb_image(first, w0, h0)
            ref_eye_size = h0
        else:
            w0, h0, _, _ = _get_video_dur(first)
            atoms0 = _extract_vuze_atoms_local(first)
            cs0 = parse_opencv_yaml_text(atoms0["cali"].decode("utf-8", errors="ignore"))
            l0 = [int(x) for x in atoms0["lcrp"].decode().split()[:2]]
            r0 = [int(x) for x in atoms0["rcrp"].decode().split()[:2]]
            le0, re0 = _resolve_eye_mapping_local(cs0, l0, r0)
            il = read_rgb_image(first, w0, h0, stream_idx=le0["stream_idx"])
            ir = read_rgb_image(first, w0, h0, stream_idx=re0["stream_idx"])
            gl = _build_rect_grid(0, 1500, 0, 1500, 1500, cs0[le0["cam_key"]], le0["crop"], w0, h0, device)
            gr = _build_rect_grid(0, 1500, 0, 1500, 1500, cs0[re0["cam_key"]], re0["crop"], w0, h0, device)
            tl = torch.from_numpy(il).permute(2, 0, 1).unsqueeze(0).to(device).float()
            tr = torch.from_numpy(ir).permute(2, 0, 1).unsqueeze(0).to(device).float()
            el = F.grid_sample(tl, gl, mode="bilinear", align_corners=False)[0].permute(1, 2, 0).byte().cpu().numpy()
            er = F.grid_sample(tr, gr, mode="bilinear", align_corners=False)[0].permute(1, 2, 0).byte().cpu().numpy()
            preview = np.concatenate([el, er], axis=1)
            ref_eye_size = 1500
        seed_x, seed_y = _pick_seed_interactive(preview)

    # Convert seed to eye coords
    if seed_x >= ref_eye_size:
        damaged_eye = "right"
        cx_eye = (seed_x - ref_eye_size) * (eye_size / ref_eye_size)
    else:
        damaged_eye = "left"
        cx_eye = seed_x * (eye_size / ref_eye_size)
    cy_eye = seed_y * (eye_size / ref_eye_size)

    # Resolve camera key from eye
    if cam_set is not None:
        cam0_is_right = _cam0_is_right_local(cam_set)
        if damaged_eye == "right":
            cam_key = "CAM_0" if cam0_is_right else "CAM_1"
        else:
            cam_key = "CAM_1" if cam0_is_right else "CAM_0"
    else:
        cam_key = "RIGHT" if damaged_eye == "right" else "LEFT"

    print(f"Kalibracio: serial={serial}, szem={damaged_eye} ({cam_key}), seed=({cx_eye:.1f}, {cy_eye:.1f}) @ {eye_size}p")

    # Compute calibration ROI around seed
    roi_rad = int(round(280 * eye_size / 3000.0))
    rx0 = max(0, int(round(cx_eye - roi_rad)) & ~1)
    rx1 = min(eye_size, max(rx0 + 560, int(round(cx_eye + roi_rad)) + 1) & ~1)
    ry0 = max(0, int(round(cy_eye - roi_rad)) & ~1)
    ry1 = min(eye_size, max(ry0 + 560, int(round(cy_eye + roi_rad)) + 1) & ~1)
    if damaged_eye == "right":
        lx0 = max(0, rx0 - 20)
        lx1 = min(eye_size, rx1 + 200)
    else:
        lx0 = max(0, rx0 - 200)
        lx1 = min(eye_size, rx1 + 20)
    ly0 = max(0, ry0 - 40)
    ly1 = min(eye_size, ry1 + 40)
    x_off, y_off = rx0 - lx0, ry0 - ly0
    Hr, Wr = ry1 - ry0, rx1 - rx0

    yy, xx = torch.meshgrid(
        torch.arange(ry0, ry1, device=device, dtype=torch.float32),
        torch.arange(rx0, rx1, device=device, dtype=torch.float32),
        indexing="ij",
    )
    dist0 = torch.sqrt((xx - cx_eye) ** 2 + (yy - cy_eye) ** 2)
    rough_mask = (1.0 - (dist0 / 160.0)).clamp(0.0, 1.0).view(1, 1, Hr, Wr)

    loss_num = torch.zeros((1, 1, Hr, Wr), device=device)
    loss_den = torch.zeros((1, 1, Hr, Wr), device=device)
    diff_num = torch.zeros((1, 1, Hr, Wr), device=device)
    diff_den = torch.zeros((1, 1, Hr, Wr), device=device)
    used = 0
    preview_roi = None

    def accumulate_pair(roi_d, strip_h, tag):
        nonlocal used, preview_roi, loss_num, loss_den, diff_num, diff_den
        with torch.no_grad():
            a, b, c, d0, ring_corr = fit_planar_disparity_4p(
                to_luma(roi_d), to_luma(strip_h), x_off, y_off, rough_mask,
                damaged_eye=damaged_eye, eye_size=eye_size, slope_reg=0.04,
            )
            if ring_corr < 0.55:
                return
            dx_map, dy_map = eval_planar_disparity(a, b, c, d0, Hr, Wr, device)
            w_h = warp_eye_to_roi(strip_h, x_off, y_off, dx_map, dy_map)
            ring_ok = (rough_mask < 0.05) & (dist0.view(1, 1, Hr, Wr) < 260.0)
            w_m = w_h.clone()
            for ch in range(3):
                mD = roi_d[:, ch:ch + 1][ring_ok].mean()
                sD = roi_d[:, ch:ch + 1][ring_ok].std()
                mH = w_h[:, ch:ch + 1][ring_ok].mean()
                sH = w_h[:, ch:ch + 1][ring_ok].std()
                w_m[:, ch:ch + 1] = (w_h[:, ch:ch + 1] - mH) * (sD / (sH + 1e-6)) + mD
            gD = gaussian_blur(grad_mag(to_luma(roi_d)), 6.0)
            gH = gaussian_blur(grad_mag(to_luma(w_m)), 6.0)
            tex_w = ((gH - 6.0) / 14.0).clamp(0.0, 1.0)
            loss_s = (1.0 - gD / (gH + 2.0)).clamp(0.0, 1.0)
            loss_num += loss_s * tex_w
            loss_den += tex_w
            rgb_d = torch.sqrt(((roi_d - w_m) ** 2).sum(dim=1, keepdim=True) + 1e-8)
            base_d = torch.quantile(rgb_d[ring_ok], 0.50)
            diff_num += ((rgb_d - base_d) / 35.0).clamp(0.0, 1.0)
            diff_den += 1.0
            if preview_roi is None:
                preview_roi = roi_d[0].permute(1, 2, 0).clamp(0, 255).byte().cpu().numpy()
            used += 1
            print(f"  {tag}: ring_corr={ring_corr:.3f}, a={a:+.1f}, d0={d0:+.1f} px")

    if mp4s:
        per_mp4 = max(1, int(samples) // len(mp4s))
        for mp4 in mp4s:
            atoms = _extract_vuze_atoms_local(mp4)
            cs = parse_opencv_yaml_text(atoms["cali"].decode("utf-8", errors="ignore"))
            lcrp = [int(x) for x in atoms["lcrp"].decode().split()[:2]]
            rcrp = [int(x) for x in atoms["rcrp"].decode().split()[:2]]
            le, re_ = _resolve_eye_mapping_local(cs, lcrp, rcrp)
            d_eye, h_eye = (re_, le) if damaged_eye == "right" else (le, re_)
            sw, sh, _, dur = _get_video_dur(mp4)
            gd = _build_rect_grid(rx0, rx1, ry0, ry1, eye_size, cs[d_eye["cam_key"]], d_eye["crop"], sw, sh, device)
            gh = _build_rect_grid(lx0, lx1, ly0, ly1, eye_size, cs[h_eye["cam_key"]], h_eye["crop"], sw, sh, device)
            for ts in np.linspace(dur * 0.05, dur * 0.95, per_mp4):
                id_ = read_rgb_image(mp4, sw, sh, seek_sec=ts, stream_idx=d_eye["stream_idx"])
                ih_ = read_rgb_image(mp4, sw, sh, seek_sec=ts, stream_idx=h_eye["stream_idx"])
                td = torch.from_numpy(id_).permute(2, 0, 1).unsqueeze(0).to(device).float()
                th_ = torch.from_numpy(ih_).permute(2, 0, 1).unsqueeze(0).to(device).float()
                accumulate_pair(
                    F.grid_sample(td, gd, mode="bilinear", padding_mode="border", align_corners=False),
                    F.grid_sample(th_, gh, mode="bilinear", padding_mode="border", align_corners=False),
                    f"{os.path.basename(mp4)} t={ts:5.2f}s",
                )
    else:
        for jp in jpgs:
            wj, hj = probe_image_size(jp)
            img = read_rgb_image(jp, wj, hj)
            eL, eR = img[:, :wj // 2], img[:, wj // 2:]
            eD, eH = (eR, eL) if damaged_eye == "right" else (eL, eR)
            td = torch.from_numpy(eD[ry0:ry1, rx0:rx1]).permute(2, 0, 1).unsqueeze(0).to(device).float()
            th_ = torch.from_numpy(eH[ly0:ly1, lx0:lx1]).permute(2, 0, 1).unsqueeze(0).to(device).float()
            accumulate_pair(td, th_, os.path.basename(jp))

    if used == 0:
        raise RuntimeError("Nem sikerult ervenyes mintat gyujteni a kalibraciohoz (tul alacsony korrelacio).")

    sharp_loss = loss_num / (loss_den + 1e-4)
    veil = diff_num / (diff_den + 1e-4)
    smooth_raw = gaussian_blur((0.72 * sharp_loss + 0.28 * veil).clamp(0.0, 1.0), 10.0)
    peak_w = ((smooth_raw - 0.30) / 0.40).clamp(0.0, 1.0)
    scale_f = eye_size / 3000.0
    seed_x_loc = float(cx_eye - rx0)
    seed_y_loc = float(cy_eye - ry0)
    seed_prior = torch.exp(-0.5 * (dist0 / (85.0 * scale_f)) ** 2).view(1, 1, Hr, Wr)
    w_peak = peak_w * seed_prior
    msum = float(w_peak.sum().item())
    if msum > 20.0:
        cy_det = float((w_peak[0, 0] * (yy - ry0)).sum().item() / msum)
        cx_det = float((w_peak[0, 0] * (xx - rx0)).sum().item() / msum)
        dx_det = cx_det - seed_x_loc
        dy_det = cy_det - seed_y_loc
        d_det = math.hypot(dx_det, dy_det)
        max_shift = 25.0 * scale_f
        if d_det > max_shift:
            s_cl = max_shift / (d_det + 1e-6)
            dx_det *= s_cl
            dy_det *= s_cl
        cx_loc = seed_x_loc + dx_det
        cy_loc = seed_y_loc + dy_det
    else:
        cx_loc = seed_x_loc
        cy_loc = seed_y_loc
    dist_c = torch.sqrt((xx - rx0 - cx_loc) ** 2 + (yy - ry0 - cy_loc) ** 2).view(1, 1, Hr, Wr)
    outer = dist_c > 235.0
    baseline = float(torch.quantile(smooth_raw[outer], 0.50).item()) if outer.any() else 0.15
    norm_mask = ((smooth_raw - baseline) / 0.34).clamp(0.0, 1.0)
    taper = ((255.0 - dist_c) / 55.0).clamp(0.0, 1.0)
    taper = taper * taper * (3.0 - 2.0 * taper)
    mask_2d = (gaussian_blur((norm_mask * taper).clamp(0.0, 1.0), 14.0) * taper * 1.15).clamp(0.0, 1.0)
    mask_np = mask_2d[0, 0].cpu().numpy()

    out_dir = out_dir or DEFAULT_MASKS_DIR
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"{serial}_defect.json")

    defects_list = []
    existing_prof = None
    if append and os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict) and isinstance(loaded.get("defects"), list):
                existing_prof = loaded
                defects_list = list(loaded["defects"])
        except Exception:
            existing_prof = None
            defects_list = []

    used_ids = {d.get("id") for d in defects_list}
    k = 0
    while f"spot_{k}" in used_ids:
        k += 1
    spot_id = f"spot_{k}"

    used_masks = {os.path.basename(d.get("mask_png", "")) for d in defects_list if d.get("mask_png")}
    base_mask_name = f"{serial}_{cam_key}.png"
    mask_name = base_mask_name if base_mask_name not in used_masks else f"{serial}_{cam_key}_{spot_id}.png"
    mask_path = os.path.join(out_dir, mask_name)

    if cam_set is not None:
        # Vuze XR stitched JPG pixels are un-leveled; always project with R_pose=None
        sensor_t = sensor_mask_from_equirect_roi(mask_np, rx0, ry0, eye_size, cam_set[cam_key], sensor_size, device, R_pose=None)
        sensor_np = sensor_t[0, 0].cpu().numpy()
        write_gray_png(mask_path, sensor_np)
        center_uv = _equirect_xy_to_sensor_uv(cx_eye, cy_eye, eye_size, cam_set[cam_key])
        prof_sensor_size = sensor_size
    else:
        full_eq = np.zeros((eye_size, eye_size), dtype=np.float32)
        full_eq[ry0:ry1, rx0:rx1] = mask_np
        write_gray_png(mask_path, full_eq)
        center_uv = [round(float(cx_eye), 1), round(float(cy_eye), 1)]
        prof_sensor_size = [eye_size, eye_size]

    new_defect = {
        "id": spot_id,
        "cam_key": cam_key,
        "eye": damaged_eye,
        "mask_png": mask_name,
        "sensor_center_uv": center_uv,
        "strength": float(strength),
        "slope_reg": 0.04,
        "calibrated_from": [os.path.basename(p) for p in inputs],
    }
    defects_list.append(new_defect)
    prof = dict(existing_prof) if existing_prof is not None else {}
    prof["serial"] = serial
    prof.setdefault("sensor_size", prof_sensor_size)
    prof["defects"] = defects_list
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=2, ensure_ascii=False)

    # Save visual preview PNG
    ov = preview_roi.astype(np.float32).copy()
    ov[..., 0] = np.clip(ov[..., 0] * (1.0 - 0.5 * mask_np) + 255.0 * 0.5 * mask_np, 0, 255)
    ov[..., 1] *= (1.0 - 0.4 * mask_np)
    ov[..., 2] *= (1.0 - 0.4 * mask_np)
    prev_path = os.path.join(out_dir, f"{serial}_preview.png")
    write_rgb_image(prev_path, np.concatenate([preview_roi, ov.astype(np.uint8)], axis=1))
    print(f"Kesz! Profil: {json_path} ({spot_id}, osszesen {len(defects_list)} hiba) | Maszk: {mask_path} | Elonezet: {prev_path}")
    print(f"  {used} minta atlagolva | sensor_center_uv={center_uv} | area>0.5={int((mask_np>0.5).sum())} px")
    return {
        "json_path": json_path,
        "mask_path": mask_path,
        "preview_path": prev_path,
        "serial": serial,
        "cam_key": cam_key,
        "damaged_eye": damaged_eye,
        "center_uv": center_uv,
        "used": used,
        "defect_id": spot_id,
        "total_defects": len(defects_list),
    }


def cmd_calibrate(args):
    inputs = []
    for pat in args.inputs:
        matched = sorted(glob.glob(pat))
        inputs.extend(matched if matched else [pat])
    if not inputs:
        raise SystemExit("Nincs bemeneti fajl.")
    seed_xy = None
    if args.seed:
        sx, sy = [int(float(v)) for v in args.seed.split(",")]
        seed_xy = (sx, sy)
    calibrate_defect_profile(
        inputs,
        seed_xy=seed_xy,
        samples=args.samples,
        serial=args.serial,
        strength=args.strength,
        out_dir=args.out_dir,
    )


def repair_180_jpg_rgb(rgb_u8, meta, prof, device, strength_mult=1.0, seed_override=None, R_pose=None, auto_refine_mask=True):
    """Apply 4-param planar stereo defect repair to a 3D 180 SBS equirectangular JPG (uint8 HxWx3)."""
    h, w = rgb_u8.shape[:2]
    eye_w, eye_h = w // 2, h
    out_img = rgb_u8.copy()
    cam_set = parse_opencv_yaml_text(meta["Cali"]) if meta.get("Cali") else None
    sensor_size = prof.get("sensor_size", [3040, 3040])
    base_dir = prof["_base_dir"]

    for d in prof["defects"]:
        mask_path = os.path.join(base_dir, d["mask_png"])
        sensor_np = read_gray_png(mask_path, int(sensor_size[0]), int(sensor_size[1]))
        sensor_t = torch.from_numpy(sensor_np).unsqueeze(0).unsqueeze(0).to(device).float()
        damaged_eye = d.get("eye", "right")
        if cam_set is not None and d["cam_key"] in cam_set:
            # Vuze XR stitched JPG pixels are un-leveled; PosePitch/PoseRoll are metadata only
            mask_full = project_sensor_mask_to_equirect(sensor_t, eye_w, eye_h, cam_set[d["cam_key"]], R_pose=R_pose, device=device)
        else:
            mask_full = F.interpolate(sensor_t, size=(eye_h, eye_w), mode="bilinear", align_corners=False)[0, 0]

        if seed_override is not None:
            sx_full, sy_full = seed_override
            t_cx = sx_full - eye_w if damaged_eye == "right" else sx_full
            ys_m, xs_m = torch.nonzero(mask_full > 0.3, as_tuple=True)
            cur_cx = float(xs_m.float().mean().item())
            cur_cy = float(ys_m.float().mean().item())
            mask_full = _shift_mask_tensor(mask_full.unsqueeze(0).unsqueeze(0), t_cx - cur_cx, sy_full - cur_cy)[0, 0]

        roi_d, roi_h = compute_roi_from_mask(mask_full, eye_w, eye_h, damaged_eye=damaged_eye)
        rx0, rx1, ry0, ry1 = roi_d
        lx0, lx1, ly0, ly1 = roi_h
        x_off, y_off = rx0 - lx0, ry0 - ly0
        x_base_d = eye_w if damaged_eye == "right" else 0
        x_base_h = 0 if damaged_eye == "right" else eye_w

        roi_d_t = torch.from_numpy(out_img[ry0:ry1, x_base_d + rx0:x_base_d + rx1]).permute(2, 0, 1).unsqueeze(0).to(device).float()
        strip_h_t = torch.from_numpy(rgb_u8[ly0:ly1, x_base_h + lx0:x_base_h + lx1]).permute(2, 0, 1).unsqueeze(0).to(device).float()
        mask_t = mask_full[ry0:ry1, rx0:rx1].unsqueeze(0).unsqueeze(0)

        if auto_refine_mask and seed_override is None and cam_set is not None:
            sx, sy, ok = _auto_refine_jpg_mask_offset(roi_d_t, strip_h_t, x_off, y_off, mask_t, damaged_eye, eye_h)
            if ok:
                mask_t = _shift_mask_tensor(mask_t, sx, sy)
                print(f"  Auto igazitas ({d.get('id', d['cam_key'])}): shift=({sx:+.0f}, {sy:+.0f}) px")

        with torch.no_grad():
            a, b, c, d0, ring_corr = fit_planar_disparity_4p(
                to_luma(roi_d_t), to_luma(strip_h_t), x_off, y_off, mask_t,
                damaged_eye=damaged_eye, eye_size=eye_h, slope_reg=0.02,
            )
            dx_map, dy_map = eval_planar_disparity(a, b, c, d0, ry1 - ry0, rx1 - rx0, device)
            wL = warp_eye_to_roi(strip_h_t, x_off, y_off, dx_map, dy_map)
            W_h = (mask_t < 0.08).float()
            sig = max(8.0, 40.0 * (eye_h / 3000.0))
            delta = (gaussian_blur((roi_d_t - wL) * W_h, sig) / (gaussian_blur(W_h, sig) + 1e-4)).clamp(-35.0, 35.0)
            alpha = (mask_t * float(d.get("strength", 1.15)) * float(strength_mult)).clamp(0.0, 1.0)
            rep = (roi_d_t * (1.0 - alpha) + (wL + delta).clamp(0.0, 255.0) * alpha).clamp(0.0, 255.0)
            out_img[ry0:ry1, x_base_d + rx0:x_base_d + rx1] = rep[0].permute(1, 2, 0).byte().cpu().numpy()
            print(f"  {d.get('id', d['cam_key'])}: a={a:+.2f}, b={b:+.2f}, c={c:+.2f}, d0={d0:+.2f} px (ring_corr={ring_corr:.3f})")

    return out_img


def cmd_repair_jpg(args):
    device = _select_device()
    files = []
    for pat in args.inputs:
        matched = sorted(glob.glob(pat))
        files.extend(matched if matched else [pat])
    if not files:
        raise SystemExit("Nincs bemeneti JPG fajl.")
    if args.output and len(files) > 1:
        raise SystemExit("Az -o/--output csak egyetlen bemeneti fajllal hasznalhato.")

    exiftool = find_exiftool()
    seed_override = None
    if args.seed:
        seed_override = [float(v) for v in args.seed.split(",")]

    for jp in files:
        meta = read_jpg_metadata(jp)
        w, h = probe_image_size(jp)
        if detect_jpg_is_360(meta, w):
            print(f"Kihagyva (2D 360 JPG eszlelve; hasznald a vuze_cuda_render.py-t): {jp}")
            continue
        serial = str(meta.get("Slno") or meta.get("SerialNumber") or "").strip()
        prof = load_defect_profile(serial, args.profile)
        if prof is None:
            print(f"Kihagyva (nincs profil a kamerahoz '{serial}'): {jp}")
            continue

        img = read_rgb_image(jp, w, h)
        out_img = repair_180_jpg_rgb(img, meta, prof, device, strength_mult=float(args.strength), seed_override=seed_override)

        out_path = args.output or (os.path.splitext(jp)[0] + args.suffix + ".jpg")
        write_rgb_image(out_path, out_img, jpeg_q=args.quality)
        if exiftool:
            subprocess.run([exiftool, "-overwrite_original", "-TagsFromFile", jp, "-all:all", out_path], check=True)
        print(f"Mentve: {out_path}")


# ---------------------------------------------------------------------------
# Automatic 3D 180 SBS vertical stereo alignment (horizon + 4 corners)
# ---------------------------------------------------------------------------

class StereoVerticalFixer:
    """
    Real-time vertical disparity compensator for 3D 180 SBS (horizon roll/pitch +
    4-corner spherical epipolar geometry). Works identically on CUDA and CPU.
    """

    def __init__(self, eye_h, eye_w, device, stride=4, ema_alpha=0.25, swap_eyes=False):
        self.eye_h = int(eye_h)
        self.eye_w = int(eye_w)
        self.device = device
        self.stride = max(1, int(stride))
        self.ema_alpha = float(ema_alpha)
        self.swap_eyes = bool(swap_eyes)
        self.ds = 8
        self.dy_ema = None  # [1, 1, 64, 64] float32 in full-res px
        self.last_stats = None

        # Precompute coarse 64x64 angular grid
        ch = cw = 64
        uu = (torch.arange(cw, device=device, dtype=torch.float32) + 0.5) / cw
        vv = (torch.arange(ch, device=device, dtype=torch.float32) + 0.5) / ch
        lat_c = (0.5 - vv) * math.pi
        lon_c = (uu - 0.5) * math.pi
        lat_g, lon_g = torch.meshgrid(lat_c, lon_c, indexing="ij")
        self.sin_lon_64 = torch.sin(lon_g).view(1, 1, ch, cw)
        self.g_64 = (torch.sin(lat_g) * torch.sin(lon_g)).view(1, 1, ch, cw)
        lat_deg_abs = lat_g.abs() * (180.0 / math.pi)
        self.pole_taper_64 = ((86.0 - lat_deg_abs) / 12.0).clamp(0.0, 1.0).view(1, 1, ch, cw)

        # Cached normalized base grids for full Y and half UV warping
        self._y_grid_cache = None
        self._uv_grid_cache = None

    def _get_base_grid(self, h, w, dtype=torch.float32):
        key = (h, w, dtype)
        if w == self.eye_w and h == self.eye_h and self._y_grid_cache is not None and self._y_grid_cache[0] == key:
            return self._y_grid_cache[1], self._y_grid_cache[2]
        if self._uv_grid_cache is not None and self._uv_grid_cache[0] == key:
            return self._uv_grid_cache[1], self._uv_grid_cache[2]
        ys = 2.0 * ((torch.arange(h, device=self.device, dtype=torch.float32) + 0.5) / h) - 1.0
        xs = 2.0 * ((torch.arange(w, device=self.device, dtype=torch.float32) + 0.5) / w) - 1.0
        by, bx = torch.meshgrid(ys, xs, indexing="ij")
        bx = bx.to(dtype)
        by = by.to(dtype)
        if w == self.eye_w and h == self.eye_h:
            self._y_grid_cache = (key, bx, by)
        else:
            self._uv_grid_cache = (key, bx, by)
        return bx, by

    @torch.no_grad()
    def estimate_dy_coarse(self, y_l, y_r, valid_mask=None):
        """
        Estimate smooth [1, 1, 64, 64] vertical disparity dy (full-res px) where
        L(x + dx, y + dy) == R(x, y). Returns None if insufficient texture.
        """
        ds = self.ds
        l8 = F.avg_pool2d(y_l.float(), ds, stride=ds)
        r8 = F.avg_pool2d(y_r.float(), ds, stride=ds)
        _, _, h8, w8 = r8.shape
        if h8 < 32 or w8 < 32:
            return None

        scale = self.eye_h / 3000.0
        s_rng = min(max(scale, 0.25), 1.5)
        dx_lo = -max(3, int(round(3.0 * s_rng)))
        dx_hi = max(6, int(round(22.0 * s_rng)))
        dy_abs = max(4, int(round(10.0 * s_rng)))
        if self.swap_eyes:
            dx_min, dx_max = -dx_hi, -dx_lo
        else:
            dx_min, dx_max = dx_lo, dx_hi
        dy_min, dy_max = -dy_abs, dy_abs

        # Keep search bounds safe for small resolutions
        max_allow_x = max(2, (w8 - 16) // 2)
        max_allow_y = max(2, (h8 - 16) // 2)
        dx_min = max(dx_min, -max_allow_x)
        dx_max = min(dx_max, max_allow_x)
        dy_min = max(dy_min, -max_allow_y)
        dy_max = min(dy_max, max_allow_y)

        win = 11 if min(h8, w8) >= 64 else 7
        p = win // 2
        n_dx = dx_max - dx_min + 1
        n_dy = dy_max - dy_min + 1

        pad_l = p + max(0, -dx_min)
        pad_r = p + max(0, dx_max)
        pad_t = p + max(0, -dy_min)
        pad_b = p + max(0, dy_max)
        l_pad = F.pad(l8, (pad_l, pad_r, pad_t, pad_b), mode="replicate")
        r_pad = F.pad(r8, (p, p, p, p), mode="replicate")

        # Handle possibly negative dx_min > 0 or positive dx_max < 0 cleanly via offset
        x_start_off = max(0, dx_min)
        y_start_off = max(0, dy_min)

        r_m = F.avg_pool2d(r_pad, win, stride=1)
        r_var = (F.avg_pool2d(r_pad * r_pad, win, stride=1) - r_m * r_m).clamp(min=1e-6)
        r_s = torch.sqrt(r_var)

        lm_full = F.avg_pool2d(l_pad, win, stride=1)
        ls_full = torch.sqrt((F.avg_pool2d(l_pad * l_pad, win, stride=1) - lm_full * lm_full).clamp(min=1e-6))

        best_c = torch.full((1, 1, h8, w8), -2.0, device=self.device, dtype=torch.float32)
        best_ix = torch.zeros((1, 1, h8, w8), device=self.device, dtype=torch.int64)
        best_iy = torch.zeros((1, 1, h8, w8), device=self.device, dtype=torch.int64)
        c_rows = []

        dx_vals = torch.arange(dx_min, dx_max + 1, device=self.device, dtype=torch.float32)
        for i_dy in range(n_dy):
            y0_p = i_dy + y_start_off
            if y0_p + h8 + 2 * p > l_pad.shape[2]:
                c_rows.append(torch.full((1, 1, h8, w8), -2.0, device=self.device, dtype=torch.float32))
                continue
            l_row = l_pad[:, :, y0_p:y0_p + h8 + 2 * p, x_start_off:x_start_off + w8 + 2 * p + n_dx - 1]
            l_win = l_row.unfold(3, w8 + 2 * p, 1).permute(3, 1, 2, 4, 0).squeeze(-1)  # [n_dx, 1, h8+2p, w8+2p]
            rl_m = F.avg_pool2d(r_pad * l_win, win, stride=1)
            lm_row = lm_full[:, :, y0_p:y0_p + h8, x_start_off:x_start_off + w8 + n_dx - 1]
            ls_row = ls_full[:, :, y0_p:y0_p + h8, x_start_off:x_start_off + w8 + n_dx - 1]
            l_m = lm_row.unfold(3, w8, 1).permute(3, 1, 2, 4, 0).squeeze(-1)
            l_s = ls_row.unfold(3, w8, 1).permute(3, 1, 2, 4, 0).squeeze(-1)
            corr_b = (rl_m - r_m * l_m) / (r_s * l_s + 1e-6)
            row_c, row_ix = corr_b.max(dim=0, keepdim=True)
            c_rows.append(row_c)
            better = row_c > best_c
            best_c = torch.where(better, row_c, best_c)
            best_ix = torch.where(better, row_ix, best_ix)
            best_iy = torch.where(better, torch.full_like(best_iy, i_dy), best_iy)

        # 1D parabolic sub-pixel refinement in y
        c_stack = torch.cat(c_rows, dim=0)  # [n_dy, 1, h8, w8]
        iy_m = (best_iy - 1).clamp(0, n_dy - 1).squeeze(1)
        iy_p = (best_iy + 1).clamp(0, n_dy - 1).squeeze(1)
        c_m = c_stack.gather(0, iy_m.unsqueeze(0)).squeeze(0).unsqueeze(1)
        c_p = c_stack.gather(0, iy_p.unsqueeze(0)).squeeze(0).unsqueeze(1)
        denom = c_m - 2.0 * best_c + c_p
        safe_d = torch.where(denom.abs() > 1e-6, denom, torch.full_like(denom, -1.0))
        sub_dy = (0.5 * (c_m - c_p) / safe_d).clamp(-0.5, 0.5)
        interior_y = (best_iy > 0) & (best_iy < (n_dy - 1)) & (denom.abs() > 1e-6)
        sub_dy = torch.where(interior_y, sub_dy, torch.zeros_like(sub_dy))

        dx_px = dx_vals[best_ix] * float(ds)
        dy_px = (float(dy_min) + best_iy.float() + sub_dy) * float(ds)

        # Angular grids at 1/8 scale
        uu8 = (torch.arange(w8, device=self.device, dtype=torch.float32) + 0.5) / w8
        vv8 = (torch.arange(h8, device=self.device, dtype=torch.float32) + 0.5) / h8
        lat8_g, lon8_g = torch.meshgrid((0.5 - vv8) * math.pi, (uu8 - 0.5) * math.pi, indexing="ij")
        lat8_g = lat8_g.view(1, 1, h8, w8)
        lon8_g = lon8_g.view(1, 1, h8, w8)
        sin_lon8 = torch.sin(lon8_g)
        sin_lat8 = torch.sin(lat8_g)
        eye_sign = -1.0 if self.swap_eyes else 1.0
        dx_eff = dx_px * eye_sign
        g_eff = sin_lat8 * sin_lon8 * eye_sign

        # Border & valid_mask exclusion
        mx = max(abs(dx_min), abs(dx_max)) + p
        my = max(abs(dy_min), abs(dy_max)) + p
        valid_8 = torch.ones((1, 1, h8, w8), device=self.device, dtype=torch.bool)
        if mx > 0 and mx < w8 // 2:
            valid_8[:, :, :, :mx] = False
            valid_8[:, :, :, w8 - mx:] = False
        if my > 0 and my < h8 // 2:
            valid_8[:, :, :my, :] = False
            valid_8[:, :, h8 - my:, :] = False
        if valid_mask is not None:
            if valid_mask.shape[0] >= 2:
                vm_raw = valid_mask[0:1].float().minimum(valid_mask[1:2].float())
            else:
                vm_raw = valid_mask[0:1].float()
            vm8 = (F.avg_pool2d(vm_raw, ds, stride=ds) > 0.99).float()
            ek = 2 * max(mx, my) + 1
            if ek <= min(h8, w8):
                vm8 = (-F.max_pool2d(-vm8, ek, stride=1, padding=ek // 2) > 0.99).float()
            valid_8 = valid_8 & (vm8 > 0.5)

        lat_deg_abs = lat8_g.abs() * (180.0 / math.pi)
        lon_deg_abs = lon8_g.abs() * (180.0 / math.pi)
        conf_fit = (
            valid_8
            & (best_c >= 0.72)
            & (r_s >= 4.0)
            & (lat_deg_abs <= 65.0)
            & (lon_deg_abs <= 75.0)
            & (dx_eff > -12.0 * scale)
        )
        n_valid = int(conf_fit.sum().item())
        if n_valid < 50:
            return None

        yv = dy_px[conf_fit].cpu().numpy().astype(np.float64)
        s_lon = sin_lon8[conf_fit].cpu().numpy().astype(np.float64)
        gv = g_eff[conf_fit].cpu().numpy().astype(np.float64)
        cv = best_c[conf_fit].cpu().numpy().astype(np.float64)
        sv = r_s[conf_fit].cpu().numpy().astype(np.float64)
        lat_deg_v = lat8_g[conf_fit].abs().cpu().numpy().astype(np.float64) * (180.0 / math.pi)
        w_base = np.clip((cv - 0.68) / 0.32, 0.0, 1.0) ** 2 * np.clip((sv - 3.0) / 10.0, 0.0, 1.0)

        # 2-step rigid fit: estimate horizon (c0, c1) strictly on |lat|<=12 deg when well-textured
        # so asymmetric near/far corners cannot bias rigid roll/pitch; fall back to joint 3-param fit otherwise.
        delta_h = max(2.0, 6.0 * scale)
        horiz_mask = lat_deg_v <= 12.0
        if int(horiz_mask.sum()) >= 200:
            yh = yv[horiz_mask]
            X2 = np.stack([np.ones_like(yh), s_lon[horiz_mask]], axis=1)
            reg2 = np.diag([1e-6, 1e-4])
            w2_0 = w_base[horiz_mask]
            w2_cur = w2_0.copy()
            b2 = np.zeros(2, dtype=np.float64)
            for _ in range(2):
                X2w = X2 * w2_cur[:, None]
                b2 = np.linalg.solve(X2w.T @ X2 + reg2, X2w.T @ yh)
                res2 = np.abs(yh - X2 @ b2)
                huber2 = np.where(res2 <= delta_h, 1.0, delta_h / (res2 + 1e-8))
                w2_cur = w2_0 * huber2
            c0 = float(np.clip(b2[0], -16.0 * scale, 16.0 * scale))
            c1 = float(np.clip(b2[1], -24.0 * scale, 24.0 * scale))
            off_m = np.abs(gv) >= 0.14
            if np.any(off_m):
                yv_rem = yv[off_m] - (c0 + c1 * s_lon[off_m])
                g_off = gv[off_m]
                w_off = w_base[off_m]
                k0_raw = float((w_off * yv_rem * g_off).sum() / ((w_off * g_off * g_off).sum() + 1e-6))
            else:
                k0_raw = 0.0
            k0_pos = float(np.clip(k0_raw, 0.0, 100.0 * scale))
        else:
            X = np.stack([np.ones_like(yv), s_lon, gv], axis=1)
            reg = np.diag([1e-6, 1e-4, 1e-4])
            w_cur = w_base.copy()
            beta = np.zeros(3, dtype=np.float64)
            for _ in range(2):
                Xw = X * w_cur[:, None]
                beta = np.linalg.solve(Xw.T @ X + reg, Xw.T @ yv)
                res = np.abs(yv - X @ beta)
                huber = np.where(res <= delta_h, 1.0, delta_h / (res + 1e-8))
                w_cur = w_base * huber
            c0 = float(np.clip(beta[0], -16.0 * scale, 16.0 * scale))
            c1 = float(np.clip(beta[1], -24.0 * scale, 24.0 * scale))
            k0_pos = float(np.clip(beta[2], 0.0, 100.0 * scale))

        # Local residual corner inverse-depth surface K(lon, lat)
        dy_rem = dy_px - (c0 + c1 * sin_lon8)
        off_axis = valid_8 & (best_c >= 0.68) & (r_s >= 3.0) & (g_eff.abs() >= 0.14) & (dx_eff > -12.0 * scale)
        g_safe = torch.where(g_eff.abs() >= 0.14, g_eff, torch.ones_like(g_eff))
        k_pix = (dy_rem / g_safe).clamp(0.0, 120.0 * scale)
        w_pix = (
            ((best_c - 0.68) / 0.32).clamp(0.0, 1.0) ** 2
            * (g_eff * g_eff)
            * ((r_s - 3.0) / 10.0).clamp(0.0, 1.0)
            * off_axis.float()
        )
        if self.device.type == "mps" and (h8 % 64 != 0 or w8 % 64 != 0):
            num_64 = gaussian_blur(F.adaptive_avg_pool2d((w_pix * k_pix).cpu(), (64, 64)).to(self.device), 8.5)
            den_64 = gaussian_blur(F.adaptive_avg_pool2d(w_pix.cpu(), (64, 64)).to(self.device), 8.5)
        else:
            num_64 = gaussian_blur(F.adaptive_avg_pool2d(w_pix * k_pix, (64, 64)), 8.5)
            den_64 = gaussian_blur(F.adaptive_avg_pool2d(w_pix, (64, 64)), 8.5)
        prior_w = 0.002
        k_coarse = ((num_64 + prior_w * k0_pos) / (den_64 + prior_w)).clamp(0.0, 100.0 * scale)

        g_64_eff = self.g_64 * eye_sign
        dy_coarse = ((c0 + c1 * self.sin_lon_64 + k_coarse * g_64_eff) * self.pole_taper_64).clamp(-64.0 * scale, 64.0 * scale)

        self.last_stats = {
            "c0": c0,
            "c1": c1,
            "k0": k0_pos,
            "dy_min": float(dy_coarse.min().item()),
            "dy_max": float(dy_coarse.max().item()),
            "n_valid": n_valid,
        }
        return dy_coarse

    @torch.no_grad()
    def _warp_pair(self, t, dy_coarse, mode="bicubic", clamp_range=None):
        _, _, h, w = t.shape
        orig_dtype = t.dtype
        is_mps = (t.device.type == "mps")
        interp_mode = "bilinear" if is_mps else "bicubic"
        sample_mode = "bilinear" if (is_mps and mode == "bicubic") else mode
        dy_full = F.interpolate(dy_coarse, size=(h, w), mode=interp_mode, align_corners=False)[0, 0]
        bx, by = self._get_base_grid(h, w, dtype=torch.float32)
        shift_norm = dy_full / float(self.eye_h)
        gy_l = by + shift_norm
        gy_r = by - shift_norm
        grid = torch.stack([
            torch.stack([bx, gy_l], dim=-1),
            torch.stack([bx, gy_r], dim=-1),
        ], dim=0)
        out = F.grid_sample(t.float(), grid, mode=sample_mode, padding_mode="border", align_corners=False)
        if clamp_range is not None:
            out = out.clamp(clamp_range[0], clamp_range[1])
        return out.to(orig_dtype)

    @torch.no_grad()
    def apply_yuv(self, ey, euv, frame_idx, valid_y=None):
        if self.dy_ema is None or (frame_idx % self.stride == 0):
            dy_new = self.estimate_dy_coarse(ey[0:1], ey[1:2], valid_mask=valid_y)
            if dy_new is not None:
                if self.dy_ema is None:
                    self.dy_ema = dy_new
                else:
                    a = self.ema_alpha
                    self.dy_ema = (1.0 - a) * self.dy_ema + a * dy_new
        if self.dy_ema is None:
            return ey, euv, valid_y
        ey_out = self._warp_pair(ey, self.dy_ema, mode="bicubic", clamp_range=(0.0, 255.0))
        euv_out = self._warp_pair(euv, self.dy_ema, mode="bilinear", clamp_range=(0.0, 255.0))
        valid_out = valid_y
        if valid_y is not None:
            valid_out = self._warp_pair(valid_y.float(), self.dy_ema, mode="nearest") > 0.5
        return ey_out, euv_out, valid_out

    @torch.no_grad()
    def apply_rgb(self, rgb_t, valid_mask=None):
        y_l = 0.2126 * rgb_t[0:1, 0:1] + 0.7152 * rgb_t[0:1, 1:2] + 0.0722 * rgb_t[0:1, 2:3]
        y_r = 0.2126 * rgb_t[1:2, 0:1] + 0.7152 * rgb_t[1:2, 1:2] + 0.0722 * rgb_t[1:2, 2:3]
        dy_coarse = self.estimate_dy_coarse(y_l, y_r, valid_mask=valid_mask)
        if dy_coarse is None:
            return rgb_t, valid_mask, None
        self.dy_ema = dy_coarse
        rgb_out = self._warp_pair(rgb_t, dy_coarse, mode="bicubic", clamp_range=(0.0, 255.0))
        valid_out = valid_mask
        if valid_mask is not None:
            valid_out = self._warp_pair(valid_mask.float(), dy_coarse, mode="nearest") > 0.5
        return rgb_out, valid_out, self.last_stats


# ---------------------------------------------------------------------------
# Automatic white balance (WB) color correction (image & clip-level video)
# ---------------------------------------------------------------------------

def _collect_wb_chrom_samples_np(rgb_u8, fisheye_circle=False):
    """
    Collect linear-RGB chromaticity ratios (R/G, B/G) from well-exposed,
    moderately saturated pixels (strict sat<=0.60 to reject vivid neon lights).
    Returns (rg, bg, valid_frac).
    """
    h, w = rgb_u8.shape[:2]
    step = max(1, min(h, w) // 360)
    sub = rgb_u8[::step, ::step]
    sh, sw = sub.shape[:2]
    rgb01 = sub.astype(np.float32) * (1.0 / 255.0)

    r = rgb01[..., 0]
    g = rgb01[..., 1]
    b = rgb01[..., 2]
    luma = 0.2126 * r + 0.7152 * g + 0.0722 * b
    max_ch = np.maximum(np.maximum(r, g), b)
    min_ch = np.minimum(np.minimum(r, g), b)
    sat = (max_ch - min_ch) / (max_ch + 1e-5)

    base = (luma >= 0.15) & (luma <= 0.85) & (max_ch <= 0.90)
    if fisheye_circle:
        yy, xx = np.ogrid[:sh, :sw]
        cy, cx = (sh - 1) * 0.5, (sw - 1) * 0.5
        rad = 0.45 * min(sh, sw)
        circle_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) <= (rad * rad)
        base = base & circle_mask
        active_area = int(circle_mask.sum())
    else:
        active_area = int(sh * sw)

    valid = base & (sat <= 0.60)
    n_valid = int(valid.sum())
    valid_frac = float(n_valid) / float(max(active_area, 1))
    if n_valid == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32), 0.0

    lin = np.power(np.clip(rgb01[valid], 1e-5, 1.0), 2.2)
    rg = (lin[:, 0] / lin[:, 1]).astype(np.float32)
    bg = (lin[:, 2] / lin[:, 1]).astype(np.float32)
    return rg, bg, valid_frac


def _finalize_wb_from_chrom(rg_all, bg_all, iso_val=None, valid_frac=1.0, frame_chrom_std=None):
    """
    Convert pooled linear (R/G, B/G) ratios via median into luminance-preserving RGB gains.
    Includes automatic disco/concert/stage-light guards (sparse frame, flashing video,
    off-Planckian magenta/green/red tint, and deep blue stage light).
    """
    # Guard 1: dark / neon sparse scene
    if rg_all is None or len(rg_all) < 200 or float(valid_frac) < 0.08:
        return None
    # Guard 2: flashing multi-color club/concert lighting across sampled video frames
    if frame_chrom_std is not None and (frame_chrom_std[0] > 0.35 or frame_chrom_std[1] > 0.45):
        return None

    rg_med = float(np.median(rg_all))
    bg_med = float(np.median(bg_all))

    # Guard 3: Planckian locus (natural warm/cool light) & extreme blue stage guard
    lr = math.log(max(rg_med, 1e-4))
    lb = math.log(max(bg_med, 1e-4))
    planck_err = abs(lr + 0.35 * lb)
    conf_planck = max(0.0, min(1.0, (0.45 - planck_err) / 0.20))
    conf_blue = max(0.0, min(1.0, (0.60 - lb) / 0.25))
    wb_conf = conf_planck * conf_blue
    if wb_conf < 0.15:
        return None

    e = np.array([max(rg_med, 1e-4), 1.0, max(bg_med, 1e-4)], dtype=np.float64)
    e_lum = float(0.2126 * e[0] + 0.7152 * e[1] + 0.0722 * e[2])
    raw_g = e_lum / e
    if float(np.max(np.abs(raw_g - 1.0))) < 0.04:
        return None

    is_outdoor = (iso_val is not None and float(iso_val) <= 120.0)
    base_strength = 0.30 if is_outdoor else 0.48
    strength = base_strength * wb_conf
    g = np.power(np.clip(raw_g, 0.20, 5.0), strength)

    if is_outdoor:
        g[0] = float(np.clip(g[0], 0.90, 1.12))
        g[1] = float(np.clip(g[1], 0.94, 1.06))
        g[2] = float(np.clip(g[2], 0.88, 1.15))
    else:
        g[0] = float(np.clip(g[0], 0.75, 1.25))
        g[1] = float(np.clip(g[1], 0.88, 1.12))
        g[2] = float(np.clip(g[2], 0.80, 1.52))

    e_lum_after = float(0.2126 * (e[0] * g[0]) + 0.7152 * (e[1] * g[1]) + 0.0722 * (e[2] * g[2]))
    if e_lum_after > 1e-6:
        g = g * (e_lum / e_lum_after)
    if g[2] > 1.62:
        g = g * (1.62 / g[2])
    return (float(g[0]), float(g[1]), float(g[2]))


def _wb_vibrance_mult(gains):
    """Subtle chroma recovery proportional to gamma-space boost of the weakest channel (usually Blue)."""
    gs_max = max(max(float(v), 1e-6) for v in gains) ** (1.0 / 2.2)
    return 1.0 + min(0.20, 0.58 * max(0.0, gs_max - 1.0))


def _wb_scurve_amp(gains):
    """Subtle filmic S-curve amplitude proportional to WB correction strength (0.0 when neutral)."""
    gs_max = max(max(float(v), 1e-6) for v in gains) ** (1.0 / 2.2)
    return min(0.024, 0.11 * max(0.0, gs_max - 1.0))


def estimate_image_wb_gains(rgb_u8, iso_val=None):
    """Estimate linear-RGB auto white-balance gains (gR, gG, gB) for a single image (or None)."""
    rg, bg, valid_frac = _collect_wb_chrom_samples_np(rgb_u8, fisheye_circle=False)
    return _finalize_wb_from_chrom(rg, bg, iso_val=iso_val, valid_frac=valid_frac)


def estimate_video_wb_gains(mp4_path, stream_idx, duration, iso_val=None, n_samples=12):
    """Sample n_samples frames across the video to compute one stable clip-level WB gain tuple (or None)."""
    dur = float(duration) if duration and duration > 0.0 else 0.0
    if dur <= 0.1:
        timestamps = [0.0]
    else:
        timestamps = np.linspace(dur * 0.05, dur * 0.95, max(1, int(n_samples)))

    rg_parts = []
    bg_parts = []
    vfracs = []
    frame_lrs = []
    frame_lbs = []
    sz = 320
    expected = sz * sz * 3
    for ts in timestamps:
        cmd = [
            "ffmpeg", "-v", "error", "-ss", f"{float(ts):.3f}", "-i", mp4_path,
            "-map", f"0:v:{int(stream_idx)}",
            "-vf", f"scale={sz}:{sz}",
            "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        try:
            raw = subprocess.check_output(cmd)
        except Exception:
            continue
        if len(raw) < expected:
            continue
        frame = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(sz, sz, 3)
        rg_f, bg_f, vf = _collect_wb_chrom_samples_np(frame, fisheye_circle=True)
        vfracs.append(vf)
        if len(rg_f) > 0:
            rg_parts.append(rg_f)
            bg_parts.append(bg_f)
            if len(rg_f) >= 200:
                frame_lrs.append(math.log(max(float(np.median(rg_f)), 1e-4)))
                frame_lbs.append(math.log(max(float(np.median(bg_f)), 1e-4)))
    if not rg_parts:
        return None
    avg_vf = float(np.mean(vfracs)) if vfracs else 0.0
    f_std = (float(np.std(frame_lrs)), float(np.std(frame_lbs))) if len(frame_lrs) >= 4 else None
    return _finalize_wb_from_chrom(
        np.concatenate(rg_parts), np.concatenate(bg_parts),
        iso_val=iso_val, valid_frac=avg_vf, frame_chrom_std=f_std,
    )


@torch.no_grad()
def apply_wb_gains_rgb(rgb_t, gains):
    """
    Apply linear-RGB WB gains to [B, 3, H, W] float tensor (0..255) with shadow/highlight
    roll-off, vibrance recovery, and subtle filmic S-curve contrast.
    """
    if gains is None:
        return rgb_t
    g = torch.tensor(gains, device=rgb_t.device, dtype=torch.float32).view(1, 3, 1, 1)
    rgb_f = rgb_t.float()
    y01 = (0.2126 * rgb_f[:, 0:1] + 0.7152 * rgb_f[:, 1:2] + 0.0722 * rgb_f[:, 2:3]) * (1.0 / 255.0)
    sh = ((y01 - 0.06) / 0.20).clamp(0.0, 1.0)
    sh = sh * sh * (3.0 - 2.0 * sh)
    lin = (rgb_f * (1.0 / 255.0)).clamp(0.0, 1.0).pow(2.2)
    hl = ((lin.max(dim=1, keepdim=True).values - 0.75) / 0.25).clamp(0.0, 1.0)
    eff = (1.0 - hl) * sh
    g_eff = g * eff + (1.0 - eff)
    out = (lin * g_eff).clamp(0.0, 1.0).pow(1.0 / 2.2) * 255.0
    sat_mult = _wb_vibrance_mult(gains)
    if sat_mult > 1.001:
        y_out = 0.2126 * out[:, 0:1] + 0.7152 * out[:, 1:2] + 0.0722 * out[:, 2:3]
        out = (y_out + (out - y_out) * (1.0 + (sat_mult - 1.0) * eff)).clamp(0.0, 255.0)
    c_amp = _wb_scurve_amp(gains)
    if c_amp > 1e-4:
        y_cur = (0.2126 * out[:, 0:1] + 0.7152 * out[:, 1:2] + 0.0722 * out[:, 2:3]) * (1.0 / 255.0)
        y_new = (y_cur - c_amp * torch.sin((2.0 * math.pi) * y_cur)).clamp(0.0, 1.0)
        out = (out * (y_new / (y_cur + 1e-4))).clamp(0.0, 255.0)
    return out.to(rgb_t.dtype)


def build_wb_yuv709_matrix(gains, device):
    """Build exact 3x3 BT.709 YUV matrix applying gamma-space WB gains (gR, gG, gB)^(1/2.2) and vibrance recovery."""
    gs = np.array([max(float(v), 1e-6) ** (1.0 / 2.2) for v in gains], dtype=np.float64)
    kr, kg, kb = 0.2126, 0.7152, 0.0722
    t_rgb2yuv = np.array([
        [kr, kg, kb],
        [-kr / 1.8556, -kg / 1.8556, (1.0 - kb) / 1.8556],
        [(1.0 - kr) / 1.5748, -kg / 1.5748, -kb / 1.5748],
    ], dtype=np.float64)
    t_yuv2rgb = np.array([
        [1.0, 0.0, 1.5748],
        [1.0, -kb * 1.8556 / kg, -kr * 1.5748 / kg],
        [1.0, 1.8556, 0.0],
    ], dtype=np.float64)
    m_yuv = t_rgb2yuv @ np.diag(gs) @ t_yuv2rgb
    sat_mult = _wb_vibrance_mult(gains)
    if sat_mult > 1.001:
        m_yuv[1:, :] *= sat_mult
    return torch.tensor(m_yuv, device=device, dtype=torch.float32)


@torch.no_grad()
def apply_wb_gains_yuv(ey, euv, M_yuv, scurve_amp=None):
    """
    Apply 3x3 BT.709 WB matrix to YUV tensors ey=[B,1,H,W], euv=[B,2,H/2,W/2]
    with smooth shadow/highlight roll-off and subtle filmic S-curve contrast,
    preserving dtypes and full-res luma sharpness.
    """
    if M_yuv is None:
        return ey, euv
    y_dtype = ey.dtype
    uv_dtype = euv.dtype
    ey_f = ey.float()
    euv_f = euv.float()
    y_half = F.avg_pool2d(ey_f, 2, stride=2)
    u_c = euv_f[:, 0:1] - 128.0
    v_c = euv_f[:, 1:2] - 128.0
    sh = ((y_half - 15.0) / 51.0).clamp(0.0, 1.0)
    sh = sh * sh * (3.0 - 2.0 * sh)
    hl = ((y_half - 215.0) / 35.0).clamp(0.0, 1.0)
    eff = (1.0 - hl) * sh

    dy_half = ((M_yuv[0, 0] - 1.0) * y_half + M_yuv[0, 1] * u_c + M_yuv[0, 2] * v_c) * eff
    du_half = (M_yuv[1, 0] * y_half + (M_yuv[1, 1] - 1.0) * u_c + M_yuv[1, 2] * v_c) * eff
    dv_half = (M_yuv[2, 0] * y_half + M_yuv[2, 1] * u_c + (M_yuv[2, 2] - 1.0) * v_c) * eff

    dy_full = F.interpolate(dy_half, size=ey_f.shape[2:], mode="bilinear", align_corners=False)
    ey_out = (ey_f + dy_full).clamp(0.0, 255.0)
    if scurve_amp is None:
        uv_boost = max(0.0, float((M_yuv[1, 1] + M_yuv[2, 2]).item() * 0.5) - 1.0)
        c_amp = min(0.024, 0.35 * uv_boost)
    else:
        c_amp = float(scurve_amp)
    if c_amp > 1e-4:
        ey_out = (ey_out - (c_amp * 255.0) * torch.sin((2.0 * math.pi / 255.0) * ey_out)).clamp(0.0, 255.0)
    ey_out = ey_out.to(y_dtype)
    euv_out = torch.cat([
        (euv_f[:, 0:1] + du_half).clamp(0.0, 255.0),
        (euv_f[:, 1:2] + dv_half).clamp(0.0, 255.0),
    ], dim=1).to(uv_dtype)
    return ey_out, euv_out


def main():
    ap = argparse.ArgumentParser(description="Vuze XR sztereo lencseserules-kalibralo es 4-parameteres javito")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate", help="Lencsemaszk automatikus kimerese MP4 es/vagy sztereo JPG alapjan")
    p_cal.add_argument("inputs", nargs="+", help="Nyers Vuze MP4 vagy sztereo JPG fajlok")
    p_cal.add_argument("--seed", default=None, help="Folt kozepe teljes SBS kepen, pl. 3218,1417 (kihagyva interaktiv ablak)")
    p_cal.add_argument("--samples", type=int, default=24, help="Mintak szama MP4-bol (alap: 24)")
    p_cal.add_argument("--serial", default=None, help="Kamera szeriaszam felulbiralasa")
    p_cal.add_argument("--strength", type=float, default=1.15, help="Alapertelmezett javitasi erosseg (alap: 1.15)")
    p_cal.add_argument("--out-dir", default=None, help="Kimeneti mappa (alap: lens_masks)")

    p_jpg = sub.add_parser("repair-jpg", help="Sztereo JPG fotok javitasa 4-parameteres sik-illesztessel")
    p_jpg.add_argument("inputs", nargs="+", help="Sztereo JPG fajlok vagy glob minta")
    p_jpg.add_argument("-o", "--output", default=None, help="Kimeneti JPG (csak 1 bemenetnel)")
    p_jpg.add_argument("--suffix", default="_repaired", help="Kimeneti fajlnev utotag (alap: _repaired)")
    p_jpg.add_argument("--profile", default="auto", help="auto vagy konkret *_defect.json utvonal")
    p_jpg.add_argument("--strength", type=float, default=1.0, help="Javitas erosseg szorzo (alap: 1.0)")
    p_jpg.add_argument("--seed", default=None, help="Kezi kozeppont felulbiralas (pl. 3218,1417)")
    p_jpg.add_argument("-q", "--quality", type=int, default=2, help="FFmpeg JPEG minoseg (kisebb=jobb, alap: 2)")

    args = ap.parse_args()
    if args.cmd == "calibrate":
        cmd_calibrate(args)
    else:
        cmd_repair_jpg(args)


if __name__ == "__main__":
    main()
