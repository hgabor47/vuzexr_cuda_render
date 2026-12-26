import os
import re
import sys
import glob
import json
import math
import time
import shutil
import struct
import argparse
import subprocess
import numpy as np
import yaml
import torch
import torch.nn.functional as F

DEFAULT_MASKS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lens_masks")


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
        "-XMP-exifEX:SerialNumber",
        "-XMP-app:Cali",
        "-XMP-GPano:PosePitchDegrees",
        "-XMP-GPano:PoseRollDegrees",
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


def parse_opencv_yaml_text(txt):
    txt = re.sub(r"^%YAML:.*$", "", txt, flags=re.MULTILINE)
    txt = txt.replace("!!opencv-matrix", "")
    return yaml.safe_load(txt)["CamModel_V2_Set"]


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

    for dy in range(dy_min, dy_max + 1):
        sy0 = y_off + dy
        sy1 = sy0 + Hr
        if sy0 < 0 or sy1 > Hs:
            continue
        for dx in range(dx_min, dx_max + 1):
            sx0 = x_off + dx
            sx1 = sx0 + Wr
            if sx0 < 0 or sx1 > Ws:
                continue
            sc = src_g[:, :, sy0:sy1, sx0:sx1]
            scm = sm[:, :, sy0:sy1, sx0:sx1]
            scs = s_std[:, :, sy0:sy1, sx0:sx1]
            corr = (bm(ref_g * sc) - rm * scm) / (r_std * scs + 1e-6)
            better = corr > best_corr
            best_corr = torch.where(better, corr, best_corr)
            best_dx = torch.where(better, float(dx), best_dx)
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

    yy, xx = torch.meshgrid(
        torch.arange(Hh, device=roi_dmg_y.device, dtype=torch.float32),
        torch.arange(Wh, device=roi_dmg_y.device, dtype=torch.float32),
        indexing="ij",
    )
    base_sx = (x_off / f_scale) + xx + dx_h0
    base_sy = (y_off / f_scale) + yy + dy_h0

    win_h = 15 if min(Hh, Wh) >= 120 else 9
    pad_h = win_h // 2

    def bm_h(t):
        return F.avg_pool2d(F.pad(t, (pad_h, pad_h, pad_h, pad_h), mode="replicate"), win_h, stride=1)

    rm_h = bm_h(r_h)
    r_std_h = torch.sqrt((bm_h(r_h * r_h) - rm_h * rm_h).clamp(min=1e-6))
    best_c_h = torch.full((1, 1, Hh, Wh), -2.0, device=roi_dmg_y.device)
    best_ddx = torch.zeros_like(best_c_h)
    best_ddy = torch.zeros_like(best_c_h)

    sr_x = 5 if f_scale == 2 else 4
    sr_y = 3
    for ddy in range(-sr_y, sr_y + 1):
        for ddx in range(-sr_x, sr_x + 1):
            gx = 2.0 * ((base_sx + ddx + 0.5) / Ws_h) - 1.0
            gy = 2.0 * ((base_sy + ddy + 0.5) / Hs_h) - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
            sc = F.grid_sample(s_h, grid, mode="bilinear", padding_mode="border", align_corners=False)
            scm = bm_h(sc)
            scs = torch.sqrt((bm_h(sc * sc) - scm * scm).clamp(min=1e-6))
            corr = (bm_h(r_h * sc) - rm_h * scm) / (r_std_h * scs + 1e-6)
            better = corr > best_c_h
            best_c_h = torch.where(better, corr, best_c_h)
            best_ddx = torch.where(better, float(ddx), best_ddx)
            best_ddy = torch.where(better, float(ddy), best_ddy)

    dx_full_h = (dx_h0 + best_ddx)[0, 0].cpu().numpy().astype(np.float64) * f_scale
    dy_full_h = (dy_h0 + best_ddy)[0, 0].cpu().numpy().astype(np.float64) * f_scale
    corr_np = best_c_h[0, 0].cpu().numpy().astype(np.float64)
    std_np = r_std_h[0, 0].cpu().numpy().astype(np.float64)
    m_np = m_h[0, 0].cpu().numpy().astype(np.float64)

    w_base = (
        ((1.0 - np.clip(m_np, 0.0, 1.0)) ** 3)
        * (np.clip((corr_np - 0.62) / 0.28, 0.0, 1.0) ** 2)
        * (np.clip((std_np - 3.5) / 10.0, 0.0, 1.0) ** 2)
        * (m_np < 0.12).astype(np.float64)
    )
    ring_mask = m_np < 0.10
    ring_corr = float(corr_np[ring_mask].mean()) if ring_mask.any() else 0.0

    sel = w_base > 0.02
    if int(sel.sum()) < 20:
        return dx0_px, 0.0, 0.0, dy0_px, ring_corr

    ys_n = (np.arange(Hh, dtype=np.float64) + 0.5) / Hh * 2.0 - 1.0
    xs_n = (np.arange(Wh, dtype=np.float64) + 0.5) / Wh * 2.0 - 1.0
    yng, xng = np.meshgrid(ys_n, xs_n, indexing="ij")

    xv, yv = xng[sel], yng[sel]
    dxv, dyv, wv = dx_full_h[sel], dy_full_h[sel], w_base[sel]

    # 3-iteration Huber IRLS for constant dy = d0
    delta_y = max(0.75, 1.5 * scale_f)
    d0 = float(np.median(dyv))
    for _ in range(3):
        res = np.abs(dyv - d0)
        h_w = np.where(res <= delta_y, 1.0, delta_y / np.maximum(res, 1e-6))
        ww = wv * h_w
        d0 = float(np.sum(ww * dyv) / (np.sum(ww) + 1e-12))

    inl = np.abs(dyv - d0) <= max(2.0, 4.0 * scale_f)
    if int(inl.sum()) >= 20:
        xv, yv, dxv, wv = xv[inl], yv[inl], dxv[inl], wv[inl]

    # 3-iteration Huber IRLS for dx(xn, yn) = a + b*xn + c*yn with ridge reg on slopes
    delta_x = max(1.0, 2.5 * scale_f)
    X = np.column_stack([np.ones_like(xv), xv, yv])
    a, b, c = float(np.median(dxv)), 0.0, 0.0
    for _ in range(3):
        res = np.abs(dxv - (a + b * xv + c * yv))
        h_w = np.where(res <= delta_x, 1.0, delta_x / np.maximum(res, 1e-6))
        ww = wv * h_w
        w_sum = float(np.sum(ww))
        if w_sum < 1e-6:
            break
        XtW = (X * ww[:, None]).T
        A = XtW @ X
        reg = slope_reg * w_sum
        A[1, 1] += reg
        A[2, 2] += reg
        try:
            sol = np.linalg.solve(A, XtW @ dxv)
            a, b, c = float(sol[0]), float(sol[1]), float(sol[2])
        except np.linalg.LinAlgError:
            break

    b_lim = 30.0 * scale_f
    c_lim = 20.0 * scale_f
    b = max(-b_lim, min(b_lim, b))
    c = max(-c_lim, min(c_lim, c))
    return a, b, c, d0, ring_corr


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
    return F.grid_sample(strip_hlth, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp(0.0, 255.0)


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
    return F.grid_sample(m_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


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
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
        ],
        stdout=subprocess.PIPE,
    )
    dec_r = subprocess.Popen(
        ["ffmpeg", "-v", "error"] + hw_dec + [
            "-i", mp4_path, "-map", f"0:v:{right_eye['stream_idx']}",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
        ],
        stdout=subprocess.PIPE,
    )

    y_size = src_w * src_h
    frame_bytes = y_size * 3 // 2
    samples = {i: [] for i in range(len(repair_states))}
    sample_indices = []
    last_bl = last_br = None
    last_idx = -1
    idx = 0

    try:
        with torch.no_grad():
            while True:
                bl = dec_l.stdout.read(frame_bytes)
                br = dec_r.stdout.read(frame_bytes)
                if len(bl) < frame_bytes or len(br) < frame_bytes:
                    break
                last_bl, last_br, last_idx = bl, br, idx
                if idx % stride == 0:
                    _track_one_frame(bl, br, idx, y_size, src_w, src_h, repair_states, dirs_y, cam_params, stab_mats, rs_rotvecs, device, samples)
                    sample_indices.append(idx)
                idx += 1
            if last_idx >= 0 and (not sample_indices or sample_indices[-1] != last_idx):
                _track_one_frame(last_bl, last_br, last_idx, y_size, src_w, src_h, repair_states, dirs_y, cam_params, stab_mats, rs_rotvecs, device, samples)
                sample_indices.append(last_idx)
    finally:
        rc_l = dec_l.wait()
        rc_r = dec_r.wait()

    if rc_l != 0 or rc_r != 0:
        raise RuntimeError(f"Pass 1 FFmpeg hiba (dec_left={rc_l}, dec_right={rc_r})")
    total_frames = max(idx, 1)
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


def _track_one_frame(bl, br, idx, y_size, src_w, src_h, repair_states, dirs_y, cam_params, stab_mats, rs_rotvecs, device, samples):
    yl = torch.from_numpy(np.frombuffer(bl[:y_size], dtype=np.uint8).copy()).view(1, 1, src_h, src_w).to(device).float()
    yr = torch.from_numpy(np.frombuffer(br[:y_size], dtype=np.uint8).copy()).view(1, 1, src_h, src_w).to(device).float()
    eyes_y = (yl, yr)
    Rm_gpu = torch.from_numpy(stab_mats[min(idx, len(stab_mats) - 1)]).to(device)
    rs_gpu = torch.from_numpy(rs_rotvecs[min(idx, len(rs_rotvecs) - 1)]).to(device) if rs_rotvecs is not None else None

    for i, st in enumerate(repair_states):
        rx0, rx1, ry0, ry1 = st["roi_dmg"]
        lx0, lx1, ly0, ly1 = st["roi_hlth"]
        g_d = _project_single_eye_roi_grid(dirs_y[ry0:ry1, rx0:rx1], cam_params, st["dmg_idx"], src_w, src_h, Rm_gpu, rs_gpu)
        g_h = _project_single_eye_roi_grid(dirs_y[ly0:ly1, lx0:lx1], cam_params, st["hlth_idx"], src_w, src_h, Rm_gpu, rs_gpu)
        roi_d = F.grid_sample(eyes_y[st["dmg_idx"]], g_d, mode="bilinear", padding_mode="zeros", align_corners=False)
        strip_h = F.grid_sample(eyes_y[st["hlth_idx"]], g_h, mode="bilinear", padding_mode="zeros", align_corners=False)
        mask_eq = F.grid_sample(st["raw_mask"], g_d, mode="bilinear", padding_mode="zeros", align_corners=False)
        a, b, c, d0, _ = fit_planar_disparity_4p(
            roi_d, strip_h, st["x_off"], st["y_off"], mask_eq,
            damaged_eye=st["damaged_eye"], eye_size=st["eye_size"], slope_reg=st["slope_reg"],
        )
        samples[i].append((a, b, c, d0))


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

def _sensor_uv_to_rig_ray(u_s, v_s, cam_cfg):
    K = np.array(cam_cfg["K"]["data"], dtype=np.float64).reshape(3, 3)
    R_cam = np.array(cam_cfg["R"]["data"], dtype=np.float64).reshape(3, 3)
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


def _grab_yuv_stream_frame(mp4_path, stream_idx, ts_sec, src_w, src_h, device):
    raw = subprocess.check_output([
        "ffmpeg", "-v", "error", "-ss", f"{max(0.0, ts_sec):.3f}",
        "-i", mp4_path, "-map", f"0:v:{stream_idx}",
        "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
    ])
    ys = src_w * src_h
    expected = ys * 3 // 2
    if len(raw) < expected:
        return None, None
    y = torch.from_numpy(np.frombuffer(raw[:ys], dtype=np.uint8).copy()).view(1, 1, src_h, src_w).to(device).float()
    uv = torch.from_numpy(np.frombuffer(raw[ys:expected], dtype=np.uint8).copy()).view(1, 2, src_h // 2, src_w // 2).to(device).float() - 128.0
    return y, uv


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
):
    """Build compact CPU donor patches for rotating 360 clips; returns None immediately on static clips."""
    if defect_profile is None or nb_frames < 20 or len(stab_mats) < 2:
        return None

    t0 = time.perf_counter()
    cams_info = (cam0, cam1)
    max_dt_f = max(1, int(round(float(max_dt_sec) * fps)))
    short_dt_f = max(1, int(round(2.0 * fps)))
    reuse_short_f = max(1, int(round(0.35 * fps)))
    reuse_long_f = max(1, int(round(2.0 * fps)))
    cand_idx = np.arange(0, nb_frames, max(1, int(keyframe_step)))
    states = []

    with torch.no_grad():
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

            d_def_rig = _sensor_uv_to_rig_ray(uv_c[0], uv_c[1], cam_set[ck])
            d_world = np.empty((nb_frames, 3), dtype=np.float64)
            for i in range(nb_frames):
                dw = stab_mats[min(i, len(stab_mats) - 1)].T @ d_def_rig
                d_world[i] = dw / (np.linalg.norm(dw) + 1e-12)

            d_cand = d_world[cand_idx]
            donor_pairs = np.full((nb_frames, 2), -1, dtype=np.int32)
            # Equirect center (cx, cy) per frame for union patch bbox
            lons = np.arctan2(d_world[:, 0], d_world[:, 2])
            lats = np.arcsin(np.clip(-d_world[:, 1], -1.0, 1.0))
            cx_all = ((lons / (2.0 * math.pi) + 0.5) * out_w) % out_w
            cy_all = (0.5 - lats / math.pi) * out_h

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

            valid_frames = int(np.sum((donor_pairs[:, 0] >= 0) | (donor_pairs[:, 1] >= 0)))
            if valid_frames == 0:
                continue

            unique_donors = sorted(
                int(x) for x in set(donor_pairs[donor_pairs >= 0].tolist())
            )
            donors = {}
            for j in unique_donors:
                tgt_i = np.nonzero((donor_pairs[:, 0] == j) | (donor_pairs[:, 1] == j))[0]
                ang_x = cx_all[tgt_i] * (2.0 * math.pi / out_w)
                cx_m = (math.atan2(float(np.sin(ang_x).mean()), float(np.cos(ang_x).mean())) % (2.0 * math.pi)) / (2.0 * math.pi) * out_w
                shift_x = (out_w // 2 - int(round(cx_m))) & ~1
                dx_wrap = (cx_all[tgt_i] - cx_m + 0.5 * out_w) % out_w - 0.5 * out_w
                max_dx_px = float(np.max(np.abs(dx_wrap))) if len(dx_wrap) else 0.0
                half_w = min(out_w // 2 - 2, max(620, int(math.ceil(max_dx_px)) + 580))
                rx0 = max(0, (out_w // 2 - half_w) & ~1)
                rx1 = min(out_w & ~1, (out_w // 2 + half_w) & ~1)
                ry0 = max(0, (int(np.floor(cy_all[tgt_i].min())) - 560) & ~1)
                ry1 = min(out_h & ~1, (int(np.ceil(cy_all[tgt_i].max())) + 560) & ~1)
                if rx1 - rx0 < 128 or ry1 - ry0 < 128:
                    continue

                y0_s, u0_s = _grab_yuv_stream_frame(mp4_path, cam0["stream_idx"], j / fps, src_w, src_h, device)
                y1_s, u1_s = _grab_yuv_stream_frame(mp4_path, cam1["stream_idx"], j / fps, src_w, src_h, device)
                if y0_s is None or y1_s is None:
                    continue

                Rm_gpu = torch.from_numpy(stab_mats[min(j, len(stab_mats) - 1)]).to(device)
                rs_gpu = torch.from_numpy(rs_rotvecs[min(j, len(rs_rotvecs) - 1)]).to(device) if rs_rotvecs is not None else None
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

                ey = F.grid_sample(torch.cat([y0_s, y1_s], dim=0), g_y_b, mode="bicubic", padding_mode="zeros", align_corners=False)
                euv = F.grid_sample(torch.cat([u0_s, u1_s], dim=0), g_uv_b, mode="bicubic", padding_mode="zeros", align_corners=False).clamp(-128.0, 127.0) + 128.0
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

                # Circularly roll row band so wraparound never clips donor patch
                oy_r = torch.roll(oy[:, :, ry0:ry1, :], shift_x, dims=3)[:, :, :, rx0:rx1]
                ouv_r = torch.roll(ouv[:, :, ry0 // 2:ry1 // 2, :], shift_x // 2, dims=3)[:, :, :, rx0 // 2:rx1 // 2]
                m_r = torch.roll(m_don_y[:, :, ry0:ry1, :], shift_x, dims=3)[:, :, :, rx0:rx1]

                donors[j] = {
                    "y_u8": oy_r[0, 0].round().clamp(0, 255).to(torch.uint8).cpu().numpy(),
                    "uv_u8": ouv_r[0].round().clamp(0, 255).to(torch.uint8).cpu().numpy(),
                    "m_u8": (m_r[0, 0] * 255.0).round().clamp(0, 255).to(torch.uint8).cpu().numpy(),
                    "shift_x": int(shift_x),
                    "rx0": int(rx0), "rx1": int(rx1),
                    "ry0": int(ry0), "ry1": int(ry1),
                }

            if donors:
                for i in range(nb_frames):
                    for k_i in range(2):
                        if donor_pairs[i, k_i] >= 0 and int(donor_pairs[i, k_i]) not in donors:
                            donor_pairs[i, k_i] = -1
                kept_frames = int(np.sum((donor_pairs[:, 0] >= 0) | (donor_pairs[:, 1] >= 0)))
                if kept_frames > 0:
                    states.append({
                        "id": d.get("id", ck),
                        "cam_idx": ci,
                        "strength": float(d.get("strength", 1.15)),
                        "donor_pairs": donor_pairs,
                        "donors": donors,
                        "w_ema": 0.0,
                        "last_donor": -1,
                        "px_ema": None,
                        "py_ema": None,
                        "gpu_cache": {},
                    })
                    print(
                        f"360 temporalis javitas ({d.get('id', ck)}): {kept_frames}/{nb_frames} kepkocka, "
                        f"{len(donors)} egyedi donor ({time.perf_counter() - t0:.1f}s)"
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
        # Refresh LRU order
        cache.pop(j)
        cache[j] = entry
    if need_uv and entry["uv"] is None:
        entry["uv"] = torch.from_numpy(don["uv_u8"]).unsqueeze(0).to(device).float()
    return entry


def _eval_360_donor(out_y, m_rem, don, st, j, device):
    sx = don["shift_x"]
    dx0, dx1, dy0, dy1 = don["rx0"], don["rx1"], don["ry0"], don["ry1"]
    band_m = torch.roll(m_rem[:, :, dy0:dy1, :], sx, dims=3)[:, :, :, dx0:dx1].float()
    ys, xs = torch.nonzero(band_m[0, 0] > 0.03, as_tuple=True)
    if xs.numel() < 16:
        return None

    pw = dx1 - dx0
    ph = dy1 - dy0
    bx0 = max(0, (int(xs.min().item()) - 120) & ~1)
    bx1 = min(pw & ~1, (int(xs.max().item()) + 120) & ~1)
    by0 = max(0, (int(ys.min().item()) - 120) & ~1)
    by1 = min(ph & ~1, (int(ys.max().item()) + 120) & ~1)
    if bx1 - bx0 < 64 or by1 - by0 < 64:
        return None

    band_y_full = torch.roll(out_y[:, :, dy0:dy1, :], sx, dims=3)
    roi_d = band_y_full[:, :, by0:by1, dx0 + bx0:dx0 + bx1].float()
    m_roi = band_m[:, :, by0:by1, bx0:bx1]

    d_gpu = _get_donor_gpu(st, j, don, device, need_uv=False)
    strip_h = d_gpu["y"]
    strip_m = d_gpu["m"]

    # Coarse 1/8 scale ZNCC across wide walking motion
    r8 = F.avg_pool2d(roi_d, 8, 8)
    s8 = F.avg_pool2d(strip_h, 8, 8)
    m8 = F.avg_pool2d(m_roi, 8, 8)
    if r8.shape[2] < 12 or r8.shape[3] < 12 or s8.shape[2] < r8.shape[2] or s8.shape[3] < r8.shape[3]:
        return None
    dx8, dy8, c8 = zncc_block_match(r8, s8, bx0 // 8, by0 // 8, -18, 18, -12, 12, win=11)
    good8 = (m8 < 0.10) & (c8 > 0.65)
    if int(good8.sum().item()) < 6:
        return None
    dx0_px = float(torch.median(dx8[good8]).item()) * 8.0
    dy0_px = float(torch.median(dy8[good8]).item()) * 8.0

    # Fine 1/2 scale search around (dx0_px, dy0_px)
    r2 = F.avg_pool2d(roi_d, 2, 2)
    s2 = F.avg_pool2d(strip_h, 2, 2)
    m2 = F.avg_pool2d(m_roi, 2, 2)
    Hh, Wh = r2.shape[2], r2.shape[3]
    Hs, Ws = s2.shape[2], s2.shape[3]
    yy, xx = torch.meshgrid(
        torch.arange(Hh, device=device, dtype=torch.float32),
        torch.arange(Wh, device=device, dtype=torch.float32),
        indexing="ij",
    )
    bx_f = (bx0 + dx0_px) * 0.5 + xx
    by_f = (by0 + dy0_px) * 0.5 + yy

    def bm2(t):
        return F.avg_pool2d(F.pad(t, (7, 7, 7, 7), mode="replicate"), 15, stride=1)

    rm = bm2(r2)
    rstd = torch.sqrt((bm2(r2 * r2) - rm * rm).clamp(min=1e-6))
    best_c = torch.full((1, 1, Hh, Wh), -2.0, device=device)
    best_dx = torch.zeros_like(best_c)
    best_dy = torch.zeros_like(best_c)
    for ddy in range(-4, 5, 2):
        for ddx in range(-4, 5, 2):
            gx = 2.0 * ((bx_f + ddx + 0.5) / Ws) - 1.0
            gy = 2.0 * ((by_f + ddy + 0.5) / Hs) - 1.0
            sc = F.grid_sample(s2, torch.stack([gx, gy], dim=-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=False)
            scm = bm2(sc)
            scs = torch.sqrt((bm2(sc * sc) - scm * scm).clamp(min=1e-6))
            corr = (bm2(r2 * sc) - rm * scm) / (rstd * scs + 1e-6)
            bt = corr > best_c
            best_c = torch.where(bt, corr, best_c)
            best_dx = torch.where(bt, float(ddx), best_dx)
            best_dy = torch.where(bt, float(ddy), best_dy)

    dx_np = (dx0_px + best_dx[0, 0].cpu().numpy() * 2.0).astype(np.float64)
    dy_np = (dy0_px + best_dy[0, 0].cpu().numpy() * 2.0).astype(np.float64)
    c_np = best_c[0, 0].cpu().numpy().astype(np.float64)
    m_np = m2[0, 0].cpu().numpy().astype(np.float64)
    s_np = rstd[0, 0].cpu().numpy().astype(np.float64)
    w = (
        ((1.0 - np.clip(m_np, 0.0, 1.0)) ** 3)
        * (np.clip((c_np - 0.65) / 0.25, 0.0, 1.0) ** 2)
        * (np.clip((s_np - 3.5) / 10.0, 0.0, 1.0) ** 2)
        * (m_np < 0.10)
    )
    sel = w > 0.02
    if int(sel.sum()) < 40:
        return None

    ys_n = (np.arange(Hh, dtype=np.float64) + 0.5) / Hh * 2.0 - 1.0
    xs_n = (np.arange(Wh, dtype=np.float64) + 0.5) / Wh * 2.0 - 1.0
    yng, xng = np.meshgrid(ys_n, xs_n, indexing="ij")
    X = np.column_stack([np.ones(int(sel.sum()), dtype=np.float64), xng[sel], yng[sel]])
    wv = w[sel]

    def fit3(vals):
        p = np.array([float(np.median(vals)), 0.0, 0.0], dtype=np.float64)
        for _ in range(3):
            res = np.abs(vals - X @ p)
            hw = np.where(res <= 3.0, 1.0, 3.0 / np.maximum(res, 1e-6))
            ww = wv * hw
            ws = float(ww.sum())
            if ws < 1e-6:
                break
            XtW = (X * ww[:, None]).T
            A = XtW @ X
            A[1, 1] += 0.05 * ws
            A[2, 2] += 0.05 * ws
            try:
                p = np.linalg.solve(A, XtW @ vals)
            except np.linalg.LinAlgError:
                break
        return p

    px_cur = fit3(dx_np[sel])
    py_cur = fit3(dy_np[sel])
    if st["last_donor"] == j and st["px_ema"] is not None:
        px_eff = 0.6 * st["px_ema"] + 0.4 * px_cur
        py_eff = 0.6 * st["py_ema"] + 0.4 * py_cur
    else:
        px_eff, py_eff = px_cur, py_cur

    Hr, Wr = by1 - by0, bx1 - bx0
    ys_t = (torch.arange(Hr, device=device, dtype=torch.float32) + 0.5) / Hr * 2.0 - 1.0
    xs_t = (torch.arange(Wr, device=device, dtype=torch.float32) + 0.5) / Wr * 2.0 - 1.0
    yng_t, xng_t = torch.meshgrid(ys_t, xs_t, indexing="ij")
    dx_m = (float(px_eff[0]) + float(px_eff[1]) * xng_t + float(px_eff[2]) * yng_t).unsqueeze(0).unsqueeze(0)
    dy_m = (float(py_eff[0]) + float(py_eff[1]) * xng_t + float(py_eff[2]) * yng_t).unsqueeze(0).unsqueeze(0)

    w_y = warp_eye_to_roi(strip_h, bx0, by0, dx_m, dy_m)
    w_m = warp_eye_to_roi(strip_m * 255.0, bx0, by0, dx_m, dy_m) / 255.0
    clean_don = (w_m < 0.08).float()
    W_h = (m_roi < 0.08).float() * clean_don
    if float(W_h.sum().item()) < 100.0:
        return None

    d_y = (gaussian_blur((roi_d - w_y) * W_h, 45.0) / (gaussian_blur(W_h, 45.0) + 1e-4)).clamp(-35.0, 35.0)
    ring_b = W_h > 0.5
    a_r = roi_d[ring_b]
    b_r = (w_y + d_y)[ring_b]
    std_a = float(a_r.std().item())
    std_b = float(b_r.std().item())
    if std_a < 1e-3 or std_b < 1e-3:
        post_corr = 0.0
    else:
        post_corr = float(torch.corrcoef(torch.stack([a_r, b_r]))[0, 1].item())
    post_mae = float((a_r - b_r).abs().mean().item())
    q_corr = max(0.0, min(1.0, (post_corr - 0.76) / 0.14))
    scale_mae = max(20.0, 0.35 * std_a)
    q_mae = max(0.0, min(1.0, (scale_mae - post_mae) / (0.50 * scale_mae)))
    w_cur = q_corr * q_mae
    return {
        "w_cur": w_cur,
        "j": j,
        "don": don,
        "px_eff": px_eff,
        "py_eff": py_eff,
        "dx_m": dx_m,
        "dy_m": dy_m,
        "w_y": w_y,
        "d_y": d_y,
        "clean_don": clean_don,
        "m_roi": m_roi,
        "roi_d": roi_d,
        "band_y_full": band_y_full,
        "bx0": bx0, "bx1": bx1,
        "by0": by0, "by1": by1,
        "dx0": dx0, "dy0": dy0, "dy1": dy1,
        "sx": sx,
    }


def apply_360_temporal_repair(out_y, out_uv, m_rems, idx, temporal_states, repair_strength=1.0):
    """Apply motion-gated affine temporal patch repair from clean donor frames in-place on 360 equirect tensors."""
    if not temporal_states or repair_strength <= 0.0:
        return
    device = out_y.device
    y_dtype = out_y.dtype
    uv_dtype = out_uv.dtype

    for st in temporal_states:
        dp = st["donor_pairs"]
        row = dp[min(idx, len(dp) - 1)]
        m_rem = m_rems[st["cam_idx"]]
        if m_rem is None:
            st["w_ema"] *= 0.65
            continue

        cands = [int(x) for x in row if int(x) >= 0 and int(x) in st["donors"]]
        if not cands:
            st["w_ema"] *= 0.65
            continue
        if len(cands) == 2 and st["last_donor"] == cands[1]:
            cands = [cands[1], cands[0]]

        best = _eval_360_donor(out_y, m_rem, st["donors"][cands[0]], st, cands[0], device)
        if (best is None or best["w_cur"] < 0.50) and len(cands) > 1:
            alt = _eval_360_donor(out_y, m_rem, st["donors"][cands[1]], st, cands[1], device)
            if alt is not None and (best is None or alt["w_cur"] > best["w_cur"]):
                best = alt

        if best is None or best["w_cur"] <= 0.0:
            st["w_ema"] *= 0.65
            continue

        st["last_donor"] = best["j"]
        st["px_ema"] = best["px_eff"]
        st["py_ema"] = best["py_eff"]
        st["w_ema"] = 0.50 * st["w_ema"] + 0.50 * best["w_cur"]
        if st["w_ema"] <= 0.02:
            continue

        don = best["don"]
        sx = best["sx"]
        dx0, dy0, dy1 = best["dx0"], best["dy0"], best["dy1"]
        bx0, bx1, by0, by1 = best["bx0"], best["bx1"], best["by0"], best["by1"]
        m_roi = best["m_roi"]
        clean_don = best["clean_don"]
        eff_s = st["strength"] * float(repair_strength)

        alpha_y = (m_roi * eff_s).clamp(0.0, 1.0) * st["w_ema"] * clean_don
        band_y_full = best["band_y_full"]
        band_y_full[:, :, by0:by1, dx0 + bx0:dx0 + bx1] = (
            best["roi_d"] * (1.0 - alpha_y) + (best["w_y"] + best["d_y"]).clamp(0.0, 255.0) * alpha_y
        ).to(y_dtype)
        out_y[:, :, dy0:dy1, :] = torch.roll(band_y_full, -sx, dims=3)

        # Matching UV patch blend
        band_uv_full = torch.roll(out_uv[:, :, dy0 // 2:dy1 // 2, :], sx // 2, dims=3)
        strip_uv = _get_donor_gpu(st, best["j"], don, device, need_uv=True)["uv"]
        roi_uv = band_uv_full[:, :, by0 // 2:by1 // 2, (dx0 + bx0) // 2:(dx0 + bx1) // 2].float()
        m_uv = F.avg_pool2d(m_roi, 2, 2)
        clean_uv = F.avg_pool2d(clean_don, 2, 2)
        dx_uv = F.avg_pool2d(best["dx_m"], 2, 2) * 0.5
        dy_uv = F.avg_pool2d(best["dy_m"], 2, 2) * 0.5
        w_uv = warp_eye_to_roi(strip_uv, bx0 // 2, by0 // 2, dx_uv, dy_uv)
        W_h_uv = (m_uv < 0.08).float() * clean_uv
        d_uv = (gaussian_blur((roi_uv - w_uv) * W_h_uv, 22.0) / (gaussian_blur(W_h_uv, 22.0) + 1e-4)).clamp(-20.0, 20.0)
        alpha_uv = (m_uv * eff_s).clamp(0.0, 1.0) * st["w_ema"] * clean_uv
        band_uv_full[:, :, by0 // 2:by1 // 2, (dx0 + bx0) // 2:(dx0 + bx1) // 2] = (
            roi_uv * (1.0 - alpha_uv) + (w_uv + d_uv).clamp(0.0, 255.0) * alpha_uv
        ).to(uv_dtype)
        out_uv[:, :, dy0 // 2:dy1 // 2, :] = torch.roll(band_uv_full, -(sx // 2), dims=3)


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


def _resolve_eye_mapping_local(cam_set, lcrp, rcrp):
    c0x = float(cam_set["CAM_0"]["CamCenter"]["data"][0])
    c1x = float(cam_set["CAM_1"]["CamCenter"]["data"][0])
    if c0x > c1x:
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


def cmd_calibrate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = []
    for pat in args.inputs:
        matched = sorted(glob.glob(pat))
        inputs.extend(matched if matched else [pat])
    if not inputs:
        raise SystemExit("Nincs bemeneti fajl.")

    mp4s = [p for p in inputs if p.lower().endswith((".mp4", ".mov"))]
    jpgs = [p for p in inputs if p.lower().endswith((".jpg", ".jpeg"))]

    # Load camera serial + calibration from first available MP4 or JPG
    serial = args.serial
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
        if not serial:
            serial = str(meta.get("Slno") or meta.get("SerialNumber") or "GENERIC").strip()
        if meta.get("Cali"):
            cam_set = parse_opencv_yaml_text(meta["Cali"])
            sensor_size = [int(v) for v in cam_set["CAM_0"].get("StraightSrcImageSize", [3040, 3040])]
        w_j, h_j = probe_image_size(jpgs[0])
        eye_size = h_j

    if not serial:
        serial = "GENERIC"

    # Determine seed point (full SBS coordinates)
    if args.seed:
        seed_x, seed_y = [int(float(v)) for v in args.seed.split(",")]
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

    # Convert seed to 3000x3000 eye coords
    if seed_x >= ref_eye_size:
        damaged_eye = "right"
        cx_eye = (seed_x - ref_eye_size) * (eye_size / ref_eye_size)
    else:
        damaged_eye = "left"
        cx_eye = seed_x * (eye_size / ref_eye_size)
    cy_eye = seed_y * (eye_size / ref_eye_size)

    # Resolve camera key from eye
    if cam_set is not None:
        c0x = float(cam_set["CAM_0"]["CamCenter"]["data"][0])
        c1x = float(cam_set["CAM_1"]["CamCenter"]["data"][0])
        if damaged_eye == "right":
            cam_key = "CAM_0" if c0x > c1x else "CAM_1"
        else:
            cam_key = "CAM_1" if c0x > c1x else "CAM_0"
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
        per_mp4 = max(1, args.samples // len(mp4s))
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
    msum = float(peak_w.sum().item()) + 1e-6
    cy_loc = float((peak_w[0, 0] * (yy - ry0)).sum().item() / msum)
    cx_loc = float((peak_w[0, 0] * (xx - rx0)).sum().item() / msum)
    dist_c = torch.sqrt((xx - rx0 - cx_loc) ** 2 + (yy - ry0 - cy_loc) ** 2).view(1, 1, Hr, Wr)
    outer = dist_c > 235.0
    baseline = float(torch.quantile(smooth_raw[outer], 0.50).item()) if outer.any() else 0.15
    norm_mask = ((smooth_raw - baseline) / 0.34).clamp(0.0, 1.0)
    taper = ((255.0 - dist_c) / 55.0).clamp(0.0, 1.0)
    taper = taper * taper * (3.0 - 2.0 * taper)
    mask_2d = (gaussian_blur((norm_mask * taper).clamp(0.0, 1.0), 14.0) * taper * 1.15).clamp(0.0, 1.0)
    mask_np = mask_2d[0, 0].cpu().numpy()

    out_dir = args.out_dir or DEFAULT_MASKS_DIR
    os.makedirs(out_dir, exist_ok=True)
    mask_name = f"{serial}_{cam_key}.png"
    mask_path = os.path.join(out_dir, mask_name)

    if cam_set is not None:
        R_pose = None
        if not mp4s and jpgs:
            meta0 = read_jpg_metadata(jpgs[0])
            R_pose = _pose_rotation_matrix(meta0.get("PosePitchDegrees", 0.0), meta0.get("PoseRollDegrees", 0.0))
        sensor_t = sensor_mask_from_equirect_roi(mask_np, rx0, ry0, eye_size, cam_set[cam_key], sensor_size, device, R_pose=R_pose)
        sensor_np = sensor_t[0, 0].cpu().numpy()
        write_gray_png(mask_path, sensor_np)
        sy_i, sx_i = np.nonzero(sensor_np > 0.3)
        center_uv = [round(float(sx_i.mean()), 1), round(float(sy_i.mean()), 1)] if len(sx_i) else [0.0, 0.0]
        prof_sensor_size = sensor_size
    else:
        full_eq = np.zeros((eye_size, eye_size), dtype=np.float32)
        full_eq[ry0:ry1, rx0:rx1] = mask_np
        write_gray_png(mask_path, full_eq)
        center_uv = [round(rx0 + cx_loc, 1), round(ry0 + cy_loc, 1)]
        prof_sensor_size = [eye_size, eye_size]

    prof = {
        "serial": serial,
        "sensor_size": prof_sensor_size,
        "defects": [
            {
                "id": "spot_0",
                "cam_key": cam_key,
                "eye": damaged_eye,
                "mask_png": mask_name,
                "sensor_center_uv": center_uv,
                "strength": float(args.strength),
                "slope_reg": 0.04,
                "calibrated_from": [os.path.basename(p) for p in inputs],
            }
        ],
    }
    json_path = os.path.join(out_dir, f"{serial}_defect.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(prof, f, indent=2, ensure_ascii=False)

    # Save visual preview PNG
    ov = preview_roi.astype(np.float32).copy()
    ov[..., 0] = np.clip(ov[..., 0] * (1.0 - 0.5 * mask_np) + 255.0 * 0.5 * mask_np, 0, 255)
    ov[..., 1] *= (1.0 - 0.4 * mask_np)
    ov[..., 2] *= (1.0 - 0.4 * mask_np)
    prev_path = os.path.join(out_dir, f"{serial}_preview.png")
    write_rgb_image(prev_path, np.concatenate([preview_roi, ov.astype(np.uint8)], axis=1))
    print(f"Kesz! Profil: {json_path} | Maszk: {mask_path} | Elonezet: {prev_path}")
    print(f"  {used} minta atlagolva | sensor_center_uv={center_uv} | area>0.5={int((mask_np>0.5).sum())} px")


def cmd_repair_jpg(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
        serial = str(meta.get("Slno") or meta.get("SerialNumber") or "").strip()
        prof = load_defect_profile(serial, args.profile)
        if prof is None:
            print(f"Kihagyva (nincs profil a kamerahoz '{serial}'): {jp}")
            continue

        w, h = probe_image_size(jp)
        eye_w, eye_h = w // 2, h
        img = read_rgb_image(jp, w, h)
        out_img = img.copy()

        cam_set = parse_opencv_yaml_text(meta["Cali"]) if meta.get("Cali") else None
        R_pose = _pose_rotation_matrix(meta.get("PosePitchDegrees", 0.0), meta.get("PoseRollDegrees", 0.0)) if cam_set is not None else None
        sensor_size = prof.get("sensor_size", [3040, 3040])
        base_dir = prof["_base_dir"]

        for d in prof["defects"]:
            mask_path = os.path.join(base_dir, d["mask_png"])
            sensor_np = read_gray_png(mask_path, int(sensor_size[0]), int(sensor_size[1]))
            sensor_t = torch.from_numpy(sensor_np).unsqueeze(0).unsqueeze(0).to(device).float()
            damaged_eye = d.get("eye", "right")
            if cam_set is not None and d["cam_key"] in cam_set:
                mask_full = project_sensor_mask_to_equirect(sensor_t, eye_w, eye_h, cam_set[d["cam_key"]], R_pose=R_pose, device=device)
            else:
                mask_full = F.interpolate(sensor_t, size=(eye_h, eye_w), mode="bilinear", align_corners=False)[0, 0]

            # If explicit --seed given, shift mask centroid there directly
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
            strip_h_t = torch.from_numpy(img[ly0:ly1, x_base_h + lx0:x_base_h + lx1]).permute(2, 0, 1).unsqueeze(0).to(device).float()
            mask_t = mask_full[ry0:ry1, rx0:rx1].unsqueeze(0).unsqueeze(0)

            # Bounded auto-alignment for Vuze Studio/in-camera JPG convergence shifts
            if seed_override is None and cam_set is not None:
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
                alpha = (mask_t * float(d.get("strength", 1.15)) * float(args.strength)).clamp(0.0, 1.0)
                rep = (roi_d_t * (1.0 - alpha) + (wL + delta).clamp(0.0, 255.0) * alpha).clamp(0.0, 255.0)
                out_img[ry0:ry1, x_base_d + rx0:x_base_d + rx1] = rep[0].permute(1, 2, 0).byte().cpu().numpy()
                print(f"  {d.get('id', d['cam_key'])}: a={a:+.2f}, b={b:+.2f}, c={c:+.2f}, d0={d0:+.2f} px (ring_corr={ring_corr:.3f})")

        out_path = args.output or (os.path.splitext(jp)[0] + args.suffix + ".jpg")
        write_rgb_image(out_path, out_img, jpeg_q=args.quality)
        if exiftool:
            subprocess.run([exiftool, "-overwrite_original", "-TagsFromFile", jp, "-all:all", out_path], check=True)
        print(f"Mentve: {out_path}")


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
