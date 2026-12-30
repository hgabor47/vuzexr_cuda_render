import os
import sys
import platform
import gc
import re
import glob
import json
import math
import queue
import shutil
import struct
import tempfile
import argparse
import threading
import subprocess
from datetime import datetime, timezone
import numpy as np
import yaml
import torch
import torch.nn.functional as F
from vuze_lens_repair import (
    load_defect_profile,
    prepare_video_repair,
    track_video_4p_pass1,
    apply_frame_repair_4p,
    prepare_360_temporal_donors,
    apply_360_temporal_repair,
    read_gray_png,
    crop_sensor_mask_for_video,
    expand_360_sensor_mask,
    gaussian_blur,
    read_jpg_metadata,
    parse_opencv_yaml_text,
    probe_image_size,
    read_rgb_image,
    write_rgb_image,
    find_exiftool,
    project_sensor_mask_to_equirect_360,
    detect_jpg_is_360,
    detect_jpg_is_raw_dual,
    find_vuze_jp2_sibling,
    parse_crop_pair,
    repair_180_jpg_rgb,
    StereoVerticalFixer,
    estimate_image_wb_gains,
    estimate_video_wb_gains,
    apply_wb_gains_rgb,
    build_wb_yuv709_matrix,
    apply_wb_gains_yuv,
)


def extract_vuze_atoms(path): # cali, bmdt, crop es konfig atomok kinyerese
    atoms = {} # eredmeny szotar
    with open(path, "rb") as f: # binaris megnyitas
        f.seek(0, 2) # fajl vegere ugras
        end = f.tell() # teljes fajlmeret

        def scan(start, stop): # rekurziv mp4 box bejaras
            pos = start # aktualis pozicio
            while pos + 8 <= stop: # minimum 8 bajtos box fejlec
                f.seek(pos) # pozicionalas
                size, btype = struct.unpack(">I4s", f.read(8)) # meret es tipus
                hdr = 8 # alap fejlecmeret
                if size == 1: # 64 bites largesize
                    if pos + 16 > stop:
                        break
                    size = struct.unpack(">Q", f.read(8))[0] # valodi meret
                    hdr = 16 # kibovitett fejlecmeret
                elif size == 0: # fajl vegeig tarto box
                    size = stop - pos # hatralevo hossz
                if size < hdr: # serult box -> vegtelen ciklus elleni vedelem
                    break
                box_end = min(pos + size, stop) # tulolvasas elleni hatarolas
                name = btype.decode("ascii", errors="replace") # olvashato nev
                if name in ("moov", "udta"): # cel kontener boxok
                    scan(pos + hdr, box_end) # belepes
                elif name in ("cali", "bmdt", "scfg", "pmod", "rcrp", "lcrp", "slno", "modl", "vdoc"): # cel atomok
                    payload_len = box_end - (pos + hdr)
                    if payload_len > 0:
                        f.seek(pos + hdr) # payload eleje
                        atoms[name] = f.read(payload_len) # payload tarolasa
                pos = box_end # kovetkezo atom

        scan(0, end) # bejaras inditasa
    return atoms # kinyert atomok visszaadasa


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


def parse_opencv_yaml(raw_bytes): # OpenCV YAML (!!opencv-matrix) beolvasas
    txt = raw_bytes.decode("utf-8", errors="ignore") # dekodolas
    txt = re.sub(r"^%YAML:.*$", "", txt, flags=re.MULTILINE) # YAML direktiva torlese
    txt = txt.replace("!!opencv-matrix", "") # egyedi tag eltavolitasa
    data = yaml.safe_load(txt) # standard yaml parse
    return _normalize_vuze_cam_set(data) # CAM_0 es CAM_1 szotar


def _parse_bmdt_imu_fallback(bmdt_bytes): # heurisztikus 0x22 IMU keresés (nem TLV teszt/sérült fájlhoz)
    pat = b"\x22\x00\x00\x00"
    candidates = []
    pos = 0
    n = len(bmdt_bytes)
    while True:
        pos = bmdt_bytes.find(pat, pos)
        if pos < 0 or pos + 36 > n:
            break
        rec_type, ts, ax, ay, az, gx, gy, gz = struct.unpack_from("<IQ6f", bmdt_bytes, pos)
        if (
            ts < 10**12
            and math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)
            and math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gz)
        ):
            acc_norm = math.sqrt(ax * ax + ay * ay + az * az)
            max_g = max(abs(gx), abs(gy), abs(gz))
            if 0.2 < acc_norm < 8.0 and max_g < 2000.0:
                candidates.append((ts, gx, gy, gz, ax, ay, az))
                pos += 36
                continue
        pos += 4

    if len(candidates) < 2:
        raise ValueError("Nem talalhato elegendo ervenyes IMU minta a bmdt atomban.")

    start_idx = None
    for i in range(len(candidates) - 1):
        delta = candidates[i + 1][0] - candidates[i][0]
        if 0 < delta <= 5_000_000:
            start_idx = i
            break
    if start_idx is None:
        raise ValueError("Nem talalhato elegendo ervenyes IMU minta a bmdt atomban.")

    ts_list, gyro_list, acc_list = [], [], []
    last_ts = -1
    for ts, gx, gy, gz, ax, ay, az in candidates[start_idx:]:
        if ts > last_ts:
            ts_list.append(ts)
            gyro_list.append([gx, gy, gz])
            acc_list.append([ax, ay, az])
            last_ts = ts

    if len(ts_list) < 2:
        raise ValueError("Nem talalhato elegendo ervenyes IMU minta a bmdt atomban.")

    ts_arr = np.array(ts_list, dtype=np.float64)
    dts = np.diff(ts_arr)
    t = (ts_arr - ts_arr[0]) * 1e-6 if ts_arr[0] > 1_000_000 else ts_arr * 1e-6
    gyro = np.array(gyro_list, dtype=np.float64)
    acc = np.array(acc_list, dtype=np.float64)
    print(
        f"IMU kinyerve (fallback): {len(t)} minta ({t[-1] - t[0]:.2f} mp, "
        f"median dt={np.median(dts):.1f} us, max dt={np.max(dts) * 1e-3:.2f} ms)"
    )
    return {
        "t": t,
        "gyro": gyro,
        "acc": acc,
        "iso_med": None,
        "shutter_ms": None,
        "temp_range": None,
        "cam_frames": 0,
        "cam_t": None,
        "cam_shutter_ms": None,
    }


def parse_bmdt(bmdt_bytes): # bájtpontos TLV parser a Vuze XR bmdt atomhoz (IMU, ISO, shutter, WB, hőmérséklet)
    ts_list, gyro_list, acc_list = [], [], []
    isos, shutters, temps = [], [], []
    cam_ts_list, cam_shut_ms_list, cam_iso_list = [], [], []
    ai_dn_ts_list, ai_dn_sigma_list, ai_dn_alpha_list = [], [], []
    cam_frames = 0
    last_ts = -1
    last_cam_ts = -1
    pos = 0
    n = len(bmdt_bytes)

    while pos + 4 <= n:
        length, rtype, rch = struct.unpack_from("<HBB", bmdt_bytes, pos)
        rec_end = pos + 2 + length
        if length < 2 or rec_end > n:
            break
        if rtype == 0 and length >= 34: # 500 Hz IMU
            ts, ax, ay, az, gx, gy, gz = struct.unpack_from("<Q6f", bmdt_bytes, pos + 4)
            if (
                ts < 10**12
                and ts > last_ts
                and math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)
                and math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gz)
            ):
                acc_norm = math.sqrt(ax * ax + ay * ay + az * az)
                max_g = max(abs(gx), abs(gy), abs(gz))
                if 0.2 < acc_norm < 8.0 and max_g < 2000.0:
                    ts_list.append(ts)
                    gyro_list.append([gx, gy, gz]) # deg/s
                    acc_list.append([ax, ay, az]) # g
                    last_ts = ts
        elif rtype == 2 and length >= 32: # 30 Hz kepkocka metaadat (mindket lencsere)
            ts_f, shut, fper, wr, wg, wb, iso = struct.unpack_from("<Q2f3IH", bmdt_bytes, pos + 4)
            if math.isfinite(shut) and shut > 0.0:
                shutters.append(shut)
            if iso > 0:
                isos.append(iso)
            if rch == 0:
                cam_frames += 1
                if math.isfinite(shut) and shut > 0.0 and ts_f > last_cam_ts:
                    cam_ts_list.append(ts_f * 1e-6)
                    cam_shut_ms_list.append(shut * 1000.0)
                    cam_iso_list.append(float(iso) if iso > 0 else 0.0)
                    last_cam_ts = ts_f
        elif rtype == 3 and length >= 14: # 1 Hz kamera homerseklet
            ts_t, temp = struct.unpack_from("<Qf", bmdt_bytes, pos + 4)
            if math.isfinite(temp):
                temps.append(temp)
        elif rtype == 10 and length >= 18: # 30 Hz FastDVDnet AI denoise log (ts_us, sigma, alpha)
            ts_d, sig_d, alp_d = struct.unpack_from("<Q2f", bmdt_bytes, pos + 4)
            if ts_d < 10**12 and math.isfinite(sig_d) and math.isfinite(alp_d):
                ai_dn_ts_list.append(ts_d * 1e-6)
                ai_dn_sigma_list.append(float(sig_d))
                ai_dn_alpha_list.append(float(alp_d))
        pos = rec_end

    if len(ts_list) < 2:
        return _parse_bmdt_imu_fallback(bmdt_bytes)

    ts_arr = np.array(ts_list, dtype=np.float64)
    dts = np.diff(ts_arr)
    # Abszolut hardveres orajel (kozös a type=2 kepkocka idobelyegekkel)
    t = ts_arr * 1e-6
    gyro = np.array(gyro_list, dtype=np.float64)
    acc = np.array(acc_list, dtype=np.float64)
    iso_med = float(np.median(isos)) if isos else None
    iso_min = float(min(isos)) if isos else None
    iso_max = float(max(isos)) if isos else None
    shutter_ms = float(np.median(shutters)) * 1000.0 if shutters else None
    temp_range = (float(min(temps)), float(max(temps))) if temps else None

    extras = []
    if iso_med is not None:
        extras.append(f"ISO~{iso_med:.0f}")
    if shutter_ms is not None:
        extras.append(f"shutter={shutter_ms:.1f} ms")
    if temp_range is not None:
        extras.append(f"temp={temp_range[0]:.1f}..{temp_range[1]:.1f} C")
    extra_str = (" | " + ", ".join(extras)) if extras else ""
    print(
        f"bmdt TLV kinyerve: {len(t)} IMU ({t[-1] - t[0]:.2f} mp, "
        f"median dt={np.median(dts):.1f} us, max dt={np.max(dts) * 1e-3:.2f} ms){extra_str}"
    )
    return {
        "t": t,
        "gyro": gyro,
        "acc": acc,
        "iso_med": iso_med,
        "iso_min": iso_min,
        "iso_max": iso_max,
        "shutter_ms": shutter_ms,
        "temp_range": temp_range,
        "cam_frames": cam_frames,
        "cam_t": np.array(cam_ts_list, dtype=np.float64) if cam_ts_list else None,
        "cam_shutter_ms": np.array(cam_shut_ms_list, dtype=np.float64) if cam_shut_ms_list else None,
        "cam_iso": np.array(cam_iso_list, dtype=np.float64) if cam_iso_list else None,
        "ai_denoise": (
            np.column_stack([ai_dn_ts_list, ai_dn_sigma_list, ai_dn_alpha_list])
            if ai_dn_ts_list
            else None
        ),
    }


def build_stabilized_bmdt(raw_bmdt_bytes, bmdt_info, stab_mats, n_frames, fps, imu_map="-y,x,z", ai_denoise_log=None):
    """
    Build a Vuze XR-compatible moov/udta/bmdt payload for stabilized output MP4:
    - Keeps valid rtype=2 (30 Hz ISO, shutter, fper, camera AWB wr/wg/wb) verbatim.
    - Keeps valid rtype=3 (1 Hz camera temperature) verbatim.
    - Replaces 500 Hz rtype=0 with 30 Hz anti-aliased acceleration rotated into the
      stabilized camera frame (preserving ~1 g magnitude and linear G-shake) with zeroed gyro.
    Returns (bytes_bmdt, g_stats).
    """
    records = []
    pos = 0
    n = len(raw_bmdt_bytes)
    while pos + 4 <= n:
        length, rtype, _rch = struct.unpack_from("<HBB", raw_bmdt_bytes, pos)
        rec_end = pos + 2 + length
        if length < 2 or rec_end > n:
            break
        if rtype == 2 and length >= 32:
            ts_f, shut, _fper, _wr, _wg, _wb, _iso = struct.unpack_from("<Q2f3IH", raw_bmdt_bytes, pos + 4)
            if ts_f < 10**12 and math.isfinite(shut):
                records.append((int(ts_f), 2, raw_bmdt_bytes[pos:rec_end]))
        elif rtype == 3 and length >= 14:
            ts_t, temp = struct.unpack_from("<Qf", raw_bmdt_bytes, pos + 4)
            if ts_t < 10**12 and math.isfinite(temp):
                records.append((int(ts_t), 3, raw_bmdt_bytes[pos:rec_end]))
        pos = rec_end

    g_stats = None
    t_imu = bmdt_info.get("t") if bmdt_info is not None else None
    acc_raw = bmdt_info.get("acc") if bmdt_info is not None else None
    if t_imu is not None and acc_raw is not None and len(t_imu) >= 2 and n_frames > 0 and fps > 0:
        t0 = float(t_imu[0])
        # Orthogonal map: v_cam = v_imu @ A_map, exact inverse: v_imu = v_cam @ A_map.T
        A_map = map_imu_axes(np.eye(3, dtype=np.float64), imu_map)
        a_cam_all = map_imu_axes(np.asarray(acc_raw, dtype=np.float64), imu_map)
        half_win = 0.5 / float(fps)
        n_mats = len(stab_mats) if stab_mats else 0
        a_stab_cam = np.zeros((n_frames, 3), dtype=np.float64)
        last_ts_us = -1

        for i in range(n_frames):
            t_f = t0 + i / float(fps)
            lo = int(np.searchsorted(t_imu, t_f - half_win, side="left"))
            hi = int(np.searchsorted(t_imu, t_f + half_win, side="right"))
            if hi > lo:
                a_win = a_cam_all[lo:hi].mean(axis=0)
            else:
                idx_n = min(max(lo, 0), len(t_imu) - 1)
                a_win = a_cam_all[idx_n]
            if n_mats > 0:
                Rm = np.asarray(stab_mats[min(i, n_mats - 1)], dtype=np.float64)
                a_stab_cam[i] = Rm.T @ a_win
            else:
                a_stab_cam[i] = a_win

        a_lin = a_stab_cam - np.median(a_stab_cam, axis=0, keepdims=True)
        g_mag = np.linalg.norm(a_lin, axis=1)
        g_stats = {
            "g_rms": float(np.sqrt(np.mean(g_mag * g_mag))),
            "g_peak": float(np.max(g_mag)),
        }

        a_stab_imu = a_stab_cam @ A_map.T
        for i in range(n_frames):
            ts_us = int(round((t0 + i / float(fps)) * 1e6))
            if ts_us <= last_ts_us:
                ts_us = last_ts_us + 1
            last_ts_us = ts_us
            ax, ay, az = float(a_stab_imu[i, 0]), float(a_stab_imu[i, 1]), float(a_stab_imu[i, 2])
            rec = struct.pack("<HBBQ6f", 34, 0, 0, ts_us, ax, ay, az, 0.0, 0.0, 0.0)
            records.append((ts_us, 0, rec))

    if ai_denoise_log and fps > 0:
        t0_dn = float(t_imu[0]) if (t_imu is not None and len(t_imu) > 0) else 0.0
        for f_idx, sig_d, alp_d in ai_denoise_log:
            ts_us = int(round((t0_dn + int(f_idx) / float(fps)) * 1e6))
            rec = struct.pack("<HBBQ2f", 18, 10, 0, ts_us, float(sig_d), float(alp_d))
            records.append((ts_us, 10, rec))

    records.sort(key=lambda r: (r[0], r[1]))
    out_bytes = b"".join(r[2] for r in records)
    return out_bytes, g_stats


def build_telemetry_vdoc(imu_map="-y,x,z", fps=30.0, has_r10=False):
    """Build self-documenting UTF-8 JSON schema for moov/udta/vdoc alongside bmdt."""
    doc = {
        "format": "VuzeXR-bmdt-TLV-stabilized-v1",
        "endian": "little",
        "record_hdr": "<HBB (length, rtype, ch); record_size = 2 + length",
        "r0": "<Q6f (ts_us, ax, ay, az [g, stabilized frame], gx=0, gy=0, gz=0) @ ~30Hz",
        "r2": "<Q2f3IH (ts_us, shutter_s, fper_s, wr, wg, wb, iso) @ ~30Hz (ch 0 & 1)",
        "r3": "<Qf (ts_us, temp_C) @ ~1Hz",
        "imu_map": str(imu_map),
        "source_fps": round(float(fps), 3),
        "other_udta_atoms": ["slno (camera serial ASCII)", "scfg (180 or 360 ASCII)"],
        "spec_url": "https://github.com/hgabor47/vuzexr_cuda_render",
    }
    if has_r10:
        doc["r10"] = "<Q2f (ts_us, fastdvdnet_sigma, fastdvdnet_alpha) @ ~30Hz (0 = skipped/bright)"
    return json.dumps(doc, indent=2).encode("utf-8")


def parse_bmdt_imu(bmdt_bytes): # kompatibilitasi wrapper (t, gyro, acc)
    info = parse_bmdt(bmdt_bytes)
    return info["t"], info["gyro"], info["acc"]


def quat_mul(q1, q2): # Hamilton kvaternio szorzas [w, x, y, z]
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_to_mat(q): # kvaternio -> 3x3 forgatasi matrix
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float32)


def map_imu_axes(vec, axis_map="-y,x,z"): # IMU tengelyek lekepezese kamera koord-rendszerre (+X jobb, +Y le, +Z elore)
    idx_map = {"x": 0, "y": 1, "z": 2}
    parts = [p.strip().lower() for p in axis_map.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Hibas imu-map formatum: {axis_map!r}")
    out = np.zeros_like(vec)
    for i, p in enumerate(parts):
        sign = -1.0 if p.startswith("-") else 1.0
        ax = idx_map[p.lstrip("+-")]
        out[:, i] = sign * vec[:, ax]
    return out


def slerp_quats_at_times(t_imu, quats, frame_times): # SLERP / normalizalt LERP interpolacio kepkocka idobelyegekre
    n_imu = len(t_imu)
    n_frames = len(frame_times)
    out = np.empty((n_frames, 4), dtype=np.float64)
    i1_arr = np.clip(np.searchsorted(t_imu, frame_times), 1, n_imu - 1)
    i0_arr = i1_arr - 1
    for k in range(n_frames):
        i0 = int(i0_arr[k])
        i1 = int(i1_arr[k])
        dt = max(t_imu[i1] - t_imu[i0], 1e-9)
        alpha = (frame_times[k] - t_imu[i0]) / dt
        if alpha <= 0.0:
            out[k] = quats[i0]
            continue
        if alpha >= 1.0:
            out[k] = quats[i1]
            continue
        w0, x0, y0, z0 = quats[i0]
        w1, x1, y1, z1 = quats[i1]
        dot = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
        if dot < 0.0:
            w1, x1, y1, z1 = -w1, -x1, -y1, -z1
            dot = -dot
        if dot > 0.9995: # kozel azonos -> normalizalt linearis interpolacio
            w = w0 + alpha * (w1 - w0)
            x = x0 + alpha * (x1 - x0)
            y = y0 + alpha * (y1 - y0)
            z = z0 + alpha * (z1 - z0)
        else:
            if dot > 1.0:
                dot = 1.0
            theta = math.acos(dot)
            sin_t = math.sin(theta)
            s0 = math.sin((1.0 - alpha) * theta) / sin_t
            s1 = math.sin(alpha * theta) / sin_t
            w = s0 * w0 + s1 * w1
            x = s0 * x0 + s1 * x1
            y = s0 * y0 + s1 * y1
            z = s0 * z0 + s1 * z1
        inv_n = 1.0 / (math.sqrt(w * w + x * x + y * y + z * z) + 1e-12)
        out[k, 0] = w * inv_n
        out[k, 1] = x * inv_n
        out[k, 2] = y * inv_n
        out[k, 3] = z * inv_n
    return out


def gaussian_smooth_quats(quats, fps, smooth_sec): # zero-fazisu (oda-vissza) Gauss simitas kvaterniokon
    q = np.copy(quats)
    for i in range(1, len(q)): # elojel folytonossag (antipodalis ugrasok kiszurese)
        if np.dot(q[i - 1], q[i]) < 0.0:
            q[i] = -q[i]
    sigma = max(smooth_sec * fps * 0.5, 0.5) # Gauss szoras kepkockaban
    rad = max(int(round(3.0 * sigma)), 1) # ablak felszelessege
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (x / sigma) ** 2)
    kern /= kern.sum()
    out = np.zeros_like(q)
    for c in range(4):
        padded = np.pad(q[:, c], (rad, rad), mode="edge")
        out[:, c] = np.convolve(padded, kern, mode="valid")
    norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    return out / norms


def level_quat_horizon(q): # roll kiszedese a vilag +Y (lefele) tengelyhez, szingularitas-vedelemmel
    R = quat_to_mat(q).astype(np.float64) # kamera -> vilag forgatas
    fwd = R[:, 2] # kamera elore (+Z) iranya a vilagban
    fwd_n = fwd / (np.linalg.norm(fwd) + 1e-12)
    down = np.array([0.0, 1.0, 0.0], dtype=np.float64) # vilag lefele (+Y)
    right = np.cross(down, fwd_n) # vizszintes jobb tengely
    rn = float(np.linalg.norm(right))
    if rn < 1e-4: # majdnem pontosan fel/le nezes -> kamera sajat jobb tengelyenek vetitese
        cam_right = R[:, 0]
        right = cam_right - np.dot(cam_right, fwd_n) * fwd_n
        rn2 = float(np.linalg.norm(right))
        if rn2 < 1e-6:
            fallback = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            right = fallback - np.dot(fallback, fwd_n) * fwd_n
            rn2 = float(np.linalg.norm(right))
        right /= (rn2 + 1e-12)
    else:
        right /= rn
    true_down = np.cross(fwd_n, right) # meroleges lefele tengely (pitch megmarad, roll = 0)
    true_down /= (np.linalg.norm(true_down) + 1e-12)
    return np.column_stack([right, true_down, fwd_n]).astype(np.float32) # horizontzart matrix


def build_north_ref_matrix(q0): # 360 North Lock: fix kezdo eszaki irany (yaw) es tokeletes vizszint (pitch=0, roll=0)
    R0 = quat_to_mat(q0).astype(np.float64)
    fwd0 = np.array([R0[0, 2], 0.0, R0[2, 2]], dtype=np.float64)
    fn = float(np.linalg.norm(fwd0))
    if fn < 1e-4: # ha pontosan fel/le nezo pozicioban indult
        fwd0 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        fwd0 /= fn
    down = np.array([0.0, 1.0, 0.0], dtype=np.float64) # vilag lefele (+Y)
    right0 = np.cross(down, fwd0)
    right0 /= (np.linalg.norm(right0) + 1e-12)
    return np.column_stack([right0, down, fwd0]).astype(np.float32)


def estimate_zupt_gyro_bias(t_imu, g_cam, a_cam): # nyugalmi ablakos (ZUPT) dinamikus giroszkop bias kovetes
    n = len(t_imu)
    if n < 30:
        return np.zeros_like(g_cam), 0.0
    med_dt = float(np.median(np.diff(t_imu)))
    win = max(int(round(0.4 / max(med_dt, 1e-4))), 15)
    if n < win:
        return np.zeros_like(g_cam), 0.0

    cs_g = np.vstack([np.zeros((1, 3), dtype=np.float64), np.cumsum(g_cam, axis=0)])
    cs_g2 = np.vstack([np.zeros((1, 3), dtype=np.float64), np.cumsum(g_cam * g_cam, axis=0)])
    i0 = np.clip(np.arange(n) - win // 2, 0, n)
    i1 = np.clip(i0 + win, 1, n)
    cnt1 = (i1 - i0).astype(np.float64)
    cnt = cnt1[:, None]
    mean_g = (cs_g[i1] - cs_g[i0]) / cnt
    var_g = np.maximum((cs_g2[i1] - cs_g2[i0]) / cnt - mean_g * mean_g, 0.0)
    std_g = np.sqrt(var_g.sum(axis=1))

    a_norm = np.linalg.norm(a_cam, axis=1)
    cs_a = np.concatenate([[0.0], np.cumsum(a_norm)])
    cs_a2 = np.concatenate([[0.0], np.cumsum(a_norm * a_norm)])
    mean_a = (cs_a[i1] - cs_a[i0]) / cnt1
    std_a = np.sqrt(np.maximum((cs_a2[i1] - cs_a2[i0]) / cnt1 - mean_a * mean_a, 0.0))

    still = (
        (std_g < math.radians(0.35))
        & (np.linalg.norm(mean_g, axis=1) < math.radians(2.5))
        & (std_a < 0.025)
        & (np.abs(mean_a - 1.0) < 0.08)
    )
    if int(still.sum()) < win:
        return np.zeros_like(g_cam), 0.0

    idx_s = np.nonzero(still)[0]
    all_idx = np.arange(n)
    bias = np.empty_like(g_cam)
    sigma = min(max(1.0 / max(med_dt, 1e-4), 1.0), max(n // 4, 1))
    rad = max(int(round(3.0 * sigma)), 1)
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / sigma) ** 2)
    kern /= kern.sum()
    for c in range(3):
        interp_c = np.interp(all_idx, idx_s, mean_g[idx_s, c])
        padded = np.pad(interp_c, (rad, rad), mode="edge")
        bias[:, c] = np.convolve(padded, kern, mode="valid")
    return bias, float(still.mean())


def build_frame_shutter_ms(bmdt_info, n_frames, fps): # kepkockankenti simitott zarido (ms) a bmdt atombol
    cam_t = bmdt_info.get("cam_t")
    cam_sh = bmdt_info.get("cam_shutter_ms")
    if cam_t is not None and cam_sh is not None and len(cam_t) >= 2:
        t_f = np.arange(n_frames, dtype=np.float64) / fps
        sh = np.interp(t_f, cam_t, cam_sh)
        if n_frames >= 7:
            sigma = 3.0
            rad = int(round(3.0 * sigma))
            kx = np.arange(-rad, rad + 1, dtype=np.float64)
            kern = np.exp(-0.5 * (kx / sigma) ** 2)
            kern /= kern.sum()
            sh = np.convolve(np.pad(sh, (rad, rad), mode="edge"), kern, mode="valid")
        return sh
    fallback = float(bmdt_info["shutter_ms"]) if bmdt_info.get("shutter_ms") is not None else 15.0
    return np.full(n_frames, fallback, dtype=np.float64)


def build_frame_iso(bmdt_info, n_frames, fps): # kepkockankenti simitott ISO ertek a bmdt atombol
    if bmdt_info is None:
        return None
    cam_t = bmdt_info.get("cam_t")
    cam_iso = bmdt_info.get("cam_iso")
    if cam_t is not None and cam_iso is not None and len(cam_t) >= 2:
        valid = cam_iso > 0.0
        if np.count_nonzero(valid) >= 2:
            t_f = np.arange(n_frames, dtype=np.float64) / fps
            iso_arr = np.interp(t_f, cam_t[valid], cam_iso[valid])
            if n_frames >= 7:
                sigma = 3.0
                rad = int(round(3.0 * sigma))
                kx = np.arange(-rad, rad + 1, dtype=np.float64)
                kern = np.exp(-0.5 * (kx / sigma) ** 2)
                kern /= kern.sum()
                iso_arr = np.convolve(np.pad(iso_arr, (rad, rad), mode="edge"), kern, mode="valid")
            return iso_arr
    if bmdt_info.get("iso_med") is not None:
        return np.full(n_frames, float(bmdt_info["iso_med"]), dtype=np.float64)
    return None


def resolve_auto_mahony_gains(t_imu, gyro, acc, imu_map, kp_arg, ki_arg): # mozgas-adaptiv Mahony PI erositesek
    if kp_arg is not None and ki_arg is not None:
        return float(kp_arg), float(ki_arg)
    g_cam = map_imu_axes(np.deg2rad(gyro), imu_map)
    g_norm = np.linalg.norm(g_cam, axis=1)
    a_dev = np.abs(np.linalg.norm(acc, axis=1) - 1.0)
    move_frac = float(((g_norm > math.radians(8.0)) | (a_dev > 0.04)).mean())
    if move_frac > 0.25:
        auto_kp, auto_ki, scene = 0.05, 0.01, "mozgo/setalos"
    else:
        auto_kp, auto_ki, scene = 0.15, 0.02, "nyugodt/allo"
    kp_eff = auto_kp if kp_arg is None else float(kp_arg)
    ki_eff = auto_ki if ki_arg is None else float(ki_arg)
    print(
        f"Auto Mahony ({scene}, mozgas={100.0 * move_frac:.1f}%): "
        f"kp={kp_eff:.2f}{' (kezi)' if kp_arg is not None else ' (auto)'}, "
        f"ki={ki_eff:.2f}{' (kezi)' if ki_arg is not None else ' (auto)'}"
    )
    return kp_eff, ki_eff


def _safe_corr(a, b):
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    c = float(np.corrcoef(a, b)[0, 1])
    return c if math.isfinite(c) else 0.0


def resolve_auto_sync_ms(mp4_path, stream_idx, bmdt_info, n_frames, fps, imu_map, gyro_scale, sync_ms_arg): # dinamikus bmdt zarido alapu sync + optikai T_base
    if sync_ms_arg is not None:
        val = float(sync_ms_arg)
        print(f"Szinkron (kezi): sync_ms={val:+.1f} ms")
        return np.full(n_frames, val, dtype=np.float64)

    shut_ms = build_frame_shutter_ms(bmdt_info, n_frames, fps)
    t_imu, gyro = bmdt_info["t"], bmdt_info["gyro"]
    t_base = 27.5
    mode_label = "fizikai"

    if n_frames >= 60:
        g_cam = map_imu_axes(np.deg2rad(gyro), imu_map) * gyro_scale
        g_xy = np.hypot(g_cam[:, 0], g_cam[:, 1])
        # Legmozgalmasabb 8 masodperces ablak keresese (1 mp margo nelkul)
        win_sec = min(8.0, max(3.0, (n_frames / fps) - 2.0))
        n_win = min(int(round(win_sec * fps)), max(n_frames - 2, 1))
        margin = min(int(round(fps)), max((n_frames - n_win) // 4, 0))
        max_f0 = max(margin, n_frames - n_win - margin)
        t_frame_mid = (np.arange(n_frames, dtype=np.float64) + 0.5) / fps
        g_xy_f = np.interp(t_frame_mid, t_imu, g_xy)
        cs = np.concatenate([[0.0], np.cumsum(g_xy_f)])
        if max_f0 >= margin and n_win >= 30:
            win_means = (cs[margin + n_win:max_f0 + n_win + 1] - cs[margin:max_f0 + 1]) / n_win
            if len(win_means) > 0:
                best_i = int(np.argmax(win_means))
                f0 = margin + best_i
                best_w = float(win_means[best_i])
                if best_w > math.radians(5.0):
                    f1 = f0 + n_win - 1
                    try:
                        cmd = [
                            "ffmpeg", "-v", "error", "-i", mp4_path,
                            "-map", f"0:v:{stream_idx}",
                            "-vf", f"select=between(n\\,{f0}\\,{f1}),setpts=N/FRAME_RATE/TB,scale=360:360",
                            "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-",
                        ]
                        raw = subprocess.check_output(cmd)
                        n_dec = len(raw) // (360 * 360)
                        if n_dec >= 30:
                            frames = np.frombuffer(raw[:n_dec * 360 * 360], dtype=np.uint8).reshape(n_dec, 360, 360).astype(np.float32)
                            c = frames[:, 90:270, 90:270]
                            c = c - c.mean(axis=(1, 2), keepdims=True)
                            hw = np.hanning(180)[:, None] * np.hanning(180)[None, :]
                            F_arr = np.fft.rfft2(c * hw)
                            dx_v = np.empty(n_dec - 1, dtype=np.float64)
                            dy_v = np.empty(n_dec - 1, dtype=np.float64)
                            for k in range(n_dec - 1):
                                R = F_arr[k + 1] * np.conj(F_arr[k])
                                R /= (np.abs(R) + 1e-6)
                                cc = np.fft.fftshift(np.fft.irfft2(R, s=(180, 180)))
                                py, px = np.unravel_index(np.argmax(cc), cc.shape)
                                if 1 <= px < 179 and 1 <= py < 179:
                                    sx = 0.5 * (cc[py, px - 1] - cc[py, px + 1]) / (cc[py, px - 1] - 2.0 * cc[py, px] + cc[py, px + 1] + 1e-9)
                                    sy = 0.5 * (cc[py - 1, px] - cc[py + 1, px]) / (cc[py - 1, px] - 2.0 * cc[py, px] + cc[py + 1, px] + 1e-9)
                                else:
                                    sx = sy = 0.0
                                dx_v[k] = (px - 90) + sx
                                dy_v[k] = (py - 90) + sy

                            t_mid = (np.arange(f0, f0 + n_dec - 1, dtype=np.float64) + 0.5) / fps
                            shut_mid = 0.5 * (shut_ms[f0:f0 + n_dec - 1] + shut_ms[f0 + 1:f0 + n_dec])
                            best_tb, best_sc = t_base, -1.0
                            for tb in np.arange(10.0, 45.5, 0.5):
                                t_q = t_mid + (tb - 0.5 * shut_mid) * 1e-3
                                gy_i = np.interp(t_q, t_imu, g_cam[:, 1])
                                gx_i = np.interp(t_q, t_imu, g_cam[:, 0])
                                sc = 0.5 * (abs(_safe_corr(dx_v, gy_i)) + abs(_safe_corr(dy_v, gx_i)))
                                if sc > best_sc:
                                    best_sc = sc
                                    best_tb = float(tb)
                            if best_sc > 0.80:
                                t_base = float(np.clip(best_tb, 12.0, 42.0))
                                mode_label = f"optikai, corr={best_sc:.3f}"
                    except (subprocess.CalledProcessError, OSError, ValueError):
                        pass

    sync_arr = t_base - 0.5 * shut_ms
    print(
        f"Auto szinkron (T_base={t_base:.1f} ms [{mode_label}]): "
        f"sync_ms=[{sync_arr.min():+.1f}..{sync_arr.max():+.1f}] ms "
        f"(shutter=[{shut_ms.min():.1f}..{shut_ms.max():.1f}] ms)"
    )
    return sync_arr


def compute_stab_matrices(
    t_imu,
    gyro,
    acc,
    n_frames,
    fps,
    mode,
    smooth_sec=0.8,
    imu_map="-y,x,z",
    sync_ms=12.0,
    gyro_scale=1.0,
    kp=0.15,
    ki=0.02,
    rs_ms=0.0,
    northlock=False,
): # Mahony PI fuzio + SLERP + zero-fazisu Gauss + 360 North Lock + opcionalis rolling shutter LUT
    if mode not in ("none", "shake", "horizon", "both"):
        raise ValueError(f"Ismeretlen stabilizacio mod: {mode!r}")
    if mode == "none" and rs_ms == 0.0:
        return [np.eye(3, dtype=np.float32) for _ in range(n_frames)], None

    # A bmdt giro deg/s-ban van -> rad/s konverzio + finomhangolo szorzo
    g_cam = map_imu_axes(np.deg2rad(gyro), imu_map) * gyro_scale
    a_cam = map_imu_axes(acc, imu_map) # gyorsulas kamera tengelyeken (g)

    if northlock and mode != "none":
        g_bias, still_frac = estimate_zupt_gyro_bias(t_imu, g_cam, a_cam)
        if still_frac > 0.0:
            g_cam = g_cam - g_bias
            by_deg = np.rad2deg(g_bias[:, 1])
            print(
                f"ZUPT giro bias: {100.0 * still_frac:.1f}% nyugalmi, "
                f"by=[{by_deg.min():+.3f}..{by_deg.max():+.3f}] deg/s"
            )

    # Kezdo gravitacio igazitas: a MEMS gyorsulasmero a sajatgyorsulast (felfele = -Y) meri nyugalmi allapotban
    a0 = a_cam[:min(50, len(a_cam))].mean(axis=0)
    a0 /= (np.linalg.norm(a0) + 1e-12)
    up_w = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    v = np.cross(a0, up_w)
    c = float(np.clip(np.dot(a0, up_w), -1.0, 1.0))
    if c > 0.999999:
        qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
    elif c < -0.999999:
        qw, qx, qy, qz = 0.0, 0.0, 0.0, 1.0
    else:
        qw, qx, qy, qz = 1.0 + c, float(v[0]), float(v[1]), float(v[2])
        inv_n = 1.0 / math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        qw *= inv_n
        qx *= inv_n
        qy *= inv_n
        qz *= inv_n

    n_imu = len(t_imu)
    quats = np.empty((n_imu, 4), dtype=np.float64)
    quats[0] = (qw, qx, qy, qz)

    # Gyorsulasmero enyhe zero-fazisu Gauss alulatereszto szurese (~0.05 s) a nagyfrekvencias vibraciok ellen
    med_dt = float(np.median(np.diff(t_imu))) if n_imu > 1 else 0.002
    a_sigma = max(0.05 / max(med_dt, 1e-4), 1.0)
    a_rad = max(int(round(3.0 * a_sigma)), 1)
    ak_x = np.arange(-a_rad, a_rad + 1, dtype=np.float64)
    ak = np.exp(-0.5 * (ak_x / a_sigma) ** 2)
    ak /= ak.sum()
    a_filt = np.empty_like(a_cam)
    for c_idx in range(3):
        a_pad = np.pad(a_cam[:, c_idx], (a_rad, a_rad), mode="edge")
        a_filt[:, c_idx] = np.convolve(a_pad, ak, mode="valid")

    # Skalar Python loop a gyors 500 Hz-es Mahony PI szenzorfuziohoz
    t_list = t_imu.tolist()
    gx_list = g_cam[:, 0].tolist()
    gy_list = g_cam[:, 1].tolist()
    gz_list = g_cam[:, 2].tolist()
    ax_list = a_cam[:, 0].tolist()
    ay_list = a_cam[:, 1].tolist()
    az_list = a_cam[:, 2].tolist()
    afx_list = a_filt[:, 0].tolist()
    afy_list = a_filt[:, 1].tolist()
    afz_list = a_filt[:, 2].tolist()

    use_feedback = (kp != 0.0) or (ki != 0.0)
    bi_x = 0.0 # ki * integral(err_x dt) anti-windup klampelve
    bi_y = 0.0
    bi_z = 0.0
    bi_lim = 0.1 # max bias kompenzacio (rad/s ~ 5.7 deg/s)

    for i in range(1, n_imu):
        dt = t_list[i] - t_list[i - 1]
        if dt < 0.0:
            dt = 0.0
        elif dt > 0.05:
            dt = 0.05

        wx = gx_list[i]
        wy = gy_list[i]
        wz = gz_list[i]

        if use_feedback:
            ax = ax_list[i]
            ay = ay_list[i]
            az = az_list[i]
            anorm_raw = math.sqrt(ax * ax + ay * ay + az * az)
            if 0.85 < anorm_raw < 1.15: # nyers normaval szurjuk ki a lokest/gyorsulast
                afx = afx_list[i]
                afy = afy_list[i]
                afz = afz_list[i]
                afnorm = math.sqrt(afx * afx + afy * afy + afz * afz)
                if afnorm > 1e-6:
                    inv_a = 1.0 / afnorm
                    aux = afx * inv_a
                    auy = afy * inv_a
                    auz = afz * inv_a
                    # up_est = R_cur.T @ [0, -1, 0] = -R_cur 1. sora
                    gex = -2.0 * (qx * qy + qw * qz)
                    gey = 2.0 * (qx * qx + qz * qz) - 1.0
                    gez = -2.0 * (qy * qz - qw * qx)
                    # err = a_u x up_est
                    ex = auy * gez - auz * gey
                    ey = auz * gex - aux * gez
                    ez = aux * gey - auy * gex
                    if ki != 0.0:
                        bi_x += ki * ex * dt
                        bi_y += ki * ey * dt
                        bi_z += ki * ez * dt
                        if bi_x > bi_lim:
                            bi_x = bi_lim
                        elif bi_x < -bi_lim:
                            bi_x = -bi_lim
                        if bi_y > bi_lim:
                            bi_y = bi_lim
                        elif bi_y < -bi_lim:
                            bi_y = -bi_lim
                        if bi_z > bi_lim:
                            bi_z = bi_lim
                        elif bi_z < -bi_lim:
                            bi_z = -bi_lim
                    wx += kp * ex + bi_x
                    wy += kp * ey + bi_y
                    wz += kp * ez + bi_z

        wnorm = math.sqrt(wx * wx + wy * wy + wz * wz)
        ang = wnorm * dt
        if ang > 1e-9:
            inv_w = 1.0 / wnorm
            half = ang * 0.5
            s = math.sin(half)
            dw = math.cos(half)
            dx = wx * inv_w * s
            dy = wy * inv_w * s
            dz = wz * inv_w * s
            nw = qw * dw - qx * dx - qy * dy - qz * dz
            nx = qw * dx + qx * dw + qy * dz - qz * dy
            ny = qw * dy - qx * dz + qy * dw + qz * dx
            nz = qw * dz + qx * dy - qy * dx + qz * dw
            inv_n = 1.0 / math.sqrt(nw * nw + nx * nx + ny * ny + nz * nz)
            qw = nw * inv_n
            qx = nx * inv_n
            qy = ny * inv_n
            qz = nz * inv_n

        quats[i, 0] = qw
        quats[i, 1] = qx
        quats[i, 2] = qy
        quats[i, 3] = qz

    sync_arr = np.asarray(sync_ms, dtype=np.float64)
    if sync_arr.ndim == 0:
        sync_arr = np.full(n_frames, float(sync_arr), dtype=np.float64)
    frame_times = np.arange(n_frames, dtype=np.float64) / fps + (sync_arr * 1e-3)
    q_raw = slerp_quats_at_times(t_imu, quats, frame_times)

    if mode == "none":
        mats = [np.eye(3, dtype=np.float32) for _ in range(n_frames)]
    elif northlock:
        R_north = build_north_ref_matrix(q_raw[0])
        mats = [(quat_to_mat(q_raw[i]).T @ R_north).astype(np.float32) for i in range(n_frames)]
        angs = [math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(m)) - 1.0) * 0.5)))) for m in mats]
        print(
            f"Stab korrekcio (360 North Lock, kp={kp}, ki={ki}, gyro_scale={gyro_scale}): "
            f"atlag={np.mean(angs):.2f} fok, max={np.max(angs):.2f} fok"
        )
    else:
        q_smooth = gaussian_smooth_quats(q_raw, fps, smooth_sec)
        mats = []
        for i in range(n_frames):
            R_raw = quat_to_mat(q_raw[i])
            if mode == "shake":
                R_tgt = quat_to_mat(q_smooth[i])
            elif mode == "horizon":
                R_tgt = level_quat_horizon(q_raw[i])
            else: # both: horizontzaras + simitott svenk
                R_tgt = level_quat_horizon(q_smooth[i])
            mats.append((R_raw.T @ R_tgt).astype(np.float32))

        angs = [math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(m)) - 1.0) * 0.5)))) for m in mats]
        print(
            f"Stab korrekcio (kp={kp}, ki={ki}, gyro_scale={gyro_scale}): "
            f"atlag={np.mean(angs):.2f} fok, max={np.max(angs):.2f} fok"
        )

    rs_rotvecs = None
    if rs_ms != 0.0:
        n_rs = 33
        offsets = np.linspace(-0.5, 0.5, n_rs, dtype=np.float64) * (rs_ms * 1e-3)
        rs_times = (frame_times[:, None] + offsets[None, :]).reshape(-1)
        q_rs = slerp_quats_at_times(t_imu, quats, rs_times).reshape(n_frames, n_rs, 4)
        # Relativ forgatas a kepkocka kozeppontjahoz kepest: q_rel = conj(q_raw) * q_rs
        w0 = q_raw[:, None, 0]
        x0 = q_raw[:, None, 1]
        y0 = q_raw[:, None, 2]
        z0 = q_raw[:, None, 3]
        w1 = q_rs[:, :, 0]
        x1 = q_rs[:, :, 1]
        y1 = q_rs[:, :, 2]
        z1 = q_rs[:, :, 3]
        rw = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
        rx = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
        ry = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1
        rz = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1
        neg = rw < 0.0
        rw = np.where(neg, -rw, rw)
        rx = np.where(neg, -rx, rx)
        ry = np.where(neg, -ry, ry)
        rz = np.where(neg, -rz, rz)
        v = np.stack([rx, ry, rz], axis=-1)
        v_norm = np.linalg.norm(v, axis=-1, keepdims=True)
        ang = 2.0 * np.arctan2(v_norm, rw[..., None])
        rs_rotvecs = np.where(
            v_norm > 1e-9,
            v * (ang / np.maximum(v_norm, 1e-12)),
            2.0 * v,
        ).astype(np.float32)
        rs_max_deg = float(np.rad2deg(np.max(np.linalg.norm(rs_rotvecs, axis=-1))))
        print(f"Rolling shutter LUT kesz: {rs_ms:.2f} ms ({n_rs} pont/kepkocka, max elteres={rs_max_deg:.3f} fok)")

    return mats, rs_rotvecs


def _get_cam_center(cfg): # 3D kamera kozeppont (CamCenter vagy regi firmware: -R^T @ t)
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


def _get_image_circle_center(cfg): # kepkor kozeppont (ImageCircleCenter vagy K principal point)
    ic = cfg.get("ImageCircleCenter")
    if ic is not None and len(ic) >= 2:
        return float(ic[0]), float(ic[1])
    K = np.array(cfg["K"]["data"], dtype=np.float64).reshape(3, 3)
    return float(K[0, 2]), float(K[1, 2])


def resolve_eye_mapping(cam_set, lcrp, rcrp, swap_eyes=False): # bal/jobb szem es crop parositas a kalibraciobol
    c0 = _get_cam_center(cam_set["CAM_0"])
    c1 = _get_cam_center(cam_set["CAM_1"])
    cam0_is_right = True if (c0 is None or c1 is None or c0[0] == c1[0]) else (float(c0[0]) > float(c1[0]))
    if cam0_is_right:
        # CAM_0 (+X) a jobb kamera (0:v:0 + rcrp), CAM_1 (-X) a bal kamera (0:v:1 + lcrp)
        left_eye = {"stream_idx": 1, "cam_key": "CAM_1", "crop": lcrp}
        right_eye = {"stream_idx": 0, "cam_key": "CAM_0", "crop": rcrp}
    else:
        left_eye = {"stream_idx": 0, "cam_key": "CAM_0", "crop": lcrp}
        right_eye = {"stream_idx": 1, "cam_key": "CAM_1", "crop": rcrp}
    if swap_eyes:
        left_eye, right_eye = right_eye, left_eye

    for label, eye in (("BAL", left_eye), ("JOBB", right_eye)):
        icx, icy = _get_image_circle_center(cam_set[eye["cam_key"]])
        crp = eye["crop"]
        cx_c, cy_c = icx - crp[0], icy - crp[1]
        print(
            f"Szem {label:4s}: stream 0:v:{eye['stream_idx']} | {eye['cam_key']} | "
            f"crop=({crp[0]}, {crp[1]}) | kepkor kozeppont=({cx_c:.2f}, {cy_c:.2f})"
        )
    return left_eye, right_eye


def resolve_cam_mapping_360(cam_set, lcrp, rcrp): # 360 mod: CAM_0 elso (0:v:0 + rcrp), CAM_1 hatso (0:v:1 + lcrp)
    def pick_crop(cam_key):
        icx, icy = _get_image_circle_center(cam_set[cam_key])
        d_l = (icx - lcrp[0] - 1440.0) ** 2 + (icy - lcrp[1] - 1440.0) ** 2
        d_r = (icx - rcrp[0] - 1440.0) ** 2 + (icy - rcrp[1] - 1440.0) ** 2
        return lcrp if d_l < d_r else rcrp

    cam0 = {"stream_idx": 0, "cam_key": "CAM_0", "crop": pick_crop("CAM_0")}
    cam1 = {"stream_idx": 1, "cam_key": "CAM_1", "crop": pick_crop("CAM_1")}
    for label, cam in (("360 ELSO ", cam0), ("360 HATSO", cam1)):
        icx, icy = _get_image_circle_center(cam_set[cam["cam_key"]])
        crp = cam["crop"]
        print(
            f"{label}: stream 0:v:{cam['stream_idx']} | {cam['cam_key']} | "
            f"crop=({crp[0]}, {crp[1]}) | kepkor kozeppont=({icx-crp[0]:.2f}, {icy-crp[1]:.2f})"
        )
    return cam0, cam1


def build_base_dirs_180(out_w, out_h, device): # 180 fokos equirectangular sugarak egy szemhez
    u = (torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) / out_w
    v = (torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) / out_h
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    lon = (uu - 0.5) * math.pi # -90..+90 fok radianban
    lat = (0.5 - vv) * math.pi # +90..-90 fok radianban
    x = torch.cos(lat) * torch.sin(lon) # 3D sugar X
    y = -torch.sin(lat) # 3D sugar Y (lefele +)
    z = torch.cos(lat) * torch.cos(lon) # 3D sugar Z (elore +)
    return torch.stack([x, y, z], dim=-1) # [H, W, 3]


def build_base_dirs_360(out_w, out_h, device): # 360 fokos equirectangular sugarak (0=CAM_0 elore, +-180=CAM_1 hatra)
    u = (torch.arange(out_w, device=device, dtype=torch.float32) + 0.5) / out_w
    v = (torch.arange(out_h, device=device, dtype=torch.float32) + 0.5) / out_h
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    lon = (uu - 0.5) * (2.0 * math.pi) # -180..+180 fok radianban
    lat = (0.5 - vv) * math.pi # +90..-90 fok radianban
    x = torch.cos(lat) * torch.sin(lon)
    y = -torch.sin(lat)
    z = torch.cos(lat) * torch.cos(lon)
    return torch.stack([x, y, z], dim=-1) # [H, W, 3]


def prepare_batched_cam_params(cam_cfgs, crops, device): # kamera parameterek egyszeri feltoltese GPU-ra
    R_cams = np.stack([
        np.array(cfg["R"]["data"], dtype=np.float32).reshape(3, 3) for cfg in cam_cfgs
    ], axis=0) # [2, 3, 3]
    fx = [float(np.array(cfg["K"]["data"], dtype=np.float64).reshape(3, 3)[0, 0]) for cfg in cam_cfgs]
    fy = [float(np.array(cfg["K"]["data"], dtype=np.float64).reshape(3, 3)[1, 1]) for cfg in cam_cfgs]
    cx = [float(np.array(cfg["K"]["data"], dtype=np.float64).reshape(3, 3)[0, 2]) - crp[0] for cfg, crp in zip(cam_cfgs, crops)]
    cy = [float(np.array(cfg["K"]["data"], dtype=np.float64).reshape(3, 3)[1, 2]) - crp[1] for cfg, crp in zip(cam_cfgs, crops)]

    def vec(vals):
        return torch.tensor(vals, dtype=torch.float32, device=device).view(2, 1, 1)

    c0_raw = _get_cam_center(cam_cfgs[0])
    c1_raw = _get_cam_center(cam_cfgs[1])
    c0 = np.zeros(3, dtype=np.float32) if c0_raw is None else c0_raw.astype(np.float32)
    c1 = np.zeros(3, dtype=np.float32) if c1_raw is None else c1_raw.astype(np.float32)
    cam_centers_rel = np.stack([np.zeros(3, dtype=np.float32), c1 - c0], axis=0) # [2, 3] mm

    return {
        "R_cams": torch.tensor(R_cams, dtype=torch.float32, device=device),
        "cam_centers_rel": torch.tensor(cam_centers_rel, dtype=torch.float32, device=device),
        "fx": vec(fx),
        "fy": vec(fy),
        "cx": vec(cx),
        "cy": vec(cy),
        "k0": vec([float(cfg["DistortionCoeffs_0"]) for cfg in cam_cfgs]),
        "k1": vec([float(cfg["DistortionCoeffs_1"]) for cfg in cam_cfgs]),
        "k2": vec([float(cfg["DistortionCoeffs_2"]) for cfg in cam_cfgs]),
        "k3": vec([float(cfg["DistortionCoeffs_3"]) for cfg in cam_cfgs]),
        "k4": vec([float(cfg["DistortionCoeffs_4"]) for cfg in cam_cfgs]),
        "k6": vec([float(cfg.get("_fisheye_d6", 0.0)) for cfg in cam_cfgs]),
        "k8": vec([float(cfg.get("_fisheye_d8", 0.0)) for cfg in cam_cfgs]),
        "max_theta": vec([math.radians(float(cfg.get("Fov_deg", 108.0))) for cfg in cam_cfgs]),
        "max_r": vec([float(cfg.get("ImageCircleRadius", 1480.0)) for cfg in cam_cfgs]),
        "oob_val": torch.tensor(-2.0, dtype=torch.float32, device=device),
    }


def bilateral_denoise(img, valid_mask, strength, is_chroma=False): # GPU 3x3 elvedo bilateralis zajszuro (in-place, FP16-biztos)
    sigma_r = (4.0 + 10.0 * float(strength)) if is_chroma else (6.0 + 16.0 * float(strength))
    inv_2s2 = -0.5 / (sigma_r * sigma_r)
    pad_img = F.pad(img, (1, 1, 1, 1), mode="replicate")
    pad_val = F.pad(valid_mask, (1, 1, 1, 1), value=False)
    h, w = img.shape[2], img.shape[3]
    num = torch.zeros_like(img)
    den = torch.zeros((img.shape[0], 1, h, w), dtype=img.dtype, device=img.device)
    for dy in (-1, 0, 1):
        y0 = dy + 1
        for dx in (-1, 0, 1):
            x0 = dx + 1
            nb = pad_img[:, :, y0:y0 + h, x0:x0 + w]
            if dy == 0 and dx == 0:
                wt = pad_val[:, :, y0:y0 + h, x0:x0 + w].to(img.dtype)
            else:
                w_sp = 0.6 if (dy == 0 or dx == 0) else 0.35
                diff = nb - img
                dist2 = (diff * diff).mean(dim=1, keepdim=True) if img.shape[1] > 1 else (diff * diff)
                wt = dist2.mul_(inv_2s2).exp_().mul_(w_sp).mul_(pad_val[:, :, y0:y0 + h, x0:x0 + w])
            num.addcmul_(wt, nb)
            den.add_(wt)
    filtered = num.div_(den.add_(1e-4))
    mix = min(1.0, float(strength) * 2.5)
    return torch.where(valid_mask, img + mix * (filtered - img), img)


def cas_sharpen_luma(y, valid_mask, strength): # AMD CAS kontraszt-adaptiv elesites GPU-n zajkuszobbel (FP16-biztos)
    x = (y / 255.0).clamp(0.0, 1.0)
    x_pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
    e = x
    b = x_pad[:, :, :-2, 1:-1]
    h = x_pad[:, :, 2:, 1:-1]
    d = x_pad[:, :, 1:-1, :-2]
    f = x_pad[:, :, 1:-1, 2:]
    mn = torch.minimum(torch.minimum(torch.minimum(b, d), torch.minimum(f, h)), e)
    mx = torch.maximum(torch.maximum(torch.maximum(b, d), torch.maximum(f, h)), e)
    amp = torch.sqrt((torch.minimum(mn, 1.0 - mx) / (mx + 1e-4)).clamp(0.0, 1.0))
    peak = -1.0 / (8.0 - 3.0 * float(strength))
    # Zajkuszob (coring): sik falon es sotet fan (kontraszt <= 5/255) 0 elesites, eleken (15/255+) teljes
    span = mx - mn
    gate = ((span - 0.02) / 0.04).clamp(0.0, 1.0)
    gate = gate * gate * (3.0 - 2.0 * gate)
    w = amp * peak * gate
    sharp = ((e + w * (b + d + f + h)) / (1.0 + 4.0 * w)).clamp(0.0, 1.0) * 255.0
    v_pad = F.pad(valid_mask, (1, 1, 1, 1), value=False)
    safe = (
        valid_mask
        & v_pad[:, :, :-2, 1:-1]
        & v_pad[:, :, 2:, 1:-1]
        & v_pad[:, :, 1:-1, :-2]
        & v_pad[:, :, 1:-1, 2:]
    )
    return torch.where(safe, sharp, y)


def rodrigues_rotate(d, rotvec): # vektorizalt Rodrigues 3D forgatas GPU-n
    ang = torch.sqrt((rotvec * rotvec).sum(dim=-1, keepdim=True) + 1e-16)
    axis = rotvec / ang
    cos_a = torch.cos(ang)
    sin_a = torch.sin(ang)
    k_cross_d = torch.cross(axis, d, dim=-1)
    k_dot_d = (axis * d).sum(dim=-1, keepdim=True)
    return d * cos_a + k_cross_d * sin_a + axis * k_dot_d * (1.0 - cos_a)


def _rays_to_fisheye_uv(d_lens, cam_params): # lencse-ter sugar -> (u, v, theta, r_px)
    x, y, z = d_lens[..., 0], d_lens[..., 1], d_lens[..., 2]
    r_xy = torch.sqrt(x * x + y * y + 1e-12)
    theta = torch.atan2(r_xy, z)
    r_d = theta * (
        cam_params["k0"]
        + theta * (
            cam_params["k1"]
            + theta * (
                cam_params["k2"]
                + theta * (cam_params["k3"] + theta * cam_params["k4"])
            )
        )
    )
    k6 = cam_params.get("k6")
    k8 = cam_params.get("k8")
    if k6 is not None and k8 is not None:
        t2 = theta * theta
        r_d = r_d + theta * (t2 * t2 * t2) * (k6 + t2 * k8)
    scale = r_d / r_xy
    dx_px = cam_params["fx"] * x * scale
    dy_px = cam_params["fy"] * y * scale
    u = dx_px + cam_params["cx"]
    v = dy_px + cam_params["cy"]
    r_px = torch.sqrt(dx_px * dx_px + dy_px * dy_px)
    return u, v, theta, r_px


def project_fisheye_grids_batched(dirs, cam_params, src_w, src_h, R_stab_gpu, rs_rotvec_gpu=None): # batch-elt sugar -> grid_sample [2, H, W, 2]
    d_rig = torch.matmul(dirs, R_stab_gpu.T) # [H, W, 3]
    d_lens = torch.einsum("hwc,bkc->bhwk", d_rig, cam_params["R_cams"]) # [2, H, W, 3]
    u, v, theta, r_px = _rays_to_fisheye_uv(d_lens, cam_params)
    if rs_rotvec_gpu is not None:
        n_rs = rs_rotvec_gpu.shape[0]
        v_idx = (v / max(src_h - 1, 1)).clamp(0.0, 1.0) * (n_rs - 1)
        i0 = v_idx.long().clamp(0, n_rs - 2)
        frac = (v_idx - i0.float()).unsqueeze(-1)
        phi = rs_rotvec_gpu[i0] * (1.0 - frac) + rs_rotvec_gpu[i0 + 1] * frac
        d_rig_rs = rodrigues_rotate(d_rig.unsqueeze(0).expand(2, -1, -1, -1), -phi)
        d_lens = torch.einsum("bhwc,bkc->bhwk", d_rig_rs, cam_params["R_cams"])
        u, v, theta, r_px = _rays_to_fisheye_uv(d_lens, cam_params)
    # align_corners=False -> Y es UV sikok pontos felpixel-helyes illesztese
    gx = 2.0 * ((u + 0.5) / src_w) - 1.0
    gy = 2.0 * ((v + 0.5) / src_h) - 1.0
    valid = (
        (theta <= cam_params["max_theta"])
        & (r_px <= cam_params["max_r"])
        & (u >= 0.0)
        & (u <= src_w - 1.0)
        & (v >= 0.0)
        & (v <= src_h - 1.0)
    )
    oob = cam_params["oob_val"]
    gx = torch.where(valid, gx, oob)
    gy = torch.where(valid, gy, oob)
    return torch.stack([gx, gy], dim=-1) # [2, H, W, 2]


def project_fisheye_180_batched_pair(dirs_uv, cam_params, src_w, src_h, R_stab_gpu, rs_rotvec_gpu=None): # fel-felbontasu FP32 vetites + 2x grid upsample 180-hoz
    d_rig = torch.matmul(dirs_uv, R_stab_gpu.T) # [H/2, W/2, 3]
    d_lens = torch.einsum("hwc,bkc->bhwk", d_rig, cam_params["R_cams"]) # [2, H/2, W/2, 3]
    u, v, th, r_px = _rays_to_fisheye_uv(d_lens, cam_params)
    if rs_rotvec_gpu is not None:
        n_rs = rs_rotvec_gpu.shape[0]
        v_idx = (v / max(src_h - 1, 1)).clamp(0.0, 1.0) * (n_rs - 1)
        i0 = v_idx.long().clamp(0, n_rs - 2)
        frac = (v_idx - i0.float()).unsqueeze(-1)
        phi = rs_rotvec_gpu[i0] * (1.0 - frac) + rs_rotvec_gpu[i0 + 1] * frac
        d_rig_rs = rodrigues_rotate(d_rig.unsqueeze(0).expand(2, -1, -1, -1), -phi)
        d_lens = torch.einsum("bhwc,bkc->bhwk", d_rig_rs, cam_params["R_cams"])
        u, v, th, r_px = _rays_to_fisheye_uv(d_lens, cam_params)
    max_th, max_r, oob = cam_params["max_theta"], cam_params["max_r"], cam_params["oob_val"]
    v_uv = (th <= max_th) & (r_px <= max_r) & (u >= 0.0) & (u <= src_w - 1.0) & (v >= 0.0) & (v <= src_h - 1.0)
    gx_uv = 2.0 * ((u + 0.5) / src_w) - 1.0
    gy_uv = 2.0 * ((v + 0.5) / src_h) - 1.0
    g_uv = torch.stack([torch.where(v_uv, gx_uv, oob), torch.where(v_uv, gy_uv, oob)], dim=-1)
    up = F.interpolate(torch.stack([u, v, th, r_px], dim=1), scale_factor=2, mode="bilinear", align_corners=False)
    uy, vy, thy, ry = up[:, 0], up[:, 1], up[:, 2], up[:, 3]
    v_y = (thy <= max_th) & (ry <= max_r) & (uy >= 0.0) & (uy <= src_w - 1.0) & (vy >= 0.0) & (vy <= src_h - 1.0)
    gx_y = 2.0 * ((uy + 0.5) / src_w) - 1.0
    gy_y = 2.0 * ((vy + 0.5) / src_h) - 1.0
    g_y = torch.stack([torch.where(v_y, gx_y, oob), torch.where(v_y, gy_y, oob)], dim=-1)
    return g_y, g_uv


def project_fisheye_360_batched_pair(
    dirs_uv, cam_params, src_w, src_h, R_stab_gpu, rs_rotvec_gpu=None,
    inv_dist=0.0, feather_px=220.0, feather_th_deg=12.0, edge_margin_px=24.0,
): # batch-elt fel-felbontasu FP32 360 vetites + 2x grid upsample (Y es UV egyszerre)
    d_rig = torch.matmul(dirs_uv, R_stab_gpu.T) # [H/2, W/2, 3]
    d_rig_b = d_rig.unsqueeze(0).expand(2, -1, -1, -1) # [2, H/2, W/2, 3]
    if inv_dist > 1e-6:
        c_rel = cam_params["cam_centers_rel"].view(2, 1, 1, 3)
        d_rig_b = d_rig_b - c_rel * (float(inv_dist) * 1e-3)
        d_rig_b = d_rig_b / torch.linalg.norm(d_rig_b, dim=-1, keepdim=True).clamp(min=1e-9)
    d_lens = torch.einsum("bhwc,bkc->bhwk", d_rig_b, cam_params["R_cams"])
    u, v, th, r_px = _rays_to_fisheye_uv(d_lens, cam_params)
    if rs_rotvec_gpu is not None:
        n_rs = rs_rotvec_gpu.shape[0]
        v_idx = (v / max(src_h - 1, 1)).clamp(0.0, 1.0) * (n_rs - 1)
        i0 = v_idx.long().clamp(0, n_rs - 2)
        frac = (v_idx - i0.float()).unsqueeze(-1)
        phi = rs_rotvec_gpu[i0] * (1.0 - frac) + rs_rotvec_gpu[i0 + 1] * frac
        d_rig_rs = rodrigues_rotate(d_rig_b, -phi)
        d_lens = torch.einsum("bhwc,bkc->bhwk", d_rig_rs, cam_params["R_cams"])
        u, v, th, r_px = _rays_to_fisheye_uv(d_lens, cam_params)
    max_th, max_r, oob = cam_params["max_theta"], cam_params["max_r"], cam_params["oob_val"]
    m_px = max(4.0, float(edge_margin_px) * (min(src_w, src_h) / 2880.0))
    f_px = max(16.0, float(feather_px) * (min(src_w, src_h) / 2880.0))
    m_th = math.radians(1.0)
    f_th = math.radians(max(2.0, float(feather_th_deg)))
    v_uv = (th <= max_th) & (r_px <= max_r) & (u >= 0.0) & (u <= src_w - 1.0) & (v >= 0.0) & (v <= src_h - 1.0)
    edge_px = torch.minimum(
        torch.minimum(torch.minimum(u, (src_w - 1.0) - u), torch.minimum(v, (src_h - 1.0) - v)),
        max_r - r_px,
    )
    s = torch.minimum(
        ((edge_px - m_px) / f_px).clamp(0.0, 1.0),
        ((max_th - th - m_th) / f_th).clamp(0.0, 1.0),
    )
    vs_uv = (s * s * (3.0 - 2.0 * s)) * v_uv.float()
    gx_uv = 2.0 * ((u + 0.5) / src_w) - 1.0
    gy_uv = 2.0 * ((v + 0.5) / src_h) - 1.0
    g_uv = torch.stack([torch.where(v_uv, gx_uv, oob), torch.where(v_uv, gy_uv, oob)], dim=-1)
    up = F.interpolate(torch.stack([u, v, th, r_px], dim=1), scale_factor=2, mode="bilinear", align_corners=False)
    uy, vy, thy, ry = up[:, 0], up[:, 1], up[:, 2], up[:, 3]
    v_y = (thy <= max_th) & (ry <= max_r) & (uy >= 0.0) & (uy <= src_w - 1.0) & (vy >= 0.0) & (vy <= src_h - 1.0)
    gx_y = 2.0 * ((uy + 0.5) / src_w) - 1.0
    gy_y = 2.0 * ((vy + 0.5) / src_h) - 1.0
    g_y = torch.stack([torch.where(v_y, gx_y, oob), torch.where(v_y, gy_y, oob)], dim=-1)
    return g_y, v_y.unsqueeze(1), g_uv, th.unsqueeze(1), v_uv.unsqueeze(1), vs_uv.unsqueeze(1)


def project_fisheye_single_360(
    dirs, cam_params, cam_idx, src_w, src_h, R_stab_gpu, rs_rotvec_gpu=None,
    inv_dist=0.0, feather_px=220.0, feather_th_deg=12.0, edge_margin_px=24.0,
): # 1 lencse -> (grid, theta, valid, v_soft)
    R_cam = cam_params["R_cams"][cam_idx] # [3, 3]
    d_rig = torch.matmul(dirs, R_stab_gpu.T) # [H, W, 3]
    d_rig_eff = d_rig
    if inv_dist > 1e-6:
        c_rel = cam_params["cam_centers_rel"][cam_idx] # [3] mm
        if float((c_rel * c_rel).sum().item()) > 1e-6:
            d_rig_eff = d_rig - c_rel * (float(inv_dist) * 1e-3)
            d_rig_eff = d_rig_eff / torch.linalg.norm(d_rig_eff, dim=-1, keepdim=True).clamp(min=1e-9)
    d_lens = torch.matmul(d_rig_eff, R_cam.T)
    fx = cam_params["fx"][cam_idx, 0, 0]
    fy = cam_params["fy"][cam_idx, 0, 0]
    cx = cam_params["cx"][cam_idx, 0, 0]
    cy = cam_params["cy"][cam_idx, 0, 0]
    k0 = cam_params["k0"][cam_idx, 0, 0]
    k1 = cam_params["k1"][cam_idx, 0, 0]
    k2 = cam_params["k2"][cam_idx, 0, 0]
    k3 = cam_params["k3"][cam_idx, 0, 0]
    k4 = cam_params["k4"][cam_idx, 0, 0]
    max_th = cam_params["max_theta"][cam_idx, 0, 0]
    max_r = cam_params["max_r"][cam_idx, 0, 0]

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
    if rs_rotvec_gpu is not None:
        n_rs = rs_rotvec_gpu.shape[0]
        v_idx = (v / max(src_h - 1, 1)).clamp(0.0, 1.0) * (n_rs - 1)
        i0 = v_idx.long().clamp(0, n_rs - 2)
        frac = (v_idx - i0.float()).unsqueeze(-1)
        phi = rs_rotvec_gpu[i0] * (1.0 - frac) + rs_rotvec_gpu[i0 + 1] * frac
        d_rig_rs = rodrigues_rotate(d_rig_eff.unsqueeze(0), -phi.unsqueeze(0))[0]
        d_lens = torch.matmul(d_rig_rs, R_cam.T)
        u, v, th, r_px = proj(d_lens)

    gx = 2.0 * ((u + 0.5) / src_w) - 1.0
    gy = 2.0 * ((v + 0.5) / src_h) - 1.0
    valid = (th <= max_th) & (r_px <= max_r) & (u >= 0.0) & (u <= src_w - 1.0) & (v >= 0.0) & (v <= src_h - 1.0)
    m_px = max(4.0, float(edge_margin_px) * (min(src_w, src_h) / 2880.0))
    f_px = max(16.0, float(feather_px) * (min(src_w, src_h) / 2880.0))
    m_th = math.radians(1.0)
    f_th = math.radians(max(2.0, float(feather_th_deg)))
    edge_u = torch.minimum(u, (src_w - 1.0) - u)
    edge_v = torch.minimum(v, (src_h - 1.0) - v)
    edge_px = torch.minimum(torch.minimum(edge_u, edge_v), max_r - r_px)
    s_px = ((edge_px - m_px) / f_px).clamp(0.0, 1.0)
    s_th = ((max_th - th - m_th) / f_th).clamp(0.0, 1.0)
    s = torch.minimum(s_px, s_th)
    v_soft = (s * s * (3.0 - 2.0 * s)) * valid.float()
    oob = cam_params["oob_val"]
    grid = torch.stack([torch.where(valid, gx, oob), torch.where(valid, gy, oob)], dim=-1).unsqueeze(0) # [1, H, W, 2]
    return grid, th.unsqueeze(0).unsqueeze(0), valid.unsqueeze(0).unsqueeze(0), v_soft.unsqueeze(0).unsqueeze(0)


def compute_360_blend_weights(
    th0, valid0, v0_soft, th1, valid1, v1_soft,
    feather_deg=12.0, mask0=None, mask1=None,
): # lagy varrat + szimmetrikus hiba elkerules atfedesben
    feather_rad = math.radians(feather_deg)
    s = (((th1 - th0) / feather_rad) * 0.5 + 0.5).clamp(0.0, 1.0)
    sm = s * s * (3.0 - 2.0 * s)
    w0 = sm * valid0.float()
    w1 = (1.0 - sm) * valid1.float()
    take1 = (mask0 * v1_soft).clamp(0.0, 1.0) if mask0 is not None else None
    take0 = (mask1 * v0_soft).clamp(0.0, 1.0) if mask1 is not None else None
    if take1 is not None and take0 is not None:
        t1 = take1 * (1.0 - mask1).clamp(0.0, 1.0)
        t0 = take0 * (1.0 - mask0).clamp(0.0, 1.0)
        w0 = torch.maximum(w0 * (1.0 - 0.98 * t1), t0)
        w1 = torch.maximum(w1 * (1.0 - 0.98 * t0), t1)
    elif take1 is not None:
        w0 = w0 * (1.0 - 0.98 * take1)
        w1 = torch.maximum(w1, take1)
    elif take0 is not None:
        w1 = w1 * (1.0 - 0.98 * take0)
        w0 = torch.maximum(w0, take0)
    w_sum = w0 + w1 + 1e-6
    return w0 / w_sum, w1 / w_sum, (valid0 | valid1)


def dehaze_360_lens(y_img, uv_img, mask_y, mask_uv, valid_y, strength=1.0): # maszk-vezerelt optikai fatyol-csokkentes 360-hoz (FP16-biztos)
    pix_dt = y_img.dtype
    eff_s = min(max(float(strength), 0.0), 1.5)
    eff_m_y = (mask_y * eff_s).clamp(0.0, 1.0).to(pix_dt)
    eff_m_uv = (mask_uv * eff_s).clamp(0.0, 1.0).to(uv_img.dtype)
    w_img = y_img.shape[3]
    ds = 8 if w_img >= 2000 else (4 if w_img >= 1000 else 2)
    scale_sig = (w_img / 5760.0) / (ds / 8.0)
    sig_loc = max(1.0, 6.0 * scale_sig)
    sig_ring = max(1.5, 20.0 * scale_sig)

    # Kicsinyitett 1/8 skalan FP32 Gauss-szures (pontos es elhanyagolhato koltsegu)
    W_h = (mask_y < 0.08).float() * valid_y.float()
    y_ds = F.avg_pool2d(y_img.float(), ds, stride=ds)
    Wh_ds = F.avg_pool2d(W_h, ds, stride=ds)
    A_loc = F.interpolate(gaussian_blur(y_ds, sig_loc), size=y_img.shape[2:], mode="bilinear", align_corners=False).to(pix_dt)
    ring_bg = F.interpolate(
        gaussian_blur(y_ds * Wh_ds, sig_ring) / (gaussian_blur(Wh_ds, sig_ring) + 1e-4),
        size=y_img.shape[2:], mode="bilinear", align_corners=False,
    ).to(pix_dt)
    veil_lift = (A_loc - ring_bg).clamp(0.0, 22.0)
    beta = 0.28
    raw_boost = (y_img - A_loc) * (beta * eff_m_y / (1.0 - beta * eff_m_y))
    shadow_guard = ((y_img - 20.0) / 60.0).clamp(0.15, 1.0)
    boost = 26.0 * torch.tanh(raw_boost / 26.0)
    boost = torch.where(boost < 0.0, boost * shadow_guard * 0.65, boost)
    y_out = (y_img - 0.75 * veil_lift * eff_m_y * shadow_guard + boost).clamp(0.0, 255.0)
    sg_uv = shadow_guard.to(uv_img.dtype) if uv_img.shape[2:] == y_img.shape[2:] else F.avg_pool2d(shadow_guard, 2, stride=2).to(uv_img.dtype)
    uv_out = (128.0 + (uv_img - 128.0) * (1.0 + 0.25 * eff_m_uv * sg_uv)).clamp(0.0, 255.0)
    return y_out, uv_out


def _make_norm_xy_grids(h, w, device):
    yy = torch.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, device=device, dtype=torch.float32)
    xx = torch.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, device=device, dtype=torch.float32)
    return torch.meshgrid(yy, xx, indexing="ij") # (gy, gx)


def _pad_circular_x(t, pad):
    if pad <= 0:
        return t
    if t.device.type == "mps":
        w = t.shape[-1]
        if pad <= w:
            return torch.cat((t[..., -pad:], t, t[..., :pad]), dim=-1)
        reps = (pad + w - 1) // w
        left = t.repeat(1, 1, 1, reps)[..., -pad:]
        right = t.repeat(1, 1, 1, reps)[..., :pad]
        return torch.cat((left, t, right), dim=-1)
    return F.pad(t, (pad, pad, 0, 0), mode="circular")


def align_360_seam_local(
    y0, y1, uv0, uv1, th0_uv, v0_uv, vs0_uv, th1_uv, v1_uv, vs1_uv,
    base_grids, m0_uv=None, m1_uv=None, feather_deg=5.0, max_dx_8=10, max_dy_8=3,
    mc0_uv=None, mc1_uv=None, cached_shift=None, return_shift=False,
): # lokalis cirkularis 2D (dx, dy) varrat-igazitas (1/8 batched ZNCC + szimmetrikus fel-warp + keskeny 5 fokos varrat)
    if cached_shift is None:
        r8 = F.avg_pool2d(y0.float(), 8, 8)
        s8 = F.avg_pool2d(y1.float(), 8, 8)
        h8, w8 = r8.shape[2], r8.shape[3]
        ov8 = F.avg_pool2d(((torch.abs(th0_uv - th1_uv) < math.radians(12.0)) & v0_uv & v1_uv).float(), 4, 4) > 0.5
        m_ok8 = torch.ones_like(r8)
        if m0_uv is not None:
            m_ok8 = m_ok8 * (F.avg_pool2d(m0_uv.float(), 4, 4) < 0.1).float()
        if m1_uv is not None:
            m_ok8 = m_ok8 * (F.avg_pool2d(m1_uv.float(), 4, 4) < 0.1).float()

        win = 11
        pad = win // 2

        def bm(t):
            tp = _pad_circular_x(t, pad)
            tp = F.pad(tp, (0, 0, pad, pad), mode="replicate")
            return F.avg_pool2d(tp, win, stride=1)

        rm = bm(r8)
        rs = torch.sqrt((bm(r8 * r8) - rm * rm).clamp(min=1e-4))
        sm = bm(s8)
        ss = torch.sqrt((bm(s8 * s8) - sm * sm).clamp(min=1e-4))

        def pad_s(t):
            tp = _pad_circular_x(t, max_dx_8)
            return F.pad(tp, (0, 0, max_dy_8, max_dy_8), mode="replicate")

        s8_p, sm_p, ss_p = pad_s(s8), pad_s(sm), pad_s(ss)
        n_dx = 2 * max_dx_8 + 1
        n_dy = 2 * max_dy_8 + 1
        corr_rows = []
        for dy in range(-max_dy_8, max_dy_8 + 1):
            y0_p = max_dy_8 + dy
            y1_p = y0_p + h8
            sc_b = s8_p[:, :, y0_p:y1_p, :].unfold(3, w8, 1).permute(3, 1, 2, 4, 0).squeeze(-1)
            scm_b = sm_p[:, :, y0_p:y1_p, :].unfold(3, w8, 1).permute(3, 1, 2, 4, 0).squeeze(-1)
            scs_b = ss_p[:, :, y0_p:y1_p, :].unfold(3, w8, 1).permute(3, 1, 2, 4, 0).squeeze(-1)
            c_b = (bm(r8 * sc_b) - rm * scm_b) / (rs * scs_b + 1e-4)
            corr_rows.append(c_b.squeeze(1).unsqueeze(0))
        C2d = torch.stack(corr_rows, dim=1) # [1, n_dy, n_dx, h8, w8]
        C_flat = C2d.view(1, n_dy * n_dx, h8, w8)
        best_c, best_f = C_flat.max(dim=1, keepdim=True)
        best_iy = best_f // n_dx
        best_ix = best_f % n_dx

        def gather_2d(iy, ix):
            idx_f = iy.clamp(0, n_dy - 1) * n_dx + ix.clamp(0, n_dx - 1)
            return C_flat.gather(1, idx_f)

        cx_m1 = gather_2d(best_iy, best_ix - 1)
        cx_p1 = gather_2d(best_iy, best_ix + 1)
        den_x = cx_m1 - 2.0 * best_c + cx_p1
        sub_x = torch.where(
            (best_ix > 0) & (best_ix < n_dx - 1) & (den_x.abs() > 1e-5),
            0.5 * (cx_m1 - cx_p1) / den_x,
            torch.zeros_like(best_c),
        ).clamp(-0.5, 0.5)

        cy_m1 = gather_2d(best_iy - 1, best_ix)
        cy_p1 = gather_2d(best_iy + 1, best_ix)
        den_y = cy_m1 - 2.0 * best_c + cy_p1
        sub_y = torch.where(
            (best_iy > 0) & (best_iy < n_dy - 1) & (den_y.abs() > 1e-5),
            0.5 * (cy_m1 - cy_p1) / den_y,
            torch.zeros_like(best_c),
        ).clamp(-0.5, 0.5)

        dx8 = (best_ix.float() - float(max_dx_8)) + sub_x
        dy8 = (best_iy.float() - float(max_dy_8)) + sub_y
        W = (
            ov8.float()
            * m_ok8
            * (((best_c - 0.55) / 0.35).clamp(0.0, 1.0) ** 2)
            * (((rs - 2.5) / 8.0).clamp(0.0, 1.0) ** 2)
        )

        def blur_circ(t, sig):
            rad = max(int(round(3.0 * sig)), 1)
            x = torch.arange(-rad, rad + 1, dtype=torch.float32, device=t.device)
            k = torch.exp(-0.5 * (x / sig) ** 2)
            k /= k.sum()
            kh = k.view(1, 1, 1, -1)
            kv = k.view(1, 1, -1, 1)
            out = F.conv2d(_pad_circular_x(t, rad), kh)
            return F.conv2d(F.pad(out, (0, 0, rad, rad), mode="replicate"), kv)

        ys_n = torch.linspace(0.0, 1.0, h8, device=y0.device).view(1, 1, h8, 1)
        lat_w = ((ys_n - 0.08) / 0.08).clamp(0.0, 1.0) * ((0.92 - ys_n) / 0.08).clamp(0.0, 1.0)
        w_s = blur_circ(W, 5.0) + 0.06 * blur_circ(W, 14.0) + 1e-4
        dx8_sm = ((blur_circ(dx8 * W, 5.0) + 0.06 * blur_circ(dx8 * W, 14.0)) / w_s) * lat_w
        dy8_sm = ((blur_circ(dy8 * W, 5.0) + 0.06 * blur_circ(dy8 * W, 14.0)) / w_s) * lat_w
    else:
        dx8_sm, dy8_sm = cached_shift
        h8, w8 = dx8_sm.shape[2], dx8_sm.shape[3]

    w0_uv0, w1_uv0, _ = compute_360_blend_weights(
        th0_uv, v0_uv, vs0_uv, th1_uv, v1_uv, vs1_uv,
        feather_deg=feather_deg, mask0=m0_uv, mask1=m1_uv,
    )
    w0_y0 = F.interpolate(w0_uv0, scale_factor=2, mode="bilinear", align_corners=False)
    w1_y0 = F.interpolate(w1_uv0, scale_factor=2, mode="bilinear", align_corners=False)
    dx_norm_uv = F.interpolate(dx8_sm, size=uv0.shape[2:], mode="bilinear", align_corners=False) * (2.0 / float(w8))
    dy_norm_uv = F.interpolate(dy8_sm, size=uv0.shape[2:], mode="bilinear", align_corners=False) * (2.0 / float(h8))
    dx_norm_y = F.interpolate(dx8_sm, size=y0.shape[2:], mode="bilinear", align_corners=False) * (2.0 / float(w8))
    dy_norm_y = F.interpolate(dy8_sm, size=y0.shape[2:], mode="bilinear", align_corners=False) * (2.0 / float(h8))

    (gy_y, gx_y), (gy_uv, gx_uv) = base_grids

    def warp_xy(img, sh_x, sh_y, gy, gx):
        gx_w = ((gx + sh_x[0, 0] + 1.0) % 2.0) - 1.0
        gy_w = (gy + sh_y[0, 0]).clamp(-1.0, 1.0)
        return F.grid_sample(img, torch.stack([gx_w, gy_w], dim=-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=False)

    sh0_x_uv, sh0_y_uv = -w1_uv0 * dx_norm_uv, -w1_uv0 * dy_norm_uv
    sh1_x_uv, sh1_y_uv = w0_uv0 * dx_norm_uv, w0_uv0 * dy_norm_uv
    sh0_x_y, sh0_y_y = -w1_y0 * dx_norm_y, -w1_y0 * dy_norm_y
    sh1_x_y, sh1_y_y = w0_y0 * dx_norm_y, w0_y0 * dy_norm_y

    y0_w = warp_xy(y0.float(), sh0_x_y, sh0_y_y, gy_y, gx_y)
    y1_w = warp_xy(y1.float(), sh1_x_y, sh1_y_y, gy_y, gx_y)
    uv0_w = warp_xy(uv0.float(), sh0_x_uv, sh0_y_uv, gy_uv, gx_uv)
    uv1_w = warp_xy(uv1.float(), sh1_x_uv, sh1_y_uv, gy_uv, gx_uv)

    v0_wp = warp_xy(v0_uv.float(), sh0_x_uv, sh0_y_uv, gy_uv, gx_uv)
    v1_wp = warp_xy(v1_uv.float(), sh1_x_uv, sh1_y_uv, gy_uv, gx_uv)
    vs0_wp = warp_xy(vs0_uv.float(), sh0_x_uv, sh0_y_uv, gy_uv, gx_uv)
    vs1_wp = warp_xy(vs1_uv.float(), sh1_x_uv, sh1_y_uv, gy_uv, gx_uv)
    m0_w = warp_xy(m0_uv.float(), sh0_x_uv, sh0_y_uv, gy_uv, gx_uv) if m0_uv is not None else None
    m1_w = warp_xy(m1_uv.float(), sh1_x_uv, sh1_y_uv, gy_uv, gx_uv) if m1_uv is not None else None
    mc0_w = warp_xy(mc0_uv.float(), sh0_x_uv, sh0_y_uv, gy_uv, gx_uv) if mc0_uv is not None else None
    mc1_w = warp_xy(mc1_uv.float(), sh1_x_uv, sh1_y_uv, gy_uv, gx_uv) if mc1_uv is not None else None

    def erode_1px(v):
        vp = F.pad(_pad_circular_x(v, 1), (0, 0, 1, 1), mode="replicate")
        return -F.max_pool2d(-vp, 3, stride=1)

    v0_w = erode_1px(v0_wp) > 0.99
    v1_w = erode_1px(v1_wp) > 0.99
    v0_safe = v0_w | (~v1_w)
    v1_safe = v1_w | (~v0_w)
    vs0_w = vs0_wp * v0_w.float()
    vs1_w = vs1_wp * v1_w.float()

    w0_uv, w1_uv, valid_uv = compute_360_blend_weights(
        th0_uv, v0_safe, vs0_w, th1_uv, v1_safe, vs1_w,
        feather_deg=feather_deg, mask0=m0_w, mask1=m1_w,
    )
    w0_y = F.interpolate(w0_uv, scale_factor=2, mode="bilinear", align_corners=False)
    w1_y = F.interpolate(w1_uv, scale_factor=2, mode="bilinear", align_corners=False)
    m0_y_w = F.interpolate(m0_w, scale_factor=2, mode="bilinear", align_corners=False) if m0_w is not None else None
    m1_y_w = F.interpolate(m1_w, scale_factor=2, mode="bilinear", align_corners=False) if m1_w is not None else None
    mc0_y_w = F.interpolate(mc0_w, scale_factor=2, mode="bilinear", align_corners=False) if mc0_w is not None else None
    mc1_y_w = F.interpolate(mc1_w, scale_factor=2, mode="bilinear", align_corners=False) if mc1_w is not None else None
    res = (y0_w, y1_w, uv0_w, uv1_w, w0_y, w1_y, w0_uv, w1_uv, valid_uv, m0_y_w, m1_y_w, m0_w, m1_w, mc0_y_w, mc1_y_w, mc0_w, mc1_w)
    if return_shift:
        return res + ((dx8_sm, dy8_sm),)
    return res


def _local_zn(img, win): # lokalis 0-atlagu 1-szorasu normalizalas (expozicio- es vinyetta-fuggetlen)
    pad = win // 2
    m = F.avg_pool2d(F.pad(img, (pad, pad, pad, pad), mode="replicate"), win, stride=1)
    d = img - m
    s = torch.sqrt(F.avg_pool2d(F.pad(d * d, (pad, pad, pad, pad), mode="replicate"), win, stride=1) + 4.0)
    return d / s


def _rot_xyz_mat(rx, ry, rz, device):
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return torch.tensor((Rz @ Ry @ Rx).astype(np.float32), device=device)


def calibrate_360_seam(
    mp4_path, cam0, cam1, cam_params, raw_masks_360, src_w, src_h, duration, device, n_samples=3,
): # automata 4-DOF (rx, ry, rz, 1/D) 360 varrat-illesztes
    if duration > 1.0 and n_samples > 1:
        times = np.linspace(duration * 0.2, duration * 0.8, n_samples)
    else:
        times = np.array([0.0])

    expected = src_w * src_h
    pairs = []
    for ts in times:
        try:
            b0 = subprocess.check_output([
                "ffmpeg", "-v", "error", "-ss", f"{ts:.3f}",
                "-i", mp4_path, "-map", f"0:v:{cam0['stream_idx']}",
                "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-",
            ])
            b1 = subprocess.check_output([
                "ffmpeg", "-v", "error", "-ss", f"{ts:.3f}",
                "-i", mp4_path, "-map", f"0:v:{cam1['stream_idx']}",
                "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-",
            ])
        except subprocess.CalledProcessError:
            continue
        if len(b0) < expected or len(b1) < expected:
            continue
        y0_s = torch.from_numpy(np.frombuffer(b0[:expected], dtype=np.uint8).copy()).view(1, 1, src_h, src_w).to(device).float()
        y1_s = torch.from_numpy(np.frombuffer(b1[:expected], dtype=np.uint8).copy()).view(1, 1, src_h, src_w).to(device).float()
        pairs.append((y0_s, y1_s))

    if not pairs:
        print("FIGYELEM: 360 varrat auto-igazitas kihagyva (nincs mintakepkocka).")
        return 0.0

    return calibrate_360_seam_pairs(pairs, cam_params, raw_masks_360, src_w, src_h, device)


def calibrate_360_seam_pairs(pairs, cam_params, raw_masks_360, src_w, src_h, device): # 4-DOF 360 varrat-illesztes adott Y kepkocka parokra
    if not pairs:
        print("FIGYELEM: 360 varrat auto-igazitas kihagyva (nincs mintakepkocka).")
        return 0.0

    R_id = torch.eye(3, dtype=torch.float32, device=device)
    R1_orig = cam_params["R_cams"][1].clone()
    raw_m0, raw_m1 = raw_masks_360[0], raw_masks_360[1]

    def build_stage(w_eq, h_eq, blur_s, win):
        dirs = build_base_dirs_360(w_eq, h_eq, device)
        g0, th0, v0, _ = project_fisheye_single_360(dirs, cam_params, 0, src_w, src_h, R_id)
        m0_ok = (F.grid_sample(raw_m0, g0, mode="bilinear", padding_mode="zeros", align_corners=False) < 0.05) if raw_m0 is not None else True
        lat_ok = torch.zeros_like(v0)
        y_pad = int(round(h_eq * 0.16))
        lat_ok[:, :, y_pad:h_eq - y_pad, :] = True
        base_ok = v0 & lat_ok & m0_ok
        z0_list = []
        for y0_s, _ in pairs:
            y0_e = F.grid_sample(y0_s, g0, mode="bilinear", padding_mode="zeros", align_corners=False)
            if blur_s > 0.0:
                y0_e = gaussian_blur(y0_e, blur_s)
            z0_list.append(_local_zn(y0_e, win))
        return dirs, th0, base_ok, z0_list

    def eval_stage(dirs, th0, base_ok, z0_list, blur_s, win, rx, ry, rz, inv_d):
        cp = dict(cam_params)
        cp["R_cams"] = cam_params["R_cams"].clone()
        cp["R_cams"][1] = R1_orig @ _rot_xyz_mat(rx, ry, rz, device)
        g1, th1, v1, _ = project_fisheye_single_360(dirs, cp, 1, src_w, src_h, R_id, inv_dist=inv_d)
        ov = base_ok & v1 & (torch.abs(th0 - th1) < math.radians(10.0))
        if raw_m1 is not None:
            m1_ok = F.grid_sample(raw_m1, g1, mode="bilinear", padding_mode="zeros", align_corners=False) < 0.05
            ov = ov & m1_ok
        if int(ov.sum().item()) < 50:
            return -2.0
        tot = 0.0
        for (_, y1_s), z0 in zip(pairs, z0_list):
            y1_e = F.grid_sample(y1_s, g1, mode="bilinear", padding_mode="zeros", align_corners=False)
            if blur_s > 0.0:
                y1_e = gaussian_blur(y1_e, blur_s)
            z1 = _local_zn(y1_e, win)
            tot += float((z0[ov] * z1[ov]).mean().item())
        return tot / len(pairs)

    with torch.no_grad():
        # 1. durva racskereses 720x360-on
        dirs_c, th0_c, ok_c, z0_c = build_stage(720, 360, 1.5, 21)
        best_c, best_p = -9.0, [0.0, 0.0, 0.0, 0.0]
        for ry_d in np.linspace(-2.5, 2.5, 11):
            for rz_d in np.linspace(-1.5, 1.5, 7):
                for inv_d in (0.0, 0.3, 0.6, 0.9):
                    sc = eval_stage(dirs_c, th0_c, ok_c, z0_c, 1.5, 21, 0.0, math.radians(ry_d), math.radians(rz_d), inv_d)
                    if sc > best_c:
                        best_c = sc
                        best_p = [0.0, math.radians(ry_d), math.radians(rz_d), inv_d]

        # 2. finom koordinata-leszallas 1440x720-on
        dirs_f, th0_f, ok_f, z0_f = build_stage(1440, 720, 0.0, 15)
        init_corr = eval_stage(dirs_f, th0_f, ok_f, z0_f, 0.0, 15, 0.0, 0.0, 0.0, 0.0)
        p = list(best_p)
        opt_corr = eval_stage(dirs_f, th0_f, ok_f, z0_f, 0.0, 15, *p)
        steps = [math.radians(0.4), math.radians(0.4), math.radians(0.4), 0.15]
        lims = [math.radians(2.5), math.radians(3.0), math.radians(2.5), 1.5]
        for _ in range(6):
            for k in range(4):
                for sgn in (-1.0, 1.0):
                    cand = list(p)
                    cand[k] += sgn * steps[k]
                    if k == 3:
                        cand[k] = max(0.0, min(lims[k], cand[k]))
                    else:
                        cand[k] = max(-lims[k], min(lims[k], cand[k]))
                    sc = eval_stage(dirs_f, th0_f, ok_f, z0_f, 0.0, 15, *cand)
                    if sc > opt_corr:
                        opt_corr = sc
                        p = cand
            steps = [s * 0.5 for s in steps]

    if opt_corr > init_corr + 0.015 and opt_corr > 0.05:
        cam_params["R_cams"][1] = R1_orig @ _rot_xyz_mat(p[0], p[1], p[2], device)
        d_str = f"{1.0 / p[3]:.2f}m" if p[3] > 1e-4 else "inf"
        print(
            f"360 varrat auto-igazitas ({len(pairs)} minta): "
            f"rx={math.degrees(p[0]):+.2f} deg, ry={math.degrees(p[1]):+.2f} deg, rz={math.degrees(p[2]):+.2f} deg, "
            f"D={d_str} (corr {init_corr:.4f} -> {opt_corr:.4f})"
        )
        return float(p[3])

    print(
        f"360 varrat auto-igazitas kihagyva (nincs eleg javulas: corr {init_corr:.4f} -> {opt_corr:.4f})."
    )
    return 0.0


def get_video_info(path): # ffprobe JSON alapjan felbontas, fps es frame szam
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        path,
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    stream = data["streams"][0]
    w = int(stream["width"])
    h = int(stream["height"])
    fps_str = stream["r_frame_rate"]
    num, den = map(int, fps_str.split("/"))
    fps = num / den
    nb_raw = stream.get("nb_frames")
    nb_frames = int(nb_raw) if nb_raw is not None and str(nb_raw).isdigit() else 0
    if nb_frames <= 0:
        dur_raw = stream.get("duration") or data.get("format", {}).get("duration")
        if dur_raw is not None:
            try:
                dur = float(dur_raw)
                if dur > 0:
                    nb_frames = int(round(dur * fps))
            except ValueError:
                pass
    return w, h, fps, nb_frames, fps_str


def _estimate_luma_flat_noise(img_f32): # blokkos Laplacian p15 zajbecsles egyetlen lumasikon
    src_h, src_w = img_f32.shape[:2]
    y0, y1 = int(src_h * 0.15), int(src_h * 0.85)
    x0, x1 = int(src_w * 0.15), int(src_w * 0.85)
    inv_sqrt20 = 1.0 / math.sqrt(20.0)
    blocks = []
    for by in range(y0, y1 - 64, 64):
        for bx in range(x0, x1 - 64, 64):
            b = img_f32[by:by + 64, bx:bx + 64]
            lap = (-4.0 * b[1:-1, 1:-1] + b[:-2, 1:-1] + b[2:, 1:-1] + b[1:-1, :-2] + b[1:-1, 2:])
            blocks.append(float(np.std(lap)) * inv_sqrt20)
    return float(np.percentile(blocks, 15)) if blocks else None


def estimate_clip_noise(mp4_path, stream_idx, src_w, src_h, duration, n_samples=5): # blokkos Laplacian p15 zajbecsles
    if duration > 1.0 and n_samples > 1:
        times = np.linspace(duration * 0.05, duration * 0.95, n_samples)
    else:
        times = np.array([0.0])

    frame_noises = []
    expected = src_w * src_h

    for ts in times:
        cmd = [
            "ffmpeg", "-v", "error", "-ss", f"{ts:.3f}",
            "-i", mp4_path, "-map", f"0:v:{stream_idx}",
            "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-",
        ]
        try:
            raw = subprocess.check_output(cmd)
        except subprocess.CalledProcessError:
            continue
        if len(raw) < expected:
            continue
        img = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(src_h, src_w).astype(np.float32)
        fn = _estimate_luma_flat_noise(img)
        if fn is not None:
            frame_noises.append(fn)

    if not frame_noises:
        return 0.65 # biztonsagos kozepes alapertelmezes hiba eseten
    return float(np.median(frame_noises))


def _resolve_auto_quality_from_noise(flat_noise, iso_med, sharpen_arg, denoise_arg):
    s_img = max(0.0, min(1.0, (flat_noise - 0.35) / 0.90))
    if iso_med is not None and iso_med > 0:
        s_iso = max(0.0, min(1.0, math.log2(max(iso_med, 50.0) / 80.0) / 3.5))
        score = 0.65 * s_img + 0.35 * s_iso
        iso_str = f"{iso_med:.0f}"
    else:
        score = s_img
        iso_str = "n/a"

    if score < 0.12:
        auto_dn, auto_sh, scene = 0.0, 0.35, "kulteri/tiszta"
    else:
        auto_dn = round(0.15 + 0.45 * score, 2)
        auto_sh = round(0.38 - 0.20 * score, 2)
        scene = "belteri/kozepes" if score < 0.65 else "sotet/zajos"

    final_sh = auto_sh if sharpen_arg is None else float(sharpen_arg)
    final_dn = auto_dn if denoise_arg is None else float(denoise_arg)
    print(
        f"Auto minoseg ({scene}): FlatNoise={flat_noise:.2f}, ISO={iso_str} (score={score:.2f}) -> "
        f"denoise={final_dn:.2f}{' (kezi)' if denoise_arg is not None else ' (auto)'}, "
        f"sharpen={final_sh:.2f}{' (kezi)' if sharpen_arg is not None else ' (auto)'}"
    )
    return final_sh, final_dn


def resolve_auto_quality(mp4_path, stream_idx, src_w, src_h, duration, iso_med, sharpen_arg, denoise_arg):
    if sharpen_arg is not None and denoise_arg is not None:
        return float(sharpen_arg), float(denoise_arg)

    flat_noise = estimate_clip_noise(mp4_path, stream_idx, src_w, src_h, duration)
    return _resolve_auto_quality_from_noise(flat_noise, iso_med, sharpen_arg, denoise_arg)


def _mp4_box(btype, payload):
    return struct.pack(">I4s", 8 + len(payload), btype) + payload


def _read_box_hdr(buf, pos, limit=None):
    if limit is not None and pos + 8 > limit:
        return None
    sz, bt = struct.unpack_from(">I4s", buf, pos)
    hdr = 8
    if sz == 1:
        if limit is not None and pos + 16 > limit:
            return None
        sz = struct.unpack_from(">Q", buf, pos + 8)[0]
        hdr = 16
    elif sz == 0:
        sz = (limit - pos) if limit is not None else 0
    if sz < hdr:
        return None
    return sz, bt, hdr


def inject_mp4_spatial_v2(mp4_path, stereo_mode="mono", is_180=None, udta_atoms=None, faststart=True): # streamelt Spatial Media v2 (st3d + sv3d/equi) + optionalis udta atomok + faststart MP4 iras
    mode_map = {"mono": 0, "top-bottom": 1, "left-right": 2}
    if stereo_mode not in mode_map:
        raise ValueError(f"Ismeretlen stereo_mode: {stereo_mode!r}")

    if is_180 is None:
        is_180 = (stereo_mode == "left-right")

    st3d = _mp4_box(b"st3d", struct.pack(">IB", 0, mode_map[stereo_mode]))
    svhd = _mp4_box(b"svhd", struct.pack(">I", 0) + b"vuze_cuda_render\x00")
    prhd = _mp4_box(b"prhd", struct.pack(">Iiii", 0, 0, 0, 0))
    if is_180:
        # equi version/flags=0, top=0, bottom=0, left=0x40000000 (0.25), right=0x40000000 (0.25) for VR180
        equi = _mp4_box(b"equi", struct.pack(">IIIII", 0, 0, 0, 0x40000000, 0x40000000))
    else:
        equi = _mp4_box(b"equi", struct.pack(">IIIII", 0, 0, 0, 0, 0))
    sv3d = _mp4_box(b"sv3d", svhd + _mp4_box(b"proj", prhd + equi))
    add_bytes = st3d + sv3d

    file_size = os.path.getsize(mp4_path)
    moov_pos = moov_sz = moov_hdr = None
    mdat_pos = None
    ftyp_end = 0

    with open(mp4_path, "rb") as f:
        pos = 0
        while pos + 8 <= file_size:
            f.seek(pos)
            raw = f.read(16)
            if len(raw) < 8:
                break
            sz, bt = struct.unpack_from(">I4s", raw, 0)
            hdr = 8
            if sz == 1:
                if len(raw) < 16:
                    break
                sz = struct.unpack_from(">Q", raw, 8)[0]
                hdr = 16
            elif sz == 0:
                sz = file_size - pos
            if sz < hdr:
                break
            if bt == b"ftyp" and ftyp_end == 0:
                ftyp_end = pos + sz
            elif bt == b"moov":
                moov_pos, moov_sz, moov_hdr = pos, sz, hdr
            elif bt == b"mdat" and mdat_pos is None:
                mdat_pos = pos
            pos += sz

        if moov_pos is None:
            raise RuntimeError(f"Nem talalhato moov box: {mp4_path}")
        f.seek(moov_pos)
        moov = bytearray(f.read(moov_sz))

    def find_child(buf, start, stop, target):
        p = start
        while p + 8 <= stop:
            info = _read_box_hdr(buf, p, stop)
            if info is None:
                break
            sz, bt, hdr = info
            if bt == target:
                return p, sz, hdr
            p += sz
        return None

    # Video track (hdlr == b'vide') -> mdia -> minf -> stbl -> stsd -> elso sample entry
    p = moov_hdr
    target_chain = None
    while p + 8 <= len(moov):
        info = _read_box_hdr(moov, p, len(moov))
        if info is None:
            break
        t_sz, t_bt, t_hdr = info
        if t_bt == b"trak":
            mdia = find_child(moov, p + t_hdr, p + t_sz, b"mdia")
            if mdia:
                hdlr = find_child(moov, mdia[0] + mdia[2], mdia[0] + mdia[1], b"hdlr")
                if hdlr and hdlr[0] + hdlr[2] + 12 <= len(moov) and moov[hdlr[0] + hdlr[2] + 8:hdlr[0] + hdlr[2] + 12] == b"vide":
                    minf = find_child(moov, mdia[0] + mdia[2], mdia[0] + mdia[1], b"minf")
                    stbl = find_child(moov, minf[0] + minf[2], minf[0] + minf[1], b"stbl") if minf else None
                    stsd = find_child(moov, stbl[0] + stbl[2], stbl[0] + stbl[1], b"stsd") if stbl else None
                    if stsd:
                        se_pos = stsd[0] + stsd[2] + 8 # version/flags (4) + entry_count (4)
                        se_info = _read_box_hdr(moov, se_pos, stsd[0] + stsd[1])
                        if se_info is not None:
                            se_sz, _, se_hdr = se_info
                            target_chain = [
                                (0, moov_sz, moov_hdr),
                                (p, t_sz, t_hdr),
                                mdia, minf, stbl, stsd,
                                (se_pos, se_sz, se_hdr),
                            ]
                            break
        p += t_sz

    if target_chain is None:
        raise RuntimeError(f"Nem talalhato video sav a moov-ban: {mp4_path}")

    se_pos, se_sz, _ = target_chain[-1]
    se_end = se_pos + se_sz
    child_start = se_pos + 86 # fix VisualSampleEntry fejlec (hev1/hvc1/avc1)
    if child_start > se_end:
        raise RuntimeError(f"Ervenytelen VisualSampleEntry meret ({se_sz}): {mp4_path}")

    # Idempotens takaritas: meglevo st3d / sv3d gyermek boxok eltavolitasa
    kept_children = bytearray()
    cp = child_start
    removed_bytes = 0
    while cp + 8 <= se_end:
        info = _read_box_hdr(moov, cp, se_end)
        if info is None:
            kept_children.extend(moov[cp:se_end])
            break
        csz, cbt, _ = info
        if cbt in (b"st3d", b"sv3d"):
            removed_bytes += csz
        else:
            kept_children.extend(moov[cp:cp + csz])
        cp += csz

    new_children = bytes(kept_children) + add_bytes
    delta = len(add_bytes) - removed_bytes
    old_moov_len = moov_sz

    # Meretek frissitese az osszes szulo boxban (sample_entry -> stsd -> stbl -> minf -> mdia -> trak -> moov)
    for bpos, bsz, bhdr in target_chain:
        new_sz = bsz + delta
        if bhdr == 16:
            struct.pack_into(">Q", moov, bpos + 8, new_sz)
        else:
            if new_sz > 0xFFFFFFFF:
                raise RuntimeError("A 32-bites MP4 box meret tulcsordulna (64-bit fejlec szukseges).")
            struct.pack_into(">I", moov, bpos, new_sz)

    moov[child_start:se_end] = new_children

    if udta_atoms:
        udta_items = [(k, v) for k, v in udta_atoms.items() if v]
        if udta_items:
            replace_types = {k for k, _ in udta_items}
            add_udta = b"".join(_mp4_box(k, v) for k, v in udta_items)
            udta_box = find_child(moov, moov_hdr, len(moov), b"udta")
            if udta_box is not None:
                u_pos, u_sz, u_hdr = udta_box
                u_end = u_pos + u_sz
                kept_udta = bytearray()
                up = u_pos + u_hdr
                while up + 8 <= u_end:
                    uinfo = _read_box_hdr(moov, up, u_end)
                    if uinfo is None:
                        kept_udta.extend(moov[up:u_end])
                        break
                    ucsz, ucbt, _ = uinfo
                    if ucbt not in replace_types:
                        kept_udta.extend(moov[up:up + ucsz])
                    up += ucsz
                new_udta_payload = bytes(kept_udta) + add_udta
                new_udta_sz = u_hdr + len(new_udta_payload)
                if u_hdr == 16:
                    struct.pack_into(">Q", moov, u_pos + 8, new_udta_sz)
                else:
                    if new_udta_sz > 0xFFFFFFFF:
                        raise RuntimeError("A 32-bites udta box meret tulcsordulna.")
                    struct.pack_into(">I", moov, u_pos, new_udta_sz)
                moov[u_pos + u_hdr:u_end] = new_udta_payload
            else:
                moov.extend(_mp4_box(b"udta", add_udta))
            new_moov_sz = len(moov)
            if moov_hdr == 16:
                struct.pack_into(">Q", moov, 8, new_moov_sz)
            else:
                if new_moov_sz > 0xFFFFFFFF:
                    raise RuntimeError("A 32-bites moov box meret tulcsordulna.")
                struct.pack_into(">I", moov, 0, new_moov_sz)

    delta = len(moov) - old_moov_len
    old_moov_end = moov_pos + old_moov_len
    moov_before_mdat = (mdat_pos is not None and moov_pos < mdat_pos)
    insert_pos = ftyp_end
    moov_len = len(moov)

    def _walk_offsets(buf, start, stop, shift_fn, mutate):
        q = start
        while q + 8 <= stop:
            info = _read_box_hdr(buf, q, stop)
            if info is None:
                break
            sz, bt, hdr = info
            if bt in (b"moov", b"trak", b"mdia", b"minf", b"stbl"):
                if not _walk_offsets(buf, q + hdr, min(q + sz, stop), shift_fn, mutate):
                    return False
            elif bt == b"stco":
                cnt = struct.unpack_from(">I", buf, q + hdr + 4)[0]
                for i in range(cnt):
                    o = q + hdr + 8 + i * 4
                    val = struct.unpack_from(">I", buf, o)[0]
                    nv = shift_fn(val)
                    if nv < 0 or nv > 0xFFFFFFFF:
                        return False
                    if mutate and nv != val:
                        struct.pack_into(">I", buf, o, nv)
            elif bt == b"co64":
                cnt = struct.unpack_from(">I", buf, q + hdr + 4)[0]
                for i in range(cnt):
                    o = q + hdr + 8 + i * 8
                    val = struct.unpack_from(">Q", buf, o)[0]
                    nv = shift_fn(val)
                    if nv < 0:
                        return False
                    if mutate and nv != val:
                        struct.pack_into(">Q", buf, o, nv)
            q += sz
        return True

    def _shift_move_front(val):
        if insert_pos <= val < moov_pos:
            return val + moov_len
        if val >= old_moov_end:
            return val + delta
        return val

    want_move_front = bool(faststart) and (not moov_before_mdat) and (mdat_pos is not None) and (0 < insert_pos <= mdat_pos)
    if want_move_front:
        if not _walk_offsets(moov, 0, len(moov), _shift_move_front, mutate=False):
            # Near-4GB stco file would overflow 32-bit offsets if moov moved ahead of mdat
            want_move_front = False

    if want_move_front:
        _walk_offsets(moov, 0, len(moov), _shift_move_front, mutate=True)
        tmp_path = mp4_path + ".spatial.tmp"
        chunk_sz = 16 * 1024 * 1024
        try:
            with open(mp4_path, "rb") as fin, open(tmp_path, "wb") as fout:
                # 1) [0 .. insert_pos) (ftyp)
                rem = insert_pos
                while rem > 0:
                    buf = fin.read(min(chunk_sz, rem))
                    if not buf:
                        break
                    fout.write(buf)
                    rem -= len(buf)
                # 2) relocated moov (before mdat -> true faststart)
                fout.write(moov)
                # 3) [insert_pos .. moov_pos) (mdat and any pre-moov boxes)
                fin.seek(insert_pos)
                rem = moov_pos - insert_pos
                while rem > 0:
                    buf = fin.read(min(chunk_sz, rem))
                    if not buf:
                        break
                    fout.write(buf)
                    rem -= len(buf)
                # 4) [old_moov_end .. file_size) (any trailing boxes)
                fin.seek(old_moov_end)
                while True:
                    buf = fin.read(chunk_sz)
                    if not buf:
                        break
                    fout.write(buf)
            os.replace(tmp_path, mp4_path)
        except Exception:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
            raise
        return

    if not moov_before_mdat and delta == 0:
        with open(mp4_path, "r+b") as f:
            f.seek(moov_pos)
            f.write(moov)
        return

    if not moov_before_mdat and old_moov_end == file_size:
        # Gyors ut (ha faststart ki van kapcsolva vagy stco tulcsordulna)
        with open(mp4_path, "r+b") as f:
            f.seek(moov_pos)
            f.write(moov)
            f.truncate()
        return

    if moov_before_mdat and delta != 0:
        if not _walk_offsets(moov, 0, len(moov), lambda v: (v + delta) if v >= old_moov_end else v, mutate=True):
            raise RuntimeError("stco/co64 eltolas tulcsordulas.")

    # Streamelt ujrairas 16 MB-os darabokban (>4 GB fajlokhoz is biztonsagos)
    tmp_path = mp4_path + ".spatial.tmp"
    chunk_sz = 16 * 1024 * 1024
    try:
        with open(mp4_path, "rb") as fin, open(tmp_path, "wb") as fout:
            rem = moov_pos
            while rem > 0:
                buf = fin.read(min(chunk_sz, rem))
                if not buf:
                    break
                fout.write(buf)
                rem -= len(buf)
            fout.write(moov)
            fin.seek(old_moov_end)
            while True:
                buf = fin.read(chunk_sz)
                if not buf:
                    break
                fout.write(buf)
        os.replace(tmp_path, mp4_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _format_capture_dates(ts):
    dt_local = datetime.fromtimestamp(float(ts)).astimezone()
    dt_utc = datetime.fromtimestamp(float(ts), tz=timezone.utc)
    return {
        "exif_local": dt_local.strftime("%Y:%m:%d %H:%M:%S"),
        "xmp_local": dt_local.isoformat(timespec="seconds"),
        "qt_utc": dt_utc.strftime("%Y:%m:%d %H:%M:%S"),
        "ffmpeg_utc": dt_utc.strftime("%Y-%m-%dT%H:%M:%S.000000Z"),
    }


def update_file_capture_date(path, capture_ts):
    """Update EXIF/XMP/QuickTime + filesystem timestamps in-place without re-encoding."""
    ext = os.path.splitext(path)[1].lower()
    if ext not in (".jpg", ".jpeg", ".mp4", ".mov"):
        return False, f"Unsupported extension: {ext}"
    if not os.path.isfile(path):
        return False, f"File not found: {path}"
    cd = _format_capture_dates(capture_ts)
    exiftool = find_exiftool()
    if exiftool:
        if ext in (".jpg", ".jpeg"):
            cmd = [
                exiftool, "-overwrite_original",
                f"-EXIF:DateTimeOriginal={cd['exif_local']}",
                f"-EXIF:CreateDate={cd['exif_local']}",
                f"-EXIF:ModifyDate={cd['exif_local']}",
                f"-XMP-exif:DateTimeOriginal={cd['exif_local']}",
                f"-XMP-xmp:CreateDate={cd['xmp_local']}",
                f"-XMP-xmp:ModifyDate={cd['xmp_local']}",
                path,
            ]
        else:
            cmd = [
                exiftool, "-overwrite_original", "-n", "-api", "largefilesupport",
                f"-QuickTime:CreateDate={cd['qt_utc']}",
                f"-QuickTime:ModifyDate={cd['qt_utc']}",
                f"-QuickTime:TrackCreateDate={cd['qt_utc']}",
                f"-QuickTime:TrackModifyDate={cd['qt_utc']}",
                f"-QuickTime:MediaCreateDate={cd['qt_utc']}",
                f"-QuickTime:MediaModifyDate={cd['qt_utc']}",
                f"-XMP-xmp:CreateDate={cd['xmp_local']}",
                f"-XMP-xmp:ModifyDate={cd['xmp_local']}",
                path,
            ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            return False, (res.stderr or res.stdout or f"exiftool rc={res.returncode}").strip()
    try:
        ts = float(capture_ts)
        os.utime(path, (ts, ts))
    except OSError as exc:
        return False, str(exc)
    return True, ""


def update_saved_dates_batch(file_ts_pairs, progress_cb=None, cancel_event=None):
    """Batch-update EXIF/XMP/QuickTime + filesystem timestamps for already-rendered files."""
    pairs = [(p, float(ts)) for p, ts in file_ts_pairs if p and os.path.isfile(p)]
    total = len(pairs)
    if total == 0:
        return 0, []

    jpg_pairs = [(p, ts) for p, ts in pairs if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg")]
    vid_pairs = [(p, ts) for p, ts in pairs if os.path.splitext(p)[1].lower() in (".mp4", ".mov")]
    ok_cnt = 0
    done = 0
    errs = []
    exiftool = find_exiftool()

    chunk_sz = 12
    for i in range(0, len(jpg_pairs), chunk_sz):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Date update cancelled.")
        chunk = jpg_pairs[i:i + chunk_sz]
        chunk_ok = True
        if exiftool:
            tmp_path = None
            try:
                lines = []
                for idx, (p, ts) in enumerate(chunk):
                    cd = _format_capture_dates(ts)
                    if idx > 0:
                        lines.append("-execute")
                    lines.extend([
                        "-overwrite_original",
                        f"-EXIF:DateTimeOriginal={cd['exif_local']}",
                        f"-EXIF:CreateDate={cd['exif_local']}",
                        f"-EXIF:ModifyDate={cd['exif_local']}",
                        f"-XMP-exif:DateTimeOriginal={cd['exif_local']}",
                        f"-XMP-xmp:CreateDate={cd['xmp_local']}",
                        f"-XMP-xmp:ModifyDate={cd['xmp_local']}",
                        p,
                    ])
                with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".args", delete=False) as tf:
                    tf.write("\n".join(lines) + "\n")
                    tmp_path = tf.name
                res = subprocess.run(
                    [exiftool, "-charset", "filename=utf8", "-@", tmp_path],
                    capture_output=True, text=True,
                )
                if res.returncode != 0:
                    chunk_ok = False
            except Exception as exc:
                chunk_ok = False
                errs.append((os.path.basename(chunk[0][0]), str(exc)))
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    try:
                        os.remove(tmp_path)
                    except OSError:
                        pass

        for p, ts in chunk:
            if chunk_ok:
                try:
                    os.utime(p, (ts, ts))
                    ok_cnt += 1
                except OSError as exc:
                    errs.append((os.path.basename(p), str(exc)))
            else:
                ok_one, err_one = update_file_capture_date(p, ts)
                if ok_one:
                    ok_cnt += 1
                else:
                    errs.append((os.path.basename(p), err_one))
            done += 1
            if progress_cb is not None:
                progress_cb(done, total, os.path.basename(p))

    for p, ts in vid_pairs:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Date update cancelled.")
        ok_one, err_one = update_file_capture_date(p, ts)
        if ok_one:
            ok_cnt += 1
        else:
            errs.append((os.path.basename(p), err_one))
        done += 1
        if progress_cb is not None:
            progress_cb(done, total, os.path.basename(p))

    return ok_cnt, errs


def apply_spatial_metadata(mp4_path, stereo_mode="left-right", udta_atoms=None, meta_tags=None): # VLC- es Quest 3-kompatibilis Spatial Media v1 + v2 + Vuze telemetry metadata beleirasa
    capture_ts = meta_tags.get("capture_ts") if (meta_tags and meta_tags.get("capture_ts") is not None) else None
    exiftool = shutil.which("exiftool") or shutil.which("exiftool.exe")
    if exiftool:
        proj_type = "half_equirectangular" if stereo_mode == "left-right" else "equirectangular"
        cmd = [
            exiftool, "-overwrite_original", "-n", "-api", "largefilesupport",
            "-XMP-GSpherical:Spherical=true",
            "-XMP-GSpherical:Stitched=true",
            f"-XMP-GSpherical:StereoMode={stereo_mode}",
            f"-XMP-GSpherical:ProjectionType={proj_type}",
        ]
        if meta_tags:
            cmd += [
                "-XMP-tiff:Make=Humaneyes",
                "-XMP-tiff:Model=Vuze XR",
                "-XMP-xmp:CreatorTool=vuze_cuda_render",
            ]
            if meta_tags.get("serial"):
                cmd.append(f"-XMP-exifEX:SerialNumber={meta_tags['serial']}")
                cmd.append(f"-XMP-aux:SerialNumber={meta_tags['serial']}")
            if meta_tags.get("comment"):
                cmd.append(f"-QuickTime:Comment={meta_tags['comment']}")
                cmd.append(f"-XMP-dc:Description={meta_tags['comment']}")
        if capture_ts is not None:
            cd = _format_capture_dates(capture_ts)
            cmd += [
                f"-QuickTime:CreateDate={cd['qt_utc']}",
                f"-QuickTime:ModifyDate={cd['qt_utc']}",
                f"-QuickTime:TrackCreateDate={cd['qt_utc']}",
                f"-QuickTime:TrackModifyDate={cd['qt_utc']}",
                f"-QuickTime:MediaCreateDate={cd['qt_utc']}",
                f"-QuickTime:MediaModifyDate={cd['qt_utc']}",
                f"-XMP-xmp:CreateDate={cd['xmp_local']}",
                f"-XMP-xmp:ModifyDate={cd['xmp_local']}",
            ]
        cmd.append(mp4_path)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            print(f"Spatial metadata beleirva ({stereo_mode}, {proj_type}, VLC/Quest 3-kompatibilis): {mp4_path}")
        else:
            print(f"FIGYELEM: exiftool hiba ({res.stderr.strip()}), XMP metadata kihagyva.")
    else:
        print("FIGYELEM: exiftool nem talalhato a PATH-ban, XMP metadata kihagyva.")

    # Binary Spatial Media v2 (st3d + sv3d/equi) es moov/udta atomok az exiftool utan, hogy ne torolje oket
    mode_map = {"mono": 0, "top-bottom": 1, "left-right": 2}
    if stereo_mode in mode_map or udta_atoms:
        inject_mp4_spatial_v2(
            mp4_path,
            stereo_mode=(stereo_mode if stereo_mode in mode_map else "left-right"),
            udta_atoms=udta_atoms,
        )
        if stereo_mode in mode_map:
            bounds_note = ", 180 bounds" if stereo_mode == "left-right" else ""
            print(f"Spatial Media v2 (st3d={mode_map[stereo_mode]} + sv3d/equi{bounds_note}) beleirva: {mp4_path}")

    if capture_ts is not None:
        try:
            ts = float(capture_ts)
            os.utime(mp4_path, (ts, ts))
        except OSError:
            pass


def _put_with_stop(q, item, stop_event):
    while not stop_event.is_set():
        try:
            q.put(item, timeout=0.5)
            return True
        except queue.Full:
            continue
    return False


def reader_worker(dec_left, dec_right, frame_bytes, q_in, stop_event, err_box): # deadlock-vedett olvaso szal
    try:
        while not stop_event.is_set():
            b_left = dec_left.stdout.read(frame_bytes)
            b_right = dec_right.stdout.read(frame_bytes)
            if len(b_left) < frame_bytes or len(b_right) < frame_bytes:
                _put_with_stop(q_in, None, stop_event)
                break
            if not _put_with_stop(q_in, (b_left, b_right), stop_event):
                break
    except Exception as e:
        err_box.append(f"Olvaso szal hiba: {e}")
        stop_event.set()


def writer_worker(enc, q_out, stop_event, err_box, out_slots_np=None, q_free=None): # deadlock-vedett aszinkron iro szal
    try:
        while not stop_event.is_set():
            try:
                item = q_out.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break
            if out_slots_np is not None:
                slot_idx, ev_copy = item
                try:
                    ev_copy.synchronize()
                    enc.stdin.write(memoryview(out_slots_np[slot_idx]))
                finally:
                    q_free.put(slot_idx)
            else:
                enc.stdin.write(memoryview(item))
    except Exception as e:
        err_box.append(f"Iro szal hiba: {e}")
        stop_event.set()


_ENCODER_CACHE = {}


def _get_selected_cuda_index():
    try:
        idx = int(os.environ.get("VUZE_GPU_INDEX", "0"))
    except ValueError:
        idx = 0
    cnt = torch.cuda.device_count()
    if cnt <= 0:
        return 0
    return idx if 0 <= idx < cnt else 0


def _select_device():
    if torch.cuda.is_available():
        idx = _get_selected_cuda_index()
        try:
            torch.cuda.set_device(idx)
        except Exception:
            idx = 0
        return torch.device(f"cuda:{idx}")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _ffmpeg_has_encoder(enc_name):
    if enc_name in _ENCODER_CACHE:
        return _ENCODER_CACHE[enc_name]
    ok = False
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
        ok = (enc_name in out)
    except Exception:
        ok = False
    _ENCODER_CACHE[enc_name] = ok
    return ok


def _double_fps_str(fps_str):
    if "/" in str(fps_str):
        num, den = map(int, str(fps_str).split("/"))
        return f"{num * 2}/{den}"
    return f"{float(fps_str) * 2.0:.6f}"


def render_vuze(
    mp4_path,
    out_path,
    mode="both",
    eye_size=2880,
    cq=17,
    smooth_sec=0.8,
    imu_map="-y,x,z",
    sync_ms=None,
    gyro_scale=1.0,
    kp=None,
    ki=None,
    swap_eyes=False,
    all_audio=False,
    bit10=True,
    sharpen=None,
    denoise=None,
    rs_ms=15.0,
    lens_repair="auto",
    repair_strength=1.0,
    repair_stride=2,
    seam_align=True,
    seam_align_stride=2,
    northlock=1,
    temporal_repair=True,
    mask_expand=36.0,
    stereo_vfix=1,
    auto_wb=1,
    interp=False,
    interp_scale=0.5,
    ai_denoise=False,
    ai_denoise_strength=1.0,
    ai_denoise_cb=None,
    cancel_event=None,
    capture_timestamp=None,
): # optimalizalt batch-elt CUDA/MPS + 10-bit NVENC/VideoToolbox pipeline
    if capture_timestamp is not None:
        eff_capture_ts = float(capture_timestamp)
    else:
        try:
            eff_capture_ts = float(os.stat(mp4_path).st_mtime)
        except OSError:
            eff_capture_ts = None
    if eye_size <= 0 or eye_size % 2 != 0:
        raise ValueError(f"Az --eye erteknek pozitiv paros szamnak kell lennie, kapott: {eye_size}")
    if mode not in ("none", "shake", "horizon", "both"):
        raise ValueError(f"Ismeretlen stabilizacio mod: {mode!r}")
    if sharpen is not None and not (0.0 <= sharpen <= 1.0):
        raise ValueError(f"A --sharpen erteknek 0.0 es 1.0 kozott kell lennie, kapott: {sharpen}")
    if denoise is not None and not (0.0 <= denoise <= 1.0):
        raise ValueError(f"A --denoise erteknek 0.0 es 1.0 kozott kell lennie, kapott: {denoise}")
    seam_align_stride = int(seam_align_stride)
    if seam_align_stride < 1:
        raise ValueError(f"A --seam-align-stride erteknek >= 1 egesz szamnak kell lennie, kapott: {seam_align_stride}")

    device = _select_device()
    use_cuda = (device.type == "cuda")
    use_mps = (device.type == "mps")
    grid_mode = "bilinear" if use_mps else "bicubic"
    if use_mps:
        print("Apple Silicon MPS GPU aktiv.")
    elif not use_cuda:
        print("FIGYELEM: CUDA/MPS nem elerheto, CPU dekodolas + libx265 enkoder hasznalata.")

    atoms = extract_vuze_atoms(mp4_path)
    cam_set = parse_opencv_yaml(atoms["cali"])
    lcrp = [int(x) for x in atoms["lcrp"].decode().split()[:2]] if "lcrp" in atoms else [0, 0]
    rcrp = [int(x) for x in atoms["rcrp"].decode().split()[:2]] if "rcrp" in atoms else [0, 0]
    scfg = atoms.get("scfg", b"180").decode("ascii", errors="ignore").strip()
    is_360 = (scfg == "360")
    if is_360:
        print("Mod: 2D 360 equirectangular (mono)")
        left_eye, right_eye = resolve_cam_mapping_360(cam_set, lcrp, rcrp) # left_eye=CAM_0 elso, right_eye=CAM_1 hatso
    else:
        print("Mod: 3D 180 SBS (left-right)")
        left_eye, right_eye = resolve_eye_mapping(cam_set, lcrp, rcrp, swap_eyes=swap_eyes)
    src_w, src_h, fps, nb_frames, fps_str = get_video_info(mp4_path)
    if src_w % 2 != 0 or src_h % 2 != 0:
        raise ValueError(f"A forras felbontas ({src_w}x{src_h}) nem paros.")

    bmdt_info = parse_bmdt(atoms["bmdt"]) if "bmdt" in atoms else None
    iso_med = bmdt_info["iso_med"] if bmdt_info is not None else None

    if (mode == "none" and rs_ms == 0.0) or bmdt_info is None:
        if bmdt_info is None and (mode != "none" or rs_ms != 0.0):
            print("FIGYELEM: Nincs bmdt IMU atom a fajlban -> stabilizacio es rolling shutter automatikusan kikapcsolva.")
        stab_mats = [np.eye(3, dtype=np.float32)]
        rs_rotvecs = None
    else:
        t_imu, gyro, acc = bmdt_info["t"], bmdt_info["gyro"], bmdt_info["acc"]
        if nb_frames <= 0:
            nb_frames = max(int(round((t_imu[-1] - t_imu[0]) * fps)), 1)
            print(f"FIGYELEM: nb_frames hianyzik, becsult kepkockaszam IMU alapjan: {nb_frames}")
        kp_eff, ki_eff = resolve_auto_mahony_gains(t_imu, gyro, acc, imu_map, kp, ki)
        sync_ms_eff = resolve_auto_sync_ms(
            mp4_path, left_eye["stream_idx"], bmdt_info, nb_frames, fps, imu_map, gyro_scale, sync_ms
        )
        use_northlock = bool(is_360 and int(northlock) == 1 and mode != "none")
        stab_mats, rs_rotvecs = compute_stab_matrices(
            t_imu, gyro, acc, nb_frames, fps, mode,
            smooth_sec=smooth_sec, imu_map=imu_map, sync_ms=sync_ms_eff,
            gyro_scale=gyro_scale, kp=kp_eff, ki=ki_eff, rs_ms=rs_ms,
            northlock=use_northlock,
        )

    duration = (nb_frames / fps) if (nb_frames > 0 and fps > 0) else 0.0
    sharpen, denoise = resolve_auto_quality(
        mp4_path, left_eye["stream_idx"], src_w, src_h, duration, iso_med, sharpen, denoise
    )

    out_w, out_h = eye_size * 2, eye_size
    if is_360:
        dirs_y = build_base_dirs_360(out_w, out_h, device)
        dirs_uv = build_base_dirs_360(out_w // 2, out_h // 2, device)
    else:
        dirs_y = build_base_dirs_180(eye_size, eye_size, device)
        dirs_uv = build_base_dirs_180(eye_size // 2, eye_size // 2, device)
    cam_params = prepare_batched_cam_params(
        [cam_set[left_eye["cam_key"]], cam_set[right_eye["cam_key"]]],
        [left_eye["crop"], right_eye["crop"]],
        device,
    )

    serial = atoms.get("slno", b"").decode("ascii", errors="ignore").strip()
    defect_profile = load_defect_profile(serial, lens_repair)
    repair_states = None
    raw_masks_360 = [None, None]
    raw_masks_core_360 = [None, None]
    mask_strengths_360 = [1.0, 1.0]
    if defect_profile is not None:
        if is_360:
            # 360 modban lencse-fuggetlen (CAM_0 / CAM_1) lagy maszk-atvetel (bovitett) + dehaze (eredeti mag)
            sensor_size = defect_profile.get("sensor_size", [3040, 3040])
            base_dir = defect_profile["_base_dir"]
            cams_info = (left_eye, right_eye)
            active_cams = []
            for d in defect_profile["defects"]:
                ck = d.get("cam_key")
                if ck == cams_info[0]["cam_key"]:
                    ci = 0
                elif ck == cams_info[1]["cam_key"]:
                    ci = 1
                else:
                    continue
                mp = os.path.join(base_dir, d["mask_png"])
                if os.path.isfile(mp):
                    s_np = read_gray_png(mp, int(sensor_size[0]), int(sensor_size[1]))
                    s_t = torch.from_numpy(s_np).unsqueeze(0).unsqueeze(0).to(device).float()
                    m_core = crop_sensor_mask_for_video(s_t, cams_info[ci]["crop"], src_w, src_h)
                    raw_masks_core_360[ci] = m_core if raw_masks_core_360[ci] is None else torch.maximum(raw_masks_core_360[ci], m_core)
                    m_exp = expand_360_sensor_mask(m_core, expand_px=mask_expand) if mask_expand > 0.0 else m_core
                    raw_masks_360[ci] = m_exp if raw_masks_360[ci] is None else torch.maximum(raw_masks_360[ci], m_exp)
                    mask_strengths_360[ci] = float(d.get("strength", 1.15))
                    if ck not in active_cams:
                        active_cams.append(ck)
            if active_cams:
                print(f"360 varrat-maszk aktiv ({', '.join(active_cams)}): lagy atvetel a masik lencserol + optikai dehaze.")
        else:
            repair_states = prepare_video_repair(
                defect_profile, cam_set, left_eye, right_eye, src_w, src_h, eye_size, device
            )
            track_video_4p_pass1(
                mp4_path, repair_states, left_eye, right_eye,
                dirs_y, cam_params, stab_mats, rs_rotvecs,
                src_w, src_h, nb_frames, use_cuda, device,
                stride=repair_stride,
            )

    inv_dist_360 = 0.0
    if is_360 and seam_align:
        inv_dist_360 = calibrate_360_seam(
            mp4_path, left_eye, right_eye, cam_params, raw_masks_360, src_w, src_h, duration, device
        )

    temporal_states = None
    if is_360 and defect_profile is not None and repair_strength > 0.0 and temporal_repair and mode != "none":
        temporal_states = prepare_360_temporal_donors(
            mp4_path, defect_profile, cam_set, left_eye, right_eye, cam_params, raw_masks_360,
            dirs_uv, stab_mats, rs_rotvecs, inv_dist_360,
            src_w, src_h, out_w, out_h, fps, nb_frames, device,
            project_360_fn=project_fisheye_360_batched_pair,
            blend_weights_fn=compute_360_blend_weights,
        )

    base_grids_360 = None
    if is_360 and seam_align:
        base_grids_360 = (
            _make_norm_xy_grids(out_h, out_w, device),
            _make_norm_xy_grids(out_h // 2, out_w // 2, device),
        )

    hw_dec = ["-hwaccel", "cuda"] if use_cuda else []
    dec_left = subprocess.Popen(
        ["ffmpeg", "-v", "error"] + hw_dec + [
            "-i", mp4_path, "-map", f"0:v:{left_eye['stream_idx']}",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
        ],
        stdout=subprocess.PIPE,
    )
    dec_right = subprocess.Popen(
        ["ffmpeg", "-v", "error"] + hw_dec + [
            "-i", mp4_path, "-map", f"0:v:{right_eye['stream_idx']}",
            "-f", "rawvideo", "-pix_fmt", "yuv420p", "-",
        ],
        stdout=subprocess.PIPE,
    )

    audio_map = "1:a?" if all_audio else "1:a:0?"
    if use_cuda:
        if bit10:
            in_pix_fmt = "p010le"
            out_pix_fmt = "p010le"
            profile_args = ["-profile:v", "main10"]
        else:
            in_pix_fmt = "yuv420p"
            out_pix_fmt = "yuv420p"
            profile_args = []
        nvenc_lookahead = "16" if (out_w * out_h >= 12_000_000) else "32"
        gpu_idx = device.index if (device.type == "cuda" and device.index is not None) else 0
        v_enc_args = [
            "-c:v", "hevc_nvenc", "-gpu", str(gpu_idx), "-preset", "p6", "-tune", "hq",
        ] + profile_args + [
            "-rc", "vbr", "-cq", str(cq), "-b:v", "0",
            "-multipass", "qres", "-spatial-aq", "1", "-aq-strength", "8",
            "-temporal-aq", "1", "-rc-lookahead", nvenc_lookahead, "-b_ref_mode", "middle",
            "-tag:v", "hvc1",
        ]
    elif sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64") and _ffmpeg_has_encoder("hevc_videotoolbox"):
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

    ai_denoiser = None
    frame_iso = None
    ai_dn_info = ""
    if bool(ai_denoise):
        from vuze_fastdvdnet import AdaptiveFastDVDnet
        try:
            print(f"FastDVDnet AI denoise betoltese (no tiling, strength={ai_denoise_strength:.2f})...")
            ai_denoiser = AdaptiveFastDVDnet(
                device, is_360=is_360, strength=ai_denoise_strength
            )
            frame_iso = build_frame_iso(bmdt_info, nb_frames, fps)
            ai_dn_info = f" | AI Denoise=FastDVDnet (ISO>=400/sotet)"
        except Exception as exc:
            print(f"FIGYELEM: FastDVDnet kihagyva ({exc}), normal bilaterali szures marad.")
            ai_denoiser = None

    interpolator = None
    out_fps_str = fps_str
    interp_info = ""
    if bool(interp):
        from vuze_rife import RifeInterpolator
        print(f"RIFE v4.25 2x FPS interpolator betoltese (scale={interp_scale})...")
        interpolator = RifeInterpolator(device, is_360=is_360, flow_scale=interp_scale)
        out_fps_str = _double_fps_str(fps_str)
        interp_info = f" | 2x FPS=RIFE v4.25 (scale={interp_scale}, {out_fps_str})"

    seam_info = ""
    if is_360 and seam_align:
        seam_info = " | SeamAlign=stride 1 (minden frame)" if seam_align_stride == 1 else f" | SeamAlign=stride {seam_align_stride}"
    print(
        f"Pipeline: {'10-bit' if bit10 else '8-bit'} ({in_pix_fmt}) | "
        f"Denoise={denoise:.2f} | CAS sharpen={sharpen:.2f} | Rolling shutter={rs_ms:.1f} ms | fps={out_fps_str}{seam_info}{ai_dn_info}{interp_info}"
    )

    if use_cuda:
        gc.collect()
        torch.cuda.empty_cache()
    elif use_mps and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        gc.collect()
        torch.mps.empty_cache()

    enc_meta_args = ["-map_metadata", "1"]
    if eff_capture_ts is not None:
        enc_meta_args += ["-metadata", f"creation_time={_format_capture_dates(eff_capture_ts)['ffmpeg_utc']}"]

    enc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", in_pix_fmt,
            "-s", f"{out_w}x{out_h}", "-r", out_fps_str,
            "-i", "-", "-i", mp4_path,
            "-map", "0:v:0", "-map", audio_map,
        ] + enc_meta_args + v_enc_args + [
            "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709",
            "-pix_fmt", out_pix_fmt, "-c:a", "copy", out_path,
        ],
        stdin=subprocess.PIPE,
    )

    y_size = src_w * src_h
    frame_bytes = y_size * 3 // 2
    # Dupla pinned bemeneti buffer (H2D DMA versenyhelyzet nelkul, slot event-tel)
    raw_cpu_slots = [torch.empty((2, frame_bytes), dtype=torch.uint8, pin_memory=use_cuda) for _ in range(2)]
    raw_cpu_nps = [s.numpy() for s in raw_cpu_slots]
    in_events = [None, None]
    pix_dtype = torch.float16 if use_cuda else torch.float32

    out_numel = out_w * out_h * 3 // 2
    out_dtype = torch.uint16 if bit10 else torch.uint8
    if use_cuda:
        n_out_slots = 4
        out_slots = [torch.empty(out_numel, dtype=out_dtype, pin_memory=True) for _ in range(n_out_slots)]
        out_slots_np = [s.numpy() for s in out_slots]
        q_free = queue.Queue(maxsize=n_out_slots)
        for s_i in range(n_out_slots):
            q_free.put(s_i)
        copy_stream = torch.cuda.Stream()
    else:
        out_slots = out_slots_np = q_free = copy_stream = None

    q_in = queue.Queue(maxsize=4)
    q_out = queue.Queue(maxsize=4)
    stop_event = threading.Event()
    err_box = []

    t_read = threading.Thread(
        target=reader_worker,
        args=(dec_left, dec_right, frame_bytes, q_in, stop_event, err_box),
        daemon=True,
    )
    t_write = threading.Thread(
        target=writer_worker,
        args=(enc, q_out, stop_event, err_box, out_slots_np, q_free),
        daemon=True,
    )
    t_read.start()
    t_write.start()

    idx = 0
    g_y = g_uv = None
    g360_cache = None
    dy_seam_ema = None
    duv_seam_ema = None
    seam_shift_cache = None
    seam_last_idx = -1
    seam_last_R = None
    seam_computed_cnt = 0
    normal_eof = False
    use_half_proj_180 = (eye_size >= 1024 and eye_size % 2 == 0)
    stereo_vfixer = None
    if not is_360 and bool(stereo_vfix):
        stereo_vfixer = StereoVerticalFixer(eye_size, eye_size, device, stride=4, ema_alpha=0.25, swap_eyes=swap_eyes)
        print("180 SBS fuggoleges sztereo korrekcio: aktiv (stride=4)")
    wb_gains = None
    wb_mat_yuv = None
    if bool(auto_wb):
        wb_gains = estimate_video_wb_gains(mp4_path, left_eye["stream_idx"], duration, iso_val=iso_med)
        if wb_gains is not None:
            wb_mat_yuv = build_wb_yuv709_matrix(wb_gains, device)
            print(f"Auto WB: gain=(R={wb_gains[0]:.3f}, G={wb_gains[1]:.3f}, B={wb_gains[2]:.3f})")
        else:
            print("Auto WB: semleges kep (korrekcio nem szukseges)")

    out_frames = 0

    def _emit_frame(y_batch, uv_batch):
        nonlocal out_frames
        if is_360:
            sbs_y = y_batch[0, 0]
            sbs_u = uv_batch[0, 0]
            sbs_v = uv_batch[0, 1]
        else:
            sbs_y = torch.cat([y_batch[0, 0], y_batch[1, 0]], dim=1)
            sbs_u = torch.cat([uv_batch[0, 0], uv_batch[1, 0]], dim=1)
            sbs_v = torch.cat([uv_batch[0, 1], uv_batch[1, 1]], dim=1)

        # Non-mutating clamp so cached RIFE prev_y/prev_uv tensors are never altered in-place
        if in_pix_fmt == "p010le":
            if use_cuda:
                y10 = (torch.round(sbs_y.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) << 6).to(torch.uint16)
                u10 = (torch.round(sbs_u.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) << 6).to(torch.uint16)
                v10 = (torch.round(sbs_v.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) << 6).to(torch.uint16)
                uv10 = torch.stack([u10, v10], dim=-1)
                out_gpu = torch.cat([y10.reshape(-1), uv10.reshape(-1)])
            else:
                # MPS/CPU safe packing (avoid uint16 cast and bitwise_left_shift on MPS)
                y10 = torch.round(sbs_y.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) * 64
                u10 = torch.round(sbs_u.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) * 64
                v10 = torch.round(sbs_v.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32) * 64
                uv10 = torch.stack([u10, v10], dim=-1)
                out_gpu = torch.cat([y10.reshape(-1), uv10.reshape(-1)])
        elif in_pix_fmt == "yuv420p10le":
            if use_cuda:
                y10 = torch.round(sbs_y.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.uint16)
                u10 = torch.round(sbs_u.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.uint16)
                v10 = torch.round(sbs_v.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.uint16)
                out_gpu = torch.cat([y10.reshape(-1), u10.reshape(-1), v10.reshape(-1)])
            else:
                y10 = torch.round(sbs_y.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32)
                u10 = torch.round(sbs_u.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32)
                v10 = torch.round(sbs_v.clamp(0.0, 255.75) * 4.0).clamp(0.0, 1023.0).to(torch.int32)
                out_gpu = torch.cat([y10.reshape(-1), u10.reshape(-1), v10.reshape(-1)])
        else:
            y8 = sbs_y.clamp(0.0, 255.0).to(torch.uint8)
            u8 = sbs_u.clamp(0.0, 255.0).to(torch.uint8)
            v8 = sbs_v.clamp(0.0, 255.0).to(torch.uint8)
            out_gpu = torch.cat([y8.reshape(-1), u8.reshape(-1), v8.reshape(-1)])

        if use_cuda:
            ev_comp = torch.cuda.Event()
            ev_comp.record()
            slot = None
            while not stop_event.is_set():
                try:
                    slot = q_free.get(timeout=0.5)
                    break
                except queue.Empty:
                    continue
            if slot is None:
                return False
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(ev_comp)
                out_gpu.record_stream(copy_stream)
                out_slots[slot].copy_(out_gpu, non_blocking=True)
                ev_copy = torch.cuda.Event()
                ev_copy.record(copy_stream)
            if not _put_with_stop(q_out, (slot, ev_copy), stop_event):
                q_free.put(slot)
                return False
        else:
            out_np = out_gpu.cpu().numpy()
            if in_pix_fmt in ("p010le", "yuv420p10le") and out_np.dtype != np.uint16:
                out_np = out_np.astype(np.uint16, copy=False)
            if not _put_with_stop(q_out, out_np, stop_event):
                return False
        out_frames += 1
        return True

    ai_dn_stats = None
    ai_dn_log = None
    rife_stats = None
    try:
        with torch.no_grad():
            while not stop_event.is_set():
                if cancel_event is not None and cancel_event.is_set():
                    stop_event.set()
                    break
                try:
                    item = q_in.get(timeout=0.5)
                except queue.Empty:
                    continue
                if item is None:
                    normal_eof = True
                    break
                b_left, b_right = item
                in_slot = idx & 1
                if use_cuda and in_events[in_slot] is not None:
                    in_events[in_slot].synchronize()
                raw_cpu_nps[in_slot][0] = np.frombuffer(b_left, dtype=np.uint8)
                raw_cpu_nps[in_slot][1] = np.frombuffer(b_right, dtype=np.uint8)
                raw_gpu = raw_cpu_slots[in_slot].to(device, non_blocking=use_cuda)
                if use_cuda:
                    ev_in = torch.cuda.Event()
                    ev_in.record()
                    in_events[in_slot] = ev_in

                y = raw_gpu[:, :y_size].view(2, 1, src_h, src_w).float()
                uv = raw_gpu[:, y_size:].view(2, 2, src_h // 2, src_w // 2).float() - 128.0

                if is_360:
                    if mode != "none" or rs_rotvecs is not None or g360_cache is None:
                        Rm = stab_mats[min(idx, len(stab_mats) - 1)]
                        Rm_gpu = torch.from_numpy(Rm).to(device)
                        rs_gpu = None
                        if rs_rotvecs is not None:
                            rs_gpu = torch.from_numpy(rs_rotvecs[min(idx, len(rs_rotvecs) - 1)]).to(device)
                        g_y_b, v_y_b, g_uv_b, th_uv_b, v_uv_b, vs_uv_b = project_fisheye_360_batched_pair(
                            dirs_uv, cam_params, src_w, src_h, Rm_gpu, rs_gpu, inv_dist=inv_dist_360
                        )
                        v0_y, v1_y = v_y_b[0:1], v_y_b[1:2]
                        th0_uv, th1_uv = th_uv_b[0:1], th_uv_b[1:2]
                        v0_uv, v1_uv = v_uv_b[0:1], v_uv_b[1:2]
                        vs0_uv, vs1_uv = vs_uv_b[0:1], vs_uv_b[1:2]
                        m0_y = m0_uv = m1_y = m1_uv = None
                        mc0_y = mc0_uv = mc1_y = mc1_uv = None
                        mc0_uv_f32 = mc1_uv_f32 = None
                        if raw_masks_360[0] is not None:
                            m0_uv = F.grid_sample(raw_masks_360[0], g_uv_b[0:1], mode="bilinear", padding_mode="zeros", align_corners=False)
                            m0_y = F.interpolate(m0_uv, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
                            if mask_expand > 0.0 and raw_masks_core_360[0] is not None:
                                mc0_uv_f32 = F.grid_sample(raw_masks_core_360[0], g_uv_b[0:1], mode="bilinear", padding_mode="zeros", align_corners=False)
                                mc0_y = F.interpolate(mc0_uv_f32, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
                                mc0_uv = mc0_uv_f32.to(pix_dtype)
                        if raw_masks_360[1] is not None:
                            m1_uv = F.grid_sample(raw_masks_360[1], g_uv_b[1:2], mode="bilinear", padding_mode="zeros", align_corners=False)
                            m1_y = F.interpolate(m1_uv, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
                            if mask_expand > 0.0 and raw_masks_core_360[1] is not None:
                                mc1_uv_f32 = F.grid_sample(raw_masks_core_360[1], g_uv_b[1:2], mode="bilinear", padding_mode="zeros", align_corners=False)
                                mc1_y = F.interpolate(mc1_uv_f32, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
                                mc1_uv = mc1_uv_f32.to(pix_dtype)
                        w0_uv, w1_uv, valid_uv = compute_360_blend_weights(
                            th0_uv, v0_uv, vs0_uv, th1_uv, v1_uv, vs1_uv,
                            feather_deg=(5.0 if seam_align else 12.0), mask0=m0_uv, mask1=m1_uv,
                        )
                        valid_y = v0_y | v1_y
                        w0_y = F.interpolate(w0_uv, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
                        w1_y = F.interpolate(w1_uv, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
                        w0_uv = w0_uv.to(pix_dtype)
                        w1_uv = w1_uv.to(pix_dtype)
                        m0_uv_f32 = m0_uv
                        m1_uv_f32 = m1_uv
                        if m0_uv is not None:
                            m0_uv = m0_uv.to(pix_dtype)
                        if m1_uv is not None:
                            m1_uv = m1_uv.to(pix_dtype)
                        if mask_expand <= 0.0:
                            mc0_y, mc0_uv, mc0_uv_f32 = m0_y, m0_uv, m0_uv_f32
                            mc1_y, mc1_uv, mc1_uv_f32 = m1_y, m1_uv, m1_uv_f32
                        ov_uv = v0_uv & v1_uv & (m0_uv_f32 < 0.1 if m0_uv_f32 is not None else True) & (m1_uv_f32 < 0.1 if m1_uv_f32 is not None else True)
                        ov_uv_f = ov_uv.to(pix_dtype)
                        ov_cnt = ov_uv.float().sum()
                        g360_cache = (g_y_b, g_uv_b, w0_y, w1_y, valid_y, v0_y, v1_y, m0_y, m1_y, w0_uv, w1_uv, valid_uv, m0_uv, m1_uv, m0_uv_f32, m1_uv_f32, mc0_y, mc1_y, mc0_uv, mc1_uv, mc0_uv_f32, mc1_uv_f32, th0_uv, v0_uv, vs0_uv, th1_uv, v1_uv, vs1_uv, ov_uv_f, ov_cnt)
                    else:
                        g_y_b, g_uv_b, w0_y, w1_y, valid_y, v0_y, v1_y, m0_y, m1_y, w0_uv, w1_uv, valid_uv, m0_uv, m1_uv, m0_uv_f32, m1_uv_f32, mc0_y, mc1_y, mc0_uv, mc1_uv, mc0_uv_f32, mc1_uv_f32, th0_uv, v0_uv, vs0_uv, th1_uv, v1_uv, vs1_uv, ov_uv_f, ov_cnt = g360_cache

                    ey = F.grid_sample(y, g_y_b, mode=grid_mode, padding_mode="zeros", align_corners=False).to(pix_dtype)
                    y0, y1 = ey[0:1], ey[1:2]

                    uv_mode = "bilinear" if use_mps else ("bicubic" if sharpen > 0.0 else "bilinear")
                    euv = F.grid_sample(uv, g_uv_b, mode=uv_mode, padding_mode="zeros", align_corners=False)
                    if uv_mode == "bicubic":
                        euv = euv.clamp(-128.0, 127.0)
                    euv = (euv + 128.0).to(pix_dtype)
                    uv0, uv1 = euv[0:1], euv[1:2]

                    # GPU-sync nelkuli varrat fenyero/WB illesztes (2x lefelezett Y-n -> 4x gyorsabb, 0 .any())
                    y0_s = F.avg_pool2d(y0, 2, stride=2)
                    y1_s = F.avg_pool2d(y1, 2, stride=2)
                    dy_cur = (((y0_s - y1_s) * ov_uv_f).float().sum() / ov_cnt.float().clamp(min=1.0)).clamp(-25.0, 25.0)
                    if dy_seam_ema is None:
                        dy_seam_ema = torch.where(ov_cnt > 0.5, dy_cur, torch.zeros_like(dy_cur))
                    else:
                        dy_seam_ema = torch.where(ov_cnt > 0.5, 0.90 * dy_seam_ema + 0.10 * dy_cur, dy_seam_ema)
                    y0 = y0 - (0.5 * dy_seam_ema).to(pix_dtype)
                    y1 = y1 + (0.5 * dy_seam_ema).to(pix_dtype)

                    duv_cur = (((uv0 - uv1) * ov_uv_f).float().sum(dim=(2, 3), keepdim=True) / ov_cnt.float().clamp(min=1.0)).clamp(-15.0, 15.0)
                    if duv_seam_ema is None:
                        duv_seam_ema = torch.where(ov_cnt > 0.5, duv_cur, torch.zeros_like(duv_cur))
                    else:
                        duv_seam_ema = torch.where(ov_cnt > 0.5, 0.90 * duv_seam_ema + 0.10 * duv_cur, duv_seam_ema)
                    uv0 = uv0 - (0.5 * duv_seam_ema).to(pix_dtype)
                    uv1 = uv1 + (0.5 * duv_seam_ema).to(pix_dtype)

                    m0_y_eff, m1_y_eff = m0_y, m1_y
                    m0_uv_eff, m1_uv_eff = m0_uv, m1_uv
                    mc0_y_eff, mc1_y_eff = mc0_y, mc1_y
                    mc0_uv_eff, mc1_uv_eff = mc0_uv, mc1_uv
                    if seam_align and base_grids_360 is not None:
                        R_cur_seam = stab_mats[min(idx, len(stab_mats) - 1)]
                        need_recompute = (
                            seam_shift_cache is None
                            or seam_align_stride <= 1
                            or (idx - seam_last_idx) >= seam_align_stride
                        )
                        if not need_recompute and seam_last_R is not None:
                            tr = float(np.trace(seam_last_R.T @ R_cur_seam))
                            d_deg = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (tr - 1.0)))))
                            if d_deg >= 1.5:
                                need_recompute = True
                        (
                            y0_w, y1_w, uv0_w, uv1_w,
                            w0_y_l, w1_y_l, w0_uv_l, w1_uv_l, valid_uv,
                            m0_y_w, m1_y_w, m0_uv_w, m1_uv_w,
                            mc0_y_w, mc1_y_w, mc0_uv_w, mc1_uv_w,
                            shift_field,
                        ) = align_360_seam_local(
                            y0, y1, uv0, uv1, th0_uv, v0_uv, vs0_uv, th1_uv, v1_uv, vs1_uv,
                            base_grids_360, m0_uv=m0_uv_f32, m1_uv=m1_uv_f32, feather_deg=5.0,
                            mc0_uv=(mc0_uv_f32 if mask_expand > 0.0 else None),
                            mc1_uv=(mc1_uv_f32 if mask_expand > 0.0 else None),
                            cached_shift=(None if need_recompute else seam_shift_cache),
                            return_shift=True,
                        )
                        if need_recompute:
                            seam_shift_cache = shift_field
                            seam_last_idx = idx
                            seam_last_R = R_cur_seam
                            seam_computed_cnt += 1
                        y0, y1 = y0_w.to(pix_dtype), y1_w.to(pix_dtype)
                        uv0, uv1 = uv0_w.to(pix_dtype), uv1_w.to(pix_dtype)
                        w0_y, w1_y = w0_y_l.to(pix_dtype), w1_y_l.to(pix_dtype)
                        w0_uv, w1_uv = w0_uv_l.to(pix_dtype), w1_uv_l.to(pix_dtype)
                        if m0_y_w is not None:
                            m0_y_eff = m0_y_w.to(pix_dtype)
                            m0_uv_eff = m0_uv_w.to(pix_dtype)
                        if m1_y_w is not None:
                            m1_y_eff = m1_y_w.to(pix_dtype)
                            m1_uv_eff = m1_uv_w.to(pix_dtype)
                        if mask_expand > 0.0:
                            if mc0_y_w is not None:
                                mc0_y_eff = mc0_y_w.to(pix_dtype)
                                mc0_uv_eff = mc0_uv_w.to(pix_dtype)
                            if mc1_y_w is not None:
                                mc1_y_eff = mc1_y_w.to(pix_dtype)
                                mc1_uv_eff = mc1_uv_w.to(pix_dtype)
                        else:
                            mc0_y_eff, mc0_uv_eff = m0_y_eff, m0_uv_eff
                            mc1_y_eff, mc1_uv_eff = m1_y_eff, m1_uv_eff

                    if repair_strength > 0.0:
                        if mc0_y_eff is not None:
                            y0, uv0 = dehaze_360_lens(y0, uv0, mc0_y_eff, mc0_uv_eff, v0_y, strength=mask_strengths_360[0] * repair_strength)
                        if mc1_y_eff is not None:
                            y1, uv1 = dehaze_360_lens(y1, uv1, mc1_y_eff, mc1_uv_eff, v1_y, strength=mask_strengths_360[1] * repair_strength)

                    out_y = w0_y * y0 + w1_y * y1
                    out_uv = w0_uv * uv0 + w1_uv * uv1

                    if temporal_states is not None:
                        m_rems = [
                            (m0_y_eff * w0_y).clamp(0.0, 1.0) if m0_y_eff is not None else None,
                            (m1_y_eff * w1_y).clamp(0.0, 1.0) if m1_y_eff is not None else None,
                        ]
                        apply_360_temporal_repair(out_y, out_uv, m_rems, idx, temporal_states, dirs_y, dirs_uv, repair_strength=repair_strength)

                    if wb_mat_yuv is not None:
                        out_y, out_uv = apply_wb_gains_yuv(out_y, out_uv, wb_mat_yuv)
                    if ai_denoiser is None:
                        if denoise > 0.0:
                            out_y = bilateral_denoise(out_y, valid_y, denoise, is_chroma=False)
                            out_uv = bilateral_denoise(out_uv, valid_uv, denoise, is_chroma=True)
                        if sharpen > 0.0:
                            out_y = cas_sharpen_luma(out_y, valid_y, sharpen)

                    cur_y, cur_uv = out_y, out_uv
                    cur_vy, cur_vuv = valid_y, valid_uv
                else:
                    if mode != "none" or rs_rotvecs is not None or g_y is None:
                        Rm = stab_mats[min(idx, len(stab_mats) - 1)]
                        Rm_gpu = torch.from_numpy(Rm).to(device)
                        rs_gpu = None
                        if rs_rotvecs is not None:
                            rs_gpu = torch.from_numpy(rs_rotvecs[min(idx, len(rs_rotvecs) - 1)]).to(device)
                        if use_half_proj_180:
                            g_y, g_uv = project_fisheye_180_batched_pair(dirs_uv, cam_params, src_w, src_h, Rm_gpu, rs_gpu)
                        else:
                            g_y = project_fisheye_grids_batched(dirs_y, cam_params, src_w, src_h, Rm_gpu, rs_gpu)
                            g_uv = project_fisheye_grids_batched(dirs_uv, cam_params, src_w, src_h, Rm_gpu, rs_gpu)

                    ey = F.grid_sample(y, g_y, mode=grid_mode, padding_mode="zeros", align_corners=False).to(pix_dtype)
                    valid_y = (g_y[..., 0] > -1.5).unsqueeze(1) if (denoise > 0.0 or sharpen > 0.0) else None
                    if ai_denoiser is None and denoise > 0.0:
                        ey = bilateral_denoise(ey, valid_y, denoise, is_chroma=False)
                    uv_mode = "bilinear" if use_mps else ("bicubic" if sharpen > 0.0 else "bilinear")
                    euv = F.grid_sample(uv, g_uv, mode=uv_mode, padding_mode="zeros", align_corners=False)
                    if uv_mode == "bicubic":
                        euv = euv.clamp(-128.0, 127.0)
                    euv = (euv + 128.0).to(pix_dtype)
                    valid_uv = (g_uv[..., 0] > -1.5).unsqueeze(1) if denoise > 0.0 else None
                    if ai_denoiser is None and denoise > 0.0:
                        euv = bilateral_denoise(euv, valid_uv, denoise, is_chroma=True)
                    if repair_states is not None:
                        ey_f = ey.float()
                        euv_f = euv.float()
                        apply_frame_repair_4p(ey_f, euv_f, g_y, idx, repair_states, strength_mult=repair_strength)
                        ey = ey_f.to(pix_dtype)
                        euv = euv_f.to(pix_dtype)
                    if stereo_vfixer is not None:
                        ey, euv, valid_y = stereo_vfixer.apply_yuv(ey, euv, idx, valid_y=valid_y)
                    if wb_mat_yuv is not None:
                        ey, euv = apply_wb_gains_yuv(ey, euv, wb_mat_yuv)
                    if ai_denoiser is None and sharpen > 0.0:
                        ey = cas_sharpen_luma(ey, valid_y, sharpen)

                    cur_y, cur_uv = ey, euv
                    cur_vy, cur_vuv = valid_y, valid_uv

                if ai_denoiser is None:
                    if interpolator is None:
                        if not _emit_frame(cur_y, cur_uv):
                            break
                    elif idx == 0:
                        interpolator.prime(cur_y, cur_uv)
                        if not _emit_frame(cur_y, cur_uv):
                            break
                    else:
                        mid_y, mid_uv = interpolator.step(cur_y, cur_uv)
                        if not _emit_frame(mid_y, mid_uv):
                            break
                        if not _emit_frame(cur_y, cur_uv):
                            break
                else:
                    iso_i = float(frame_iso[min(idx, len(frame_iso) - 1)]) if frame_iso is not None else iso_med
                    ready = ai_denoiser.push(idx, cur_y, cur_uv, cur_vy, cur_vuv, iso_val=iso_i)
                    aborted = False
                    for r_idx, r_y, r_uv, r_vy, r_vuv, used_ai in ready:
                        if not used_ai and denoise > 0.0:
                            r_y = bilateral_denoise(r_y, r_vy, denoise, is_chroma=False)
                            r_uv = bilateral_denoise(r_uv, r_vuv, denoise, is_chroma=True)
                        sh_eff = (min(0.45, sharpen * 1.2) if sharpen > 0.0 else 0.0) if used_ai else sharpen
                        if sh_eff > 0.0:
                            r_y = cas_sharpen_luma(r_y, r_vy, sh_eff)
                        if interpolator is None:
                            if not _emit_frame(r_y, r_uv):
                                aborted = True
                                break
                        elif r_idx == 0:
                            interpolator.prime(r_y, r_uv)
                            if not _emit_frame(r_y, r_uv):
                                aborted = True
                                break
                        else:
                            mid_y, mid_uv = interpolator.step(r_y, r_uv)
                            if not _emit_frame(mid_y, mid_uv) or not _emit_frame(r_y, r_uv):
                                aborted = True
                                break
                    if aborted:
                        break

                idx += 1
                if idx % 30 == 0:
                    dn_suffix = ""
                    if ai_denoiser is not None and ai_denoiser.frame_log:
                        _, sig_l, alp_l = ai_denoiser.frame_log[-1]
                        dn_suffix = f" | AI-DN ON (s={sig_l:.1f})" if (alp_l > 1e-4 and sig_l > 0.0) else " | AI-DN skip"
                        if ai_denoise_cb is not None:
                            ai_denoise_cb(
                                [(s, a) for _, s, a in ai_denoiser.frame_log],
                                max(nb_frames, idx),
                                ai_denoiser.active_frames,
                                ai_denoiser.total_frames,
                                ai_denoiser.avg_sigma(),
                                False,
                            )
                    print(f"Renderelve: {idx}/{nb_frames} kepkocka{dn_suffix}")

        if normal_eof and not stop_event.is_set():
            if ai_denoiser is not None:
                for r_idx, r_y, r_uv, r_vy, r_vuv, used_ai in ai_denoiser.flush():
                    if not used_ai and denoise > 0.0:
                        r_y = bilateral_denoise(r_y, r_vy, denoise, is_chroma=False)
                        r_uv = bilateral_denoise(r_uv, r_vuv, denoise, is_chroma=True)
                    sh_eff = (min(0.45, sharpen * 1.2) if sharpen > 0.0 else 0.0) if used_ai else sharpen
                    if sh_eff > 0.0:
                        r_y = cas_sharpen_luma(r_y, r_vy, sh_eff)
                    if interpolator is None:
                        if not _emit_frame(r_y, r_uv):
                            break
                    elif r_idx == 0:
                        interpolator.prime(r_y, r_uv)
                        if not _emit_frame(r_y, r_uv):
                            break
                    else:
                        mid_y, mid_uv = interpolator.step(r_y, r_uv)
                        if not _emit_frame(mid_y, mid_uv) or not _emit_frame(r_y, r_uv):
                            break
                if ai_denoise_cb is not None:
                    ai_denoise_cb(
                        [(s, a) for _, s, a in ai_denoiser.frame_log],
                        max(idx, ai_denoiser.total_frames),
                        ai_denoiser.active_frames,
                        ai_denoiser.total_frames,
                        ai_denoiser.avg_sigma(),
                        True,
                    )
            if interpolator is not None and idx > 0 and interpolator.prev_y is not None:
                _emit_frame(interpolator.prev_y, interpolator.prev_uv)
            _put_with_stop(q_out, None, stop_event)
    finally:
        aborting = (not normal_eof) or bool(err_box)
        if aborting:
            stop_event.set()
            for p in (dec_left, dec_right, enc):
                if p.poll() is None:
                    if p is enc and out_frames == 0:
                        p.kill()
                    else:
                        p.terminate()
            t_write.join(timeout=10.0)
            try:
                enc.stdin.close()
            except OSError:
                pass
        else:
            t_write.join(timeout=120.0)
            try:
                if not t_write.is_alive():
                    enc.stdin.close()
            except OSError:
                pass
        t_read.join(timeout=10.0)
        rc_l = dec_left.wait()
        rc_r = dec_right.wait()
        rc_e = enc.wait()
        if ai_denoiser is not None:
            ai_dn_log = list(ai_denoiser.frame_log) if ai_denoiser.frame_log else None
            ai_dn_stats = (
                ai_denoiser.active_frames,
                ai_denoiser.total_frames,
                ai_denoiser.avg_sigma(),
                ai_denoiser.cut_count,
            )
        if interpolator is not None:
            rife_stats = (
                interpolator.interp_count,
                interpolator.cut_count,
                interpolator.static_count,
            )
        had_lens_repair = bool(
            repair_states is not None
            or temporal_states is not None
            or any(m is not None for m in raw_masks_360)
        )
        raw_cpu_slots = raw_cpu_nps = out_slots = out_slots_np = None
        in_events = []
        g_y = g_uv = g360_cache = None
        dirs_y = dirs_uv = cam_params = None
        repair_states = temporal_states = None
        stereo_vfixer = None
        raw_masks_360 = raw_masks_core_360 = None
        base_grids_360 = None
        ai_denoiser = None
        interpolator = None
        copy_stream = None
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        elif use_mps and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    if cancel_event is not None and cancel_event.is_set():
        if os.path.isfile(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
        raise InterruptedError("Felhasznalo altal megszakitva.")
    if err_box:
        raise RuntimeError("; ".join(err_box))
    if rc_l != 0 or rc_r != 0 or rc_e != 0:
        raise RuntimeError(f"FFmpeg hiba (dec_left={rc_l}, dec_right={rc_r}, enc={rc_e})")

    if is_360 and seam_align and idx > 0:
        print(f"360 lokalis varrat-igazitas: {seam_computed_cnt}/{idx} kepkockan szamolva (stride={seam_align_stride})")
    if ai_dn_stats is not None:
        _a_act, _a_tot, _a_sig, _a_cut = ai_dn_stats
        print(
            f"FastDVDnet AI denoise: {_a_act}/{_a_tot} kepkocka "
            f"(avg sigma={_a_sig:.1f}, vagas={_a_cut})"
        )
    if rife_stats is not None:
        _r_int, _r_cut, _r_sta = rife_stats
        print(
            f"RIFE v4.25 2x FPS: {_r_int} interpolalt, "
            f"{_r_cut} vagas, {_r_sta} statikus -> {out_frames} kepkocka"
        )
    stereo_mode = "mono" if is_360 else "left-right"
    udta_atoms = {}
    g_stats = None
    if atoms.get("bmdt") and bmdt_info is not None:
        stab_bmdt, g_stats = build_stabilized_bmdt(
            atoms["bmdt"], bmdt_info, stab_mats, (idx if idx > 0 else nb_frames), fps,
            imu_map=imu_map, ai_denoise_log=ai_dn_log,
        )
        if stab_bmdt:
            udta_atoms[b"bmdt"] = stab_bmdt
            udta_atoms[b"vdoc"] = build_telemetry_vdoc(imu_map=imu_map, fps=fps, has_r10=bool(ai_dn_log))
    if atoms.get("slno"):
        udta_atoms[b"slno"] = atoms["slno"]
    if atoms.get("scfg"):
        udta_atoms[b"scfg"] = atoms["scfg"]

    parts = ["2D 360" if is_360 else "3D 180 SBS"]
    if bmdt_info is not None:
        if bmdt_info.get("iso_med") is not None:
            imin, imax = bmdt_info.get("iso_min"), bmdt_info.get("iso_max")
            if imin is not None and imax is not None:
                parts.append(f"ISO={bmdt_info['iso_med']:.0f}({imin:.0f}-{imax:.0f})")
            else:
                parts.append(f"ISO={bmdt_info['iso_med']:.0f}")
        if bmdt_info.get("shutter_ms") is not None:
            parts.append(f"Shutter={bmdt_info['shutter_ms']:.1f}ms")
        if bmdt_info.get("temp_range") is not None:
            t0_c, t1_c = bmdt_info["temp_range"]
            parts.append(f"Temp={t0_c:.1f}-{t1_c:.1f}C")
    if g_stats is not None:
        parts.append(f"G-shake=rms {g_stats['g_rms']:.3f}g/peak {g_stats['g_peak']:.3f}g")
    parts.append(f"stab={mode}")
    if wb_gains is not None:
        parts.append(f"auto-wb=({wb_gains[0]:.3f},{wb_gains[1]:.3f},{wb_gains[2]:.3f})")
    parts.append(f"denoise={denoise:.2f}")
    parts.append(f"sharpen={sharpen:.2f}")
    if stereo_vfixer is not None:
        parts.append("stereo-vfix=1")
    if had_lens_repair:
        parts.append("lens-repair=on")
    if ai_dn_stats is not None:
        parts.append(f"FastDVDnet=on({ai_dn_stats[0]}/{ai_dn_stats[1]}f,avg_s={ai_dn_stats[2]:.1f})")
    if rife_stats is not None:
        parts.append(f"RIFE-v4.25=2x({out_fps_str})")
    if b"bmdt" in udta_atoms:
        r10_note = ",r10:30Hz-fastdvdnet" if ai_dn_log else ""
        parts.append(f"udta:bmdt=VuzeXR-TLV(r0:30Hz-stab-acc/0gyro,r2:30Hz-iso/shut/wb,r3:1Hz-temp{r10_note})")
        parts.append("udta:vdoc=json-schema")
        parts.append("https://github.com/hgabor47/vuzexr_cuda_render")
    meta_tags = {
        "serial": serial,
        "comment": "vuze_cuda_render | " + " | ".join(parts),
    }
    if eff_capture_ts is not None:
        meta_tags["capture_ts"] = eff_capture_ts

    apply_spatial_metadata(out_path, stereo_mode, udta_atoms=(udta_atoms or None), meta_tags=meta_tags)
    if udta_atoms:
        tel_bytes = sum(len(v) for v in udta_atoms.values())
        print(f"Vuze telemetry (bmdt 30Hz + vdoc + slno + scfg) megorizve: {tel_bytes / 1024.0:.1f} KB")
    print(f"Kesz: {out_path} ({out_frames} kepkocka)")


def _rgb_to_yuv709(rgb):
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    u = (b - y) / 1.8556 + 128.0
    v = (r - y) / 1.5748 + 128.0
    return y, torch.cat([u, v], dim=1)


def _yuv709_to_rgb(y, uv):
    u, v = uv[:, 0:1] - 128.0, uv[:, 1:2] - 128.0
    r = y + 1.5748 * v
    b = y + 1.8556 * u
    g = (y - 0.2126 * r - 0.0722 * b) / 0.7152
    return torch.cat([r, g, b], dim=1).clamp(0.0, 255.0)


def _build_jpg_level_matrix(pitch_deg, roll_deg):
    p = math.radians(float(pitch_deg))
    r = math.radians(float(roll_deg))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(-p), -math.sin(-p)], [0.0, math.sin(-p), math.cos(-p)]], dtype=np.float32)
    Rz = np.array([[math.cos(-r), -math.sin(-r), 0.0], [math.sin(-r), math.cos(-r), 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (Rz @ Rx).astype(np.float32)


def _level_equirect_jpg(rgb_t, is_360, pitch_deg, roll_deg):
    device = rgb_t.device
    R_level = torch.tensor(_build_jpg_level_matrix(pitch_deg, roll_deg), device=device)

    _, _, H, W = rgb_t.shape
    if is_360:
        dirs = build_base_dirs_360(W, H, device)
        dc = torch.matmul(dirs, R_level.T)
        lon = torch.atan2(dc[..., 0], dc[..., 2])
        lat = torch.asin((-dc[..., 1]).clamp(-1.0, 1.0))
        pad_x = 2
        src_pad = _pad_circular_x(rgb_t, pad_x)
        Wp = W + 2 * pad_x
        u_wrap = ((lon / (2.0 * math.pi) + 0.5) * W) % W + pad_x
        gx = 2.0 * (u_wrap / Wp) - 1.0
        gy = 2.0 * (0.5 - lat / math.pi) - 1.0
        grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)
        gmode = "bilinear" if rgb_t.device.type == "mps" else "bicubic"
        out = F.grid_sample(src_pad, grid, mode=gmode, padding_mode="border", align_corners=False).clamp(0.0, 255.0)
        return out, None
    else:
        dirs = build_base_dirs_180(W, H, device)
        dc = torch.matmul(dirs, R_level.T)
        lon = torch.atan2(dc[..., 0], dc[..., 2])
        lat = torch.asin((-dc[..., 1]).clamp(-1.0, 1.0))
        valid = lon.abs() <= (math.pi * 0.5)
        gx = 2.0 * (lon / math.pi + 0.5) - 1.0
        gy = 2.0 * (0.5 - lat / math.pi) - 1.0
        oob = torch.tensor(-2.0, device=device, dtype=torch.float32)
        grid = torch.stack([torch.where(valid, gx, oob), torch.where(valid, gy, oob)], dim=-1).unsqueeze(0).expand(2, -1, -1, -1)
        gmode = "bilinear" if rgb_t.device.type == "mps" else "bicubic"
        out = F.grid_sample(rgb_t, grid, mode=gmode, padding_mode="zeros", align_corners=False).clamp(0.0, 255.0)
        return out, valid.unsqueeze(0).unsqueeze(0).expand(2, 1, -1, -1)


def _project_raw_dual_jpg(
    jpg_path, meta, cam_set, is_360, src_w, src_h, mode, pitch_deg, roll_deg,
    defect_profile, repair_strength, device, mask_expand=36.0,
): # Vuze XR RAW JPG+JP2 (dupla halszem) kozvetlen GPU vetitese es illesztese equirectangular keppe
    jp2_path = find_vuze_jp2_sibling(jpg_path)
    if not jp2_path:
        raise FileNotFoundError(f"Hianyzik a RAW foto parja (.JP2): {jpg_path}")
    lcrp = parse_crop_pair(meta.get("Lcrp"))
    rcrp = parse_crop_pair(meta.get("Rcrp"))
    if cam_set is None or lcrp is None or rcrp is None:
        raise ValueError(f"Hianyzik a RAW foto kalibracioja (Cali/Lcrp/Rcrp): {jpg_path}")
    w2, h2 = probe_image_size(jp2_path)
    if (w2, h2) != (src_w, src_h):
        raise ValueError(f"A RAW JPG ({src_w}x{src_h}) es JP2 ({w2}x{h2}) felbontasa eltero.")

    img0 = read_rgb_image(jpg_path, src_w, src_h)
    img1 = read_rgb_image(jp2_path, src_w, src_h)
    src_imgs = (img0, img1)

    eye_size = max(src_w, src_h) & ~1
    out_w, out_h = eye_size * 2, eye_size
    do_level = mode in ("horizon", "both") and (abs(pitch_deg) > 0.05 or abs(roll_deg) > 0.05)
    R_level_np = _build_jpg_level_matrix(pitch_deg, roll_deg) if do_level else np.eye(3, dtype=np.float32)
    R_level_gpu = torch.from_numpy(R_level_np).to(device)
    gmode = "bilinear" if device.type == "mps" else "bicubic"
    pix_dtype = torch.float32

    if not is_360:
        left_eye, right_eye = resolve_eye_mapping(cam_set, lcrp, rcrp, swap_eyes=False)
        src_t = torch.stack([
            torch.from_numpy(src_imgs[left_eye["stream_idx"]]).permute(2, 0, 1),
            torch.from_numpy(src_imgs[right_eye["stream_idx"]]).permute(2, 0, 1),
        ], dim=0).to(device).float()
        cam_params = prepare_batched_cam_params(
            [cam_set[left_eye["cam_key"]], cam_set[right_eye["cam_key"]]],
            [left_eye["crop"], right_eye["crop"]],
            device,
        )
        dirs = build_base_dirs_180(eye_size, eye_size, device)
        grid = project_fisheye_grids_batched(dirs, cam_params, src_w, src_h, R_level_gpu)
        rgb_t = F.grid_sample(src_t, grid, mode=gmode, padding_mode="zeros", align_corners=False).clamp(0.0, 255.0)
        valid_mask = (
            (grid[..., 0] >= -1.0) & (grid[..., 0] <= 1.0) &
            (grid[..., 1] >= -1.0) & (grid[..., 1] <= 1.0)
        ).unsqueeze(1)
        if defect_profile is not None and repair_strength > 0.0:
            sbs_np = np.concatenate([
                rgb_t[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy(),
                rgb_t[1].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy(),
            ], axis=1)
            sbs_np = repair_180_jpg_rgb(
                sbs_np, meta, defect_profile, device,
                strength_mult=float(repair_strength),
                R_pose=(R_level_np if do_level else None),
                auto_refine_mask=False,
            )
            rgb_t = torch.stack([
                torch.from_numpy(sbs_np[:, :eye_size]).permute(2, 0, 1),
                torch.from_numpy(sbs_np[:, eye_size:eye_size * 2]).permute(2, 0, 1),
            ], dim=0).to(device).float()
        if do_level:
            print(f"Horizont vizszintezes (RAW): PosePitch={pitch_deg:+.2f} deg, PoseRoll={roll_deg:+.2f} deg -> 0.00 deg")
        return rgb_t, valid_mask, do_level, out_w, out_h

    # 360 RAW JPG+JP2
    cam0, cam1 = resolve_cam_mapping_360(cam_set, lcrp, rcrp)
    cam_params = prepare_batched_cam_params(
        [cam_set[cam0["cam_key"]], cam_set[cam1["cam_key"]]],
        [cam0["crop"], cam1["crop"]],
        device,
    )
    raw_masks_360 = [None, None]
    raw_masks_core_360 = [None, None]
    mask_strengths_360 = [1.0, 1.0]
    if defect_profile is not None and repair_strength > 0.0:
        sensor_size = defect_profile.get("sensor_size", [3040, 3040])
        base_dir = defect_profile["_base_dir"]
        cams_info = (cam0, cam1)
        active_cams = []
        for d in defect_profile["defects"]:
            ck = d.get("cam_key")
            if ck == cams_info[0]["cam_key"]:
                ci = 0
            elif ck == cams_info[1]["cam_key"]:
                ci = 1
            else:
                continue
            mp = os.path.join(base_dir, d["mask_png"])
            if os.path.isfile(mp):
                s_np = read_gray_png(mp, int(sensor_size[0]), int(sensor_size[1]))
                s_t = torch.from_numpy(s_np).unsqueeze(0).unsqueeze(0).to(device).float()
                m_core = crop_sensor_mask_for_video(s_t, cams_info[ci]["crop"], src_w, src_h)
                raw_masks_core_360[ci] = m_core if raw_masks_core_360[ci] is None else torch.maximum(raw_masks_core_360[ci], m_core)
                m_exp = expand_360_sensor_mask(m_core, expand_px=mask_expand) if mask_expand > 0.0 else m_core
                raw_masks_360[ci] = m_exp if raw_masks_360[ci] is None else torch.maximum(raw_masks_360[ci], m_exp)
                mask_strengths_360[ci] = float(d.get("strength", 1.15))
                if ck not in active_cams:
                    active_cams.append(ck)
        if active_cams:
            print(f"360 RAW varrat-maszk aktiv ({', '.join(active_cams)}): lagy atvetel a masik lencserol + optikai dehaze.")

    src_rgb = torch.stack([
        torch.from_numpy(src_imgs[cam0["stream_idx"]]).permute(2, 0, 1),
        torch.from_numpy(src_imgs[cam1["stream_idx"]]).permute(2, 0, 1),
    ], dim=0).to(device).float()
    y_src, uv_full = _rgb_to_yuv709(src_rgb)
    uv_src = F.avg_pool2d(uv_full - 128.0, 2, stride=2)

    inv_dist_360 = calibrate_360_seam_pairs([(y_src[0:1], y_src[1:2])], cam_params, raw_masks_360, src_w, src_h, device)

    dirs_uv = build_base_dirs_360(out_w // 2, out_h // 2, device)
    g_y_b, v_y_b, g_uv_b, th_uv_b, v_uv_b, vs_uv_b = project_fisheye_360_batched_pair(
        dirs_uv, cam_params, src_w, src_h, R_level_gpu, inv_dist=inv_dist_360
    )
    v0_y, v1_y = v_y_b[0:1], v_y_b[1:2]
    th0_uv, th1_uv = th_uv_b[0:1], th_uv_b[1:2]
    v0_uv, v1_uv = v_uv_b[0:1], v_uv_b[1:2]
    vs0_uv, vs1_uv = vs_uv_b[0:1], vs_uv_b[1:2]

    m0_y = m0_uv = m1_y = m1_uv = None
    mc0_y = mc0_uv = mc1_y = mc1_uv = None
    mc0_uv_f32 = mc1_uv_f32 = None
    if raw_masks_360[0] is not None:
        m0_uv = F.grid_sample(raw_masks_360[0], g_uv_b[0:1], mode="bilinear", padding_mode="zeros", align_corners=False)
        m0_y = F.interpolate(m0_uv, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
        if mask_expand > 0.0 and raw_masks_core_360[0] is not None:
            mc0_uv_f32 = F.grid_sample(raw_masks_core_360[0], g_uv_b[0:1], mode="bilinear", padding_mode="zeros", align_corners=False)
            mc0_y = F.interpolate(mc0_uv_f32, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
            mc0_uv = mc0_uv_f32.to(pix_dtype)
    if raw_masks_360[1] is not None:
        m1_uv = F.grid_sample(raw_masks_360[1], g_uv_b[1:2], mode="bilinear", padding_mode="zeros", align_corners=False)
        m1_y = F.interpolate(m1_uv, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
        if mask_expand > 0.0 and raw_masks_core_360[1] is not None:
            mc1_uv_f32 = F.grid_sample(raw_masks_core_360[1], g_uv_b[1:2], mode="bilinear", padding_mode="zeros", align_corners=False)
            mc1_y = F.interpolate(mc1_uv_f32, scale_factor=2, mode="bilinear", align_corners=False).to(pix_dtype)
            mc1_uv = mc1_uv_f32.to(pix_dtype)

    m0_uv_f32, m1_uv_f32 = m0_uv, m1_uv
    if mask_expand <= 0.0:
        mc0_y, mc0_uv, mc0_uv_f32 = m0_y, m0_uv, m0_uv_f32
        mc1_y, mc1_uv, mc1_uv_f32 = m1_y, m1_uv, m1_uv_f32

    ov_uv = v0_uv & v1_uv & (m0_uv_f32 < 0.1 if m0_uv_f32 is not None else True) & (m1_uv_f32 < 0.1 if m1_uv_f32 is not None else True)
    ov_uv_f = ov_uv.to(pix_dtype)
    ov_cnt = ov_uv.float().sum()

    ey = F.grid_sample(y_src, g_y_b, mode=gmode, padding_mode="zeros", align_corners=False).to(pix_dtype)
    y0, y1 = ey[0:1], ey[1:2]
    euv = F.grid_sample(uv_src, g_uv_b, mode=gmode, padding_mode="zeros", align_corners=False)
    if gmode == "bicubic":
        euv = euv.clamp(-128.0, 127.0)
    euv = (euv + 128.0).to(pix_dtype)
    uv0, uv1 = euv[0:1], euv[1:2]

    # Varrat fenyero es WB kiegyenlites (egykepkockas)
    y0_s = F.avg_pool2d(y0, 2, stride=2)
    y1_s = F.avg_pool2d(y1, 2, stride=2)
    dy_seam = (((y0_s - y1_s) * ov_uv_f).float().sum() / ov_cnt.float().clamp(min=1.0)).clamp(-25.0, 25.0)
    dy_seam = torch.where(ov_cnt > 0.5, dy_seam, torch.zeros_like(dy_seam))
    y0 = y0 - (0.5 * dy_seam).to(pix_dtype)
    y1 = y1 + (0.5 * dy_seam).to(pix_dtype)
    duv_seam = (((uv0 - uv1) * ov_uv_f).float().sum(dim=(2, 3), keepdim=True) / ov_cnt.float().clamp(min=1.0)).clamp(-15.0, 15.0)
    duv_seam = torch.where(ov_cnt > 0.5, duv_seam, torch.zeros_like(duv_seam))
    uv0 = uv0 - (0.5 * duv_seam).to(pix_dtype)
    uv1 = uv1 + (0.5 * duv_seam).to(pix_dtype)

    base_grids_360 = (
        _make_norm_xy_grids(out_h, out_w, device),
        _make_norm_xy_grids(out_h // 2, out_w // 2, device),
    )
    (
        y0_w, y1_w, uv0_w, uv1_w,
        w0_y, w1_y, w0_uv, w1_uv, _valid_uv,
        m0_y_w, m1_y_w, m0_uv_w, m1_uv_w,
        mc0_y_w, mc1_y_w, mc0_uv_w, mc1_uv_w,
    ) = align_360_seam_local(
        y0, y1, uv0, uv1, th0_uv, v0_uv, vs0_uv, th1_uv, v1_uv, vs1_uv,
        base_grids_360, m0_uv=m0_uv_f32, m1_uv=m1_uv_f32, feather_deg=5.0,
        mc0_uv=(mc0_uv_f32 if mask_expand > 0.0 else None),
        mc1_uv=(mc1_uv_f32 if mask_expand > 0.0 else None),
        cached_shift=None,
        return_shift=False,
    )
    y0, y1 = y0_w.to(pix_dtype), y1_w.to(pix_dtype)
    uv0, uv1 = uv0_w.to(pix_dtype), uv1_w.to(pix_dtype)
    w0_y, w1_y = w0_y.to(pix_dtype), w1_y.to(pix_dtype)
    w0_uv, w1_uv = w0_uv.to(pix_dtype), w1_uv.to(pix_dtype)
    mc0_y_eff = mc0_y_w.to(pix_dtype) if (mask_expand > 0.0 and mc0_y_w is not None) else (m0_y_w.to(pix_dtype) if m0_y_w is not None else mc0_y)
    mc0_uv_eff = mc0_uv_w.to(pix_dtype) if (mask_expand > 0.0 and mc0_uv_w is not None) else (m0_uv_w.to(pix_dtype) if m0_uv_w is not None else mc0_uv)
    mc1_y_eff = mc1_y_w.to(pix_dtype) if (mask_expand > 0.0 and mc1_y_w is not None) else (m1_y_w.to(pix_dtype) if m1_y_w is not None else mc1_y)
    mc1_uv_eff = mc1_uv_w.to(pix_dtype) if (mask_expand > 0.0 and mc1_uv_w is not None) else (m1_uv_w.to(pix_dtype) if m1_uv_w is not None else mc1_uv)

    if repair_strength > 0.0:
        if mc0_y_eff is not None:
            y0, uv0 = dehaze_360_lens(y0, uv0, mc0_y_eff, mc0_uv_eff, v0_y, strength=mask_strengths_360[0] * repair_strength)
        if mc1_y_eff is not None:
            y1, uv1 = dehaze_360_lens(y1, uv1, mc1_y_eff, mc1_uv_eff, v1_y, strength=mask_strengths_360[1] * repair_strength)

    out_y = (w0_y * y0 + w1_y * y1).clamp(0.0, 255.0)
    out_uv = (w0_uv * uv0 + w1_uv * uv1).clamp(0.0, 255.0)
    out_uv_full = F.interpolate(out_uv.float(), size=(out_h, out_w), mode=gmode, align_corners=False).clamp(0.0, 255.0)
    rgb_t = _yuv709_to_rgb(out_y.float(), out_uv_full)
    valid_mask = v0_y | v1_y
    if do_level:
        print(f"Horizont vizszintezes (RAW 360): PosePitch={pitch_deg:+.2f} deg, PoseRoll={roll_deg:+.2f} deg -> 0.00 deg")
    return rgb_t, valid_mask, do_level, out_w, out_h


def render_vuze_jpg(
    jpg_path,
    out_path,
    mode="both",
    swap_eyes=False,
    sharpen=None,
    denoise=None,
    lens_repair="auto",
    repair_strength=1.0,
    jpeg_quality=2,
    stereo_vfix=1,
    auto_wb=1,
    ai_denoise=False,
    ai_denoise_strength=1.0,
    capture_timestamp=None,
): # Vuze XR 3D 180 SBS es 2D 360 mono JPG feldolgozas GPU-n
    if capture_timestamp is not None:
        eff_capture_ts = float(capture_timestamp)
    else:
        try:
            eff_capture_ts = float(os.stat(jpg_path).st_mtime)
        except OSError:
            eff_capture_ts = None
    if mode not in ("none", "shake", "horizon", "both"):
        raise ValueError(f"Ismeretlen stabilizacio mod: {mode!r}")
    if sharpen is not None and not (0.0 <= sharpen <= 1.0):
        raise ValueError(f"A --sharpen erteknek 0.0 es 1.0 kozott kell lennie, kapott: {sharpen}")
    if denoise is not None and not (0.0 <= denoise <= 1.0):
        raise ValueError(f"A --denoise erteknek 0.0 es 1.0 kozott kell lennie, kapott: {denoise}")

    device = _select_device()
    use_cuda = (device.type == "cuda")
    pix_dtype = torch.float16 if use_cuda else torch.float32

    meta = read_jpg_metadata(jpg_path)
    w, h = probe_image_size(jpg_path)
    is_raw_dual = detect_jpg_is_raw_dual(meta, w, h)
    is_360 = detect_jpg_is_360(meta, w)
    if is_raw_dual:
        eye_out = max(w, h) & ~1
        if is_360:
            print(f"Mod: 2D 360 RAW JPG+JP2 (dual-fisheye -> {eye_out * 2}x{eye_out})")
        else:
            print(f"Mod: 3D 180 RAW JPG+JP2 (dual-fisheye -> {eye_out * 2}x{eye_out})")
    elif is_360:
        print(f"Mod: 2D 360 equirectangular JPG (mono) | {w}x{h}")
    else:
        print(f"Mod: 3D 180 SBS JPG (left-right) | {w}x{h}")

    serial = str(meta.get("Slno") or meta.get("SerialNumber") or "").strip()
    iso_raw = meta.get("PhotographicSensitivity") or meta.get("ISO")
    try:
        iso_val = float(iso_raw) if iso_raw is not None else None
    except (TypeError, ValueError):
        iso_val = None
    pitch_deg = float(meta.get("PosePitchDegrees") or 0.0)
    roll_deg = float(meta.get("PoseRollDegrees") or 0.0)
    cam_set = parse_opencv_yaml_text(meta["Cali"]) if meta.get("Cali") else None
    defect_profile = load_defect_profile(serial, lens_repair)

    rgb = None
    if not is_raw_dual:
        rgb = read_rgb_image(jpg_path, w, h)
        if sharpen is None or denoise is None:
            sample_rgb = rgb if is_360 else rgb[:, :w // 2]
            luma_np = (0.2126 * sample_rgb[..., 0] + 0.7152 * sample_rgb[..., 1] + 0.0722 * sample_rgb[..., 2]).astype(np.float32)
            fn = _estimate_luma_flat_noise(luma_np)
            sharpen, denoise = _resolve_auto_quality_from_noise(fn if fn is not None else 0.65, iso_val, sharpen, denoise)
        else:
            sharpen, denoise = float(sharpen), float(denoise)

        if not is_360 and defect_profile is not None and repair_strength > 0.0:
            rgb = repair_180_jpg_rgb(rgb, meta, defect_profile, device, strength_mult=float(repair_strength))

    with torch.no_grad():
        leveled = False
        valid_mask = None
        if is_raw_dual:
            rgb_t, valid_mask, leveled, out_w, out_h = _project_raw_dual_jpg(
                jpg_path, meta, cam_set, is_360, w, h, mode, pitch_deg, roll_deg,
                defect_profile, repair_strength, device,
            )
            w, h = out_w, out_h
            sample_rgb = rgb_t[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
            if sharpen is None or denoise is None:
                luma_np = (0.2126 * sample_rgb[..., 0] + 0.7152 * sample_rgb[..., 1] + 0.0722 * sample_rgb[..., 2]).astype(np.float32)
                fn = _estimate_luma_flat_noise(luma_np)
                sharpen, denoise = _resolve_auto_quality_from_noise(fn if fn is not None else 0.65, iso_val, sharpen, denoise)
            else:
                sharpen, denoise = float(sharpen), float(denoise)
            if bool(auto_wb):
                if is_360:
                    rgb = sample_rgb
                else:
                    r_np_wb = rgb_t[1].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
                    rgb = np.concatenate([sample_rgb, r_np_wb], axis=1)
        elif is_360:
            rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device).float()
        else:
            ew = w // 2
            l_np = rgb[:, :ew]
            r_np = rgb[:, ew:ew * 2]
            rgb_t = torch.stack([
                torch.from_numpy(l_np).permute(2, 0, 1),
                torch.from_numpy(r_np).permute(2, 0, 1),
            ], dim=0).to(device).float()

        if (not is_raw_dual) and is_360 and defect_profile is not None and repair_strength > 0.0 and cam_set is not None:
            sensor_size = defect_profile.get("sensor_size", [3040, 3040])
            base_dir = defect_profile["_base_dir"]
            mask_360 = None
            s_eff = 1.0
            active_cams = []
            for d in defect_profile["defects"]:
                ck = d.get("cam_key")
                if ck not in cam_set:
                    continue
                mp = os.path.join(base_dir, d["mask_png"])
                if os.path.isfile(mp):
                    s_np = read_gray_png(mp, int(sensor_size[0]), int(sensor_size[1]))
                    s_t = torch.from_numpy(s_np).unsqueeze(0).unsqueeze(0).to(device).float()
                    m_eq = project_sensor_mask_to_equirect_360(s_t, w, h, cam_set[ck], device=device).unsqueeze(0).unsqueeze(0)
                    mask_360 = m_eq if mask_360 is None else torch.maximum(mask_360, m_eq)
                    s_eff = max(s_eff, float(d.get("strength", 1.15)))
                    if ck not in active_cams:
                        active_cams.append(ck)
            if mask_360 is not None:
                y_t, uv_t = _rgb_to_yuv709(rgb_t)
                valid_all = torch.ones_like(y_t, dtype=torch.bool)
                y_t, uv_t = dehaze_360_lens(y_t, uv_t, mask_360, mask_360, valid_all, strength=s_eff * float(repair_strength))
                rgb_t = _yuv709_to_rgb(y_t, uv_t)
                print(f"360 JPG lencsefolt dehaze aktiv ({', '.join(active_cams)}, erosseg={s_eff * float(repair_strength):.2f})")

        if (not is_raw_dual) and mode in ("horizon", "both") and (abs(pitch_deg) > 0.05 or abs(roll_deg) > 0.05):
            rgb_t, valid_mask = _level_equirect_jpg(rgb_t, is_360, pitch_deg, roll_deg)
            leveled = True
            print(f"Horizont vizszintezes: PosePitch={pitch_deg:+.2f} deg, PoseRoll={roll_deg:+.2f} deg -> 0.00 deg")

        if not is_360 and bool(stereo_vfix):
            vfixer = StereoVerticalFixer(h, w // 2, device, stride=1, swap_eyes=False)
            rgb_t, valid_mask, vstats = vfixer.apply_rgb(rgb_t, valid_mask=valid_mask)
            if vstats is not None:
                print(
                    f"180 SBS fuggoleges sztereo korrekcio: c0={vstats['c0']:+.1f}px, c1={vstats['c1']:+.1f}px, "
                    f"k0={vstats['k0']:.1f}px, dy=[{vstats['dy_min']:+.1f}..{vstats['dy_max']:+.1f}]px (n={vstats['n_valid']})"
                )
            else:
                print("180 SBS fuggoleges sztereo korrekcio: kihagyva (keves textura)")

        if bool(auto_wb):
            wb_gains = estimate_image_wb_gains(rgb, iso_val=iso_val)
            if wb_gains is not None:
                rgb_t = apply_wb_gains_rgb(rgb_t, wb_gains)
                print(f"Auto WB: gain=(R={wb_gains[0]:.3f}, G={wb_gains[1]:.3f}, B={wb_gains[2]:.3f})")
            else:
                print("Auto WB: semleges kep (korrekcio nem szukseges)")

        ai_dn_used = False
        ai_dn_sigma = 0.0
        ai_dn_status = "off"
        if bool(ai_denoise):
            from vuze_fastdvdnet import AdaptiveFastDVDnet

            try:
                ai_dn = AdaptiveFastDVDnet(device, is_360=is_360, strength=float(ai_denoise_strength))
            except RuntimeError as exc:
                print(f"FIGYELEM: FastDVDnet AI denoise (JPG) nem indithato ({exc}), visszaallas bilateralis zajszuresre.")
                ai_dn_status = "unavailable"
            else:
                rgb_t, ai_dn_used, ai_dn_sigma, dn_p25, dn_fn, ai_dn_status = ai_dn.denoise_still_rgb(
                    rgb_t, iso_val=iso_val, valid_mask=valid_mask, still_scale=0.85
                )
                del ai_dn
                if use_cuda:
                    torch.cuda.empty_cache()
                iso_lbl = f"{iso_val:.0f}" if iso_val is not None else "n/a"
                if ai_dn_used:
                    print(f"FastDVDnet AI denoise (JPG): aktiv (sigma={ai_dn_sigma:.1f}, ISO={iso_lbl}, P25={dn_p25:.1f}, FN={dn_fn:.2f})")
                elif ai_dn_status == "oom":
                    print("FIGYELEM: FastDVDnet AI denoise (JPG) memoriahiany (OOM), visszaallas bilateralis zajszuresre.")
                else:
                    print(f"FastDVDnet AI denoise (JPG): kihagyva (vilagos/tiszta kep; ISO={iso_lbl}, P25={dn_p25:.1f}, FN={dn_fn:.2f})")

        if (denoise > 0.0 and not ai_dn_used) or sharpen > 0.0:
            y_t, uv_t = _rgb_to_yuv709(rgb_t)
            y_t = y_t.to(pix_dtype)
            uv_t = uv_t.to(pix_dtype)
            if valid_mask is None:
                valid_mask = torch.ones_like(y_t, dtype=torch.bool)
            if denoise > 0.0 and not ai_dn_used:
                y_t = bilateral_denoise(y_t, valid_mask, denoise, is_chroma=False)
                uv_t = bilateral_denoise(uv_t, valid_mask, denoise, is_chroma=True)
            sh_eff = (min(0.45, sharpen * 1.2) if sharpen > 0.0 else 0.0) if ai_dn_used else sharpen
            if sh_eff > 0.0:
                y_t = cas_sharpen_luma(y_t, valid_mask, sh_eff)
            rgb_t = _yuv709_to_rgb(y_t.float(), uv_t.float())

        if is_360:
            out_rgb = rgb_t[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
        else:
            l_img = rgb_t[0].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
            r_img = rgb_t[1].permute(1, 2, 0).round().clamp(0, 255).byte().cpu().numpy()
            out_rgb = np.concatenate([r_img, l_img] if swap_eyes else [l_img, r_img], axis=1)
        rgb_t = valid_mask = None
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
        elif use_mps and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    write_rgb_image(out_path, out_rgb, jpeg_q=jpeg_quality)
    out_h_img, out_w_img = out_rgb.shape[:2]
    exiftool = find_exiftool()
    if exiftool:
        stereo_mode = "mono" if is_360 else "left-right"
        cmd = [
            exiftool, "-overwrite_original", "-TagsFromFile", jpg_path, "-all:all",
            "-XMP-GSpherical:Spherical=true",
            "-XMP-GSpherical:Stitched=true",
            "-XMP-GSpherical:ProjectionType=equirectangular",
            f"-XMP-GSpherical:StereoMode={stereo_mode}",
            "-XMP-GPano:ProjectionType=equirectangular",
            "-XMP-GPano:UsePanoramaViewer=True",
            f"-XMP-GPano:FullPanoWidthPixels={out_w_img}",
            f"-XMP-GPano:FullPanoHeightPixels={out_h_img}",
            f"-XMP-GPano:CroppedAreaImageWidthPixels={out_w_img}",
            f"-XMP-GPano:CroppedAreaImageHeightPixels={out_h_img}",
            "-XMP-GPano:CroppedAreaLeftPixels=0",
            "-XMP-GPano:CroppedAreaTopPixels=0",
            "-XMP-GPano:PoseHeadingDegrees=0",
        ]
        if is_raw_dual:
            cmd += [
                "-XMP-app:Pmod=",
                "-XMP-app:Lcrp=",
                "-XMP-app:Rcrp=",
                f"-XMP-tiff:ImageWidth={out_w_img}",
                f"-XMP-tiff:ImageHeight={out_h_img}",
                f"-XMP-exif:ExifImageWidth={out_w_img}",
                f"-XMP-exif:ExifImageHeight={out_h_img}",
            ]
        if leveled or mode in ("horizon", "both"):
            cmd += ["-XMP-GPano:PosePitchDegrees=0", "-XMP-GPano:PoseRollDegrees=0"]
        if eff_capture_ts is not None:
            cd = _format_capture_dates(eff_capture_ts)
            cmd += [
                f"-EXIF:DateTimeOriginal={cd['exif_local']}",
                f"-EXIF:CreateDate={cd['exif_local']}",
                f"-EXIF:ModifyDate={cd['exif_local']}",
                f"-XMP-exif:DateTimeOriginal={cd['exif_local']}",
                f"-XMP-xmp:CreateDate={cd['xmp_local']}",
                f"-XMP-xmp:ModifyDate={cd['xmp_local']}",
            ]
        if ai_dn_used:
            note = f"vuze_cuda_render | FastDVDnet(sigma={ai_dn_sigma:.1f})"
            cmd += [f"-Comment={note}", f"-XMP-dc:Description={note}"]
        cmd.append(out_path)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"FIGYELEM: exiftool hiba ({res.stderr.strip()})")
    else:
        print("FIGYELEM: exiftool nem talalhato a PATH-ban, EXIF/XMP metadata kihagyva.")
    if eff_capture_ts is not None:
        try:
            os.utime(out_path, (eff_capture_ts, eff_capture_ts))
        except OSError:
            pass
    print(f"Kesz: {out_path}")
    return {
        "ai_denoise_used": bool(ai_dn_used),
        "ai_denoise_sigma": float(ai_dn_sigma),
        "ai_denoise_status": ai_dn_status,
    }


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="*", help="Nyers Vuze XR MP4 vagy osszefuzott JPG fajl(ok) (pl. *.JPG)")
    ap.add_argument("--ui", type=int, choices=[0, 1], default=None, help="Grafikus felulet (1=be [alap bemeneti fajl nelkul], 0=ki / csak parancssor)")
    ap.add_argument("-o", "--output", default=None, help="Kimeneti fajl (csak 1 bemenetnel)")
    ap.add_argument("-q", "--jpeg-quality", type=int, default=2, help="JPG mod: FFmpeg JPEG minoseg (kisebb=jobb, alap: 2)")
    ap.add_argument("--stab", choices=["none", "shake", "horizon", "both"], default="both", help="Stabilizacio mod")
    ap.add_argument("--eye", type=int, default=2880, help="Egy szem felbontasa (2880 -> 5760x2880)")
    ap.add_argument("--cq", type=int, default=17, help="NVENC/x265 minoseg (kisebb = jobb)")
    ap.add_argument("--smooth", type=float, default=0.8, help="Gauss simitas erossege masodpercben (pl. 0.5-1.5)")
    ap.add_argument("--imu-map", default="-y,x,z", help="IMU -> kamera tengely lekepezes")
    ap.add_argument("--sync-ms", type=float, default=None, help="IMU idobeli eltolas ms-ban (alapertelmezett: auto dinamikus bmdt zarido + optikai T_base)")
    ap.add_argument("--gyro-scale", type=float, default=1.0, help="Finomhangolo giro szorzo (deg/s->rad/s mar automatikus)")
    ap.add_argument("--kp", type=float, default=None, help="Mahony gravitacios aranyos visszacsatolas (alapertelmezett: auto; mozgo=0.05, nyugodt=0.15)")
    ap.add_argument("--ki", type=float, default=None, help="Mahony giro bias integralo erosseg (alapertelmezett: auto; mozgo=0.01, nyugodt=0.02)")
    ap.add_argument("--swap-eyes", action="store_true", help="Bal/jobb kimeneti szemek felcserelese")
    ap.add_argument("--all-audio", action="store_true", help="Osszes hangsav atmasolasa (ne csak az elso)")
    ap.add_argument("--8bit", dest="bit8", action="store_true", help="Regi 8-bites yuv420p kimenet (alapertelmezett: 10-bit HEVC Main10)")
    ap.add_argument("--sharpen", nargs="?", const=0.35, default=None, type=float, help="GPU CAS elesites zajkuszobbel (alapertelmezett: auto; 0=ki, vagy 0.0-1.0)")
    ap.add_argument("--denoise", nargs="?", const=0.35, default=None, type=float, help="GPU elvedo bilateralis zajszures (alapertelmezett: auto; 0=ki, vagy 0.0-1.0)")
    ap.add_argument("--rs-ms", nargs="?", const=15.0, default=15.0, type=float, help="Rolling shutter kompenzacio kiolvasasi ideje ms-ban (alap: 15.0; 0=ki)")
    ap.add_argument("--lens-repair", default="auto", help="Lencsehiba javitas: auto (szeriaszam alapjan), off, vagy profil JSON")
    ap.add_argument("--repair-strength", type=float, default=1.0, help="Lencsehiba javitas erosseg szorzo (alap: 1.0)")
    ap.add_argument("--repair-stride", type=int, default=2, help="Pass 1 kovetes lepeskoze (1=minden frame, 2=gyorsabb)")
    ap.add_argument("--no-seam-align", action="store_true", help="360 mod: automata 4-DOF es lokalis 2D varrat-igazitas kikapcsolasa")
    ap.add_argument("--seam-align-stride", type=int, default=2, help="360 mod: lokalis 2D varrat-igazitas lepeskoze (alap: 2, gyors kameramozgasnal auto 1; 1=minden kepkockan)")
    ap.add_argument("--no-temporal-repair", action="store_true", help="360 mod: idobeli (temporalis) lencsefolt-potlas kikapcsolasa")
    ap.add_argument("--mask-expand", type=float, default=36.0, help="360 mod: lencsefolt-maszk kiterjesztese a kulso fatyol-udvarra px-ben (alap: 36.0; 0=ki)")
    ap.add_argument("--northlock", type=int, choices=[0, 1], default=1, help="360 mod: iranytartas / World Lock (1=be [alap], 0=ki / koveto svenk)")
    ap.add_argument("--stereo-vfix", type=int, choices=[0, 1], default=1, help="180 SBS mod: 4 sarok + horizont fuggoleges sztereo korrekcio (1=be [alap], 0=ki)")
    ap.add_argument("--auto-wb", type=int, choices=[0, 1], default=1, help="Automata feheregyensuly (WB) korrekcio (1=be [alap], 0=ki)")
    ap.add_argument("--interp", type=int, choices=[0, 1], default=0, help="2x FPS AI interpolacio (RIFE v4.25, MIT; 1=be [~24 MB egyszeri letoltes], 0=ki [alap])")
    ap.add_argument("--interp-scale", type=float, choices=[0.25, 0.5], default=0.5, help="RIFE optikai aramlas skala (0.5=legjobb minoseg [alap], 0.25=gyorsabb)")
    ap.add_argument("--ai-denoise", type=int, choices=[0, 1], default=0, help="Adaptiv FastDVDnet AI zajszures MP4 es JPG modban (>=10 GB VRAM, no tiling, ~9.5 MB egyszeri letoltes; 0=ki [alap])")
    ap.add_argument("--ai-denoise-strength", type=float, default=1.0, help="FastDVDnet AI zajszures erosseg-szorzo (alap: 1.0)")
    ap.add_argument("--tag-only", choices=["mono", "left-right"], default=None, help="Csak VLC-kompatibilis spatial metadata beleirasa (rendereles nelkul)")
    args = ap.parse_args()
    want_ui = (args.ui == 1) or (args.ui is None and not args.input and not args.tag_only)
    if want_ui:
        initial_dir = args.input[0] if (args.input and os.path.isdir(args.input[0])) else None
        from vuze_ui import launch_ui
        launch_ui(initial_dir=initial_dir)
        raise SystemExit(0)
    if not args.input and not args.tag_only:
        ap.print_help()
        raise SystemExit(0)
    inputs = []
    for pat in args.input:
        if any(ch in pat for ch in ("*", "?", "[")):
            matched = sorted(glob.glob(pat))
            inputs.extend(matched if matched else [pat])
        else:
            inputs.append(pat)
    if not inputs:
        raise SystemExit("Nincs bemeneti fajl.")
    if args.tag_only:
        if len(inputs) > 1:
            raise SystemExit("A --tag-only csak egyetlen fajllal hasznalhato.")
        apply_spatial_metadata(inputs[0], args.tag_only)
        raise SystemExit(0)
    if args.output and len(inputs) > 1:
        raise SystemExit("Az -o/--output csak egyetlen bemeneti fajllal hasznalhato.")

    for inp in inputs:
        ext = os.path.splitext(inp)[1].lower()
        if ext in (".jpg", ".jpeg"):
            if args.output:
                out = args.output
            else:
                _meta = read_jpg_metadata(inp)
                _w, _ = probe_image_size(inp)
                suffix = "_360.jpg" if detect_jpg_is_360(_meta, _w) else "_180_LR_SBS.jpg"
                out = os.path.splitext(inp)[0] + suffix
            render_vuze_jpg(
                inp,
                out,
                mode=args.stab,
                swap_eyes=args.swap_eyes,
                sharpen=args.sharpen,
                denoise=args.denoise,
                lens_repair=args.lens_repair,
                repair_strength=args.repair_strength,
                jpeg_quality=args.jpeg_quality,
                stereo_vfix=args.stereo_vfix,
                auto_wb=args.auto_wb,
                ai_denoise=bool(args.ai_denoise),
                ai_denoise_strength=args.ai_denoise_strength,
            )
        else:
            if args.output:
                out = args.output
            else:
                try:
                    _scfg = extract_vuze_atoms(inp).get("scfg", b"180").decode("ascii", errors="ignore").strip()
                except Exception:
                    _scfg = "180"
                fps_tag = "_60fps" if args.interp else ""
                suffix = f"_360{fps_tag}_hevc.mp4" if _scfg == "360" else f"_180_SBS{fps_tag}_hevc.mp4"
                out = os.path.splitext(inp)[0] + suffix
            render_vuze(
                inp,
                out,
                mode=args.stab,
                eye_size=args.eye,
                cq=args.cq,
                smooth_sec=args.smooth,
                imu_map=args.imu_map,
                sync_ms=args.sync_ms,
                gyro_scale=args.gyro_scale,
                kp=args.kp,
                ki=args.ki,
                swap_eyes=args.swap_eyes,
                all_audio=args.all_audio,
                bit10=not args.bit8,
                sharpen=args.sharpen,
                denoise=args.denoise,
                rs_ms=args.rs_ms,
                lens_repair=args.lens_repair,
                repair_strength=args.repair_strength,
                repair_stride=args.repair_stride,
                seam_align=not args.no_seam_align,
                seam_align_stride=args.seam_align_stride,
                northlock=args.northlock,
                temporal_repair=not args.no_temporal_repair,
                mask_expand=args.mask_expand,
                stereo_vfix=args.stereo_vfix,
                auto_wb=args.auto_wb,
                interp=bool(args.interp),
                interp_scale=args.interp_scale,
                ai_denoise=bool(args.ai_denoise),
                ai_denoise_strength=args.ai_denoise_strength,
            )
