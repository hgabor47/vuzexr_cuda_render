import os
import gc
import re
import sys
import json
import queue
import threading
import subprocess
import webbrowser
import importlib.metadata
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np

from vuze_lens_repair import (
    DEFAULT_MASKS_DIR,
    read_jpg_metadata,
    read_jpg_metadata_batch,
    probe_image_size,
    detect_jpg_is_360,
    detect_jpg_is_raw_dual,
    find_vuze_jp2_sibling,
    calibrate_defect_profile,
    get_defect_count,
    list_defects,
    delete_defect_by_id,
    compute_saved_fix_preview_points,
)
from vuze_rife import is_rife_model_installed, ensure_rife_model
from vuze_fastdvdnet import (
    is_fastdvdnet_model_installed,
    ensure_fastdvdnet_model,
    check_fastdvdnet_vram,
    read_mp4_ai_denoise_map,
)
from vuze_upscale import is_span_model_installed, ensure_span_model
from vuze_vob import (
    scan_vob_directory,
    probe_vob_group,
    decode_vob_preview_rgb,
    render_vob_group,
)

SUPPORTED_EXTS = (".mp4", ".mov", ".jpg", ".jpeg")
RE_RENDER_FRAME = re.compile(r"Renderelve:\s*(\d+)\s*/\s*(\d+)")
RE_AI_DN_LIVE = re.compile(r"AI-DN\s+(ON\s*\(s=[\d.]+\)|skip)")
RE_PASS1_DONE = re.compile(r"Pass 1")
RE_RENDERED_JPG_STEM = re.compile(r"(_180_LR_SBS|_180_SBS|_180_LR|_360|_repaired)$", re.IGNORECASE)
RE_RENDERED_MP4_STEM = re.compile(r"(_hevc|_180_SBS|_360_hevc|_repaired)", re.IGNORECASE)
COL_HEADERS = (
    ("name", "Name"),
    ("type", "Type"),
    ("fps", "FPS"),
    ("fix", "Fix"),
    ("size", "Size"),
    ("date", "Date"),
    ("status", "Status"),
)


GITHUB_REPO_URL = "https://github.com/hgabor47/vuzexr_cuda_render"

LICENSES_SUMMARY = """\
Vuze XR CUDA Render — Third-Party Software & Open-Source Licenses
=================================================================

This application uses and/or downloads the following open-source components.
Full license texts for Python packages installed in the active runtime are
appended below whenever available from package metadata.

-----------------------------------------------------------------
1. COMPONENT OVERVIEW
-----------------------------------------------------------------

* Vuze XR CUDA Render
  Author: Gabor Horvath (Prelimutens)
  Co-developed with: Google Antigravity AI
  Repository: https://github.com/hgabor47/vuzexr_cuda_render

* Practical-RIFE v4.25 (IFNet_HDv3 / warplayer — on-demand download)
  Authors: Zhewei Huang (hzwer) / Megvii Research & contributors
  License: MIT License
  Source:  https://github.com/hzwer/Practical-RIFE
  License URL: https://github.com/hzwer/Practical-RIFE/blob/main/LICENSE
  Note: Model weights (~24 MB) are NOT bundled inside the executable;
        they are downloaded on demand into `models/` when 2x FPS is enabled.

* FastDVDnet (on-demand download)
  Authors: Matias Tassano, Julie Delon, Thomas Veit & contributors
  License: MIT License
  Source:  https://github.com/m-tassano/fastdvdnet
  License URL: https://github.com/m-tassano/fastdvdnet/blob/master/LICENSE
  Note: Model weights (~9.5 MB) are NOT bundled inside the executable;
        they are downloaded on demand into `models/` when AI Denoise is enabled.

* SPAN — Swift Parameter-free Attention Network (architecture)
  Authors: Hongyuan Yu et al.
  License: Apache License 2.0
  Source:  https://github.com/hongyuanyu/SPAN
  License URL: https://github.com/hongyuanyu/SPAN/blob/main/LICENSE

* 2xNomosUni_span_multijpg_ldl (SPAN 2x upscaler weights — on-demand download)
  Author: Philip Hofmann (Phhofm)
  License: CC BY 4.0 (Creative Commons Attribution 4.0 International)
  Source:  https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl
  License URL: https://creativecommons.org/licenses/by/4.0/
  Note: Model weights (~8.5 MB) are NOT bundled inside the executable;
        they are downloaded on demand into `models/` when 2x Upscale is enabled.

* PyTorch (torch)
  Copyright: Meta Platforms, Inc. and affiliates / PyTorch Contributors
  License: BSD 3-Clause License (plus bundled third-party notices)
  Source:  https://github.com/pytorch/pytorch
  License URL: https://github.com/pytorch/pytorch/blob/main/LICENSE
  Note: CUDA builds additionally include NVIDIA CUDA Runtime / cuDNN
        redistributables governed by the NVIDIA CUDA Toolkit EULA:
        https://docs.nvidia.com/cuda/eula/index.html

* NumPy
  Copyright: NumPy Developers
  License: BSD 3-Clause License
  Source:  https://github.com/numpy/numpy
  License URL: https://github.com/numpy/numpy/blob/main/LICENSE.txt

* PyYAML
  Copyright: Kirill Simonov / Ingy dot Net & contributors
  License: MIT License
  Source:  https://github.com/yaml/pyyaml
  License URL: https://github.com/yaml/pyyaml/blob/main/LICENSE

* uv (bundled in portable release executables)
  Copyright: Astral Software Inc.
  License: Dual-licensed under Apache License 2.0 OR MIT License
  Source:  https://github.com/astral-sh/uv
  License URLs:
    https://github.com/astral-sh/uv/blob/main/LICENSE-APACHE
    https://github.com/astral-sh/uv/blob/main/LICENSE-MIT

* PyInstaller (used to package the portable launcher executable)
  Copyright: PyInstaller Development Team
  License: GPLv2 with Bootloader Exception (allows distributing
           proprietary or open-source bundled applications without
           extending GPL to the user's code)
  Source:  https://github.com/pyinstaller/pyinstaller
  License URL: https://github.com/pyinstaller/pyinstaller/blob/develop/COPYING.txt

* Python 3.12 & Tkinter
  Copyright: Python Software Foundation (PSF)
  License: PSF License Version 2 (Tcl/Tk under BSD-style terms)
  Source:  https://www.python.org/
  License URL: https://docs.python.org/3/license.html

* FFmpeg & FFprobe (external standalone CLI subprocesses)
  Copyright: FFmpeg Developers
  License: LGPL v2.1+ or GPL v2+/v3+ depending on the installed build
  Source & Download: https://ffmpeg.org/download.html
  Legal / License:   https://ffmpeg.org/legal.html
  Note: Invoked strictly as separate command-line processes (not linked
        into this application). Complete corresponding source code is
        available from https://ffmpeg.org/download.html.

* ExifTool (external standalone CLI subprocess)
  Copyright: Phil Harvey
  License: Artistic License 1.0 OR GNU General Public License v1+
  Source & Info: https://exiftool.org/
  Note: Invoked strictly as a separate command-line process to read and
        write camera/spatial EXIF and XMP metadata.

-----------------------------------------------------------------
2. MANDATORY NOTICES & ATTRIBUTION
-----------------------------------------------------------------

MIT License (Practical-RIFE v4.25, FastDVDnet, PyYAML, uv [MIT option]):
  Provided "as is", without warranty of any kind. Copyright and permission
  notices must be preserved in copies or substantial portions of the software.
  Official text: https://opensource.org/license/mit

BSD 3-Clause License (PyTorch, NumPy):
  Redistribution and use in source and binary forms require retaining the
  copyright notice, conditions, and disclaimer, and prohibit using the
  copyright holder's or contributors' names for endorsement without consent.
  Official text: https://opensource.org/license/bsd-3-clause

Apache License 2.0 (uv [Apache-2.0 option]):
  Licensed under the Apache License, Version 2.0; provided "as is" without
  warranties or conditions of any kind.
  Official text: https://www.apache.org/licenses/LICENSE-2.0

GPLv2 Bootloader Exception (PyInstaller):
  The PyInstaller bootloader is distributed under GPLv2 with a special
  exception permitting its use to build and distribute applications under
  the author's own license terms.

FFmpeg / ExifTool Standalone Subprocess Notice:
  FFmpeg, FFprobe, and ExifTool are executed strictly as independent external
  programs via OS process invocation. Users may replace these binaries with
  compatible builds at any time; source code for FFmpeg is available at
  https://ffmpeg.org/download.html and for ExifTool at https://exiftool.org/.

-----------------------------------------------------------------
3. INSTALLED RUNTIME PACKAGE LICENSE FILES
-----------------------------------------------------------------
"""


def _read_dist_license_text(dist_name, max_chars=24000):
    try:
        dist = importlib.metadata.distribution(dist_name)
    except Exception:
        return None
    ver = getattr(dist, "version", "?")
    files = list(dist.files or [])
    lic_files = [
        f for f in files
        if any(tok in f.name.lower() for tok in ("license", "copying", "notice"))
        and "dist-info" in str(f).replace("\\", "/")
    ]
    if not lic_files:
        return f"[{dist_name} {ver}] (No bundled license file found in dist-info.)"
    chunks = [f"=== {dist_name} {ver} ==="]
    total = 0
    for f in sorted(lic_files, key=lambda p: p.name.lower())[:3]:
        try:
            full = dist.locate_file(f)
            with open(full, "r", encoding="utf-8", errors="replace") as fh:
                txt = fh.read(max(0, max_chars - total)).strip()
            if txt:
                chunks.append(f"--- {f.name} ---\n{txt}")
                total += len(txt)
            if total >= max_chars:
                chunks.append("... (truncated; see official LICENSE URL above)")
                break
        except OSError:
            continue
    return "\n\n".join(chunks)


def build_licenses_text():
    parts = [LICENSES_SUMMARY.strip()]
    for pkg in ("torch", "numpy", "PyYAML", "pyinstaller"):
        block = _read_dist_license_text(pkg)
        if block:
            parts.append(block)
    return "\n\n".join(parts) + "\n"


def _fmt_size(nbytes):
    if nbytes < 1024:
        return f"{nbytes} B"
    if nbytes < 1024 * 1024:
        return f"{nbytes / 1024.0:.1f} KB"
    if nbytes < 1024 * 1024 * 1024:
        return f"{nbytes / (1024.0 * 1024.0):.1f} MB"
    return f"{nbytes / (1024.0 * 1024.0 * 1024.0):.2f} GB"


def _probe_video_streams(path):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v",
        "-show_entries", "stream=width,height",
        "-of", "json",
        path,
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    streams = data.get("streams", [])
    if not streams:
        return 0, 0, 0
    return int(streams[0]["width"]), int(streams[0]["height"]), len(streams)


def _decode_preview_rgb(path, max_w=2400, max_h=1200, is_video=False, jp2_path=None):
    max_w = max(320, int(max_w))
    max_h = max(240, int(max_h))
    if not is_video and jp2_path and os.path.isfile(jp2_path):
        sw, sh = probe_image_size(path)
        orig_w, orig_h = sw * 2, sh
        scale = min(max_w / max(orig_w, 1), max_h / max(orig_h, 1), 1.0)
        ew = max(2, int(round(sw * scale)))
        eh = max(2, int(round(sh * scale)))
        dw, dh = ew * 2, eh
        cmd = [
            "ffmpeg", "-v", "error", "-i", path, "-i", jp2_path,
            "-filter_complex",
            f"[0:v]scale={ew}:{eh}[a];[1:v]scale={ew}:{eh}[b];[a][b]hstack=inputs=2[v]",
            "-map", "[v]", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        raw = subprocess.check_output(cmd)
        expected = dw * dh * 3
        if len(raw) < expected:
            raise RuntimeError("Failed to decode RAW JPG+JP2 preview.")
        rgb = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(dh, dw, 3).copy()
        return rgb, orig_w, orig_h
    if not is_video:
        orig_w, orig_h = probe_image_size(path)
        scale = min(max_w / max(orig_w, 1), max_h / max(orig_h, 1), 1.0)
        dw = max(2, int(round(orig_w * scale)))
        dh = max(2, int(round(orig_h * scale)))
        cmd = [
            "ffmpeg", "-v", "error", "-i", path,
            "-vf", f"scale={dw}:{dh}",
            "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        raw = subprocess.check_output(cmd)
        expected = dw * dh * 3
        if len(raw) < expected:
            raise RuntimeError("Failed to decode JPG preview.")
        rgb = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(dh, dw, 3).copy()
        return rgb, orig_w, orig_h
    else:
        sw, sh, n_streams = _probe_video_streams(path)
        if n_streams == 0 or sw <= 0 or sh <= 0:
            raise RuntimeError("No video stream found in file.")
        if n_streams >= 2:
            orig_w, orig_h = sw * 2, sh
            scale = min(max_w / orig_w, max_h / orig_h, 1.0)
            ew = max(2, int(round(sw * scale)))
            eh = max(2, int(round(sh * scale)))
            dw, dh = ew * 2, eh
            cmd = [
                "ffmpeg", "-v", "error", "-i", path,
                "-filter_complex",
                f"[0:v:0]scale={ew}:{eh}[a];[0:v:1]scale={ew}:{eh}[b];[a][b]hstack=inputs=2[v]",
                "-map", "[v]", "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ]
        else:
            orig_w, orig_h = sw, sh
            scale = min(max_w / orig_w, max_h / orig_h, 1.0)
            dw = max(2, int(round(orig_w * scale)))
            dh = max(2, int(round(orig_h * scale)))
            cmd = [
                "ffmpeg", "-v", "error", "-i", path,
                "-map", "0:v:0", "-vf", f"scale={dw}:{dh}",
                "-vframes", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
            ]
        raw = subprocess.check_output(cmd)
        expected = dw * dh * 3
        if len(raw) < expected:
            raise RuntimeError("Failed to decode video preview.")
        rgb = np.frombuffer(raw[:expected], dtype=np.uint8).reshape(dh, dw, 3).copy()
        return rgb, orig_w, orig_h


def _parse_rate_str(rate_str):
    if not rate_str or "/" not in str(rate_str):
        try:
            v = float(rate_str)
            return v if v > 0 else None
        except Exception:
            return None
    try:
        num, den = map(int, str(rate_str).split("/", 1))
        if num > 0 and den > 0:
            return num / float(den)
    except Exception:
        pass
    return None


def _fmt_fps(fps_val):
    if fps_val is None or fps_val <= 0:
        return "—"
    if abs(fps_val - round(fps_val)) < 0.02:
        return f"{int(round(fps_val))}"
    return f"{fps_val:.2f}"


def _probe_mp4_meta(path):
    """Return (ftype, serial, fps_val, fps_str, is_raw) for an MP4/MOV file."""
    from vuze_cuda_render import extract_vuze_atoms

    try:
        atoms = extract_vuze_atoms(path)
    except Exception:
        atoms = {}
    scfg = atoms.get("scfg", b"").decode("ascii", errors="ignore").strip()
    serial = atoms.get("slno", b"").decode("ascii", errors="ignore").strip()
    has_cali = bool(atoms.get("cali"))

    n_streams = 0
    fps_val = None
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v",
            "-show_entries", "stream=r_frame_rate,avg_frame_rate",
            "-of", "json",
            path,
        ]
        data = json.loads(subprocess.check_output(cmd, text=True, timeout=10))
        streams = data.get("streams", [])
        n_streams = len(streams)
        if streams:
            s0 = streams[0]
            fps_val = _parse_rate_str(s0.get("avg_frame_rate")) or _parse_rate_str(s0.get("r_frame_rate"))
    except Exception:
        pass

    stem = os.path.splitext(os.path.basename(path))[0]
    if has_cali and n_streams >= 2 and scfg in ("180", "360"):
        ftype = "2D 360 MP4" if scfg == "360" else "3D 180 MP4"
        is_raw = True
    elif atoms.get("bmdt") or atoms.get("slno") or atoms.get("vdoc") or RE_RENDERED_MP4_STEM.search(stem):
        ftype = "Rendered MP4"
        is_raw = False
    else:
        ftype = "Other MP4"
        is_raw = False
    return ftype, serial, fps_val, _fmt_fps(fps_val), is_raw


def _read_mp4_type_serial(path):
    ftype, serial, _fps_val, _fps_str, _is_raw = _probe_mp4_meta(path)
    return ftype, serial


class _QueueLogStream:
    """Thread-safe stdout wrapper pushing complete lines into a UI queue."""

    def __init__(self, ui_queue, orig_stream=None, on_line=None):
        self.ui_queue = ui_queue
        self.orig_stream = orig_stream
        self.on_line = on_line
        self._buf = ""
        self._lock = threading.Lock()

    def write(self, text):
        if self.orig_stream is not None:
            try:
                self.orig_stream.write(text)
            except Exception:
                pass
        with self._lock:
            self._buf += text
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                line = line.rstrip("\r")
                if line:
                    self.ui_queue.put(("log", line))
                    if self.on_line is not None:
                        self.on_line(line)
        return len(text)

    def flush(self):
        if self.orig_stream is not None:
            try:
                self.orig_stream.flush()
            except Exception:
                pass
        with self._lock:
            if self._buf.strip():
                line = self._buf.strip()
                self._buf = ""
                self.ui_queue.put(("log", line))
                if self.on_line is not None:
                    self.on_line(line)


class VuzeApp:
    def __init__(self, root, initial_dir=None):
        self.root = root
        self.root.title("Vuze XR CUDA Render")
        self.root.geometry("1260x780")
        self.root.minsize(980, 620)

        self.ui_queue = queue.Queue()
        self.cancel_event = threading.Event()
        self.worker_busy = False
        self.scan_gen = 0

        self.open_dir = None
        self.save_dir = None
        self.save_dir_manual = False
        # item_id -> dict(path, name, ext, ftype, serial, checked, size_str, date_str, status)
        self.items = {}

        # Preview & zoom state
        self.preview_photo = None
        self.preview_path = None
        self.preview_ftype = ""
        self.preview_serial = ""
        self.preview_is_360 = False
        self.preview_is_video = False
        self.base_rgb = None  # uint8 [bh, bw, 3]
        self.orig_size = None  # (orig_w, orig_h)
        self.zoom = 1.0
        self.view_cx = 0.0
        self.view_cy = 0.0
        self._drag_last = None
        self._resize_after_id = None
        self.spot_mode = False
        self.picked_seed = None  # (seed_x, seed_y) in original image coords
        self.saved_fix_points = []  # [(px, py, label), ...] in original image coords
        self.show_fix_var = tk.BooleanVar(value=True)
        self.interp_var = tk.BooleanVar(value=False)
        self.rife_downloading = False
        self.ai_denoise_var = tk.BooleanVar(value=False)
        self.fastdvd_downloading = False
        self.mode_var = tk.StringVar(value="VUZE")
        self.upscale_var = tk.BooleanVar(value=False)
        self.upscale_user_override = False
        self.span_downloading = False
        self.ai_map_data = None
        self.sort_col = "name"
        self.marker_ids = []
        self._info_win = None

        self._build_style()
        self._build_layout()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(100, self._poll_queue)

        if initial_dir and os.path.isdir(initial_dir):
            self.load_directory(initial_dir)

    def _build_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("aqua" if sys.platform == "darwin" else "vista")
        except tk.TclError:
            pass
        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"))
        style.configure("Treeview", rowheight=24)

    def _build_layout(self):
        # Top toolbar (2 stacked rows: full-width OPEN DIR / SAVE DIR paths)
        top = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        top.pack(fill=tk.X)
        top.columnconfigure(2, weight=1)

        mode_frame = ttk.Frame(top)
        mode_frame.grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Label(mode_frame, text="Mode:").pack(side=tk.LEFT, padx=(0, 3))
        self.cmb_mode = ttk.Combobox(
            mode_frame, textvariable=self.mode_var, values=("VUZE", "VOB"),
            state="readonly", width=6,
        )
        self.cmb_mode.pack(side=tk.LEFT)
        self.cmb_mode.bind("<<ComboboxSelected>>", self._on_mode_changed)

        ttk.Button(top, text="OPEN DIR", width=10, command=self._choose_open_dir).grid(row=0, column=1, sticky="w")
        self.lbl_open_dir = ttk.Label(top, text="(not selected)", foreground="#444444", anchor=tk.W)
        self.lbl_open_dir.grid(row=0, column=2, sticky="ew", padx=(6, 12))

        opts_frame = ttk.Frame(top)
        opts_frame.grid(row=0, column=3, sticky="e")
        up_label = "2x Upscale" if is_span_model_installed() else "Enable 2x Upscale"
        self.chk_upscale = ttk.Checkbutton(
            opts_frame,
            text=up_label,
            variable=self.upscale_var,
            command=self._on_toggle_upscale,
            state=tk.DISABLED,
        )
        self.chk_upscale.pack(side=tk.LEFT, padx=(0, 10))
        ai_dn_label = "AI Denoise" if is_fastdvdnet_model_installed() else "Enable AI Denoise"
        self.chk_ai_denoise = ttk.Checkbutton(
            opts_frame,
            text=ai_dn_label,
            variable=self.ai_denoise_var,
            command=self._on_toggle_ai_denoise,
        )
        self.chk_ai_denoise.pack(side=tk.LEFT, padx=(0, 10))
        interp_label = "2x FPS" if is_rife_model_installed() else "Enable 2x FPS"
        self.chk_interp = ttk.Checkbutton(
            opts_frame,
            text=interp_label,
            variable=self.interp_var,
            command=self._on_toggle_interp,
        )
        self.chk_interp.pack(side=tk.LEFT)

        ttk.Button(top, text="SAVE DIR", width=10, command=self._choose_save_dir).grid(row=1, column=1, sticky="w", pady=(4, 0))
        self.lbl_save_dir = ttk.Label(top, text="(auto: OPEN DIR\\SAVE)", foreground="#444444", anchor=tk.W)
        self.lbl_save_dir.grid(row=1, column=2, sticky="ew", padx=(6, 12), pady=(4, 0))

        act_frame = ttk.Frame(top)
        act_frame.grid(row=1, column=3, sticky="e", pady=(4, 0))
        self.btn_convert = ttk.Button(act_frame, text="CONVERT", width=11, style="Accent.TButton", command=self._start_convert)
        self.btn_convert.pack(side=tk.LEFT)
        self.btn_stop = ttk.Button(act_frame, text="STOP", width=8, command=self._stop_convert, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=(5, 0))
        self.btn_info = ttk.Button(act_frame, text="INFO", width=6, command=self._show_info_dialog)
        self.btn_info.pack(side=tk.LEFT, padx=(5, 0))

        # Center split pane
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        # Left pane: file list
        left = ttk.Frame(paned, padding=(0, 0, 4, 0))
        paned.add(left, weight=5)

        cols = tuple(c for c, _ in COL_HEADERS)
        self.tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="extended")
        for col, title in COL_HEADERS:
            hdr_txt = f"{title} ▲" if col == self.sort_col else title
            self.tree.heading(col, text=hdr_txt, command=lambda c=col: self._sort_by_column(c))

        self.tree.column("name", width=115, minwidth=80, anchor=tk.W)
        self.tree.column("type", width=92, minwidth=74, anchor=tk.CENTER, stretch=False)
        self.tree.column("fps", width=52, minwidth=44, anchor=tk.CENTER, stretch=False)
        self.tree.column("fix", width=56, minwidth=46, anchor=tk.CENTER, stretch=False)
        self.tree.column("size", width=74, minwidth=60, anchor=tk.E, stretch=False)
        self.tree.column("date", width=108, minwidth=94, anchor=tk.CENTER, stretch=False)
        self.tree.column("status", width=108, minwidth=86, anchor=tk.CENTER, stretch=False)
        self.tree.tag_configure("non_raw", foreground="#9a9a9a")

        ysb = ttk.Scrollbar(left, orient=tk.VERTICAL, command=self.tree.yview)
        xsb = ttk.Scrollbar(left, orient=tk.HORIZONTAL, command=self.tree.xview)
        self.tree.configure(yscrollcommand=ysb.set, xscrollcommand=xsb.set)

        self.tree.grid(row=0, column=0, sticky="nsew")
        ysb.grid(row=0, column=1, sticky="ns")
        xsb.grid(row=1, column=0, sticky="ew")
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._update_count())
        self.tree.bind("<Double-1>", self._on_tree_double_click)
        self.tree.bind("<Control-a>", self._select_all_evt)
        self.tree.bind("<Control-A>", self._select_all_evt)

        left_bar = ttk.Frame(left, padding=(0, 6, 0, 0))
        left_bar.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.btn_open_item = ttk.Button(left_bar, text="OPEN", width=10, command=self._open_selected)
        self.btn_open_item.pack(side=tk.LEFT)
        ttk.Button(left_bar, text="Select All", width=11, command=lambda: self._set_all_selected(True)).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(left_bar, text="Clear", width=8, command=lambda: self._set_all_selected(False)).pack(side=tk.LEFT, padx=(4, 0))
        self.lbl_count = ttk.Label(left_bar, text="Selected: 0 / 0")
        self.lbl_count.pack(side=tk.RIGHT)

        # Right pane: preview + Lens Damage Fix
        right = ttk.Frame(paned, padding=(4, 0, 0, 0))
        paned.add(right, weight=6)

        r_hdr = ttk.Frame(right, padding=(0, 0, 0, 2))
        r_hdr.pack(fill=tk.X)
        self.lbl_preview_info = ttk.Label(r_hdr, text="Select a file and click OPEN.", font=("Segoe UI", 9, "bold"), anchor=tk.W)
        self.lbl_preview_info.pack(side=tk.LEFT, fill=tk.X, expand=True)

        r_btns = ttk.Frame(right, padding=(0, 0, 0, 2))
        r_btns.pack(fill=tk.X)
        self.btn_spot_mode = ttk.Button(r_btns, text="Mark Lens Damage", width=21, command=self._toggle_spot_mode, state=tk.DISABLED)
        self.btn_spot_mode.pack(side=tk.LEFT)
        self.btn_save_spot = ttk.Button(r_btns, text="Save Fix", width=10, command=self._save_spot, state=tk.DISABLED)
        self.btn_save_spot.pack(side=tk.LEFT, padx=(6, 0))
        self.btn_delete_spot = ttk.Button(r_btns, text="Delete Fix", width=11, command=self._delete_spot, state=tk.DISABLED)
        self.btn_delete_spot.pack(side=tk.LEFT, padx=(6, 0))
        self.chk_show_fix = ttk.Checkbutton(r_btns, text="Show Fix", variable=self.show_fix_var, command=self._redraw_marker)
        self.chk_show_fix.pack(side=tk.LEFT, padx=(14, 0))

        r_prof = ttk.Frame(right, padding=(0, 0, 0, 2))
        r_prof.pack(fill=tk.X)
        self.lbl_profile_info = ttk.Label(r_prof, text="Lens Fix: OFF", foreground="#666666", font=("Segoe UI", 9, "bold"), anchor=tk.W)
        self.lbl_profile_info.pack(side=tk.LEFT, anchor=tk.W)

        r_hint = ttk.Frame(right, padding=(0, 0, 0, 4))
        r_hint.pack(fill=tk.X)
        self.lbl_spot_info = ttk.Label(r_hint, text="", foreground="#b02a2a", anchor=tk.W)
        self.lbl_spot_info.pack(side=tk.LEFT, anchor=tk.W)

        self.canvas = tk.Canvas(right, bg="#181818", highlightthickness=1, highlightbackground="#333333")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_lpress)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        self.canvas.bind("<ButtonPress-2>", self._on_canvas_pan_start)
        self.canvas.bind("<B2-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-2>", self._on_canvas_release)
        self.canvas.bind("<ButtonPress-3>", self._on_canvas_pan_start)
        self.canvas.bind("<B3-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-3>", self._on_canvas_release)
        self.canvas.bind("<MouseWheel>", self._on_canvas_wheel)
        self.canvas.bind("<Button-4>", lambda e: self._on_canvas_wheel_step(e, 1.25))
        self.canvas.bind("<Button-5>", lambda e: self._on_canvas_wheel_step(e, 1.0 / 1.25))
        self.canvas.bind("<Configure>", self._on_canvas_configure)

        # Collapsible AI Denoise timeline strip (live during CONVERT or from MP4 bmdt rtype=10)
        self.ai_map_frame = ttk.Frame(right, padding=(0, 4, 0, 0))
        self.lbl_ai_map = ttk.Label(self.ai_map_frame, text="", font=("Segoe UI", 8), foreground="#225577", anchor=tk.W)
        self.lbl_ai_map.pack(fill=tk.X)
        self.ai_map_canvas = tk.Canvas(
            self.ai_map_frame, height=14, bg="#262626", highlightthickness=1, highlightbackground="#444444"
        )
        self.ai_map_canvas.pack(fill=tk.X, pady=(2, 0))
        self.ai_map_canvas.bind("<Configure>", self._draw_ai_map)

        # Bottom panel: progress + log
        bot = ttk.Frame(self.root, padding=(8, 4, 8, 8))
        bot.pack(fill=tk.X)

        p1 = ttk.Frame(bot)
        p1.pack(fill=tk.X, pady=(0, 2))
        self.lbl_overall = ttk.Label(p1, text="Overall: Ready", width=36, anchor=tk.W)
        self.lbl_overall.pack(side=tk.LEFT)
        self.prog_overall = ttk.Progressbar(p1, mode="determinate", maximum=100)
        self.prog_overall.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))

        p2 = ttk.Frame(bot)
        p2.pack(fill=tk.X, pady=(0, 4))
        self.lbl_current = ttk.Label(p2, text="Current: —", width=36, anchor=tk.W)
        self.lbl_current.pack(side=tk.LEFT)
        self.prog_current = ttk.Progressbar(p2, mode="determinate", maximum=100)
        self.prog_current.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))

        log_frame = ttk.Frame(bot)
        log_frame.pack(fill=tk.X)
        self.txt_log = tk.Text(
            log_frame, height=6, wrap=tk.WORD, state=tk.DISABLED,
            bg="#151515", fg="#d8d8d8", font=("Consolas", 9),
        )
        log_sb = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.txt_log.yview)
        self.txt_log.configure(yscrollcommand=log_sb.set)
        self.txt_log.pack(side=tk.LEFT, fill=tk.X, expand=True)
        log_sb.pack(side=tk.RIGHT, fill=tk.Y)

    # ------------------------------------------------------------------
    # Directory & file list management
    # ------------------------------------------------------------------

    def _choose_open_dir(self):
        if self.worker_busy:
            return
        d = filedialog.askdirectory(initialdir=self.open_dir or os.getcwd(), title="Select Working Folder (OPEN DIR)")
        if d:
            self.load_directory(d)

    def _choose_save_dir(self):
        if self.worker_busy:
            return
        init_d = self.save_dir if (self.save_dir and os.path.isdir(self.save_dir)) else (self.open_dir or os.getcwd())
        d = filedialog.askdirectory(initialdir=init_d, title="Select Output Folder (SAVE DIR)")
        if d:
            self.save_dir_manual = True
            self.save_dir = os.path.abspath(d)
            self.lbl_save_dir.configure(text=self.save_dir)
            self._append_log(f"SAVE DIR: {self.save_dir}")

    @staticmethod
    def _short_path(p, max_len=40):
        return p if len(p) <= max_len else ("..." + p[-(max_len - 3):])

    def _on_mode_changed(self, _event=None):
        if self.worker_busy:
            return
        mode = self.mode_var.get()
        self.upscale_user_override = False
        if mode == "VOB":
            self.chk_upscale.configure(state=tk.NORMAL)
            self._append_log("Mode switched to VOB (DVD VIDEO_TS / VHS restoration).")
        else:
            self.upscale_var.set(False)
            self.chk_upscale.configure(state=tk.DISABLED)
            self._append_log("Mode switched to VUZE (Vuze XR 3D 180° / 2D 360°).")
        if self.open_dir and os.path.isdir(self.open_dir):
            self.load_directory(self.open_dir)

    def load_directory(self, directory):
        self.open_dir = os.path.abspath(directory)
        self.lbl_open_dir.configure(text=self.open_dir)
        if not self.save_dir_manual:
            self.save_dir = os.path.join(self.open_dir, "SAVE")
            self.lbl_save_dir.configure(text=self.save_dir)

        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self.items.clear()
        self.upscale_user_override = False

        mode = self.mode_var.get()
        self.scan_gen += 1
        gen = self.scan_gen

        if mode == "VOB":
            vob_groups = scan_vob_directory(self.open_dir)
            scan_jobs = []
            for grp in vob_groups:
                size_str = _fmt_size(grp["size_bytes"])
                date_str = datetime.fromtimestamp(grp["mtime"]).strftime("%Y-%m-%d %H:%M") if grp["mtime"] > 0 else "—"
                iid = self.tree.insert("", tk.END, values=(grp["name"], "VOB", "—", "—", size_str, date_str, ""))
                self.items[iid] = {
                    "mode": "VOB",
                    "path": grp["vob_paths"][0],
                    "vob_paths": grp["vob_paths"],
                    "out_stem": grp["out_stem"],
                    "name": grp["name"],
                    "ext": ".vob",
                    "ftype": "VOB",
                    "fps_val": None,
                    "fps_str": "—",
                    "serial": "",
                    "fix": "—",
                    "fix_cnt": 0,
                    "is_raw": True,
                    "vob_info": None,
                    "size_bytes": int(grp["size_bytes"]),
                    "size_str": size_str,
                    "mtime": float(grp["mtime"]),
                    "date_str": date_str,
                    "status": "",
                }
                scan_jobs.append((iid, grp["vob_paths"]))
            self._update_column_headers()
            self._update_count()
            self._append_log(f"OPEN DIR (VOB): {self.open_dir} ({len(scan_jobs)} title sets / files)")
            if scan_jobs:
                threading.Thread(target=self._scan_vob_worker, args=(gen, scan_jobs), daemon=True).start()
            return

        entries = []
        try:
            names = sorted(os.listdir(self.open_dir), key=lambda s: s.lower())
        except OSError as e:
            messagebox.showerror("Error", f"Could not read folder:\n{e}")
            return

        for name in names:
            ext = os.path.splitext(name)[1].lower()
            if ext not in SUPPORTED_EXTS:
                continue
            full = os.path.join(self.open_dir, name)
            if not os.path.isfile(full):
                continue
            try:
                st = os.stat(full)
            except OSError:
                continue
            size_str = _fmt_size(st.st_size)
            date_str = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
            init_type = "JPG" if ext in (".jpg", ".jpeg") else "MP4"
            iid = self.tree.insert("", tk.END, values=(name, init_type, "—", "", size_str, date_str, ""))
            self.items[iid] = {
                "mode": "VUZE",
                "path": full,
                "name": name,
                "ext": ext,
                "ftype": init_type,
                "fps_val": None,
                "fps_str": "—",
                "serial": "",
                "fix": "",
                "fix_cnt": 0,
                "is_raw": True,
                "size_bytes": int(st.st_size),
                "size_str": size_str,
                "mtime": float(st.st_mtime),
                "date_str": date_str,
                "status": "",
            }
            entries.append((iid, full, ext))

        self._update_column_headers()
        self._update_count()
        self._append_log(f"OPEN DIR: {self.open_dir} ({len(entries)} files)")

        if entries:
            threading.Thread(target=self._scan_types_worker, args=(gen, entries), daemon=True).start()

    def _scan_vob_worker(self, gen, scan_jobs):
        for iid, vob_paths in scan_jobs:
            if gen != self.scan_gen:
                return
            try:
                vinfo = probe_vob_group(vob_paths)
                self.ui_queue.put(("vob_meta", (gen, iid, vinfo)))
            except Exception as exc:
                self.ui_queue.put(("log", f"VOB probe error ({os.path.basename(vob_paths[0])}): {exc}"))

    def _scan_types_worker(self, gen, entries):
        jpg_entries = [(iid, p) for iid, p, ext in entries if ext in (".jpg", ".jpeg")]
        mp4_entries = [(iid, p) for iid, p, ext in entries if ext in (".mp4", ".mov")]

        if jpg_entries:
            try:
                meta_map = read_jpg_metadata_batch([p for _, p in jpg_entries])
            except Exception:
                meta_map = {}
            for iid, p in jpg_entries:
                if gen != self.scan_gen:
                    return
                key = os.path.normcase(os.path.abspath(p))
                meta = meta_map.get(key, {})
                img_w = meta.get("ImageWidth") or 0
                img_h = meta.get("ImageHeight") or 0
                is_360 = detect_jpg_is_360(meta, img_w)
                is_raw_dual = detect_jpg_is_raw_dual(meta, img_w, img_h)
                serial = str(meta.get("Slno") or meta.get("SerialNumber") or "").strip()
                has_vuze = bool(meta.get("Scfg") or meta.get("Slno"))
                stem = os.path.splitext(os.path.basename(p))[0]
                stitched_val = str(meta.get("Stitched") or "").strip().lower()
                is_rendered = (stitched_val in ("true", "1")) or bool(RE_RENDERED_JPG_STEM.search(stem))
                if has_vuze and not is_rendered:
                    if is_raw_dual:
                        if find_vuze_jp2_sibling(p):
                            ftype = "2D 360 RAW JPG" if is_360 else "3D 180 RAW JPG"
                            is_raw = True
                        else:
                            ftype = "RAW JPG (no JP2)"
                            is_raw = False
                    else:
                        ftype = "2D 360 JPG" if is_360 else "3D 180 JPG"
                        is_raw = True
                elif is_rendered and (has_vuze or stitched_val in ("true", "1")):
                    ftype = "Rendered JPG"
                    is_raw = False
                else:
                    ftype = "Other JPG"
                    is_raw = False
                self.ui_queue.put(("meta", (gen, iid, ftype, serial, None, "—", is_raw)))

        for iid, p in mp4_entries:
            if gen != self.scan_gen:
                return
            ftype, serial, fps_val, fps_str, is_raw = _probe_mp4_meta(p)
            self.ui_queue.put(("meta", (gen, iid, ftype, serial, fps_val, fps_str, is_raw)))

    def _update_column_headers(self):
        for col, title in COL_HEADERS:
            hdr_txt = f"{title} ▲" if col == self.sort_col else title
            self.tree.heading(col, text=hdr_txt)

    def _sort_key(self, iid, col):
        info = self.items[iid]
        if col == "name":
            return info["name"].lower()
        if col == "type":
            return info["ftype"].lower()
        if col == "fps":
            return (0, info["fps_val"]) if info["fps_val"] is not None else (1, 0.0)
        if col == "fix":
            return (0, info["fix_cnt"]) if info["is_raw"] else (1, 0)
        if col == "size":
            return info["size_bytes"]
        if col == "date":
            return info["mtime"]
        if col == "status":
            return info["status"].lower()
        return info["name"].lower()

    def _sort_by_column(self, col):
        self.sort_col = col
        self._update_column_headers()
        all_ids = list(self.tree.get_children(""))
        all_ids.sort(key=lambda iid: (self._sort_key(iid, col), self.items[iid]["name"].lower()))
        for pos, iid in enumerate(all_ids):
            self.tree.move(iid, "", pos)

    def _set_all_selected(self, state):
        all_ids = list(self.tree.get_children(""))
        if state:
            raw_ids = [iid for iid in all_ids if iid in self.items and self.items[iid]["is_raw"]]
            if all_ids:
                self.tree.selection_remove(all_ids)
            if raw_ids:
                self.tree.selection_set(raw_ids)
        else:
            if all_ids:
                self.tree.selection_remove(all_ids)
        self._update_count()

    def _select_all_evt(self, _event):
        self._set_all_selected(True)
        return "break"

    def _refresh_row(self, iid):
        info = self.items.get(iid)
        if not info:
            return
        tags = () if info["is_raw"] else ("non_raw",)
        self.tree.item(
            iid,
            values=(info["name"], info["ftype"], info["fps_str"], info["fix"], info["size_str"], info["date_str"], info["status"]),
            tags=tags,
        )

    def _fix_flag_text(self, serial):
        cnt = get_defect_count(serial)
        if cnt <= 0:
            return "—"
        if cnt == 1:
            return "ON"
        return f"ON ({cnt})"

    def _refresh_all_fix_flags(self):
        for iid, info in self.items.items():
            if not info["is_raw"]:
                info["fix"] = "—"
                info["fix_cnt"] = 0
                self._refresh_row(iid)
                continue
            if info["ftype"] in ("JPG", "MP4") and not info["serial"]:
                continue
            cnt = get_defect_count(info["serial"])
            info["fix_cnt"] = cnt
            info["fix"] = self._fix_flag_text(info["serial"])
            self._refresh_row(iid)

    def _update_count(self):
        raw_total = sum(1 for info in self.items.values() if info["is_raw"])
        non_raw_cnt = len(self.items) - raw_total
        sel_raw = sum(1 for iid in self.tree.selection() if iid in self.items and self.items[iid]["is_raw"])
        extra = f" ({non_raw_cnt} non-raw)" if non_raw_cnt > 0 else ""
        self.lbl_count.configure(text=f"Selected: {sel_raw} / {raw_total}{extra}")

    def _on_tree_double_click(self, event):
        region = self.tree.identify_region(event.x, event.y)
        if region != "cell":
            return
        iid = self.tree.identify_row(event.y)
        if iid:
            self.tree.focus(iid)
            self._open_selected()

    # ------------------------------------------------------------------
    # Preview & spot marking
    # ------------------------------------------------------------------

    def _update_profile_ui(self):
        serial = self.preview_serial
        cnt = get_defect_count(serial)
        if cnt > 0:
            spot_word = "spot" if cnt == 1 else "spots"
            self.lbl_profile_info.configure(
                text=f"Lens Fix: ACTIVE ({cnt} {spot_word}, {serial}) — will be applied",
                foreground="#1a7f37",
            )
            self.btn_save_spot.configure(text="Add Fix")
            if not self.worker_busy:
                self.btn_delete_spot.configure(state=tk.NORMAL)
        else:
            txt = f"Lens Fix: OFF ({serial})" if serial else "Lens Fix: OFF"
            self.lbl_profile_info.configure(text=txt, foreground="#666666")
            self.btn_save_spot.configure(text="Save Fix")
            self.btn_delete_spot.configure(state=tk.DISABLED)

    def _set_ai_map(self, data):
        self.ai_map_data = data
        if not data or not data.get("samples"):
            self.ai_map_frame.pack_forget()
            return
        if not self.ai_map_frame.winfo_ismapped():
            self.ai_map_frame.pack(fill=tk.X)
        active = int(data.get("active", 0))
        total = max(int(data.get("total", len(data["samples"]))), 1)
        avg_s = float(data.get("avg_sigma", 0.0))
        pct = (100.0 * active) / total
        is_live = bool(data.get("live", False))
        prefix = "AI Denoise (live)" if is_live else "AI Denoise map"
        if active > 0:
            self.lbl_ai_map.configure(
                text=f"{prefix}: {active}/{total} frames ({pct:.0f}%, avg σ={avg_s:.1f}) — gray=bright/skip, blue=AI active",
                foreground="#0b6699",
            )
        else:
            self.lbl_ai_map.configure(
                text=f"{prefix}: 0/{total} frames (0% — bright/clean, skipped) — gray=skip, blue=AI active",
                foreground="#666666",
            )
        self._draw_ai_map()

    def _draw_ai_map(self, _event=None):
        self.ai_map_canvas.delete("all")
        data = self.ai_map_data
        if not data or not data.get("samples"):
            return
        samples = data["samples"]
        expected = max(int(data.get("expected_total") or len(samples)), len(samples), 1)
        cw = self.ai_map_canvas.winfo_width()
        ch = self.ai_map_canvas.winfo_height()
        if cw < 10:
            cw = 480
        if ch < 6:
            ch = 14
        n_bins = max(1, min(cw, 240))
        self.ai_map_canvas.create_rectangle(0, 0, cw, ch, fill="#262626", outline="")
        for b in range(n_bins):
            i0 = int((b * expected) / n_bins)
            i1 = max(i0 + 1, int(((b + 1) * expected) / n_bins))
            if i0 >= len(samples):
                break
            seg = samples[i0:min(i1, len(samples))]
            if not seg:
                continue
            max_a = max(a for _, a in seg)
            if max_a <= 0.01:
                color = "#666666"
            else:
                avg_int = sum(min(1.0, (s / 9.5) * a) for s, a in seg) / len(seg)
                t = max(0.0, min(1.0, avg_int))
                # Blend cyan (#4cc9f0) -> deep blue (#0066aa)
                r = int(round(76 + (0 - 76) * t))
                g = int(round(201 + (102 - 201) * t))
                bl = int(round(240 + (170 - 240) * t))
                color = f"#{r:02x}{g:02x}{bl:02x}"
            x0 = int((b * cw) / n_bins)
            x1 = max(x0 + 1, int(((b + 1) * cw) / n_bins))
            self.ai_map_canvas.create_rectangle(x0, 0, x1, ch, fill=color, outline="")

    def _open_selected(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("No Selection", "Select a file in the list first.")
            return
        focus_iid = self.tree.focus()
        target_iid = focus_iid if focus_iid in sel else sel[0]
        info = self.items.get(target_iid)
        if not info:
            return
        if info.get("mode") == "VOB":
            self.load_vob_preview(info["vob_paths"], ftype=info["ftype"], display_name=info["name"])
            return
        self.load_preview(info["path"], ftype=info["ftype"], serial=info["serial"])

    def load_vob_preview(self, vob_paths, ftype="VOB", display_name=""):
        self.spot_mode = False
        self.picked_seed = None
        self.saved_fix_points = []
        self._clear_markers()
        self.canvas.configure(cursor="")
        self.btn_save_spot.configure(state=tk.DISABLED)
        self.btn_delete_spot.configure(state=tk.DISABLED)
        self.btn_spot_mode.configure(state=tk.DISABLED, text="Mark Lens Damage")
        self.lbl_spot_info.configure(text="")
        self.lbl_preview_info.configure(text=f"Loading: {display_name or os.path.basename(vob_paths[0])}...")

        def _worker():
            try:
                rgb_np, disp_w, disp_h = decode_vob_preview_rgb(vob_paths, max_w=1600, max_h=1200)
                self.ui_queue.put(("preview_ok", (vob_paths[0], rgb_np, disp_w, disp_h, ftype, "", False, True, [], None)))
            except Exception as e:
                self.ui_queue.put(("preview_err", (vob_paths[0], str(e))))

        threading.Thread(target=_worker, daemon=True).start()

    def load_preview(self, path, ftype="", serial=""):
        self.spot_mode = False
        self.picked_seed = None
        self.saved_fix_points = []
        self._clear_markers()
        self.canvas.configure(cursor="")
        self.btn_save_spot.configure(state=tk.DISABLED)
        self.btn_delete_spot.configure(state=tk.DISABLED)
        self.btn_spot_mode.configure(state=tk.DISABLED, text="Mark Lens Damage")
        self.lbl_spot_info.configure(text="")
        self.lbl_preview_info.configure(text=f"Loading: {os.path.basename(path)}...")

        is_video = os.path.splitext(path)[1].lower() in (".mp4", ".mov")

        def _worker():
            try:
                ser = serial
                ft = ftype
                is_360 = False
                is_raw_dual = False
                jp2_path = None
                meta = None
                if not is_video:
                    meta = read_jpg_metadata(path)
                    is_raw_dual = detect_jpg_is_raw_dual(meta)
                    jp2_path = find_vuze_jp2_sibling(path) if is_raw_dual else None
                    rgb_np, orig_w, orig_h = _decode_preview_rgb(
                        path, max_w=2400, max_h=1200, is_video=False, jp2_path=jp2_path
                    )
                    is_360 = detect_jpg_is_360(meta, meta.get("ImageWidth") or orig_w)
                    if ft not in ("Rendered JPG", "Other JPG"):
                        if is_raw_dual:
                            if jp2_path:
                                ft = "2D 360 RAW JPG" if is_360 else "3D 180 RAW JPG"
                            else:
                                ft = "RAW JPG (no JP2)"
                        else:
                            ft = "2D 360 JPG" if is_360 else "3D 180 JPG"
                    if not ser:
                        ser = str(meta.get("Slno") or meta.get("SerialNumber") or "").strip()
                else:
                    rgb_np, orig_w, orig_h = _decode_preview_rgb(path, max_w=2400, max_h=1200, is_video=True)
                    if not ser or ft in ("", "MP4"):
                        ft, ser = _read_mp4_type_serial(path)
                    is_360 = (ft == "2D 360 MP4")
                ai_map = read_mp4_ai_denoise_map(path) if is_video else None
                fix_pts = compute_saved_fix_preview_points(
                    path, ser, orig_w, orig_h, is_video=is_video, is_360=is_360, jpg_meta=meta,
                    is_raw_dual=bool(is_raw_dual and jp2_path),
                )
                self.ui_queue.put(("preview_ok", (path, rgb_np, orig_w, orig_h, ft, ser, is_360, is_video, fix_pts, ai_map)))
            except Exception as e:
                self.ui_queue.put(("preview_err", (path, str(e))))

        threading.Thread(target=_worker, daemon=True).start()

    def _display_preview(self, data):
        path, rgb_np, orig_w, orig_h, ft, ser, is_360, is_video, fix_pts, ai_map = data
        self.preview_path = path
        self.preview_ftype = ft
        self.preview_serial = ser
        self.preview_is_360 = is_360
        self.preview_is_video = is_video
        self.saved_fix_points = list(fix_pts)
        self.base_rgb = rgb_np
        self.orig_size = (orig_w, orig_h)
        self.zoom = 1.0
        bh, bw = rgb_np.shape[:2]
        self.view_cx = bw * 0.5
        self.view_cy = bh * 0.5
        self._drag_last = None
        self.picked_seed = None
        self.spot_mode = False
        self._clear_markers()

        self._render_canvas()
        self._update_profile_ui()
        self._set_ai_map(ai_map)

        if not is_video and ft in ("3D 180 RAW JPG", "2D 360 RAW JPG"):
            self.btn_spot_mode.configure(state=tk.DISABLED, text="Mark Lens Damage")
            self.lbl_spot_info.configure(text="RAW JPG+JP2 pair preview (calibrate Lens Damage Fix on a stitched 3D 180° JPG).")
        elif not is_video and not is_360 and ft == "3D 180 JPG":
            self.btn_spot_mode.configure(state=tk.NORMAL, text="Mark Lens Damage")
            self.lbl_spot_info.configure(text="Click 'Mark Lens Damage' to mark the damage center (keep spots minimal — compute intensive).")
        elif not is_video and ft == "2D 360 JPG":
            self.btn_spot_mode.configure(state=tk.NORMAL, text="Mark Lens Damage")
            self.lbl_spot_info.configure(text="360° JPG: calibrate Lens Damage Fix on a 3D 180° JPG.")
        elif not is_video:
            self.btn_spot_mode.configure(state=tk.DISABLED, text="Mark Lens Damage")
            self.lbl_spot_info.configure(text=f"{ft}: view-only preview (not a raw Vuze XR JPG).")
        elif self.mode_var.get() == "VOB":
            self.btn_spot_mode.configure(state=tk.DISABLED, text="Mark Lens Damage")
            self.lbl_spot_info.configure(text="VOB mode preview (Lens Damage Fix is for Vuze XR only).")
        else:
            self.btn_spot_mode.configure(state=tk.DISABLED, text="Mark Lens Damage")
            self.lbl_spot_info.configure(text="Video preview (calibrate Lens Damage Fix on a 3D 180° JPG).")

    def _canvas_wh(self):
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 32:
            cw = 640
        if ch < 32:
            ch = 360
        return cw, ch

    def _view_scale(self, cw, ch):
        bh, bw = self.base_rgb.shape[:2]
        return min(cw / max(bw, 1), ch / max(bh, 1)) * self.zoom

    def _clamp_view(self, cw, ch, s):
        bh, bw = self.base_rgb.shape[:2]
        if bw * s <= cw:
            self.view_cx = bw * 0.5
        else:
            half_w = cw / (2.0 * s)
            self.view_cx = max(half_w, min(bw - half_w, self.view_cx))
        if bh * s <= ch:
            self.view_cy = bh * 0.5
        else:
            half_h = ch / (2.0 * s)
            self.view_cy = max(half_h, min(bh - half_h, self.view_cy))

    def _canvas_to_base(self, cx, cy):
        cw, ch = self._canvas_wh()
        s = self._view_scale(cw, ch)
        bx = self.view_cx + (cx - cw * 0.5) / s
        by = self.view_cy + (cy - ch * 0.5) / s
        return bx, by

    def _base_to_canvas(self, bx, by):
        cw, ch = self._canvas_wh()
        s = self._view_scale(cw, ch)
        cx = cw * 0.5 + (bx - self.view_cx) * s
        cy = ch * 0.5 + (by - self.view_cy) * s
        return cx, cy

    def _render_canvas(self):
        if self.base_rgb is None or self.orig_size is None:
            return
        bh, bw = self.base_rgb.shape[:2]
        cw, ch = self._canvas_wh()
        s = self._view_scale(cw, ch)
        self._clamp_view(cw, ch, s)

        # Visible rectangle in canvas coordinates
        img_x0 = cw * 0.5 - self.view_cx * s
        img_y0 = ch * 0.5 - self.view_cy * s
        img_x1 = img_x0 + bw * s
        img_y1 = img_y0 + bh * s

        vx0 = max(0, int(np.floor(img_x0)))
        vy0 = max(0, int(np.floor(img_y0)))
        vx1 = min(cw, int(np.ceil(img_x1)))
        vy1 = min(ch, int(np.ceil(img_y1)))
        out_w = vx1 - vx0
        out_h = vy1 - vy0
        if out_w <= 0 or out_h <= 0:
            return

        xs = np.clip(np.floor(self.view_cx + (np.arange(vx0, vx1, dtype=np.float32) + 0.5 - cw * 0.5) / s).astype(np.int32), 0, bw - 1)
        ys = np.clip(np.floor(self.view_cy + (np.arange(vy0, vy1, dtype=np.float32) + 0.5 - ch * 0.5) / s).astype(np.int32), 0, bh - 1)
        patch = self.base_rgb[ys[:, None], xs[None, :]]
        ppm = f"P6\n{out_w} {out_h}\n255\n".encode("ascii") + patch.tobytes()

        self.preview_photo = tk.PhotoImage(data=ppm)
        self.canvas.delete("all")
        self.marker_ids.clear()
        self.canvas.create_image(vx0, vy0, image=self.preview_photo, anchor=tk.NW)
        self._redraw_marker()

        orig_w, orig_h = self.orig_size
        zoom_txt = f"  |  {self.zoom:.2f}×" if self.zoom > 1.01 else ""
        self.lbl_preview_info.configure(text=f"{os.path.basename(self.preview_path)}  |  {self.preview_ftype}  |  {orig_w}×{orig_h}{zoom_txt}")

    def _draw_crosshair(self, px, py, color, radius=14, label=None):
        bh, bw = self.base_rgb.shape[:2]
        orig_w, orig_h = self.orig_size
        bx = (px + 0.5) * bw / orig_w
        by = (py + 0.5) * bh / orig_h
        cx, cy = self._base_to_canvas(bx, by)
        self.marker_ids.append(self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius, outline=color, width=2))
        self.marker_ids.append(self.canvas.create_line(cx - radius - 6, cy, cx + radius + 6, cy, fill=color, width=2))
        self.marker_ids.append(self.canvas.create_line(cx, cy - radius - 6, cx, cy + radius + 6, fill=color, width=2))
        if label:
            self.marker_ids.append(
                self.canvas.create_text(
                    cx + radius + 2, cy - radius - 2,
                    text=label, fill=color, anchor=tk.SW, font=("Segoe UI", 8, "bold"),
                )
            )

    def _redraw_marker(self):
        self._clear_markers()
        if self.base_rgb is None or self.orig_size is None:
            return
        if self.show_fix_var.get() and self.saved_fix_points:
            for idx, (px, py, _did) in enumerate(self.saved_fix_points, start=1):
                self._draw_crosshair(px, py, "#ff3b30", radius=14, label=f"#{idx}")
        if self.picked_seed is not None:
            sx, sy = self.picked_seed
            self._draw_crosshair(sx, sy, "#ffd60a", radius=16, label="NEW")

    def _on_canvas_configure(self, _event):
        if self.base_rgb is None:
            return
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(60, self._deferred_resize)

    def _deferred_resize(self):
        self._resize_after_id = None
        self._render_canvas()

    def _on_canvas_wheel(self, event):
        if self.base_rgb is None:
            return
        factor = 1.25 if event.delta > 0 else (1.0 / 1.25)
        self._on_canvas_wheel_step(event, factor)

    def _on_canvas_wheel_step(self, event, factor):
        if self.base_rgb is None:
            return
        bh, bw = self.base_rgb.shape[:2]
        cw, ch = self._canvas_wh()
        old_s = self._view_scale(cw, ch)
        anchor_bx = self.view_cx + (event.x - cw * 0.5) / old_s
        anchor_by = self.view_cy + (event.y - ch * 0.5) / old_s

        new_zoom = max(1.0, min(10.0, self.zoom * factor))
        if abs(new_zoom - self.zoom) < 1e-4:
            return
        self.zoom = new_zoom
        new_s = self._view_scale(cw, ch)
        if self.zoom <= 1.001:
            self.zoom = 1.0
            self.view_cx = bw * 0.5
            self.view_cy = bh * 0.5
        else:
            self.view_cx = anchor_bx - (event.x - cw * 0.5) / new_s
            self.view_cy = anchor_by - (event.y - ch * 0.5) / new_s
        self._render_canvas()

    def _on_canvas_pan_start(self, event):
        if self.base_rgb is None or self.zoom <= 1.001:
            return
        self._drag_last = (event.x, event.y)

    def _on_canvas_lpress(self, event):
        if self.spot_mode and not self.worker_busy:
            self._place_damage_center(event.x, event.y)
            return
        if self.base_rgb is not None and self.zoom > 1.001:
            self._drag_last = (event.x, event.y)

    def _on_canvas_drag(self, event):
        if self._drag_last is None or self.base_rgb is None:
            return
        lx, ly = self._drag_last
        dx, dy = event.x - lx, event.y - ly
        self._drag_last = (event.x, event.y)
        cw, ch = self._canvas_wh()
        s = self._view_scale(cw, ch)
        self.view_cx -= dx / s
        self.view_cy -= dy / s
        self._render_canvas()

    def _on_canvas_release(self, _event):
        self._drag_last = None

    def _clear_markers(self):
        for mid in self.marker_ids:
            self.canvas.delete(mid)
        self.marker_ids.clear()

    def _toggle_spot_mode(self):
        if self.worker_busy or not self.preview_path:
            return
        if self.preview_is_video:
            messagebox.showinfo("Lens Damage Fix", "Mark the damage center on a 3D 180° SBS JPG photo.")
            return
        if self.preview_is_360:
            messagebox.showinfo(
                "Lens Damage Fix",
                "Calibration requires a 3D 180° SBS JPG photo (2D 360° has no second overlapping eye).\n"
                "Once saved, the sensor mask automatically applies to 360° photos and videos too.",
            )
            return
        self.spot_mode = not self.spot_mode
        if self.spot_mode:
            self.canvas.configure(cursor="crosshair")
            self.btn_spot_mode.configure(text="Mark Lens Damage: ON")
            self.lbl_spot_info.configure(text="Click the exact center of the lens damage (scroll to zoom). Keep spots minimal — each spot adds compute time.")
        else:
            self.canvas.configure(cursor="")
            self.btn_spot_mode.configure(text="Mark Lens Damage")
            if self.picked_seed is None:
                self.lbl_spot_info.configure(text="Mark Lens Damage off.")

    def _place_damage_center(self, cx, cy):
        if self.base_rgb is None or self.orig_size is None:
            return
        bh, bw = self.base_rgb.shape[:2]
        orig_w, orig_h = self.orig_size
        bx, by = self._canvas_to_base(cx, cy)
        if not (0.0 <= bx < bw and 0.0 <= by < bh):
            return
        seed_x = int(round(bx * orig_w / bw))
        seed_y = int(round(by * orig_h / bh))
        seed_x = max(0, min(orig_w - 1, seed_x))
        seed_y = max(0, min(orig_h - 1, seed_y))
        self.picked_seed = (seed_x, seed_y)
        self._redraw_marker()

        eye_txt = "RIGHT" if seed_x >= (orig_w // 2) else "LEFT"
        save_label = self.btn_save_spot.cget("text")
        self.lbl_spot_info.configure(text=f"New damage center: {eye_txt} eye ({seed_x}, {seed_y}) — click {save_label}")
        self.btn_save_spot.configure(state=tk.NORMAL)

    def _save_spot(self):
        if self.worker_busy or not self.preview_path or self.picked_seed is None or self.orig_size is None:
            return
        _, orig_h = self.orig_size
        jpg_path = self.preview_path
        seed_xy = self.picked_seed

        self._set_busy(True)
        self.lbl_overall.configure(text="Calibrating lens damage fix...")
        self.lbl_current.configure(text=os.path.basename(jpg_path))
        self.prog_current.configure(mode="indeterminate")
        self.prog_current.start(15)

        def _worker():
            old_stdout = sys.stdout
            sys.stdout = _QueueLogStream(self.ui_queue, old_stdout)
            try:
                res = calibrate_defect_profile(
                    [jpg_path],
                    seed_xy=seed_xy,
                    ref_eye_size=orig_h,
                    out_dir=DEFAULT_MASKS_DIR,
                    append=True,
                )
                self.ui_queue.put(("cal_ok", res))
            except Exception as e:
                self.ui_queue.put(("cal_err", str(e)))
            finally:
                sys.stdout.flush()
                sys.stdout = old_stdout
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    # ------------------------------------------------------------------
    # Conversion queue
    # ------------------------------------------------------------------

    def _finish_delete_refresh(self, ser, deleted, info_msg):
        self.picked_seed = None
        self.btn_save_spot.configure(state=tk.DISABLED)
        if self.preview_path and self.orig_size is not None:
            ow, oh = self.orig_size
            jmeta = None if self.preview_is_video else read_jpg_metadata(self.preview_path)
            self.saved_fix_points = compute_saved_fix_preview_points(
                self.preview_path, ser, ow, oh,
                is_video=self.preview_is_video, is_360=self.preview_is_360, jpg_meta=jmeta,
            )
        else:
            self.saved_fix_points = []
        self._update_profile_ui()
        self._redraw_marker()
        self._refresh_all_fix_flags()
        self.lbl_spot_info.configure(text=info_msg)
        self._append_log(f"Deleted Lens Fix ({ser}): {', '.join(deleted)}")

    def _delete_spot(self):
        if self.worker_busy or not self.preview_serial:
            return
        ser = self.preview_serial
        defects = list_defects(ser, masks_dir=DEFAULT_MASKS_DIR)
        if not defects:
            return

        if len(defects) == 1:
            if not messagebox.askyesno(
                "Delete Lens Fix",
                f"Delete saved lens damage fix for camera {ser}?\n\n"
                f"After deleting, lens fix will be OFF for all photos and videos from this camera.",
            ):
                return
            deleted = delete_defect_by_id(ser, defect_id=None, masks_dir=DEFAULT_MASKS_DIR)
            self._finish_delete_refresh(ser, deleted, "Saved lens fix deleted.")
            return

        dlg = tk.Toplevel(self.root)
        dlg.title("Delete Lens Fix")
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(False, False)

        frm = ttk.Frame(dlg, padding=12)
        frm.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            frm,
            text=f"Saved lens damage spots for camera {ser} ({len(defects)} total):\nSelect one spot to remove, or delete all.",
        ).pack(anchor=tk.W, pady=(0, 8))

        lb = tk.Listbox(frm, width=52, height=min(10, max(4, len(defects))), activestyle="dotbox")
        lb.pack(fill=tk.X, pady=(0, 10))
        for idx, d in enumerate(defects, start=1):
            did = d.get("id", "?")
            cam_k = d.get("cam_key", "?")
            eye = d.get("eye", "?")
            lb.insert(tk.END, f"#{idx}  {did} — {cam_k} ({eye} eye)")
        lb.selection_set(0)

        btns = ttk.Frame(frm)
        btns.pack(fill=tk.X)

        def _do_delete_selected():
            sel = lb.curselection()
            if not sel:
                return
            target_id = defects[sel[0]].get("id")
            dlg.destroy()
            deleted = delete_defect_by_id(ser, defect_id=target_id, masks_dir=DEFAULT_MASKS_DIR)
            rem = get_defect_count(ser, masks_dir=DEFAULT_MASKS_DIR)
            self._finish_delete_refresh(ser, deleted, f"Deleted {target_id} ({rem} active).")

        def _do_delete_all():
            if not messagebox.askyesno(
                "Delete All Fixes",
                f"Delete ALL {len(defects)} lens damage spots for camera {ser}?",
                parent=dlg,
            ):
                return
            dlg.destroy()
            deleted = delete_defect_by_id(ser, defect_id=None, masks_dir=DEFAULT_MASKS_DIR)
            self._finish_delete_refresh(ser, deleted, "All saved lens fixes deleted.")

        ttk.Button(btns, text="Delete Selected", command=_do_delete_selected).pack(side=tk.LEFT)
        ttk.Button(btns, text="Delete All", command=_do_delete_all).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(btns, text="Cancel", command=dlg.destroy).pack(side=tk.RIGHT)

        dlg.update_idletasks()
        rx = self.root.winfo_rootx() + (self.root.winfo_width() - dlg.winfo_width()) // 2
        ry = self.root.winfo_rooty() + (self.root.winfo_height() - dlg.winfo_height()) // 2
        dlg.geometry(f"+{max(0, rx)}+{max(0, ry)}")
        self.root.wait_window(dlg)

    def _on_toggle_interp(self):
        if self.worker_busy or self.rife_downloading:
            self.interp_var.set(not self.interp_var.get())
            return
        if not self.interp_var.get():
            return
        if is_rife_model_installed():
            self.chk_interp.configure(text="2x FPS")
            return
        ok = messagebox.askyesno(
            "Enable 2x FPS (RIFE v4.25 AI)",
            "Enabling 2x FPS will double video frame rate (e.g. 30 → 60 fps)\n"
            "using RIFE v4.25 AI frame interpolation (MIT license).\n\n"
            "Videos converted with this option include '_60fps' in the filename.\n\n"
            "A one-time download of the model weights (~24 MB) into the local\n"
            "'models\\' folder is required.\n\n"
            "Download the RIFE v4.25 model and enable 2x FPS now?",
        )
        if not ok:
            self.interp_var.set(False)
            return

        self.rife_downloading = True
        self._set_busy(True)
        self.btn_stop.configure(state=tk.DISABLED)
        self.prog_current.configure(mode="determinate", value=0)
        self.lbl_overall.configure(text="Downloading RIFE v4.25")
        self.lbl_current.configure(text="Connecting...")
        self._append_log("Downloading RIFE v4.25 AI model (~24 MB)...")
        threading.Thread(target=self._download_rife_worker, daemon=True).start()

    def _download_rife_worker(self):
        try:
            def _prog(done, total):
                self.ui_queue.put(("rife_dl_progress", (done, total)))

            path = ensure_rife_model(progress_cb=_prog)
            self.ui_queue.put(("rife_dl_done", (True, path)))
        except Exception as exc:
            self.ui_queue.put(("rife_dl_done", (False, str(exc))))

    def _on_toggle_ai_denoise(self):
        if self.worker_busy or self.rife_downloading or self.fastdvd_downloading or self.span_downloading:
            self.ai_denoise_var.set(not self.ai_denoise_var.get())
            return
        if not self.ai_denoise_var.get():
            return
        if self.mode_var.get() != "VOB":
            vram_ok, _vram_gb, vram_msg = check_fastdvdnet_vram()
            if not vram_ok:
                self.ai_denoise_var.set(False)
                messagebox.showwarning("Insufficient GPU VRAM", vram_msg)
                return
        if is_fastdvdnet_model_installed():
            self.chk_ai_denoise.configure(text="AI Denoise")
            return
        ok = messagebox.askyesno(
            "Enable AI Denoise (FastDVDnet)",
            "AI Denoise uses FastDVDnet (MIT license) for both MP4 videos\n"
            "(5-frame temporal) and JPG photos (spatial, safe sigma cap) —\n"
            "automatically activating only on dark/noisy scenes\n"
            "(lamp-proof: uses ISO + P25 luminance + dark-region FlatNoise).\n\n"
            "Requires >= 10 GB GPU VRAM (no tiling). No filename suffix is added.\n\n"
            "A one-time download of the model weights (~9.5 MB) into the local\n"
            "'models\\' folder is required.\n\n"
            "Download the FastDVDnet model and enable AI Denoise now?",
        )
        if not ok:
            self.ai_denoise_var.set(False)
            return

        self.fastdvd_downloading = True
        self._set_busy(True)
        self.btn_stop.configure(state=tk.DISABLED)
        self.prog_current.configure(mode="determinate", value=0)
        self.lbl_overall.configure(text="Downloading FastDVDnet")
        self.lbl_current.configure(text="Connecting...")
        self._append_log("Downloading FastDVDnet AI denoise model (~9.5 MB)...")
        threading.Thread(target=self._download_fastdvd_worker, daemon=True).start()

    def _download_fastdvd_worker(self):
        try:
            def _prog(done, total):
                self.ui_queue.put(("fastdvd_dl_progress", (done, total)))

            path = ensure_fastdvdnet_model(progress_cb=_prog)
            self.ui_queue.put(("fastdvd_dl_done", (True, path)))
        except Exception as exc:
            self.ui_queue.put(("fastdvd_dl_done", (False, str(exc))))

    def _on_toggle_upscale(self):
        if self.worker_busy or self.rife_downloading or self.fastdvd_downloading or self.span_downloading:
            self.upscale_var.set(not self.upscale_var.get())
            return
        self.upscale_user_override = True
        if not self.upscale_var.get():
            return
        if is_span_model_installed():
            self.chk_upscale.configure(text="2x Upscale")
            return
        ok = messagebox.askyesno(
            "Enable 2x Upscale (SPAN AI)",
            "2x Upscale uses 2xNomosUni_span_multijpg_ldl (SPAN architecture,\n"
            "Apache-2.0 / CC BY 4.0 license) — fast, natural DoF-preserving\n"
            "2x upscaling ideal for SD DVD/VHS footage (e.g. 720x576 -> 1440x1080).\n\n"
            "A one-time download of the model weights (~8.5 MB) into the local\n"
            "'models\\' folder is required.\n\n"
            "Download the SPAN 2x model and enable 2x Upscale now?",
        )
        if not ok:
            self.upscale_var.set(False)
            return
        self.span_downloading = True
        self._set_busy(True)
        self.btn_stop.configure(state=tk.DISABLED)
        self.prog_current.configure(mode="determinate", value=0)
        self.lbl_overall.configure(text="Downloading SPAN 2x")
        self.lbl_current.configure(text="Connecting...")
        self._append_log("Downloading SPAN 2x upscaler model (~8.5 MB)...")
        threading.Thread(target=self._download_span_worker, daemon=True).start()

    def _download_span_worker(self):
        try:
            def _prog(done, total):
                self.ui_queue.put(("span_dl_progress", (done, total)))

            path = ensure_span_model(progress_cb=_prog)
            self.ui_queue.put(("span_dl_done", (True, path)))
        except Exception as exc:
            self.ui_queue.put(("span_dl_done", (False, str(exc))))

    def _set_busy(self, busy):
        self.worker_busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.btn_convert.configure(state=state)
        self.btn_open_item.configure(state=state)
        self.chk_interp.configure(state=state)
        self.chk_ai_denoise.configure(state=state)
        self.cmb_mode.configure(state=(tk.DISABLED if busy else "readonly"))
        self.chk_upscale.configure(state=(state if self.mode_var.get() == "VOB" else tk.DISABLED))
        self.btn_stop.configure(state=tk.NORMAL if busy else tk.DISABLED)
        if busy:
            self.btn_spot_mode.configure(state=tk.DISABLED)
            self.btn_save_spot.configure(state=tk.DISABLED)
            self.btn_delete_spot.configure(state=tk.DISABLED)
        else:
            if self.preview_path and not self.preview_is_video:
                self.btn_spot_mode.configure(state=tk.NORMAL)
            if self.picked_seed is not None and not self.preview_is_video and not self.preview_is_360:
                self.btn_save_spot.configure(state=tk.NORMAL)
            self._update_profile_ui()

    def _stop_convert(self):
        if self.worker_busy:
            self.cancel_event.set()
            self._append_log("Stop requested...")
            self.btn_stop.configure(state=tk.DISABLED)

    def _start_convert(self):
        if self.worker_busy:
            return
        selected_all = [(iid, self.items[iid]) for iid in self.tree.selection() if iid in self.items]
        if not selected_all:
            messagebox.showinfo("No Files Selected", "Select one or more raw Vuze XR files in the list (Shift / Ctrl) to run CONVERT.")
            return
        selected = [(iid, info) for iid, info in selected_all if info["is_raw"]]
        if not selected:
            messagebox.showinfo(
                "No Raw Vuze XR Files Selected",
                "Grayed-out rows are already rendered or non-Vuze files and cannot be converted.\n"
                "You can still inspect them with OPEN.",
            )
            return

        out_dir = self.save_dir or (os.path.join(self.open_dir, "SAVE") if self.open_dir else None)
        if not out_dir:
            messagebox.showerror("Error", "No output folder selected.")
            return
        try:
            os.makedirs(out_dir, exist_ok=True)
        except OSError as exc:
            messagebox.showerror("Error", f"Could not create output folder:\n{out_dir}\n\n{exc}")
            return

        mode = self.mode_var.get()
        use_interp = bool(self.interp_var.get())
        use_ai_denoise = bool(self.ai_denoise_var.get())
        use_upscale = bool(self.upscale_var.get()) if mode == "VOB" else False

        if mode == "VOB" and use_upscale and not is_span_model_installed():
            ok = messagebox.askyesno(
                "Download SPAN 2x Upscaler?",
                "2x Upscale is enabled automatically for SD (< 600 px) VOB files.\n"
                "Model: 2xNomosUni_span_multijpg_ldl (SPAN, Apache-2.0 / CC BY 4.0, ~8.5 MB).\n\n"
                "Download the model now and upscale?\n"
                "(Choose 'No' to continue with standard GPU bicubic scaling.)",
            )
            if not ok:
                use_upscale = False

        self.cancel_event.clear()
        self._set_busy(True)
        self.prog_overall.configure(value=0)
        self.prog_current.configure(mode="determinate", value=0)
        extras = []
        if use_ai_denoise:
            extras.append("AI Denoise (FastDVDnet)")
        if use_interp:
            extras.append("2x FPS (RIFE v4.25)")
        if use_upscale:
            extras.append("2x Upscale (SPAN)")
        extra_note = (", " + ", ".join(extras)) if extras else ""
        self._append_log(f"--- Starting conversion [{mode}] ({len(selected)} items -> {out_dir}{extra_note}) ---")

        threading.Thread(
            target=self._convert_worker,
            args=(selected, out_dir, use_interp, use_ai_denoise, use_upscale, mode),
            daemon=True,
        ).start()

    def _convert_worker(self, selected, out_dir, use_interp=False, use_ai_denoise=False, use_upscale=False, mode="VUZE"):
        from vuze_cuda_render import render_vuze, render_vuze_jpg, extract_vuze_atoms

        total = len(selected)
        done_ok = 0
        old_stdout = sys.stdout

        for pos, (iid, info) in enumerate(selected):
            if self.cancel_event.is_set():
                break
            inp = info["path"]
            stem = os.path.splitext(info["name"])[0]
            ext = info["ext"]
            self.ui_queue.put(("row_status", (iid, "Running")))
            self.ui_queue.put(("progress", (pos, total, 0.0, f"Overall: {pos + 1}/{total}", info["name"])))

            def _on_line(line, _pos=pos, _total=total, _name=info["name"], _ext=ext):
                m = RE_RENDER_FRAME.search(line)
                if m:
                    cur_f, tot_f = int(m.group(1)), max(int(m.group(2)), 1)
                    frac = min(max(cur_f / tot_f, 0.0), 1.0)
                    pct = 10.0 + 88.0 * frac if _ext in (".mp4", ".mov", ".vob") else 50.0
                    m_dn = RE_AI_DN_LIVE.search(line)
                    dn_txt = f" | AI-DN {m_dn.group(1)}" if m_dn else ""
                    self.ui_queue.put(("progress", (_pos, _total, pct, f"Overall: {_pos + 1}/{_total}", f"{_name} ({cur_f}/{tot_f}){dn_txt}")))
                elif RE_PASS1_DONE.search(line):
                    self.ui_queue.put(("progress", (_pos, _total, 10.0, f"Overall: {_pos + 1}/{_total}", f"{_name} (Pass 1 done)")))

            ai_stats = {"active": 0, "total": 0}

            def _ai_cb(samples, expected_total, active, tot, avg_s, is_final):
                ai_stats["active"] = active
                ai_stats["total"] = tot
                self.ui_queue.put(("ai_map", {
                    "samples": samples,
                    "expected_total": expected_total,
                    "active": active,
                    "total": tot,
                    "avg_sigma": avg_s,
                    "live": not is_final,
                }))

            sys.stdout = _QueueLogStream(self.ui_queue, old_stdout, on_line=_on_line)
            try:
                status_done = "Done"
                if mode == "VOB" or ext == ".vob":
                    vpaths = info["vob_paths"]
                    vinfo = info.get("vob_info") or probe_vob_group(vpaths)
                    eff_fps = vinfo["out_fps_base"] * (2.0 if (use_interp and vinfo["can_rife"]) else 1.0)
                    fps_lbl = f"{int(round(eff_fps))}p"
                    res_tag = "_1080p" if (use_upscale and 500 <= vinfo["height"] < 600) else ("_2x" if use_upscale else "")
                    out_stem = info.get("out_stem") or stem
                    out_path = os.path.join(out_dir, f"{out_stem}_{fps_lbl}{res_tag}_hevc.mp4")
                    if use_upscale and not is_span_model_installed():
                        ensure_span_model(cancel_event=self.cancel_event)
                    v_res = render_vob_group(
                        vpaths,
                        out_path,
                        upscale=use_upscale,
                        ai_denoise=use_ai_denoise,
                        interp=use_interp,
                        ai_denoise_cb=(_ai_cb if use_ai_denoise else None),
                        cancel_event=self.cancel_event,
                    )
                    tags = []
                    if v_res.get("used_upscale"):
                        tags.append("2x")
                    if v_res.get("ai_total", 0) > 0:
                        tags.append("AI")
                    if tags:
                        status_done = f"Done ({'+'.join(tags)})"
                elif ext in (".jpg", ".jpeg"):
                    meta = read_jpg_metadata(inp)
                    w, _ = probe_image_size(inp)
                    suffix = "_360.jpg" if detect_jpg_is_360(meta, w) else "_180_LR_SBS.jpg"
                    out_path = os.path.join(out_dir, stem + suffix)
                    if os.path.normcase(os.path.abspath(out_path)) == os.path.normcase(os.path.abspath(inp)):
                        out_path = os.path.join(out_dir, stem + "_out" + suffix)
                    self.ui_queue.put(("progress", (pos, total, 25.0, f"Overall: {pos + 1}/{total}", info["name"])))
                    jpg_res = render_vuze_jpg(inp, out_path, ai_denoise=use_ai_denoise)
                    if use_ai_denoise and isinstance(jpg_res, dict):
                        status_done = "Done (AI)" if jpg_res.get("ai_denoise_used") else "Done (AI 0%)"
                else:
                    try:
                        scfg = extract_vuze_atoms(inp).get("scfg", b"180").decode("ascii", errors="ignore").strip()
                    except Exception:
                        scfg = "180"
                    fps_tag = "_60fps" if use_interp else ""
                    suffix = f"_360{fps_tag}_hevc.mp4" if scfg == "360" else f"_180_SBS{fps_tag}_hevc.mp4"
                    out_path = os.path.join(out_dir, stem + suffix)
                    render_vuze(
                        inp, out_path,
                        interp=use_interp,
                        ai_denoise=use_ai_denoise,
                        ai_denoise_cb=(_ai_cb if use_ai_denoise else None),
                        cancel_event=self.cancel_event,
                    )
                    if use_ai_denoise and ai_stats["total"] > 0:
                        pct_ai = int(round((100.0 * ai_stats["active"]) / ai_stats["total"]))
                        status_done = f"Done (AI {pct_ai}%)"

                done_ok += 1
                self.ui_queue.put(("row_status", (iid, status_done)))
                self.ui_queue.put(("progress", (pos + 1, total, 100.0, f"Overall: {pos + 1}/{total}", f"{info['name']} done")))
            except InterruptedError:
                self.ui_queue.put(("row_status", (iid, "Stopped")))
                self.ui_queue.put(("log", f"Stopped: {info['name']}"))
                break
            except Exception as e:
                self.ui_queue.put(("row_status", (iid, "Error")))
                self.ui_queue.put(("log", f"ERROR ({info['name']}): {e}"))
            finally:
                sys.stdout.flush()
                sys.stdout = old_stdout
                gc.collect()
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        self.ui_queue.put(("convert_done", (done_ok, total, self.cancel_event.is_set())))

    # ------------------------------------------------------------------
    # Queue polling & lifecycle
    # ------------------------------------------------------------------

    def _append_log(self, msg):
        self.txt_log.configure(state=tk.NORMAL)
        self.txt_log.insert(tk.END, msg + "\n")
        self.txt_log.see(tk.END)
        self.txt_log.configure(state=tk.DISABLED)

    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "meta":
                    gen, iid, ftype, serial, fps_val, fps_str, is_raw = payload
                    if gen == self.scan_gen and iid in self.items:
                        info = self.items[iid]
                        info["ftype"] = ftype
                        info["serial"] = serial
                        info["fps_val"] = fps_val
                        info["fps_str"] = fps_str
                        info["is_raw"] = bool(is_raw)
                        if is_raw:
                            cnt = get_defect_count(serial)
                            info["fix_cnt"] = cnt
                            info["fix"] = self._fix_flag_text(serial)
                        else:
                            info["fix_cnt"] = 0
                            info["fix"] = "—"
                            if iid in self.tree.selection():
                                self.tree.selection_remove(iid)
                        self._refresh_row(iid)
                        self._update_count()
                elif kind == "vob_meta":
                    gen, iid, vinfo = payload
                    if gen == self.scan_gen and iid in self.items:
                        info = self.items[iid]
                        info["vob_info"] = vinfo
                        info["ftype"] = vinfo["ftype"]
                        info["fps_val"] = float(vinfo["out_fps_base"])
                        info["fps_str"] = vinfo["fps_str_ui"]
                        info["fix"] = "—"
                        info["is_raw"] = True
                        self._refresh_row(iid)
                        self._update_count()
                        if vinfo.get("default_upscale") and not self.upscale_user_override and self.mode_var.get() == "VOB":
                            self.upscale_var.set(True)
                elif kind == "preview_ok":
                    self._display_preview(payload)
                elif kind == "preview_err":
                    path, err = payload
                    self.lbl_preview_info.configure(text=f"Preview error: {os.path.basename(path)}")
                    self._append_log(f"Preview error ({os.path.basename(path)}): {err}")
                elif kind == "row_status":
                    iid, status = payload
                    if iid in self.items:
                        self.items[iid]["status"] = status
                        self._refresh_row(iid)
                elif kind == "ai_map":
                    self._set_ai_map(payload)
                elif kind == "progress":
                    done_cnt, total, cur_pct, overall_txt, cur_txt = payload
                    self.prog_current.configure(mode="determinate", value=cur_pct)
                    overall_pct = ((done_cnt + (0.0 if cur_pct >= 100.0 else cur_pct / 100.0)) / max(total, 1)) * 100.0
                    self.prog_overall.configure(value=min(100.0, overall_pct))
                    self.lbl_overall.configure(text=overall_txt)
                    self.lbl_current.configure(text=cur_txt)
                elif kind == "cal_ok":
                    self.prog_current.stop()
                    self.prog_current.configure(mode="determinate", value=100)
                    self.picked_seed = None
                    self.spot_mode = False
                    self.preview_serial = payload["serial"]
                    if self.preview_path and self.orig_size is not None:
                        ow, oh = self.orig_size
                        jmeta = None if self.preview_is_video else read_jpg_metadata(self.preview_path)
                        self.saved_fix_points = compute_saved_fix_preview_points(
                            self.preview_path, self.preview_serial, ow, oh,
                            is_video=self.preview_is_video, is_360=self.preview_is_360, jpg_meta=jmeta,
                        )
                    self._set_busy(False)
                    self.btn_save_spot.configure(state=tk.DISABLED)
                    self.lbl_overall.configure(text="Lens Damage Fix saved")
                    self._update_profile_ui()
                    self._refresh_all_fix_flags()
                    self._redraw_marker()
                    self.canvas.configure(cursor="")
                    self.btn_spot_mode.configure(text="Mark Lens Damage")
                    spot_id = payload.get("defect_id", "spot_0")
                    total_spots = payload.get("total_defects", 1)
                    self.lbl_spot_info.configure(text=f"Saved {spot_id} ({total_spots} active). Keep spots minimal.")
                    messagebox.showinfo(
                        "Lens Damage Fix Saved",
                        f"Calibration complete!\n\n"
                        f"Spot ID: {spot_id}\n"
                        f"Total active spots: {total_spots}\n"
                        f"Profile: {payload['json_path']}\n"
                        f"Mask: {payload['mask_path']}\n"
                        f"Damage center (sensor): {payload['center_uv']}",
                    )
                elif kind == "cal_err":
                    self.prog_current.stop()
                    self.prog_current.configure(mode="determinate", value=0)
                    self._set_busy(False)
                    self.lbl_overall.configure(text="Lens Damage Fix error")
                    self._append_log(f"Calibration error: {payload}")
                    messagebox.showerror("Calibration Error", str(payload))
                elif kind == "rife_dl_progress":
                    done, total = payload
                    if total > 0:
                        pct = min(100.0, (done / total) * 100.0)
                        txt = f"{done / 1048576.0:.1f} / {total / 1048576.0:.1f} MB ({pct:.0f}%)"
                    else:
                        pct = 0.0
                        txt = f"{done / 1048576.0:.1f} MB"
                    self.prog_current.configure(mode="determinate", value=pct)
                    self.lbl_current.configure(text=txt)
                elif kind == "rife_dl_done":
                    ok, info = payload
                    self.rife_downloading = False
                    self._set_busy(False)
                    self.prog_current.configure(mode="determinate", value=0)
                    if ok:
                        self.chk_interp.configure(text="2x FPS")
                        self.interp_var.set(True)
                        self.lbl_overall.configure(text="Overall: Ready")
                        self.lbl_current.configure(text="Current: —")
                        self._append_log(f"RIFE v4.25 model ready: {info}")
                    else:
                        self.interp_var.set(False)
                        self.chk_interp.configure(text="Enable 2x FPS")
                        self.lbl_overall.configure(text="Overall: Ready")
                        self.lbl_current.configure(text="Current: —")
                        self._append_log(f"RIFE v4.25 download failed: {info}")
                        messagebox.showerror("Download Failed", f"Could not download RIFE v4.25 model:\n\n{info}")
                elif kind == "fastdvd_dl_progress":
                    done, total = payload
                    if total > 0:
                        pct = min(100.0, (done / total) * 100.0)
                        txt = f"{done / 1048576.0:.1f} / {total / 1048576.0:.1f} MB ({pct:.0f}%)"
                    else:
                        pct = 0.0
                        txt = f"{done / 1048576.0:.1f} MB"
                    self.prog_current.configure(mode="determinate", value=pct)
                    self.lbl_current.configure(text=txt)
                elif kind == "fastdvd_dl_done":
                    ok, info = payload
                    self.fastdvd_downloading = False
                    self._set_busy(False)
                    self.prog_current.configure(mode="determinate", value=0)
                    if ok:
                        self.chk_ai_denoise.configure(text="AI Denoise")
                        self.ai_denoise_var.set(True)
                        self.lbl_overall.configure(text="Overall: Ready")
                        self.lbl_current.configure(text="Current: —")
                        self._append_log(f"FastDVDnet model ready: {info}")
                    else:
                        self.ai_denoise_var.set(False)
                        self.chk_ai_denoise.configure(text="Enable AI Denoise")
                        self.lbl_overall.configure(text="Overall: Ready")
                        self.lbl_current.configure(text="Current: —")
                        self._append_log(f"FastDVDnet download failed: {info}")
                        messagebox.showerror("Download Failed", f"Could not download FastDVDnet model:\n\n{info}")
                elif kind == "span_dl_progress":
                    done, total = payload
                    if total > 0:
                        pct = min(100.0, (done / total) * 100.0)
                        txt = f"{done / 1048576.0:.1f} / {total / 1048576.0:.1f} MB ({pct:.0f}%)"
                    else:
                        pct = 0.0
                        txt = f"{done / 1048576.0:.1f} MB"
                    self.prog_current.configure(mode="determinate", value=pct)
                    self.lbl_current.configure(text=txt)
                elif kind == "span_dl_done":
                    ok, info = payload
                    self.span_downloading = False
                    self._set_busy(False)
                    self.prog_current.configure(mode="determinate", value=0)
                    if ok:
                        self.chk_upscale.configure(text="2x Upscale")
                        self.upscale_var.set(True)
                        self.lbl_overall.configure(text="Overall: Ready")
                        self.lbl_current.configure(text="Current: —")
                        self._append_log(f"SPAN 2x model ready: {info}")
                    else:
                        self.upscale_var.set(False)
                        self.chk_upscale.configure(text="Enable 2x Upscale")
                        self.lbl_overall.configure(text="Overall: Ready")
                        self.lbl_current.configure(text="Current: —")
                        self._append_log(f"SPAN 2x download failed: {info}")
                        messagebox.showerror("Download Failed", f"Could not download SPAN 2x model:\n\n{info}")
                elif kind == "convert_done":
                    done_ok, total, cancelled = payload
                    self._set_busy(False)
                    if cancelled:
                        self.lbl_overall.configure(text=f"Overall: Stopped ({done_ok}/{total})")
                        self._append_log(f"--- Stopped ({done_ok}/{total} done) ---")
                    else:
                        self.prog_overall.configure(value=100)
                        self.lbl_overall.configure(text=f"Overall: Done ({done_ok}/{total})")
                        self._append_log(f"--- Done: {done_ok}/{total} files ---")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _show_info_dialog(self):
        if self._info_win is not None:
            try:
                if self._info_win.winfo_exists():
                    self._info_win.deiconify()
                    self._info_win.lift()
                    self._info_win.focus_force()
                    return
            except tk.TclError:
                self._info_win = None

        win = tk.Toplevel(self.root)
        self._info_win = win
        win.title("About & Licenses — Vuze XR CUDA Render")
        win.geometry("760x560")
        win.minsize(560, 400)
        win.transient(self.root)

        def _close(_evt=None):
            self._info_win = None
            try:
                win.destroy()
            except tk.TclError:
                pass

        win.protocol("WM_DELETE_WINDOW", _close)
        win.bind("<Escape>", _close)

        hdr = ttk.Frame(win, padding=(12, 10, 12, 6))
        hdr.pack(fill=tk.X)
        ttk.Label(hdr, text="Vuze XR CUDA Render", font=("Segoe UI", 12, "bold")).pack(anchor=tk.W)
        ttk.Label(
            hdr,
            text="GPU-accelerated processor, stabilizer & stereo lens-damage repair for Vuze XR 3D 180° SBS / 2D 360°",
            foreground="#444444",
        ).pack(anchor=tk.W, pady=(1, 2))
        ttk.Label(
            hdr,
            text="Created by Gabor Horvath (Prelimutens)  •  with Google Antigravity AI",
            foreground="#333333",
            font=("Segoe UI", 9, "bold"),
        ).pack(anchor=tk.W, pady=(2, 2))

        link_lbl = tk.Label(
            hdr, text=GITHUB_REPO_URL, fg="#0b57d0", cursor="hand2", font=("Segoe UI", 9, "underline"),
        )
        link_lbl.pack(anchor=tk.W)
        link_lbl.bind("<Button-1>", lambda _e: webbrowser.open(GITHUB_REPO_URL))

        py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        rife_st = "Installed" if is_rife_model_installed() else "Not downloaded"
        fd_st = "Installed" if is_fastdvdnet_model_installed() else "Not downloaded"
        sp_st = "Installed" if is_span_model_installed() else "Not downloaded"
        ttk.Label(
            hdr,
            text=f"Python {py_ver}  |  RIFE v4.25: {rife_st}  |  FastDVDnet: {fd_st}  |  SPAN 2x: {sp_st}",
            foreground="#555555",
            font=("Segoe UI", 8),
        ).pack(anchor=tk.W, pady=(4, 0))

        body = ttk.Frame(win, padding=(12, 4, 12, 6))
        body.pack(fill=tk.BOTH, expand=True)

        full_text = build_licenses_text()
        txt = tk.Text(
            body, wrap=tk.WORD, font=("Consolas", 9),
            bg="#fafafa", fg="#1f1f1f", relief=tk.SOLID, borderwidth=1,
            padx=8, pady=8,
        )
        sb = ttk.Scrollbar(body, orient=tk.VERTICAL, command=txt.yview)
        txt.configure(yscrollcommand=sb.set)
        txt.insert("1.0", full_text)
        txt.configure(state=tk.DISABLED)
        txt.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

        foot = ttk.Frame(win, padding=(12, 4, 12, 10))
        foot.pack(fill=tk.X)
        lbl_copied = ttk.Label(foot, text="", foreground="#1a7f37")
        lbl_copied.pack(side=tk.LEFT)

        def _copy_all():
            win.clipboard_clear()
            win.clipboard_append(full_text)
            lbl_copied.configure(text="Copied to clipboard")
            win.after(2000, lambda: lbl_copied.winfo_exists() and lbl_copied.configure(text=""))

        ttk.Button(foot, text="Close", width=10, command=_close).pack(side=tk.RIGHT)
        ttk.Button(foot, text="Open GitHub", width=13, command=lambda: webbrowser.open(GITHUB_REPO_URL)).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(foot, text="Copy All", width=10, command=_copy_all).pack(side=tk.RIGHT, padx=(0, 6))

    def _on_close(self):
        if self.worker_busy:
            if not messagebox.askyesno("Exit", "A task is running. Stop it and exit?"):
                return
            self.cancel_event.set()
        self.root.destroy()


def launch_ui(initial_dir=None):
    root = tk.Tk()
    VuzeApp(root, initial_dir=initial_dir)
    root.mainloop()
