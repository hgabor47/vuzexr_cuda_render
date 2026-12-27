import os
import re
import sys
import json
import queue
import threading
import subprocess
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
    calibrate_defect_profile,
    get_defect_count,
    list_defects,
    delete_defect_by_id,
    compute_saved_fix_preview_points,
)
from vuze_rife import is_rife_model_installed, ensure_rife_model

SUPPORTED_EXTS = (".mp4", ".mov", ".jpg", ".jpeg")
RE_RENDER_FRAME = re.compile(r"Renderelve:\s*(\d+)\s*/\s*(\d+)")
RE_PASS1_DONE = re.compile(r"Pass 1")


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


def _decode_preview_rgb(path, max_w=2400, max_h=1200, is_video=False):
    max_w = max(320, int(max_w))
    max_h = max(240, int(max_h))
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


def _read_mp4_type_serial(path):
    from vuze_cuda_render import extract_vuze_atoms
    try:
        atoms = extract_vuze_atoms(path)
    except Exception:
        return "MP4", ""
    scfg = atoms.get("scfg", b"").decode("ascii", errors="ignore").strip()
    serial = atoms.get("slno", b"").decode("ascii", errors="ignore").strip()
    if scfg == "360":
        return "2D 360 MP4", serial
    if scfg == "180":
        return "3D 180 MP4", serial
    return "MP4", serial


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
        self.marker_ids = []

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
        # Top toolbar
        top = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        top.pack(fill=tk.X)

        ttk.Button(top, text="OPEN DIR", width=11, command=self._choose_open_dir).pack(side=tk.LEFT)
        self.lbl_open_dir = ttk.Label(top, text="(not selected)", foreground="#444444", width=28, anchor=tk.W)
        self.lbl_open_dir.pack(side=tk.LEFT, padx=(6, 12))

        ttk.Button(top, text="SAVE DIR", width=11, command=self._choose_save_dir).pack(side=tk.LEFT)
        self.lbl_save_dir = ttk.Label(top, text="(save to OPEN DIR)", foreground="#444444", width=22, anchor=tk.W)
        self.lbl_save_dir.pack(side=tk.LEFT, padx=(6, 12))

        self.btn_stop = ttk.Button(top, text="STOP", width=9, command=self._stop_convert, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.RIGHT, padx=(6, 0))
        self.btn_convert = ttk.Button(top, text="CONVERT", width=12, style="Accent.TButton", command=self._start_convert)
        self.btn_convert.pack(side=tk.RIGHT)
        interp_label = "2x FPS" if is_rife_model_installed() else "Enable 2x FPS"
        self.chk_interp = ttk.Checkbutton(
            top,
            text=interp_label,
            variable=self.interp_var,
            command=self._on_toggle_interp,
        )
        self.chk_interp.pack(side=tk.RIGHT, padx=(0, 12))

        # Center split pane
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        # Left pane: file list
        left = ttk.Frame(paned, padding=(0, 0, 4, 0))
        paned.add(left, weight=5)

        cols = ("name", "type", "fix", "size", "date", "status")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="extended")
        self.tree.heading("name", text="Name")
        self.tree.heading("type", text="Type")
        self.tree.heading("fix", text="Fix")
        self.tree.heading("size", text="Size")
        self.tree.heading("date", text="Date")
        self.tree.heading("status", text="Status")

        self.tree.column("name", width=210, minwidth=120, anchor=tk.W)
        self.tree.column("type", width=92, minwidth=74, anchor=tk.CENTER, stretch=False)
        self.tree.column("fix", width=62, minwidth=50, anchor=tk.CENTER, stretch=False)
        self.tree.column("size", width=76, minwidth=62, anchor=tk.E, stretch=False)
        self.tree.column("date", width=112, minwidth=98, anchor=tk.CENTER, stretch=False)
        self.tree.column("status", width=86, minwidth=70, anchor=tk.CENTER, stretch=False)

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
        d = filedialog.askdirectory(initialdir=self.save_dir or self.open_dir or os.getcwd(), title="Select Output Folder (SAVE DIR)")
        if d:
            self.save_dir = d
            self.lbl_save_dir.configure(text=self._short_path(d))
            self._append_log(f"SAVE DIR: {d}")

    @staticmethod
    def _short_path(p, max_len=40):
        return p if len(p) <= max_len else ("..." + p[-(max_len - 3):])

    def load_directory(self, directory):
        self.open_dir = os.path.abspath(directory)
        self.lbl_open_dir.configure(text=self._short_path(self.open_dir))
        if not self.save_dir:
            self.lbl_save_dir.configure(text=f"(OPEN DIR: {self._short_path(self.open_dir, 24)})")

        for iid in self.tree.get_children():
            self.tree.delete(iid)
        self.items.clear()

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
            iid = self.tree.insert("", tk.END, values=(name, init_type, "", size_str, date_str, ""))
            self.items[iid] = {
                "path": full,
                "name": name,
                "ext": ext,
                "ftype": init_type,
                "serial": "",
                "fix": "",
                "size_str": size_str,
                "date_str": date_str,
                "status": "",
            }
            entries.append((iid, full, ext))

        self._update_count()
        self._append_log(f"OPEN DIR: {self.open_dir} ({len(entries)} files)")

        self.scan_gen += 1
        gen = self.scan_gen
        if entries:
            threading.Thread(target=self._scan_types_worker, args=(gen, entries), daemon=True).start()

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
                is_360 = detect_jpg_is_360(meta, img_w)
                ftype = "2D 360 JPG" if is_360 else "3D 180 JPG"
                serial = str(meta.get("Slno") or meta.get("SerialNumber") or "").strip()
                self.ui_queue.put(("meta", (gen, iid, ftype, serial)))

        for iid, p in mp4_entries:
            if gen != self.scan_gen:
                return
            ftype, serial = _read_mp4_type_serial(p)
            self.ui_queue.put(("meta", (gen, iid, ftype, serial)))

    def _set_all_selected(self, state):
        all_ids = self.tree.get_children()
        if state:
            if all_ids:
                self.tree.selection_set(all_ids)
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
        self.tree.item(iid, values=(info["name"], info["ftype"], info["fix"], info["size_str"], info["date_str"], info["status"]))

    def _fix_flag_text(self, serial):
        cnt = get_defect_count(serial)
        if cnt <= 0:
            return "—"
        if cnt == 1:
            return "ON"
        return f"ON ({cnt})"

    def _refresh_all_fix_flags(self):
        for iid, info in self.items.items():
            if info["ftype"] in ("JPG", "MP4") and not info["serial"]:
                continue
            info["fix"] = self._fix_flag_text(info["serial"])
            self._refresh_row(iid)

    def _update_count(self):
        total = len(self.items)
        sel_cnt = len(self.tree.selection())
        self.lbl_count.configure(text=f"Selected: {sel_cnt} / {total}")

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
        self.load_preview(info["path"], ftype=info["ftype"], serial=info["serial"])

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
                rgb_np, orig_w, orig_h = _decode_preview_rgb(path, max_w=2400, max_h=1200, is_video=is_video)
                ser = serial
                ft = ftype
                is_360 = False
                meta = None
                if not is_video:
                    meta = read_jpg_metadata(path)
                    is_360 = detect_jpg_is_360(meta, orig_w)
                    ft = "2D 360 JPG" if is_360 else "3D 180 JPG"
                    if not ser:
                        ser = str(meta.get("Slno") or meta.get("SerialNumber") or "").strip()
                else:
                    if not ser or ft in ("", "MP4"):
                        ft, ser = _read_mp4_type_serial(path)
                    is_360 = (ft == "2D 360 MP4")
                fix_pts = compute_saved_fix_preview_points(
                    path, ser, orig_w, orig_h, is_video=is_video, is_360=is_360, jpg_meta=meta
                )
                self.ui_queue.put(("preview_ok", (path, rgb_np, orig_w, orig_h, ft, ser, is_360, is_video, fix_pts)))
            except Exception as e:
                self.ui_queue.put(("preview_err", (path, str(e))))

        threading.Thread(target=_worker, daemon=True).start()

    def _display_preview(self, data):
        path, rgb_np, orig_w, orig_h, ft, ser, is_360, is_video, fix_pts = data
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

        if not is_video and not is_360:
            self.btn_spot_mode.configure(state=tk.NORMAL, text="Mark Lens Damage")
            self.lbl_spot_info.configure(text="Click 'Mark Lens Damage' to mark the damage center (keep spots minimal — compute intensive).")
        elif not is_video and is_360:
            self.btn_spot_mode.configure(state=tk.NORMAL, text="Mark Lens Damage")
            self.lbl_spot_info.configure(text="360° JPG: calibrate Lens Damage Fix on a 3D 180° JPG.")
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

    def _set_busy(self, busy):
        self.worker_busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.btn_convert.configure(state=state)
        self.btn_open_item.configure(state=state)
        self.chk_interp.configure(state=state)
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
        selected = [(iid, self.items[iid]) for iid in self.tree.selection() if iid in self.items]
        if not selected:
            messagebox.showinfo("No Files Selected", "Select one or more files in the list (Shift / Ctrl) to run CONVERT.")
            return

        out_dir = self.save_dir or self.open_dir
        if not out_dir:
            messagebox.showerror("Error", "No output folder selected.")
            return
        os.makedirs(out_dir, exist_ok=True)

        use_interp = bool(self.interp_var.get())
        self.cancel_event.clear()
        self._set_busy(True)
        self.prog_overall.configure(value=0)
        self.prog_current.configure(mode="determinate", value=0)
        fps_note = ", 2x FPS (RIFE v4.25)" if use_interp else ""
        self._append_log(f"--- Starting conversion ({len(selected)} files -> {out_dir}{fps_note}) ---")

        threading.Thread(target=self._convert_worker, args=(selected, out_dir, use_interp), daemon=True).start()

    def _convert_worker(self, selected, out_dir, use_interp=False):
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

            def _on_line(line, _pos=pos, _total=total, _name=info["name"]):
                m = RE_RENDER_FRAME.search(line)
                if m:
                    cur_f, tot_f = int(m.group(1)), max(int(m.group(2)), 1)
                    frac = min(max(cur_f / tot_f, 0.0), 1.0)
                    pct = 10.0 + 88.0 * frac if _ext_is_video(ext) else 50.0
                    self.ui_queue.put(("progress", (_pos, _total, pct, f"Overall: {_pos + 1}/{_total}", f"{_name} ({cur_f}/{tot_f})")))
                elif RE_PASS1_DONE.search(line):
                    self.ui_queue.put(("progress", (_pos, _total, 10.0, f"Overall: {_pos + 1}/{_total}", f"{_name} (Pass 1 done)")))

            def _ext_is_video(e):
                return e in (".mp4", ".mov")

            sys.stdout = _QueueLogStream(self.ui_queue, old_stdout, on_line=_on_line)
            try:
                if ext in (".jpg", ".jpeg"):
                    meta = read_jpg_metadata(inp)
                    w, _ = probe_image_size(inp)
                    suffix = "_360.jpg" if detect_jpg_is_360(meta, w) else "_180_LR_SBS.jpg"
                    out_path = os.path.join(out_dir, stem + suffix)
                    if os.path.normcase(os.path.abspath(out_path)) == os.path.normcase(os.path.abspath(inp)):
                        out_path = os.path.join(out_dir, stem + "_out" + suffix)
                    self.ui_queue.put(("progress", (pos, total, 25.0, f"Overall: {pos + 1}/{total}", info["name"])))
                    render_vuze_jpg(inp, out_path)
                else:
                    try:
                        scfg = extract_vuze_atoms(inp).get("scfg", b"180").decode("ascii", errors="ignore").strip()
                    except Exception:
                        scfg = "180"
                    fps_tag = "_60fps" if use_interp else ""
                    suffix = f"_360{fps_tag}_hevc.mp4" if scfg == "360" else f"_180_SBS{fps_tag}_hevc.mp4"
                    out_path = os.path.join(out_dir, stem + suffix)
                    render_vuze(inp, out_path, interp=use_interp, cancel_event=self.cancel_event)

                done_ok += 1
                self.ui_queue.put(("row_status", (iid, "Done")))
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
                    gen, iid, ftype, serial = payload
                    if gen == self.scan_gen and iid in self.items:
                        self.items[iid]["ftype"] = ftype
                        self.items[iid]["serial"] = serial
                        self.items[iid]["fix"] = self._fix_flag_text(serial)
                        self._refresh_row(iid)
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
