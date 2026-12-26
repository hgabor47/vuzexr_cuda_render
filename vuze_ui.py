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

from vuze_lens_repair import (
    DEFAULT_MASKS_DIR,
    read_jpg_metadata,
    read_jpg_metadata_batch,
    probe_image_size,
    detect_jpg_is_360,
    calibrate_defect_profile,
)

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


def _decode_preview_ppm(path, max_w, max_h, is_video=False):
    max_w = max(160, int(max_w))
    max_h = max(120, int(max_h))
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
            raise RuntimeError("Nem sikerult dekodolni a JPG elonezetet.")
        ppm = f"P6\n{dw} {dh}\n255\n".encode("ascii") + raw[:expected]
        return ppm, dw, dh, orig_w, orig_h
    else:
        sw, sh, n_streams = _probe_video_streams(path)
        if n_streams == 0 or sw <= 0 or sh <= 0:
            raise RuntimeError("Nem talalhato video sav a fajlban.")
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
            raise RuntimeError("Nem sikerult dekodolni a video elonezetet.")
        ppm = f"P6\n{dw} {dh}\n255\n".encode("ascii") + raw[:expected]
        return ppm, dw, dh, orig_w, orig_h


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
        self.root.title("Vuze XR CUDA Render & Lencsehiba-javító")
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

        # Preview state
        self.preview_photo = None
        self.preview_path = None
        self.preview_ftype = ""
        self.preview_serial = ""
        self.preview_is_360 = False
        self.preview_is_video = False
        self.disp_geom = None  # (x0, y0, dw, dh, orig_w, orig_h)
        self.spot_mode = False
        self.picked_seed = None  # (seed_x, seed_y) in original image coords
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
            style.theme_use("vista")
        except tk.TclError:
            pass
        style.configure("Accent.TButton", font=("Segoe UI", 9, "bold"))
        style.configure("Treeview", rowheight=24)

    def _build_layout(self):
        # Top toolbar
        top = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        top.pack(fill=tk.X)

        ttk.Button(top, text="OPEN DIR", width=11, command=self._choose_open_dir).pack(side=tk.LEFT)
        self.lbl_open_dir = ttk.Label(top, text="(nincs kiválasztva)", foreground="#444444", width=36, anchor=tk.W)
        self.lbl_open_dir.pack(side=tk.LEFT, padx=(6, 12))

        ttk.Button(top, text="SAVE DIR", width=11, command=self._choose_save_dir).pack(side=tk.LEFT)
        self.lbl_save_dir = ttk.Label(top, text="(OPEN DIR-be ment)", foreground="#444444", width=30, anchor=tk.W)
        self.lbl_save_dir.pack(side=tk.LEFT, padx=(6, 12))

        self.btn_stop = ttk.Button(top, text="STOP", width=9, command=self._stop_convert, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.RIGHT, padx=(6, 0))
        self.btn_convert = ttk.Button(top, text="CONVERT", width=12, style="Accent.TButton", command=self._start_convert)
        self.btn_convert.pack(side=tk.RIGHT)

        # Center split pane
        paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        # Left pane: file list
        left = ttk.Frame(paned, padding=(0, 0, 4, 0))
        paned.add(left, weight=5)

        cols = ("name", "type", "size", "date", "status")
        self.tree = ttk.Treeview(left, columns=cols, show="headings", selectmode="extended")
        self.tree.heading("name", text="Név")
        self.tree.heading("type", text="Típus")
        self.tree.heading("size", text="Méret")
        self.tree.heading("date", text="Dátum")
        self.tree.heading("status", text="Állapot")

        self.tree.column("name", width=220, minwidth=120, anchor=tk.W)
        self.tree.column("type", width=96, minwidth=76, anchor=tk.CENTER, stretch=False)
        self.tree.column("size", width=78, minwidth=64, anchor=tk.E, stretch=False)
        self.tree.column("date", width=116, minwidth=100, anchor=tk.CENTER, stretch=False)
        self.tree.column("status", width=92, minwidth=74, anchor=tk.CENTER, stretch=False)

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
        ttk.Button(left_bar, text="Mind kijelöl", width=12, command=lambda: self._set_all_selected(True)).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(left_bar, text="Töröl", width=8, command=lambda: self._set_all_selected(False)).pack(side=tk.LEFT, padx=(4, 0))
        self.lbl_count = ttk.Label(left_bar, text="Kijelölve: 0 / 0")
        self.lbl_count.pack(side=tk.RIGHT)

        # Right pane: preview + spot marking
        right = ttk.Frame(paned, padding=(4, 0, 0, 0))
        paned.add(right, weight=6)

        r_hdr = ttk.Frame(right, padding=(0, 0, 0, 4))
        r_hdr.pack(fill=tk.X)
        self.lbl_preview_info = ttk.Label(r_hdr, text="Válassz egy fájlt és kattints az OPEN gombra.", font=("Segoe UI", 9, "bold"))
        self.lbl_preview_info.pack(side=tk.LEFT, fill=tk.X, expand=True)

        self.btn_save_spot = ttk.Button(r_hdr, text="Folt mentése", width=13, command=self._save_spot, state=tk.DISABLED)
        self.btn_save_spot.pack(side=tk.RIGHT, padx=(6, 0))
        self.btn_spot_mode = ttk.Button(r_hdr, text="Foltjelölés", width=12, command=self._toggle_spot_mode, state=tk.DISABLED)
        self.btn_spot_mode.pack(side=tk.RIGHT)

        r_sub = ttk.Frame(right, padding=(0, 0, 0, 4))
        r_sub.pack(fill=tk.X)
        self.lbl_profile_info = ttk.Label(r_sub, text="Profil: —", foreground="#333333")
        self.lbl_profile_info.pack(side=tk.LEFT)
        self.lbl_spot_info = ttk.Label(r_sub, text="", foreground="#b02a2a")
        self.lbl_spot_info.pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(right, bg="#181818", highlightthickness=1, highlightbackground="#333333")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        # Bottom panel: progress + log
        bot = ttk.Frame(self.root, padding=(8, 4, 8, 8))
        bot.pack(fill=tk.X)

        p1 = ttk.Frame(bot)
        p1.pack(fill=tk.X, pady=(0, 2))
        self.lbl_overall = ttk.Label(p1, text="Összesen: kész", width=36, anchor=tk.W)
        self.lbl_overall.pack(side=tk.LEFT)
        self.prog_overall = ttk.Progressbar(p1, mode="determinate", maximum=100)
        self.prog_overall.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))

        p2 = ttk.Frame(bot)
        p2.pack(fill=tk.X, pady=(0, 4))
        self.lbl_current = ttk.Label(p2, text="Aktuális: —", width=36, anchor=tk.W)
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
        d = filedialog.askdirectory(initialdir=self.open_dir or os.getcwd(), title="Munkakönyvtár kiválasztása (OPEN DIR)")
        if d:
            self.load_directory(d)

    def _choose_save_dir(self):
        if self.worker_busy:
            return
        d = filedialog.askdirectory(initialdir=self.save_dir or self.open_dir or os.getcwd(), title="Mentési könyvtár kiválasztása (SAVE DIR)")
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
            messagebox.showerror("Hiba", f"Nem sikerült olvasni a könyvtárat:\n{e}")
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
            iid = self.tree.insert("", tk.END, values=(name, init_type, size_str, date_str, ""))
            self.items[iid] = {
                "path": full,
                "name": name,
                "ext": ext,
                "ftype": init_type,
                "serial": "",
                "size_str": size_str,
                "date_str": date_str,
                "status": "",
            }
            entries.append((iid, full, ext))

        self._update_count()
        self._append_log(f"OPEN DIR: {self.open_dir} ({len(entries)} fájl)")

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
        self.tree.item(iid, values=(info["name"], info["ftype"], info["size_str"], info["date_str"], info["status"]))

    def _update_count(self):
        total = len(self.items)
        sel_cnt = len(self.tree.selection())
        self.lbl_count.configure(text=f"Kijelölve: {sel_cnt} / {total}")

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

    def _profile_status_text(self, serial):
        if not serial:
            return "Profil: (nincs szériaszám)"
        jp = os.path.join(DEFAULT_MASKS_DIR, f"{serial}_defect.json")
        if os.path.isfile(jp):
            return f"Profil: {serial}_defect.json (aktív)"
        return f"Profil: nincs ({serial})"

    def _open_selected(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo("Nincs kijelölés", "Előbb jelölj ki egy fájlt a listában.")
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
        self._clear_markers()
        self.canvas.configure(cursor="")
        self.btn_save_spot.configure(state=tk.DISABLED)
        self.btn_spot_mode.configure(state=tk.DISABLED, text="Foltjelölés")
        self.lbl_spot_info.configure(text="")
        self.lbl_preview_info.configure(text=f"Betöltés: {os.path.basename(path)}...")

        self.root.update_idletasks()
        cw = max(self.canvas.winfo_width(), 640)
        ch = max(self.canvas.winfo_height(), 360)
        is_video = os.path.splitext(path)[1].lower() in (".mp4", ".mov")

        def _worker():
            try:
                ppm, dw, dh, orig_w, orig_h = _decode_preview_ppm(path, cw - 8, ch - 8, is_video=is_video)
                ser = serial
                ft = ftype
                is_360 = False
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
                self.ui_queue.put(("preview_ok", (path, ppm, dw, dh, orig_w, orig_h, ft, ser, is_360, is_video)))
            except Exception as e:
                self.ui_queue.put(("preview_err", (path, str(e))))

        threading.Thread(target=_worker, daemon=True).start()

    def _display_preview(self, data):
        path, ppm, dw, dh, orig_w, orig_h, ft, ser, is_360, is_video = data
        self.preview_path = path
        self.preview_ftype = ft
        self.preview_serial = ser
        self.preview_is_360 = is_360
        self.preview_is_video = is_video
        self.picked_seed = None
        self.spot_mode = False
        self._clear_markers()

        self.preview_photo = tk.PhotoImage(data=ppm)
        self.canvas.delete("all")
        cw = max(self.canvas.winfo_width(), dw)
        ch = max(self.canvas.winfo_height(), dh)
        x0 = (cw - dw) // 2
        y0 = (ch - dh) // 2
        self.canvas.create_image(x0, y0, image=self.preview_photo, anchor=tk.NW)
        self.disp_geom = (x0, y0, dw, dh, orig_w, orig_h)

        self.lbl_preview_info.configure(text=f"{os.path.basename(path)}  |  {ft}  |  {orig_w}×{orig_h}")
        self.lbl_profile_info.configure(text=self._profile_status_text(ser))

        if not is_video and not is_360:
            self.btn_spot_mode.configure(state=tk.NORMAL, text="Foltjelölés")
            self.lbl_spot_info.configure(text="Foltjelöléshez kattints a 'Foltjelölés' gombra.")
        elif not is_video and is_360:
            self.btn_spot_mode.configure(state=tk.NORMAL, text="Foltjelölés")
            self.lbl_spot_info.configure(text="360° JPG: a kalibrálás 3D 180° JPG-n készülhet.")
        else:
            self.btn_spot_mode.configure(state=tk.DISABLED, text="Foltjelölés")
            self.lbl_spot_info.configure(text="Videó előnézet (foltjelölés: 3D 180° JPG-n).")

    def _clear_markers(self):
        for mid in self.marker_ids:
            self.canvas.delete(mid)
        self.marker_ids.clear()

    def _toggle_spot_mode(self):
        if self.worker_busy or not self.preview_path:
            return
        if self.preview_is_video:
            messagebox.showinfo("Foltjelölés", "A foltjelölés 3D 180° SBS JPG fotón végezhető.")
            return
        if self.preview_is_360:
            messagebox.showinfo(
                "Foltjelölés",
                "A foltkalibrációhoz 3D 180° SBS JPG fotó szükséges (a 2D 360° fotón nincs második lencsekép).\n"
                "Az elkészült szenzormaszk utána automatikusan működik a 360° fotókon és videókon is.",
            )
            return
        self.spot_mode = not self.spot_mode
        if self.spot_mode:
            self.canvas.configure(cursor="crosshair")
            self.btn_spot_mode.configure(text="Jelölés: BE")
            self.lbl_spot_info.configure(text="Kattints a lencsefolt közepére!")
        else:
            self.canvas.configure(cursor="")
            self.btn_spot_mode.configure(text="Foltjelölés")
            if self.picked_seed is None:
                self.lbl_spot_info.configure(text="Foltjelölés kikapcsolva.")

    def _on_canvas_click(self, event):
        if not self.spot_mode or self.disp_geom is None or self.worker_busy:
            return
        x0, y0, dw, dh, orig_w, orig_h = self.disp_geom
        if not (x0 <= event.x < x0 + dw and y0 <= event.y < y0 + dh):
            return
        seed_x = int(round((event.x - x0) * orig_w / dw))
        seed_y = int(round((event.y - y0) * orig_h / dh))
        seed_x = max(0, min(orig_w - 1, seed_x))
        seed_y = max(0, min(orig_h - 1, seed_y))
        self.picked_seed = (seed_x, seed_y)

        self._clear_markers()
        r = 14
        cx, cy = event.x, event.y
        self.marker_ids.append(self.canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline="#ff3b30", width=2))
        self.marker_ids.append(self.canvas.create_line(cx - r - 6, cy, cx + r + 6, cy, fill="#ff3b30", width=2))
        self.marker_ids.append(self.canvas.create_line(cx, cy - r - 6, cx, cy + r + 6, fill="#ff3b30", width=2))

        eye_txt = "JOBB" if seed_x >= (orig_w // 2) else "BAL"
        self.lbl_spot_info.configure(text=f"Kijelölve: {eye_txt} szem ({seed_x}, {seed_y})")
        self.btn_save_spot.configure(state=tk.NORMAL)

    def _save_spot(self):
        if self.worker_busy or not self.preview_path or self.picked_seed is None or self.disp_geom is None:
            return
        _, _, _, _, _, orig_h = self.disp_geom
        jpg_path = self.preview_path
        seed_xy = self.picked_seed

        self._set_busy(True)
        self.lbl_overall.configure(text="Folt kalibrálása...")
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

    def _set_busy(self, busy):
        self.worker_busy = busy
        state = tk.DISABLED if busy else tk.NORMAL
        self.btn_convert.configure(state=state)
        self.btn_open_item.configure(state=state)
        self.btn_stop.configure(state=tk.NORMAL if busy else tk.DISABLED)
        if busy:
            self.btn_spot_mode.configure(state=tk.DISABLED)
            self.btn_save_spot.configure(state=tk.DISABLED)
        else:
            if self.preview_path and not self.preview_is_video:
                self.btn_spot_mode.configure(state=tk.NORMAL)
            if self.picked_seed is not None and not self.preview_is_video and not self.preview_is_360:
                self.btn_save_spot.configure(state=tk.NORMAL)

    def _stop_convert(self):
        if self.worker_busy:
            self.cancel_event.set()
            self._append_log("Megszakítás kérve...")
            self.btn_stop.configure(state=tk.DISABLED)

    def _start_convert(self):
        if self.worker_busy:
            return
        selected = [(iid, self.items[iid]) for iid in self.tree.selection() if iid in self.items]
        if not selected:
            messagebox.showinfo("Nincs kijelölve fájl", "Jelölj ki legalább egy fájlt a listában (Shift / Ctrl) a CONVERT indításához.")
            return

        out_dir = self.save_dir or self.open_dir
        if not out_dir:
            messagebox.showerror("Hiba", "Nincs mentési könyvtár.")
            return
        os.makedirs(out_dir, exist_ok=True)

        self.cancel_event.clear()
        self._set_busy(True)
        self.prog_overall.configure(value=0)
        self.prog_current.configure(mode="determinate", value=0)
        self._append_log(f"--- Konvertálás indítása ({len(selected)} fájl -> {out_dir}) ---")

        threading.Thread(target=self._convert_worker, args=(selected, out_dir), daemon=True).start()

    def _convert_worker(self, selected, out_dir):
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
            self.ui_queue.put(("row_status", (iid, "Folyamatban")))
            self.ui_queue.put(("progress", (pos, total, 0.0, f"Összesen: {pos + 1}/{total}", info["name"])))

            def _on_line(line, _pos=pos, _total=total, _name=info["name"]):
                m = RE_RENDER_FRAME.search(line)
                if m:
                    cur_f, tot_f = int(m.group(1)), max(int(m.group(2)), 1)
                    frac = min(max(cur_f / tot_f, 0.0), 1.0)
                    pct = 10.0 + 88.0 * frac if _ext_is_video(ext) else 50.0
                    self.ui_queue.put(("progress", (_pos, _total, pct, f"Összesen: {_pos + 1}/{_total}", f"{_name} ({cur_f}/{tot_f})")))
                elif RE_PASS1_DONE.search(line):
                    self.ui_queue.put(("progress", (_pos, _total, 10.0, f"Összesen: {_pos + 1}/{_total}", f"{_name} (Pass 1 kész)")))

            def _ext_is_video(e):
                return e in (".mp4", ".mov")

            sys.stdout = _QueueLogStream(self.ui_queue, old_stdout, on_line=_on_line)
            try:
                if ext in (".jpg", ".jpeg"):
                    meta = read_jpg_metadata(inp)
                    w, _ = probe_image_size(inp)
                    suffix = "_360.jpg" if detect_jpg_is_360(meta, w) else "_180_SBS.jpg"
                    out_path = os.path.join(out_dir, stem + suffix)
                    if os.path.normcase(os.path.abspath(out_path)) == os.path.normcase(os.path.abspath(inp)):
                        out_path = os.path.join(out_dir, stem + "_out" + suffix)
                    self.ui_queue.put(("progress", (pos, total, 25.0, f"Összesen: {pos + 1}/{total}", info["name"])))
                    render_vuze_jpg(inp, out_path)
                else:
                    try:
                        scfg = extract_vuze_atoms(inp).get("scfg", b"180").decode("ascii", errors="ignore").strip()
                    except Exception:
                        scfg = "180"
                    suffix = "_360_hevc.mp4" if scfg == "360" else "_180_SBS_hevc.mp4"
                    out_path = os.path.join(out_dir, stem + suffix)
                    render_vuze(inp, out_path, cancel_event=self.cancel_event)

                done_ok += 1
                self.ui_queue.put(("row_status", (iid, "Kész")))
                self.ui_queue.put(("progress", (pos + 1, total, 100.0, f"Összesen: {pos + 1}/{total}", f"{info['name']} kész")))
            except InterruptedError:
                self.ui_queue.put(("row_status", (iid, "Megszakítva")))
                self.ui_queue.put(("log", f"Megszakítva: {info['name']}"))
                break
            except Exception as e:
                self.ui_queue.put(("row_status", (iid, "Hiba")))
                self.ui_queue.put(("log", f"HIBA ({info['name']}): {e}"))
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
                        self._refresh_row(iid)
                elif kind == "preview_ok":
                    self._display_preview(payload)
                elif kind == "preview_err":
                    path, err = payload
                    self.lbl_preview_info.configure(text=f"Előnézet hiba: {os.path.basename(path)}")
                    self._append_log(f"Előnézet hiba ({os.path.basename(path)}): {err}")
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
                    self._set_busy(False)
                    self.lbl_overall.configure(text="Folt kalibráció kész")
                    self.lbl_profile_info.configure(text=self._profile_status_text(payload["serial"]))
                    self.spot_mode = False
                    self.canvas.configure(cursor="")
                    self.btn_spot_mode.configure(text="Foltjelölés")
                    self.lbl_spot_info.configure(text=f"Mentve: {os.path.basename(payload['json_path'])}")
                    messagebox.showinfo(
                        "Folt mentve",
                        f"Sikeres lencsehiba-kalibráció!\n\nProfil: {payload['json_path']}\n"
                        f"Maszk: {payload['mask_path']}\nSzenzor közép: {payload['center_uv']}",
                    )
                elif kind == "cal_err":
                    self.prog_current.stop()
                    self.prog_current.configure(mode="determinate", value=0)
                    self._set_busy(False)
                    self.lbl_overall.configure(text="Folt kalibráció hiba")
                    self._append_log(f"Kalibrációs hiba: {payload}")
                    messagebox.showerror("Kalibrációs hiba", str(payload))
                elif kind == "convert_done":
                    done_ok, total, cancelled = payload
                    self._set_busy(False)
                    if cancelled:
                        self.lbl_overall.configure(text=f"Megszakítva ({done_ok}/{total} kész)")
                        self._append_log(f"--- Megszakítva ({done_ok}/{total} kész) ---")
                    else:
                        self.prog_overall.configure(value=100)
                        self.lbl_overall.configure(text=f"Kész: {done_ok}/{total} fájl")
                        self._append_log(f"--- Kész: {done_ok}/{total} fájl ---")
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    def _on_close(self):
        if self.worker_busy:
            if not messagebox.askyesno("Kilépés", "Fut egy művelet. Biztosan megszakítod és kilépsz?"):
                return
            self.cancel_event.set()
        self.root.destroy()


def launch_ui(initial_dir=None):
    root = tk.Tk()
    VuzeApp(root, initial_dir=initial_dir)
    root.mainloop()
