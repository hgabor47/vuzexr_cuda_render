"""
Adaptive FastDVDnet AI denoiser for Vuze XR CUDA Render (5-frame MP4 & still JPG).

Based on FastDVDnet by Matias Tassano, Julie Delon, and Thomas Veit
(m-tassano/fastdvdnet), licensed under the MIT License:
    https://github.com/m-tassano/fastdvdnet

Model weights (~9.5 MB) are NOT bundled inside the executable; they are downloaded
on demand into the local `models/` directory only when the user enables AI Denoise.

No tiling is used: requires >= 10 GB dedicated GPU VRAM (CUDA) or >= 16 GB unified
memory (Apple Silicon MPS).

No top-level torch import so the GUI can query VRAM/model status instantaneously.
"""

import os
import sys
import time
import subprocess
import urllib.request

FASTDVDNET_MODEL_FILENAME = "fastdvdnet_model.pth"
FASTDVDNET_MIN_BYTES = 9_000_000
FASTDVDNET_URLS = (
    "https://raw.githubusercontent.com/m-tassano/fastdvdnet/master/model.pth",
)
MIN_VRAM_GB = 9.5          # Accepts 10 GB / 12 GB / 24 GB GPUs
MIN_MPS_UNIFIED_GB = 15.5  # Accepts 16 GB+ Apple Silicon Macs
# Official m-tassano/fastdvdnet model.pth exhibits a sharp PixelShuffle(2) 4x4 checkerboard
# cliff above sigma ~10.5 on smooth/compressed surfaces; capping <= 9.5 prevents dot-grid artifacts.
MAX_SAFE_SIGMA = 9.5
DETAIL_BLEND = 0.85  # Blend 85% FastDVDnet + 15% original to preserve fine shadow/fabric detail


def get_app_dir():
    env_dir = os.environ.get("VUZE_APP_DIR")
    if env_dir:
        return env_dir
    return os.path.dirname(os.path.abspath(__file__))


def get_models_dir():
    return os.path.join(get_app_dir(), "models")


def get_fastdvdnet_model_path(model_path=None):
    if model_path:
        return model_path
    return os.path.join(get_models_dir(), FASTDVDNET_MODEL_FILENAME)


def is_fastdvdnet_model_installed(model_path=None):
    p = get_fastdvdnet_model_path(model_path)
    try:
        return os.path.isfile(p) and os.path.getsize(p) >= FASTDVDNET_MIN_BYTES
    except OSError:
        return False


def check_fastdvdnet_vram():
    """Fast VRAM check without importing torch. Returns (ok, gb, reason)."""
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5).strip()
            gb = int(out) / float(1024 ** 3)
            if gb >= MIN_MPS_UNIFIED_GB:
                return True, gb, f"Apple Silicon unified memory: {gb:.1f} GB"
            return False, gb, f"FastDVDnet (no tiling) requires >= 16 GB unified memory on macOS (detected {gb:.1f} GB)."
        except Exception as exc:
            return False, 0.0, f"Could not query macOS unified memory: {exc}"

    try:
        from vuze_video import list_cuda_gpus_fast, get_selected_cuda_index

        gpus = list_cuda_gpus_fast()
        if gpus:
            sel_idx = get_selected_cuda_index()
            sel = next((g for g in gpus if g["index"] == sel_idx), gpus[0])
            gb = float(sel["vram_gb"])
            if gb >= MIN_VRAM_GB:
                return True, gb, f"NVIDIA CUDA #{sel['index']} ({sel['short_name']}): {gb:.1f} GB"
            return False, gb, f"FastDVDnet (no tiling) requires >= 10 GB GPU VRAM (selected #{sel['index']} {sel['short_name']}: {gb:.1f} GB)."
    except Exception:
        pass

    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        mibs = [float(ln.strip()) for ln in out.splitlines() if ln.strip()]
        if not mibs:
            return False, 0.0, "No NVIDIA CUDA GPU detected (requires >= 10 GB VRAM)."
        gb = max(mibs) / 1024.0
        if gb >= MIN_VRAM_GB:
            return True, gb, f"NVIDIA CUDA VRAM: {gb:.1f} GB"
        return False, gb, f"FastDVDnet (no tiling) requires >= 10 GB GPU VRAM (detected {gb:.1f} GB)."
    except Exception:
        return False, 0.0, "No NVIDIA CUDA GPU detected (requires >= 10 GB VRAM)."


def ensure_fastdvdnet_model(model_path=None, progress_cb=None, cancel_event=None):
    """Ensure FastDVDnet weights exist locally, downloading atomically on demand."""
    dst = get_fastdvdnet_model_path(model_path)
    if is_fastdvdnet_model_installed(dst):
        return dst

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    last_err = None

    for url in FASTDVDNET_URLS:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
            req = urllib.request.Request(url, headers={"User-Agent": "VuzeXrCudaRender/1.4"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_cb_t = 0.0
                if progress_cb is not None:
                    progress_cb(0, total)
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("FastDVDnet model download cancelled.")
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    now = time.monotonic()
                    if progress_cb is not None and (now - last_cb_t >= 0.15 or (total > 0 and done >= total)):
                        last_cb_t = now
                        progress_cb(done, total)

            actual = os.path.getsize(tmp)
            if actual < FASTDVDNET_MIN_BYTES:
                raise RuntimeError(f"Downloaded file too small ({actual} bytes < {FASTDVDNET_MIN_BYTES}).")
            if total > 0 and actual != total:
                raise RuntimeError(f"Incomplete download ({actual} != {total} bytes).")
            os.replace(tmp, dst)
            return dst
        except InterruptedError:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise
        except Exception as exc:
            last_err = exc
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass

    raise RuntimeError(f"Failed to download FastDVDnet model weights: {last_err}")


def _build_fastdvdnet_net():
    """Define official m-tassano/fastdvdnet architecture (lazy torch import)."""
    import torch
    import torch.nn as nn

    class CvBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.convblock = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.convblock(x)

    class InputCvBlock(nn.Module):
        def __init__(self, num_in_frames, out_ch):
            super().__init__()
            interm_ch = 30
            self.convblock = nn.Sequential(
                nn.Conv2d(
                    num_in_frames * 4, num_in_frames * interm_ch,
                    kernel_size=3, padding=1, groups=num_in_frames, bias=False,
                ),
                nn.BatchNorm2d(num_in_frames * interm_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(num_in_frames * interm_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.convblock(x)

    class DownBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.convblock = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=2, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                CvBlock(out_ch, out_ch),
            )

        def forward(self, x):
            return self.convblock(x)

    class UpBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.convblock = nn.Sequential(
                CvBlock(in_ch, in_ch),
                nn.Conv2d(in_ch, out_ch * 4, kernel_size=3, padding=1, bias=False),
                nn.PixelShuffle(2),
            )

        def forward(self, x):
            return self.convblock(x)

    class OutputCvBlock(nn.Module):
        def __init__(self, in_ch, out_ch):
            super().__init__()
            self.convblock = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(in_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            )

        def forward(self, x):
            return self.convblock(x)

    class DenBlock(nn.Module):
        def __init__(self, num_input_frames=3):
            super().__init__()
            self.inc = InputCvBlock(num_in_frames=num_input_frames, out_ch=32)
            self.downc0 = DownBlock(in_ch=32, out_ch=64)
            self.downc1 = DownBlock(in_ch=64, out_ch=128)
            self.upc2 = UpBlock(in_ch=128, out_ch=64)
            self.upc1 = UpBlock(in_ch=64, out_ch=32)
            self.outc = OutputCvBlock(in_ch=32, out_ch=3)

        def forward(self, in0, in1, in2, noise_map):
            x0 = self.inc(torch.cat((in0, noise_map, in1, noise_map, in2, noise_map), dim=1))
            x1 = self.downc0(x0)
            x2 = self.downc1(x1)
            x2 = self.upc2(x2)
            x1 = self.upc1(x1 + x2)
            x = self.outc(x0 + x1)
            return in1 - x

    class FastDVDnet(nn.Module):
        def __init__(self, num_input_frames=5):
            super().__init__()
            self.num_input_frames = num_input_frames
            self.temp1 = DenBlock(num_input_frames=3)
            self.temp2 = DenBlock(num_input_frames=3)

        def forward(self, x, noise_map):
            x0, x1, x2, x3, x4 = (x[:, 3 * m:3 * m + 3] for m in range(5))
            x20 = self.temp1(x0, x1, x2, noise_map)
            x21 = self.temp1(x1, x2, x3, noise_map)
            x22 = self.temp1(x2, x3, x4, noise_map)
            return self.temp2(x20, x21, x22, noise_map)

    return FastDVDnet


class AdaptiveFastDVDnet:
    """
    Full-frame (no tiling) adaptive 5-frame FastDVDnet video denoiser:
    - Requires >= 10 GB CUDA VRAM (or >= 16 GB unified memory on Apple Silicon MPS).
    - Lamp-proof scene analyzer combining per-frame bmdt ISO, P25(Y), and dark/midtone FlatNoise.
    - Smooth hysteresis + crossfade so bright/clean scenes incur 0 ms U-Net overhead.
    - Reuses 2 of 3 temp1 outputs across consecutive frames (2x speedup).
    - Joint binocular scene-cut detection resets both eyes simultaneously on 3D 180° SBS.
    - Circular horizontal padding for 2D 360° ±180° seam continuity.
    """

    def __init__(
        self,
        device,
        is_360=False,
        strength=1.0,
        iso_thresh_on=400.0,
        iso_thresh_off=320.0,
        cut_thresh=0.20,
        fade_frames=15,
        model_path=None,
        min_sigma=5.5,
        max_sigma=MAX_SAFE_SIGMA,
        detail_blend=DETAIL_BLEND,
        force_active=False,
        allow_low_vram=False,
        eval_stride=1,
    ):
        import torch

        self.device = torch.device(device)
        self.use_cuda = (self.device.type == "cuda")
        self.use_mps = (self.device.type == "mps")
        self.is_360 = bool(is_360)
        self.strength = float(strength)
        self.iso_thresh_on = float(iso_thresh_on)
        self.iso_thresh_off = float(iso_thresh_off)
        self.cut_thresh = float(cut_thresh)
        self.fade_frames = max(1, int(fade_frames))
        self.pad_x_360 = 32 if self.is_360 else 0
        self.min_sigma = float(min_sigma)
        self.max_sigma = float(max_sigma)
        self.detail_blend = max(0.0, min(1.0, float(detail_blend)))
        self.force_active = bool(force_active)
        self._eval_stride = max(1, int(eval_stride))
        self._eval_counter = 0
        self._last_p25 = None
        self._last_fn = None

        if self.use_cuda:
            if not allow_low_vram:
                total_gb = torch.cuda.get_device_properties(self.device).total_memory / float(1024 ** 3)
                if total_gb < MIN_VRAM_GB:
                    raise RuntimeError(
                        f"FastDVDnet (no tiling) requires >= 10 GB CUDA VRAM (detected {total_gb:.1f} GB)."
                    )
        elif self.use_mps:
            if not allow_low_vram:
                ok, gb, reason = check_fastdvdnet_vram()
                if not ok:
                    raise RuntimeError(reason)
        else:
            raise RuntimeError("FastDVDnet (no tiling) requires a GPU with CUDA or Apple Silicon MPS.")

        self.net_dtype = torch.float16 if self.use_cuda else torch.float32
        weights_path = ensure_fastdvdnet_model(model_path)
        FastDVDnet = _build_fastdvdnet_net()
        net = FastDVDnet(num_input_frames=5)

        try:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(weights_path, map_location="cpu", weights_only=False)
        cleaned = {k.replace("module.", ""): v for k, v in state.items()}
        missing, _ = net.load_state_dict(cleaned, strict=False)
        if missing:
            raise RuntimeError(f"FastDVDnet weight mismatch — missing keys: {missing[:10]}")

        if self.use_cuda:
            torch.backends.cudnn.benchmark = True
            net = net.to(self.device).half().eval()
        else:
            net = net.to(self.device).float().eval()
        self.net = net

        # Sliding 5-frame ring buffer of dicts: (idx, y, uv, vy, vuv, y_s, cut_before, want_on, sigma, alpha)
        self._buf = []
        self._prev_ys = None
        self._active = False
        self._sigma_ema = None
        self._alpha = 0.0

        # temp1 cache per eye: list of (cached_frame_idxs, cached_sigma, x20, x21, x22)
        self._t1_cache = {}

        # Per-frame telemetry log: [(frame_idx, sigma_applied, alpha_applied), ...]
        self.frame_log = []
        self.total_frames = 0
        self.active_frames = 0
        self.cut_count = 0

    def _update_hysteresis(self, p25, fn, iso_val):
        iso_f = float(iso_val) if (iso_val is not None and iso_val > 0) else None
        s_iso = max(0.0, min(1.0, (iso_f - 320.0) / 1400.0)) if iso_f is not None else 0.0
        s_vis = max(0.0, min(1.0, (115.0 - p25) / 70.0)) * max(0.0, min(1.0, (fn - 2.2) / 6.0))

        if self.force_active:
            self._active = True
            self._alpha = 1.0
        elif self._active:
            if (iso_f is None or iso_f < self.iso_thresh_off) and (s_vis < 0.15):
                self._active = False
        else:
            if (iso_f is not None and iso_f >= self.iso_thresh_on) or (s_vis >= 0.25):
                self._active = True

        target_sigma = 0.0
        if self._active:
            span = max(0.0, self.max_sigma - self.min_sigma)
            target_sigma = max(self.min_sigma, min(self.max_sigma, (self.min_sigma + span * max(s_iso, s_vis)) * self.strength))
            if self._sigma_ema is None:
                self._sigma_ema = target_sigma
            else:
                self._sigma_ema = 0.90 * self._sigma_ema + 0.10 * target_sigma
            if not self.force_active:
                self._alpha = min(1.0, self._alpha + 1.0 / self.fade_frames)
        else:
            self._alpha = max(0.0, self._alpha - 1.0 / self.fade_frames)

        sigma_eff = float(self._sigma_ema) if (self._sigma_ema is not None and self._alpha > 1e-4) else 0.0
        return self._active, sigma_eff, float(self._alpha)

    def _analyze_frame(self, y_batch, iso_val, y_s=None):
        """
        Lamp-proof per-frame noise/scene analyzer.
        Uses P25(Y) and FlatNoise strictly inside dark/midtone pixels (15 <= Y <= 165)
        so bright lamps/spotlights cannot trigger a false 'bright daylight' skip.
        """
        import torch
        import torch.nn.functional as F

        # Subsample without box-averaging so true per-pixel noise amplitude is preserved
        if y_s is None:
            y_s = y_batch[:, :, ::4, ::4].to(self.net_dtype)
        # Cast to FP32 strictly for torch.quantile (unsupported in FP16)
        y_sf = y_s.float()
        p25 = float(torch.quantile(y_sf.reshape(-1), 0.25).item())

        # Compute gradient & Laplacian for FlatNoise on dark/midtone pixels (exclude blown-out lamps > 165)
        gx = torch.abs(y_sf[:, :, :, 1:] - y_sf[:, :, :, :-1])
        gy = torch.abs(y_sf[:, :, 1:, :] - y_sf[:, :, :-1, :])
        grad = F.pad(gx, (0, 1, 0, 0)) + F.pad(gy, (0, 0, 0, 1))
        lap = torch.abs(
            -4.0 * y_sf
            + F.pad(y_sf[:, :, :, :-1], (1, 0, 0, 0), mode="replicate")
            + F.pad(y_sf[:, :, :, 1:], (0, 1, 0, 0), mode="replicate")
            + F.pad(y_sf[:, :, :-1, :], (0, 0, 1, 0), mode="replicate")
            + F.pad(y_sf[:, :, 1:, :], (0, 0, 0, 1), mode="replicate")
        ) * 0.25

        mid_mask = (y_sf >= 15.0) & (y_sf <= 165.0)
        if int(mid_mask.sum().item()) >= 64:
            g_mid = grad[mid_mask]
            l_mid = lap[mid_mask]
            q40 = torch.quantile(g_mid, 0.40)
            flat = l_mid[g_mid <= q40]
            fn = float(flat.mean().item()) if flat.numel() > 0 else 0.0
        else:
            fn = 0.0

        self._last_p25 = p25
        self._last_fn = fn
        active, sigma_eff, alpha = self._update_hysteresis(p25, fn, iso_val)
        return y_s, active, sigma_eff, alpha, p25, fn

    def _yuv_to_rgb01_eye(self, y_e, uv_e):
        """Convert single eye Y [1,1,H,W] & UV [1,2,H/2,W/2] (0..255) to RGB [1,3,H,W] in [0,1]."""
        import torch
        import torch.nn.functional as F

        y_f = y_e.to(self.net_dtype)
        uv_up = F.interpolate(uv_e.to(self.net_dtype) - 128.0, size=(y_f.shape[2], y_f.shape[3]), mode="bilinear", align_corners=False)
        u = uv_up[:, 0:1]
        v = uv_up[:, 1:2]
        r = y_f + 1.5748 * v
        g = y_f - 0.187324 * u - 0.468124 * v
        b = y_f + 1.8556 * u
        return torch.cat((r, g, b), dim=1).clamp(0.0, 255.0) * (1.0 / 255.0)

    def _rgb01_to_yuv_eye(self, rgb01, out_dtype):
        import torch
        import torch.nn.functional as F

        rgb = rgb01.to(self.net_dtype).clamp(0.0, 1.0) * 255.0
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        u = (b - y) / 1.8556 + 128.0
        v = (r - y) / 1.5748 + 128.0
        uv = F.avg_pool2d(torch.cat((u, v), dim=1), 2, stride=2)
        return y.clamp(0.0, 255.0).to(out_dtype), uv.clamp(0.0, 255.0).to(out_dtype)

    def _pad_eye(self, rgb):
        import torch
        import torch.nn.functional as F

        x = rgb
        px = 0
        if self.pad_x_360 > 0:
            px = min(self.pad_x_360, x.shape[3])
            x = torch.cat((x[..., -px:], x, x[..., :px]), dim=-1)
        pad_r = (-x.shape[3]) % 4
        pad_b = (-x.shape[2]) % 4
        if pad_r or pad_b:
            x = F.pad(x, (0, pad_r, 0, pad_b), mode="replicate")
        return x, px

    def _denoise_eye(self, eye_idx, win5, sigma_val):
        import torch

        h_full = win5[0]["y"].shape[2]
        w_full = win5[0]["y"].shape[3]
        out_dtype = win5[2]["y"].dtype
        f_idxs = tuple(f["idx"] for f in win5)

        rgb_list = []
        px = 0
        for f in win5:
            cache = f.get("rgb_pad")
            if cache is None:
                cache = {}
                f["rgb_pad"] = cache
            entry = cache.get(eye_idx)
            if entry is None:
                rgb_raw = self._yuv_to_rgb01_eye(f["y"][eye_idx:eye_idx + 1], f["uv"][eye_idx:eye_idx + 1])
                entry = self._pad_eye(rgb_raw)
                cache[eye_idx] = entry
            rgb_p, px = entry
            rgb_list.append(rgb_p)

        x0, x1, x2, x3, x4 = rgb_list
        hp, wp = x0.shape[2], x0.shape[3]
        nmap = torch.full((1, 1, hp, wp), float(sigma_val) / 255.0, dtype=self.net_dtype, device=self.device)

        cached = self._t1_cache.get(eye_idx)
        can_reuse = (
            cached is not None
            and cached[0][1:] == f_idxs[:4]
            and abs(cached[1] - sigma_val) <= 1.5
        )
        # Note: if shifted by 1 frame (prev f1,f2,f3,f4 == cur f0,f1,f2,f3), reuse prev (x21, x22)
        if can_reuse:
            _, _, _ox20, ox21, ox22 = cached
            x20, x21 = ox21, ox22
            if self.use_cuda:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    x22 = self.net.temp1(x2, x3, x4, nmap)
                    out_pad = self.net.temp2(x20, x21, x22, nmap)
            else:
                x22 = self.net.temp1(x2, x3, x4, nmap)
                out_pad = self.net.temp2(x20, x21, x22, nmap)
        else:
            if self.use_cuda:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    x20 = self.net.temp1(x0, x1, x2, nmap)
                    x21 = self.net.temp1(x1, x2, x3, nmap)
                    x22 = self.net.temp1(x2, x3, x4, nmap)
                    out_pad = self.net.temp2(x20, x21, x22, nmap)
            else:
                x20 = self.net.temp1(x0, x1, x2, nmap)
                x21 = self.net.temp1(x1, x2, x3, nmap)
                x22 = self.net.temp1(x2, x3, x4, nmap)
                out_pad = self.net.temp2(x20, x21, x22, nmap)

        self._t1_cache[eye_idx] = (f_idxs, float(sigma_val), x20, x21, x22)
        out_crop = out_pad[:, :, :h_full, px:px + w_full]
        return self._rgb01_to_yuv_eye(out_crop, out_dtype)

    def _build_window_at(self, center_pos):
        """Build 5-frame window around self._buf[center_pos], mirroring at buffer edges and scene cuts."""
        n = len(self._buf)
        idxs = [center_pos] * 5
        # Walk left respecting cut_before on the frame being left behind
        for off in (1, 2):
            prev_i = idxs[2 - (off - 1)]
            if prev_i - 1 >= 0 and not self._buf[prev_i]["cut_before"]:
                idxs[2 - off] = prev_i - 1
            else:
                idxs[2 - off] = prev_i
        # Walk right respecting cut_before on the candidate frame
        for off in (1, 2):
            prev_i = idxs[2 + (off - 1)]
            if prev_i + 1 < n and not self._buf[prev_i + 1]["cut_before"]:
                idxs[2 + off] = prev_i + 1
            else:
                idxs[2 + off] = prev_i
        return [self._buf[k] for k in idxs]

    def _process_center(self, center_pos):
        import torch

        item = self._buf[center_pos]
        alpha = item["alpha"]
        sigma = item["sigma"]
        self.total_frames += 1

        if alpha <= 1e-4 or sigma <= 0.0:
            self._t1_cache.clear()
            self.frame_log.append((item["idx"], 0.0, 0.0))
            return (item["idx"], item["y"], item["uv"], item["vy"], item["vuv"], False)

        win5 = self._build_window_at(center_pos)
        b = item["y"].shape[0]
        with torch.no_grad():
            ys_out, uvs_out = [], []
            for e in range(b):
                ye, uve = self._denoise_eye(e, win5, sigma)
                ys_out.append(ye)
                uvs_out.append(uve)
            dn_y = torch.cat(ys_out, dim=0)
            dn_uv = torch.cat(uvs_out, dim=0)

        a = max(0.0, min(1.0, float(alpha) * self.detail_blend))
        out_y = item["y"] * (1.0 - a) + dn_y.to(item["y"].dtype) * a
        out_uv = item["uv"] * (1.0 - a) + dn_uv.to(item["uv"].dtype) * a

        self.active_frames += 1
        self.frame_log.append((item["idx"], float(sigma), float(alpha)))
        return (item["idx"], out_y, out_uv, item["vy"], item["vuv"], True)

    def push(self, frame_idx, y_batch, uv_batch, valid_y, valid_uv, iso_val=None):
        import torch

        with torch.no_grad():
            y_s = y_batch[:, :, ::4, ::4].to(self.net_dtype)
            cut_before = False
            if self._prev_ys is not None:
                # Joint binocular cut detection across the entire batch [B, 1, H/4, W/4]
                mad = float((y_s - self._prev_ys).abs().mean().item()) / 255.0
                if mad >= self.cut_thresh:
                    cut_before = True
                    self.cut_count += 1
            self._prev_ys = y_s
            need_eval = (self._last_p25 is None) or cut_before or (self._eval_counter == 0)
            self._eval_counter = (self._eval_counter + 1) % self._eval_stride
            if need_eval:
                _, want_on, sigma, alpha, _p25, _fn = self._analyze_frame(y_batch, iso_val, y_s=y_s)
            else:
                want_on, sigma, alpha = self._update_hysteresis(self._last_p25, self._last_fn, iso_val)

        self._buf.append({
            "idx": int(frame_idx),
            "y": y_batch,
            "uv": uv_batch,
            "vy": valid_y,
            "vuv": valid_uv,
            "cut_before": cut_before,
            "want_on": want_on,
            "sigma": sigma,
            "alpha": alpha,
            "rgb_pad": {},
        })

        ready = []
        # Emit center frame once 2 future frames are buffered
        while len(self._buf) >= 5:
            ready.append(self._process_center(2))
            self._buf.pop(0)
        if len(self._buf) == 3 and self._buf[0]["idx"] == 0:
            ready.append(self._process_center(0))
        elif len(self._buf) == 4 and self._buf[0]["idx"] == 0:
            ready.append(self._process_center(1))
        return ready

    def flush(self):
        ready = []
        if not self._buf:
            return ready
        # Emit any frames not yet emitted (tail frames after last center=2)
        emitted_idxs = {r[0] for r in self.frame_log}
        for pos in range(len(self._buf)):
            if self._buf[pos]["idx"] not in emitted_idxs:
                ready.append(self._process_center(pos))
        self._buf.clear()
        self._t1_cache.clear()
        return ready

    def avg_sigma(self):
        sigmas = [s for _, s, a in self.frame_log if a > 1e-4 and s > 0.0]
        return float(sum(sigmas) / len(sigmas)) if sigmas else 0.0

    def denoise_still_rgb(self, rgb_batch, iso_val=None, valid_mask=None, still_scale=0.85):
        """
        Single-image spatial FastDVDnet denoiser for still JPG photos (full-res 4:4:4 RGB).
        - Reuses the exact same lamp-proof scene analyzer (ISO + P25(Y) + dark FlatNoise).
        - Uses a conservative `still_scale` (default 0.85x) sigma multiplier capped at MAX_SAFE_SIGMA.
        - Because all 5 input frames are identical, temp1(x, x, x, nmap) is identical across
          all 3 slots -> runs 1x temp1 + 1x temp2 (mathematically identical to [x]*5, ~2x faster).
        - Returns (out_rgb, used_ai, sigma_applied, p25, fn, status) where status is one of
          "applied", "skipped", or "oom".
        """
        import torch

        # Reset temporal hysteresis so each still photo is evaluated independently
        self._active = False
        self._sigma_ema = None
        self._alpha = 0.0

        with torch.no_grad():
            r = rgb_batch[:, 0:1].float()
            g = rgb_batch[:, 1:2].float()
            b = rgb_batch[:, 2:3].float()
            y_batch = 0.2126 * r + 0.7152 * g + 0.0722 * b
            _y_s, want_on, sigma_raw, _alpha, p25, fn = self._analyze_frame(y_batch, iso_val)
            del r, g, b, y_batch

            if not want_on or sigma_raw <= 0.0:
                return rgb_batch, False, 0.0, p25, fn, "skipped"

            sigma_still = max(4.5, min(MAX_SAFE_SIGMA, float(sigma_raw) * float(still_scale)))
            num_eyes = rgb_batch.shape[0]
            h_full = rgb_batch.shape[2]
            w_full = rgb_batch.shape[3]
            eyes_out = []

            try:
                for e in range(num_eyes):
                    rgb01 = (rgb_batch[e:e + 1].float().clamp(0.0, 255.0) * (1.0 / 255.0)).to(self.net_dtype)
                    x, px = self._pad_eye(rgb01)
                    nmap = torch.full(
                        (1, 1, x.shape[2], x.shape[3]),
                        sigma_still / 255.0,
                        dtype=self.net_dtype,
                        device=self.device,
                    )
                    if self.use_cuda:
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            x20 = self.net.temp1(x, x, x, nmap)
                            out_pad = self.net.temp2(x20, x20, x20, nmap)
                    else:
                        x20 = self.net.temp1(x, x, x, nmap)
                        out_pad = self.net.temp2(x20, x20, x20, nmap)

                    out_crop = out_pad[:, :, :h_full, px:px + w_full]
                    eyes_out.append((out_crop.float().clamp(0.0, 1.0) * 255.0).to(rgb_batch.dtype))
                    del rgb01, x, nmap, x20, out_pad, out_crop
            except RuntimeError as exc:
                is_oom = (
                    (hasattr(torch.cuda, "OutOfMemoryError") and isinstance(exc, torch.cuda.OutOfMemoryError))
                    or "out of memory" in str(exc).lower()
                )
                if is_oom:
                    eyes_out.clear()
                    if self.use_cuda:
                        torch.cuda.empty_cache()
                    return rgb_batch, False, 0.0, p25, fn, "oom"
                raise

            out_rgb = torch.cat(eyes_out, dim=0)
            out_rgb = (rgb_batch.float() * (1.0 - self.detail_blend) + out_rgb.float() * self.detail_blend).to(rgb_batch.dtype)
            if valid_mask is not None:
                out_rgb = torch.where(valid_mask, out_rgb, rgb_batch)
            return out_rgb, True, float(sigma_still), p25, fn, "applied"


def read_mp4_ai_denoise_map(mp4_path):
    """
    Pure-stdlib reader for moov/udta/bmdt rtype=10 (30 Hz FastDVDnet AI denoise log).
    Returns None when no rtype=10 records exist; otherwise returns:
        {"samples": [(sigma, alpha), ...], "active": int, "total": int, "avg_sigma": float}
    """
    import struct

    if not mp4_path or not os.path.isfile(mp4_path):
        return None
    bmdt_bytes = None
    try:
        file_size = os.path.getsize(mp4_path)
        with open(mp4_path, "rb") as f:
            def _scan(start, stop):
                nonlocal bmdt_bytes
                pos = start
                while pos + 8 <= stop and bmdt_bytes is None:
                    f.seek(pos)
                    hdr_raw = f.read(8)
                    if len(hdr_raw) < 8:
                        break
                    sz, btype = struct.unpack(">I4s", hdr_raw)
                    hdr = 8
                    if sz == 1:
                        ext = f.read(8)
                        if len(ext) < 8:
                            break
                        sz = struct.unpack(">Q", ext)[0]
                        hdr = 16
                    elif sz == 0:
                        sz = stop - pos
                    if sz < hdr:
                        break
                    box_end = min(pos + sz, stop)
                    if btype in (b"moov", b"udta"):
                        _scan(pos + hdr, box_end)
                    elif btype == b"bmdt":
                        plen = box_end - (pos + hdr)
                        if plen > 0:
                            f.seek(pos + hdr)
                            bmdt_bytes = f.read(plen)
                    pos = box_end

            _scan(0, file_size)
    except OSError:
        return None

    if not bmdt_bytes:
        return None

    recs = []
    pos = 0
    n = len(bmdt_bytes)
    while pos + 4 <= n:
        length, rtype, _rch = struct.unpack_from("<HBB", bmdt_bytes, pos)
        rec_end = pos + 2 + length
        if length < 2 or rec_end > n:
            break
        if rtype == 10 and length >= 18:
            ts_d, sig_d, alp_d = struct.unpack_from("<Q2f", bmdt_bytes, pos + 4)
            if ts_d < 10**12:
                recs.append((int(ts_d), float(sig_d), float(alp_d)))
        pos = rec_end

    if not recs:
        return None

    recs.sort(key=lambda r: r[0])
    samples = [(s, a) for _, s, a in recs]
    active_sigs = [s for s, a in samples if a > 1e-4 and s > 0.0]
    return {
        "samples": samples,
        "active": len(active_sigs),
        "total": len(samples),
        "avg_sigma": (float(sum(active_sigs) / len(active_sigs)) if active_sigs else 0.0),
    }
