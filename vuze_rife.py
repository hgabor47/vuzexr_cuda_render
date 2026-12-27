"""
RIFE v4.25 pure-PyTorch 2x FPS frame interpolation module for Vuze XR CUDA Render.

Based on Practical-RIFE v4.25 (IFNet_HDv3 / warplayer) by Zhewei Huang (hzwer)
and contributors, licensed under the MIT License:
    https://github.com/hzwer/Practical-RIFE

Model weights are NOT bundled inside the executable; they are downloaded on demand
into the local `models/` directory only when the user enables 2x FPS interpolation.

No top-level torch import so the GUI can query/download model status instantaneously.
"""

import os
import time
import urllib.request

RIFE_MODEL_FILENAME = "rife_v4.25_flownet.pkl"
RIFE_MIN_BYTES = 20_000_000
RIFE_URLS = (
    "https://huggingface.co/gpanaretou/practical-rife-interpolation/resolve/main/train_log/flownet.pkl",
    "https://huggingface.co/Upsampler/rife-4-25/resolve/main/flownet.pkl",
)


def get_app_dir():
    env_dir = os.environ.get("VUZE_APP_DIR")
    if env_dir:
        return env_dir
    return os.path.dirname(os.path.abspath(__file__))


def get_models_dir():
    return os.path.join(get_app_dir(), "models")


def get_rife_model_path(model_path=None):
    if model_path:
        return model_path
    return os.path.join(get_models_dir(), RIFE_MODEL_FILENAME)


def is_rife_model_installed(model_path=None):
    p = get_rife_model_path(model_path)
    try:
        return os.path.isfile(p) and os.path.getsize(p) >= RIFE_MIN_BYTES
    except OSError:
        return False


def ensure_rife_model(model_path=None, progress_cb=None, cancel_event=None):
    """Ensure RIFE v4.25 weights exist locally, downloading atomically on demand."""
    dst = get_rife_model_path(model_path)
    if is_rife_model_installed(dst):
        return dst

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    last_err = None

    for url in RIFE_URLS:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "VuzeXrCudaRender/1.3"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_cb_t = 0.0
                if progress_cb is not None:
                    progress_cb(0, total)
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("RIFE model download cancelled.")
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
            if actual < RIFE_MIN_BYTES:
                raise RuntimeError(f"Downloaded file too small ({actual} bytes < {RIFE_MIN_BYTES}).")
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

    raise RuntimeError(f"Failed to download RIFE v4.25 model weights: {last_err}")


def _build_rife_v425_net():
    """Define and return Practical-RIFE v4.25 IFNet class (lazy torch import)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _conv(in_planes, out_planes, kernel_size=3, stride=1, padding=1, dilation=1):
        return nn.Sequential(
            nn.Conv2d(
                in_planes, out_planes, kernel_size=kernel_size,
                stride=stride, padding=padding, dilation=dilation, bias=True,
            ),
            nn.LeakyReLU(0.2, True),
        )

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn0 = nn.Conv2d(3, 16, 3, 2, 1)
            self.cnn1 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn2 = nn.Conv2d(16, 16, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(16, 4, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            x = self.relu(self.cnn0(x))
            x = self.relu(self.cnn1(x))
            x = self.relu(self.cnn2(x))
            return self.cnn3(x)

    class ResConv(nn.Module):
        def __init__(self, c, dilation=1):
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x):
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        def __init__(self, in_planes, c=64):
            super().__init__()
            self.conv0 = nn.Sequential(
                _conv(in_planes, c // 2, 3, 2, 1),
                _conv(c // 2, c, 3, 2, 1),
            )
            self.convblock = nn.Sequential(
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
            )
            self.lastconv = nn.Sequential(
                nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1),
                nn.PixelShuffle(2),
            )

        def forward(self, x, flow=None, scale=1.0):
            if scale != 1.0:
                x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                if scale != 1.0:
                    flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
                x = torch.cat((x, flow), 1)
            feat = self.conv0(x)
            feat = self.convblock(feat)
            tmp = self.lastconv(feat)
            if scale != 1.0:
                tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
            flow_out = tmp[:, :4] * scale
            mask_out = tmp[:, 4:5]
            feat_out = tmp[:, 5:]
            return flow_out, mask_out, feat_out

    class IFNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.block0 = IFBlock(7 + 8, c=192)
            self.block1 = IFBlock(8 + 4 + 8 + 8, c=128)
            self.block2 = IFBlock(8 + 4 + 8 + 8, c=96)
            self.block3 = IFBlock(8 + 4 + 8 + 8, c=64)
            self.block4 = IFBlock(8 + 4 + 8 + 8, c=32)
            self.encode = Head()
            self._grid_cache = {}

        def _warp(self, ten_input, ten_flow, circular_x=False):
            return _warp_2d(ten_input, ten_flow, circular_x=circular_x, grid_cache=self._grid_cache)

        def encode_feat(self, img):
            return self.encode(img[:, :3])

        def forward_flow(self, img0, img1, f0, f1, timestep=0.5, scale_list=(16, 8, 4, 2, 1)):
            ts = torch.full(
                (img0.shape[0], 1, img0.shape[2], img0.shape[3]),
                float(timestep),
                dtype=img0.dtype,
                device=img0.device,
            )
            warped_img0 = img0
            warped_img1 = img1
            flow = None
            mask = None
            feat = None
            blocks = (self.block0, self.block1, self.block2, self.block3, self.block4)
            for i, blk in enumerate(blocks):
                sc = float(scale_list[i])
                if flow is None:
                    flow, mask, feat = blk(
                        torch.cat((img0[:, :3], img1[:, :3], f0, f1, ts), 1),
                        None,
                        scale=sc,
                    )
                else:
                    wf0 = self._warp(f0, flow[:, :2])
                    wf1 = self._warp(f1, flow[:, 2:4])
                    fd, mask, feat = blk(
                        torch.cat((warped_img0[:, :3], warped_img1[:, :3], wf0, wf1, ts, mask, feat), 1),
                        flow,
                        scale=sc,
                    )
                    flow = flow + fd
                if i < 4:
                    warped_img0 = self._warp(img0, flow[:, :2])
                    warped_img1 = self._warp(img1, flow[:, 2:4])
            return flow, torch.sigmoid(mask)

    return IFNet


def _warp_2d(ten_input, ten_flow, circular_x=False, grid_cache=None):
    """
    FP32-coordinate bilinear warp safe for 5.7K FP16 tensors.
    When circular_x=True (360° equirectangular), horizontally wraps coordinates mod W
    and appends column 0 to the right so interpolation across ±180° is seamless.
    """
    import torch
    import torch.nn.functional as F

    b, _, h, w = ten_input.shape
    dev = ten_flow.device
    orig_dtype = ten_input.dtype

    if circular_x:
        inp = torch.cat((ten_input, ten_input[..., :1]), dim=-1).float()
        flow_f = ten_flow.float()
        key = ("circ", str(dev), b, h, w)
        if grid_cache is None or key not in grid_cache:
            xs = torch.arange(w, device=dev, dtype=torch.float32).view(1, 1, w).expand(b, h, w)
            ys = torch.linspace(-1.0, 1.0, h, device=dev, dtype=torch.float32).view(1, h, 1).expand(b, h, w)
            val = (xs, ys)
            if grid_cache is not None:
                grid_cache[key] = val
        else:
            xs, ys = grid_cache[key]
        x_mod = torch.remainder(xs + flow_f[:, 0], float(w))
        x_norm = (x_mod / float(w)) * 2.0 - 1.0
        y_norm = ys + flow_f[:, 1] / ((h - 1.0) / 2.0)
        g = torch.stack((x_norm, y_norm), dim=-1)
        out = F.grid_sample(inp, g, mode="bilinear", padding_mode="border", align_corners=True)
        return out.to(orig_dtype)

    inp = ten_input.float()
    flow_f = ten_flow.float()
    key = ("std", str(dev), b, h, w)
    if grid_cache is None or key not in grid_cache:
        ten_h = torch.linspace(-1.0, 1.0, w, device=dev, dtype=torch.float32).view(1, 1, 1, w).expand(b, -1, h, -1)
        ten_v = torch.linspace(-1.0, 1.0, h, device=dev, dtype=torch.float32).view(1, 1, h, 1).expand(b, -1, -1, w)
        base = torch.cat((ten_h, ten_v), 1)
        if grid_cache is not None:
            grid_cache[key] = base
    else:
        base = grid_cache[key]
    flow_norm = torch.cat(
        (
            flow_f[:, 0:1] / ((w - 1.0) / 2.0),
            flow_f[:, 1:2] / ((h - 1.0) / 2.0),
        ),
        1,
    )
    g = (base + flow_norm).permute(0, 2, 3, 1)
    out = F.grid_sample(inp, g, mode="bilinear", padding_mode="border", align_corners=True)
    return out.to(orig_dtype)


class RifeInterpolator:
    """
    Stateful 2x FPS interpolator wrapping Practical-RIFE v4.25.
    - 3D 180° SBS: processes left and right eyes as a [2, 3, H, W] batch (no seam bleed)
      and makes ONE joint binocular scene-cut decision across both eyes simultaneously.
    - 2D 360° mono: applies circular horizontal padding for network inference and exact
      modulo-W circular warping at full resolution so the ±180° seam stays seamless.
    """

    def __init__(
        self,
        device,
        is_360=False,
        flow_scale=0.5,
        cut_thresh=0.20,
        static_thresh=0.0015,
        model_path=None,
    ):
        import torch

        self.device = torch.device(device)
        self.use_cuda = (self.device.type == "cuda")
        self.is_360 = bool(is_360)
        self.flow_scale = float(flow_scale)
        self.net_scale = 0.25 if self.flow_scale < 0.49 else 0.5
        self.cut_thresh = float(cut_thresh)
        self.static_thresh = float(static_thresh)
        self.pad_x_360 = 64 if self.is_360 else 0
        self.net_dtype = torch.float16 if self.use_cuda else torch.float32

        weights_path = ensure_rife_model(model_path)
        IFNet = _build_rife_v425_net()
        net = IFNet()

        try:
            state = torch.load(weights_path, map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(weights_path, map_location="cpu", weights_only=False)
        cleaned = {k.replace("module.", ""): v for k, v in state.items()}
        missing, _ = net.load_state_dict(cleaned, strict=False)
        if missing:
            raise RuntimeError(f"RIFE v4.25 weight mismatch — missing keys: {missing[:10]}")

        if self.use_cuda:
            torch.backends.cudnn.benchmark = True
            net = net.to(self.device).half().eval()
        else:
            net = net.to(self.device).float().eval()

        self.net = net
        self.warp_grid_cache = {}
        self.prev_y = None
        self.prev_uv = None
        self.prev_rgb_half = None
        self.prev_rgb_pad = None
        self.prev_feat = None
        self._in_hw = None

        self.interp_count = 0
        self.cut_count = 0
        self.static_count = 0

    @staticmethod
    def _yuv_to_rgb01_half(y, uv):
        """Convert Y [B,1,H,W] (0..255) & UV [B,2,H/2,W/2] (0..255) to RGB [B,3,H/2,W/2] (0..1)."""
        import torch
        import torch.nn.functional as F

        y2 = F.avg_pool2d(y.float(), 2, stride=2)
        u = uv[:, 0:1].float() - 128.0
        v = uv[:, 1:2].float() - 128.0
        r = y2 + 1.5748 * v
        g = y2 - 0.187324 * u - 0.468124 * v
        b = y2 + 1.8556 * u
        return torch.cat((r, g, b), dim=1).clamp(0.0, 255.0) * (1.0 / 255.0)

    def _prepare_net_input(self, rgb_half):
        import torch
        import torch.nn.functional as F

        x = rgb_half
        if self.net_scale < 0.49:
            x = F.interpolate(x, scale_factor=0.5, mode="area")
        h_in, w_in = x.shape[2], x.shape[3]
        self._in_hw = (h_in, w_in)

        if self.pad_x_360 > 0:
            px = min(self.pad_x_360, w_in)
            x = torch.cat((x[..., -px:], x, x[..., :px]), dim=-1)
        else:
            px = 0

        pad_r = (-x.shape[3]) % 64
        pad_b = (-x.shape[2]) % 64
        if pad_r or pad_b:
            x = F.pad(x, (0, pad_r, 0, pad_b), mode="replicate")
        return x.to(self.net_dtype), px

    def _encode(self, rgb_pad):
        import torch

        if self.use_cuda:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return self.net.encode_feat(rgb_pad)
        return self.net.encode_feat(rgb_pad)

    def prime(self, y, uv):
        """Cache frame 0 before stepping through frames 1..N-1."""
        import torch

        with torch.no_grad():
            rgb_half = self._yuv_to_rgb01_half(y, uv)
            rgb_pad, _ = self._prepare_net_input(rgb_half)
            feat = self._encode(rgb_pad)
            self.prev_y = y
            self.prev_uv = uv
            self.prev_rgb_half = rgb_half
            self.prev_rgb_pad = rgb_pad
            self.prev_feat = feat

    def step(self, y_cur, uv_cur):
        """
        Compute the midpoint frame (t=0.5) between cached previous frame and (y_cur, uv_cur).
        Returns (mid_y, mid_uv) with the same shape and dtype as (y_cur, uv_cur).
        """
        import torch
        import torch.nn.functional as F

        if self.prev_y is None:
            self.prime(y_cur, uv_cur)
            return y_cur, uv_cur

        with torch.no_grad():
            rgb_half_cur = self._yuv_to_rgb01_half(y_cur, uv_cur)
            # Joint binocular decision: for [2, 3, H/2, W/2] SBS, this is strictly 0.5 * (MAD_L + MAD_R).
            mad = float((rgb_half_cur - self.prev_rgb_half).abs().mean().item())

            if mad < self.static_thresh:
                self.static_count += 1
                mid_y, mid_uv = self.prev_y, self.prev_uv
                self.prev_y = y_cur
                self.prev_uv = uv_cur
                self.prev_rgb_half = rgb_half_cur
                return mid_y, mid_uv

            rgb_pad_cur, px = self._prepare_net_input(rgb_half_cur)
            feat_cur = self._encode(rgb_pad_cur)

            if mad >= self.cut_thresh:
                self.cut_count += 1
                mid_y, mid_uv = self.prev_y, self.prev_uv
                self.prev_y = y_cur
                self.prev_uv = uv_cur
                self.prev_rgb_half = rgb_half_cur
                self.prev_rgb_pad = rgb_pad_cur
                self.prev_feat = feat_cur
                return mid_y, mid_uv

            if self.use_cuda:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    flow_pad, mask_pad = self.net.forward_flow(
                        self.prev_rgb_pad,
                        rgb_pad_cur,
                        self.prev_feat,
                        feat_cur,
                        timestep=0.5,
                        scale_list=(16, 8, 4, 2, 1),
                    )
            else:
                flow_pad, mask_pad = self.net.forward_flow(
                    self.prev_rgb_pad,
                    rgb_pad_cur,
                    self.prev_feat,
                    feat_cur,
                    timestep=0.5,
                    scale_list=(16, 8, 4, 2, 1),
                )

            h_in, w_in = self._in_hw
            flow_in = flow_pad[:, :, :h_in, px:px + w_in].float()
            mask_in = mask_pad[:, :, :h_in, px:px + w_in].float()

            h_full, w_full = y_cur.shape[2], y_cur.shape[3]
            h_uv, w_uv = uv_cur.shape[2], uv_cur.shape[3]

            # Warp UV at half resolution
            if (h_in, w_in) != (h_uv, w_uv):
                sx_uv = float(w_uv) / float(w_in)
                sy_uv = float(h_uv) / float(h_in)
                flow_uv = F.interpolate(flow_in, size=(h_uv, w_uv), mode="bilinear", align_corners=False)
                flow_uv = torch.cat(
                    (
                        flow_uv[:, 0:1] * sx_uv,
                        flow_uv[:, 1:2] * sy_uv,
                        flow_uv[:, 2:3] * sx_uv,
                        flow_uv[:, 3:4] * sy_uv,
                    ),
                    dim=1,
                )
                mask_uv = F.interpolate(mask_in, size=(h_uv, w_uv), mode="bilinear", align_corners=False)
            else:
                flow_uv = flow_in
                mask_uv = mask_in

            w_uv0 = _warp_2d(self.prev_uv.float(), flow_uv[:, :2], circular_x=self.is_360, grid_cache=self.warp_grid_cache)
            w_uv1 = _warp_2d(uv_cur.float(), flow_uv[:, 2:4], circular_x=self.is_360, grid_cache=self.warp_grid_cache)
            mid_uv = (w_uv0 * mask_uv + w_uv1 * (1.0 - mask_uv)).to(uv_cur.dtype)

            # Warp Y at full resolution
            sx_y = float(w_full) / float(w_in)
            sy_y = float(h_full) / float(h_in)
            flow_y = F.interpolate(flow_in, size=(h_full, w_full), mode="bilinear", align_corners=False)
            flow_y = torch.cat(
                (
                    flow_y[:, 0:1] * sx_y,
                    flow_y[:, 1:2] * sy_y,
                    flow_y[:, 2:3] * sx_y,
                    flow_y[:, 3:4] * sy_y,
                ),
                dim=1,
            )
            mask_y = F.interpolate(mask_in, size=(h_full, w_full), mode="bilinear", align_corners=False)

            w_y0 = _warp_2d(self.prev_y.float(), flow_y[:, :2], circular_x=self.is_360, grid_cache=self.warp_grid_cache)
            w_y1 = _warp_2d(y_cur.float(), flow_y[:, 2:4], circular_x=self.is_360, grid_cache=self.warp_grid_cache)
            mid_y = (w_y0 * mask_y + w_y1 * (1.0 - mask_y)).to(y_cur.dtype)

            self.interp_count += 1
            self.prev_y = y_cur
            self.prev_uv = uv_cur
            self.prev_rgb_half = rgb_half_cur
            self.prev_rgb_pad = rgb_pad_cur
            self.prev_feat = feat_cur
            return mid_y, mid_uv
