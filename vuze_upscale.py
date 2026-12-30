"""
SPAN 2x AI upscaler module for Vuze XR CUDA Render (VOB/VHS & future modes).

Architecture: SPAN (Swift Parameter-free Attention Network) by Hongyuan Yu et al.
    https://github.com/hongyuanyu/SPAN (Apache License 2.0)

Default weights: 2xNomosUni_span_multijpg_ldl by Philip Hofmann (Phhofm)
    https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl (CC BY 4.0)

Model weights (~8.5 MB) are NOT bundled inside the executable; they are downloaded
on demand into the local `models/` directory only when 2x Upscale is enabled.

Zero top-level torch import so the GUI can query/download model status instantly.
Uses a pure-stdlib `.safetensors` reader so no extra pip dependency is required.
"""

import os
import json
import time
import struct
import urllib.request

SPAN_MODEL_FILENAME = "2xNomosUni_span_multijpg_ldl.safetensors"
SPAN_MIN_BYTES = 8_000_000
SPAN_URLS = (
    "https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl/resolve/main/2xNomosUni_span_multijpg_ldl.safetensors",
    "https://github.com/Phhofm/models/releases/download/2xNomosUni_span_multijpg_ldl/2xNomosUni_span_multijpg_ldl.safetensors",
)


def get_app_dir():
    env_dir = os.environ.get("VUZE_APP_DIR")
    if env_dir:
        return env_dir
    return os.path.dirname(os.path.abspath(__file__))


def get_models_dir():
    return os.path.join(get_app_dir(), "models")


def get_span_model_path(model_path=None):
    if model_path:
        return model_path
    return os.path.join(get_models_dir(), SPAN_MODEL_FILENAME)


def is_span_model_installed(model_path=None):
    p = get_span_model_path(model_path)
    try:
        return os.path.isfile(p) and os.path.getsize(p) >= SPAN_MIN_BYTES
    except OSError:
        return False


def ensure_span_model(model_path=None, progress_cb=None, cancel_event=None):
    """Ensure SPAN 2x weights exist locally, downloading atomically on demand."""
    dst = get_span_model_path(model_path)
    if is_span_model_installed(dst):
        return dst

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    last_err = None

    for url in SPAN_URLS:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
            req = urllib.request.Request(url, headers={"User-Agent": "VuzeXrCudaRender/1.5"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_cb_t = 0.0
                if progress_cb is not None:
                    progress_cb(0, total)
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("SPAN 2x model download cancelled.")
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
            if actual < SPAN_MIN_BYTES:
                raise RuntimeError(f"Downloaded file too small ({actual} bytes < {SPAN_MIN_BYTES}).")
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

    raise RuntimeError(f"Failed to download SPAN 2x model weights: {last_err}")


def _load_safetensors(path):
    """Minimal pure-stdlib safetensors loader returning {key: torch.Tensor}."""
    import torch

    dtype_map = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "F64": torch.float64,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
    }
    with open(path, "rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) < 8:
            raise RuntimeError(f"Invalid safetensors file: {path}")
        hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_offset = 8 + hdr_len
        raw = bytearray(f.read())

    mv = memoryview(raw)
    tensors = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        dt_str = meta["dtype"]
        if dt_str not in dtype_map:
            raise RuntimeError(f"Unsupported safetensors dtype {dt_str!r} for key {k!r}")
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        if end < start or end > len(mv):
            raise RuntimeError(f"Corrupt tensor bounds for {k!r} in {path}")
        if end == start:
            tensors[k] = torch.empty(shape, dtype=dtype_map[dt_str])
        else:
            t = torch.frombuffer(mv[start:end], dtype=dtype_map[dt_str]).reshape(shape).clone()
            tensors[k] = t
    return tensors


def _build_span_net():
    """Define official hongyuanyu/SPAN architecture with one-shot fused eval_conv."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Conv3XC(nn.Module):
        def __init__(self, c_in, c_out, gain1=1, gain2=0, s=1, bias=True, relu=False):
            super().__init__()
            self.stride = s
            self.has_relu = relu
            self.sk = nn.Conv2d(c_in, c_out, kernel_size=1, padding=0, stride=s, bias=bias)
            self.conv = nn.Sequential(
                nn.Conv2d(c_in, c_in * gain1, kernel_size=1, padding=0, bias=bias),
                nn.Conv2d(c_in * gain1, c_out * gain1, kernel_size=3, stride=s, padding=0, bias=bias),
                nn.Conv2d(c_out * gain1, c_out, kernel_size=1, padding=0, bias=bias),
            )
            self.eval_conv = nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, stride=s, bias=bias)
            self.eval_conv.weight.requires_grad = False
            self.eval_conv.bias.requires_grad = False
            self.update_params()

        def update_params(self):
            w1 = self.conv[0].weight.data.detach()
            b1 = self.conv[0].bias.data.detach()
            w2 = self.conv[1].weight.data.detach()
            b2 = self.conv[1].bias.data.detach()
            w3 = self.conv[2].weight.data.detach()
            b3 = self.conv[2].bias.data.detach()

            w = F.conv2d(w1.flip(2, 3).permute(1, 0, 2, 3), w2, padding=2, stride=1).flip(2, 3).permute(1, 0, 2, 3)
            b = (w2 * b1.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b2

            wc = F.conv2d(w.flip(2, 3).permute(1, 0, 2, 3), w3, padding=0, stride=1).flip(2, 3).permute(1, 0, 2, 3)
            bc = (w3 * b.reshape(1, -1, 1, 1)).sum((1, 2, 3)) + b3

            sk_w = F.pad(self.sk.weight.data.detach(), (1, 1, 1, 1))
            sk_b = self.sk.bias.data.detach()
            self.eval_conv.weight.data.copy_(wc + sk_w)
            self.eval_conv.bias.data.copy_(bc + sk_b)

        def forward(self, x):
            if self.training:
                x_pad = F.pad(x, (1, 1, 1, 1), "constant", 0)
                out = self.conv(x_pad) + self.sk(x)
            else:
                # eval_conv is pre-fused once after load_state_dict for fast inference
                out = self.eval_conv(x)
            if self.has_relu:
                out = F.leaky_relu(out, negative_slope=0.05)
            return out

    class SPAB(nn.Module):
        def __init__(self, in_channels, mid_channels=None, out_channels=None, bias=False):
            super().__init__()
            if mid_channels is None:
                mid_channels = in_channels
            if out_channels is None:
                out_channels = in_channels
            self.c1_r = Conv3XC(in_channels, mid_channels, gain1=2, s=1)
            self.c2_r = Conv3XC(mid_channels, mid_channels, gain1=2, s=1)
            self.c3_r = Conv3XC(mid_channels, out_channels, gain1=2, s=1)
            self.act1 = nn.SiLU(inplace=True)

        def forward(self, x):
            out1 = self.c1_r(x)
            out1_act = self.act1(out1)
            out2 = self.c2_r(out1_act)
            out2_act = self.act1(out2)
            out3 = self.c3_r(out2_act)
            sim_att = torch.sigmoid(out3) - 0.5
            out = (out3 + x) * sim_att
            return out, out1, sim_att

    class SPAN(nn.Module):
        def __init__(
            self,
            num_in_ch=3,
            num_out_ch=3,
            feature_channels=48,
            upscale=2,
            bias=True,
            norm=True,
            img_range=255.0,
            rgb_mean=(0.4488, 0.4371, 0.4040),
        ):
            super().__init__()
            self.img_range = float(img_range)
            self.register_buffer("mean", torch.tensor(rgb_mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
            if not norm:
                self.register_buffer("no_norm", torch.zeros(1))
            else:
                self.no_norm = None

            self.conv_1 = Conv3XC(num_in_ch, feature_channels, gain1=2, s=1)
            self.block_1 = SPAB(feature_channels, bias=bias)
            self.block_2 = SPAB(feature_channels, bias=bias)
            self.block_3 = SPAB(feature_channels, bias=bias)
            self.block_4 = SPAB(feature_channels, bias=bias)
            self.block_5 = SPAB(feature_channels, bias=bias)
            self.block_6 = SPAB(feature_channels, bias=bias)
            self.conv_cat = nn.Conv2d(feature_channels * 4, feature_channels, kernel_size=1, padding=0, bias=True)
            self.conv_2 = Conv3XC(feature_channels, feature_channels, gain1=2, s=1)
            self.upsampler = nn.Sequential(
                nn.Conv2d(feature_channels, num_out_ch * (upscale ** 2), kernel_size=3, padding=1, bias=True),
                nn.PixelShuffle(upscale),
            )

        def fuse_eval(self):
            for m in self.modules():
                if isinstance(m, Conv3XC):
                    m.update_params()

        def forward(self, x):
            if self.no_norm is None:
                mean = self.mean.type_as(x)
                x = (x - mean) * self.img_range
            out_feature = self.conv_1(x)
            out_b1, _, _ = self.block_1(out_feature)
            out_b2, _, _ = self.block_2(out_b1)
            out_b3, _, _ = self.block_3(out_b2)
            out_b4, _, _ = self.block_4(out_b3)
            out_b5, _, _ = self.block_5(out_b4)
            out_b6, out_b5_2, _ = self.block_6(out_b5)
            out_b6 = self.conv_2(out_b6)
            out = self.conv_cat(torch.cat([out_feature, out_b6, out_b1, out_b5_2], dim=1))
            return self.upsampler(out)

    return SPAN


class SpanUpscaler:
    """Fast pure-PyTorch SPAN 2x GPU upscaler (no tiling needed for SD/HD sources)."""

    def __init__(self, device, model_path=None):
        import math
        import torch

        self.device = torch.device(device)
        self.use_cuda = (self.device.type == "cuda")
        self.net_dtype = torch.float16 if self.use_cuda else torch.float32

        weights_path = ensure_span_model(model_path)
        if weights_path.lower().endswith(".safetensors"):
            state = _load_safetensors(weights_path)
        else:
            try:
                state = torch.load(weights_path, map_location="cpu", weights_only=True)
            except Exception:
                state = torch.load(weights_path, map_location="cpu", weights_only=False)
            if isinstance(state, dict):
                for key in ("params_ema", "params", "state_dict"):
                    if key in state and isinstance(state[key], dict):
                        state = state[key]
                        break
        state = {k.replace("module.", ""): v for k, v in state.items()}

        in_ch = int(state["conv_1.sk.weight"].shape[1])
        feat_ch = int(state["conv_1.sk.weight"].shape[0])
        up_out = int(state["upsampler.0.weight"].shape[0])
        upscale = int(round(math.sqrt(up_out / max(in_ch, 1))))
        if upscale * upscale * in_ch != up_out:
            raise RuntimeError(f"Unsupported SPAN upsampler output channels: {up_out} for in_ch={in_ch}")
        norm = ("no_norm" not in state)

        SPAN = _build_span_net()
        net = SPAN(
            num_in_ch=in_ch,
            num_out_ch=in_ch,
            feature_channels=feat_ch,
            upscale=upscale,
            bias=True,
            norm=norm,
            img_range=255.0,
            rgb_mean=(0.4488, 0.4371, 0.4040),
        )
        missing, _ = net.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"SPAN weight mismatch — missing keys: {missing[:10]}")
        net.fuse_eval()

        if self.use_cuda:
            torch.backends.cudnn.benchmark = True
            net = net.to(self.device).half().eval()
        else:
            net = net.to(self.device).float().eval()

        self.net = net
        self.upscale = upscale
        self.scale = upscale

    def upscale_rgb01(self, rgb01, out_dtype=None):
        """Upscale [B, 3, H, W] float tensor in [0, 1] -> [B, 3, 2H, 2W] in [0, 1]."""
        import torch

        with torch.no_grad():
            x = rgb01.clamp(0.0, 1.0).to(self.net_dtype)
            if self.use_cuda:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = self.net(x)
            else:
                out = self.net(x)
            target_dtype = out_dtype if out_dtype is not None else self.net_dtype
            return out.clamp(0.0, 1.0).to(target_dtype)

    def upscale_yuv(self, y_batch, uv_batch, out_wh=None, src_bt601=False):
        """
        Upscale Y [B,1,H,W] & UV [B,2,H/2,W/2] via SPAN 2x, optionally resize to out_wh=(W, H),
        and output BT.709 4:2:0 (out_y, out_uv) in y_batch.dtype.
        """
        import torch
        import torch.nn.functional as F

        out_dtype = y_batch.dtype
        work_dtype = self.net_dtype
        with torch.no_grad():
            yf = y_batch.to(work_dtype)
            uv_up = F.interpolate(
                uv_batch.to(work_dtype) - 128.0,
                size=(yf.shape[2], yf.shape[3]),
                mode="bilinear",
                align_corners=False,
            )
            u = uv_up[:, 0:1]
            v = uv_up[:, 1:2]
            if src_bt601:
                yn = (yf - 16.0) * (1.0 / 219.0)
                un = u * (1.0 / 224.0)
                vn = v * (1.0 / 224.0)
                r = yn + 1.402 * vn
                g = yn - 0.344136 * un - 0.714136 * vn
                b = yn + 1.772 * un
                rgb01 = torch.cat((r, g, b), dim=1).clamp(0.0, 1.0)
            else:
                r = yf + 1.5748 * v
                g = yf - 0.187324 * u - 0.468124 * v
                b = yf + 1.8556 * u
                rgb01 = (torch.cat((r, g, b), dim=1).clamp(0.0, 255.0) * (1.0 / 255.0))

            up01 = self.upscale_rgb01(rgb01, out_dtype=work_dtype)
            if out_wh is not None:
                ow, oh = int(out_wh[0]), int(out_wh[1])
                if up01.shape[3] != ow or up01.shape[2] != oh:
                    rmode = "bilinear" if self.device.type == "mps" else "bicubic"
                    up01 = F.interpolate(up01, size=(oh, ow), mode=rmode, align_corners=False).clamp(0.0, 1.0)

            r2, g2, b2 = up01[:, 0:1], up01[:, 1:2], up01[:, 2:3]
            if src_bt601:
                # Encode to BT.709 TV range (16..235 / 16..240)
                y7 = 0.2126 * r2 + 0.7152 * g2 + 0.0722 * b2
                out_y = (16.0 + 219.0 * y7).clamp(0.0, 255.0)
                out_u = 128.0 + 224.0 * ((b2 - y7) / 1.8556)
                out_v = 128.0 + 224.0 * ((r2 - y7) / 1.5748)
                out_uv = F.avg_pool2d(torch.cat((out_u, out_v), dim=1), 2, stride=2).clamp(0.0, 255.0)
            else:
                rgb255 = up01 * 255.0
                r2, g2, b2 = rgb255[:, 0:1], rgb255[:, 1:2], rgb255[:, 2:3]
                out_y = (0.2126 * r2 + 0.7152 * g2 + 0.0722 * b2).clamp(0.0, 255.0)
                out_u = (b2 - out_y) / 1.8556 + 128.0
                out_v = (r2 - out_y) / 1.5748 + 128.0
                out_uv = F.avg_pool2d(torch.cat((out_u, out_v), dim=1), 2, stride=2).clamp(0.0, 255.0)

            return out_y.to(out_dtype), out_uv.to(out_dtype)
