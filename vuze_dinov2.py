"""
DINOv2-small (ViT-S/14) visual similarity matcher for Vuze XR CUDA Render.

Used ONLY to anchor contiguous unset (<2015, reset RTC clock) file blocks to the
matching real-date boundary neighbor (left vs right) when browsing a folder.
Runs on CPU by default (0 MB GPU VRAM) and processes only a handful of
224x224 boundary crops per block.

Architecture & weights: DINOv2 ViT-S/14 by Meta Platforms, Inc. (Meta AI Research)
    https://github.com/facebookresearch/dinov2 (Apache License 2.0)

Model weights (~84 MB) are NOT bundled inside the executable; they are downloaded
on demand into the local `models/` directory only when a folder contains an
ambiguous unset (<2015) timestamp block.

Zero top-level torch import so the GUI starts instantly.
"""

import gc
import os
import json
import time
import subprocess
import urllib.request

DINOV2_MODEL_FILENAME = "dinov2_vits14_pretrain.pth"
DINOV2_MIN_BYTES = 80_000_000
DINOV2_URLS = (
    "https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth",
)

MATCH_THRESHOLD = 0.55
MATCH_MARGIN = 0.12


def get_app_dir():
    env_dir = os.environ.get("VUZE_APP_DIR")
    if env_dir:
        return env_dir
    return os.path.dirname(os.path.abspath(__file__))


def get_models_dir():
    return os.path.join(get_app_dir(), "models")


def get_dinov2_model_path(model_path=None):
    if model_path:
        return model_path
    return os.path.join(get_models_dir(), DINOV2_MODEL_FILENAME)


def is_dinov2_model_installed(model_path=None):
    p = get_dinov2_model_path(model_path)
    try:
        return os.path.isfile(p) and os.path.getsize(p) >= DINOV2_MIN_BYTES
    except OSError:
        return False


def ensure_dinov2_model(model_path=None, progress_cb=None, cancel_event=None):
    """Ensure DINOv2-small weights exist locally, downloading atomically on demand."""
    dst = get_dinov2_model_path(model_path)
    if is_dinov2_model_installed(dst):
        return dst

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    last_err = None

    for url in DINOV2_URLS:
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
                        raise InterruptedError("DINOv2-small model download cancelled.")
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
            if actual < DINOV2_MIN_BYTES:
                raise RuntimeError(f"Downloaded file too small ({actual} bytes < {DINOV2_MIN_BYTES}).")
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

    raise RuntimeError(f"Failed to download DINOv2-small weights: {last_err}")


def _probe_video_wh(path):
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-of", "json",
        path,
    ]
    data = json.loads(subprocess.check_output(cmd, text=True, timeout=15))
    s = data["streams"][0]
    return int(s["width"]), int(s["height"])


def _extract_rgb_224(path, vf, stream_idx=0):
    import numpy as np

    cmd = [
        "ffmpeg", "-v", "error",
        "-i", path,
        "-map", f"0:v:{stream_idx}",
        "-vf", vf,
        "-vframes", "1",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    raw = subprocess.check_output(cmd, timeout=20)
    expected = 224 * 224 * 3
    if len(raw) < expected:
        raise RuntimeError(f"FFmpeg returned too few bytes for {path} ({len(raw)} < {expected})")
    return np.frombuffer(raw[:expected], dtype=np.uint8).reshape(224, 224, 3).copy()


def _find_jp2_sibling(path):
    base, ext = os.path.splitext(path)
    if ext.lower() not in (".jpg", ".jpeg"):
        return None
    for cand_ext in (".JP2", ".jp2"):
        cand = base + cand_ext
        if os.path.isfile(cand):
            return cand
    return None


def extract_boundary_crops_224(path):
    """Extract 1-2 normalized 224x224 RGB uint8 crops suitable for cross-format scene matching."""
    w, h = _probe_video_wh(path)
    crops = []
    if abs(w - h) <= 16:
        # Vuze XR RAW fisheye (JPG/JP2/MP4 stream): center 66% removes dark circular corners
        crops.append(_extract_rgb_224(path, "crop=iw*0.66:ih*0.66,scale=224:224:flags=bilinear", stream_idx=0))
        jp2 = _find_jp2_sibling(path)
        if jp2:
            try:
                crops.append(_extract_rgb_224(jp2, "crop=iw*0.66:ih*0.66,scale=224:224:flags=bilinear", stream_idx=0))
            except Exception:
                pass
    elif w >= 1.8 * h:
        # Wide 2:1 (stitched 180 SBS or 360 equirectangular)
        # Left eye center (matches 180 SBS left eye directly)
        crops.append(_extract_rgb_224(path, "crop=iw*0.375:ih*0.75:iw*0.0625:ih*0.125,scale=224:224:flags=bilinear"))
        # Center region (matches 360 equirectangular front camera directly)
        crops.append(_extract_rgb_224(path, "crop=iw*0.375:ih*0.75:iw*0.3125:ih*0.125,scale=224:224:flags=bilinear"))
    else:
        crops.append(_extract_rgb_224(path, "scale=224:224:force_original_aspect_ratio=increase,crop=224:224"))
    return crops


def _build_dinov2_vits14(torch, nn, F):
    """Pure-PyTorch ViT-S/14 architecture matching Meta's dinov2_vits14_pretrain.pth keys."""

    class PatchEmbed(nn.Module):
        def __init__(self, embed_dim=384, patch_size=14):
            super().__init__()
            self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

        def forward(self, x):
            return self.proj(x).flatten(2).transpose(1, 2)

    class LayerScale(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.gamma = nn.Parameter(torch.ones(dim))

        def forward(self, x):
            return x * self.gamma

    class Attention(nn.Module):
        def __init__(self, dim=384, num_heads=6):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.qkv = nn.Linear(dim, dim * 3, bias=True)
            self.proj = nn.Linear(dim, dim, bias=True)

        def forward(self, x):
            bsz, n_tok, dim = x.shape
            qkv = self.qkv(x).reshape(bsz, n_tok, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            out = F.scaled_dot_product_attention(q, k, v)
            out = out.transpose(1, 2).reshape(bsz, n_tok, dim)
            return self.proj(out)

    class Mlp(nn.Module):
        def __init__(self, dim=384, hidden_dim=1536):
            super().__init__()
            self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
            self.act = nn.GELU()
            self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class Block(nn.Module):
        def __init__(self, dim=384, num_heads=6, mlp_ratio=4):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, eps=1e-6)
            self.attn = Attention(dim, num_heads=num_heads)
            self.ls1 = LayerScale(dim)
            self.norm2 = nn.LayerNorm(dim, eps=1e-6)
            self.mlp = Mlp(dim, hidden_dim=dim * mlp_ratio)
            self.ls2 = LayerScale(dim)

        def forward(self, x):
            x = x + self.ls1(self.attn(self.norm1(x)))
            x = x + self.ls2(self.mlp(self.norm2(x)))
            return x

    class DinoVisionTransformer(nn.Module):
        def __init__(self, embed_dim=384, depth=12, num_heads=6, patch_size=14, num_patches_ckpt=1369):
            super().__init__()
            self.patch_size = patch_size
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches_ckpt, embed_dim))
            self.patch_embed = PatchEmbed(embed_dim=embed_dim, patch_size=patch_size)
            self.blocks = nn.ModuleList([Block(dim=embed_dim, num_heads=num_heads) for _ in range(depth)])
            self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

        def _interp_pos_embed(self, h_grid, w_grid):
            cls_pos = self.pos_embed[:, :1]
            patch_pos = self.pos_embed[:, 1:]
            n_src = patch_pos.shape[1]
            if n_src == h_grid * w_grid:
                return self.pos_embed
            src_sz = int(round(n_src ** 0.5))
            dim = patch_pos.shape[-1]
            p2d = patch_pos.reshape(1, src_sz, src_sz, dim).permute(0, 3, 1, 2).float()
            p2d = F.interpolate(p2d, size=(h_grid, w_grid), mode="bicubic", align_corners=False)
            p_new = p2d.permute(0, 2, 3, 1).reshape(1, h_grid * w_grid, dim).to(patch_pos.dtype)
            return torch.cat([cls_pos, p_new], dim=1)

        def forward(self, x):
            bsz, _, h_in, w_in = x.shape
            h_grid = h_in // self.patch_size
            w_grid = w_in // self.patch_size
            tokens = self.patch_embed(x)
            cls_tok = self.cls_token.expand(bsz, -1, -1)
            tokens = torch.cat([cls_tok, tokens], dim=1)
            tokens = tokens + self._interp_pos_embed(h_grid, w_grid)
            for blk in self.blocks:
                tokens = blk(tokens)
            return self.norm(tokens)

    return DinoVisionTransformer()


class DinoV2SmallEmbedder:
    """CPU-only DINOv2-small image embedder (0 MB GPU VRAM)."""

    def __init__(self, model_path=None, device="cpu"):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.device = torch.device(device)
        weights_path = ensure_dinov2_model(model_path=model_path)
        self.model = _build_dinov2_vits14(torch, nn, F)
        try:
            sd = torch.load(weights_path, map_location="cpu", weights_only=True)
        except TypeError:
            sd = torch.load(weights_path, map_location="cpu")
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        res = self.model.load_state_dict(sd, strict=False)
        if res.missing_keys:
            raise RuntimeError(f"DINOv2-small missing checkpoint keys: {res.missing_keys}")
        unexpected = [k for k in res.unexpected_keys if k != "mask_token"]
        if unexpected:
            raise RuntimeError(f"DINOv2-small unexpected checkpoint keys: {unexpected}")
        self.model.to(self.device).eval()

    def embed_rgb_batch(self, rgb_list):
        """Return L2-normalized [N, 768] float32 embeddings (concat CLS + patch mean)."""
        import numpy as np

        if not rgb_list:
            return np.zeros((0, 768), dtype=np.float32)
        torch = self.torch
        F = self.F
        arr = np.stack(rgb_list, axis=0).astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)
        arr = (arr - mean) / std
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(self.device)
        with torch.no_grad():
            tokens = self.model(x)
            cls_tok = F.normalize(tokens[:, 0], dim=-1)
            patch_mean = F.normalize(tokens[:, 1:].mean(dim=1), dim=-1)
            feat = F.normalize(torch.cat([cls_tok, patch_mean], dim=-1), dim=-1)
        return feat.cpu().numpy().astype(np.float32, copy=False)


def match_pre1990_block_anchors(
    blocks_info,
    model_path=None,
    progress_cb=None,
    cancel_event=None,
    match_threshold=MATCH_THRESHOLD,
    match_margin=MATCH_MARGIN,
):
    """
    Compare visual similarity at both boundaries of each pre-1990 block using DINOv2-small on CPU.

    blocks_info: list of dicts with keys:
        - block_id
        - prev_paths: list[str]
        - head_paths: list[str]
        - tail_paths: list[str]
        - next_paths: list[str]

    Returns dict: {block_id: {"anchor": "left"|"right"|"center", "sim_left": float, "sim_right": float}}
    """
    import numpy as np

    if not blocks_info:
        return {}

    ensure_dinov2_model(model_path=model_path, progress_cb=progress_cb, cancel_event=cancel_event)

    unique_paths = []
    seen = set()
    for blk in blocks_info:
        for k in ("prev_paths", "head_paths", "tail_paths", "next_paths"):
            for p in blk.get(k, ()):
                if p and p not in seen and os.path.isfile(p):
                    seen.add(p)
                    unique_paths.append(p)

    crop_batches = []
    path_slices = {}
    for p in unique_paths:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("DINOv2 boundary matching cancelled.")
        try:
            crops = extract_boundary_crops_224(p)
        except Exception:
            crops = []
        if crops:
            i0 = len(crop_batches)
            crop_batches.extend(crops)
            path_slices[p] = (i0, len(crop_batches))

    results = {}
    if not crop_batches:
        for blk in blocks_info:
            results[blk["block_id"]] = {"anchor": "center", "sim_left": -1.0, "sim_right": -1.0}
        return results

    embedder = None
    try:
        embedder = DinoV2SmallEmbedder(model_path=model_path, device="cpu")
        embs = embedder.embed_rgb_batch(crop_batches)
    finally:
        del embedder
        gc.collect()

    def _max_sim(paths_a, paths_b):
        idxs_a = [i for p in paths_a if p in path_slices for i in range(*path_slices[p])]
        idxs_b = [i for p in paths_b if p in path_slices for i in range(*path_slices[p])]
        if not idxs_a or not idxs_b:
            return -1.0
        sim_mat = embs[idxs_a] @ embs[idxs_b].T
        return float(sim_mat.max())

    for blk in blocks_info:
        sim_l = _max_sim(blk.get("prev_paths", ()), blk.get("head_paths", ()))
        sim_r = _max_sim(blk.get("tail_paths", ()), blk.get("next_paths", ()))
        if sim_r >= match_threshold and sim_r >= sim_l + match_margin:
            anchor = "right"
        elif sim_l >= match_threshold and sim_l >= sim_r + match_margin:
            anchor = "left"
        else:
            anchor = "center"
        results[blk["block_id"]] = {
            "anchor": anchor,
            "sim_left": sim_l,
            "sim_right": sim_r,
        }

    return results
