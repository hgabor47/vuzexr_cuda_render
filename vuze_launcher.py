"""
Lightweight portable launcher for Vuze XR CUDA Render.
Bundles app scripts + uv.exe into a single ~25 MB EXE and automatically
bootstraps Python 3.12 + PyTorch (CUDA or CPU) + missing ffmpeg/exiftool on first run.
Uses Python standard library ONLY so the compiled EXE stays small.
"""

import os
import sys
import shutil
import hashlib
import zipfile
import tempfile
import subprocess
import urllib.request

APP_FILES = ("vuze_cuda_render.py", "vuze_lens_repair.py", "vuze_ui.py")
FFMPEG_ZIP_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
EXIFTOOL_VER_URL = "https://exiftool.org/ver.txt"
EXIFTOOL_ZIP_TMPL = "https://exiftool.org/exiftool-{ver}_64.zip"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_dir_writable(path):
    try:
        os.makedirs(path, exist_ok=True)
        probe = os.path.join(path, ".vuze_write_test")
        with open(probe, "w", encoding="utf-8") as f:
            f.write("ok")
        os.remove(probe)
        return True
    except OSError:
        return False


def get_base_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.abspath(__file__))


def get_payload_dir():
    if getattr(sys, "frozen", False):
        return os.path.join(sys._MEIPASS, "payload")
    return os.path.dirname(os.path.abspath(__file__))


def get_writable_app_dir():
    base = get_base_dir()
    if _is_dir_writable(base):
        return base
    fallback = os.path.join(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir(), "VuzeRender")
    os.makedirs(fallback, exist_ok=True)
    return fallback


def _copy_if_changed(src, dst):
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Missing embedded payload file: {src}")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(dst) and os.path.getsize(src) == os.path.getsize(dst):
        if _sha256(src) == _sha256(dst):
            return False
    shutil.copy2(src, dst)
    return True


def sync_app_scripts(app_dir):
    payload_dir = get_payload_dir()
    dst_dir = os.path.join(app_dir, "app")
    os.makedirs(dst_dir, exist_ok=True)
    for name in APP_FILES:
        _copy_if_changed(os.path.join(payload_dir, name), os.path.join(dst_dir, name))
    return dst_dir


def ensure_uv(app_dir):
    payload_uv = os.path.join(get_payload_dir(), "uv.exe")
    dst_uv = os.path.join(app_dir, "bin", "uv.exe")
    if os.path.isfile(payload_uv):
        _copy_if_changed(payload_uv, dst_uv)
        return dst_uv
    sys_uv = shutil.which("uv") or shutil.which("uv.exe")
    if sys_uv:
        return sys_uv
    raise RuntimeError("Embedded uv.exe not found and 'uv' is not on PATH.")


def has_nvidia_gpu():
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return True
    except Exception:
        pass
    nvcuda = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvcuda.dll")
    return os.path.isfile(nvcuda)


def _python_has_torch(py_exe):
    try:
        res = subprocess.run(
            [py_exe, "-c", "import torch, numpy, yaml"],
            capture_output=True,
            timeout=20,
        )
        return res.returncode == 0
    except Exception:
        return False


def resolve_python(app_dir, force_setup=False, force_cpu=False):
    if not force_setup:
        env_py = os.environ.get("VUZE_PYTHON")
        if env_py and os.path.isfile(env_py):
            return env_py

        rt_py = os.path.join(app_dir, "runtime", ".venv", "Scripts", "python.exe")
        rt_flag = os.path.join(app_dir, "runtime", ".ready")
        if os.path.isfile(rt_py) and os.path.isfile(rt_flag):
            return rt_py

        dev_py = os.path.join(app_dir, ".venv", "Scripts", "python.exe")
        if os.path.isfile(dev_py) and _python_has_torch(dev_py):
            return dev_py

    # First-run automatic bootstrap via embedded uv.exe
    uv_exe = ensure_uv(app_dir)
    rt_root = os.path.join(app_dir, "runtime")
    venv_dir = os.path.join(rt_root, ".venv")
    rt_py = os.path.join(venv_dir, "Scripts", "python.exe")
    rt_flag = os.path.join(rt_root, ".ready")
    os.makedirs(rt_root, exist_ok=True)

    use_cuda = (not force_cpu) and has_nvidia_gpu()
    mode_tag = "cu124" if use_cuda else "cpu"
    torch_idx = (
        "https://download.pytorch.org/whl/cu124"
        if use_cuda
        else "https://download.pytorch.org/whl/cpu"
    )

    print("[Setup] First-time runtime setup (one-time download).")
    if use_cuda:
        print("[Setup] NVIDIA GPU detected -> installing PyTorch CUDA (cu124, ~2.4 GB)...")
    else:
        print("[Setup] No NVIDIA GPU detected -> installing PyTorch CPU (~200 MB)...")

    print("[Setup] Creating Python 3.12 environment...")
    rc = subprocess.call([uv_exe, "venv", "--python", "3.12", "--clear", venv_dir])
    if rc != 0:
        raise RuntimeError(f"uv venv failed (exit code {rc}).")

    print(f"[Setup] Installing torch ({mode_tag})...")
    rc = subprocess.call([uv_exe, "pip", "install", "--python", rt_py, "--index-url", torch_idx, "torch"])
    if rc != 0:
        raise RuntimeError(f"PyTorch installation failed (exit code {rc}).")

    print("[Setup] Installing numpy and pyyaml...")
    rc = subprocess.call([uv_exe, "pip", "install", "--python", rt_py, "numpy", "pyyaml"])
    if rc != 0:
        raise RuntimeError(f"Dependency installation failed (exit code {rc}).")

    with open(rt_flag, "w", encoding="utf-8") as f:
        f.write(mode_tag + "\n")
    print(f"[Setup] Runtime ready ({mode_tag}).")
    return rt_py


def _download_file(url, dst_path, label):
    print(f"[Setup] Downloading {label}...")
    req = urllib.request.Request(url, headers={"User-Agent": "VuzeRenderLauncher/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dst_path, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_mb = -1
        while True:
            chunk = resp.read(256 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            mb = done // (1024 * 1024)
            if mb != last_mb and (mb % 5 == 0 or done == total):
                last_mb = mb
                if total > 0:
                    print(f"  {done / 1048576.0:.1f} / {total / 1048576.0:.1f} MB", flush=True)
                else:
                    print(f"  {done / 1048576.0:.1f} MB", flush=True)


def ensure_external_tools(app_dir, env):
    bin_dir = os.path.join(app_dir, "bin")
    os.makedirs(bin_dir, exist_ok=True)
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")

    need_ffmpeg = (
        shutil.which("ffmpeg", path=env["PATH"]) is None
        or shutil.which("ffprobe", path=env["PATH"]) is None
    )
    if need_ffmpeg:
        tmp_zip = os.path.join(tempfile.gettempdir(), "vuze_ffmpeg_essentials.zip")
        try:
            _download_file(FFMPEG_ZIP_URL, tmp_zip, "FFmpeg (ffmpeg + ffprobe)")
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                for info in zf.infolist():
                    low = info.filename.replace("\\", "/").lower()
                    if low.endswith("/bin/ffmpeg.exe") or low.endswith("/bin/ffprobe.exe"):
                        out_name = os.path.basename(info.filename)
                        with zf.open(info) as src, open(os.path.join(bin_dir, out_name), "wb") as dst:
                            shutil.copyfileobj(src, dst)
            print("[Setup] FFmpeg installed to bin\\")
        finally:
            if os.path.isfile(tmp_zip):
                try:
                    os.remove(tmp_zip)
                except OSError:
                    pass

    if shutil.which("exiftool", path=env["PATH"]) is None:
        tmp_zip = os.path.join(tempfile.gettempdir(), "vuze_exiftool.zip")
        try:
            req = urllib.request.Request(EXIFTOOL_VER_URL, headers={"User-Agent": "VuzeRenderLauncher/1.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                ver = resp.read().decode("ascii", errors="ignore").strip()
            if not ver:
                raise RuntimeError("Empty ExifTool version response.")
            _download_file(EXIFTOOL_ZIP_TMPL.format(ver=ver), tmp_zip, f"ExifTool {ver}")
            with zipfile.ZipFile(tmp_zip, "r") as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    rel = info.filename.replace("\\", "/")
                    parts = rel.split("/", 1)
                    inner = parts[1] if len(parts) > 1 else parts[0]
                    if inner.lower() == "exiftool(-k).exe":
                        dst = os.path.join(bin_dir, "exiftool.exe")
                    elif inner.lower().startswith("exiftool_files/"):
                        dst = os.path.join(bin_dir, *inner.split("/"))
                    else:
                        continue
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with zf.open(info) as src, open(dst, "wb") as dst_f:
                        shutil.copyfileobj(src, dst_f)
            print("[Setup] ExifTool installed to bin\\")
        except Exception as e:
            print(f"[Setup] WARNING: Could not download ExifTool ({e}). Metadata tagging will be skipped.")
        finally:
            if os.path.isfile(tmp_zip):
                try:
                    os.remove(tmp_zip)
                except OSError:
                    pass


def main():
    raw_args = list(sys.argv[1:])
    force_setup = "--setup" in raw_args
    force_cpu = "--cpu-runtime" in raw_args
    forward_args = [a for a in raw_args if a not in ("--setup", "--cpu-runtime")]
    is_double_click = (len(raw_args) == 0)

    try:
        app_dir = get_writable_app_dir()
        script_dir = sync_app_scripts(app_dir)
        py_exe = resolve_python(app_dir, force_setup=force_setup, force_cpu=force_cpu)
        env = os.environ.copy()
        ensure_external_tools(app_dir, env)
        env["VUZE_APP_DIR"] = env.get("VUZE_APP_DIR") or app_dir
        env["PYTHONUNBUFFERED"] = "1"
        target_script = os.path.join(script_dir, "vuze_cuda_render.py")
        rc = subprocess.call([py_exe, target_script, *forward_args], env=env)
        sys.exit(rc)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        print(f"\n[ERROR] {e}", file=sys.stderr)
        if is_double_click:
            try:
                input("\nPress Enter to exit...")
            except EOFError:
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
