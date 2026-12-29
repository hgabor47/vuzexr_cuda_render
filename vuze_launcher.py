"""
Lightweight cross-platform portable launcher for Vuze XR CUDA Render.
Bundles app scripts + uv binary into a single ~25 MB executable (Windows EXE or macOS binary)
and automatically bootstraps Python 3.12 + PyTorch (CUDA / MPS / CPU) + missing ffmpeg/exiftool
on first run. Uses Python standard library ONLY so the compiled binary stays small.
"""

import os
import sys
import stat
import shutil
import hashlib
import zipfile
import tarfile
import platform
import tempfile
import subprocess
import urllib.request

IS_WIN = (sys.platform == "win32")
IS_MAC = (sys.platform == "darwin")
APP_FILES = ("vuze_cuda_render.py", "vuze_lens_repair.py", "vuze_ui.py", "vuze_rife.py", "vuze_fastdvdnet.py", "vuze_upscale.py", "vuze_vob.py", "vuze_dinov2.py", "vuze_video.py")

WIN_FFMPEG_ZIP_URL = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
MAC_ARM64_FFMPEG_TAR_URL = "https://github.com/vanloctech/ffmpeg-macos/releases/latest/download/ffmpeg-macos-arm64.tar.gz"
MAC_X64_FFMPEG_ZIP_URL = "https://ffmpeg.martin-riedl.de/redirect/latest/macos/amd64/release/ffmpeg.zip"
MAC_X64_FFPROBE_ZIP_URL = "https://ffmpeg.martin-riedl.de/redirect/latest/macos/amd64/release/ffprobe.zip"

EXIFTOOL_VER_URL = "https://exiftool.org/ver.txt"
WIN_EXIFTOOL_ZIP_TMPLS = (
    "https://exiftool.org/exiftool-{ver}_64.zip",
    "https://sourceforge.net/projects/exiftool/files/exiftool-{ver}_64.zip/download",
)
MAC_EXIFTOOL_TAR_TMPLS = (
    "https://github.com/exiftool/exiftool/archive/refs/tags/{ver}.tar.gz",
    "https://sourceforge.net/projects/exiftool/files/Image-ExifTool-{ver}.tar.gz/download",
)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _chmod_exec(path):
    if IS_WIN:
        return
    try:
        st = os.stat(path)
        os.chmod(path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    except OSError:
        pass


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
    if IS_MAC:
        if ".app/Contents/MacOS" in base.replace("\\", "/") or not _is_dir_writable(base):
            fallback = os.path.expanduser("~/Library/Application Support/VuzeRender")
            os.makedirs(fallback, exist_ok=True)
            return fallback
        return base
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
    uv_name = "uv.exe" if IS_WIN else "uv"
    payload_uv = os.path.join(get_payload_dir(), uv_name)
    dst_uv = os.path.join(app_dir, "bin", uv_name)
    if os.path.isfile(payload_uv):
        _copy_if_changed(payload_uv, dst_uv)
        _chmod_exec(dst_uv)
        return dst_uv
    if os.path.isfile(dst_uv):
        _chmod_exec(dst_uv)
        return dst_uv
    sys_uv = shutil.which("uv") or (shutil.which("uv.exe") if IS_WIN else None)
    if sys_uv:
        return sys_uv
    raise RuntimeError(f"Embedded {uv_name} not found and 'uv' is not on PATH.")


def has_nvidia_gpu():
    if IS_MAC:
        return False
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
    if IS_WIN:
        nvcuda = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvcuda.dll")
        return os.path.isfile(nvcuda)
    return False


def _venv_python_path(venv_dir):
    if IS_WIN:
        return os.path.join(venv_dir, "Scripts", "python.exe")
    return os.path.join(venv_dir, "bin", "python")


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

        rt_py = _venv_python_path(os.path.join(app_dir, "runtime", ".venv"))
        rt_flag = os.path.join(app_dir, "runtime", ".ready")
        if os.path.isfile(rt_py) and os.path.isfile(rt_flag):
            return rt_py

        dev_py = _venv_python_path(os.path.join(app_dir, ".venv"))
        if os.path.isfile(dev_py) and _python_has_torch(dev_py):
            return dev_py

    # First-run automatic bootstrap via embedded uv binary
    uv_exe = ensure_uv(app_dir)
    rt_root = os.path.join(app_dir, "runtime")
    venv_dir = os.path.join(rt_root, ".venv")
    rt_py = _venv_python_path(venv_dir)
    rt_flag = os.path.join(rt_root, ".ready")
    os.makedirs(rt_root, exist_ok=True)

    print("[Setup] First-time runtime setup (one-time download).")
    if IS_MAC:
        is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
        mode_tag = "mps" if (is_arm64 and not force_cpu) else "cpu"
        torch_idx = None
        if mode_tag == "mps":
            print("[Setup] Apple Silicon detected -> installing PyTorch with MPS GPU support...")
        else:
            print("[Setup] Installing PyTorch (CPU)...")
    else:
        use_cuda = (not force_cpu) and has_nvidia_gpu()
        mode_tag = "cu124" if use_cuda else "cpu"
        torch_idx = (
            "https://download.pytorch.org/whl/cu124"
            if use_cuda
            else "https://download.pytorch.org/whl/cpu"
        )
        if use_cuda:
            print("[Setup] NVIDIA GPU detected -> installing PyTorch CUDA (cu124, ~2.4 GB)...")
        else:
            print("[Setup] No NVIDIA GPU detected -> installing PyTorch CPU (~200 MB)...")

    print("[Setup] Creating Python 3.12 environment...")
    rc = subprocess.call([uv_exe, "venv", "--python", "3.12", "--clear", venv_dir])
    if rc != 0:
        raise RuntimeError(f"uv venv failed (exit code {rc}).")

    print(f"[Setup] Installing torch ({mode_tag})...")
    pip_cmd = [uv_exe, "pip", "install", "--python", rt_py]
    if torch_idx:
        pip_cmd += ["--index-url", torch_idx]
    pip_cmd.append("torch")
    rc = subprocess.call(pip_cmd)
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


def _download_first_ok(urls, dst_path, label):
    last_err = None
    for url in urls:
        try:
            _download_file(url, dst_path, label)
            return
        except Exception as e:
            last_err = e
            if os.path.isfile(dst_path):
                try:
                    os.remove(dst_path)
                except OSError:
                    pass
    raise RuntimeError(f"Could not download {label}: {last_err}")


def _install_ffmpeg_macos(bin_dir):
    is_arm64 = platform.machine().lower() in ("arm64", "aarch64")
    if is_arm64:
        tmp_tar = os.path.join(tempfile.gettempdir(), "vuze_ffmpeg_macos_arm64.tar.gz")
        try:
            _download_file(MAC_ARM64_FFMPEG_TAR_URL, tmp_tar, "FFmpeg (macOS arm64)")
            with tarfile.open(tmp_tar, "r:gz") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    base = os.path.basename(member.name)
                    if base in ("ffmpeg", "ffprobe"):
                        src = tf.extractfile(member)
                        if src is None:
                            continue
                        dst = os.path.join(bin_dir, base)
                        with src, open(dst, "wb") as out:
                            shutil.copyfileobj(src, out)
                        _chmod_exec(dst)
            print("[Setup] FFmpeg installed to bin/")
        finally:
            if os.path.isfile(tmp_tar):
                try:
                    os.remove(tmp_tar)
                except OSError:
                    pass
    else:
        for tool_name, url in (("ffmpeg", MAC_X64_FFMPEG_ZIP_URL), ("ffprobe", MAC_X64_FFPROBE_ZIP_URL)):
            tmp_zip = os.path.join(tempfile.gettempdir(), f"vuze_{tool_name}_macos.zip")
            try:
                _download_file(url, tmp_zip, f"{tool_name} (macOS x86_64)")
                with zipfile.ZipFile(tmp_zip, "r") as zf:
                    for info in zf.infolist():
                        if info.is_dir():
                            continue
                        if os.path.basename(info.filename) == tool_name:
                            dst = os.path.join(bin_dir, tool_name)
                            with zf.open(info) as src, open(dst, "wb") as out:
                                shutil.copyfileobj(src, out)
                            _chmod_exec(dst)
            finally:
                if os.path.isfile(tmp_zip):
                    try:
                        os.remove(tmp_zip)
                    except OSError:
                        pass
        print("[Setup] FFmpeg installed to bin/")


def _install_exiftool_macos(bin_dir):
    req = urllib.request.Request(EXIFTOOL_VER_URL, headers={"User-Agent": "VuzeRenderLauncher/1.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        ver = resp.read().decode("ascii", errors="ignore").strip()
    if not ver:
        raise RuntimeError("Empty ExifTool version response.")
    urls = [t.format(ver=ver) for t in MAC_EXIFTOOL_TAR_TMPLS]
    tmp_tar = os.path.join(tempfile.gettempdir(), "vuze_exiftool_macos.tar.gz")
    try:
        _download_first_ok(urls, tmp_tar, f"ExifTool {ver} (macOS)")
        with tarfile.open(tmp_tar, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                rel = member.name.replace("\\", "/")
                parts = rel.split("/", 1)
                inner = parts[1] if len(parts) > 1 else parts[0]
                if inner == "exiftool" or inner.startswith("lib/"):
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    dst = os.path.join(bin_dir, *inner.split("/"))
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with src, open(dst, "wb") as out:
                        shutil.copyfileobj(src, out)
                    if inner == "exiftool":
                        _chmod_exec(dst)
        print("[Setup] ExifTool installed to bin/")
    finally:
        if os.path.isfile(tmp_tar):
            try:
                os.remove(tmp_tar)
            except OSError:
                pass


def ensure_external_tools(app_dir, env):
    bin_dir = os.path.join(app_dir, "bin")
    os.makedirs(bin_dir, exist_ok=True)
    path_parts = [bin_dir]
    if IS_MAC:
        for extra in ("/opt/homebrew/bin", "/usr/local/bin"):
            if os.path.isdir(extra):
                path_parts.append(extra)
    path_parts.append(env.get("PATH", ""))
    env["PATH"] = os.pathsep.join(p for p in path_parts if p)

    need_ffmpeg = (
        shutil.which("ffmpeg", path=env["PATH"]) is None
        or shutil.which("ffprobe", path=env["PATH"]) is None
    )
    if need_ffmpeg:
        if IS_MAC:
            try:
                _install_ffmpeg_macos(bin_dir)
            except Exception as e:
                print(f"[Setup] WARNING: Could not download FFmpeg ({e}). Install manually with: brew install ffmpeg")
        else:
            tmp_zip = os.path.join(tempfile.gettempdir(), "vuze_ffmpeg_essentials.zip")
            try:
                _download_file(WIN_FFMPEG_ZIP_URL, tmp_zip, "FFmpeg (ffmpeg + ffprobe)")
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
        if IS_MAC:
            try:
                _install_exiftool_macos(bin_dir)
            except Exception as e:
                print(f"[Setup] WARNING: Could not download ExifTool ({e}). Install manually with: brew install exiftool")
        else:
            tmp_zip = os.path.join(tempfile.gettempdir(), "vuze_exiftool.zip")
            try:
                req = urllib.request.Request(EXIFTOOL_VER_URL, headers={"User-Agent": "VuzeRenderLauncher/1.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    ver = resp.read().decode("ascii", errors="ignore").strip()
                if not ver:
                    raise RuntimeError("Empty ExifTool version response.")
                urls = [t.format(ver=ver) for t in WIN_EXIFTOOL_ZIP_TMPLS]
                _download_first_ok(urls, tmp_zip, f"ExifTool {ver}")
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
        if IS_MAC:
            env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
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
