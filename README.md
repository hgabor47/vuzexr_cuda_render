**English** | [Magyar](README.hu.md)

# Vuze XR CUDA Render

GPU-accelerated (**CUDA / PyTorch + 10-bit HEVC Main 10 NVENC**) processor, stabilizer, and stereo lens-damage repair tool for **Vuze XR 3D 180° SBS** and **2D 360°** videos and photos — featuring a built-in GUI, full CLI mode, and a ~25 MB portable single-file Windows EXE.

| Batch Conversion UI | Zoomable Preview & Lens Damage Fix |
| :---: | :---: |
| ![Batch Conversion UI](docs/ui_screenshot.jpg) | ![Zoomable Preview & Lens Damage Fix](docs/ui_lens_fix.jpg) |

---

## Key Features

- **Automatic format detection (MP4 and JPG):**
  - **3D 180° SBS video (`scfg=180`):** automatic left/right eye pairing, 10-bit HEVC Main 10 (`p010le`), 2-pass GPU-vectorized 4-parameter planar stereo lens-damage repair, and real-time horizon + 4-corner vertical stereo alignment (`--stereo-vfix 1`).
  - **2D 360° mono video (`scfg=360`):** **North Lock** heading & horizon lock (ZUPT dynamic gyro-bias tracking), automatic 4-DOF + **local 2D `(dx, dy)` seam alignment** (narrow `5°` seam, IMU motion-aware `--seam-align-stride`), optical `dehaze`, and **2-pass 3D spherical tangent-plane temporal defect replacement**.
  - **3D 180° SBS JPG (`Scfg=180`):** 4-parameter stereo defect repair, spherical `PosePitch/PoseRoll` horizon leveling (with GPano reset to `0`), real-time horizon + 4-corner vertical stereo alignment (`--stereo-vfix 1`), automatic GPU bilateral denoise + CAS sharpen.
  - **2D 360° mono JPG (`Scfg=360`):** projected defect mask + optical `dehaze_360_lens`, `±180°` seamless circular horizon leveling, automatic denoise + CAS sharpen.
- **IMU stabilization & image quality:** exact `bmdt` TLV telemetry (`500 Hz` IMU, `30 Hz` ISO & shutter), Mahony PI sensor fusion with auto `kp/ki`, dynamic shutter-aware `sync_ms`, `15 ms` rolling-shutter compensation, clip-level / image auto white balance (`--auto-wb 1`, linear median chromaticity with highlight roll-off & disco/stage-light protection), `FlatNoise + ISO` adaptive bilateral denoise & coring CAS sharpen, and optional **2× FPS AI frame interpolation** (`--interp 1`, **RIFE v4.25**, on-demand ~24 MB download, MIT license) + **adaptive FastDVDnet AI denoise** (`--ai-denoise 1`, **FastDVDnet**, 5-frame temporal for MP4 & spatial `0.85×` sigma capped at `≤ 9.5` for JPG, on-demand ~9.5 MB download, MIT license, `≥10 GB` VRAM).
- **VLC & Quest 3-compatible spatial metadata:** Spatial Media v1 (`exiftool`: `Spherical=true`, `Stitched=true`, `ProjectionType=equirectangular`, `StereoMode=left-right` / `mono`) + clean `2:1` `XMP-GPano` (`PoseHeading/Pitch/Roll=0`) for JPG photos (`_180_LR_SBS.jpg` / `_360.jpg`), plus binary Spatial Media v2 (`st3d` + `sv3d/equi`) MP4 box injection for both **3D 180° SBS** (`st3d=2`, `half_equirectangular`, `0x40000000` bounds) and **2D 360° `mono`** (`st3d=0`) videos.
- **Portable single-file Release binaries (Windows & macOS Apple Silicon):** embeds `uv` and automatically downloads the right **PyTorch CUDA (`cu124`)**, **Apple Silicon MPS**, or **CPU** runtime on first launch, plus `ffmpeg`, `ffprobe`, and `exiftool` if not already installed. Windows uses **10-bit HEVC NVENC**; macOS uses hardware **10-bit HEVC VideoToolbox** (`hevc_videotoolbox`).
- **Automated cross-platform builds:** GitHub Actions ([`.github/workflows/release.yml`](.github/workflows/release.yml)) automatically builds both `vuze_cuda_render.exe` (Windows x64) and `vuze_cuda_render-macos.zip` (macOS Universal — Apple Silicon & Intel) and attaches them to a GitHub Release on every `v*` tag push.
- **CPU fallback:** automatically falls back to CPU / `libx265` when CUDA is unavailable. Runs comfortably on **8 GB NVIDIA GPUs** (actual peak PyTorch allocation ~2.1–2.3 GB).
- **DVD VOB / VHS Restoration Mode (`Mode: VOB`):** groups DVD Title Sets (`VTS_XX_1..N.VOB`, skipping menus) into one movie, auto-detects interlacing (`50i/60i → bwdif` true `50p/60p` with RIFE auto-disabled on `≥50 Hz`; `25p/30p` allows RIFE 2× FPS), applies VHS chroma denoise + optional gentle **FastDVDnet** (`sigma 4..6`) before upscaling, and auto-enables optional **SPAN `2×` AI Upscale** (`2xNomosUni_span_multijpg_ldl`, Apache-2.0 / CC BY 4.0, on-demand ~8.5 MB download) when height `< 600 px` (e.g. `720×576 → 1440×1080` square-pixel 10-bit HEVC + AAC 256k).

---

## Quick Start

### A) Portable Windows EXE (Recommended)

1. Download **`vuze_cuda_render.exe`** from [Releases](../../releases).
2. **GUI mode:** double-click the EXE (or run `vuze_cuda_render.exe --ui=1`).
3. **CLI mode:** pass files or flags:
   ```powershell
   vuze_cuda_render.exe HET_2755.MP4
   vuze_cuda_render.exe *.JPG -q 2
   ```
4. **First run:** automatically creates a `runtime\` folder next to the EXE (or in `%LOCALAPPDATA%\VuzeRender\` if run from a read-only folder) with Python 3.12 + PyTorch CUDA/CPU, and downloads missing `ffmpeg`/`ffprobe`/`exiftool` binaries to `bin\`.
   - `--setup` — re-run runtime / tool check
   - `--cpu-runtime` — force CPU-only PyTorch runtime

### B) macOS Universal (Apple Silicon M1–M4 & Intel)

1. Download **`vuze_cuda_render-macos.zip`** from [Releases](../../releases) and unzip it.
2. **First launch (macOS Gatekeeper):** right-click **`Launch Vuze XR Render.command`** → **Open** (or run `xattr -cr . && ./"Launch Vuze XR Render.command"` in Terminal).
3. Apple Silicon uses **MPS GPU** + hardware **10-bit HEVC (`hevc_videotoolbox`)**; Intel Macs run in CPU mode. First launch automatically downloads official Astral `uv`, Python 3.12 + PyTorch, and missing `ffmpeg`/`exiftool` strictly into the app folder (or install tools faster via `brew install ffmpeg exiftool`).

### C) Run from Source

**Requirements:** Python 3.12 + `.venv` (`torch`, `numpy`, `pyyaml`, built-in `tkinter`), and `ffmpeg`, `ffprobe`, `exiftool` on `PATH`.

```powershell
# Launch GUI (default when no input files are provided)
python vuze_cuda_render.py
python vuze_cuda_render.py --ui=1

# Force CLI mode
python vuze_cuda_render.py --ui=0
```

---

## Graphical User Interface (UI)

1. **`OPEN DIR`** — select your working folder. All supported files appear in the left list (`Name`, `Type`, `Fix`, `Size`, `Date`, `Status`) with auto-detected types (`3D 180 MP4`, `2D 360 MP4`, `3D 180 JPG`, `2D 360 JPG`) and an `ON` / `ON (N)` / `—` Lens Fix indicator.
2. **`SAVE DIR`** — select an output folder (defaults to `OPEN DIR` if left unset).
3. **`OPEN`, `Show Fix`, `Mark Lens Damage`, `Save Fix` / `Add Fix` & `Delete Fix`** — previews the selected file on the right with **mouse-wheel zoom (`1×–10×`)** and drag-to-pan (right/middle mouse drag, or left drag when not marking). When **`Show Fix`** is checked (default), numbered **red crosshairs (`#1`, `#2`, ...)** mark the saved lens damage centers on any photo or video preview. On a **3D 180° SBS JPG**, click **`Mark Lens Damage`**, click the **exact center** of the damage (shown as a yellow **`NEW`** crosshair), and press **`Save Fix`** (or **`Add Fix`** to add another spot to the same camera profile in `lens_masks\`). **Tip:** keep marked spots minimal — each spot adds compute time during rendering. Use **`Delete Fix`** to remove a specific spot (selection dialog when `≥2` spots exist) or delete all spots.
4. **Optional `Enable AI Denoise` / `AI Denoise`, `Enable 2x FPS` / `2x FPS` & `CONVERT`** — check **`Enable AI Denoise`** (requires `≥10 GB` VRAM, one-time ~9.5 MB **FastDVDnet** download, activates automatically only on dark/noisy MP4 videos and JPG photos with lamp-proof detection, no filename suffix) or **`Enable 2x FPS`** (**RIFE v4.25**, `30 → 60 fps`, `_60fps` suffix, one-time ~24 MB download). After download the labels shorten to **`AI Denoise`** and **`2x FPS`**. Select one or more rows (**`Shift`**, **`Ctrl`**, **`Ctrl+A`**, or **`Select All`** / **`Clear`**) and click **`CONVERT`**. Files process sequentially with default settings; overall and per-file progress bars plus a live log show status. **`STOP`** cancels cleanly and removes any incomplete MP4 output. Click **`INFO`** in the top-right corner at any time to view runtime/AI model status and all third-party open-source licenses.

---

## Step-by-Step Lens Fix Guide (UI)

Because physical lens damage sits at a fixed location on the camera sensor, **you only need to calibrate each camera once**. The profile is saved by camera serial number in `lens_masks\` and then **automatically applied** to all **3D 180° / 2D 360° photos and videos** from that camera (`ON` or `ON (N)` in the `Fix` column).

> **Important rules:**
> - **Calibration must be done on a 3D 180° SBS JPG photo** (where the healthy eye sees the same area). Once saved, the sensor mask automatically works on **360° photos and videos** as well.
> - **Keep marked spots minimal** — only mark genuinely distracting damage, because each spot adds compute time during rendering.

### 1. Adding a Lens Fix (first & additional spots)

1. **`OPEN DIR`** → choose a folder containing at least one detailed **3D 180° JPG** photo (textured surfaces like tiles or cabinets give the most accurate fit).
2. Select a **3D 180° JPG** row → **`OPEN`** (or double-click).
3. **Scroll with the mouse wheel to zoom (`1×–10×`)** into the hazy spot; pan with right/middle mouse drag (or left drag while marking is off).
4. Click **`Mark Lens Damage`** → it switches to **`Mark Lens Damage: ON`** and the cursor becomes a crosshair.
5. Click the **exact center** of the damage → a **yellow `NEW` crosshair** appears (you can click again to reposition it before saving).
6. Click **`Save Fix`** (if a spot already exists, the button is labeled **`Add Fix`**).
   - Calibration runs, the status turns green (**`Lens Fix: ACTIVE (1 spot, ...)`**), a numbered **red `#1` crosshair** appears on the preview, and the list displays `ON` (or `ON (2)` for multiple spots).
7. **To add another spot:** repeat steps **3–6** on the next damage spot (**`Add Fix`** appends it as `#2`).

### 2. Refining / Moving an Existing Spot

Because **`Add Fix`** appends a new spot instead of overwriting, follow this exact order to adjust an existing one:

1. Open any photo from that camera (`OPEN`) and use **`Show Fix`** to see which numbered red crosshair (`#1`, `#2`…) is misplaced.
2. Click **`Delete Fix`** and remove that spot (`Yes` for a single spot, or select its number in the list → **`Delete Selected`** when multiple spots exist).
3. *(Optional)* Open a sharper, more detailed **3D 180° JPG** photo if the previous one was too smooth or dark.
4. Click **`Mark Lens Damage`** → zoom in, click the **exact center** → **`Save Fix`** (or **`Add Fix`**).

### 3. Deleting a Lens Fix (one spot or all)

1. Open any photo or video from the camera (`OPEN`) so the green **`Lens Fix: ACTIVE (...)`** status is shown.
2. Click **`Delete Fix`**:
   - **If 1 spot exists:** confirm → **`Yes`**. The profile is deleted and Lens Fix turns **`OFF`** (`—` in the list).
   - **If 2 or more spots exist:** a dialog lists all numbered spots (`#1`, `#2`…, matching the red crosshairs on the image):
     - **Remove one spot:** select it in the list → **`Delete Selected`**.
     - **Remove all spots:** click **`Delete All`** → confirm.

### 4. Verifying & Converting

- With **`Show Fix`** checked (on by default), any opened 180°/360° photo or video immediately shows the red `#1`, `#2` crosshairs indicating where the repair will be applied.
- Once everything looks right, select the files on the left (`Shift` / `Ctrl` / `Select All`) → **`CONVERT`**, and lens repair runs automatically on every `ON` / `ON (N)` file.

---

## Command-Line Usage (`vuze_cuda_render.py`)

```powershell
# Default: 10-bit Main 10, stabilization + horizon lock, auto denoise/sharpen, auto lens repair
python vuze_cuda_render.py input.MP4

# Smoother panning + rolling shutter compensation
python vuze_cuda_render.py input.MP4 --smooth 2.0 --rs-ms 15

# Disable lens repair or use denser Pass 1 tracking
python vuze_cuda_render.py input.MP4 --lens-repair off
python vuze_cuda_render.py input.MP4 --repair-stride 1 --repair-strength 1.0

# Vuze XR JPG photos (auto-detects 3D 180° SBS vs 2D 360° mono)
python vuze_cuda_render.py photo_180.JPG
python vuze_cuda_render.py photo_360.JPG
python vuze_cuda_render.py *.JPG -q 2
```

### Main CLI Options

| Flag | Default | Description |
| --- | --- | --- |
| `input` | *(optional)* | Raw Vuze XR MP4 or stitched JPG file(s) (e.g. `*.JPG`); opens UI when omitted |
| `--ui [0\|1]` | auto | Graphical interface (`1` = on, `0` = off / CLI only) |
| `-o`, `--output` | auto | Output path (single input only; defaults: `_180_SBS_hevc.mp4` / `_360_hevc.mp4` / `_180_LR_SBS.jpg` / `_360.jpg`) |
| `-q`, `--jpeg-quality` | `2` | JPG mode: FFmpeg JPEG quality (lower = better) |
| `--stab` | `both` | Stabilization mode: `none`, `shake`, `horizon`, `both` |
| `--eye` | `2880` | Per-eye resolution in px (`2880` → `5760×2880`, must be even) |
| `--cq` | `17` | NVENC / `libx265` quality (lower = better quality, larger file) |
| `--smooth` | `0.8` | Zero-phase Gaussian smoothing sigma in seconds (e.g. `0.5–2.0`) |
| `--imu-map` | `-y,x,z` | IMU → camera axis mapping |
| `--sync-ms` | `auto` | Dynamic `bmdt` shutter-based IMU time offset (`T_base - 0.5·shutter[i]`) with optical `T_base` calibration |
| `--gyro-scale` | `1.0` | Fine-tuning gyro multiplier (`deg/s → rad/s` is automatic) |
| `--kp` | `auto` | Mahony proportional gravity gain (`auto`: moving=`0.05`, static=`0.15`) |
| `--ki` | `auto` | Mahony integral gyro-bias gain (`auto`: moving=`0.01`, static=`0.02`) |
| `--swap-eyes` | off | Swap left/right output eyes |
| `--all-audio` | off | Copy all audio streams (instead of only the first) |
| `--8bit` | off | Legacy 8-bit `yuv420p` output (default: 10-bit HEVC Main 10 `p010le`) |
| `--sharpen [0.0–1.0]` | `auto` (`const=0.35`) | GPU coring CAS sharpen + `bicubic` UV (`0` = off) |
| `--denoise [0.0–1.0]` | `auto` (`const=0.35`) | GPU edge-preserving bilateral denoise on Y and UV (`0` = off) |
| `--rs-ms [ms]` | `15.0` | Rolling shutter readout time in ms (`0` = off) |
| `--lens-repair` | `auto` | Lens defect repair: `auto` (by camera serial), `off`, or profile `.json` path |
| `--repair-strength` | `1.0` | Lens defect repair strength multiplier |
| `--repair-stride` | `2` | 180° `Pass 1` tracking stride (`1` = every frame, `2` = faster) |
| `--no-seam-align` | off | 360° mode: disable automatic 4-DOF and local 2D seam alignment |
| `--seam-align-stride` | `2` | 360° mode: local 2D seam alignment stride (auto-switches to `1` on fast turns; `1` = every frame) |
| `--no-temporal-repair` | off | 360° mode: disable temporal lens-defect replacement |
| `--mask-expand` | `36.0` | 360° mode: dilate defect mask over outer scatter halo in px (`0` = off) |
| `--northlock` | `1` | 360° mode: heading / World Lock (`1` = on [ZUPT + fixed north/horizon], `0` = off / follow pan) |
| `--stereo-vfix` | `1` | 3D 180° SBS mode: real-time horizon + 4-corner vertical stereo alignment (`1` = on, `0` = off) |
| `--auto-wb` | `1` | Automatic white balance (WB) color correction (`1` = on [clip-level for MP4], `0` = off) |
| `--interp` | `0` | 2× FPS AI frame interpolation (**RIFE v4.25**, MIT; `1` = on [on-demand ~24 MB download, adds `_60fps` suffix], `0` = off). Uses joint binocular scene-cut detection for 3D 180° SBS and circular `±180°` wrapping for 2D 360° |
| `--interp-scale` | `0.5` | RIFE optical flow scale (`0.5` = best quality [default], `0.25` = faster) |
| `--ai-denoise` | `0` | Adaptive **FastDVDnet** AI denoise for MP4 videos (5-frame temporal) and JPG photos (spatial `0.85×` sigma, capped at `≤ 9.5`; MIT; `1` = on, `≥10 GB` VRAM / no tiling, ~9.5 MB on-demand download, no suffix). Lamp-proof scene analysis (`ISO` + `P25(Y)` + dark `FlatNoise`) |
| `--ai-denoise-strength` | `1.0` | FastDVDnet AI denoise strength multiplier |
| `--tag-only` | off | Inject VLC & Quest 3-compatible spatial metadata only (`mono` / `left-right`, no re-encode) |

---

## Output Filenames & Spatial Metadata

Every rendered file automatically receives the exact filename suffix and spatial metadata required for native VR playback (including **Meta Quest 3** and **VLC**):

| File Type | Default Filename | Spatial Media v2 MP4 Boxes | EXIF / XMP Tags (`exiftool`) |
| --- | --- | --- | --- |
| **3D 180° SBS MP4** | `<name>_180_SBS_hevc.mp4` *(with `--interp 1`: `_180_SBS_60fps_hevc.mp4`)* | `st3d` (`mode=2`, left-right) + `sv3d` → `svhd`, `proj` → `prhd` (`0,0,0`), `equi` (`top=0`, `bottom=0`, `left=0x40000000`, `right=0x40000000`) | `XMP-GSpherical:Spherical=true`, `Stitched=true`, `StereoMode=left-right`, `ProjectionType=half_equirectangular` |
| **2D 360° mono MP4** | `<name>_360_hevc.mp4` *(with `--interp 1`: `_360_60fps_hevc.mp4`)* | `st3d` (`mode=0`, mono) + `sv3d` → `svhd`, `proj` → `prhd` (`0,0,0`), `equi` (`top=0`, `bottom=0`, `left=0`, `right=0`) | `XMP-GSpherical:Spherical=true`, `Stitched=true`, `StereoMode=mono`, `ProjectionType=equirectangular` |
| **3D 180° SBS JPG** | `<name>_180_LR_SBS.jpg` | *(N/A — JPEG)* | Original EXIF copied (`-TagsFromFile ... -all:all`) + `XMP-GSpherical:Spherical=true`, `Stitched=true`, `ProjectionType=equirectangular`, `StereoMode=left-right` + `XMP-GPano:ProjectionType=equirectangular`, `UsePanoramaViewer=True`, `FullPanoWidthPixels=W`, `FullPanoHeightPixels=H`, `CroppedAreaImageWidthPixels=W`, `CroppedAreaImageHeightPixels=H`, `CroppedAreaLeftPixels=0`, `CroppedAreaTopPixels=0`, `PoseHeadingDegrees=0`, `PosePitchDegrees=0`, `PoseRollDegrees=0` *(when leveled)* |
| **2D 360° mono JPG** | `<name>_360.jpg` | *(N/A — JPEG)* | Original EXIF copied (`-TagsFromFile ... -all:all`) + `XMP-GSpherical:Spherical=true`, `Stitched=true`, `ProjectionType=equirectangular`, `StereoMode=mono` + `XMP-GPano:ProjectionType=equirectangular`, `UsePanoramaViewer=True`, `FullPanoWidthPixels=W`, `FullPanoHeightPixels=H`, `CroppedAreaImageWidthPixels=W`, `CroppedAreaImageHeightPixels=H`, `CroppedAreaLeftPixels=0`, `CroppedAreaTopPixels=0`, `PoseHeadingDegrees=0`, `PosePitchDegrees=0`, `PoseRollDegrees=0` *(when leveled)* |

### How Meta Quest 3 & VR Players Use These

- **3D 180° SBS MP4:** Meta Quest 3 ignores filename keywords (`180`, `SBS`, `LR`, `3D`) for stereo MP4 auto-detection. It relies on the binary **Spatial Media v2** boxes (`st3d=2` + `sv3d/equi` `0x40000000` half-sphere bounds) together with v1 `ProjectionType=half_equirectangular` to launch directly in immersive 3D 180° mode without manual switching.
- **2D 360° mono MP4:** `st3d=0` + full-sphere `sv3d/equi` (`0,0,0,0`) + `ProjectionType=equirectangular` opens directly in 360° mono mode on both Meta Quest 3 and VLC.
- **3D 180° SBS JPG:** The Quest 3 gallery expects clean `2:1` `XMP-GPano` bounds (`CroppedAreaLeftPixels=0`, `PoseHeading/Pitch/Roll=0`) together with `XMP-GSpherical:StereoMode=left-right` to open immediately as immersive VR180. The `_180_LR_SBS.jpg` suffix ensures third-party VR players that detect stereo by filename (`_LR_` or `_SBS_`) also recognize it automatically.
- **2D 360° mono JPG:** `XMP-GSpherical:StereoMode=mono` + leveled `2:1` `XMP-GPano` opens directly as a full 360° panorama.

### Preserved MP4 Sensor Telemetry & Camera Metadata

Converted MP4 files automatically preserve Vuze XR-compatible telemetry (without the raw `cali` atom or 500 Hz gyro) so future post-processing can read exact exposure and shake curves:

- **`moov/udta/bmdt` (Vuze XR little-endian TLV format, header `<HBB` = `length, rtype, ch`, total size `2 + length`):**
  - `rtype=0` (**30 Hz**, downsampled, `<Q6f`): `ts_us`, acceleration `(ax, ay, az)` rotated into the stabilized camera frame (preserving `~1 g` magnitude and linear G-shake), with zeroed gyro `(0, 0, 0)`.
  - `rtype=2` (**30 Hz**, both lenses, `<Q2f3IH`): `ts_us`, `shutter_s`, frame period `fper_s`, camera AWB multipliers `(wr, wg, wb)`, and `iso`.
  - `rtype=3` (**1 Hz**, `<Qf`): `ts_us`, camera temperature (`temp_C`).
  - `rtype=10` (**30 Hz**, optional, `<Q2f`): `ts_us`, `fastdvdnet_sigma`, `fastdvdnet_alpha` *(written when `--ai-denoise 1` is active; `0` = skipped/bright frame)*.
- **`moov/udta/vdoc` (UTF-8 JSON schema):** self-documenting offline guide describing the exact `bmdt` TLV struct layouts, `imu_map`, `source_fps`, companion atoms, and repository URL (`~400 bytes`, ignored by players).
- **`moov/udta/slno` & `scfg`:** camera serial number and capture mode (`180` / `360`).
- **Standard MP4 / XMP tags:** original `creation_time` (`-map_metadata 1`), `Make=Humaneyes`, `Model=Vuze XR`, `XMP-exifEX:SerialNumber` / `XMP-aux:SerialNumber`, `CreatorTool=vuze_cuda_render`, and a human-readable processing summary + `udta:bmdt` / `udta:vdoc` schema pointer in `Comment` / `Description` (`ISO`, `Shutter`, `Temp`, `G-shake`, `stab`, `auto-wb`, `denoise`, `sharpen`, `stereo-vfix`, `lens-repair`, `RIFE-v4.25`).

---

## Lens Damage Calibration (`vuze_lens_repair.py`)

Physical lens damage (scratches, smudges, hazy spots) sits at a fixed sensor location, so **you only need to calibrate each camera once** — either in the GUI (**`Mark Lens Damage` → `Save Fix`**) or via CLI:

| Before — Marked Lens Damage (#1) | After — Repaired Result |
| :---: | :---: |
| ![Zoomed lens damage hazy spot with numbered #1 crosshair](docs/lens_damage_zoom.jpg) | ![Repaired lens damage result](docs/lens_damage_repaired.jpg) |

```powershell
# Interactive seed picker from video (click the damage center)
python vuze_lens_repair.py calibrate video1.MP4 video2.MP4

# Headless CLI calibration with known full-SBS coordinates
python vuze_lens_repair.py calibrate video1.MP4 video2.MP4 --seed 3218,1417

# Calibrate from 3D 180° SBS JPG photos
python vuze_lens_repair.py calibrate *.JPG --seed 3218,1417

# Standalone 3D 180° SBS JPG spot repair (without leveling/denoise)
python vuze_lens_repair.py repair-jpg photo_180.JPG
```

### How It Works
1. Opens an ROI around the marked damage center on the damaged eye and a matching search strip on the healthy eye.
2. Evaluates up to **24 samples** from MP4 (or all provided 180° JPGs) using texture-gated 4-parameter planar stereo matching (`dx = a + b·x + c·y, dy = d0`).
3. Combines sharpness loss (`72%`) and gray veil / color difference (`28%`), then projects the mask back to full uncropped `3040×3040` sensor coordinates via 8-iteration Newton–Raphson polynomial inversion.
4. Saves the mask (`<serial>_<CAM>.png`), camera profile (`<serial>_defect.json`), and visual preview (`<serial>_preview.png`) into `lens_masks/`.

**Example profile JSON (`lens_masks/VXR1234567890_defect.json`):**
```json
{
  "serial": "VXR1234567890",
  "sensor_size": [3040, 3040],
  "defects": [
    {
      "id": "spot_0",
      "cam_key": "CAM_0",
      "eye": "right",
      "mask_png": "VXR1234567890_CAM_0.png",
      "sensor_center_uv": [440.8, 1455.7],
      "strength": 1.15,
      "slope_reg": 0.04,
      "calibrated_from": ["video1.MP4", "video2.MP4"]
    }
  ]
}
```
> **Multiple defects on the same camera:** in the GUI, open a 3D 180° SBS JPG, mark the next exact damage center, and click **`Add Fix`** (keep spots minimal since each adds compute time). For CLI usage, you can also calibrate into another `--out-dir`, copy its PNG into `lens_masks/`, and add a new entry to the `"defects": [...]` array.

### `calibrate` Options

| Flag | Default | Description |
| --- | --- | --- |
| `inputs` | *(required)* | Raw Vuze MP4 or 3D 180° SBS JPG file(s) (globs supported) |
| `--seed` | *(interactive window)* | Damage center on full SBS frame, e.g. `3218,1417` |
| `--samples` | `24` | Total frames sampled from MP4 inputs |
| `--serial` | *(auto)* | Override camera serial number (`slno` / `XMP-app:Slno`) |
| `--strength` | `1.15` | Default repair strength written to the profile JSON |
| `--out-dir` | `lens_masks` | Output directory |

### `repair-jpg` Options

| Flag | Default | Description |
| --- | --- | --- |
| `inputs` | *(required)* | 3D 180° SBS JPG file(s) or glob (e.g. `*.JPG`) |
| `-o`, `--output` | `<input>_repaired.jpg` | Output JPG path (single input only) |
| `--suffix` | `_repaired` | Output filename suffix |
| `--profile` | `auto` | `auto` or explicit `*_defect.json` path |
| `--strength` | `1.0` | Repair strength multiplier |
| `--seed` | *(auto)* | Manual center override (e.g. `3218,1417`) |
| `-q`, `--quality` | `2` | FFmpeg JPEG quality (lower = better) |

---

## Building the Portable EXE (`build_exe.bat`)

Requires `pyinstaller` in `.venv` (`.venv\Scripts\python.exe -m pip install pyinstaller`) and `uv.exe` on `PATH` (or `%USERPROFILE%\.local\bin\uv.exe`).

```powershell
.\build_exe.bat
```

Produces a single portable **`dist\vuze_cuda_render.exe`** (~24 MB) containing the launcher, Python scripts, and embedded `uv.exe`.

---

## Project Structure

| File / Folder | Purpose |
| --- | --- |
| `vuze_cuda_render.py` | Main entry point (GUI + CLI): 3D 180° SBS & 2D 360° mono MP4/JPG engine |
| `vuze_ui.py` | Tkinter GUI (multi-select list, `1×–10×` zoomable preview, `Mark Lens Damage`) |
| `vuze_lens_repair.py` | Lens-damage calibration (`calibrate`), stereo JPG repair (`repair-jpg`), and 4p / 3D temporal engines |
| `vuze_rife.py` | Optional on-demand RIFE v4.25 (`IFNet_HDv3`) 2× FPS AI frame interpolator (MIT license, based on [`hzwer/Practical-RIFE`](https://github.com/hzwer/Practical-RIFE)) |
| `vuze_fastdvdnet.py` | Optional on-demand adaptive FastDVDnet AI denoiser for MP4 (5-frame temporal) and JPG (spatial `0.85×` sigma, capped at `≤ 9.5`) (MIT license, based on [`m-tassano/fastdvdnet`](https://github.com/m-tassano/fastdvdnet)) |
| `vuze_upscale.py` | Optional on-demand SPAN `2×` AI upscaler (`2xNomosUni_span_multijpg_ldl`, Apache-2.0 / CC BY 4.0, pure PyTorch + stdlib `.safetensors` loader) |
| `vuze_vob.py` | DVD `VIDEO_TS` VOB Title Set scanner, `idet` interlacing detector, and GPU VHS restoration engine (`Mode: VOB`) |
| `vuze_launcher.py` | Lightweight stdlib launcher for the portable EXE (first-run `uv` runtime + FFmpeg/ExifTool bootstrap) |
| `build_exe.bat` | PyInstaller (`--onefile`) build script |
| `lens_masks/` | Per-camera sensor masks and defect profile JSONs |
| `docs/` | UI and lens-damage before/after screenshots (`ui_screenshot.jpg`, `ui_lens_fix.jpg`, `lens_damage_zoom.jpg`, `lens_damage_repaired.jpg`) |
