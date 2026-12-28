[English](README.md) | **Magyar**

# Vuze XR CUDA Render

GPU-gyorsított (**CUDA / PyTorch + 10-bit HEVC Main 10 NVENC**) feldolgozó, stabilizáló és sztereó lencsesérülés-javító eszköz **Vuze XR 3D 180° SBS** és **2D 360°** videókhoz és fotókhoz — beépített grafikus felülettel (UI), parancssori móddal (CLI) és ~25 MB-os hordozható egyfájlos Windows EXE-vel.

| Kötegelt konvertálás (UI) | Nagyítható előnézet és lencsehiba jelölés |
| :---: | :---: |
| ![Kötegelt konvertálás (UI)](docs/ui_screenshot.jpg) | ![Nagyítható előnézet és lencsehiba jelölés](docs/ui_lens_fix.jpg) |

---

## Fő funkciók

- **Automatikus formátumfelismerés (MP4 és JPG):**
  - **3D 180° SBS videó (`scfg=180`):** bal/jobb szem automatikus párosítása, 10-bit HEVC Main 10 (`p010le`), 2-menetes GPU-gyorsított 4-paraméteres sztereó lencsesérülés-javítás, és valós idejű horizont + 4 sarok függőleges sztereó igazítás (`--stereo-vfix 1`).
  - **2D 360° mono videó (`scfg=360`):** **North Lock** irány- és horizontzárás (ZUPT dinamikus giroszkóp-bias követéssel), automata 4-DOF + **lokális 2D `(dx, dy)` varrat-igazítás** (`5°` keskeny varrat, IMU mozgásérzékelő `--seam-align-stride`), optikai `dehaze` és **2-menetes 3D gömbi érintősíkos temporális foltpótlás**.
  - **3D 180° SBS JPG (`Scfg=180`):** 4-paraméteres sztereó foltjavítás, gömbi `PosePitch/PoseRoll` horizont-vízszintezés (+ GPano nullázás), valós idejű horizont + 4 sarok függőleges sztereó igazítás (`--stereo-vfix 1`), automata GPU bilaterális zajszűrés + CAS élesítés.
  - **2D 360° mono JPG (`Scfg=360`):** lencsefolt-maszk + optikai `dehaze_360_lens`, `±180°` varratmentes 360° horizont-vízszintezés, automata zajszűrés + CAS élesítés.
- **IMU stabilizáció és képjavítás:** `bmdt` TLV telemetria (`500 Hz` IMU, `30 Hz` ISO és záridő), Mahony PI szenzorfúzió automata `kp/ki` értékkel, dinamikus záridő-alapú `sync_ms`, `15 ms` rolling shutter kompenzáció, automata klip-/képszintű fehéregyensúly korrekció (`--auto-wb 1`, lineáris medián kromatikusság csúcsfény-védelemmel és diszkó/színpadi fény védelemmel), `FlatNoise + ISO` alapú automata zajszűrés és zajküszöbös (coring) CAS élesítés, valamint opcionális **2× FPS AI képkocka-interpoláció** (`--interp 1`, **RIFE v4.25**, igény szerinti ~24 MB letöltés, MIT licenc) és **adaptív FastDVDnet AI zajszűrés** (`--ai-denoise 1`, **FastDVDnet**, 5-kockás temporális MP4-hez és `0,85×` szigmájú, `≤ 9,5`-re korlátozott térbeli szűrés JPG-hez, igény szerinti ~9,5 MB letöltés, MIT licenc, `≥10 GB` VRAM).
- **VLC- és Quest 3-kompatibilis spatial metaadat:** Spatial Media v1 (`exiftool`: `Spherical=true`, `Stitched=true`, `ProjectionType=equirectangular`, `StereoMode=left-right` / `mono`) + szabvány `2:1` `XMP-GPano` (`PoseHeading/Pitch/Roll=0`) JPG fotókhoz (`_180_LR_SBS.jpg` / `_360.jpg`), valamint bináris Spatial Media v2 (`st3d` + `sv3d/equi`) MP4 box injektálás mind **3D 180° SBS** (`st3d=2`, `half_equirectangular`, `0x40000000` bounds), mind **2D 360° `mono`** (`st3d=0`) videóknál.
- **Hordozható Release binárisok (Windows és macOS Apple Silicon):** beágyazott `uv`-vel első indításkor automatikusan letölti a gépnek megfelelő **PyTorch CUDA (`cu124`)**, **Apple Silicon MPS** vagy **CPU** futtatókörnyezetet, valamint szükség esetén az `ffmpeg`, `ffprobe` és `exiftool` binárisokat. Windowson **10-bit HEVC NVENC**, macOS-en hardveres **10-bit HEVC VideoToolbox** (`hevc_videotoolbox`) enkódert használ.
- **Automatikus Win + Mac build:** minden új `v*` tag push-ra a GitHub Actions ([`.github/workflows/release.yml`](.github/workflows/release.yml)) automatikusan lefordítja és a Release alá csatolja mind a `vuze_cuda_render.exe` (Windows x64), mind a `vuze_cuda_render-macos.zip` (macOS Universal — Apple Silicon & Intel) csomagot.
- **CPU fallback:** NVIDIA CUDA nélkül automatikusan CPU / `libx265` módban fut (8 GB-os NVIDIA GPU-n is biztonságosan működik, valós GPU memóriaigény ~2,1–2,3 GB).
- **DVD VOB / VHS restauráló mód (`Mode: VOB`):** a DVD Title Set részeit (`VTS_XX_1..N.VOB`, menük kihagyásával) egyetlen filmként kezeli, `idet`-tel felismeri a váltottsorosságot (`50i/60i → bwdif` valódi `50p/60p`, `≥50 Hz`-en a RIFE automatikusan kikapcsol; `25p/30p`-nél engedélyezett), VHS színzaj-szűrést és opcionális óvatos **FastDVDnet**-et (`sigma 4..6`) alkalmaz felskálázás előtt, és `600 px` alatti magasságnál alapértelmezettként bekapcsolja az opcionális **SPAN `2×` AI Upscale**-t (`2xNomosUni_span_multijpg_ldl`, Apache-2.0 / CC BY 4.0, ~8,5 MB igény szerinti letöltés; pl. `720×576 → 1440×1080` 10-bit HEVC + AAC 256k).

---

## Gyors indítás

### A) Hordozható Windows EXE (ajánlott)

1. Töltsd le a **`vuze_cuda_render.exe`** fájlt a [Releases](../../releases) oldalról.
2. **Grafikus felület (UI):** indítsd el dupla kattintással (vagy `vuze_cuda_render.exe --ui=1`).
3. **Parancssori mód (CLI):** adj meg fájlokat vagy kapcsolókat:
   ```powershell
   vuze_cuda_render.exe HET_2755.MP4
   vuze_cuda_render.exe *.JPG -q 2
   ```
4. **Első indítás:** az EXE mellé (vagy írásvédett helyen a `%LOCALAPPDATA%\VuzeRender\` mappába) automatikusan letölti a Python 3.12 + PyTorch CUDA/CPU futtatókörnyezetet (`runtime\`) és a hiányzó `ffmpeg`/`ffprobe`/`exiftool` eszközöket (`bin\`).
   - `--setup` — futtatókörnyezet újraellenőrzése / javítása
   - `--cpu-runtime` — CPU-s PyTorch kényszerítése (CUDA nélkül)

### B) macOS Universal (Apple Silicon M1–M4 és Intel)

1. Töltsd le a **`vuze_cuda_render-macos.zip`** fájlt a [Releases](../../releases) oldalról és csomagold ki.
2. **Első indítás (macOS Gatekeeper):** jobb klikk a **`Launch Vuze XR Render.command`** fájlra → **Megnyitás** (vagy Terminálban: `xattr -cr . && ./"Launch Vuze XR Render.command"`).
3. Apple Siliconon **MPS GPU**-t és hardveres **10-bit HEVC (`hevc_videotoolbox`)** enkódert használ (Intel Mac-en CPU módban fut). Első indításkor automatikusan letölti a hivatalos Astral `uv`-t, a Python 3.12 + PyTorch környezetet és a hiányzó `ffmpeg`/`exiftool` eszközöket kizárólag a kicsomagolt mappába (gyorsabb opció: `brew install ffmpeg exiftool`).

### C) Futtatás forráskódból

**Követelmények:** Python 3.12 + `.venv` (`torch`, `numpy`, `pyyaml`, beépített `tkinter`), valamint `ffmpeg`, `ffprobe` és `exiftool` a `PATH`-ban.

```powershell
# Grafikus felület (fájl argumentum nélkül automatikusan ez indul)
python vuze_cuda_render.py
python vuze_cuda_render.py --ui=1

# Parancssori mód kényszerítése
python vuze_cuda_render.py --ui=0
```

---

## Grafikus felület (UI)

1. **`OPEN DIR`** — válaszd ki a forráskönyvtárat. A bal oldali listában megjelenik minden támogatott fájl (`Name`, `Type`, `Fix`, `Size`, `Date`, `Status`) automatikusan felismert típussal (`3D 180 MP4`, `2D 360 MP4`, `3D 180 JPG`, `2D 360 JPG`) és `ON` / `ON (N)` / `—` lencsefix jelzéssel.
2. **`SAVE DIR`** — válaszd ki a mentési könyvtárat (ha nincs megadva, az `OPEN DIR`-be ment).
3. **`OPEN`, `Show Fix`, `Mark Lens Damage`, `Save Fix` / `Add Fix` és `Delete Fix`** — a kijelölt fájl előnézete a jobb oldalon nyílik meg, és **egérgörgővel `1×–10×` nagyítható** (jobb/középső egérgomb húzással mozgatható). A **`Show Fix`** jelölőnégyzettel (alapból bepipálva) számozott **piros kereszt (`#1`, `#2`, ...)** mutatja a mentett lencsehibák helyét minden megnyitott fotón és videón. Egy **3D 180° SBS JPG** fotón a `Mark Lens Damage` gombbal kattints a sérülés **pontos közepére** (sárga **`NEW`** kereszt jelzi), majd a **`Save Fix`** (további foltoknál **`Add Fix`**) gombbal add hozzá a profilhoz a `lens_masks\` mappába. **Tipp:** csak a legszükségesebb hibákat jelöld be, mert minden egyes folt számításigényes és növeli a renderidőt. A **`Delete Fix`** gombbal több folt esetén külön ablakból választhatod ki a törlendő foltot (vagy törölheted az összeset).
4. **Opcionális `Enable AI Denoise` / `AI Denoise`, `Enable 2x FPS` / `2x FPS` és `CONVERT`** — a felső sáv **`Enable AI Denoise`** kapcsolójával kérhető a **FastDVDnet** AI zajszűrés (`≥10 GB` VRAM, egyszeri ~9,5 MB letöltés, lámpa-álló detektálással csak sötét/zajos MP4 videókon és JPG fotókon aktiválódik, nincs fájlnév-utótag), az **`Enable 2x FPS`** kapcsolóval pedig a **RIFE v4.25** AI képkocka-duplázás (`30 → 60 fps`, `_60fps` utótag, egyszeri ~24 MB letöltés). Letöltés után a feliratok **`AI Denoise`**-ra és **`2x FPS`**-re rövidülnek. Jelölj ki egy vagy több sort (**`Shift`**, **`Ctrl`**, **`Ctrl+A`**, vagy **`Select All`** / **`Clear`**), majd kattints a **`CONVERT`** gombra. A fájlok sorban, alapértelmezett beállításokkal készülnek el; alul követhető az összesített és az aktuális fájl állapota + élő napló. A **`STOP`** gomb biztonságosan megszakítja a futást (félkész MP4 törlése). A jobb felső **`INFO`** gombbal bármikor megnyitható a verzió-/modell-állapot és az összes kötelező nyílt forráskódú licenc.

---

## Lencsefix használata lépésről lépésre (UI)

A **Lens Fix** lényege, hogy a lencsesérülés fix helyen van a kamera szenzorán, ezért **kameránként elég egyszer** beállítani. A program a kamera szériaszáma alapján elmenti a maszkot a `lens_masks\` mappába, és utána **automatikusan** alkalmazza minden ebből a kamerából származó **3D 180° / 2D 360° fotóra és videóra** (a bal oldali listában a `Fix` oszlopban `ON` vagy `ON (N)` jelzi).

> **Fontos szabályok:**
> - **Kalibrálni csak 3D 180° SBS JPG fotón lehet** (ott látja a másik, ép lencse is ugyanazt a területet), de a mentett maszk a **360°-os fotókon és videókon is** automatikusan működik.
> - **Minél kevesebb foltot jelölj meg** — csak a tényleg zavaró sérüléseket, mert minden egyes folt növeli a renderidőt.

### 1. Lencsehiba hozzáadása (első és további foltok)

1. **`OPEN DIR`** → válaszd ki a mappát, ahol van legalább egy jó részletgazdag **3D 180° JPG** fotó (a csempe, szekrény, textúrás felület ideális a pontos méréshez).
2. Kattints egy **3D 180° JPG** sorra → **`OPEN`** (vagy dupla kattintás).
3. **Egérgörgővel nagyíts rá (`1×–10×`)** a homályos foltra; jobb/középső egérgombbal (vagy sima bal húzással, amíg a jelölés ki van kapcsolva) mozgasd középre.
4. Kattints a **`Mark Lens Damage`** gombra → **`Mark Lens Damage: ON`** állapotba vált, a kurzor célkereszt lesz.
5. Kattints a sérülés **pontos közepére** → megjelenik a **sárga `NEW` kereszt** (ha mellément, nyugodtan kattinthatsz újra, áthelyezi).
6. Kattints a **`Save Fix`** gombra (ha már van mentett folt, a gomb felirata **`Add Fix`**).
   - Lefut a kalibrálás, a státusz zöldre vált (**`Lens Fix: ACTIVE (1 spot, ...)`**), a képen megjelenik a számozott **piros `#1` kereszt**, a listában pedig `ON` (több foltnál `ON (2)`).
7. **További folt hozzáadásához:** ismételd meg a **3–6. lépést** a következő sérülésen (**`Add Fix`** gombbal hozzáadja a meglévőhöz, `#2` néven).

### 2. Meglévő lencsehiba javítása (pontosítása / áthelyezése)

Mivel az **`Add Fix`** nem felülír, hanem új foltot ad hozzá, javításhoz ez a pontos sorrend:

1. Nyiss meg egy képet a kamerából (`OPEN`), és nézd meg a **`Show Fix`** pipával, melyik számozott piros kereszt (`#1`, `#2`…) van rossz helyen.
2. Kattints a **`Delete Fix`** gombra, és töröld azt a hibás foltot (1 foltnál `Yes`, többnél jelöld ki a listában a számát → **`Delete Selected`**).
3. *(Opcionálisan nyiss meg egy élesebb, részletgazdagabb **3D 180° JPG** képet, ha az előző túl sima/sötét volt.)*
4. **`Mark Lens Damage`** → nagyíts rá, kattints a folt **pontosabb közepére** → **`Save Fix`** (vagy **`Add Fix`**).

### 3. Lencsehiba törlése (egy folt vagy az összes)

1. Nyiss meg bármilyen fotót vagy videót az adott kamerából (`OPEN`), hogy a zöld **`Lens Fix: ACTIVE (...)`** megjelenjen.
2. Kattints a **`Delete Fix`** gombra:
   - **Ha 1 folt van:** megerősítés → **`Yes`**. A profil törlődik, a `Lens Fix` kikapcsol (`OFF`, a listában `—`).
   - **Ha 2 vagy több folt van:** megnyílik egy választóablak a számozott listával (`#1`, `#2`…, ami megegyezik a képen látható piros számokkal):
     - **Csak egy folt eltávolítása:** jelöld ki a listában → **`Delete Selected`**.
     - **Összes folt eltávolítása:** **`Delete All`** → megerősítés.

### 4. Ellenőrzés és renderelés

- A **`Show Fix`** jelölőnégyzettel (alapból bepipálva) bármelyik megnyitott 180°/360° fotón és videón azonnal látod a piros `#1`, `#2` keresztekkel, hol fog dolgozni a javítás.
- Ha minden rendben, a bal oldali listában jelöld ki a fájlokat (`Shift` / `Ctrl` / `Select All`) → **`CONVERT`**, és a lencsejavítás automatikusan lefut minden `ON` / `ON (N)` jelű fájlon.

---

## Parancssori használat (`vuze_cuda_render.py`)

```powershell
# Alapértelmezett: 10-bit Main 10, stabilizáció + vízszintezés, auto zajszűrés/élesítés, auto lencsejavítás
python vuze_cuda_render.py input.MP4

# Lágyabb svenk + rolling shutter kompenzáció
python vuze_cuda_render.py input.MP4 --smooth 2.0 --rs-ms 15

# Lencsejavítás kikapcsolása vagy pontosabb Pass 1 követés
python vuze_cuda_render.py input.MP4 --lens-repair off
python vuze_cuda_render.py input.MP4 --repair-stride 1 --repair-strength 1.0

# Vuze XR JPG fotók (automatikus 3D 180° SBS / 2D 360° mono felismerés)
python vuze_cuda_render.py photo_180.JPG
python vuze_cuda_render.py photo_360.JPG
python vuze_cuda_render.py *.JPG -q 2
```

### Főbb parancssori kapcsolók

| Kapcsoló | Alapérték | Leírás |
| --- | --- | --- |
| `input` | *(opcionális)* | Nyers Vuze XR MP4 vagy összefűzött JPG fájl(ok) (pl. `*.JPG`); üresen UI mód indul |
| `--ui [0\|1]` | auto | Grafikus felület (`1` = be, `0` = ki / csak parancssor) |
| `-o`, `--output` | automatikus | Kimeneti útvonal (csak 1 bemenetnél; alap: `_180_SBS_hevc.mp4` / `_360_hevc.mp4` / `_180_LR_SBS.jpg` / `_360.jpg`) |
| `-q`, `--jpeg-quality` | `2` | JPG mód: FFmpeg JPEG minőség (kisebb = jobb) |
| `--stab` | `both` | Stabilizáció mód: `none`, `shake`, `horizon`, `both` |
| `--eye` | `2880` | Egy szem felbontása px-ben (`2880` → `5760×2880`, páros szám kell) |
| `--cq` | `17` | NVENC / `libx265` minőség (kisebb = jobb minőség, nagyobb fájl) |
| `--smooth` | `0.8` | Zero-fázisú Gauss-simítás erőssége másodpercben (pl. `0.5–2.0`) |
| `--imu-map` | `-y,x,z` | IMU → kamera tengelyleképezés |
| `--sync-ms` | `auto` | Dinamikus `bmdt` záridő-alapú IMU időeltolás (`T_base - 0.5·shutter[i]`), mozgó klipnél optikai `T_base` kalibrációval |
| `--gyro-scale` | `1.0` | Finomhangoló giroszkóp szorzó (`deg/s → rad/s` automatikus) |
| `--kp` | `auto` | Mahony gravitációs arányos visszacsatolás (`auto`: mozgó=`0.05`, nyugodt=`0.15`) |
| `--ki` | `auto` | Mahony giroszkóp bias integráló erősség (`auto`: mozgó=`0.01`, nyugodt=`0.02`) |
| `--swap-eyes` | ki | Bal/jobb kimeneti szemek felcserélése |
| `--all-audio` | ki | Összes hangsáv átmásolása (ne csak az első) |
| `--8bit` | ki | Régi 8-bites `yuv420p` kimenet (alap: 10-bit HEVC Main 10 `p010le`) |
| `--sharpen [0.0–1.0]` | `auto` (`const=0.35`) | GPU zajküszöbös (coring) CAS élesítés + `bicubic` UV (`0` = ki) |
| `--denoise [0.0–1.0]` | `auto` (`const=0.35`) | GPU élvédő bilaterális zajszűrő Y és UV síkon (`0` = ki) |
| `--rs-ms [ms]` | `15.0` | Rolling shutter kompenzáció kiolvasási ideje ms-ban (`0` = ki) |
| `--lens-repair` | `auto` | Lencsehiba-javítás: `auto` (szériaszám alapján), `off`, vagy profil `.json` útvonal |
| `--repair-strength` | `1.0` | Lencsehiba-javítás erősség-szorzó |
| `--repair-stride` | `2` | 180° `Pass 1` követés lépésköze (`1` = minden frame, `2` = gyorsabb) |
| `--no-seam-align` | ki | 360° mód: automata 4-DOF és lokális 2D varrat-igazítás kikapcsolása |
| `--seam-align-stride` | `2` | 360° mód: lokális 2D varrat-igazítás lépésköze (gyors fordulatnál automata `1`; `1` = minden képkockán) |
| `--no-temporal-repair` | ki | 360° mód: időbeli (temporális) lencsefolt-pótlás kikapcsolása |
| `--mask-expand` | `36.0` | 360° mód: lencsefolt-maszk kiterjesztése a külső fátyol-udvarra px-ben (`0` = ki) |
| `--northlock` | `1` | 360° mód: iránytartás / World Lock (`1` = be [ZUPT + fix észak/horizont], `0` = ki / követő svenk) |
| `--stereo-vfix` | `1` | 3D 180° SBS mód: valós idejű horizont + 4 sarok függőleges sztereó igazítás (`1` = be, `0` = ki) |
| `--auto-wb` | `1` | Automata fehéregyensúly (WB) színkorrekció (`1` = be [videónál klipenként fix], `0` = ki) |
| `--interp` | `0` | 2× FPS AI képkocka-interpoláció (**RIFE v4.25**, MIT; `1` = be [igény szerinti ~24 MB letöltés, `_60fps` utótag], `0` = ki). 3D 180° SBS-nél közös binokuláris vágáspont-detektálás, 2D 360°-nál ciklikus `±180°` varrat-kezelés |
| `--interp-scale` | `0.5` | RIFE optikai áramlás skála (`0.5` = legjobb minőség [alap], `0.25` = gyorsabb) |
| `--ai-denoise` | `0` | Adaptív **FastDVDnet** AI zajszűrés MP4 videókhoz (5-kockás temporális) és JPG fotókhoz (térbeli `0,85×` szigma, `≤ 9,5`-re korlátozva; MIT; `1` = be, `≥10 GB` VRAM / tiling nélkül, ~9,5 MB igény szerinti letöltés, nincs utótag). Lámpa-álló jelenetelemzés (`ISO` + `P25(Y)` + sötét `FlatNoise`) |
| `--ai-denoise-strength` | `1.0` | FastDVDnet AI zajszűrés erősség-szorzó |
| `--tag-only` | ki | Csak VLC- és Quest 3-kompatibilis spatial metaadat beleírása (`mono` / `left-right`, renderelés nélkül) |

---

## Kimeneti fájlnevek és spatial metaadatok

Minden legenerált fájl automatikusan megkapja azt a fájlnév-utótagot és spatial metaadatot, amely a natív VR lejátszáshoz szükséges (beleértve a **Meta Quest 3**-at és a **VLC**-t):

| Fájltípus | Alap fájlnév | Spatial Media v2 MP4 boxok | EXIF / XMP tagek (`exiftool`) |
| --- | --- | --- | --- |
| **3D 180° SBS MP4** | `<név>_180_SBS_hevc.mp4` *(`--interp 1`: `_180_SBS_60fps_hevc.mp4`)* | `st3d` (`mode=2`, left-right) + `sv3d` → `svhd`, `proj` → `prhd` (`0,0,0`), `equi` (`top=0`, `bottom=0`, `left=0x40000000`, `right=0x40000000`) | `XMP-GSpherical:Spherical=true`, `Stitched=true`, `StereoMode=left-right`, `ProjectionType=half_equirectangular` |
| **2D 360° mono MP4** | `<név>_360_hevc.mp4` *(`--interp 1`: `_360_60fps_hevc.mp4`)* | `st3d` (`mode=0`, mono) + `sv3d` → `svhd`, `proj` → `prhd` (`0,0,0`), `equi` (`top=0`, `bottom=0`, `left=0`, `right=0`) | `XMP-GSpherical:Spherical=true`, `Stitched=true`, `StereoMode=mono`, `ProjectionType=equirectangular` |
| **3D 180° SBS JPG** | `<név>_180_LR_SBS.jpg` | *(nem értelmezett — JPEG)* | Eredeti EXIF átmásolva (`-TagsFromFile ... -all:all`) + `XMP-GSpherical:Spherical=true`, `Stitched=true`, `ProjectionType=equirectangular`, `StereoMode=left-right` + `XMP-GPano:ProjectionType=equirectangular`, `UsePanoramaViewer=True`, `FullPanoWidthPixels=W`, `FullPanoHeightPixels=H`, `CroppedAreaImageWidthPixels=W`, `CroppedAreaImageHeightPixels=H`, `CroppedAreaLeftPixels=0`, `CroppedAreaTopPixels=0`, `PoseHeadingDegrees=0`, `PosePitchDegrees=0`, `PoseRollDegrees=0` *(vízszintezéskor)* |
| **2D 360° mono JPG** | `<név>_360.jpg` | *(nem értelmezett — JPEG)* | Eredeti EXIF átmásolva (`-TagsFromFile ... -all:all`) + `XMP-GSpherical:Spherical=true`, `Stitched=true`, `ProjectionType=equirectangular`, `StereoMode=mono` + `XMP-GPano:ProjectionType=equirectangular`, `UsePanoramaViewer=True`, `FullPanoWidthPixels=W`, `FullPanoHeightPixels=H`, `CroppedAreaImageWidthPixels=W`, `CroppedAreaImageHeightPixels=H`, `CroppedAreaLeftPixels=0`, `CroppedAreaTopPixels=0`, `PoseHeadingDegrees=0`, `PosePitchDegrees=0`, `PoseRollDegrees=0` *(vízszintezéskor)* |

### Hogyan használja ezeket a Meta Quest 3 és a többi VR lejátszó?

- **3D 180° SBS MP4:** a Meta Quest 3 sztereó MP4 automatikus felismerésénél **figyelmen kívül hagyja a fájlnévben lévő kulcsszavakat** (`180`, `SBS`, `LR`, `3D`). A bináris **Spatial Media v2** boxok (`st3d=2` + `sv3d/equi` `0x40000000` félgömb határok) és a v1 `ProjectionType=half_equirectangular` alapján nyitja meg egyből immerzív 3D 180° módban, kézi átkapcsolás nélkül.
- **2D 360° mono MP4:** az `st3d=0` + teljes gömbös `sv3d/equi` (`0,0,0,0`) + `ProjectionType=equirectangular` kombinációval nyílik meg közvetlenül 360° mono módban Quest 3-on és VLC-ben.
- **3D 180° SBS JPG:** a Quest 3 galériája tiszta `2:1` `XMP-GPano` határokat (`CroppedAreaLeftPixels=0`, `PoseHeading/Pitch/Roll=0`) és `XMP-GSpherical:StereoMode=left-right` taget vár, hogy azonnal immerzív VR180-ként jelenítse meg a képet. A `_180_LR_SBS.jpg` fájlnévvégződés pedig biztosítja, hogy a fájlnév alapján felismerő külső VR lejátszók (`_LR_` vagy `_SBS_`) is automatikusan sztereónak érzékeljék.
- **2D 360° mono JPG:** az `XMP-GSpherical:StereoMode=mono` és a vízszintezett `2:1` `XMP-GPano` metaadatokkal azonnal teljes 360°-os panorámaként nyílik meg.

### Megőrzött MP4 szenzor-telemetria és kamera metaadatok

A konvertált MP4 fájlok automatikusan megőrzik a Vuze XR-kompatibilis telemetriát (a nyers `cali` atom és az 500 Hz-es giroszkóp nélkül), így későbbi utófeldolgozáshoz is elérhető a pontos expozíciós és rázkódási görbe:

- **`moov/udta/bmdt` (Vuze XR little-endian TLV formátum, fejléc `<HBB` = `length, rtype, ch`, teljes méret `2 + length`):**
  - `rtype=0` (**30 Hz**-re ritkítva, `<Q6f`): `ts_us`, a stabilizált kép koordinátarendszerébe elforgatott gyorsulás `(ax, ay, az)` (`~1 g` magnitúdóval és valós lineáris G-rázkódással), nullázott giroszkóppal `(0, 0, 0)`.
  - `rtype=2` (**30 Hz**, mindkét lencse, `<Q2f3IH`): `ts_us`, `shutter_s`, képkocka-periódus `fper_s`, kamera AWB szorzók `(wr, wg, wb)` és `iso`.
  - `rtype=3` (**1 Hz**, `<Qf`): `ts_us`, kamerahőmérséklet (`temp_C`).
  - `rtype=10` (**30 Hz**, opcionális, `<Q2f`): `ts_us`, `fastdvdnet_sigma`, `fastdvdnet_alpha` *(`--ai-denoise 1` esetén; `0` = kihagyott/világos képkocka)*.
- **`moov/udta/vdoc` (UTF-8 JSON séma):** önmagát dokumentáló, offline is olvasható leírás a `bmdt` TLV pontos `struct` szerkezetével, `imu_map`-pel, `source_fps`-szel, a kísérő atomokkal és a repo URL-lel (`~400 bájt`, a lejátszók átugorják).
- **`moov/udta/slno` és `scfg`:** kamera szériaszám és felvételi mód (`180` / `360`).
- **Szabványos MP4 / XMP tagek:** eredeti `creation_time` (`-map_metadata 1`), `Make=Humaneyes`, `Model=Vuze XR`, `XMP-exifEX:SerialNumber` / `XMP-aux:SerialNumber`, `CreatorTool=vuze_cuda_render`, valamint ember által olvasható összefoglaló + `udta:bmdt` / `udta:vdoc` mutató a `Comment` / `Description` mezőben (`ISO`, `Shutter`, `Temp`, `G-shake`, `stab`, `auto-wb`, `denoise`, `sharpen`, `stereo-vfix`, `lens-repair`, `RIFE-v4.25`).

---

## Lencsesérülés kalibrálás (`vuze_lens_repair.py`)

A lencsesérülés (karc, homályos folt) helye fix a kamera szenzorán, ezért **kameránként elég egyszer kalibrálni** — akár a grafikus felületen (`Mark Lens Damage` → `Save Fix`), akár parancssorból:

| Előtte — Kijelölt lencsesérülés (#1) | Utána — Javított eredmény |
| :---: | :---: |
| ![Kinagyított lencsesérülés folt #1 piros kereszttel](docs/lens_damage_zoom.jpg) | ![Javított lencsesérülés eredmény](docs/lens_damage_repaired.jpg) |

```powershell
# Interaktív kijelölés videóból (kattintás a folt közepére)
python vuze_lens_repair.py calibrate video1.MP4 video2.MP4

# Parancssori kalibrálás ismert SBS koordinátával
python vuze_lens_repair.py calibrate video1.MP4 video2.MP4 --seed 3218,1417

# Kalibrálás 3D 180° SBS JPG fotókból
python vuze_lens_repair.py calibrate *.JPG --seed 3218,1417

# Önálló 3D 180° SBS JPG foltjavítás (vízszintezés és zajszűrés nélkül)
python vuze_lens_repair.py repair-jpg photo_180.JPG
```

### Hogyan működik?
1. A kiválasztott középpont körül ROI ablakot nyit a sérült szemen és keresősávot az ép másik szemen.
2. MP4-ből alapból **24 mintát** (vagy az összes megadott 180° JPG-t) megvizsgál textúra-kapuzott, 4-paraméteres sík-illesztett sztereó igazítással (`dx = a + b·x + c·y, dy = d0`).
3. Kombinálja az élességvesztést (`72%`) és a szürke fátylat/színeltérést (`28%`), majd 8-iterációs Newton–Raphson polinom-inverzióval visszavetíti a teljes nyers `3040×3040` szenzorra.
4. A `lens_masks/` mappába menti a maszkot (`<serial>_<CAM>.png`), a kamera-profilt (`<serial>_defect.json`) és az ellenőrző előnézetet (`<serial>_preview.png`).

**Példa profil JSON (`lens_masks/VXR1234567890_defect.json`):**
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
> **Több sérülés ugyanazon a kamerán:** a grafikus felületen nyiss meg egy 3D 180° SBS JPG fotót, jelöld ki a következő sérülés pontos közepét, majd kattints az **`Add Fix`** gombra (érdemes minél kevesebb foltot kijelölni, mert minden hiba számításigényes). Parancssorban továbbra is kalibrálhatod a második foltot egy másik `--out-dir` mappába, és felveheted új elemként a `"defects": [...]` listába.

### `calibrate` kapcsolók

| Kapcsoló | Alapérték | Leírás |
| --- | --- | --- |
| `inputs` | *(kötelező)* | Nyers Vuze MP4 vagy 3D 180° SBS JPG fájlok (glob minta is működik) |
| `--seed` | *(interaktív ablak)* | Sérülés közepe teljes SBS képen, pl. `3218,1417` |
| `--samples` | `24` | MP4-ből mintavételezett képkockák száma összesen |
| `--serial` | *(automatikus)* | Kamera szériaszám felülbírálása (`slno` / `XMP-app:Slno`) |
| `--strength` | `1.15` | Alapértelmezett javítási erősség a profil JSON-ban |
| `--out-dir` | `lens_masks` | Kimeneti mappa |

### `repair-jpg` kapcsolók

| Kapcsoló | Alapérték | Leírás |
| --- | --- | --- |
| `inputs` | *(kötelező)* | 3D 180° SBS JPG fájlok vagy glob minta (pl. `*.JPG`) |
| `-o`, `--output` | `<input>_repaired.jpg` | Kimeneti JPG útvonal (csak 1 bemenetnél) |
| `--suffix` | `_repaired` | Kimeneti fájlnév utótag |
| `--profile` | `auto` | `auto` vagy konkrét `*_defect.json` útvonal |
| `--strength` | `1.0` | Javítás erősség-szorzó |
| `--seed` | *(automatikus)* | Kézi középpont felülbírálás (pl. `3218,1417`) |
| `-q`, `--quality` | `2` | FFmpeg JPEG minőség (kisebb = jobb) |

---

## Hordozható EXE fordítása (`build_exe.bat`)

Szükséges hozzá: `pyinstaller` a `.venv`-ben (`.venv\Scripts\python.exe -m pip install pyinstaller`) és `uv.exe` a `PATH`-ban (vagy `%USERPROFILE%\.local\bin\uv.exe`).

```powershell
.\build_exe.bat
```

Az elkészülő **`dist\vuze_cuda_render.exe`** (~24 MB) egyetlen önálló fájl, amely tartalmazza a launchert, a Python modulokat és a beágyazott `uv.exe`-t.

---

## Projektfájlok

| Fájl / Mappa | Szerepe |
| --- | --- |
| `vuze_cuda_render.py` | Főprogram (GUI + CLI): 3D 180° SBS és 2D 360° mono MP4/JPG feldolgozó motor |
| `vuze_ui.py` | Tkinter grafikus felület (több soros kijelölés, `1×–10×` nagyítható előnézet, `Mark Lens Damage`) |
| `vuze_lens_repair.py` | Lencsesérülés-kalibráló (`calibrate`), sztereó JPG javító (`repair-jpg`) és 4p / 3D gömbi temporális motor |
| `vuze_rife.py` | Opcionális, igény szerint letöltődő RIFE v4.25 (`IFNet_HDv3`) 2× FPS AI képkocka-interpoláló (MIT licenc, [`hzwer/Practical-RIFE`](https://github.com/hzwer/Practical-RIFE) alapján) |
| `vuze_fastdvdnet.py` | Opcionális, igény szerint letöltődő adaptív FastDVDnet AI zajszűrő MP4-hez (5-kockás temporális) és JPG-hez (térbeli `0,85×` szigma, `≤ 9,5`-re korlátozva) (MIT licenc, [`m-tassano/fastdvdnet`](https://github.com/m-tassano/fastdvdnet) alapján) |
| `vuze_upscale.py` | Opcionális, igény szerint letöltődő SPAN `2×` AI upscaler (`2xNomosUni_span_multijpg_ldl`, Apache-2.0 / CC BY 4.0, tiszta PyTorch + stdlib `.safetensors` betöltő) |
| `vuze_vob.py` | DVD `VIDEO_TS` VOB Title Set kereső, `idet` váltottsorosság-detektor és GPU VHS restauráló motor (`Mode: VOB`) |
| `vuze_launcher.py` | Könnyű stdlib launcher a hordozható EXE-hez (első indításos `uv` runtime + FFmpeg/ExifTool telepítő) |
| `build_exe.bat` | PyInstaller (`--onefile`) fordító szkript |
| `lens_masks/` | Kamera-szériaszám alapú maszkok és profil JSON fájlok |
| `docs/` | UI és lencsehiba előtte/utána képernyőképek (`ui_screenshot.jpg`, `ui_lens_fix.jpg`, `lens_damage_zoom.jpg`, `lens_damage_repaired.jpg`) |
