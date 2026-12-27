# Vuze XR CUDA Render & Lencsehiba-javító

GPU-gyorsított (CUDA / PyTorch + NVENC 10-bit HEVC Main 10) feldolgozó és sztereó lencsesérülés-javító eszközök **Vuze XR VR180 és 2D 360°** videókhoz és fotókhoz.

## Rendszerkövetelmények

- Python virtuális környezet: `.venv` (PyTorch CUDA támogatással, NumPy, PyYAML)
- NVIDIA GPU NVENC támogatással (pl. RTX 3090 — CUDA nélkül automatikus CPU / `libx265` fallback)
- A `PATH`-ban elérhető eszközök: `ffmpeg`, `ffprobe`, `exiftool`
- Interaktív maszk-kijelöléshez: beépített Python `tkinter` (nem igényel külön csomagot)

Környezet aktiválása:
```powershell
C:\VUZE\.venv\Scripts\Activate.ps1
```

---

## Fő fájlok

| Fájl / Mappa | Szerepe |
| --- | --- |
| `vuze_cuda_render.py` | Főprogram (GUI + CLI): bemeneti fájl nélkül / `--ui=1` kapcsolóval megnyitja a grafikus felületet; fájl argumentummal parancssorból dolgozza fel a nyers **MP4** videókat és a kész **JPG** fotókat |
| `vuze_ui.py` | Tkinter grafikus felület (`OPEN DIR`, `SAVE DIR`, fájllista kijelölővel, `OPEN` előnézet + `Foltjelölés`, `CONVERT` folyamatjelzőkkel és élő naplóval) |
| `build_exe.bat` | PyInstaller (`onedir`) EXE fordító szkript (`dist\vuze_cuda_render\vuze_cuda_render.exe`) |
| `vuze_lens_repair.py` | Lencsesérülés kalibrálás (`calibrate`), sztereó JPG fotójavítás (`repair-jpg`) és a közös 4-paraméteres GPU motor |
| `lens_masks/` | Kamera-szériaszám alapú lencsemaszkok (`<serial>_<CAM>.png`), profilok (`<serial>_defect.json`) és ellenőrző előnézetek (`<serial>_preview.png`) |

---

## 0. Grafikus felület (UI) és EXE fordítás

```powershell
# Grafikus felület indítása (fájl argumentum nélkül alapból ez indul)
python vuze_cuda_render.py
python vuze_cuda_render.py --ui=1

# Parancssori mód kényszerítése
python vuze_cuda_render.py --ui=0
```

- **`OPEN DIR` / `SAVE DIR`:** munkakönyvtár és mentési könyvtár választása (ha nincs külön `SAVE DIR`, az `OPEN DIR`-be ment).
- **Bal oldali lista:** több soros kijelölés (`Shift` / `Ctrl` / `Ctrl+A`, illetve `Mind kijelöl` / `Töröl`), fájlnév, automatikus típus (`3D 180 MP4`, `2D 360 MP4`, `3D 180 JPG`, `2D 360 JPG`), méret, dátum és állapot.
- **`OPEN` és `Foltjelölés`:** a kiválasztott fájl előnézete a jobb oldalon jelenik meg. **3D 180° SBS JPG** képen a `Foltjelölés` gombbal a lencsefolt közepére kattintva (`Folt mentése`) azonnal elkészül és mentődik a kamera profilja (`lens_masks\<serial>_defect.json` + PNG maszk).
- **`CONVERT` / `STOP`:** a kijelölt fájlokat sorban, **alapértelmezett paraméterekkel** konvertálja; lent látszik az összesített és az aktuális fájl állapota + élő napló.
- **EXE fordítás:** futtasd a `build_exe.bat` fájlt (a PyInstaller telepítése után: `.venv\Scripts\python.exe -m pip install pyinstaller`). A `dist\vuze_cuda_render\vuze_cuda_render.exe` alapból/argumentum nélkül UI-ban indul, fájlnévvel parancssorban fut. Az `ffmpeg.exe`, `ffprobe.exe` és `exiftool.exe` legyen a `PATH`-ban (vagy az EXE mellett).

---

## 1. Videó renderelés (`vuze_cuda_render.py`)

### Gyors használat

```powershell
# Alapértelmezett: 10-bit Main 10, stabilizáció + vízszintezés, auto zajszűrés/élesítés, auto lencsejavítás
python vuze_cuda_render.py HET_2755.MP4

# Ajánlott extrákkal (rolling shutter + lágyabb svenk)
python vuze_cuda_render.py HET_2755.MP4 --smooth 2.0 --rs-ms 15

# Lencsejavítás kikapcsolása vagy manuális finomhangolás
python vuze_cuda_render.py HET_2755.MP4 --lens-repair off
python vuze_cuda_render.py HET_2755.MP4 --repair-stride 1 --repair-strength 1.0

# Vuze XR JPG fotók (automatikus 3D 180° SBS / 2D 360° mono felismerés, horizontzárás + javítás + zajszűrés/CAS)
python vuze_cuda_render.py HET_2656.JPG
python vuze_cuda_render.py HET_2687.JPG
python vuze_cuda_render.py *.JPG -q 2
```

### JPG mód (`.jpg` / `.jpeg`)
A program kiterjesztés alapján automatikusan JPG módra vált, és az `XMP-app:Scfg` (tartalékként `FullPanoWidthPixels`) alapján felismeri a két formátumot:
- **3D 180° SBS JPG (`Scfg=180`):** 4-paraméteres sík-illesztett lencsehiba-javítás a másik szemből, `PosePitch/PoseRoll` alapú gömbi horizont-vízszintezés (és nullázás az XMP-GPano-ban), automata GPU bilaterális zajszűrés + CAS élesítés, teljes EXIF/XMP megőrzéssel (`<nev>_180_SBS.jpg`).
- **2D 360° mono JPG (`Scfg=360`):** lencsefolt-maszk rávetítése és optikai `dehaze_360_lens` fátyolcsökkentés, körkörösen folytonos (`±180°` varratmentes) 360° gömbi horizont-vízszintezés, automata GPU bilaterális zajszűrés + CAS élesítés, teljes EXIF/XMP megőrzéssel (`<nev>_360.jpg`).

### Mit csinál automatikusan?
- Kiolvassa a nyers MP4 belső atomjait (`cali`, `lcrp`, `rcrp`, `slno`, `bmdt`, `scfg`).
- A `CamCenter.x` alapján helyesen párosítja a két szemet és cropot (`CAM_1` + `lcrp` = bal szem, `CAM_0` + `rcrp` = jobb szem).
- Bájtpontosan feldolgozza a `bmdt` TLV telemetriát (`500 Hz` IMU, `30 Hz` ISO és záridő, `1 Hz` hőmérséklet).
- **Mahony PI szenzorfúzió + zero-fázisú Gauss-simítás + horizontzárás** (`-y,x,z` tengelyleképezés, `up_w = [0, -1, 0]`, aluláteresztő szűrt gyorsulásmérő).
- **Automatikus 180° / 360° felismerés (`scfg` atom):**
  - `scfg = 180` → **3D 180° SBS** (`<nev>_180_SBS_hevc.mp4`, `StereoMode=left-right`, 4p sztereó lencsejavítással)
  - `scfg = 360` → **2D 360° equirectangular** (`<nev>_360_hevc.mp4`, `StereoMode=mono`, **North Lock** alapértelmezett `--northlock 1`: ZUPT dinamikus giroszkóp-bias követés + fix északi irány- és horizontzárás [`pitch=0°, roll=0°, fix kezdő yaw`], `--northlock 0` esetén követő svenk; automata 4-DOF varrat-igazítás + **lokális vízszintes varrat-igazítás (`5°` keskeny varrat)**, lágy fizikai perem-kivezetés `v_soft`, átfedési fényerő/WB illesztés, lencse-független `CAM_0`/`CAM_1` sérüléselkerülés + kiterjesztett maszk [`--mask-expand 36`] + optikai dehaze + **2-menetes 3D gömbi érintősíkos, nulla késésű temporális foltpótlás**)
- **Automata képminőség profil:** 5 képkocka `FlatNoise` mérése + valódi `ISO` érték alapján állítja a bilaterális zajszűrőt és a zajküszöbös (coring) CAS élesítést.
- **Automata lencsehiba-javítás:** ha a `lens_masks/` mappában létezik `<serial>_defect.json` (pl. `VXR1193200203_defect.json`), 180° módban lefuttatja a 2-menetes, 4-paraméteres sík-illesztett GPU javítást, 360° módban pedig bármely sérült lencsén (`CAM_0` vagy `CAM_1`) lágy határral átveszi az ép másik lencse pixeleit, és a nem látott szakaszon maszk-vezérelt optikai dehaze-zel csökkenti a szürke fátylat.
- **Spatial metaadat:** VLC-kompatibilis Spatial Media v1 (`exiftool -n`: kisbetűs `Spherical=true`, `Stitched=true`, `ProjectionType=equirectangular`, `StereoMode=left-right` vagy `mono`) + 360° `mono` módban bináris Spatial Media v2 (`st3d=0` + `sv3d/equi`) MP4 box injektálás (a `--tag-only` kapcsolóval utólag is futtatható renderelés nélkül).

### Összes parancssori kapcsoló (`vuze_cuda_render.py`)

| Kapcsoló | Alapérték | Leírás |
| --- | --- | --- |
| `input` | *(opcionális)* | Nyers Vuze XR MP4 vagy összefűzött JPG fájl(ok) (pl. `*.JPG`); üresen UI mód indul |
| `--ui [0\|1]` | auto | Grafikus felület (`1` = be, `0` = ki / csak parancssor) |
| `-o`, `--output` | automatikus (`_180_SBS_hevc.mp4` / `_360_hevc.mp4` / `_180_SBS.jpg` / `_360.jpg`) | Kimeneti fájl útvonala (csak 1 bemenetnél) |
| `-q`, `--jpeg-quality` | `2` | JPG mód: FFmpeg JPEG minőség (kisebb = jobb) |
| `--stab` | `both` | Stabilizáció mód: `none`, `shake`, `horizon`, `both` |
| `--eye` | `2880` | Egy szem felbontása px-ben (`2880` → `5760×2880`, páros szám kell) |
| `--cq` | `17` | NVENC / x265 minőség (kisebb = jobb minőség, nagyobb fájl) |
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
| `--rs-ms [ms]` | `15.0` (`const=15.0`) | Rolling shutter kompenzáció kiolvasási ideje ms-ban (`0` = ki) |
| `--lens-repair` | `auto` | Lencsehiba-javítás: `auto` (szériaszám alapján), `off`, vagy profil `.json` útvonal |
| `--repair-strength` | `1.0` | Lencsehiba-javítás erősség-szorzó |
| `--repair-stride` | `2` | `Pass 1` követés lépésköze (`1` = minden frame, `2` = ~2× gyorsabb) |
| `--no-seam-align` | ki | 360° mód: automata 4-DOF és lokális 2D varrat-igazítás kikapcsolása |
| `--seam-align-stride` | `2` | 360° mód: lokális 2D varrat-igazítás lépésköze (`2` = minden 2. képkocka, gyors kamera-elfordulásnál automata `1`; `1` = minden képkockán / kihagyás kikapcsolva) |
| `--no-temporal-repair` | ki | 360° mód: időbeli (temporális) lencsefolt-pótlás kikapcsolása |
| `--mask-expand` | `36.0` | 360° mód: lencsefolt-maszk kiterjesztése a külső fátyol-udvarra px-ben (`0` = ki) |
| `--northlock` | `1` | 360° mód: iránytartás / World Lock (`1` = be [ZUPT + fix észak/horizont], `0` = ki / követő svenk) |
| `--tag-only` | ki | Csak VLC-kompatibilis spatial metaadat beleírása (`mono` / `left-right`, renderelés nélkül) |

---

## 2. Lencsesérülés kalibrálás és maszkdetektálás (`vuze_lens_repair.py calibrate`)

A lencsesérülés (karc, homályos folt, kőfelverődés) helye fix a kamera szenzorán, ezért **kameránként elég egyszer kalibrálni**. Utána ugyanaz a maszk működik az összes videón és sztereó JPG fotón (stabilizáció, horizontzárás, rolling shutter és fotó `Pose Pitch/Roll` mellett is).

### A) Milyen felvétel a legjobb a kalibráláshoz?
- **Legjobb:** 1–2 nyers Vuze XR MP4 videó (összesen ~10–30 mp), ahol a sérült lencserész **részletgazdag felületeken** (pl. könyvespolc, csempe, téglafal, fák, bútorok) halad át kb. **1,5–3 méter** távolságban.
- **Működik sztereó JPG-ből is**, de több eltérő hátterű fotó ajánlott, mert egyetlen sima fehér falon nem látszik pontosan a folt külső határa.

### B) Kalibrálás indítása

1. **Interaktív mód (kattintás a folt közepére):**
   ```powershell
   python vuze_lens_repair.py calibrate HET_2755.MP4 HET_2670.MP4
   ```
   Megnyílik egy ablak az első képkockával — **kattints egyszer a szürke/homályos folt közepére** (`ESC` = megszakítás), és automatikusan elindul a detektálás.

2. **Parancssori mód (ha már ismered a középpontot teljes SBS koordinátában):**
   ```powershell
   python vuze_lens_repair.py calibrate HET_2755.MP4 HET_2670.MP4 --seed 3218,1417
   ```
   *(A `--seed` a teljes SBS kép pixelkoordinátája: ha `x` a kép jobb felére esik, a jobb szemet / `CAM_0`-t jelöli ki, ha a bal felére, a bal szemet / `CAM_1`-et.)*

3. **Sztereó JPG-kből történő kalibrálás:**
   ```powershell
   python vuze_lens_repair.py calibrate *.JPG --seed 3218,1417
   ```

### C) Hogyan működik a maszkdetektálás belül?
1. A kiválasztott `--seed` körül létrehoz egy ROI ablakot a sérült szemen és egy keresősávot az ép másik szemen.
2. Alapból **24 egyenletesen elosztott mintát** vesz a megadott videókból (vagy az összes megadott JPG-ből).
3. Minden mintán lefuttatja a **textúra-kapuzott, 4-paraméteres sík-illesztett sztereó igazítást** (`dx = a + b·x + c·y, dy = d0`), amely megkeresi az ép szem pontosan illeszkedő részét (kizárva a sima falakat).
4. Összeveti a sérült és az ép szemet: **élességvesztés** (`72%`, `1 - grad_sérült / grad_ép`) + **szürkés fátyol/színeltérés** (`28%`).
5. A 24 minta súlyozott átlagát kisimítja, levonja a külső ép gyűrű alapzaját, lágyan elhalványítja a szélét, majd **8-iterációs Newton–Raphson polinom-inverzióval** pontosan visszavetíti a teljes `3040×3040`-es nyers szenzor-koordinátarendszerbe.

### D) Létrejövő fájlok (`lens_masks/`)

| Fájl | Tartalom |
| --- | --- |
| `<serial>_<CAM>.png` | Szürkeárnyalatos szenzor-maszk (`3040×3040`, fehér = teljes javítás, fekete = érintetlen). Szükség esetén bármely képszerkesztőben (GIMP, Photoshop) kézzel is finomítható. |
| `<serial>_defect.json` | A kamera-profil: szériaszám, szenzorméret és a sérülések listája. |
| `<serial>_preview.png` | Ellenőrző előnézet (balra eredeti ROI, jobbra a detektált maszk vörös átfedéssel). |

**Példa profil JSON (`lens_masks/VXR1193200203_defect.json`):**
```json
{
  "serial": "VXR1193200203",
  "sensor_size": [3040, 3040],
  "defects": [
    {
      "id": "spot_0",
      "cam_key": "CAM_0",
      "eye": "right",
      "mask_png": "VXR1193200203_CAM_0.png",
      "sensor_center_uv": [440.8, 1455.7],
      "strength": 1.15,
      "slope_reg": 0.04,
      "calibrated_from": ["HET_2755.MP4", "HET_2670.MP4"]
    }
  ]
}
```
> **Több sérülés ugyanazon a kamerán:** Ha egy második folt is lenne (akár a másik lencsén), kalibráld le egy másik `--out-dir` mappába, másold be a PNG-t a `lens_masks/` mappába, és vedd fel új elemként a `"defects": [...]` listába.

### E) `calibrate` kapcsolók

| Kapcsoló | Alapérték | Leírás |
| --- | --- | --- |
| `inputs` | *(kötelező)* | Nyers Vuze MP4 vagy sztereó JPG fájlok (egy vagy több, glob minta is működik) |
| `--seed` | *(interaktív ablak)* | Folt közepe teljes SBS képen, pl. `3218,1417` |
| `--samples` | `24` | MP4-ből mintavételezett képkockák száma összesen |
| `--serial` | *(automatikus)* | Kamera szériaszám felülbírálása (`slno` / `XMP-app:Slno`) |
| `--strength` | `1.15` | Alapértelmezett javítási erősség a profil JSON-ban |
| `--out-dir` | `lens_masks` | Kimeneti mappa |

### F) Ellenőrzés kalibrálás után
1. Nyisd meg a `lens_masks/<serial>_preview.png` fájlt — nézd meg, hogy a vörös átfedés teljesen lefedi-e a homályos foltot (és a külső halvány udvart is).
2. Ha valamelyik irányba finomítani kell, módosítsd kézzel a `<serial>_<CAM>.png`-t vagy futtasd újra a kalibrációt több/részletgazdagabb videóval (`--samples 32`).
3. Készíts egy próbajavítást egy fotón vagy rövid videón (`repair-jpg` / `vuze_cuda_render.py`).

---

## 3. Sztereó JPG fotók javítása (`vuze_lens_repair.py repair-jpg`)

```powershell
# Egyetlen fotó javítása (automatikus profilbetöltés szériaszám alapján)
python vuze_lens_repair.py repair-jpg HET_2656.JPG

# Összes JPG egy mappában
python vuze_lens_repair.py repair-jpg *.JPG

# Egyedi kimeneti fájlnév vagy kézi középpont felülbírálás
python vuze_lens_repair.py repair-jpg HET_2656.JPG -o HET_2656_clean.jpg
python vuze_lens_repair.py repair-jpg HET_2656.JPG --seed 3218,1417 --strength 1.0
```

Vuze XR JPG-knél automatikusan kiolvassa az `XMP-app:Slno`, `XMP-app:Cali`, `PosePitchDegrees` és `PoseRollDegrees` mezőket, korlátozott auto-igazítással követi a fotó konvergencia-eltolását, elvégzi a 4-paraméteres sík-illesztett GPU javítást és simított fényerő/színillesztést, majd `exiftool`-lal **minden eredeti EXIF és `XMP-GPano` VR180 metaadatot** átmásol.

### `repair-jpg` kapcsolók

| Kapcsoló | Alapérték | Leírás |
| --- | --- | --- |
| `inputs` | *(kötelező)* | Sztereó JPG fájlok vagy glob minta (pl. `*.JPG`) |
| `-o`, `--output` | `<input>_repaired.jpg` | Kimeneti JPG útvonal (csak 1 bemenetnél használható) |
| `--suffix` | `_repaired` | Kimeneti fájlnév utótag |
| `--profile` | `auto` | `auto` vagy konkrét `*_defect.json` útvonal |
| `--strength` | `1.0` | Javítás erősség-szorzó |
| `--seed` | *(automatikus)* | Kézi középpont felülbírálás (pl. `3218,1417`) |
| `-q`, `--quality` | `2` | FFmpeg JPEG minőség (kisebb = jobb) |

---

## Meglévő tesztfájlok a mappában

- `2687` — 2D 360 XR stitched photo
- `2758` — 2D 360 XR video
- `2656` — 3D 180 XR stitched photo (jobb szem lencsefolt közepe: `3218,1417`)
- `2670` — 3D 180 XR video
