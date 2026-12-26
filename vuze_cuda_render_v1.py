import os, sys, re, struct, argparse, subprocess, threading, queue
import numpy as np
import yaml
import torch
import torch.nn.functional as F

def extract_vuze_atoms(path): # cali, bmdt, crop es konfig atomok kinyerese
    atoms = {} # eredmeny szotar
    with open(path, "rb") as f: # binaris megnyitas
        f.seek(0, 2) # fajl vegere ugras
        end = f.tell() # teljes fajlmeret
        def scan(start, stop): # rekurziv mp4 box bejaras
            pos = start # aktualis pozicio
            while pos + 8 <= stop: # minimum 8 bajtos box fejlec
                f.seek(pos) # pozicionalas
                size, btype = struct.unpack(">I4s", f.read(8)) # meret es tipus
                hdr = 8 # alap fejlecmeret
                if size == 1: # 64 bites largesize
                    size = struct.unpack(">Q", f.read(8))[0] # valodi meret
                    hdr = 16 # kibovitett fejlecmeret
                elif size == 0: # fajl vegeig tarto box
                    size = stop - pos # hatralevo hossz
                if size < hdr: # korrupt box elleni vegtelen ciklus vedelem
                    break # kilepes
                name = btype.decode("ascii", errors="replace") # olvashato nev
                if name in ("moov", "udta"): # cel kontener boxok
                    scan(pos + hdr, min(pos + size, stop)) # belepes
                elif name in ("cali", "bmdt", "scfg", "pmod", "rcrp", "lcrp"): # cel atomok
                    f.seek(pos + hdr) # payload eleje
                    atoms[name] = f.read(size - hdr) # payload tarolasa
                pos += size # kovetkezo atom
        scan(0, end) # bejaras inditasa
    return atoms # kinyert atomok visszaadasa

def parse_opencv_yaml(raw_bytes): # OpenCV YAML (!!opencv-matrix) beolvasas
    txt = raw_bytes.decode("utf-8", errors="ignore") # dekodolas
    txt = re.sub(r"^%YAML:.*$", "", txt, flags=re.MULTILINE) # YAML direktiva torlese
    txt = txt.replace("!!opencv-matrix", "") # egyedi tag eltavolitasa
    data = yaml.safe_load(txt) # standard yaml parse
    return data["CamModel_V2_Set"] # CAM_0 es CAM_1 szotar

def parse_bmdt_imu(bmdt_bytes): # osszes 0x22 IMU rekord megkeresese gap-csapda nelkul
    pat = b"\x22\x00\x00\x00" # 0x22 rekord tipus jelolo
    ts_list, gyro_list, acc_list = [], [], [] # kimeneti listak
    pos = 0 # kereses kezdete
    last_ts = -1 # monoton idobelyeg ellenorzes
    while True: # vegigszkenneles a teljes bmdt atomon
        pos = bmdt_bytes.find(pat, pos) # kovetkezo 0x22 talalat
        if pos < 0 or pos + 36 > len(bmdt_bytes): # vege vagy nincs eleg bajt
            break # kilepes
        rec_type, ts, ax, ay, az, gx, gy, gz = struct.unpack_from("<IQ6f", bmdt_bytes, pos) # 36 bajt kicsomagolasa
        acc_norm = (ax*ax + ay*ay + az*az) ** 0.5 # gyorsulas vektor hossza
        gyro_ok = (abs(gx) < 2000.0 and abs(gy) < 2000.0 and abs(gz) < 2000.0) # valos tartomany
        if 0.2 < acc_norm < 8.0 and gyro_ok and ts > last_ts and (last_ts < 0 or ts - last_ts < 5000000): # robusztus szures
            ts_list.append(ts) # mikroszekundum idobelyeg
            gyro_list.append([gx, gy, gz]) # szogsebesseg (deg/s)
            acc_list.append([ax, ay, az]) # gyorsulas (g)
            last_ts = ts # utolso ervenyes idobelyeg
            pos += 36 # ervenyes rekord atlepese
        else: # hamis talalat eseten
            pos += 4 # leptetes a kovetkezo 4 bajtos hatarra
    if not ts_list: # ures lista vedelem
        raise ValueError("Nem talalhato ervenyes 0x22 IMU rekord a bmdt atomban.") # hiba
    t = (np.array(ts_list, dtype=np.float64) - ts_list[0]) * 1e-6 # idotengely masodpercben
    gyro = np.deg2rad(np.array(gyro_list, dtype=np.float64)) # deg/s -> rad/s
    acc = np.array(acc_list, dtype=np.float64) # gyorsulas numpy tomb
    med_dt = float(np.median(np.diff(ts_list))) if len(ts_list) > 1 else 0.0 # median idokoz
    print(f"IMU kinyerve: {len(t)} minta ({t[-1]:.2f} mp, median dt={med_dt:.1f} us)") # osszegzes
    return t, gyro, acc # visszaadas

def quat_mul(q1, q2): # Hamilton kvaternio szorzas [w, x, y, z]
    w1, x1, y1, z1 = q1 # elso kvaternio
    w2, x2, y2, z2 = q2 # masodik kvaternio
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2, w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2]) # szorzat

def quat_to_mat(q): # kvaternio -> 3x3 forgatasi matrix
    w, x, y, z = q / (np.linalg.norm(q) + 1e-12) # normalizalas
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)], [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]], dtype=np.float32) # 3x3 matrix

def map_imu_axes(vec, axis_map="y,-x,-z"): # IMU tengelyek lekepezese kamera koord-rendszerre (+X jobb, +Y le, +Z elore)
    idx_map = {"x": 0, "y": 1, "z": 2} # tengely indexek
    parts = [p.strip().lower() for p in axis_map.split(",")] # 3 komponens szetbontasa
    out = np.zeros_like(vec) # kimeneti tomb
    for i, p in enumerate(parts): # vegigjaras X, Y, Z cel tengelyeken
        sign = -1.0 if p.startswith("-") else 1.0 # elojel
        ax = idx_map[p.lstrip("+-")] # forras tengely indexe
        out[:, i] = sign * vec[:, ax] # atmasolas
    return out # lekepezett vektorok

def gaussian_smooth_quats(quats, fps, smooth_sec): # zero-fazisu (oda-vissza) Gauss simitas kvaterniokon
    q = np.copy(quats) # masolat
    for i in range(1, len(q)): # elojel folytonossag (antipodalis ugrasok kiszurese)
        if np.dot(q[i - 1], q[i]) < 0.0: # ellentetes felgomb
            q[i] = -q[i] # atforditas
    sigma = max(smooth_sec * fps * 0.5, 0.5) # Gauss szoras kepkockaban
    rad = max(int(round(3.0 * sigma)), 1) # ablak felszelessege
    x = np.arange(-rad, rad + 1, dtype=np.float64) # kernel koordinatak
    kern = np.exp(-0.5 * (x / sigma) ** 2) # Gauss sulyok
    kern /= kern.sum() # normalizalas
    out = np.zeros_like(q) # simitott tomb
    for c in range(4): # komponensenkenti konvolucio
        padded = np.pad(q[:, c], (rad, rad), mode="edge") # szelkitoltes
        out[:, c] = np.convolve(padded, kern, mode="valid") # zero-fazisu szures
    norms = np.linalg.norm(out, axis=1, keepdims=True) + 1e-12 # normalizalo tenyezok
    return out / norms # egysegkvaterniok

def level_quat_horizon(q, prev_right=None): # roll kiszedese szingularitas-vedelemmel
    R = quat_to_mat(q).astype(np.float64) # kamera -> vilag forgatas
    fwd = R[:, 2] # kamera elore (+Z) iranya a vilagban
    fwd /= (np.linalg.norm(fwd) + 1e-12) # normalizalas
    down = np.array([0.0, 1.0, 0.0], dtype=np.float64) # vilag lefele (+Y)
    right = np.cross(down, fwd) # vizszintes jobb tengely
    rn = np.linalg.norm(right) # hossz ellenorzes
    if rn < 1e-4: # ha pontosan fel/le nez
        ref = prev_right if prev_right is not None else R[:, 0] # elozo jobb tengely fallback
        right = ref - np.dot(ref, fwd) * fwd # merolegesites fwd-re
        right /= (np.linalg.norm(right) + 1e-12) # normalizalas
    else: # normal eset
        right /= rn # normalizalas
    true_down = np.cross(fwd, right) # meroleges lefele tengely (pitch megmarad, roll = 0)
    true_down /= (np.linalg.norm(true_down) + 1e-12) # normalizalas
    return np.column_stack([right, true_down, fwd]).astype(np.float32), right # horizontzart matrix + jobb vektor

def compute_stab_matrices(t_imu, gyro, acc, n_frames, fps, mode, smooth_sec=2.5, imu_map="y,-x,-z", sync_ms=10.0, gyro_scale=1.0, kp=0.5, ki=0.05): # Mahony PI + zero-fazisu Gauss
    if mode == "none": # nincs stabilizacio
        return [np.eye(3, dtype=np.float32) for _ in range(n_frames)] # egysegmatrixok
    g_cam = map_imu_axes(gyro, imu_map) * gyro_scale # giro kamera tengelyeken (rad/s)
    a_cam = map_imu_axes(acc, imu_map) # gyorsulas kamera tengelyeken (g)
    a0 = a_cam[:min(100, len(a_cam))].mean(axis=0) # kezdo gravitacio atlag
    a0 /= (np.linalg.norm(a0) + 1e-12) # normalizalas
    down_w = np.array([0.0, 1.0, 0.0], dtype=np.float64) # vilag lefele vektor (+Y)
    v = np.cross(a0, down_w) # kezdo igazitas tengelye
    c = float(np.clip(np.dot(a0, down_w), -1.0, 1.0)) # koszinusz
    if c > 0.999999: # mar fuggoleges
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) # egysegkvaternio
    elif c < -0.999999: # fejjel lefele
        q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64) # 180 fok Z korul
    else: # altalanos kezdo orientacio
        q = np.array([1.0 + c, v[0], v[1], v[2]], dtype=np.float64) # legrovidebb kvaternio
        q /= np.linalg.norm(q) # normalizalas
    quats = np.zeros((len(t_imu), 4), dtype=np.float64) # 500 Hz orientacio sorozat
    quats[0] = q # elso minta
    err_int = np.zeros(3, dtype=np.float64) # Mahony integralo tag (giro bias becsles)
    for i in range(1, len(t_imu)): # 500 Hz szenzorfuzio
        dt = float(np.clip(t_imu[i] - t_imu[i - 1], 0.0, 0.05)) # idolepes vedett hatarral
        omega = g_cam[i].copy() # nyers szogsebesseg
        anorm = np.linalg.norm(a_cam[i]) # gyorsulas nagysaga
        if 0.8 < anorm < 1.25: # csak nyugodt gravitacional korrigalunk
            a_u = a_cam[i] / anorm # mert gravitacio irany
            R_cur = quat_to_mat(q).astype(np.float64) # aktualis orientacio
            g_est = R_cur.T @ down_w # becsult gravitacio a kamera-terben
            err = np.cross(a_u, g_est) # doleshiba vektor
            err_int += err * dt # bias integralas
            omega += kp * err + ki * err_int # PI drift korrekcio
        ang = np.linalg.norm(omega) * dt # elfordulas szoge
        if ang > 1e-9: # kvaternio frissites
            ax = omega / np.linalg.norm(omega) # tengely
            dq = np.array([np.cos(ang * 0.5), *(ax * np.sin(ang * 0.5))], dtype=np.float64) # delta
            q = quat_mul(q, dq) # szorzas
            q /= np.linalg.norm(q) # normalizalas
        quats[i] = q # mentes
    frame_times = np.arange(n_frames, dtype=np.float64) / fps + (sync_ms * 1e-3) # kepkocka idok szinkron eltolassal
    idx = np.clip(np.searchsorted(t_imu, frame_times), 0, len(t_imu) - 1) # legkozelebbi IMU minta
    q_raw = quats[idx] # nyers orientacio kepkockankent
    q_smooth = gaussian_smooth_quats(q_raw, fps, smooth_sec) # zero-fazisu simitott orientacio
    mats = [] # kimeneti 3x3 matrixok (R_stab = R_raw.T @ R_target)
    prev_right = None # szingularitas vedelemhez
    for i in range(n_frames): # korrekcios matrixok osszeallitasa
        R_raw = quat_to_mat(q_raw[i]) # nyers orientacio
        if mode == "shake": # csak rezgescsillapitas
            R_tgt = quat_to_mat(q_smooth[i]) # simitott orientacio
        elif mode == "horizon": # csak horizontzaras (nyers svenk + 0 roll)
            R_tgt, prev_right = level_quat_horizon(q_raw[i], prev_right) # vizszintbe allitott nyers
        else: # both: horizontzaras + simitott svenk
            R_tgt, prev_right = level_quat_horizon(q_smooth[i], prev_right) # vizszintbe allitott simitott
        mats.append((R_raw.T @ R_tgt).astype(np.float32)) # stabilizalt -> nyers kamera ter
    angs = [np.rad2deg(np.arccos(np.clip((np.trace(m) - 1.0) * 0.5, -1.0, 1.0))) for m in mats] # korrekcios szogek fokban
    print(f"Stab korrekcio: atlag={np.mean(angs):.2f} fok, max={np.max(angs):.2f} fok") # diagnosztika
    return mats # matrix lista visszaadasa

def build_base_dirs_180(out_w, out_h, device): # 180 fokos equirectangular sugarak egy szemhez
    u = torch.linspace(0.5, out_w - 0.5, out_w, device=device) / out_w # vizszintes 0..1
    v = torch.linspace(0.5, out_h - 0.5, out_h, device=device) / out_h # fuggoleges 0..1
    vv, uu = torch.meshgrid(v, u, indexing="ij") # 2D racs
    lon = (uu - 0.5) * np.pi # -90..+90 fok radianban
    lat = (0.5 - vv) * np.pi # +90..-90 fok radianban
    x = torch.cos(lat) * torch.sin(lon) # 3D sugar X
    y = -torch.sin(lat) # 3D sugar Y (lefele +)
    z = torch.cos(lat) * torch.cos(lon) # 3D sugar Z (elore +)
    return torch.stack([x, y, z], dim=-1) # [H, W, 3]

def prep_cam_gpu(cam_cfg, crop_xy, device): # kamera parameterek egyszeri GPU elokeszitese
    K = np.array(cam_cfg["K"]["data"], dtype=np.float32).reshape(3, 3) # kamera matrix
    R_cam = torch.tensor(np.array(cam_cfg["R"]["data"], dtype=np.float32).reshape(3, 3), device=device) # lencse forgatas
    return { # elokeszitett szotar
        "R_cam": R_cam, # 3x3 GPU tensor
        "fx": float(K[0, 0]), "fy": float(K[1, 1]), # fokalis tavolsagok
        "cx": float(K[0, 2]) - crop_xy[0], "cy": float(K[1, 2]) - crop_xy[1], # eltolt optikai kozeppont
        "k": [float(cam_cfg[f"DistortionCoeffs_{i}"]) for i in range(5)], # 5 tagu polinom
        "max_theta": float(np.deg2rad(float(cam_cfg.get("Fov_deg", 108.0)))), # felszog
        "max_r": float(cam_cfg.get("ImageCircleRadius", 1480.0)), # kepkor sugar
        "neg2": torch.tensor(-2.0, dtype=torch.float32, device=device), # maszk konstans
    } # visszaadas

def project_fisheye_grid(dirs, cam_gpu, src_w, src_h, R_stab_t): # sugar -> align_corners=False grid_sample koordinata
    R_tot = cam_gpu["R_cam"] @ R_stab_t # kombinacio GPU-n
    d = torch.matmul(dirs, R_tot.T) # sugarak elforgatasa
    x, y, z = d[..., 0], d[..., 1], d[..., 2] # komponensek
    r_xy = torch.sqrt(x * x + y * y + 1e-12) # sugar az optikai tengelytol
    theta = torch.atan2(r_xy, z) # beesesi szog
    k0, k1, k2, k3, k4 = cam_gpu["k"] # polinom egyutthatok
    r_d = theta * (k0 + theta * (k1 + theta * (k2 + theta * (k3 + theta * k4)))) # torzitott sugar
    scale = r_d / r_xy # skalar szorzo
    dx_px = cam_gpu["fx"] * x * scale # X eltolas optikai kozepponttol
    dy_px = cam_gpu["fy"] * y * scale # Y eltolas optikai kozepponttol
    u = dx_px + cam_gpu["cx"] # pixel X
    v = dy_px + cam_gpu["cy"] # pixel Y
    gx = 2.0 * ((u + 0.5) / src_w) - 1.0 # align_corners=False normalizalt X
    gy = 2.0 * ((v + 0.5) / src_h) - 1.0 # align_corners=False normalizalt Y
    r_px = torch.sqrt(dx_px * dx_px + dy_px * dy_px) # tavolsag az optikai kozepponttol
    valid = (theta <= cam_gpu["max_theta"]) & (r_px <= cam_gpu["max_r"]) & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0) # 216 fokos kepkor
    gx = torch.where(valid, gx, cam_gpu["neg2"]) # kepen kivuliek maszkja
    gy = torch.where(valid, gy, cam_gpu["neg2"]) # kepen kivuliek maszkja
    return torch.stack([gx, gy], dim=-1) # [H, W, 2]

def get_video_info(path): # ffprobe alapjan felbontas, fps, frame szam es duration
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate,nb_frames,duration", "-of", "csv=p=0", path] # parancs
    out = subprocess.check_output(cmd, text=True).strip().split(",") # kimenet szetbontasa
    w, h = int(out[0]), int(out[1]) # szelesseg es magassag
    num, den = map(int, out[2].split("/")) # fps tort
    fps = num / den # valos fps
    dur = float(out[3]) if len(out) > 3 and out[3].replace(".", "", 1).isdigit() else 0.0 # hossz mp
    nb_frames = int(out[4]) if len(out) > 4 and out[4].isdigit() else int(round(dur * fps)) # kepkockaszam fallback-kel
    return w, h, fps, nb_frames # visszaadas

def apply_spatial_metadata(mp4_path, out_w, out_h, scfg="180"): # exiftool VR180/360 XMP metadata beleirasa
    stereo_mode = "left-right" if scfg == "180" else "mono" # megfelelo XMP mod
    cmd = ["exiftool.exe", "-overwrite_original", "-api", "largefilesupport", "-XMP-GSpherical:Spherical=true", f"-XMP-GSpherical:StereoMode={stereo_mode}", "-XMP-GSpherical:ProjectionType=equirectangular"] # alap flagek
    if scfg == "180": # VR180 cropped-area mezok (hogy ne huzza 360 fokra a lejatszo)
        cmd += [f"-XMP-GSpherical:FullPanoWidthPixels={out_w * 2}", f"-XMP-GSpherical:FullPanoHeightPixels={out_h}", f"-XMP-GSpherical:CroppedAreaImageWidthPixels={out_w}", f"-XMP-GSpherical:CroppedAreaImageHeightPixels={out_h}", f"-XMP-GSpherical:CroppedAreaLeftPixels={out_w // 2}", "-XMP-GSpherical:CroppedAreaTopPixels=0"] # 180 fokos ablak
    cmd.append(mp4_path) # celfajl
    try: # futtatas hibakezelessel
        subprocess.run(cmd, check=True) # exiftool meghivasa
        print(f"Spatial metadata beleirva ({scfg}, {stereo_mode}): {mp4_path}") # siker jelzes
    except FileNotFoundError: # ha nincs a PATH-ban
        print("FIGYELEM: exiftool.exe nem talalhato a PATH-ban, metadata kihagyva.") # figyelmeztetes
    except subprocess.CalledProcessError as e: # ha az exiftool hibat dob
        print(f"FIGYELEM: exiftool hiba ({e}), metadata kihagyva.") # hiba jelzes

def reader_worker(dec_r, dec_l, frame_bytes, q_in, stop_ev, err_box): # hatter olvaso szal deadlock-vedelemmel
    try: # hibakezeles
        while not stop_ev.is_set(): # olvasasi ciklus
            br = dec_r.stdout.read(frame_bytes) # 0:v:0 jobb szem (CAM_0)
            bl = dec_l.stdout.read(frame_bytes) # 0:v:1 bal szem (CAM_1)
            if len(br) < frame_bytes or len(bl) < frame_bytes: # fajl vege
                break # kilepes
            while not stop_ev.is_set(): # nem blokkolo sorba helyezes
                try: # timeout-os put
                    q_in.put((bl, br), timeout=0.5) # (bal, jobb) sorrendben
                    break # siker
                except queue.Full: # varakozas
                    continue # ujraproba
    except Exception as e: # varatlan hiba
        err_box.append(e) # hiba rogzitese
        stop_ev.set() # leallitas
    finally: # lezaras garantalasa
        try: # lezaro jel
            q_in.put(None, timeout=1.0) # EOF jel
        except queue.Full: # ha mar leallunk
            pass # kihagyas

def writer_worker(enc, q_out, stop_ev, err_box): # hatter iro szal BrokenPipe vedelemmel
    try: # hibakezeles
        while True: # irasi ciklus
            try: # timeout-os get
                item = q_out.get(timeout=0.5) # kovetkezo kesz kepkocka
            except queue.Empty: # ha ures
                if stop_ev.is_set(): # leallas jelzes
                    break # kilepes
                continue # varakozas
            if item is None: # lezaro jel
                break # kilepes
            enc.stdin.write(item) # yuv420p atadas enkodernek
    except Exception as e: # pl. BrokenPipeError
        err_box.append(e) # hiba rogzitese
        stop_ev.set() # fo szal leallitasa

def split_yuv420_gpu(raw_bytes, h, w, device): # 1 GPU feltoltes -> Y [1,H,W] es UV [2,H/2,W/2]
    y_size = h * w # Y sik merete
    uv_h, uv_w = h // 2, w // 2 # U es V meret
    uv_size = uv_h * uv_w # egy chroma sik
    buf = torch.from_numpy(np.frombuffer(raw_bytes, dtype=np.uint8).copy()).to(device) # egyetlen atvitel
    y = buf[:y_size].view(1, h, w).float() # Y sik
    u = buf[y_size:y_size + uv_size].view(1, uv_h, uv_w).float() - 128.0 # U sik kozepelve
    v = buf[y_size + uv_size:].view(1, uv_h, uv_w).float() - 128.0 # V sik kozepelve
    return y, torch.cat([u, v], dim=0) # Y es [2, H/2, W/2] UV

def render_vuze(mp4_path, out_path, mode="both", eye_size=2880, cq=17, smooth_sec=2.5, imu_map="y,-x,-z", sync_ms=10.0, gyro_scale=1.0, kp=0.5, ki=0.05): # optimalizalt CUDA + NVENC pipeline
    eye_size -= eye_size % 2 # paros felbontas kenyszeritese YUV420P-hez
    use_cuda = torch.cuda.is_available() # GPU elerhetoseg
    device = torch.device("cuda" if use_cuda else "cpu") # eszkoz valasztas
    atoms = extract_vuze_atoms(mp4_path) # atomok kinyerese
    scfg = atoms.get("scfg", b"180").decode("ascii", errors="ignore").strip() # 180 vagy 360 mod
    if scfg != "180": # figyelmeztetes 360 fokos felvetelnel
        print(f"FIGYELEM: A fajl scfg='{scfg}' (nem 180 SBS). A jelenlegi vetites 180 SBS-re keszult.") # jelzes
    cam_set = parse_opencv_yaml(atoms["cali"]) # kalibracio beolvasasa
    lcrp = [int(x) for x in atoms["lcrp"].decode().split()[:2]] # bal kamera (CAM_1, 0:v:1) crop
    rcrp = [int(x) for x in atoms["rcrp"].decode().split()[:2]] # jobb kamera (CAM_0, 0:v:0) crop
    src_w, src_h, fps, nb_frames = get_video_info(mp4_path) # videoparameterek
    if mode != "none": # csak ha kell stabilizacio
        t_imu, gyro, acc = parse_bmdt_imu(atoms["bmdt"]) # IMU adatok
        est_frames = nb_frames if nb_frames > 0 else int(np.ceil(t_imu[-1] * fps)) + 30 # biztonsagos hossz
        stab_mats = compute_stab_matrices(t_imu, gyro, acc, max(est_frames, 1), fps, mode, smooth_sec=smooth_sec, imu_map=imu_map, sync_ms=sync_ms, gyro_scale=gyro_scale, kp=kp, ki=ki) # stabilizacio
    else: # none mod
        stab_mats = [np.eye(3, dtype=np.float32)] # egysegmatrix
    cam_l = prep_cam_gpu(cam_set["CAM_1"], lcrp, device) # bal szem = CAM_1 + lcrp
    cam_r = prep_cam_gpu(cam_set["CAM_0"], rcrp, device) # jobb szem = CAM_0 + rcrp
    out_w, out_h = eye_size * 2, eye_size # 3D 180 SBS meret (pl. 5760x2880)
    dirs_y = build_base_dirs_180(eye_size, eye_size, device) # Y sugarak
    dirs_uv = build_base_dirs_180(eye_size // 2, eye_size // 2, device) # U/V sugarak
    hw_dec = ["-hwaccel", "cuda"] if use_cuda else [] # dekoder gyorsitas
    enc_v = ["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(cq), "-b:v", "0", "-multipass", "fullres", "-spatial-aq", "1", "-aq-strength", "8"] if use_cuda else ["-c:v", "libx265", "-crf", str(cq)] # GPU vagy CPU enkoder
    dec_r = subprocess.Popen(["ffmpeg", "-v", "error", *hw_dec, "-i", mp4_path, "-map", "0:v:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE) # 0:v:0 jobb (CAM_0)
    dec_l = subprocess.Popen(["ffmpeg", "-v", "error", *hw_dec, "-i", mp4_path, "-map", "0:v:1", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE) # 0:v:1 bal (CAM_1)
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{out_w}x{out_h}", "-r", f"{fps:.6f}", "-i", "-", "-i", mp4_path, "-map", "0:v:0", "-map", "1:a?", *enc_v, "-pix_fmt", "yuv420p", "-color_range", "tv", "-colorspace", "bt709", "-color_trc", "bt709", "-color_primaries", "bt709", "-c:a", "copy", out_path], stdin=subprocess.PIPE) # H.265 enkoder + BT.709 + osszes hang
    frame_bytes = src_w * src_h * 3 // 2 # yuv420p kepkocka meret
    q_in, q_out = queue.Queue(maxsize=4), queue.Queue(maxsize=4) # pufferek
    stop_ev, err_box = threading.Event(), [] # szinkron es hibatarto
    t_read = threading.Thread(target=reader_worker, args=(dec_r, dec_l, frame_bytes, q_in, stop_ev, err_box), daemon=True) # olvaso szal
    t_write = threading.Thread(target=writer_worker, args=(enc, q_out, stop_ev, err_box), daemon=True) # iro szal
    t_read.start(); t_write.start() # szalak inditasa
    idx = 0 # kepkocka szamlalo
    grid_y = grid_uv = None # grid cache none modhoz
    with torch.no_grad(): # gradiens nelkul gyorsabb
        while not stop_ev.is_set(): # ciklus az osszes kepkockan
            try: # timeout-os olvasas
                item = q_in.get(timeout=0.5) # pufferelt kepkocka
            except queue.Empty: # varakozas
                continue # ujraproba
            if item is None: # fajl vege
                break # kilepes
            bl, br = item # bal es jobb nyers yuv420p bajtok
            yl, uvl = split_yuv420_gpu(bl, src_h, src_w, device) # bal GPU-ra
            yr, uvr = split_yuv420_gpu(br, src_h, src_w, device) # jobb GPU-ra
            if mode != "none" or grid_y is None: # ha mozog a stabilizacio vagy elso frame
                Rm_t = torch.tensor(stab_mats[min(idx, len(stab_mats) - 1)], dtype=torch.float32, device=device) # stabilizacios matrix GPU-n
                gl_y = project_fisheye_grid(dirs_y, cam_l, src_w, src_h, Rm_t) # bal Y grid
                gr_y = project_fisheye_grid(dirs_y, cam_r, src_w, src_h, Rm_t) # jobb Y grid
                gl_uv = project_fisheye_grid(dirs_uv, cam_l, src_w, src_h, Rm_t) # bal UV grid
                gr_uv = project_fisheye_grid(dirs_uv, cam_r, src_w, src_h, Rm_t) # jobb UV grid
                grid_y = torch.stack([gl_y, gr_y], dim=0) # [2, H, W, 2]
                grid_uv = torch.stack([gl_uv, gr_uv], dim=0) # [2, H/2, W/2, 2]
            y_batch = torch.stack([yl, yr], dim=0) # [2, 1, H, W]
            uv_batch = torch.stack([uvl, uvr], dim=0) # [2, 2, H/2, W/2]
            ey = F.grid_sample(y_batch, grid_y, mode="bicubic", padding_mode="zeros", align_corners=False) # bal+jobb Y egy hivasban
            euv = F.grid_sample(uv_batch, grid_uv, mode="bilinear", padding_mode="zeros", align_corners=False) + 128.0 # bal+jobb U+V egy hivasban
            sbs_y = torch.cat([ey[0, 0], ey[1, 0]], dim=1) # [H, 2W] bal -> jobb
            sbs_u = torch.cat([euv[0, 0], euv[1, 0]], dim=1) # [H/2, W] bal -> jobb
            sbs_v = torch.cat([euv[0, 1], euv[1, 1]], dim=1) # [H/2, W] bal -> jobb
            frame_gpu = torch.cat([sbs_y.reshape(-1), sbs_u.reshape(-1), sbs_v.reshape(-1)]).clamp(0, 255).byte() # 1 egybefuggo GPU tensor
            raw_out = frame_gpu.cpu().numpy().tobytes() # egyetlen GPU->CPU szinkronizacio
            while not stop_ev.is_set(): # deadlock-mentes atadas
                try: # timeout-os put
                    q_out.put(raw_out, timeout=0.5) # iro szalnak
                    break # siker
                except queue.Full: # varakozas
                    continue # ujraproba
            idx += 1 # kov kepkocka
            if idx % 30 == 0: # allapotjelzes masodpercenkent
                print(f"Renderelve: {idx}/{nb_frames} kepkocka") # statusz
    try: # iro szal lezarasa
        q_out.put(None, timeout=1.0) # EOF jel
    except queue.Full: # ha hiba miatt allt le
        stop_ev.set() # leallitas
    t_read.join(); t_write.join() # szalak bevarasa
    if enc.stdin: # enkoder bemenet lezarasa
        try: # vedett lezaras
            enc.stdin.close() # close
        except OSError: # ha mar zart
            pass # kihagyas
    rc_r, rc_l, rc_e = dec_r.wait(), dec_l.wait(), enc.wait() # folyamatok bevarasa
    if err_box or rc_r != 0 or rc_l != 0 or rc_e != 0: # hibak ellenorzese
        raise RuntimeError(f"FFmpeg/szal hiba! rc=(r:{rc_r}, l:{rc_l}, enc:{rc_e}), err={err_box}") # hiba dobas
    apply_spatial_metadata(out_path, out_w, out_h, scfg) # VR180/360 metadata beleirasa
    print(f"Kesz: {out_path} ({idx} kepkocka)") # osszegzes

if __name__ == "__main__": # belepesi pont
    ap = argparse.ArgumentParser() # parancssori argumentumok
    ap.add_argument("input", help="Nyers Vuze XR mp4 fajl") # bemenet
    ap.add_argument("-o", "--output", default=None, help="Kimeneti H.265 mp4") # kimenet
    ap.add_argument("--stab", choices=["none", "shake", "horizon", "both"], default="both", help="Stabilizacio mod") # mod
    ap.add_argument("--eye", type=int, default=2880, help="Egy szem felbontasa (2880 -> 5760x2880)") # meret
    ap.add_argument("--cq", type=int, default=17, help="NVENC minoseg (kisebb = jobb)") # minoseg
    ap.add_argument("--smooth", type=float, default=2.5, help="Gauss simitas erossege masodpercben") # simitas
    ap.add_argument("--imu-map", default="y,-x,-z", help="IMU -> kamera tengely lekepezes") # tengelyek
    ap.add_argument("--sync-ms", type=float, default=10.0, help="IMU idobeli eltolas ms-ban") # szinkron
    ap.add_argument("--gyro-scale", type=float, default=1.0, help="Finomhangolo giro szorzo (deg2rad mar beepitve)") # giro skala
    ap.add_argument("--kp", type=float, default=0.5, help="Mahony gravitacios visszacsatolas") # kp
    ap.add_argument("--ki", type=float, default=0.05, help="Mahony giro-bias integralo tag") # ki
    args = ap.parse_args() # feldolgozas
    out = args.output or (os.path.splitext(args.input)[0] + "_180_SBS_hevc.mp4") # alapertelmezett kimenet
    render_vuze(args.input, out, mode=args.stab, eye_size=args.eye, cq=args.cq, smooth_sec=args.smooth, imu_map=args.imu_map, sync_ms=args.sync_ms, gyro_scale=args.gyro_scale, kp=args.kp, ki=args.ki) # futtatas