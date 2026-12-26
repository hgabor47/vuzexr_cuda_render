import sys, struct, subprocess
import numpy as np
import torch
from vuze_cuda_render import extract_vuze_atoms, parse_opencv_yaml, parse_bmdt_imu, get_video_info

def phase_shift(a, b): # ket 2D patch kozotti szubpixeles eltolas (dx, dy) FFT-vel
    fa = torch.fft.rfft2(a - a.mean()) # elso kep FFT
    fb = torch.fft.rfft2(b - b.mean()) # masodik kep FFT
    cps = fa * torch.conj(fb) # kereszt-teljesitmeny spektrum
    cps = cps / (torch.abs(cps) + 1e-8) # normalizalas
    cc = torch.fft.irfft2(cps, s=a.shape) # inverz FFT
    h, w = a.shape # meretek
    idx = torch.argmax(cc) # csucs indexe
    py, px = int(idx // w), int(idx % w) # egesz pixel eltolas
    dy = py if py < h // 2 else py - h # elojeles Y eltolas
    dx = px if px < w // 2 else px - w # elojeles X eltolas
    return float(dx), float(dy) # eltolas pixelben

def measure_visual_omega(mp4_path, max_frames=180): # vizuális szogsebesseg (wx, wy, wz rad/s) merese a videobol
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # GPU hasznalat
    atoms = extract_vuze_atoms(mp4_path) # atomok kinyerese
    cam0 = parse_opencv_yaml(atoms["cali"])["CAM_0"] # bal kamera kalibracio
    fx = float(cam0["K"]["data"][0]) # fokalis tavolsag X
    fy = float(cam0["K"]["data"][4]) # fokalis tavolsag Y
    src_w, src_h, fps, _ = get_video_info(mp4_path) # videoadatok
    cmd = ["ffmpeg", "-v", "error", "-hwaccel", "cuda", "-i", mp4_path, "-map", "0:v:0", "-frames:v", str(max_frames), "-f", "rawvideo", "-pix_fmt", "gray", "-"] # csak Y csatorna
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE) # dekoder inditasa
    fbytes = src_w * src_h # egy kepkocka bajtmerete
    cx, cy = src_w // 2, src_h // 2 # kep kozeppontja
    ps, off = 256, 320 # patch meret es oldalso eltolas
    prev = None # elozo kepkocka
    vis_w = [] # mert [wx, wy, wz] lista
    while True: # kepkockak feldolgozasa
        raw = proc.stdout.read(fbytes) # olvasas
        if len(raw) < fbytes: # vege
            break # kilepes
        img = torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).view(src_h, src_w).to(device).float() # GPU-ra
        if prev is not None: # elmozdulas szamitasa
            dx_c, dy_c = phase_shift(prev[cy-ps//2:cy+ps//2, cx-ps//2:cx+ps//2], img[cy-ps//2:cy+ps//2, cx-ps//2:cx+ps//2]) # kozep
            _, dy_l = phase_shift(prev[cy-ps//2:cy+ps//2, cx-off-ps//2:cx-off+ps//2], img[cy-ps//2:cy+ps//2, cx-off-ps//2:cx-off+ps//2]) # bal
            _, dy_r = phase_shift(prev[cy-ps//2:cy+ps//2, cx+off-ps//2:cx+off+ps//2], img[cy-ps//2:cy+ps//2, cx+off-ps//2:cx+off+ps//2]) # jobb
            wx = (dy_c / fy) * fps # pitch rad/s (kamera +X korul)
            wy = (-dx_c / fx) * fps # yaw rad/s (kamera +Y korul)
            wz = ((dy_r - dy_l) / (2.0 * off)) * fps # roll rad/s (kamera +Z korul)
            vis_w.append([wx, wy, wz]) # mentes
        prev = img # lepes
    proc.wait() # lezaras
    return np.array(vis_w, dtype=np.float64), fps, atoms # visszaadas

def main(): # automatikus IMU <-> video regresszio
    mp4 = sys.argv[1] # bemeneti fajl
    vis_w, fps, atoms = measure_visual_omega(mp4, max_frames=180) # vizuális mozgás merese
    t_imu, gyro_raw, acc_raw = parse_bmdt_imu(atoms["bmdt"]) # nyers IMU
    n = len(vis_w) # mert kepkockaparok szama
    t_vis = (np.arange(n, dtype=np.float64) + 0.5) / fps # kepkockak kozotti idopontok
    best = (-1.0, 0.0, None) # legjobb (R2, sync_ms, M)
    for sync_ms in range(-150, 155, 10): # idoeltolas vegigprobalasa
        ts = t_vis + sync_ms * 1e-3 # eltolt idopontok
        g_interp = np.column_stack([np.interp(ts, t_imu, gyro_raw[:, c]) for c in range(3)]) # IMU interpolacio
        X = np.column_stack([g_interp, np.ones(n)]) # [gx, gy, gz, 1] (bias-szal)
        coef, _, _, _ = np.linalg.lstsq(X, vis_w, rcond=None) # legkisebb negyzetek
        pred = X @ coef # becsult mozgás
        ss_res = np.sum((vis_w - pred) ** 2) # maradek hiba
        ss_tot = np.sum((vis_w - vis_w.mean(axis=0)) ** 2) + 1e-12 # teljes szoras
        r2 = 1.0 - ss_res / ss_tot # korrelacio (1.0 = tokeletes)
        if r2 > best[0]: # jobb talalat
            best = (r2, sync_ms, coef) # tarolas
    r2, sync_ms, coef = best # legjobb eredmeny
    M = coef[:3, :].T # 3x3 matrix: omega_cam = M @ gyro_raw + bias
    bias = coef[3, :] # konstans eltolas
    print(f"\n=== AUTOMATIKUS IMU KALIBRACIO ===") # cim
    print(f"Korrelacio (R^2): {r2:.4f} (ha > 0.70, akkor pontos!)") # minoseg
    print(f"Optimalis sync_ms: {sync_ms} ms") # szinkron
    print(f"Vizuális mozgás std (rad/s): {vis_w.std(axis=0).round(4)}") # video mozgas
    print(f"Nyers gyro std:              {gyro_raw.std(axis=0).round(4)}") # imu mozgas
    print("3x3 IMU -> Kamera matrix (M):") # matrix
    print(np.round(M, 5)) # matrix kiiras
    print(f"Bias (rad/s): {np.round(bias, 5)}") # bias kiiras

if __name__ == "__main__": # futtatas
    main() # belepes