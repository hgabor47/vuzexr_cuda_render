import struct, sys, numpy as np # alap modulok

def inspect_bmdt(path): # bmdt reszletes elemzese
    with open(path, "rb") as f: # binaris megnyitas
        f.seek(0, 2) # fajl vege
        end = f.tell() # meret
        bmdt = None # tarolo
        def scan(start, stop): # mp4 bejaras
            nonlocal bmdt # kulso valtozo
            pos = start # pozicio
            while pos + 8 <= stop: # box fejlec
                f.seek(pos) # ugras
                size, btype = struct.unpack(">I4s", f.read(8)) # meret es tipus
                hdr = 8 # alap fejlec
                if size == 1: # largesize
                    size = struct.unpack(">Q", f.read(8))[0] # 64 bites meret
                    hdr = 16 # kibovitett fejlec
                elif size == 0: # fajl vegeig
                    size = stop - pos # hatralevo hossz
                name = btype.decode("ascii", errors="replace") # nev
                if name in ("moov", "udta"): # kontener
                    scan(pos + hdr, pos + size) # belepes
                elif name == "bmdt": # cel atom
                    f.seek(pos + hdr) # payload eleje
                    bmdt = f.read(size - hdr) # beolvasas
                pos += size # kov box
        scan(0, end) # inditas
    if not bmdt: # ellenorzes
        print("Nincs bmdt"); return # kilepes
    offset = bmdt.find(b"\x22\x00\x00\x00") # elso 0x22 rekord
    print(f"bmdt meret={len(bmdt)}, elso 0x22 offset={offset}, maradek={(len(bmdt)-offset)%36}") # meret es oszthatosag
    pos = offset # start
    types = {} # tipus szamlalo
    ts_list, g_list, a_list = [], [], [] # listak
    while pos + 36 <= len(bmdt): # vegigjaras
        rt, ts, ax, ay, az, gx, gy, gz = struct.unpack_from("<IQ6f", bmdt, pos) # 36 bajt
        types[rt] = types.get(rt, 0) + 1 # tipus szamlalas
        if rt == 34: # ervenyes IMU
            ts_list.append(ts); g_list.append([gx, gy, gz]); a_list.append([ax, ay, az]) # mentes
        pos += 36 # lepes
    ts_arr = np.array(ts_list, dtype=np.int64) # timestamp tomb
    dt = np.diff(ts_arr) # lepeskozok
    g = np.array(g_list) # giro
    a = np.array(a_list) # gyorsulas
    print("Rekord tipusok:", types) # latszik ha van mas tipus
    print(f"Mintaszam={len(ts_arr)}, dt min={dt.min()} us, max={dt.max()} us, median={np.median(dt):.1f} us") # idozites
    print(f"Idotartam={(ts_arr[-1]-ts_arr[0])*1e-6:.3f} s") # osszhossz
    print("Gyro mean (deg/s):", np.round(g.mean(axis=0), 3), "min/max:", np.round(g.min(axis=0), 1), np.round(g.max(axis=0), 1)) # giro stat
    print("Acc  mean (g):    ", np.round(a.mean(axis=0), 3), "min/max:", np.round(a.min(axis=0), 2), np.round(a.max(axis=0), 2)) # acc stat

inspect_bmdt(sys.argv[1] if len(sys.argv) > 1 else r"D:\DCIM\100VUZXR\HET_2670.mp4") # futtatas