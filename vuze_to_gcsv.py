import struct, sys, os

def extract_vuze_atoms(path): # cali es bmdt atomok kinyerese
    atoms = {} # eredmeny szotar
    with open(path, "rb") as f: # binaris megnyitas
        f.seek(0, 2) # fajl vegere ugras
        end = f.tell() # fajlmeret
        def scan(start, stop): # rekurziv mp4 box bejaras
            pos = start # aktualis pozicio
            while pos + 8 <= stop: # minimum 8 bajtos box fejlec
                f.seek(pos) # ugras a box elejere
                size, btype = struct.unpack(">I4s", f.read(8)) # meret es tipus
                hdr = 8 # alap fejlecmeret
                if size == 1: # 64 bites largesize
                    size = struct.unpack(">Q", f.read(8))[0] # valodi meret
                    hdr = 16 # kibovitett fejlec
                elif size == 0: # fajl vegeig tarto box
                    size = stop - pos # hatralevo hossz
                name = btype.decode("ascii", errors="replace") # olvashato nev
                if name in ("moov", "udta"): # cel kontener boxok
                    scan(pos + hdr, pos + size) # belepes a kontenerbe
                elif name in ("cali", "bmdt", "scfg", "pmod", "rcrp", "lcrp"): # cel atomok
                    f.seek(pos + hdr) # payload eleje
                    atoms[name] = f.read(size - hdr) # payload elmentese
                pos += size # kovetkezo atom
        scan(0, end) # bejaras inditasa
    return atoms # kinyert atomok visszaadasa

def convert_to_gcsv(mp4_path): # mp4 -> gcsv es cali.yml konverzio
    atoms = extract_vuze_atoms(mp4_path) # atomok kiolvasasa
    if "bmdt" not in atoms: # bmdt ellenorzes
        raise ValueError("Nincs bmdt atom a fajlban.") # hiba ha hianyzik
    base = os.path.splitext(mp4_path)[0] # fajlnev kiterjesztes nelkul
    if "cali" in atoms: # kalibracios yaml mentese
        with open(base + "_cali.yml", "wb") as f: # yaml fajl irasa
            f.write(atoms["cali"]) # nyers OpenCV YAML kiirasa
    bmdt = atoms["bmdt"] # nyers telemetria bajtok
    offset = bmdt.find(b"\x22\x00\x00\x00") # elso 0x22 IMU rekord megkeresese
    if offset < 0: # ha nincs 0x22 fejlec
        raise ValueError("Nem talalhato 0x22 IMU rekord a bmdt atomban.") # hiba
    rec_size = 36 # egy IMU rekord merete bajtban
    rows = [] # kiirando sorok listaja
    pos = offset # aktualis pozicio
    while pos + rec_size <= len(bmdt): # vegigjaras a bmdt vegen
        rec_type, ts, ax, ay, az, gx, gy, gz = struct.unpack_from("<IQ6f", bmdt, pos) # 36 bajt dekodolasa
        if rec_type == 34: # csak a 0x22 (34) tipusu IMU mintak
            rows.append((ts, gx, gy, gz, ax, ay, az)) # sor hozzaadasa
        pos += rec_size # kovetkezo rekord
    if not rows: # ha nem volt egyetlen ervenyes minta sem
        raise ValueError("Nem sikerult IMU mintat dekodolni.") # hiba
    t0 = rows[0][0] # elso idobelyeg nullpontkent
    gcsv_path = base + ".gcsv" # kimeneti gcsv utvonal
    with open(gcsv_path, "w", encoding="utf-8") as f: # szoveges megnyitas
        f.write("GYROFLOW IMU LOG\n") # gcsv fejlec
        f.write("version,1.3\n") # verzio
        f.write("id,VuzeXR\n") # kamera azonosito
        f.write("orientation,xyz\n") # tengely orientacio (szukseg eseten cserelheto)
        f.write("tscale,0.000001\n") # mikroszekundum -> masodperc
        f.write("gscale,1.0\n") # giroszkop skala
        f.write("ascale,1.0\n") # gyorsulasmero skala
        f.write("t,gx,gy,gz,ax,ay,az\n") # oszlopnevek
        for ts, gx, gy, gz, ax, ay, az in rows: # osszes minta kiirasa
            f.write(f"{ts - t0},{gx:.6f},{gy:.6f},{gz:.6f},{ax:.6f},{ay:.6f},{az:.6f}\n") # csv sor
    print(f"Kesz: {len(rows)} IMU minta -> {gcsv_path}") # osszegzes
    if "cali" in atoms: # cali info
        print(f"Kalibracio elmentve -> {base}_cali.yml") # yaml info

if __name__ == "__main__": # belepesi pont
    target = sys.argv[1] if len(sys.argv) > 1 else r"D:\DCIM\100VUZXR\HET_2670.mp4" # alapertelmezett fajl
    convert_to_gcsv(target) # konverzio futtatasa