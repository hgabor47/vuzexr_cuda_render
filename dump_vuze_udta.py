import struct, sys

def dump_udta(path): # udta atomok kiolvasasa
    with open(path, "rb") as f: # binaris megnyitas
        f.seek(0, 2) # fajl vegere ugras
        end = f.tell() # fajlmeret
        def scan(start, stop): # rekurziv kereses
            pos = start # aktualis pozicio
            while pos + 8 <= stop: # box fejlec ellenorzes
                f.seek(pos) # pozicionalas
                size, btype = struct.unpack(">I4s", f.read(8)) # meret es tipus
                hdr = 8 # alap fejlec
                if size == 1: # largesize kezeles
                    size = struct.unpack(">Q", f.read(8))[0] # 64 bites meret
                    hdr = 16 # kibovitett fejlec
                elif size == 0: # fajl vegeig
                    size = stop - pos # hatralevo hossz
                name = btype.decode("ascii", errors="replace") # atom nev
                if name in ("moov", "udta"): # cel kontener
                    scan(pos + hdr, pos + size) # belepes
                elif name in ("modl", "slno", "fwvr", "scfg", "pmod", "rcrp", "lcrp", "cali", "bmdt"): # cel atomok
                    f.seek(pos + hdr) # adat eleje
                    data = f.read(min(size - hdr, 512)) # max 512 bajt
                    print(f"=== {name} (payload={size - hdr} bajt) ===") # fejlec
                    if name == "bmdt": # binaris fejlec nezet
                        print(data[:128].hex(" ")) # elso 128 bajt hexben
                    else: # szoveges vagy vegyes tartalom
                        print(data.decode("utf-8", errors="replace")) # olvashato nezet
                pos += size # kovetkezo atom
        scan(0, end) # inditas

dump_udta(sys.argv[1] if len(sys.argv) > 1 else r"D:\DCIM\100VUZXR\HET_2670.mp4") # futtatas
