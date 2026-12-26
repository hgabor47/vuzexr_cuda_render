import struct, sys

def read_boxes(f, start, end, depth=0): # rekurziv mp4 box kiolvaso
    pos = start # aktualis fajlpozicio
    while pos + 8 <= end: # minimum 8 bajt egy box fejlec
        f.seek(pos) # ugras a box elejere
        size, btype = struct.unpack(">I4s", f.read(8)) # meret es 4 karakteres tipus
        hdr = 8 # alap fejlecmeret
        if size == 1: # 64 bites largesize kezeles
            size = struct.unpack(">Q", f.read(8))[0] # valodi meret kiolvasasa
            hdr = 16 # kibovitett fejlecmeret
        elif size == 0: # fajl vegeig tarto box
            size = end - pos # hatralevo hossz
        name = btype.decode("ascii", errors="replace") # olvashato box nev
        print(f"{'  ' * depth}{name} (pos={pos}, size={size})") # box info kiiratasa
        if name in ("moov", "trak", "mdia", "minf", "stbl", "udta", "meta") and size > hdr: # kontener boxok
            sub_start = pos + hdr + (4 if name == "meta" else 0) # meta fullbox 4 bajt eltolas
            read_boxes(f, sub_start, pos + size, depth + 1) # bejaras eggyel melyebben
        pos += size # lepes a kovetkezo boxra

path = sys.argv[1] if len(sys.argv) > 1 else r"D:\DCIM\100VUZXR\HET_2670.mp4" # alapertelmezett fajl
with open(path, "rb") as f: # binaris megnyitas
    f.seek(0, 2) # ugras a fajl vegere
    file_size = f.tell() # teljes fajlmeret
    read_boxes(f, 0, file_size) # osszes box listazasa