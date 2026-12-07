"""Recover top-level entries from a zip whose central directory is missing."""
import struct, sys, zlib, os

src, out, prefix = sys.argv[1], sys.argv[2], sys.argv[3]
d = open(src, "rb").read()
i = 0
ok, bad = [], []
while True:
    i = d.find(b"PK\x03\x04", i)
    if i < 0:
        break
    flags, method = struct.unpack("<HH", d[i + 6:i + 10])
    crc, csize, usize = struct.unpack("<III", d[i + 14:i + 26])
    nl, el = struct.unpack("<HH", d[i + 26:i + 30])
    name = d[i + 30:i + 30 + nl].decode("utf-8", "replace")
    start = i + 30 + nl + el
    if not name.startswith(prefix):  # member of a nested .npz, skip
        i += 4
        continue
    if name.endswith("/"):
        i = start
        continue
    blob = d[start:start + csize]
    try:
        if len(blob) < csize:
            raise ValueError(f"truncated ({len(blob)}/{csize} bytes)")
        data = zlib.decompress(blob, -15) if method == 8 else blob
        if zlib.crc32(data) & 0xFFFFFFFF != crc or len(data) != usize:
            raise ValueError("CRC/size mismatch")
        p = os.path.join(out, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        open(p, "wb").write(data)
        ok.append((name, usize))
        i = start + csize
    except Exception as e:
        bad.append((name, str(e)))
        i += 4
print(f"RECOVERED {len(ok)}")
for n, s in ok:
    print(f"  {s:9d} {n}")
print(f"FAILED {len(bad)}")
for n, e in bad:
    print(f"  {n}: {e}")
print(f"archive bytes {len(d)}, last good offset {i}")
