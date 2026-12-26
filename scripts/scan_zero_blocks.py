"""Scan a (partially downloaded) file for all-zero 1 MiB blocks (= holes left by out-of-order writers)."""
import sys, time
import numpy as np

path = sys.argv[1]
BLK = 1 << 20
CH = 64 << 20
t0 = time.time()
zero_blocks = []
off = 0
with open(path, "rb", buffering=0) as f:
    while True:
        buf = f.read(CH)
        if not buf:
            break
        a = np.frombuffer(buf, dtype=np.uint64)
        nb = len(buf) // BLK
        if nb:
            m = a[: nb * (BLK // 8)].reshape(nb, BLK // 8)
            nz = m.any(axis=1)
            for i in np.nonzero(~nz)[0]:
                zero_blocks.append(off + int(i) * BLK)
        off += len(buf)
dt = time.time() - t0
print(f"scanned {off/1e9:.2f} GB in {dt:.1f}s ({off/dt/1e9:.2f} GB/s); all-zero 1MiB blocks: {len(zero_blocks)}")
if zero_blocks:
    print("first:", [hex(x) for x in zero_blocks[:10]], "last:", [hex(x) for x in zero_blocks[-10:]])
