"""Memory pressure: commit and touch N GiB, keep it resident (re-touch one byte per page every 20 s, like an active app).
usage: hog.py GIB   (prints 'ready' when allocated; stop it by killing the process)"""
import sys, time
import numpy as np

gib = float(sys.argv[1])
n = int(gib * 2**30)
a = np.ones(n, dtype=np.uint8)  # commits and touches every page
print(f"ready {gib} GiB", flush=True)
page = 4096
while True:
    time.sleep(20)
    a[::page] += 1  # one byte per page: keeps the pages in the working set
