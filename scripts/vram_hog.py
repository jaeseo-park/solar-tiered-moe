"""VRAM pressure: another GPU program takes N GiB of video memory and keeps using it (touches it every 2 s, like a browser
or a game in the background). Runs with the torch venv: python -B vram_hog.py GIB   (prints 'ready'; stop by killing it)"""
import sys, time
import torch

gib = float(sys.argv[1])
t0 = time.time()
x = torch.empty(int(gib * 2**30), dtype=torch.uint8, device="cuda")
x.fill_(1)
torch.cuda.synchronize()
print(f"ready {gib} GiB in {time.time() - t0:.1f} s", flush=True)
while True:
    time.sleep(2)
    t1 = time.perf_counter()
    x.add_(1)
    torch.cuda.synchronize()
    print(f"touch {time.perf_counter() - t1:.3f} s", flush=True)
