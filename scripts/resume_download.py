"""Resume a partial HF download with parallel HTTP Range requests.

usage: python resume_download.py <partial_file> <final_path> [n_conn]
Each segment of the missing tail goes to its own part file (resumable), then the parts are appended
to the partial file in order and the result is checked against the LFS sha256 of the Hub.
"""
import os, sys, time, threading, hashlib, json
import httpx
from huggingface_hub import HfApi, hf_hub_url

REPO, FN = "mradermacher/Solar-Open-100B-i1-GGUF", "Solar-Open-100B.i1-Q4_K_M.gguf"
part_file, final_path = sys.argv[1], sys.argv[2]
n_conn = int(sys.argv[3]) if len(sys.argv) > 3 else 8

info = HfApi().model_info(REPO, files_metadata=True)
sib = [s for s in info.siblings if s.rfilename == FN][0]
total, sha_expected = sib.size, sib.lfs.sha256
start = os.path.getsize(part_file)
print(f"total {total:,}  have {start:,}  missing {total-start:,}  sha256 {sha_expected}", flush=True)
url = hf_hub_url(REPO, FN)

seg = (total - start + n_conn - 1) // n_conn
segs = [(start + i * seg, min(total, start + (i + 1) * seg)) for i in range(n_conn)]
segs = [s for s in segs if s[0] < s[1]]
parts = [f"{part_file}.part{i}" for i in range(len(segs))]
done_bytes = [os.path.getsize(p) if os.path.exists(p) else 0 for p in parts]
lock = threading.Lock()
errors = []


def worker(i):
    a, b = segs[i]
    p = parts[i]
    tries = 0
    while done_bytes[i] < b - a:
        try:
            with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=30.0)) as cl:
                hdr = {"Range": f"bytes={a + done_bytes[i]}-{b - 1}"}
                with cl.stream("GET", url, headers=hdr) as r:
                    if r.status_code != 206:
                        raise RuntimeError(f"HTTP {r.status_code}")
                    with open(p, "ab") as f:
                        for chunk in r.iter_bytes(1 << 20):
                            f.write(chunk)
                            with lock:
                                done_bytes[i] += len(chunk)
        except Exception as e:  # retry from the current part size
            tries += 1
            with open(p, "ab") as f:
                pass
            done_bytes[i] = os.path.getsize(p)
            print(f"[seg {i}] retry {tries} after error: {e!r}", flush=True)
            if tries > 50:
                errors.append(i)
                return
            time.sleep(min(30, 2 * tries))


th = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(len(segs))]
t0 = time.time()
for t in th:
    t.start()
last = sum(done_bytes)
while any(t.is_alive() for t in th):
    time.sleep(10)
    cur = sum(done_bytes)
    need = sum(b - a for a, b in segs)
    rate = (cur - last) / 10 / 1e6
    last = cur
    eta = (need - cur) / max(rate * 1e6, 1) / 60
    print(f"{cur/1e9:7.2f}/{need/1e9:.2f} GB  {rate:6.1f} MB/s  ETA {eta:5.1f} min", flush=True)
if errors:
    sys.exit(f"segments failed: {errors}")

print("appending parts ...", flush=True)
with open(part_file, "ab") as out:
    for i, p in enumerate(parts):
        assert os.path.getsize(p) == segs[i][1] - segs[i][0], (i, os.path.getsize(p))
        with open(p, "rb") as f:
            while True:
                buf = f.read(64 << 20)
                if not buf:
                    break
                out.write(buf)
assert os.path.getsize(part_file) == total
for p in parts:
    os.remove(p)

print("sha256 ...", flush=True)
h = hashlib.sha256()
with open(part_file, "rb", buffering=0) as f:
    while True:
        buf = f.read(64 << 20)
        if not buf:
            break
        h.update(buf)
got = h.hexdigest()
print("sha256", got, "OK" if got == sha_expected else "MISMATCH", flush=True)
if got != sha_expected:
    sys.exit(1)
os.replace(part_file, final_path)
print("done ->", final_path, f"{(time.time()-t0)/60:.1f} min", flush=True)
