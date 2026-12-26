import os, sys, time
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "0")   # no xet chunk cache -> no duplicate copy
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "0")
from huggingface_hub import hf_hub_download
HERE = os.path.dirname(os.path.abspath(__file__))
dst = os.path.join(os.path.dirname(HERE), "models")
t0 = time.time()
for fn in ["README.md", "Solar-Open-100B.i1-Q4_K_M.gguf"]:
    p = hf_hub_download("mradermacher/Solar-Open-100B-i1-GGUF", fn, local_dir=dst)
    print("done", p, os.path.getsize(p), f"{time.time()-t0:.0f}s", flush=True)
