"""Benchmark the sx engine on the 3 fixed prompts with the same protocol as bench_llamacpp.py:
TTFT, decode tok/s (cold = first request of a fresh process, warm = same request again in that process),
peak VRAM / RAM, NVMe read bytes per token, full output text + top-10 logprobs per generated token.

usage: python bench_sx.py --name NAME [--prompts 0,1,2] [--n 128] [--runs 2] [--cfg key=value]...
Each prompt runs in its own fresh worker process (empty expert caches = cold).
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
from prompts import PROMPTS, bench_prompt


def parse_cfg(items):
    cfg = {}
    for kv in items:
        k, v = kv.split("=", 1)
        cfg[k] = float(v) if "." in v else int(v)
    return cfg


def worker(a):
    import sx
    from benchlib import Monitor
    cfg = parse_cfg(a.cfg)
    mon = Monitor(pid=os.getpid())
    time.sleep(1.0)
    idle = mon.window(time.perf_counter() - 0.8, time.perf_counter())
    pi = a.prompt
    ids = sx.encode(bench_prompt(pi))
    t0 = time.perf_counter()
    eng = sx.Engine(**cfg)
    load_s = time.perf_counter() - t0
    runs = []
    for r in range(a.runs):
        if r > 0:
            eng.reset()
        eng.reset_stats()
        d0 = mon.disk_now()
        first = {}

        def on_tok(_t):
            if not first:
                first["disk"] = mon.disk_now()
        g = eng.generate(ids, a.n, n_probs=10, on_token=on_tok)
        t_end = time.perf_counter()
        d_end = mon.disk_now()
        st = eng.stats()
        toks, tt = g["tokens"], g["token_times"]
        n = len(toks)
        res = {
            "n_prompt": len(ids), "n_gen": n, "text": sx.decode_ids(toks), "tokens": toks, "probs": g["probs"],
            "ttft_s": tt[0], "decode_tok_s_client": (n - 1) / (tt[-1] - tt[0]) if n > 1 else None,
            "decode_tok_s_engine": st["tokens_decoded"] / st["t_decode"] if st["t_decode"] > 0 else None,
            "prefill_s_engine": st["t_prefill"],
            "nvme_prefill_gb": (first.get("disk", d0) - d0) / 1e9,
            "nvme_decode_gb": (d_end - first.get("disk", d0)) / 1e9,
            "nvme_gb_per_tok": (d_end - first.get("disk", d0)) / 1e9 / max(1, n - 1),
            "token_times": tt, "engine_stats": st,
            "run": "cold" if r == 0 else f"warm{r}",
        }
        res.update(mon.window(g["t_send"], t_end))
        runs.append(res)
        sel = st["sel_vram"] + st["sel_ram"] + st["sel_inflight"] + st["sel_miss"]
        print(f"[{a.name}] p{pi} {PROMPTS[pi][0]} {res['run']:6s} TTFT {res['ttft_s']:.2f}s  decode {res['decode_tok_s_client']:.3f} tok/s "
              f"(engine {res['decode_tok_s_engine']:.3f})  NVMe {res['nvme_gb_per_tok']:.3f} GB/tok  VRAM {res['gpu_mib_peak']} MiB  "
              f"RAMused {res['ram_used_gib_peak']:.2f} GiB  WS {res['proc_ws_gib_peak']:.2f} GiB  "
              f"sel vram/ram/inflight/miss {100*st['sel_vram']/max(1,sel):.1f}/{100*st['sel_ram']/max(1,sel):.1f}/"
              f"{100*st['sel_inflight']/max(1,sel):.1f}/{100*st['sel_miss']/max(1,sel):.1f}%", flush=True)
    eng.close()
    mon.stop()
    out = {"index": pi, "key": PROMPTS[pi][0], "load_s": load_s, "prompt_ids": ids, "idle": idle, "cfg": cfg, "runs": runs}
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--prompts", default="0,1,2")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--cfg", action="append", default=[])
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--prompt", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    out_dir = os.path.join(ROOT, "results", "sx", a.name)
    os.makedirs(out_dir, exist_ok=True)
    summary = {"name": a.name, "cfg": parse_cfg(a.cfg), "prompts": []}
    for pi in [int(x) for x in a.prompts.split(",")]:
        part = os.path.join(out_dir, f"p{pi}.json")
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--name", a.name, "--prompt", str(pi), "--n", str(a.n),
               "--runs", str(a.runs), "--out", part] + sum([["--cfg", c] for c in a.cfg], [])
        with open(os.path.join(out_dir, f"engine_p{pi}.log"), "w", encoding="utf-8") as lg:
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=lg, text=True, encoding="utf-8")
        print(p.stdout, end="", flush=True)
        if p.returncode != 0:
            print(f"worker failed ({p.returncode}), see engine_p{pi}.log")
            sys.exit(1)
        summary["prompts"].append(json.load(open(part, encoding="utf-8")))
        json.dump(summary, open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        time.sleep(3)
    print("saved", os.path.join(out_dir, "results.json"))


if __name__ == "__main__":
    main()
