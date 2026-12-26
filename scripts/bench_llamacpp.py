"""Benchmark llama-server (llama.cpp b13683 CUDA) on the 3 fixed prompts: TTFT, decode tok/s (cold 1st / warm 2nd run),
peak VRAM / RAM, NVMe read bytes per token, full output text + top-10 logprobs per generated token.

usage: python bench_llamacpp.py --name NAME [--prompts 0,1,2] [--n 128] [--runs 2] [--env K=V]... -- <llama-server args>
Each prompt gets a fresh server (cold = first request after start, warm = same request again).
"""
import argparse, json, os, subprocess, sys, time
import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
from prompts import PROMPTS, bench_prompt
from benchlib import Monitor

SERVER = os.path.join(ROOT, "tools", "llama-b13683", "llama-server.exe")
MODEL = os.path.join(ROOT, "models", "Solar-Open-100B.i1-Q4_K_M.gguf")
PORT = 8091
URL = f"http://127.0.0.1:{PORT}"


def start_server(args, env_extra, log_path):
    env = dict(os.environ); env.update(env_extra)
    cmd = [SERVER, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT), "-np", "1", "--no-webui"] + args
    logf = open(log_path, "w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    while True:
        if p.poll() is not None:
            raise RuntimeError(f"server exited with {p.returncode}, see {log_path}")
        try:
            if httpx.get(URL + "/health", timeout=2).json().get("status") == "ok":
                break
        except Exception:
            pass
        time.sleep(0.5)
    return p, time.perf_counter() - t0


def stop_server(p):
    p.kill()
    p.wait()
    time.sleep(3)


def tokenize(text):
    return [t for t in httpx.post(URL + "/tokenize", json={"content": text, "add_special": False, "parse_special": True}).json()["tokens"]]


def run_request(mon, ids, n_predict):
    body = {"prompt": ids, "n_predict": n_predict, "temperature": -1, "cache_prompt": False, "stream": True,
            "n_probs": 10, "return_tokens": True}
    d0 = mon.disk_now()
    t_send = time.perf_counter()
    t_tok, toks, probs, text, timings = [], [], [], "", None
    d_first = None
    with httpx.stream("POST", URL + "/completion", json=body, timeout=3600) as r:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            d = json.loads(line[6:])
            tk = d.get("tokens") or []
            if tk:
                now = time.perf_counter()
                if d_first is None:
                    d_first = mon.disk_now()
                for _ in tk:
                    t_tok.append(now)
                toks += tk
                text += d.get("content", "")
                for cp in d.get("completion_probabilities", []) or []:
                    probs.append({"id": cp.get("id"), "logprob": cp.get("logprob"),
                                  "top": [[x["id"], x["logprob"]] for x in cp.get("top_logprobs", [])]})
            if d.get("stop"):
                timings = d.get("timings")
    t_end = time.perf_counter()
    d_end = mon.disk_now()
    n = len(toks)
    res = {
        "n_prompt": len(ids), "n_gen": n, "text": text, "tokens": toks, "probs": probs, "server_timings": timings,
        "ttft_s": (t_tok[0] - t_send) if t_tok else None,
        "decode_tok_s_client": (n - 1) / (t_tok[-1] - t_tok[0]) if n > 1 else None,
        "decode_tok_s_server": timings.get("predicted_per_second") if timings else None,
        "prompt_ms_server": timings.get("prompt_ms") if timings else None,
        "nvme_prefill_gb": ((d_first or d0) - d0) / 1e9,
        "nvme_decode_gb": (d_end - (d_first or d0)) / 1e9,
        "nvme_gb_per_tok": (d_end - (d_first or d0)) / 1e9 / max(1, n - 1),
        "token_times": [t - t_send for t in t_tok],
    }
    res.update(mon.window(t_send, t_end))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--prompts", default="0,1,2")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("server_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    sargs = a.server_args[1:] if a.server_args[:1] == ["--"] else a.server_args
    env_extra = dict(kv.split("=", 1) for kv in a.env)
    out_dir = os.path.join(ROOT, "results", "llamacpp", a.name)
    os.makedirs(out_dir, exist_ok=True)
    mon = Monitor()
    time.sleep(1.0)
    idle = mon.window(time.perf_counter() - 0.8, time.perf_counter())
    summary = {"name": a.name, "server_args": sargs, "env": env_extra, "idle": idle, "prompts": []}
    for pi in [int(x) for x in a.prompts.split(",")]:
        log_path = os.path.join(out_dir, f"server_p{pi}.log")
        p, load_s = start_server(sargs, env_extra, log_path)
        mon.set_pid(p.pid)
        ids = tokenize(bench_prompt(pi))
        runs = []
        for r in range(a.runs):
            res = run_request(mon, ids, a.n)
            res["run"] = "cold" if r == 0 else f"warm{r}"
            runs.append(res)
            print(f"[{a.name}] p{pi} {PROMPTS[pi][0]} {res['run']:6s} TTFT {res['ttft_s']:.2f}s  decode {res['decode_tok_s_server']:.3f} tok/s "
                  f"(client {res['decode_tok_s_client']:.3f})  NVMe {res['nvme_gb_per_tok']:.3f} GB/tok  "
                  f"VRAM {res['gpu_mib_peak']} MiB  RAMused {res['ram_used_gib_peak']:.2f} GiB  WS {res['proc_ws_gib_peak']:.2f} GiB",
                  flush=True)
        stop_server(p)
        summary["prompts"].append({"index": pi, "key": PROMPTS[pi][0], "load_s": load_s, "prompt_ids": ids, "runs": runs})
        json.dump(summary, open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    mon.stop()
    print("saved", os.path.join(out_dir, "results.json"))


if __name__ == "__main__":
    from procjob import kill_children_on_exit
    kill_children_on_exit()
    main()
