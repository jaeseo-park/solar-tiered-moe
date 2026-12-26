"""Sequential driver for the stress suite: one fresh process per (engine, stream), never two GPU jobs at once.
usage: run_stress.py sx  TAG [streams...] [--cfg k=v]... [--env K=V]...
       run_stress.py llama TAG [streams...] [--extra "<llama-server args>"] [--env K=V]...
Run names: <TAG>_<stream short name>, e.g. sx2_T1."""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
ALL = ["T1_ko_long", "T2_multiturn_switch", "T3_random_tokens", "T4_long_prompt", "T5_thinking", "T6_code_long"]
CTX = {"T4_long_prompt": 8704}


def llama_args(ctx):
    # t14 (the tuned baseline of round 1) with the context of the stream; the VRAM MoE cache shrinks by the extra q8_0 KV
    # (2000 MiB at -c 2048; q8_0 KV = 48 layers * 2 * 1024 * 34/32 bytes = 104.4 KiB per token)
    extra_kv_mib = (ctx - 2048) * 48 * 2 * 1024 * 34 / 32 / 2**20
    cache = int(2000 - extra_kv_mib - 64)
    return ["-c", str(ctx), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-cmoe", "-t", "16", "-lm", "mmap",
            "--moe-cache-mib", str(cache), "--moe-cache-cpu-share", "0.9", "-cram", "0"]


def llama_args_prefill(ctx):
    # prefill-optimized llama.cpp: direct I/O for the expert uploads of large batches (env LLAMA_MOE_CACHE_DIRECT_IO=1) and
    # --moe-cache-fit, which raises the ubatch (fewer passes over the experts) and sizes the VRAM cache to what is left
    return ["-c", str(ctx), "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-cmoe", "-t", "16", "-lm", "mmap", "--moe-cache-fit",
            "--moe-cache-cpu-share", "0.9", "-cram", "0"]


def main():
    eng, tag = sys.argv[1], sys.argv[2]
    rest = sys.argv[3:]
    streams, cfg, env, extra = [], [], {}, []
    i = 0
    while i < len(rest):
        a = rest[i]
        if a == "--cfg":
            cfg.append(rest[i + 1]); i += 2
        elif a == "--env":
            k, v = rest[i + 1].split("=", 1); env[k] = v; i += 2
        elif a == "--prefill-cfg":
            extra = ["__PREFILL__"]; i += 1
        elif a == "--extra":
            extra = rest[i + 1].split(); i += 2
        else:
            streams.append(a); i += 1
    streams = streams or ALL
    for st in streams:
        short = st.split("_")[0]
        name = f"{tag}_{short}"
        log = os.path.join(ROOT, "logs", f"stress_{name}.log")
        e = dict(os.environ); e.update(env)
        if eng == "sx":
            cmd = [PY, os.path.join(HERE, "stress.py"), "sx", name, st] + sum([["--cfg", c] for c in cfg], [])
        else:
            ctx = CTX.get(st, 4096)
            if extra == ["__PREFILL__"]:
                envs = sum([["--env", f"{k}={v}"] for k, v in {"LLAMA_MOE_CACHE_DIRECT_IO": "1", **env}.items()], [])
                cmd = [PY, os.path.join(HERE, "stress.py"), "llama", name, st] + envs + ["--"] + llama_args_prefill(ctx)
            else:
                envs = sum([["--env", f"{k}={v}"] for k, v in {"LLAMA_MOE_CACHE_DIRECT_IO": "0", **env}.items()], [])
                cmd = [PY, os.path.join(HERE, "stress.py"), "llama", name, st] + envs + ["--"] + llama_args(ctx) + extra
        t0 = time.time()
        print(f"--- {name}: {' '.join(cmd[2:])}", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=e)
        print(f"--- {name}: exit {r.returncode} in {time.time() - t0:.0f} s", flush=True)
        with open(log, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        for ln in lines[-6:]:
            print("   ", ln, flush=True)
        time.sleep(5)


if __name__ == "__main__":
    main()
