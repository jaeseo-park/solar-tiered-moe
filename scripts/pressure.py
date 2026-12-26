"""Memory-pressure scenario: one stress job (stress.py sx|llama ...) while another process takes N GiB of RAM.
usage: pressure.py NAME --hog GIB --at S [--vram] -- <stress.py arguments>
  --vram  : the other program takes video memory instead of RAM (scripts/vram_hog.py, torch venv)
  --at -1 : the hog is allocated (ready) before the engine starts (pre-existing pressure: the engine sizes itself to it)
  --at S  : the hog starts S seconds after the engine's first prefill finished (pressure arrives while it decodes)
  --dur S : the hog exits S seconds after it is ready (pressure comes and goes: does the engine take its memory back?)
A probe in this process measures system responsiveness all along: the overshoot of a 10 ms sleep (scheduling latency)
and the time to allocate and touch 32 MiB (page-fault service time, which explodes when Windows must page to free memory).
Writes results/stress/pressure/NAME.json; the 1 s system counters (typeperf, started here) go to logs/sysmon_NAME.csv."""
import json, os, subprocess, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
TORCH_PY = os.environ.get("SX_TORCH_PY") or PY


def main():
    name = sys.argv[1]
    a = sys.argv[2:]
    sep = a.index("--")
    opts, job = a[:sep], a[sep + 1:]
    gib = float(opts[opts.index("--hog") + 1])
    vram = "--vram" in opts
    at = float(opts[opts.index("--at") + 1])
    dur = float(opts[opts.index("--dur") + 1]) if "--dur" in opts else 0.0  # the other program exits after dur seconds
    out = {"name": name, "hog_gib": gib, "at": at, "dur": dur, "vram": vram, "job": job, "probe_sleep": [], "probe_alloc": [], "lines": []}
    stop = False

    def probe():
        last_alloc = 0.0
        while not stop:
            t0 = time.perf_counter()
            time.sleep(0.010)
            out["probe_sleep"].append((time.time(), (time.perf_counter() - t0 - 0.010) * 1e3))
            if time.perf_counter() - last_alloc > 2.0:
                last_alloc = time.perf_counter()
                t1 = time.perf_counter()
                x = np.ones(32 << 20, dtype=np.uint8)
                del x
                out["probe_alloc"].append((time.time(), (time.perf_counter() - t1) * 1e3))
            time.sleep(0.09)

    # 1 s system counters for this run (child process: ends with this one)
    mon_csv = os.path.join(ROOT, "logs", f"sysmon_{name}.csv")
    mon = subprocess.Popen(["typeperf", r"\Memory\Available MBytes", r"\Memory\Pages Input/sec", r"\Memory\Page Reads/sec",
                            r"\Memory\Pages Output/sec", r"\Paging File(_Total)\% Usage", r"\Memory\Committed Bytes",
                            r"\Processor(_Total)\% Processor Time", "-si", "1", "-o", mon_csv, "-y"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    th = threading.Thread(target=probe, daemon=True)
    th.start()
    time.sleep(5)  # probe baseline before anything starts
    hog = None

    def start_hog():
        nonlocal hog
        out["hog_start_epoch"] = time.time()
        if vram:
            hog = subprocess.Popen([TORCH_PY, "-B", os.path.join(HERE, "vram_hog.py"), str(gib)], stdout=subprocess.PIPE, text=True)
        else:
            hog = subprocess.Popen([PY, os.path.join(HERE, "hog.py"), str(gib)], stdout=subprocess.PIPE, text=True)
        line = hog.stdout.readline()
        if vram:  # keep reading its touch timings (how much the other program suffers)
            def rd():
                for ln in hog.stdout:
                    out.setdefault("hog_lines", []).append((time.time(), ln.strip()))
            threading.Thread(target=rd, daemon=True).start()
        out["hog_ready_epoch"] = time.time()
        out["hog_alloc_s"] = out["hog_ready_epoch"] - out["hog_start_epoch"]
        if dur > 0:
            def end_hog():
                hog.kill()
                hog.wait()
                out["hog_end_epoch"] = time.time()
                print(f"[pressure] hog ended after {dur:g} s", flush=True)
            threading.Timer(dur, end_hog).start()
        print(f"[pressure] hog {gib} GiB ready in {out['hog_alloc_s']:.1f} s ({line.strip()})", flush=True)

    if at < 0:
        start_hog()
        time.sleep(3)
    out["engine_start_epoch"] = time.time()
    p = subprocess.Popen([PY, os.path.join(HERE, "stress.py")] + job, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    timer = None
    for line in p.stdout:
        print(line, end="", flush=True)
        out["lines"].append((time.time(), line.rstrip()))
        if at >= 0 and timer is None and "prefill" in line and "tok -> pos" in line:
            out["trigger_epoch"] = time.time()
            timer = threading.Timer(at, start_hog)
            timer.start()
    p.wait()
    out["engine_end_epoch"] = time.time()
    out["engine_exit"] = p.returncode
    if timer is not None:
        timer.cancel()
        timer.join()
    if hog is not None:
        hog.kill()
        hog.wait()
    time.sleep(3)
    stop = True
    th.join()
    mon.kill()
    mon.wait()
    ps = np.array([v for _, v in out["probe_sleep"]])
    pa = np.array([v for _, v in out["probe_alloc"]])
    out["probe_summary"] = {"sleep_overshoot_ms_p50": float(np.median(ps)), "sleep_overshoot_ms_p99": float(np.percentile(ps, 99)),
                            "sleep_overshoot_ms_max": float(ps.max()), "alloc32_ms_p50": float(np.median(pa)),
                            "alloc32_ms_p99": float(np.percentile(pa, 99)), "alloc32_ms_max": float(pa.max())}
    os.makedirs(os.path.join(ROOT, "results", "stress", "pressure"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "stress", "pressure", name + ".json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    print(f"[pressure] {name}: engine exit {p.returncode}, probe {out['probe_summary']}", flush=True)
    sys.exit(p.returncode)


if __name__ == "__main__":
    from procjob import kill_children_on_exit
    kill_children_on_exit()
    main()
