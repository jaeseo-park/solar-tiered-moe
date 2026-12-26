"""Summary of the memory-pressure runs (results/stress/pressure/*.json + results/stress/runs/<name>.json + logs/sysmon_mem.csv).
For each run: decode speed before the other program's allocation and after it is ready, system responsiveness (overshoot of
a 10 ms sleep, time to allocate and touch 32 MiB) in the same two periods, paging counters, the engine's cache sizes.
usage: pressure_report.py [NAME ...]   -> results/stress/pressure/summary.md"""
import csv, glob, json, os, sys
from datetime import datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.stdout.reconfigure(encoding="utf-8")
PDIR = os.path.join(ROOT, "results", "stress", "pressure")
RUNS = os.path.join(ROOT, "results", "stress", "runs")


def sysmon(name=None):
    rows = []
    cands = [os.path.join(ROOT, "logs", f"sysmon_{name}.csv")] if name else []
    cands += [os.path.join(ROOT, "logs", "sysmon_mem_r1.csv"), os.path.join(ROOT, "logs", "sysmon_mem.csv")]
    for p in cands:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8", errors="replace") as f:
            rd = csv.reader(f)
            hdr = next(rd)
            for r in rd:
                try:
                    t = datetime.strptime(r[0], "%m/%d/%Y %H:%M:%S.%f").timestamp()
                except ValueError:
                    continue
                v = []
                for x in r[1:]:
                    try:
                        v.append(float(x))
                    except ValueError:
                        v.append(np.nan)
                rows.append((t, v))
    rows.sort()
    return rows  # columns: avail MB, pages input/s, page reads/s, pages output/s, pagefile %, committed bytes, cpu %


def period(vals, a, b):
    return np.array([v for t, v in vals if a <= t < b]) if vals else np.array([])


def stat(x, q):
    return float(np.percentile(x, q)) if len(x) else float("nan")


def main():
    names = sys.argv[1:] or sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(PDIR, "*.json")) if not p.endswith("summary.json"))
    L = ["| 실행 | 엔진 | 압박 | 시점 | 종료 코드 | decode tok/s 압박 전 → 후 | 64토큰 창 최저 (후) | sleep 10ms 초과분 p99/max ms (전 → 후) | "
         "32 MiB 할당 p99/max ms (전 → 후) | 가용 RAM 최저 MB | Pages Input/s 최대 | Pages Output/s 합 | 캐시 (시작 → 끝) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    out = {}
    for n in names:
        p = os.path.join(PDIR, n + ".json")
        if not os.path.exists(p):
            continue
        pr = json.load(open(p, encoding="utf-8"))
        rp = os.path.join(RUNS, n + ".json")
        run = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else None
        t_ready = pr.get("hog_ready_epoch") or pr.get("hog_start_epoch") or 0
        t_start = pr.get("hog_start_epoch") or 0
        t0, t1 = pr["engine_start_epoch"], pr["engine_end_epoch"]
        pre_hog = pr["at"] < 0
        bef, aft = [], []
        if run:
            for op in run["ops"]:
                if op["op"] != "decode":
                    continue
                for w in op["windows"]:
                    tw0 = w["t_epoch_end"] - w["wall_s"]
                    if pre_hog or tw0 >= t_ready:
                        aft.append(w)
                    elif w["t_epoch_end"] <= t_start:
                        bef.append(w)
        t_end = pr.get("hog_end_epoch")
        late = []
        if t_end:
            late = [w for w in aft if w["t_epoch_end"] - w["wall_s"] >= t_end + 20]  # 20 s after the other program left
            aft = [w for w in aft if w["t_epoch_end"] <= t_end]
        rate = lambda ws: sum(w["n"] for w in ws) / sum(w["dec_s"] for w in ws) if ws else float("nan")
        wmin = min((w["n"] / w["dec_s"] for w in aft if w["n"] >= 16), default=float("nan"))
        ps = pr["probe_sleep"]
        pa = pr["probe_alloc"]
        sb = [v for t, v in ps if t0 <= t < t_start] if not pre_hog else []
        sa = [v for t, v in ps if t >= t_ready and t <= t1]
        ab = [v for t, v in pa if t0 <= t < t_start] if not pre_hog else []
        aa = [v for t, v in pa if t >= t_ready and t <= t1]
        m = period(sysmon(n), t0, t1)
        avail_min = float(np.nanmin(m[:, 0])) if len(m) else float("nan")
        pin_max = float(np.nanmax(m[:, 1])) if len(m) else float("nan")
        pout_sum = float(np.nansum(m[:, 3])) if len(m) else float("nan")
        cache = "-"
        if run and run["engine"] == "sx" and (run.get("final_stats") or {}).get("vram_slots_released") is not None and pr.get("vram"):
            fs = run["final_stats"]
            cache = (f"VRAM 슬롯 {(run.get('cache') or {}).get('vram_slots', 0)} → 끝 {fs.get('vram_slots_active', 0)} "
                     f"(반환 {fs.get('vram_slots_released', 0)}, 재확보 {fs.get('vram_slots_regrown', 0)}, 축소 {fs.get('vram_shrinks', 0)}회)")
        elif run and run["engine"] == "sx":
            c0 = run.get("cache") or {}
            fs = run.get("final_stats") or {}
            cache = (f"RAM 슬롯 {c0.get('ram_slots', 0)} → 끝 {fs.get('ram_slots_active', 0)} (반환 {fs.get('ram_slots_released', 0)}, "
                     f"재확보 {fs.get('ram_slots_regrown', 0)}, 축소 {fs.get('ram_shrinks', 0)}회), VRAM {c0.get('vram_slots', 0)} 슬롯")
        eng = run["engine"] if run else "?"
        f = lambda x, k=1: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{k}f}"
        kind = ("VRAM " if pr.get("vram") else "RAM ") + f"{pr['hog_gib']:g} GiB"
        when = ("시작 전" if pre_hog else f"decode {pr['at']:g}s 후") + (f", {pr['dur']:g}s 뒤 종료 (종료 20s 후 {rate(late):.2f} tok/s)" if t_end else "")
        L.append(f"| {n} | {eng} | {kind} | {when} | {pr.get('engine_exit')} | {f(rate(bef), 2)} → {f(rate(aft), 2)} | {f(wmin, 2)} | "
                 f"{f(stat(sb, 99))}/{f(max(sb) if sb else None)} → {f(stat(sa, 99))}/{f(max(sa) if sa else None)} | "
                 f"{f(stat(ab, 99))}/{f(max(ab) if ab else None)} → {f(stat(aa, 99))}/{f(max(aa) if aa else None)} | "
                 f"{f(avail_min, 0)} | {f(pin_max, 0)} | {f(pout_sum, 0)} | {cache} |")
        out[n] = {"engine": eng, "hog_gib": pr["hog_gib"], "vram": pr.get("vram"), "at": pr["at"], "exit": pr.get("engine_exit"),
                  "hog_alloc_s": pr.get("hog_alloc_s"), "tok_s_before": rate(bef), "tok_s_after": rate(aft), "win_min_after": wmin,
                  "sleep_p99_before": stat(sb, 99), "sleep_p99_after": stat(sa, 99), "alloc_p99_before": stat(ab, 99),
                  "alloc_p99_after": stat(aa, 99), "avail_min_mb": avail_min, "pages_in_max": pin_max, "pages_out_sum": pout_sum,
                  "cache": cache}
    md = "\n".join(L)
    with open(os.path.join(PDIR, "summary.md"), "w", encoding="utf-8") as fo:
        fo.write(md + "\n")
    with open(os.path.join(PDIR, "summary.json"), "w", encoding="utf-8") as fo:
        json.dump(out, fo, ensure_ascii=False, indent=1)
    print(md)


if __name__ == "__main__":
    main()
