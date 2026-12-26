"""Tables for REPORT_STRESS.md from the round-2 runs (results/stress/runs/*.json) and exact references (results/stress/ref).
usage: stress_report.py [ENGINE_TAG ...]   default tags: sx2 sx3 ll   -> results/stress/summary.md + summary.json"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.stdout.reconfigure(encoding="utf-8")
SDIR = os.path.join(ROOT, "results", "stress")
RUNS = os.path.join(SDIR, "runs")
STREAMS = ["T1_ko_long", "T2_multiturn_switch", "T3_random_tokens", "T4_long_prompt", "T5_thinking", "T6_code_long", "T7_domain_interleave"]


def load(name):
    p = os.path.join(RUNS, name + ".json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_ref(stream):
    """exact float64 reference of the stream (full, else the longest --limit run)"""
    import glob
    p = os.path.join(SDIR, "ref", stream + ".json")
    if not os.path.exists(p):
        c = sorted(glob.glob(os.path.join(SDIR, "ref", stream + "_l*.json")), key=lambda x: int(x.rsplit("_l", 1)[1][:-5]))
        if not c:
            return None
        p = c[-1]
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def summarize(run):
    """speed / I/O / cache numbers of one run"""
    pre = [r for r in run["ops"] if r["op"] == "prefill"]
    dec = [r for r in run["ops"] if r["op"] == "decode"]
    times = np.concatenate([np.array(r["times"]) for r in dec]) if dec else np.array([])
    if run["engine"] == "llama.cpp":
        srv = np.concatenate([np.array([x for x in r["server_prompt_ms"] if x is not None]) / 1e3 for r in dec]) if dec else np.array([])
    wins = [w for r in dec for w in r.get("windows", [])]
    d = {"engine": run["engine"], "n_prefill_ops": len(pre), "prefill_tok": sum(r["n"] for r in pre),
         "prefill_s": sum(r["time_s"] for r in pre), "ttft_first_s": pre[0]["time_s"] if pre else None,
         "prefill_nvme_gb": sum(r["nvme_gb"] for r in pre), "prefill_times": [round(r["time_s"], 2) for r in pre],
         "prefill_ns": [r["n"] for r in pre], "n_dec": int(len(times))}
    if run["engine"] == "llama.cpp":
        d["prefill_server_s"] = sum((r.get("server") or {}).get("prompt_ms", 0) / 1e3 for r in pre)
    if len(times):
        tt = srv if run["engine"] == "llama.cpp" and len(srv) == len(times) else times
        d["dec_tok_s"] = float(len(tt) / tt.sum())
        d["dec_tok_s_wall"] = float(len(times) / times.sum())
        d["p50_ms"] = float(np.median(tt) * 1e3)
        d["p99_ms"] = float(np.percentile(tt, 99) * 1e3)
        d["max_ms"] = float(tt.max() * 1e3)
        # 64-token windows of the decode-time series (engine time)
        wt, i = [], 0
        for r in dec:
            t = srv[i:i + len(r["times"])] if run["engine"] == "llama.cpp" and len(srv) == len(times) else np.array(r["times"])
            i += len(r["times"])
            for k in range(0, len(t), 64):
                seg = t[k:k + 64]
                if len(seg) >= 16:
                    wt.append(float(len(seg) / seg.sum()))
        d["win_min"] = min(wt) if wt else None
        d["win_max"] = max(wt) if wt else None
        d["win_series"] = wt
        d["dec_nvme_gb_per_tok"] = sum(w["nvme_gb"] for w in wins) / max(1, len(times))
    if run["engine"] == "sx" and wins:
        st = {}
        for w in wins:
            for k, v in w["stats"].items():
                if isinstance(v, (int, float)):
                    st[k] = st.get(k, 0) + v
        sel = sum(st.get(k, 0) for k in ("sel_vram", "sel_ram", "sel_inflight", "sel_miss"))
        n = max(1, len(times))
        d.update({"h_vram": st.get("sel_vram", 0) / max(1, sel), "h_ram": st.get("sel_ram", 0) / max(1, sel),
                  "h_inflight": st.get("sel_inflight", 0) / max(1, sel), "h_miss": st.get("sel_miss", 0) / max(1, sel),
                  "ms_stall": 1e3 * st.get("t_dec_stall", 0) / n, "ms_cpu": 1e3 * st.get("t_dec_cpu", 0) / n,
                  "ms_front": 1e3 * st.get("t_gpu_front", 0) / n, "ms_head": 1e3 * st.get("t_dec_head", 0) / n,
                  "eng_gb_per_tok": (st.get("dec_bytes_demand", 0) + st.get("dec_bytes_prefetch", 0)) / 1e9 / n,
                  "promotions_per_tok": st.get("promotions", 0) / n})
        pst = {}
        for r in pre:
            for k, v in r["stats"].items():
                if isinstance(v, (int, float)):
                    pst[k] = pst.get(k, 0) + v
        d["pf_big_calls"] = pst.get("pf_big_calls", 0)
        d["pf_attn_s"] = pst.get("t_pf_attn", 0)
        d["pf_moe_s"] = pst.get("t_pf_moe", 0)
        d["pf_wait_s"] = pst.get("t_pf_wait", 0)
        d["pf_h2d_gb"] = pst.get("pf_h2d_bytes", 0) / 1e9
        d["pf_eng_gb"] = (pst.get("bytes_demand", 0) + pst.get("bytes_prefetch", 0)) / 1e9
    pk = run.get("peak") or {}
    d["peak_vram_mib"] = pk.get("gpu_mib_peak")
    d["peak_sys_ram_gib"] = pk.get("ram_used_gib_peak")
    d["peak_ws_gib"] = pk.get("proc_ws_gib_peak")
    d["cache"] = run.get("cache")
    return d


def positions(run):
    out = []
    for rec in run["ops"]:
        if rec["op"] == "prefill" and rec.get("next") and rec["next"].get("forced") is not None:
            out.append(rec["next"])
        elif rec["op"] == "decode":
            out.extend(rec.get("positions") or [])
    return out


def agree(pa, pb, margin=0.5):
    """top-1 agreement of two position lists (same stream), overall and where both margins > margin; |d logp(forced)|"""
    n = min(len(pa), len(pb))
    a = nt = ant = 0
    dl, d1 = [], []
    for i in range(n):
        x, y = pa[i], pb[i]
        if not x or not y or not x.get("top") or not y.get("top"):
            continue
        tx, ty = x["top"][0][0], y["top"][0][0]
        a += tx == ty
        mx = x["top"][0][1] - x["top"][1][1] if len(x["top"]) > 1 else 9
        my = y["top"][0][1] - y["top"][1][1] if len(y["top"]) > 1 else 9
        if min(mx, my) > margin:
            nt += 1
            ant += tx == ty
        if x.get("lp_forced") is not None and y.get("lp_forced") is not None:
            dl.append(abs(x["lp_forced"] - y["lp_forced"]))
        ly = dict((t, l) for t, l in y["top"]).get(tx)  # logp of x's top-1 token on both sides (llama gives only its top-10)
        if ly is not None:
            d1.append(abs(x["top"][0][1] - ly))
    dl = np.array(dl) if dl else np.array([np.nan])
    d1 = np.array(d1) if d1 else np.array([np.nan])
    return {"n": n, "top1": a / max(1, n), "nontie_n": nt, "nontie_top1": ant / max(1, nt), "dlp_mean": float(np.nanmean(dl)),
            "dlp_p99": float(np.nanpercentile(dl, 99)), "dlp_n": int(np.isfinite(dl).sum()),
            "d1_mean": float(np.nanmean(d1)), "d1_p99": float(np.nanpercentile(d1, 99))}


def ref_positions(ref):
    return ref["positions"]


def main():
    tags = sys.argv[1:] or ["sx2", "sx3", "ll"]
    res = {}
    for st in STREAMS:
        s = st.split("_")[0]
        res[st] = {}
        runs = {}
        for t in tags:
            r = load(f"{t}_{s}")
            if r is not None:
                runs[t] = r
                res[st][t] = summarize(r)
        pos = {t: positions(r) for t, r in runs.items()}
        ref = load_ref(st)
        cons = {}
        tl = list(runs)
        for i in range(len(tl)):
            for j in range(i + 1, len(tl)):
                cons[f"{tl[i]}~{tl[j]}"] = agree(pos[tl[i]], pos[tl[j]])
        if ref is not None:
            rp = ref_positions(ref)
            off = ref.get("first_pos_index", 0)
            for t in tl:
                cons[f"{t}~exact"] = agree(pos[t][off:off + len(rp)], rp)
        res[st]["consistency"] = cons
    with open(os.path.join(SDIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    # markdown
    L = []
    f2 = lambda x, k=2: "-" if x is None else f"{x:.{k}f}"
    L.append("| 스트림 | 엔진 | prefill 토큰 | prefill 합계 s (첫 TTFT s) | decode 토큰 | decode tok/s | 최저 64토큰 창 | p99 ms | NVMe GB/토큰 | VRAM/RAM/적재중/미스 % | 피크 VRAM MiB / 프로세스 WS GiB |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for st in STREAMS:
        for t in tags:
            d = res[st].get(t)
            if not d:
                continue
            hits = (f"{d['h_vram']*100:.1f}/{d['h_ram']*100:.1f}/{d['h_inflight']*100:.1f}/{d['h_miss']*100:.1f}" if "h_vram" in d else "-")
            L.append(f"| {st} | {t} | {d['prefill_tok']} | {f2(d['prefill_s'],1)} ({f2(d['ttft_first_s'],1)}) | {d['n_dec']} | {f2(d.get('dec_tok_s'))} | "
                     f"{f2(d.get('win_min'))} | {f2(d.get('p99_ms'),0)} | {f2(d.get('dec_nvme_gb_per_tok'),3)} | {hits} | "
                     f"{d['peak_vram_mib']} / {f2(d['peak_ws_gib'],1)} |")
    L.append("")
    L.append("| 스트림 | 쌍 | 비교 위치 | top-1 일치 | non-tie(margin>0.5) 일치 | \\|Δlogp(정답 토큰)\\| 평균 / p99 | \\|Δlogp(top-1 토큰)\\| 평균 / p99 |")
    L.append("|---|---|---|---|---|---|---|")
    for st in STREAMS:
        for k, c in res[st]["consistency"].items():
            L.append(f"| {st} | {k} | {c['n']} | {c['top1']*100:.2f}% | {c['nontie_top1']*100:.2f}% ({c['nontie_n']}) | {c['dlp_mean']:.4f} / {c['dlp_p99']:.4f} | {c['d1_mean']:.4f} / {c['d1_p99']:.4f} |")
    md = "\n".join(L)
    with open(os.path.join(SDIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
