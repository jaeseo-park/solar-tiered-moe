"""Analysis of the round-2 stress runs: speed per op / window, expert routing statistics from the sx traces,
cache miss-ratio curves (trace-driven simulation), and sx vs llama.cpp consistency on identical contexts.
usage: stress_analyze.py [pairs...]   pair = SXRUN:LLAMARUN (llama part optional), e.g. sx_T1:ll_T1
writes results/stress/analysis/<sxrun>.json and prints a summary
"""
import json, math, os, sys
from collections import OrderedDict
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
SDIR = os.path.join(ROOT, "results", "stress")
RUNS = os.path.join(SDIR, "runs")
NL, NE, NK = 48, 128, 8
DOWN_Q6 = "666666446446446446446446446446446446446446666666"
EXPERT_MB = {"6": (2 * 2949120 + 4300800) / 1e6, "4": 3 * 2949120 / 1e6}


def load_run(name):
    p = os.path.join(RUNS, name + ".json")
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_stream(name):
    with open(os.path.join(SDIR, "streams", name + ".json"), encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------ speed
def speed_summary(run):
    out = {"prefill": [], "decode": []}
    for rec in run["ops"]:
        if rec["op"] == "prefill":
            d = {"n": rec["n"], "pos_end": rec["pos_end"], "time_s": rec["time_s"], "tok_s": rec["n"] / rec["time_s"],
                 "nvme_gb": rec["nvme_gb"]}
            if run["engine"] == "llama.cpp" and rec.get("server"):
                d["server_prompt_n"] = rec["server"].get("prompt_n")
                d["server_prompt_s"] = (rec["server"].get("prompt_ms") or 0) / 1e3
            out["prefill"].append(d)
        elif rec["op"] == "decode":
            t = np.array(rec["times"]) if rec.get("times") else np.array([])
            if run["engine"] == "llama.cpp" and rec.get("server_prompt_ms"):
                ts = np.array([x / 1e3 for x in rec["server_prompt_ms"] if x is not None])
            else:
                ts = None
            wins = rec.get("windows", [])
            wtok = [w["n"] / w["dec_s"] for w in wins if w["dec_s"] > 0]
            nv = sum(w["nvme_gb"] for w in wins)
            d = {"n": len(t), "pos_end": rec["pos_end"], "tok_s": len(t) / t.sum() if len(t) else None,
                 "tok_s_server": len(ts) / ts.sum() if ts is not None and len(ts) else None,
                 "win_tok_s": wtok, "win_min": min(wtok) if wtok else None, "win_max": max(wtok) if wtok else None,
                 "nvme_gb_per_tok": nv / max(1, len(t)), "p50_ms": float(np.median(t) * 1e3) if len(t) else None,
                 "p99_ms": float(np.percentile(t, 99) * 1e3) if len(t) else None}
            if run["engine"] == "sx":
                st = {}
                for w in wins:
                    for k, v in w["stats"].items():
                        if isinstance(v, (int, float)):
                            st[k] = st.get(k, 0) + v
                sel = sum(st.get(k, 0) for k in ("sel_vram", "sel_ram", "sel_inflight", "sel_miss"))
                n = max(1, len(t))
                d.update({"sel_tot": sel, "h_vram": st.get("sel_vram", 0) / max(1, sel), "h_ram": st.get("sel_ram", 0) / max(1, sel),
                          "h_inflight": st.get("sel_inflight", 0) / max(1, sel), "h_miss": st.get("sel_miss", 0) / max(1, sel),
                          "ms_front": 1e3 * st.get("t_gpu_front", 0) / n, "ms_cpu": 1e3 * st.get("t_dec_cpu", 0) / n,
                          "ms_stall": 1e3 * st.get("t_dec_stall", 0) / n, "ms_head": 1e3 * st.get("t_dec_head", 0) / n,
                          "ms_setup": 1e3 * st.get("t_dec_setup", 0) / n, "ms_gpu_wait": 1e3 * st.get("t_dec_gpu_wait", 0) / n,
                          "eng_gb_per_tok": (st.get("dec_bytes_demand", 0) + st.get("dec_bytes_prefetch", 0)) / 1e9 / n,
                          "demand_gb_per_tok": st.get("dec_bytes_demand", 0) / 1e9 / n,
                          "pf_used_frac": st.get("dec_prefetch_used", 0) / max(1, st.get("dec_prefetch_issued", 0)),
                          "promotions_per_tok": st.get("promotions", 0) / n})
                pt = [w["stats"].get("pred_tot") for w in wins]
                ph = [w["stats"].get("pred_hit") for w in wins]
                if pt and pt[0] is not None:
                    tot = np.sum(pt, axis=0)
                    hit = np.sum(ph, axis=0)
                    d["pred_hit_by_rank"] = [float(h / max(1, t_)) for h, t_ in zip(hit, tot)]
                    d["pred_hit_mean"] = float(hit.sum() / max(1, tot.sum()))
            out["decode"].append(d)
    return out


# ------------------------------------------------------------------------------------------------ routing
def trace_segments(stream, ops_run=None):
    """(kind, op index, n rows) in trace order"""
    seg = []
    for i, op in enumerate(stream["ops"]):
        if op["op"] == "prefill":
            seg.append(("prefill", i, len(op["ids"])))
        elif op["op"] == "decode":
            seg.append(("decode", i, len(op["ids"]) - 1))
    return seg


def lru_misses(acc, cap_per_class, n_skip=0):
    """acc: int array of global expert ids (l*128+e) in access order; returns misses counted after n_skip accesses"""
    res = [OrderedDict(), OrderedDict()]
    misses = 0
    for i, e in enumerate(acc):
        c = 0 if DOWN_Q6[e // NE] == "6" else 1
        r = res[c]
        if e in r:
            r.move_to_end(e)
            continue
        if i >= n_skip:
            misses += 1
        if len(r) >= cap_per_class:
            r.popitem(last=False)
        r[e] = 1
    return misses


def routing_stats(tr, seg):
    """tr: [rows][48][8] int16. decode rows only for most statistics."""
    gid = (np.arange(NL)[None, :, None] * NE + tr.astype(np.int64))  # [rows][48][8]
    rows_dec = []
    r = 0
    kinds = []
    for kind, oi, n in seg:
        if kind == "decode":
            rows_dec.extend(range(r, r + n))
        kinds.extend([kind] * n)
        r += n
    rows_dec = np.array(rows_dec, dtype=np.int64)
    out = {"rows": int(tr.shape[0]), "rows_decode": int(len(rows_dec))}
    if len(rows_dec) == 0:
        return out
    g = gid[rows_dec].reshape(len(rows_dec), -1)  # [T][384]
    cnt = np.bincount(g.ravel(), minlength=NL * NE)
    out["distinct_decode"] = int((cnt > 0).sum())
    allcnt = np.bincount(gid.reshape(-1), minlength=NL * NE)
    out["distinct_all"] = int((allcnt > 0).sum())
    # popularity: share of selections covered by the K most used experts (static oracle placement)
    srt = np.sort(cnt)[::-1]
    tot = cnt.sum()
    out["static_top_share"] = {str(K): float(srt[:K].sum() / tot) for K in (163, 326, 1100, 2200, 3072)}
    # per-layer usage entropy (bits, max 7) and effective experts per layer
    H = []
    for l in range(NL):
        c = cnt[l * NE:(l + 1) * NE].astype(np.float64)
        p = c[c > 0] / c.sum()
        H.append(float(-(p * np.log2(p)).sum()))
    out["layer_entropy_bits_mean"] = float(np.mean(H))
    out["layer_entropy_bits_min"] = float(np.min(H))
    out["eff_experts_per_layer"] = float(np.mean([2 ** h for h in H]))
    # working set: distinct experts within windows of tau decode tokens
    ws = {}
    for tau in (1, 8, 32, 128, 512):
        if len(rows_dec) < tau:
            continue
        vals = []
        for s in range(0, len(rows_dec) - tau + 1, max(1, tau // 2)):
            vals.append(len(np.unique(g[s:s + tau])))
        ws[str(tau)] = float(np.mean(vals))
    out["working_set"] = ws
    # reuse: fraction of selections whose expert was used by the previous token (same layer)
    prev = (g[1:, :, None] == g[:-1, None, :]).any(-1) if False else None
    same = 0
    gg = gid[rows_dec]  # [T][48][8]
    for t in range(1, len(rows_dec)):
        same += sum(len(np.intersect1d(gg[t, l], gg[t - 1, l], assume_unique=True)) for l in range(0, NL, 4))
    out["reuse_prev_token_frac_sampled"] = float(same / max(1, (len(rows_dec) - 1) * (NL // 4) * NK))
    return out


def mrc(tr, seg, caps=(163, 550, 1100, 1600, 2200, 3072)):
    """LRU misses per decoded token vs. capacity per class, the whole trace replayed (prefill warms the cache)"""
    gid = (np.arange(NL)[None, :, None] * NE + tr.astype(np.int64)).reshape(-1)
    # decode access mask
    mask = np.zeros(tr.shape[0], dtype=bool)
    r = 0
    for kind, oi, n in seg:
        if kind == "decode":
            mask[r:r + n] = True
        r += n
    acc_mask = np.repeat(mask, NL * NK)
    n_dec = int(mask.sum())
    res = {}
    for cap in caps:
        rs = [OrderedDict(), OrderedDict()]
        miss = 0
        for e, m in zip(gid.tolist(), acc_mask.tolist()):
            c = 0 if DOWN_Q6[e // NE] == "6" else 1
            rr = rs[c]
            if e in rr:
                rr.move_to_end(e)
                continue
            if m:
                miss += 1
            if len(rr) >= cap:
                rr.popitem(last=False)
            rr[e] = 1
        res[str(cap)] = miss / max(1, n_dec)
    return res


# ------------------------------------------------------------------------------------------------ consistency
def positions(run):
    """list over decode ops of position records (top list, forced, lp_forced), plus prefill 'next' records"""
    out = []
    for rec in run["ops"]:
        if rec["op"] == "prefill" and rec.get("next") and rec["next"].get("forced") is not None:
            out.append(rec["next"])
        elif rec["op"] == "decode":
            out.extend(rec.get("positions") or [])
    return out


def consistency(sxr, llr):
    a, b = positions(sxr), positions(llr)
    n = min(len(a), len(b))
    agree = dl = 0
    dls, margins_dis, dis = [], [], []
    agree_nt = n_nt = 0
    cov = 0
    for i in range(n):
        x, y = a[i], b[i]
        if not x or not y or not x.get("top") or not y.get("top"):
            continue
        tx, ty = x["top"][0][0], y["top"][0][0]
        mx = x["top"][0][1] - x["top"][1][1]
        my = y["top"][0][1] - y["top"][1][1]
        if tx == ty:
            agree += 1
        else:
            dis.append(i)
            margins_dis.append(min(mx, my))
        if min(mx, my) > 0.5:
            n_nt += 1
            agree_nt += tx == ty
        if x.get("lp_forced") is not None and y.get("lp_forced") is not None:
            dls.append(abs(x["lp_forced"] - y["lp_forced"]))
            cov += 1
    dls = np.array(dls) if dls else np.array([np.nan])
    return {"n": n, "top1_agree": agree / max(1, n), "n_disagree": len(dis), "disagree_margin_max": max(margins_dis) if margins_dis else None,
            "nontie_n": n_nt, "nontie_agree": agree_nt / max(1, n_nt), "forced_lp_n": cov,
            "dlp_mean": float(np.nanmean(dls)), "dlp_p95": float(np.nanpercentile(dls, 95)), "dlp_max": float(np.nanmax(dls)),
            "disagree_idx": dis[:50]}


def main():
    pairs = sys.argv[1:]
    os.makedirs(os.path.join(SDIR, "analysis"), exist_ok=True)
    for pr in pairs:
        sxn, _, lln = pr.partition(":")
        sxr = load_run(sxn)
        if sxr is None:
            print("missing", sxn)
            continue
        st = load_stream(sxr["stream"])
        seg = trace_segments(st)
        res = {"sx": sxn, "stream": sxr["stream"], "desc": st.get("desc"), "cache": sxr.get("cache"), "sx_speed": speed_summary(sxr),
               "sx_peak": sxr.get("peak"), "load_s": sxr.get("load_s")}
        tp = os.path.join(RUNS, sxn + "_trace.npy")
        if os.path.exists(tp):
            tr = np.load(tp)
            res["routing"] = routing_stats(tr, seg)
            res["lru_mrc"] = mrc(tr, seg)
        if lln:
            llr = load_run(lln)
            if llr is not None:
                res["llama"] = lln
                res["ll_speed"] = speed_summary(llr)
                res["ll_peak"] = llr.get("peak")
                res["consistency"] = consistency(sxr, llr)
        with open(os.path.join(SDIR, "analysis", sxn + ".json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        # print
        print(f"=== {sxn} ({sxr['stream']}) cache RAM {res['cache']['ram_slots']} VRAM {res['cache']['vram_slots']} slots")
        for p in res["sx_speed"]["prefill"]:
            print(f"  prefill {p['n']:5d} tok -> pos {p['pos_end']:5d}: {p['time_s']:7.2f} s ({p['tok_s']:6.1f} tok/s) NVMe {p['nvme_gb']:.1f} GB")
        for d in res["sx_speed"]["decode"]:
            print(f"  decode {d['n']:5d} tok -> pos {d['pos_end']:5d}: {d['tok_s']:.2f} tok/s (win {d['win_min']:.2f}..{d['win_max']:.2f}) "
                  f"NVMe {d['nvme_gb_per_tok']:.3f} GB/tok  VRAM {d['h_vram']:.1%} RAM {d['h_ram']:.1%} infl {d['h_inflight']:.1%} miss {d['h_miss']:.1%} "
                  f"| front {d['ms_front']:.1f} cpu {d['ms_cpu']:.1f} stall {d['ms_stall']:.1f} head {d['ms_head']:.1f} ms  pred {d.get('pred_hit_mean', 0):.1%}")
        if "routing" in res:
            r = res["routing"]
            print(f"  routing: distinct decode {r.get('distinct_decode')} / all {r.get('distinct_all')}, entropy {r.get('layer_entropy_bits_mean', 0):.2f} bits "
                  f"(eff {r.get('eff_experts_per_layer', 0):.1f}/layer), static top-326 {r.get('static_top_share', {}).get('326', 0):.1%} "
                  f"top-2200 {r.get('static_top_share', {}).get('2200', 0):.1%}, WS {r.get('working_set')}, reuse {r.get('reuse_prev_token_frac_sampled', 0):.1%}")
            print(f"  LRU misses/token by cap/class: {res['lru_mrc']}")
        if "ll_speed" in res:
            for p in res["ll_speed"]["prefill"]:
                print(f"  [llama] prefill {p['n']:5d} tok: {p['time_s']:7.2f} s ({p['tok_s']:6.1f} tok/s) NVMe {p['nvme_gb']:.1f} GB")
            for d in res["ll_speed"]["decode"]:
                print(f"  [llama] decode {d['n']:5d} tok -> pos {d['pos_end']}: {d['tok_s']:.2f} tok/s (server {d['tok_s_server'] or 0:.2f}) "
                      f"NVMe {d['nvme_gb_per_tok']:.3f} GB/tok")
            c = res["consistency"]
            print(f"  consistency: n {c['n']} top-1 agree {c['top1_agree']:.2%} (non-tie {c['nontie_agree']:.2%} of {c['nontie_n']}), "
                  f"|dlp| mean {c['dlp_mean']:.4f} p95 {c['dlp_p95']:.4f} max {c['dlp_max']:.3f}")


if __name__ == "__main__":
    main()
