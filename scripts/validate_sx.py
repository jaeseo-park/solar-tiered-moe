"""Quality check of the sx engine against the llama.cpp baseline on the 3 benchmark prompts.

1) free-running greedy outputs (from bench results): token match rate, first divergence, the margin at the divergence
2) teacher forcing: the sx engine is fed llama.cpp's own generated tokens, so the two engines see identical contexts at
   every one of the 128 positions; compares the top-10 log-probabilities position by position
   (top-1 agreement, |d logprob| of the reference token, top-10 overlap)

usage: python validate_sx.py --ref results/llamacpp/<name>/results.json --sx results/sx/<name>/results.json [--tf]
"""
import argparse, json, os, sys
import numpy as np


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")


def tok_compare(a, b):
    n = min(len(a), len(b))
    same = sum(1 for i in range(n) if a[i] == b[i])
    div = next((i for i in range(n) if a[i] != b[i]), None)
    return {"n": n, "positional_match": same / max(1, n), "prefix_match": (div if div is not None else n) / max(1, n),
            "first_divergence": div}


def prob_compare(pa, pb, upto):
    """pa, pb: lists of {"id", "logprob", "top": [[id, lp], ...]} for the same contexts (first `upto` positions)"""
    d_ref, d_top, top1, overlap = [], [], 0, []
    for i in range(upto):
        A = {int(t): lp for t, lp in pa[i]["top"]}
        B = {int(t): lp for t, lp in pb[i]["top"]}
        a1 = max(A, key=A.get)
        b1 = max(B, key=B.get)
        top1 += a1 == b1
        common = set(A) & set(B)
        overlap.append(len(common) / max(1, len(A)))
        for t in common:
            d_top.append(abs(A[t] - B[t]))
        # the reference engine's chosen token
        rid = int(pa[i]["id"])
        if rid in B:
            d_ref.append(abs(pa[i]["logprob"] - B[rid]))
    d_ref, d_top = np.array(d_ref), np.array(d_top)
    return {"positions": upto, "top1_agree": top1 / max(1, upto), "top10_overlap": float(np.mean(overlap)) if overlap else None,
            "dlogprob_ref_mean": float(d_ref.mean()) if len(d_ref) else None, "dlogprob_ref_max": float(d_ref.max()) if len(d_ref) else None,
            "dlogprob_top10_mean": float(d_top.mean()) if len(d_top) else None, "dlogprob_top10_p99": float(np.quantile(d_top, 0.99)) if len(d_top) else None}


def teacher_forced(ref, cfg):
    import sx
    eng = sx.Engine(**cfg)
    out = []
    for P in ref["prompts"]:
        run = P["runs"][0]
        ids, toks = P["prompt_ids"], run["tokens"]
        eng.reset()
        tok = eng.prefill(ids, True)
        probs = []
        for i, t in enumerate(toks):
            top, lp = eng.topk(10)
            probs.append({"id": int(np.argmax(eng.logits)), "logprob": float(lp.max()), "top": top, "ref_id": t, "ref_lp": float(lp[t])})
            if i + 1 < len(toks):
                eng.decode(t, True)
        out.append({"index": P["index"], "probs": probs})
        print(f"teacher-forced p{P['index']}: {len(probs)} positions", flush=True)
    eng.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--sx", required=True)
    ap.add_argument("--tf", action="store_true", help="run the teacher-forced comparison (loads the engine)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "validation.json"))
    a = ap.parse_args()
    ref = json.load(open(a.ref, encoding="utf-8"))
    sxr = json.load(open(a.sx, encoding="utf-8"))
    report = {"ref": a.ref, "sx": a.sx, "free_running": [], "teacher_forced": []}
    for P in ref["prompts"]:
        S = next(x for x in sxr["prompts"] if x["index"] == P["index"])
        assert S["prompt_ids"] == P["prompt_ids"], "prompt token ids differ"
        for rr in P["runs"]:
            for sr in S["runs"]:
                tc = tok_compare(rr["tokens"], sr["tokens"])
                upto = tc["first_divergence"] if tc["first_divergence"] is not None else tc["n"]
                pc = prob_compare(rr["probs"], sr["probs"], upto)
                e = {"prompt": P["index"], "ref_run": rr["run"], "sx_run": sr["run"], **tc, **{"prefix_" + k: v for k, v in pc.items()}}
                if tc["first_divergence"] is not None:
                    i = tc["first_divergence"]
                    e["at_divergence"] = {"ref_top3": rr["probs"][i]["top"][:3], "sx_top3": sr["probs"][i]["top"][:3]}
                report["free_running"].append(e)
                print(f"p{P['index']} llama.cpp {rr['run']:5s} vs sx {sr['run']:5s}: tokens {tc['positional_match']*100:.1f}% positional, "
                      f"prefix {tc['prefix_match']*100:.1f}% (first divergence {tc['first_divergence']}), "
                      f"|dlogprob| ref mean {f4(pc['dlogprob_ref_mean'])} max {f4(pc['dlogprob_ref_max'])}", flush=True)
        # llama.cpp against itself (cold vs warm) as the noise floor
        if len(P["runs"]) > 1:
            tc = tok_compare(P["runs"][0]["tokens"], P["runs"][1]["tokens"])
            report["free_running"].append({"prompt": P["index"], "ref_run": "cold", "sx_run": "llama.cpp warm (self)", **tc})
            print(f"p{P['index']} llama.cpp cold vs llama.cpp warm: tokens {tc['positional_match']*100:.1f}% positional", flush=True)
    if a.tf:
        cfg = sxr.get("cfg", {})
        tf = teacher_forced(ref, cfg)
        for P, T in zip(ref["prompts"], tf):
            rp = P["runs"][0]["probs"]
            pc = prob_compare(rp, T["probs"], min(len(rp), len(T["probs"])))
            agree_ref = sum(1 for x in T["probs"] if x["id"] == x["ref_id"]) / len(T["probs"])
            report["teacher_forced"].append({"prompt": P["index"], "sx_argmax_equals_ref_token": agree_ref, **pc})
            print(f"p{P['index']} teacher-forced: sx argmax == llama.cpp token {agree_ref*100:.1f}%  top1 agree {pc['top1_agree']*100:.1f}%  "
                  f"top10 overlap {pc['top10_overlap']*100:.1f}%  |dlogprob| ref mean {f4(pc['dlogprob_ref_mean'])} max {f4(pc['dlogprob_ref_max'])}  "
                  f"top10 mean {f4(pc['dlogprob_top10_mean'])} p99 {f4(pc['dlogprob_top10_p99'])}", flush=True)
        report["teacher_forced_raw"] = tf
    json.dump(report, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
