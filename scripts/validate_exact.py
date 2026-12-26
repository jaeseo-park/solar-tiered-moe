"""Teacher-forced accuracy of each implementation against the exact float64 reference (scripts/ref_exact.py).

All candidates see the same contexts: the prompt + llama.cpp baseline's own greedy generation (128 tokens). At each of the
128 positions the candidate's next-token log-probabilities are compared with the exact ones:
  top-1 agreement with the exact argmax, |d logprob| of the teacher token and of the exact top-1 token,
  and (candidates with full distributions) KL(exact || candidate).

candidates
  llama.cpp baseline           top-10 logprobs from its own run (its run IS the teacher sequence)
  --emu DIR[:label] ...        full log-probs from ref_exact.py --emulate runs
  --sx NAME [--cfg k=v ...]    runs the sx engine teacher-forced now (full logits), saves results/sx/NAME/tf_exact.json
  --tfjson FILE[:label] ...    a teacher-forced top-k json (prompts[].positions[].top / teacher_logprob), e.g. llama.cpp re-runs

usage: validate_exact.py --exact results/ref/exact --ref results/llamacpp/baseline_t14/results.json [--sx NAME] [--emu ...]
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")


def lsm(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def summarize(rows):
    """rows: list of per-position dicts -> aggregate"""
    out = {"positions": len(rows)}
    out["top1_agree"] = float(np.mean([r["top1"] for r in rows]))
    for k in ("dlp_teacher", "dlp_top1", "kl"):
        v = np.array([r[k] for r in rows if r.get(k) is not None], dtype=np.float64)
        if len(v):
            out[k + "_mean"] = float(v.mean())
            out[k + "_p95"] = float(np.quantile(v, 0.95))
            out[k + "_max"] = float(v.max())
            out[k + "_n"] = int(len(v))
    return out


def eval_full(P, Q, teacher):
    rows = []
    for j in range(P.shape[0]):
        a = int(P[j].argmax())
        rows.append({"top1": int(Q[j].argmax()) == a, "dlp_teacher": abs(P[j, teacher[j]] - Q[j, teacher[j]]),
                     "dlp_top1": abs(P[j, a] - Q[j, a]), "kl": float((np.exp(P[j]) * (P[j] - Q[j])).sum())})
    return rows


def eval_topk(P, positions, teacher):
    """positions[j] = {"top": [[id, lp], ...], "teacher_logprob": lp or None}"""
    rows = []
    for j in range(P.shape[0]):
        a = int(P[j].argmax())
        T = {int(t): float(lp) for t, lp in positions[j]["top"]}
        q1 = max(T, key=T.get)
        tl = positions[j].get("teacher_logprob")
        if tl is None:
            tl = T.get(int(teacher[j]))
        rows.append({"top1": q1 == a, "dlp_teacher": None if tl is None else abs(P[j, teacher[j]] - tl),
                     "dlp_top1": abs(P[j, a] - T[a]) if a in T else None, "kl": None})
    return rows


def run_sx_tf(name, cfg, exact, prompts):
    import sx
    eng = sx.Engine(**cfg)
    res = {"name": name, "cfg": cfg, "prompts": []}
    for pi, (prm, teacher) in prompts.items():
        eng.reset()
        eng.prefill(prm, True)
        L = [lsm(eng.logits)]
        for t in teacher[:-1]:
            eng.decode(t, True)
            L.append(lsm(eng.logits))
        Q = np.stack(L)
        rows = eval_full(exact[pi], Q, teacher)
        top = np.argsort(-Q, axis=1)[:, :10]
        res["prompts"].append({"index": pi, "rows": rows, "positions": [
            {"top": [[int(i), float(Q[j, i])] for i in top[j]], "teacher_logprob": float(Q[j, teacher[j]])} for j in range(len(teacher))]})
        print(f"  sx teacher-forced p{pi}: {summarize(rows)}", flush=True)
    eng.close()
    d = os.path.join(ROOT, "results", "sx", name)
    os.makedirs(d, exist_ok=True)
    json.dump(res, open(os.path.join(d, "tf_exact.json"), "w", encoding="utf-8"))
    return {p["index"]: p["rows"] for p in res["prompts"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exact", default=os.path.join(ROOT, "results", "ref", "exact"))
    ap.add_argument("--ref", default=os.path.join(ROOT, "results", "llamacpp", "baseline_t14", "results.json"))
    ap.add_argument("--emu", nargs="*", default=[])
    ap.add_argument("--tfjson", nargs="*", default=[])
    ap.add_argument("--sx", default=None)
    ap.add_argument("--sxjson", nargs="*", default=[], help="saved results/sx/NAME/tf_exact.json files to include")
    ap.add_argument("--cfg", action="append", default=[])
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "validation_exact.json"))
    args = ap.parse_args()

    summ = json.load(open(os.path.join(args.exact, "summary.json"), encoding="utf-8"))
    ref = json.load(open(args.ref, encoding="utf-8"))
    exact, prompts, teach = {}, {}, {}
    for P in summ["prompts"]:
        pi = P["index"]
        exact[pi] = np.load(os.path.join(args.exact, f"p{pi}_logprobs.npy")).astype(np.float64)
        prompts[pi] = (P["prompt_ids"], P["teacher_tokens"])
        teach[pi] = np.array(P["teacher_tokens"])
    cands = {}
    # llama.cpp baseline (its own run = teacher)
    rows = {}
    for P in ref["prompts"]:
        pi = P["index"]
        if pi not in exact:
            continue
        run = P["runs"][summ.get("run", 0)]
        assert run["tokens"] == prompts[pi][1]
        pos = [{"top": pr["top"], "teacher_logprob": pr["logprob"]} for pr in run["probs"]]
        rows[pi] = eval_topk(exact[pi], pos, teach[pi])
    cands["llama.cpp baseline (t14)"] = rows
    for spec in args.tfjson:
        fn, _, label = spec.partition(":")
        J = json.load(open(fn, encoding="utf-8"))
        cands[label or fn] = {p["index"]: eval_topk(exact[p["index"]], p["positions"], teach[p["index"]]) for p in J["prompts"] if p["index"] in exact}
    for spec in args.sxjson:
        fn, _, label = spec.partition(":")
        J = json.load(open(fn, encoding="utf-8"))
        cands[label or ("sx " + J["name"])] = {p["index"]: p["rows"] for p in J["prompts"]}
    for spec in args.emu:
        d, _, label = spec.partition(":")
        cands[label or os.path.basename(d)] = {pi: eval_full(exact[pi], np.load(os.path.join(d, f"p{pi}_logprobs.npy")).astype(np.float64), teach[pi])
                                               for pi in exact}
    if args.sx:
        cfg = {"ctx": 2048}
        for kv in args.cfg:
            k, v = kv.split("=")
            cfg[k] = float(v) if "." in v else int(v)
        cands[f"sx {args.sx}"] = run_sx_tf(args.sx, cfg, exact, prompts)

    out = {"exact": args.exact, "teacher": args.ref, "candidates": {}}
    print(f"\n{'candidate':44s} {'top1':>6s} {'|dlp| teacher mean/p95/max':>28s} {'|dlp| exact-top1 mean/max':>26s} {'KL mean/p95/max':>24s}")
    for name, per in cands.items():
        allrows = [r for pi in sorted(per) for r in per[pi]]
        S = summarize(allrows)
        out["candidates"][name] = {"all": S, "per_prompt": {str(pi): summarize(per[pi]) for pi in sorted(per)}}
        kl = f"{S['kl_mean']:.4f}/{S['kl_p95']:.3f}/{S['kl_max']:.2f}" if "kl_mean" in S else "-"
        print(f"{name:44s} {S['top1_agree']*100:5.1f}% {S['dlp_teacher_mean']:8.4f}/{S['dlp_teacher_p95']:.3f}/{S['dlp_teacher_max']:.2f}       "
              f"{S['dlp_top1_mean']:8.4f}/{S['dlp_top1_max']:.2f}      {kl:>24s}")
    json.dump(out, open(args.out, "w", encoding="utf-8"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
