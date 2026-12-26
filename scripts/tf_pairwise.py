"""Teacher-forced pairwise agreement on the 384 shared contexts (llama.cpp cold-run sequences):
llama.cpp vs exact, sx vs exact, and sx vs llama.cpp directly (top-1 token match + |dlogprob| of the teacher token)."""
import json, os, sys
import statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.stdout.reconfigure(encoding="utf-8")
L = json.load(open(os.path.join(ROOT, "results/llamacpp/baseline_t14/results.json"), encoding="utf-8"))
E = json.load(open(os.path.join(ROOT, "results/ref/exact/summary.json"), encoding="utf-8"))
S = json.load(open(os.path.join(ROOT, "results/sx", sys.argv[1] if len(sys.argv) > 1 else "v2_f32attn", "tf_exact.json"), encoding="utf-8"))
out = {}
def top1(top): return top[0][0]
rows = []
for pi in range(3):
    lp = [p for p in L["prompts"] if p["index"] == pi][0]["runs"][0]["probs"]
    ep = [p for p in E["prompts"] if p["index"] == pi][0]["positions"]
    sp = [p for p in S["prompts"] if p["index"] == pi][0]["positions"]
    n = min(len(lp), len(ep), len(sp))
    for i in range(n):
        teacher = ep[i]["teacher"]
        rows.append(dict(p=pi, i=i,
            l_top=top1(lp[i]["top"]), e_top=top1(ep[i]["top"]), s_top=top1(sp[i]["top"]),
            l_lp=lp[i]["logprob"], e_lp=ep[i]["teacher_logprob"], s_lp=sp[i]["teacher_logprob"]))
def rate(f): return sum(1 for r in rows if f(r)) / len(rows)
res = {
    "n_positions": len(rows),
    "top1_llama_eq_exact": rate(lambda r: r["l_top"] == r["e_top"]),
    "top1_sx_eq_exact": rate(lambda r: r["s_top"] == r["e_top"]),
    "top1_sx_eq_llama": rate(lambda r: r["s_top"] == r["l_top"]),
    "dlp_sx_vs_llama_mean": st.mean(abs(r["s_lp"] - r["l_lp"]) for r in rows),
    "dlp_sx_vs_llama_max": max(abs(r["s_lp"] - r["l_lp"]) for r in rows),
    "dlp_llama_vs_exact_mean": st.mean(abs(r["l_lp"] - r["e_lp"]) for r in rows),
    "dlp_sx_vs_exact_mean": st.mean(abs(r["s_lp"] - r["e_lp"]) for r in rows),
    "disagreements": [r for r in rows if r["s_top"] != r["l_top"] or r["s_top"] != r["e_top"] or r["l_top"] != r["e_top"]],
}
json.dump(res, open(os.path.join(ROOT, "results", "tf_pairwise.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for k, v in res.items():
    if k != "disagreements": print(k, round(v, 5) if isinstance(v, float) else v)
print("positions where any two of (llama.cpp, sx, exact) pick a different top-1:")
for r in res["disagreements"]:
    print(f"  p{r['p']} pos {r['i']:3d}: llama.cpp {r['l_top']:6d}  sx {r['s_top']:6d}  exact {r['e_top']:6d}")
