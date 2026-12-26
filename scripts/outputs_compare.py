"""Writes results/outputs_compare.md: the full greedy outputs (temp=0, 128 tokens) of llama.cpp (baseline t14) and sx
for the 3 prompts, cold and warm runs, the first divergence of every pair of runs, and what the exact float64
reference prefers at each divergence. usage: outputs_compare.py [sx_result_name]"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import sx
from prompts import PROMPTS

name = sys.argv[1] if len(sys.argv) > 1 else "sx_v2"
L = json.load(open(os.path.join(ROOT, "results/llamacpp/baseline_t14/results.json"), encoding="utf-8"))
S = json.load(open(os.path.join(ROOT, f"results/sx/{name}/results.json"), encoding="utf-8"))
E = json.load(open(os.path.join(ROOT, "results/ref/exact/summary.json"), encoding="utf-8"))
tok = sx.tokenizer()


def runs_of(R, pi):
    P = [p for p in R["prompts"] if p["index"] == pi][0]
    return {ru["run"]: ru["tokens"] for ru in P["runs"]}


def first_div(a, b):
    n = min(len(a), len(b))
    return next((i for i in range(n) if a[i] != b[i]), None)


def text_of(t):
    return sx.decode_ids([x for x in t if x != 23], skip_special=True).strip()


out = ["# 출력 원문 대조 (greedy, temp=0, 128 tokens)\n\n",
       "llama.cpp = 베이스라인 t14, sx = 자체 엔진 최종판. cold = 프로세스를 새로 띄운 첫 실행, warm = 같은 프로세스의 두 번째 실행.\n",
       "갈림 지점의 exact 값은 float64 기준 계산(`scripts/ref_exact.py`)이 llama.cpp cold 출력 문맥에서 준 logprob 이다 ",
       "(llama.cpp cold 와 같은 문맥에서 갈린 경우만 표시).\n"]
for pi in range(3):
    lr, sr = runs_of(L, pi), runs_of(S, pi)
    ep = [p for p in E["prompts"] if p["index"] == pi][0]["positions"]
    out.append(f"\n## p{pi} {PROMPTS[pi][0]}\n\n**프롬프트:** {PROMPTS[pi][1]}\n\n")
    out.append("| 비교 | 첫 갈림 (생성 토큰 위치) | 갈림 지점 토큰 | exact float64 logprob |\n|---|---|---|---|\n")
    pairs = [("llama.cpp cold", lr["cold"], "sx cold", sr["cold"]), ("llama.cpp cold", lr["cold"], "sx warm", sr["warm1"]),
             ("llama.cpp cold", lr["cold"], "llama.cpp warm", lr["warm1"]), ("sx cold", sr["cold"], "sx warm", sr["warm1"])]
    for na, a, nb, b in pairs:
        d = first_div(a, b)
        if d is None:
            out.append(f"| {na} vs {nb} | 없음 (128개 전부 동일) | | |\n")
            continue
        ex = ""
        if na == "llama.cpp cold":
            top = dict((t, lp) for t, lp in ep[d]["top"])
            ex = ", ".join(f"`{tok.decode([t])!r}` {top[t]:.3f}" if t in top else f"`{tok.decode([t])!r}` < top-10" for t in (a[d], b[d]))
        out.append(f"| {na} vs {nb} | {d} | `{tok.decode([a[d]])!r}` vs `{tok.decode([b[d]])!r}` | {ex} |\n")
    for label, t in (("llama.cpp cold", lr["cold"]), ("sx cold", sr["cold"]), ("llama.cpp warm", lr["warm1"]), ("sx warm", sr["warm1"])):
        if label.endswith("warm") and first_div(t, lr["cold"] if label.startswith("llama") else sr["cold"]) is None:
            out.append(f"\n### {label}\n\n(cold 와 128개 토큰 전부 동일)\n")
            continue
        out.append(f"\n### {label}\n\n````text\n{text_of(t)}\n````\n")
p = os.path.join(ROOT, "results", "outputs_compare.md")
open(p, "w", encoding="utf-8").write("".join(out))
print("".join(out))
print("saved", p)
