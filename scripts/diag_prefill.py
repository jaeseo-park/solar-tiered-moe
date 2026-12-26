"""Diagnose prefill accuracy: logits of the first generated token computed (A) by one batched prefill, (B) prefill of n-1 tokens
+ 1 decode step, (C) token-by-token decode only; compared with llama.cpp's top logprobs."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import sx

ROOT = os.path.dirname(HERE)
ref = json.load(open(os.path.join(ROOT, "results", "llamacpp", "baseline_t14", "results.json"), encoding="utf-8"))
pis = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else "1").split(",")]
cfg = {"ctx": 2048}
for kv in sys.argv[2:]:
    k, v = kv.split("=")
    cfg[k] = float(v) if "." in v else int(v)
eng = sx.Engine(**cfg)


def top(n=4):
    t, lp = eng.topk(n)
    return [(i, round(l, 3)) for i, l in t]


for pi in pis:
    P = [x for x in ref["prompts"] if x["index"] == pi][0]
    ids = P["prompt_ids"]
    print(f"p{pi} ({len(ids)} tokens) llama.cpp:", [(t, round(l, 3)) for t, l in P["runs"][0]["probs"][0]["top"][:4]])
    eng.reset(); eng.prefill(ids, True); print("  A  batched prefill      :", top())
    eng.reset(); eng.prefill(ids, True); print("  A' batched prefill again:", top())
    eng.reset(); eng.prefill(ids[:-1], True); eng.decode(ids[-1], True); print("  B  prefill n-1 + decode :", top())
    eng.reset(); eng.prefill(ids[:1], True)
    for t in ids[1:]:
        eng.decode(t, True)
    print("  C  decode only          :", top())
    for T in (8, 32):
        eng.reset()
        for c in range(0, len(ids), T):
            eng.prefill(ids[c:c + T], True)
        print(f"  D  prefill in chunks of {T:2d}:", top())
eng.close()
