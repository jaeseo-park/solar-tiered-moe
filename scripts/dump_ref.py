"""Write prompt ids / generated ids of a llama.cpp result for the engine driver."""
import json, sys, os
sys.stdout.reconfigure(encoding="utf-8")
res, pi, out_dir = sys.argv[1], int(sys.argv[2]), sys.argv[3]
r = json.load(open(res, encoding="utf-8"))
p = [x for x in r["prompts"] if x["index"] == pi][0]
os.makedirs(out_dir, exist_ok=True)
open(os.path.join(out_dir, f"p{pi}_prompt.txt"), "w").write(" ".join(map(str, p["prompt_ids"])))
run = p["runs"][0]
print("run keys:", list(run.keys()))
toks = run.get("tokens") or []
open(os.path.join(out_dir, f"p{pi}_ref_tokens.txt"), "w").write(" ".join(map(str, toks)))
print("prompt", len(p["prompt_ids"]), "generated", len(toks))
print("tokens:", toks[:40])
print(run.get("text", "")[:400])
