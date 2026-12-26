import sys, json, time, httpx
sys.path.insert(0, sys.argv[1]); sys.stdout.reconfigure(encoding="utf-8")
from prompts import bench_prompt
url = "http://127.0.0.1:8090"
pr = bench_prompt(0)
tok = httpx.post(url + "/tokenize", json={"content": pr, "add_special": False, "parse_special": True, "with_pieces": True}).json()["tokens"]
print("n_prompt_tokens", len(tok)); print([t["piece"] for t in tok[:12]], "...", [t["piece"] for t in tok[-8:]])
ids = [t["id"] for t in tok]
t0 = time.time(); first = None; n = 0; text = ""
with httpx.stream("POST", url + "/completion", json={"prompt": ids, "n_predict": 24, "temperature": -1, "cache_prompt": False, "stream": True, "n_probs": 3, "return_tokens": True}, timeout=600) as r:
    for line in r.iter_lines():
        if not line.startswith("data: "): continue
        d = json.loads(line[6:])
        if d.get("content") or d.get("tokens"):
            if first is None: first = time.time()
            n += len(d.get("tokens", [])); text += d.get("content", "")
        if d.get("stop"):
            print("timings", d.get("timings")); print("keys", list(d.keys()))
            if "completion_probabilities" in d: print("probs[0]", str(d["completion_probabilities"][:1])[:300])
print(f"TTFT(client) {first-t0:.2f}s  n={n}  text={text!r}")
