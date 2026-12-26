"""Round-2 adversarial stress / consistency suite: both engines are driven through the SAME token stream.

A stream is a list of ops (results/stress/streams/<name>.json):
  {"op": "prefill", "ids": [...]}   process the tokens as one prompt batch (TTFT)
  {"op": "decode",  "ids": [...]}   force-feed the tokens one at a time (decode path), logits after each
  {"op": "rewind",  "pos": n}       drop the KV cache after position n (chat history re-rendering)
For every position we keep the top-10 logprobs, so the engines can be compared on identical contexts.
llama.cpp is driven through llama-server: each decode step is a /completion request whose prompt is the stream so
far (cache_prompt: only the new token is evaluated, a batch of 1 = the decode path), n_predict 1, n_probs 10.

usage:
  stress.py make                                  build the streams (generated with sx, sampling, fixed seeds)
  stress.py sx NAME STREAM [--cfg k=v]... [--limit N]
  stress.py llama NAME STREAM [--env K=V]... [--limit N] -- <llama-server args>
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
from prompts import chat_prompt
from benchlib import Monitor

SDIR = os.path.join(ROOT, "results", "stress")
STREAMS = os.path.join(SDIR, "streams")
WIN = 64  # decode window for time series (tokens)


def save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    os.replace(tmp, path)


def load_stream(name):
    with open(os.path.join(STREAMS, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


def limit_ops(ops, limit):
    """keep the ops up to `limit` processed tokens (prefill + decode)"""
    if not limit:
        return ops
    out, n = [], 0
    for op in ops:
        if op["op"] == "rewind":
            out.append(op)
            continue
        k = min(len(op["ids"]), limit - n)
        if k <= 0:
            break
        out.append({"op": op["op"], "ids": op["ids"][:k]})
        n += k
    return out


# ------------------------------------------------------------------------------------------------ stream making
def sample(logits, temp, top_p, rng, ban=()):
    x = logits.astype(np.float64)
    for b in ban:
        x[b] = -np.inf
    if temp <= 0:
        return int(np.argmax(x))
    k = 256
    idx = np.argpartition(-x, k)[:k]
    z = x[idx] / temp
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    o = np.argsort(-p)
    cp = np.cumsum(p[o])
    keep = o[: int(np.searchsorted(cp, top_p) + 1)]
    q = p[keep] / p[keep].sum()
    return int(idx[keep[rng.choice(len(keep), p=q)]])


def gen_answer(eng, first_tok_logits_ready, n_max, n_min, rng, temp=0.8, top_p=0.95):
    """sample an answer after a prefill (eng.logits holds the next-token logits). EOS banned before n_min."""
    import sx
    ban_eos = list(sx.EOS_IDS) + [21]
    out = []
    tok = sample(eng.logits, temp, top_p, rng, ban_eos if n_min > 0 else ())
    while True:
        out.append(tok)
        if len(out) >= n_max or (len(out) >= n_min and tok in sx.EOS_IDS + (21,)):
            break
        eng.decode(tok, want_logits=True)
        tok = sample(eng.logits, temp, top_p, rng, ban_eos if len(out) < n_min else ())
    return out


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


T2_TURNS = [
    "근로기준법상 연장근로·야간근로·휴일근로 가산수당을 계산하는 방법을 구체적인 급여 사례 두 가지로 설명해 줘.",
    "Write a production-quality Python asyncio web crawler with per-domain rate limiting, retries with exponential backoff, and type hints.",
    "Explain the molecular mechanism of CRISPR-Cas9 genome editing and the main strategies to reduce off-target effects, for graduate students.",
    "日本の少子高齢化が地方経済と地方自治体の財政に与える影響について、具体的な事例を挙げて詳しく説明してください。",
    "리만 가설을 LaTeX 수식과 함께 엄밀하게 설명하고, 소수 정리와의 관계와 증명 개요를 단계별로 써 줘.",
    "전자상거래 주문·재고·리뷰 시스템의 PostgreSQL 스키마를 설계하고, 복잡한 분석 SQL 쿼리 4개와 그 결과 예시를 JSON 으로 보여 줘.",
    "请用中文详细介绍中国古代四大发明的历史背景、技术原理以及它们对世界文明的影响。",
    None,  # high-entropy turn (random base64), filled in make()
    "이제 처음 주제로 돌아가자. 연장근로 수당 계산에서 회사와 근로자가 자주 하는 실수 다섯 가지와 올바른 처리 방법을 정리해 줘.",
]


def make_streams(which=None):
    """streams are sampled with sx (temp 0.8, top-p 0.95, fixed seed); both engines then replay the same tokens"""
    import sx
    os.makedirs(STREAMS, exist_ok=True)
    rng = np.random.default_rng(20261224)
    eng = sx.Engine(ctx=8704, verbose=0)
    want = lambda n: which is None or n in which
    t1_path = os.path.join(STREAMS, "T1_ko_long.json")

    # T1: long single-domain Korean answer (2048 tokens, EOS banned)
    if want("T1"):
        eng.reset()
        p1 = sx.encode(chat_prompt([("user", "조선 후기부터 21세기까지 한국 사회·경제·문화의 변화를 시대순으로 다루는 아주 긴 에세이를 써 줘. "
                                              "각 시대마다 핵심 사건, 사회 구조의 변화, 사람들의 일상생활을 구체적으로 쓰고, 마지막에 앞으로의 과제를 제시해 줘.")]))
        eng.prefill(p1, want_logits=True)
        a1 = gen_answer(eng, True, 2048, 2048, rng)
        save({"name": "T1_ko_long", "ctx": 4096,
              "desc": "한국어 장문 단일 도메인: 짧은 프롬프트 + 2048 토큰 강제 decode (sx 샘플링 temp 0.8, EOS 금지)",
              "ops": [{"op": "prefill", "ids": p1}, {"op": "decode", "ids": a1}]}, t1_path)
        print("T1", len(p1), len(a1), flush=True)

    # T2: multi-turn chat with a domain switch every turn (chat.py semantics: history re-rendered, common-prefix reuse)
    if want("T2"):
        eng.reset()
        b64 = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"), 240))
        turns = [t if t is not None else f"다음 무작위 문자열을 한 글자도 틀리지 말고 그대로 두 번 반복해서 써 줘: {b64}" for t in T2_TURNS]
        msgs, kv, ops = [], [], []
        for u in turns:
            ids = sx.encode(chat_prompt(msgs + [("user", u)]))
            p = min(common_prefix(kv, ids), len(ids) - 1)
            if p < len(kv):
                ops.append({"op": "rewind", "pos": p})
                eng.set_pos(p)
            ops.append({"op": "prefill", "ids": ids[p:]})
            eng.prefill(ids[p:], want_logits=True)
            ans = gen_answer(eng, True, 256, 160, rng)
            ops.append({"op": "decode", "ids": ans})
            kv = ids + ans[:-1]  # the last sampled token is not in the KV cache
            msgs = msgs + [("user", u), ("assistant", sx.decode_ids(ans, skip_special=True).strip())]
            print("T2 turn", len(ops), "prefill", len(ids) - p, "answer", len(ans), "pos", len(kv), flush=True)
        save({"name": "T2_multiturn_switch", "ctx": 4096,
              "desc": "다중 턴 대화 9턴: 턴마다 도메인 급변(한국어 법률→Python→영어 과학→일본어→수학 LaTeX→SQL/JSON→중국어→무작위 base64→한국어 법률 복귀). "
                      "이전 답변 재렌더링으로 매 턴 prefill 발생 (chat.py 와 같은 방식)",
              "ops": ops}, os.path.join(STREAMS, "T2_multiturn_switch.json"))

    # T3: uniformly random non-special tokens forced through decode (worst case for routing locality)
    if want("T3"):
        pool = np.arange(4096, sx.NV)  # ids 0..4095 are the added (special / control) tokens
        rnd = [int(x) for x in rng.choice(pool, 512, replace=False)]
        p3 = sx.encode(chat_prompt([("user", "다음 토큰열을 끝까지 그대로 이어서 써 줘.")]))
        save({"name": "T3_random_tokens", "ctx": 4096,
              "desc": "무작위 비특수 토큰 512개 강제 decode: 라우팅 지역성이 없는 최악 조건",
              "ops": [{"op": "prefill", "ids": p3}, {"op": "decode", "ids": rnd}]}, os.path.join(STREAMS, "T3_random_tokens.json"))

    # T4: long document prompt (~8K tokens: Korean prose + English docs + C++/Python code), then 256 sampled tokens
    if want("T4"):
        with open(t1_path, encoding="utf-8") as f:
            a1 = json.load(f)["ops"][1]["ids"]
        docs = [sx.decode_ids(a1, skip_special=True)]
        for rel in ("tools/llama.cpp-src/docs/moe-cache.md", "engine/dio.cpp", "tools/llama.cpp-src/docs/speculative.md",
                    "scripts/cachesim.py", "tools/llama.cpp-src/docs/build.md", "engine/cpu_ops.h"):
            with open(os.path.join(ROOT, rel), encoding="utf-8", errors="replace") as f:
                docs.append(f"### 파일: {rel}\n" + f.read())
        body = ""
        for d in docs:
            cand = body + "\n\n" + d
            if len(sx.encode(cand)) > 8000:
                room = 8000 - len(sx.encode(body))
                body = body + sx.decode_ids(sx.encode("\n\n" + d)[:max(0, room)])
                break
            body = cand
        q = "아래 문서 묶음을 모두 읽고, 각 문서의 핵심 내용과 문서들 사이의 관계를 한국어로 자세히 요약해 줘.\n\n" + body
        p4 = sx.encode(chat_prompt([("user", q)]))
        eng.reset()
        t0 = time.perf_counter()
        eng.prefill(p4, want_logits=True)
        print(f"T4 prompt {len(p4)} tokens, prefill {time.perf_counter() - t0:.1f} s", flush=True)
        a4 = gen_answer(eng, True, 256, 256, rng)
        save({"name": "T4_long_prompt", "ctx": 8704,
              "desc": f"긴 문서 프롬프트 {len(p4)} 토큰(한국어 산문+영어 문서+C++/Python 코드) 1회 prefill 후 256 토큰 decode",
              "ops": [{"op": "prefill", "ids": p4}, {"op": "decode", "ids": a4}]}, os.path.join(STREAMS, "T4_long_prompt.json"))

    # T5: thinking mode (reasoning_effort high: no empty think block), hard multi-step problem
    if want("T5"):
        eng.reset()
        p5 = sx.encode(chat_prompt([("user", "정수 n에 대해 f(n) = n^2 + n + 41 이 소수가 아닌 가장 작은 양의 정수 n을 구하고, "
                                              "그 이유를 증명해 줘. 그다음, 같은 성질을 갖는 이차식 n^2 + n + p (p는 소수)에서 n = 0..p-2 가 모두 소수를 주는 "
                                              "p를 모두 찾고, 이 현상이 이차 수체의 류수(class number)와 어떤 관계가 있는지 단계별로 설명해 줘.")],
                                   reasoning_effort="high"))
        eng.prefill(p5, want_logits=True)
        a5 = gen_answer(eng, True, 1536, 1024, rng)
        save({"name": "T5_thinking", "ctx": 4096,
              "desc": "사고(thinking) 모드: reasoning_effort=high, 수학 추론 1536 토큰 (1차 때 v1이 7.7 tok/s 로 무너진 영역)",
              "ops": [{"op": "prefill", "ids": p5}, {"op": "decode", "ids": a5}]}, os.path.join(STREAMS, "T5_thinking.json"))
        print("T5", len(p5), len(a5), flush=True)

    # T6: long code generation (the weakest domain of round 1: lowest VRAM hit rate)
    if want("T6"):
        eng.reset()
        p6 = sx.encode(chat_prompt([("user", "C++17로 스레드 안전한 샤딩(sharded) LRU 캐시 라이브러리를 단일 헤더로 작성해 줘. "
                                              "TTL 만료, 용량 기반 eviction, 통계(hit/miss) 수집, 커스텀 해시 지원을 넣고, "
                                              "GoogleTest 단위 테스트 10개와 멀티스레드 벤치마크 main()까지 전부 코드로 보여 줘.")]))
        eng.prefill(p6, want_logits=True)
        a6 = gen_answer(eng, True, 1536, 1024, rng)
        save({"name": "T6_code_long", "ctx": 4096,
              "desc": "긴 C++ 코드 생성 1536 토큰 (1차에서 VRAM 적중률이 가장 낮았던 코드 도메인의 장문 버전)",
              "ops": [{"op": "prefill", "ids": p6}, {"op": "decode", "ids": a6}]}, os.path.join(STREAMS, "T6_code_long.json"))
        print("T6", len(p6), len(a6), flush=True)
    eng.close()


# ------------------------------------------------------------------------------------------------ runners
class TopK:
    """top-10 logprobs of copied logits on a worker thread, so the decode loop has no gap between tokens"""

    def __init__(self):
        import queue, threading
        self.q = queue.Queue(maxsize=512)
        self.out = {}
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def put(self, key, logits, forced):
        self.q.put((key, logits.copy(), forced))

    def _run(self):
        while True:
            it = self.q.get()
            if it is None:
                break
            key, x, forced = it
            m = float(x.max())
            lse = m + float(np.log(np.exp(x - m).sum(dtype=np.float64)))
            idx = np.argpartition(-x, 10)[:10]
            idx = idx[np.argsort(-x[idx])]
            self.out[key] = {"top": [[int(i), float(x[i]) - lse] for i in idx], "forced": forced,
                             "lp_forced": (float(x[forced]) - lse) if forced is not None else None}

    def close(self):
        self.q.put(None)
        self.th.join()


def sdelta(s, s0):
    return {k: (s[k] - s0[k]) if isinstance(s[k], (int, float)) else ([a - b for a, b in zip(s[k], s0[k])] if isinstance(s[k], list) else s[k])
            for k in s}


def run_sx(name, stream, cfg, limit):
    import sx
    sys.setswitchinterval(0.0005)
    st = load_stream(stream)
    ops = limit_ops(st["ops"], limit)
    cfgd = {"ctx": st.get("ctx", 4096), "verbose": 0, "trace": 1}
    for kv in cfg:
        k, v = kv.split("=", 1)
        cfgd[k] = float(v) if "." in v else int(v)
    mon = Monitor(pid=os.getpid())
    t_load = time.perf_counter()
    eng = sx.Engine(**cfgd)
    t_load = time.perf_counter() - t_load
    st0 = eng.stats()
    res = {"engine": "sx", "name": name, "stream": stream, "cfg": cfgd, "load_s": t_load, "ops": [], "dll": sx.DLL,
           "env": {k: v for k, v in os.environ.items() if k.startswith("SX_")},
           "cache": {k: st0[k] for k in ("ram_cache_gib", "vram_cache_gib", "ram_slots", "vram_slots")}}
    print(f"[{name}] loaded in {t_load:.1f} s: RAM cache {st0['ram_cache_gib']:.2f} GiB ({st0['ram_slots']} slots), "
          f"VRAM cache {st0['vram_cache_gib']:.2f} GiB ({st0['vram_slots']} slots)", flush=True)
    tk = TopK()
    for oi, op in enumerate(ops):
        if op["op"] == "rewind":
            eng.set_pos(op["pos"])
            res["ops"].append({"op": "rewind", "pos": op["pos"]})
            continue
        nxt = ops[oi + 1]["ids"][0] if oi + 1 < len(ops) and ops[oi + 1]["op"] == "decode" else None
        if op["op"] == "prefill":
            s0 = eng.stats(); d0 = mon.disk_now(); t0 = time.perf_counter()
            eng.prefill(op["ids"], want_logits=True)
            t1 = time.perf_counter(); d1 = mon.disk_now()
            tk.put(("p", oi), eng.logits, nxt)
            rec = {"op": "prefill", "n": len(op["ids"]), "pos_end": eng.pos, "time_s": t1 - t0, "nvme_gb": (d1 - d0) / 1e9,
                   "t_epoch_end": time.time(), "stats": sdelta(eng.stats(), s0)}
            rec.update(mon.window(t0, t1))
            res["ops"].append(rec)
            print(f"[{name}] prefill {len(op['ids'])} tok -> pos {eng.pos}: {t1 - t0:.2f} s, NVMe {(d1 - d0) / 1e9:.1f} GB", flush=True)
            continue
        ids = op["ids"]
        times, wins = [], []
        w_t0 = time.perf_counter(); w_d0 = mon.disk_now(); w_s0 = eng.stats(); w_i0 = 0
        for i in range(len(ids) - 1):
            t0 = time.perf_counter()
            eng.decode(ids[i], want_logits=True)
            times.append(time.perf_counter() - t0)
            tk.put(("d", oi, i), eng.logits, ids[i + 1])
            if len(times) - w_i0 == WIN or i == len(ids) - 2:
                now = time.perf_counter(); d = mon.disk_now(); s = eng.stats()
                n = len(times) - w_i0
                wins.append({"n": n, "pos_end": eng.pos, "wall_s": now - w_t0, "dec_s": float(sum(times[w_i0:])), "nvme_gb": (d - w_d0) / 1e9,
                             "t_epoch_end": time.time(), "stats": sdelta(s, w_s0), **mon.window(w_t0, now)})
                w_t0, w_d0, w_s0, w_i0 = now, d, s, len(times)
                if len(wins) % 4 == 0 or i == len(ids) - 2:
                    w = wins[-1]
                    print(f"[{name}]   {len(times)}/{len(ids) - 1} pos {eng.pos}: {n / w['dec_s']:.2f} tok/s, "
                          f"NVMe {w['nvme_gb'] / n:.3f} GB/tok", flush=True)
        rec = {"op": "decode", "n": len(ids), "pos_end": eng.pos, "times": times, "windows": wins,
               "tok_s": len(times) / sum(times) if times else None}
        res["ops"].append(rec)
        print(f"[{name}] decode {len(ids)} tok -> pos {eng.pos}: {rec['tok_s']:.2f} tok/s", flush=True)
    tk.close()
    for oi, rec in enumerate(res["ops"]):
        if rec["op"] == "prefill":
            rec["next"] = tk.out.get(("p", oi))
        elif rec["op"] == "decode":
            rec["positions"] = [tk.out[("d", oi, i)] for i in range(rec["n"] - 1)]
    res["final_stats"] = eng.stats()
    tr = eng.trace()
    os.makedirs(os.path.join(SDIR, "runs"), exist_ok=True)
    np.save(os.path.join(SDIR, "runs", f"{name}_trace.npy"), tr)
    res["peak"] = mon.window(0, time.perf_counter())
    mon.stop()
    eng.close()
    save(res, os.path.join(SDIR, "runs", f"{name}.json"))
    print(f"[{name}] saved, trace {tr.shape}, peak {res['peak']}", flush=True)


def replay_ctx(ops):
    """the context a stream has built after `ops` (decode feeds all but its last id, as in the runs)"""
    ctx = []
    for op in ops:
        if op["op"] == "rewind":
            ctx = ctx[:op["pos"]]
        elif op["op"] == "prefill":
            ctx = ctx + op["ids"]
        else:
            ctx = ctx + op["ids"][:-1]
    return ctx


def run_llama(name, stream, env_kv, server_args, limit, op_range=None, pfseg=None):
    import httpx
    import bench_llamacpp as B
    st = load_stream(stream)
    ops = limit_ops(st["ops"], limit)
    a0, a1 = op_range or (0, len(ops))
    setup_ctx = replay_ctx(ops[:a0])
    ops = ops[a0:a1]
    slot_dir = os.path.join(SDIR, "runs", "slots")
    if pfseg:  # split the first prefill: KV of ids[:A] comes from a slot file saved by the previous segment, ids[A:B] is timed here
        p0, p1 = pfseg
        ids0 = ops[0]["ids"]
        p1 = min(p1, len(ids0))
        ops = [{"op": "prefill", "ids": ids0[p0:p1]}] + (ops[1:] if p1 == len(ids0) else [])
        os.makedirs(slot_dir, exist_ok=True)
        server_args = list(server_args) + ["--slot-save-path", slot_dir + os.sep]
    env = dict(kv.split("=", 1) for kv in env_kv)
    mon = Monitor()
    log = os.path.join(SDIR, "runs", f"{name}_server.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    p, t_load = B.start_server(server_args, env, log)
    mon.set_pid(p.pid)
    cl = httpx.Client(timeout=7200)

    def req(ids):
        body = {"prompt": ids, "n_predict": 1, "temperature": -1, "cache_prompt": True, "stream": False, "n_probs": 10,
                "return_tokens": True}
        r = cl.post(B.URL + "/completion", json=body).json()
        cp = (r.get("completion_probabilities") or [{}])[0]
        top = [[x["id"], x["logprob"]] for x in cp.get("top_logprobs", [])]
        return top, r.get("timings", {})

    res = {"engine": "llama.cpp", "name": name, "stream": stream, "server_args": server_args, "env": env, "load_s": t_load, "ops": [],
           "op_range": [a0, a1]}
    ctx = []
    try:
        if pfseg and pfseg[0] > 0:
            t0 = time.perf_counter()
            r = cl.post(B.URL + "/slots/0?action=restore", json={"filename": f"{stream}_pf{pfseg[0]}.bin"}).json()
            res["setup"] = {"n": pfseg[0], "restore_s": time.perf_counter() - t0, "reply": r}
            ctx = list(ids0[:pfseg[0]])
            print(f"[{name}] restored KV of {pfseg[0]} tok in {res['setup']['restore_s']:.2f} s: {str(r)[:160]}", flush=True)
        if setup_ctx:  # segmented run: build the context of the ops before the range in one untimed (but recorded) request
            d0 = mon.disk_now(); t0 = time.perf_counter()
            top, tm = req(setup_ctx)
            res["setup"] = {"n": len(setup_ctx), "time_s": time.perf_counter() - t0, "nvme_gb": (mon.disk_now() - d0) / 1e9, "server": tm}
            ctx = list(setup_ctx)
            print(f"[{name}] setup prefill {len(setup_ctx)} tok (ops < {a0}): {res['setup']['time_s']:.2f} s", flush=True)
        for oi, op in enumerate(ops):
            if op["op"] == "rewind":
                ctx = ctx[:op["pos"]]
                res["ops"].append({"op": "rewind", "pos": op["pos"]})
                continue
            nxt = ops[oi + 1]["ids"][0] if oi + 1 < len(ops) and ops[oi + 1]["op"] == "decode" else None
            if op["op"] == "prefill":
                ctx = ctx + op["ids"]
                d0 = mon.disk_now(); t0 = time.perf_counter()
                top, tm = req(ctx)
                t1 = time.perf_counter(); d1 = mon.disk_now()
                lpf = dict((a, b) for a, b in top).get(nxt) if nxt is not None else None
                rec = {"op": "prefill", "n": len(op["ids"]), "pos_end": len(ctx), "time_s": t1 - t0, "nvme_gb": (d1 - d0) / 1e9,
                       "t_epoch_end": time.time(), "server": tm, "next": {"top": top, "forced": nxt, "lp_forced": lpf}}
                rec.update(mon.window(t0, t1))
                res["ops"].append(rec)
                print(f"[{name}] prefill {len(op['ids'])} tok -> pos {len(ctx)}: {t1 - t0:.2f} s (server prompt {tm.get('prompt_n')} tok "
                      f"{tm.get('prompt_ms', 0) / 1e3:.2f} s), NVMe {(d1 - d0) / 1e9:.1f} GB", flush=True)
                if pfseg and oi == 0:
                    rec["pfseg"] = list(pfseg)
                    if pfseg[1] < len(ids0):
                        t0 = time.perf_counter()
                        r = cl.post(B.URL + "/slots/0?action=save", json={"filename": f"{stream}_pf{pfseg[1]}.bin"}).json()
                        rec["slot_save"] = {"s": time.perf_counter() - t0, "reply": r}
                        print(f"[{name}] saved KV of {len(ctx)} tok in {rec['slot_save']['s']:.2f} s: {str(r)[:160]}", flush=True)
                continue
            ids = op["ids"]
            times, srv, tops, wins = [], [], [], []
            w_t0 = time.perf_counter(); w_d0 = mon.disk_now()
            for i, t in enumerate(ids[:-1]):
                ctx.append(t)  # ids[-1] is never fed (as in sx and the stream maker): the next op rewinds or ends
                t0 = time.perf_counter()
                top, tm = req(ctx)
                times.append(time.perf_counter() - t0)
                srv.append(tm.get("prompt_ms"))
                nx = ids[i + 1]
                lpf = dict((a, b) for a, b in top).get(nx)
                tops.append({"top": top, "forced": nx, "lp_forced": lpf})
                if len(times) % WIN == 0 or i == len(ids) - 2:
                    now = time.perf_counter(); d = mon.disk_now()
                    n = len(times) - sum(w["n"] for w in wins)
                    wins.append({"n": n, "pos_end": len(ctx), "wall_s": now - w_t0, "dec_s": float(sum(times[-n:])), "nvme_gb": (d - w_d0) / 1e9,
                                 "t_epoch_end": time.time(), **mon.window(w_t0, now)})
                    w_t0, w_d0 = now, d
                    print(f"[{name}]   {len(times)}/{len(ids) - 1}: {n / wins[-1]['dec_s']:.2f} tok/s, NVMe {wins[-1]['nvme_gb'] / n:.3f} GB/tok", flush=True)
            rec = {"op": "decode", "n": len(ids), "pos_end": len(ctx), "times": times, "server_prompt_ms": srv, "positions": tops,
                   "windows": wins, "tok_s": len(times) / sum(times) if times else None}
            res["ops"].append(rec)
            print(f"[{name}] decode {len(ids)} tok -> pos {len(ctx)}: {rec['tok_s']:.2f} tok/s", flush=True)
    finally:
        res["peak"] = mon.window(0, time.perf_counter())
        mon.stop()
        B.stop_server(p)
        save(res, os.path.join(SDIR, "runs", f"{name}.json"))
    print(f"[{name}] saved", flush=True)


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "merge":  # merge NAME PART... : segmented llama runs -> one run file
        name, parts = sys.argv[2], sys.argv[3:]
        rs = []
        for pn in parts:
            with open(os.path.join(SDIR, "runs", pn + ".json"), encoding="utf-8") as f:
                rs.append(json.load(f))
        out = dict(rs[0])
        out["name"] = name
        out["ops"] = [op for r in rs for op in r["ops"]]
        if any(op.get("pfseg") for op in out["ops"]):  # split prefill: the timed parts of the first prefill become one op again
            parts_pf = [op for op in out["ops"] if op.get("pfseg")]
            one = dict(parts_pf[-1])
            for k in ("n", "time_s", "nvme_gb"):
                one[k] = sum(op[k] for op in parts_pf)
            one["parts"] = [{k: op.get(k) for k in ("pfseg", "n", "time_s", "nvme_gb", "server")} for op in parts_pf]
            out["ops"] = [one] + [op for op in out["ops"] if not op.get("pfseg")]
        out["segments"] = [{"part": pn, "op_range": r.get("op_range"), "setup": r.get("setup"), "load_s": r.get("load_s"), "peak": r.get("peak")}
                           for pn, r in zip(parts, rs)]
        out["peak"] = {k: max((r.get("peak") or {}).get(k) or 0 for r in rs) for k in (rs[0].get("peak") or {})}
        save(out, os.path.join(SDIR, "runs", name + ".json"))
        print("merged", name, len(out["ops"]), "ops")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "make":
        make_streams(set(sys.argv[2:]) or None)
        return
    argv = sys.argv[1:]
    sa = []
    if "--" in argv:  # everything after the first "--" goes to llama-server unchanged
        k = argv.index("--")
        argv, sa = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("engine", choices=["sx", "llama"])
    ap.add_argument("name")
    ap.add_argument("stream")
    ap.add_argument("--cfg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pfseg", default="", help="A:B time only ids[A:B] of the first prefill (KV of ids[:A] restored from a slot file)")
    ap.add_argument("--ops", default="", help="A:B run only stream ops [A, B) (llama); the context before A is built by one setup request")
    a = ap.parse_args(argv)
    if a.engine == "sx":
        run_sx(a.name, a.stream, a.cfg, a.limit)
    else:
        rng = tuple(int(x) for x in a.ops.split(":")) if a.ops else None
        pfs = tuple(int(x) for x in a.pfseg.split(":")) if a.pfseg else None
        run_llama(a.name, a.stream, a.env, sa, a.limit, rng, pfs)


if __name__ == "__main__":
    from procjob import kill_children_on_exit
    kill_children_on_exit()
    main()
