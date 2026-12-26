"""Trace-driven simulation of expert-cache policies (misses per decoded token) on sx routing traces.
trace file: int16 [n_tokens][48][8] (prefill tokens first). usage: cachesim.py trace.bin n_prompt [capacity_per_class]"""
import sys, heapq, math
import numpy as np

NL, NE, NK = 48, 128, 8
DOWN_Q6 = "666666446446446446446446446446446446446446666666"


def load(path):
    a = np.fromfile(path, dtype=np.int16)
    return a.reshape(-1, NL, NK)


def events(tr):
    """per (token, layer) list of global expert ids"""
    for t in range(tr.shape[0]):
        for l in range(NL):
            yield t, l, [l * NE + int(e) for e in tr[t, l]]


def sim_crf(tr, n_prompt, cap, H=64.0, cls_split=True):
    inv = 1.0 / H
    key = {}
    res = [set(), set()]
    heaps = [[], []]
    misses = 0
    for t, l, ids in events(tr):
        c = 0 if DOWN_Q6[l] == "6" else 1
        if not cls_split:
            c = 0
        cp = cap if cls_split else 2 * cap
        tl = t * inv
        for e in ids:
            k = key.get(e)
            k = tl if k is None else math.log2(2.0 ** (k - tl) + 1.0) + tl
            key[e] = k
            if e in res[c]:
                heapq.heappush(heaps[c], (k, e))
                continue
            if t >= n_prompt:
                misses += 1
            if len(res[c]) >= cp:
                while True:
                    kk, v = heapq.heappop(heaps[c])
                    if v in res[c] and key[v] == kk and v not in ids:
                        res[c].remove(v)
                        break
            res[c].add(e)
            heapq.heappush(heaps[c], (k, e))
    return misses / max(1, tr.shape[0] - n_prompt)


def sim_lru(tr, n_prompt, cap):
    from collections import OrderedDict
    res = [OrderedDict(), OrderedDict()]
    misses = 0
    for t, l, ids in events(tr):
        c = 0 if DOWN_Q6[l] == "6" else 1
        for e in ids:
            if e in res[c]:
                res[c].move_to_end(e)
                continue
            if t >= n_prompt:
                misses += 1
            if len(res[c]) >= cap:
                res[c].popitem(last=False)
            res[c][e] = 1
    return misses / max(1, tr.shape[0] - n_prompt)


def sim_belady(tr, n_prompt, cap):
    seq = [(t, l, e) for t, l, ids in events(tr) for e in ids]
    nxt = [0] * len(seq)
    last = {}
    for i in range(len(seq) - 1, -1, -1):
        e = seq[i][2]
        nxt[i] = last.get(e, 1 << 60)
        last[e] = i
    res = [dict(), dict()]
    heaps = [[], []]
    misses = 0
    for i, (t, l, e) in enumerate(seq):
        c = 0 if DOWN_Q6[l] == "6" else 1
        if e in res[c]:
            res[c][e] = nxt[i]
            heapq.heappush(heaps[c], (-nxt[i], e))
            continue
        if t >= n_prompt:
            misses += 1
        if len(res[c]) >= cap:
            while True:
                nn, v = heapq.heappop(heaps[c])
                if v in res[c] and res[c][v] == -nn:
                    del res[c][v]
                    break
        res[c][e] = nxt[i]
        heapq.heappush(heaps[c], (-nxt[i], e))
    return misses / max(1, tr.shape[0] - n_prompt)


def main():
    tr = load(sys.argv[1])
    n_prompt = int(sys.argv[2])
    caps = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1214]
    print(f"trace {tr.shape[0]} tokens ({n_prompt} prompt), selections/token {NL*NK}")
    # distinct experts touched
    print("distinct experts in prompt:", len({(l, int(e)) for l in range(NL) for e in tr[:n_prompt, l].ravel()}),
          " in decode:", len({(l, int(e)) for l in range(NL) for e in tr[n_prompt:, l].ravel()}))
    for cap in caps:
        r = {"LRU": sim_lru(tr, n_prompt, cap), "Belady": sim_belady(tr, n_prompt, cap)}
        for H in (8, 16, 32, 64, 128, 1e9):
            r[f"CRF{H:g}"] = sim_crf(tr, n_prompt, cap, H)
        print(f"cap/class {cap}: misses per decoded token: " + "  ".join(f"{k} {v:.1f}" for k, v in r.items()))


if __name__ == "__main__":
    main()
