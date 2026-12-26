"""Prefill-path consistency: run one engine configuration (chosen by environment variables: SX_DLL, SX_BIGPF, SX_MMQ, ...)
on a prompt, save the prefill logits and the logits of a few forced decode steps after it (they read the KV cache the
prefill wrote), then compare configurations.
usage: pf_check.py run NAME IDS_FILE [--ctx 8704] [--extra 32]
       pf_check.py compare NAME_A NAME_B [NAME_C ...]   (all against the first)
writes results/stress/pfcheck/NAME.npz
"""
import argparse, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
OUT = os.path.join(ROOT, "results", "stress", "pfcheck")


def run(a):
    import sx
    ids = [int(t) for t in open(a.ids, encoding="utf-8").read().split()]
    prompt, extra = ids[: len(ids) - a.extra], ids[len(ids) - a.extra:]
    eng = sx.Engine(ctx=a.ctx, trace=1)
    t0 = time.perf_counter()
    eng.prefill(prompt)
    t_pf = time.perf_counter() - t0
    rows = [eng.logits.copy()]
    for t in extra[:-1]:
        eng.decode(t)
        rows.append(eng.logits.copy())
    st = eng.stats()
    tr = eng.trace()  # [decode steps, 48 layers, 8] selected experts
    eng.close()
    os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, a.name + ".npz"), logits=np.stack(rows), prompt_len=len(prompt), forced=np.array(extra), t_prefill=t_pf, trace=tr)
    print(f"[{a.name}] prefill {len(prompt)} tok {t_pf:.2f} s (big calls {st.get('pf_big_calls', 0)}), {len(rows) - 1} forced decode steps, "
          f"argmax after prefill {int(rows[0].argmax())}")


def lsm(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=-1, keepdims=True))


def compare(names):
    d = {n: np.load(os.path.join(OUT, n + ".npz")) for n in names}
    a = lsm(d[names[0]]["logits"])
    forced = d[names[0]]["forced"]
    for n in names[1:]:
        b = lsm(d[n]["logits"])
        k = min(len(a), len(b))
        top_a, top_b = a[:k].argmax(-1), b[:k].argmax(-1)
        pa = np.exp(a[:k])
        kl = (pa * (a[:k] - b[:k])).sum(-1)
        # log-prob of the next forced token (what a teacher-forced comparison measures) and of the top-10 of the reference
        nxt = np.array([forced[i] for i in range(k)])
        dlp = np.abs(a[np.arange(k), nxt] - b[np.arange(k), nxt])
        t10 = np.argsort(-a[:k], axis=-1)[:, :10]
        d10 = np.abs(np.take_along_axis(a[:k], t10, -1) - np.take_along_axis(b[:k], t10, -1)).max(-1)
        print(f"{names[0]} vs {n}: positions {k} | top-1 equal {int((top_a == top_b).sum())}/{k} | KL mean {kl.mean():.2e} max {kl.max():.2e} | "
              f"|dlogp| top-10 max {d10.max():.4f} mean {d10.mean():.4f} | |dlogp| forced-next mean {dlp.mean():.4f} max {dlp.max():.4f} | "
              f"prefill-only: top-1 {top_a[0]} vs {top_b[0]}, KL {kl[0]:.2e}")
        if "trace" in d[names[0]] and "trace" in d[n]:
            ta, tb = d[names[0]]["trace"], d[n]["trace"]
            m = min(len(ta), len(tb))
            if m:
                sa, sb = np.sort(ta[:m], -1), np.sort(tb[:m], -1)
                diff = (sa != sb).any(-1)  # [steps, layers]: the selected top-8 set differs
                first = [int(np.argmax(r)) if r.any() else -1 for r in diff]
                print(f"    routing: {m} decode steps x 48 layers, top-8 set differs in {int(diff.sum())} (token, layer) pairs "
                      f"({diff.mean() * 100:.2f}%), steps with any difference {int(diff.any(-1).sum())}/{m}, first differing layer per step {first[:8]}")


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare(sys.argv[2:])
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("name")
        ap.add_argument("ids")
        ap.add_argument("--ctx", type=int, default=8704)
        ap.add_argument("--extra", type=int, default=32)
        run(ap.parse_args())
