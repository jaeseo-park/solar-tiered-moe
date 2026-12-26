"""Exact float64 reference (same math as ref_exact.py) for the long stress streams, teacher-forced on the stream tokens.

Differences from ref_exact.py, for sequences of thousands of tokens on an 8 GB GPU: attention per KV head and per block of
queries (no [heads, T, T] tensor), and only the top-10 logprobs + the logprob of the next stream token are kept per position.
The positions are exactly the ones the stress runs compare: the prefill's next token, then every decode step.
Only streams without rewinds (single prompt + answer).
usage (python with torch): ref_stream.py STREAM_NAME [--limit N] [--qblock 128]
writes results/stress/ref/<STREAM>.json  {"positions": [{"top": [[id, lp]...], "forced": id, "lp_forced": x}, ...]}
"""
import argparse, json, os, sys, threading, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from ref_exact import GGUF, MODEL, F64, dev, deq, deq_q4k  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stream")
    ap.add_argument("--limit", type=int, default=0, help="only the first N decode tokens")
    ap.add_argument("--qblock", type=int, default=128)
    args = ap.parse_args()
    st = json.load(open(os.path.join(ROOT, "results", "stress", "streams", args.stream + ".json"), encoding="utf-8"))
    ops = st["ops"]
    assert [o["op"] for o in ops] == ["prefill", "decode"], "single prompt + answer streams only"
    prm, ans = ops[0]["ids"], ops[1]["ids"]
    if args.limit:
        ans = ans[:args.limit]
    seq = prm + ans[:-1]  # the fed tokens; position len(prm)-1+i predicts ans[i]
    N = len(seq)
    want0 = len(prm) - 1
    out_path = os.path.join(ROOT, "results", "stress", "ref", args.stream + (f"_l{args.limit}" if args.limit else "") + ".json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    g = GGUF(MODEL)
    kv = g.kv
    NL, D = kv["glm4moe.block_count"], kv["glm4moe.embedding_length"]
    NH, NKV, HD = kv["glm4moe.attention.head_count"], kv["glm4moe.attention.head_count_kv"], kv["glm4moe.attention.key_length"]
    NE, NK = kv["glm4moe.expert_count"], kv["glm4moe.expert_used_count"]
    eps = float(np.float32(kv["glm4moe.attention.layer_norm_rms_epsilon"]))
    base = float(kv["glm4moe.rope.freq_base"])
    nrot = kv["glm4moe.rope.dimension_count"]
    NV = g.tensors["output.weight"][0][1]
    print(f"{args.stream}: {N} tokens ({len(prm)} prompt), {len(ans)} compared positions", flush=True)

    rb = D // 256 * 144
    h = torch.empty(N, D, dtype=F64, device=dev)
    for i, t in enumerate(seq):
        h[i] = deq_q4k(torch.from_numpy(g.read("token_embd.weight", t * rb, rb)).to(dev))
    pos = torch.arange(N, dtype=F64, device=dev)
    inv = base ** (-torch.arange(0, nrot // 2, dtype=F64, device=dev) * 2.0 / nrot)
    ang = pos[:, None] * inv[None, :]
    cos, sin = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]

    def rope(x):
        x1, x2 = x[..., :nrot // 2], x[..., nrot // 2:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)

    def rmsnorm(x, w):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w

    def dense(name):
        dims, ty, _ = g.tensors[name]
        raw = torch.from_numpy(g.read(name)).to(dev)
        return deq(raw, ty, int(np.prod(dims[1:])), dims[0])

    g2 = GGUF(MODEL)
    nxt = {}

    def prefetch(l):
        nxt[l] = {nm: (g2.tensors[f"blk.{l}.{nm}.weight"], g2.read(f"blk.{l}.{nm}.weight"))
                  for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")}

    th = threading.Thread(target=prefetch, args=(0,))
    th.start()
    G = NH // NKV
    QB = args.qblock
    t0 = time.time()
    for l in range(NL):
        p = f"blk.{l}."
        attn_norm = dense(p + "attn_norm.weight").view(-1)
        post_norm = dense(p + "post_attention_norm.weight").view(-1)
        x = rmsnorm(h, attn_norm)
        Wq = dense(p + "attn_q.weight")
        q = rope((x @ Wq.T).view(N, NH, HD))
        del Wq
        Wk, Wv = dense(p + "attn_k.weight"), dense(p + "attn_v.weight")
        k = rope((x @ Wk.T).view(N, NKV, HD))
        v = (x @ Wv.T).view(N, NKV, HD)
        del Wk, Wv, x
        att = torch.empty(N, NH, HD, dtype=F64, device=dev)
        scale = 1.0 / np.sqrt(HD)
        for kh in range(NKV):
            kk = k[:, kh, :]  # [N, HD]
            vv = v[:, kh, :]
            for a in range(0, N, QB):
                b = min(N, a + QB)
                qs = q[a:b, kh * G:(kh + 1) * G, :].permute(1, 0, 2)  # [G, Tq, HD]
                sc = (qs @ kk[:b].T) * scale  # [G, Tq, b] (keys 0..b-1)
                qi = torch.arange(a, b, device=dev)[:, None]
                ki = torch.arange(b, device=dev)[None, :]
                sc.masked_fill_((ki > qi)[None], float("-inf"))
                att[a:b, kh * G:(kh + 1) * G, :] = (torch.softmax(sc, -1) @ vv[:b]).permute(1, 0, 2)
        del q, k, v
        Wo = dense(p + "attn_output.weight")
        h = h + att.reshape(N, NH * HD) @ Wo.T
        del Wo, att
        Wr = dense(p + "ffn_gate_inp.weight")
        bias = dense(p + "exp_probs_b.bias").view(-1)
        x2 = rmsnorm(h, post_norm)
        probs = torch.sigmoid(x2 @ Wr.T)
        sel = torch.topk(probs + bias, NK, dim=-1).indices
        w = probs.gather(1, sel)
        w = w / w.sum(-1, keepdim=True).clamp_min(6.103515625e-5)
        th.join()
        raw = nxt.pop(l)
        if l + 1 < NL:
            th = threading.Thread(target=prefetch, args=(l + 1,))
            th.start()
        rawg = {nm: (info, torch.from_numpy(buf).to(dev)) for nm, (info, buf) in raw.items()}
        del raw
        moe = torch.zeros(N, D, dtype=F64, device=dev)
        for e in torch.unique(sel).tolist():
            rows, ks_ = (sel == e).nonzero(as_tuple=True)
            mats = []
            for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
                (dims, ty, _), buf = rawg[nm]
                per = buf.numel() // NE
                mats.append(deq(buf[e * per:(e + 1) * per], ty, dims[1], dims[0]))
            Gm, Um, Dm = mats
            xe = x2[rows]
            act = torch.nn.functional.silu(xe @ Gm.T) * (xe @ Um.T)
            moe.index_add_(0, rows, (act @ Dm.T) * w[rows, ks_][:, None])
            del mats, Gm, Um, Dm, xe, act
        del rawg
        Sg, Su, Sd = dense(p + "ffn_gate_shexp.weight"), dense(p + "ffn_up_shexp.weight"), dense(p + "ffn_down_shexp.weight")
        sh = (torch.nn.functional.silu(x2 @ Sg.T) * (x2 @ Su.T)) @ Sd.T
        h = h + moe + sh
        del moe, sh, x2, Sg, Su, Sd
        torch.cuda.synchronize()
        print(f"layer {l:2d} done {time.time() - t0:7.1f}s |h| {h.norm(dim=-1).mean().item():.2f}", flush=True)

    out_norm = dense("output_norm.weight").view(-1)
    idx = list(range(want0, N))
    hn = rmsnorm(h[idx], out_norm)
    del h
    o_dims, o_ty, _ = g.tensors["output.weight"]
    orb = D // 256 * (210 if o_ty == 14 else 144)
    PB = 512  # positions per head block: logits [PB, NV] float64 = 0.8 GB
    res = []
    CH = 16384  # head rows dequantized per step (the float64 head would be 6.4 GB): re-read per block of positions
    for a in range(0, len(idx), PB):
        b = min(len(idx), a + PB)
        logits = torch.empty(b - a, NV, dtype=F64, device=dev)
        for r0 in range(0, NV, CH):
            r1 = min(NV, r0 + CH)
            raw = torch.from_numpy(g.read("output.weight", r0 * orb, (r1 - r0) * orb)).to(dev)
            logits[:, r0:r1] = hn[a:b] @ deq(raw, o_ty, r1 - r0, D).T
        lp = torch.log_softmax(logits, -1)
        top = torch.topk(lp, 10, dim=-1)
        tgt = torch.tensor(ans[a:b], device=dev)
        lpf = lp.gather(1, tgt[:, None])[:, 0]
        for j in range(b - a):
            res.append({"top": [[int(i_), float(v_)] for i_, v_ in zip(top.indices[j].tolist(), top.values[j].tolist())],
                        "forced": int(ans[a + j]), "lp_forced": float(lpf[j])})
        del logits, lp
    print(f"head done {time.time() - t0:.1f}s, {len(res)} positions", flush=True)
    json.dump({"stream": args.stream, "n_tokens": N, "positions": res}, open(out_path, "w", encoding="utf-8"))
    print("saved", out_path)


if __name__ == "__main__":
    main()
