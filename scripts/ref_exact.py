"""Exact reference forward pass of Solar-Open-100B i1-Q4_K_M (float64, GPU, PyTorch).

The GGUF weights are dequantized exactly (Q4_K / Q6_K -> float64: the values are d*sc*q - dmin*m, exactly representable),
and every activation, RoPE, attention, sigmoid routing, expert FFN and the output head is computed in float64.
No activation quantization, no f16/q8 KV cache: this is the mathematically exact output of the quantized model, against
which both llama.cpp (q8 activations, q8_0 KV) and the sx engine (q8_1 activations, f16 KV) are measured.

Teacher-forced: each sequence = prompt + the reference generation; writes the log-probabilities at the generated positions.

usage (python with torch): ref_exact.py --seqs results/llamacpp/baseline_t14/results.json --run 0 --out results/ref/exact
"""
import argparse, json, os, struct, sys, threading, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODEL = os.path.join(ROOT, "models", "Solar-Open-100B.i1-Q4_K_M.gguf")
sys.stdout.reconfigure(encoding="utf-8")

F64 = torch.float64
dev = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = False


# ------------------------------------------------------------------ minimal GGUF v3 reader
class GGUF:
    TYPE_SIZE = {0: (1, 1), 1: (1, 1), 30: (1, 1), 12: (256, 144), 14: (256, 210), 8: (32, 34)}  # f32, f16, bf16, q4_K, q6_K, q8_0

    def __init__(self, path):
        self.f = open(path, "rb")
        d = self.f.read(1 << 24)  # header + metadata + tensor infos fit in 16 MiB
        self.kv, self.tensors = {}, {}
        p = 0

        def rd(fmt):
            nonlocal p
            v = struct.unpack_from("<" + fmt, d, p)
            p += struct.calcsize("<" + fmt)
            return v[0]

        def rstr():
            nonlocal p
            n = rd("Q")
            s = d[p:p + n].decode("utf-8", "replace")
            p += n
            return s

        SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

        def rval(t):
            if t in SC:
                return rd(SC[t])
            if t == 8:
                return rstr()
            if t == 9:
                at, n = rd("I"), rd("Q")
                return [rval(at) for _ in range(n)]
            raise ValueError(t)

        assert d[:4] == b"GGUF"
        p = 4
        ver, nt, nkv = rd("I"), rd("Q"), rd("Q")
        assert ver == 3
        for _ in range(nkv):
            k = rstr()
            self.kv[k] = rval(rd("I"))
        infos = []
        for _ in range(nt):
            name = rstr()
            nd = rd("I")
            dims = [rd("Q") for _ in range(nd)]
            ty, off = rd("I"), rd("Q")
            infos.append((name, dims, ty, off))
        al = self.kv.get("general.alignment", 32)
        base = (p + al - 1) // al * al
        for name, dims, ty, off in infos:
            self.tensors[name] = (dims, ty, base + off)

    def nbytes(self, name):
        dims, ty, _ = self.tensors[name]
        blk, bs = self.TYPE_SIZE[ty] if ty != 0 else (1, 4)
        if ty == 1 or ty == 30:
            bs = 2
        n = int(np.prod(dims))
        return n // blk * bs

    def read(self, name, start=0, size=None):
        dims, ty, off = self.tensors[name]
        if size is None:
            size = self.nbytes(name) - start
        buf = np.empty(size, dtype=np.uint8)
        self.f.seek(off + start)
        self.f.readinto(memoryview(buf))
        return buf


# ------------------------------------------------------------------ exact dequantization (GPU, float64)
def deq_q4k(raw):
    b = raw.view(-1, 144)
    nb = b.shape[0]
    d = b[:, 0:2].contiguous().view(torch.float16).to(F64)
    dm = b[:, 2:4].contiguous().view(torch.float16).to(F64)
    sc = b[:, 4:16].to(torch.int32)
    s_lo, m_lo = sc[:, 0:4] & 63, sc[:, 4:8] & 63
    s_hi = (sc[:, 8:12] & 15) | ((sc[:, 0:4] >> 6) << 4)
    m_hi = (sc[:, 8:12] >> 4) | ((sc[:, 4:8] >> 6) << 4)
    S = torch.cat([s_lo, s_hi], 1).to(F64)
    M = torch.cat([m_lo, m_hi], 1).to(F64)
    qs = b[:, 16:144].reshape(nb, 4, 32).to(torch.int32)
    q = torch.stack([qs & 15, qs >> 4], 2).reshape(nb, 8, 32).to(F64)
    return ((d * S)[:, :, None] * q - (dm * M)[:, :, None]).reshape(-1)


def deq_q6k(raw):
    b = raw.view(-1, 210)
    nb = b.shape[0]
    ql = b[:, 0:128].reshape(nb, 2, 64).to(torch.int32)
    qh = b[:, 128:192].reshape(nb, 2, 32).to(torch.int32)
    sc = b[:, 192:208].contiguous().view(torch.int8).reshape(nb, 2, 4, 2).to(F64)
    d = b[:, 208:210].contiguous().view(torch.float16).to(F64).reshape(nb, 1, 1, 1)
    qa, qb = ql[:, :, 0:32], ql[:, :, 32:64]
    q1 = (qa & 15) | ((qh & 3) << 4)
    q2 = (qb & 15) | (((qh >> 2) & 3) << 4)
    q3 = (qa >> 4) | (((qh >> 4) & 3) << 4)
    q4 = (qb >> 4) | (((qh >> 6) & 3) << 4)
    Q = (torch.stack([q1, q2, q3, q4], 2) - 32).to(F64)
    S = sc.repeat_interleave(16, dim=3)
    return (d * S * Q).reshape(-1)


def deq(raw, ty, rows, cols):
    if ty == 12:
        w = deq_q4k(raw)
    elif ty == 14:
        w = deq_q6k(raw)
    elif ty == 0:
        w = raw.view(torch.float32).to(F64)
    else:
        raise ValueError(ty)
    return w.view(rows, cols)


# ------------------------------------------------------------------ model
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seqs", required=True, help="llama.cpp results.json: prompt_ids + runs[run].tokens are the teacher sequences")
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--prompts", default="0,1,2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=48, help="debug: run only the first N layers")
    ap.add_argument("--dump", type=int, default=-1, help="debug: prompt index whose per-layer prompt hidden states are saved")
    ap.add_argument("--emulate", default="", help="comma list of numeric degradations to emulate (analysis): "
                    "q8a/q8o/q8f/q8d/q8h = q8_1 activations into QKV / O / expert gate-up / expert down / head, q8x = all five, "
                    "f16kv = f16 K/V cache")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    g = GGUF(MODEL)
    kv = g.kv
    NL, D = kv["glm4moe.block_count"], kv["glm4moe.embedding_length"]
    NH, NKV, HD = kv["glm4moe.attention.head_count"], kv["glm4moe.attention.head_count_kv"], kv["glm4moe.attention.key_length"]
    NE, NK, NFF = kv["glm4moe.expert_count"], kv["glm4moe.expert_used_count"], kv["glm4moe.expert_feed_forward_length"]
    eps = float(np.float32(kv["glm4moe.attention.layer_norm_rms_epsilon"]))
    base = float(kv["glm4moe.rope.freq_base"])
    nrot = kv["glm4moe.rope.dimension_count"]
    assert kv["glm4moe.expert_gating_func"] == 2 and kv["glm4moe.expert_weights_norm"] and kv["glm4moe.expert_weights_scale"] == 1.0
    assert kv.get("glm4moe.leading_dense_block_count", 0) == 0 and nrot == HD
    NV = g.tensors["output.weight"][0][1]
    print(f"layers {NL} d {D} heads {NH}/{NKV}x{HD} experts {NE} top{NK} ff {NFF} vocab {NV} eps {eps} rope {base}", flush=True)

    ref = json.load(open(args.seqs, encoding="utf-8"))
    pis = [int(x) for x in args.prompts.split(",")]
    seqs = []
    for pi in pis:
        P = [x for x in ref["prompts"] if x["index"] == pi][0]
        gen = P["runs"][args.run]["tokens"]
        seqs.append((pi, P["prompt_ids"], gen, P["prompt_ids"] + gen[:-1]))
    lens = [len(s[3]) for s in seqs]
    offs = np.cumsum([0] + lens)
    N = int(offs[-1])
    print("sequences:", [(pi, len(p), len(gn)) for pi, p, gn, _ in seqs], "total tokens", N, flush=True)

    # embeddings (Q4_K rows)
    te_dims, te_ty, _ = g.tensors["token_embd.weight"]
    rb = D // 256 * 144
    h = torch.empty(N, D, dtype=F64, device=dev)
    allids = [t for s in seqs for t in s[3]]
    for i, t in enumerate(allids):
        h[i] = deq_q4k(torch.from_numpy(g.read("token_embd.weight", t * rb, rb)).to(dev))

    pos = torch.cat([torch.arange(n, dtype=F64, device=dev) for n in lens])
    inv = base ** (-torch.arange(0, nrot // 2, dtype=F64, device=dev) * 2.0 / nrot)
    ang = pos[:, None] * inv[None, :]
    cos, sin = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]

    def rope(x):  # NEOX, [N, H, 128]
        x1, x2 = x[..., :nrot // 2], x[..., nrot // 2:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)

    def rmsnorm(x, w):
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps) * w

    EMU = set(filter(None, args.emulate.split(",")))
    if "q8x" in EMU:
        EMU |= {"q8a", "q8o", "q8f", "q8d", "q8h"}

    def q8(x, where):  # q8_1 quantize -> dequantize (blocks of 32, d = amax/127 stored as f16, round half away from zero)
        if where not in EMU:
            return x
        sh = x.shape
        b = x.reshape(-1, 32)
        amax = b.abs().amax(-1, keepdim=True)
        d = (amax.float() / 127.0).double()
        q = torch.where(amax > 0, torch.sign(b) * torch.floor(b.abs() / d.clamp_min(1e-300) + 0.5), torch.zeros_like(b))
        return (q * d.half().double()).reshape(sh)

    def f16(x):
        return x.half().double() if "f16kv" in EMU else x

    def tensor(name):
        dims, ty, _ = g.tensors[name]
        return torch.from_numpy(g.read(name)).to(dev), ty, dims

    def dense(name):
        raw, ty, dims = tensor(name)
        cols = dims[0]
        rows = int(np.prod(dims[1:]))
        return deq(raw, ty, rows, cols)

    # background prefetch of the next layer's expert tensors (host numpy), overlapping NVMe reads with GPU compute
    def load_layer_raw(l):
        out = {}
        for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            out[nm] = (g.tensors[f"blk.{l}.{nm}.weight"], g.read(f"blk.{l}.{nm}.weight"))
        return out

    g2 = GGUF(MODEL)  # second handle for the prefetch thread
    nxt = {}

    def prefetch(l):
        res = {}
        for nm in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            res[nm] = (g2.tensors[f"blk.{l}.{nm}.weight"], g2.read(f"blk.{l}.{nm}.weight"))
        nxt[l] = res

    dsel, dumps = None, {"mid": [], "out": [], "rl": []}
    if args.dump >= 0:
        si = [i for i, s_ in enumerate(seqs) if s_[0] == args.dump][0]
        dsel = slice(int(offs[si]), int(offs[si]) + len(seqs[si][1]))
    th = threading.Thread(target=prefetch, args=(0,))
    th.start()
    route_log = []
    t0 = time.time()
    for l in range(min(NL, args.layers)):
        p = f"blk.{l}."
        attn_norm = dense(p + "attn_norm.weight").view(-1)
        post_norm = dense(p + "post_attention_norm.weight").view(-1)
        Wq, Wk, Wv, Wo = dense(p + "attn_q.weight"), dense(p + "attn_k.weight"), dense(p + "attn_v.weight"), dense(p + "attn_output.weight")
        Wr = dense(p + "ffn_gate_inp.weight")
        bias = dense(p + "exp_probs_b.bias").view(-1)
        Sg, Su, Sd = dense(p + "ffn_gate_shexp.weight"), dense(p + "ffn_up_shexp.weight"), dense(p + "ffn_down_shexp.weight")
        # attention
        x = q8(rmsnorm(h, attn_norm), "q8a")
        q = rope((x @ Wq.T).view(N, NH, HD))
        k = f16(rope((x @ Wk.T).view(N, NKV, HD)))
        v = f16((x @ Wv.T).view(N, NKV, HD))
        att = torch.empty(N, NH, HD, dtype=F64, device=dev)
        G = NH // NKV
        for si in range(len(seqs)):
            a, b = int(offs[si]), int(offs[si + 1])
            T = b - a
            qs = q[a:b].permute(1, 0, 2)  # [NH, T, HD]
            ks = k[a:b].permute(1, 0, 2).repeat_interleave(G, 0)
            vs = v[a:b].permute(1, 0, 2).repeat_interleave(G, 0)
            sc = (qs @ ks.transpose(1, 2)) / np.sqrt(HD)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1)
            sc.masked_fill_(mask, float("-inf"))
            att[a:b] = (torch.softmax(sc, -1) @ vs).permute(1, 0, 2)
        h = h + q8(att.reshape(N, NH * HD), "q8o") @ Wo.T
        del Wq, Wk, Wv, Wo, q, k, v, att
        if dsel is not None:
            dumps["mid"].append(h[dsel].float().cpu().numpy())
        # MoE
        x2 = rmsnorm(h, post_norm)
        probs = torch.sigmoid(x2 @ Wr.T)
        x2q = q8(x2, "q8f")
        if dsel is not None:
            dumps["rl"].append((x2 @ Wr.T)[dsel].float().cpu().numpy())
        sel = torch.topk(probs + bias, NK, dim=-1).indices
        w = probs.gather(1, sel)
        w = w / w.sum(-1, keepdim=True).clamp_min(6.103515625e-5)
        route_log.append(sel.to(torch.int16).cpu().numpy())
        th.join()
        raw = nxt.pop(l)
        if l + 1 < min(NL, args.layers):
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
                cols, rws = dims[0], dims[1]
                per = buf.numel() // NE
                mats.append(deq(buf[e * per:(e + 1) * per], ty, rws, cols))
            Gm, Um, Dm = mats
            xe = x2q[rows]
            act = q8(torch.nn.functional.silu(xe @ Gm.T) * (xe @ Um.T), "q8d")
            moe.index_add_(0, rows, (act @ Dm.T) * w[rows, ks_][:, None])
        del rawg
        sh = q8(torch.nn.functional.silu(x2q @ Sg.T) * (x2q @ Su.T), "q8d") @ Sd.T
        h = h + moe + sh
        if dsel is not None:
            dumps["out"].append(h[dsel].float().cpu().numpy())
        torch.cuda.synchronize()
        print(f"layer {l:2d} done  {time.time() - t0:6.1f}s  |h| {h.norm(dim=-1).mean().item():.2f}", flush=True)

    if dsel is not None:
        for k_, v_ in dumps.items():
            np.save(os.path.join(args.out, f"dump_p{args.dump}_{k_}.npy"), np.stack(v_))
    # output head at the generated positions
    out_norm = dense("output_norm.weight").view(-1)
    want = []
    for si, (pi, prm, gen, s) in enumerate(seqs):
        want += list(range(int(offs[si]) + len(prm) - 1, int(offs[si + 1])))
    hn = rmsnorm(h[want], out_norm)
    hn = q8(hn, "q8h")
    logits = torch.empty(len(want), NV, dtype=F64, device=dev)
    o_dims, o_ty, _ = g.tensors["output.weight"]
    orb = D // 256 * (210 if o_ty == 14 else 144)
    CH = 8192
    for r0 in range(0, NV, CH):
        r1 = min(NV, r0 + CH)
        raw = torch.from_numpy(g.read("output.weight", r0 * orb, (r1 - r0) * orb)).to(dev)
        logits[:, r0:r1] = hn @ deq(raw, o_ty, r1 - r0, D).T
    lp = torch.log_softmax(logits, -1)
    print(f"head done {time.time() - t0:.1f}s", flush=True)
    k0 = 0
    summary = {"model": os.path.basename(MODEL), "teacher": args.seqs, "run": args.run, "prompts": []}
    routes = np.concatenate(route_log, axis=1) if route_log else None  # [N, NL*NK]
    for si, (pi, prm, gen, s) in enumerate(seqs):
        n = len(gen)
        L = lp[k0:k0 + n]
        k0 += n
        np.save(os.path.join(args.out, f"p{pi}_logprobs.npy"), L.float().cpu().numpy())
        np.save(os.path.join(args.out, f"p{pi}_routes.npy"), routes[int(offs[si]):int(offs[si + 1])].reshape(-1, len(route_log), NK))
        top = torch.topk(L, 10, dim=-1)
        positions = []
        for j in range(n):
            positions.append({"teacher": int(gen[j]), "teacher_logprob": float(L[j, gen[j]]),
                              "top": [[int(a), float(b)] for a, b in zip(top.indices[j].tolist(), top.values[j].tolist())]})
        summary["prompts"].append({"index": pi, "prompt_ids": prm, "teacher_tokens": gen, "positions": positions,
                                   "argmax_agree_with_teacher": float(np.mean([p_["top"][0][0] == p_["teacher"] for p_ in positions]))})
        print(f"p{pi}: exact argmax == teacher token at {summary['prompts'][-1]['argmax_agree_with_teacher'] * 100:.1f}% of {n} positions; "
              f"pos0 top3 {positions[0]['top'][:3]}", flush=True)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print("saved", args.out)


if __name__ == "__main__":
    main()
