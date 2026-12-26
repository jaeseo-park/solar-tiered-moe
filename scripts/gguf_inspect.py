"""Minimal GGUF header reader: metadata + tensor table (works on partial files: only the header is read).
usage: python gguf_inspect.py <file.gguf> [--json out.json]
"""
import sys, struct, json, collections
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K",
              12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
              20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
              29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
# (block elements, block bytes)
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
         "Q8_0": (32, 34), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
         "IQ4_XS": (256, 136), "IQ4_NL": (32, 18), "I32": (1, 4)}


def read_gguf(path):
    f = open(path, "rb")
    def rd(fmt):
        n = struct.calcsize(fmt)
        return struct.unpack("<" + fmt, f.read(n))
    def rstr():
        (n,) = rd("Q")
        return f.read(n).decode("utf-8", errors="replace")
    def rval(t):
        if t == 0: return rd("B")[0]
        if t == 1: return rd("b")[0]
        if t == 2: return rd("H")[0]
        if t == 3: return rd("h")[0]
        if t == 4: return rd("I")[0]
        if t == 5: return rd("i")[0]
        if t == 6: return rd("f")[0]
        if t == 7: return bool(rd("B")[0])
        if t == 8: return rstr()
        if t == 9:
            (at,) = rd("I"); (n,) = rd("Q")
            return [rval(at) for _ in range(n)]
        if t == 10: return rd("Q")[0]
        if t == 11: return rd("q")[0]
        if t == 12: return rd("d")[0]
        raise ValueError(t)
    magic = f.read(4)
    assert magic == b"GGUF", magic
    (ver,) = rd("I"); (n_t,) = rd("Q"); (n_kv,) = rd("Q")
    kv = collections.OrderedDict()
    for _ in range(n_kv):
        k = rstr(); (t,) = rd("I"); kv[k] = rval(t)
    tensors = []
    for _ in range(n_t):
        name = rstr(); (nd,) = rd("I"); dims = list(rd("Q" * nd)); (tt,) = rd("I"); (off,) = rd("Q")
        tensors.append({"name": name, "dims": dims, "type": GGML_TYPES.get(tt, str(tt)), "type_id": tt, "offset": off})
    align = kv.get("general.alignment", 32)
    data_start = (f.tell() + align - 1) // align * align
    for t in tensors:
        ne = 1
        for d in t["dims"]: ne *= d
        be, bb = BLOCK[t["type"]]
        t["nbytes"] = ne // be * bb
        t["abs_offset"] = data_start + t["offset"]
    return ver, kv, tensors, data_start


if __name__ == "__main__":
    ver, kv, tensors, data_start = read_gguf(sys.argv[1])
    print(f"GGUF v{ver}, {len(tensors)} tensors, data_start={data_start}")
    for k, v in kv.items():
        if isinstance(v, list):
            print(f"  {k}: [list len={len(v)}] {v[:8]}")
        elif isinstance(v, str) and len(v) > 200:
            print(f"  {k}: [str len={len(v)}] {v[:200]!r}...")
        else:
            print(f"  {k}: {v!r}")
    # summarise tensor types per name pattern
    groups = collections.defaultdict(collections.Counter)
    gbytes = collections.Counter()
    for t in tensors:
        n = t["name"]
        key = n.split(".", 2)[-1] if n.startswith("blk.") else n
        groups[key][t["type"]] += 1
        gbytes[key] += t["nbytes"]
    print("\ntensor groups:")
    for k in sorted(groups, key=lambda k: -gbytes[k]):
        ex = next(t for t in tensors if (t["name"].split(".", 2)[-1] if t["name"].startswith("blk.") else t["name"]) == k)
        print(f"  {k:32s} {dict(groups[k])}  dims={ex['dims']}  total={gbytes[k]/2**30:.3f} GiB")
    tot = sum(t["nbytes"] for t in tensors)
    print(f"total tensor bytes {tot/2**30:.3f} GiB ({tot/1e9:.3f} GB); end offset {max(t['abs_offset']+t['nbytes'] for t in tensors):,}")
    # per-layer down types
    downs = [(int(t["name"].split(".")[1]), t["type"]) for t in tensors if t["name"].endswith("ffn_down_exps.weight")]
    print("ffn_down_exps types by layer:", "".join("6" if ty == "Q6_K" else ("4" if ty == "Q4_K" else "?") for _, ty in sorted(downs)))
    for nm in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_shexp", "ffn_gate_shexp", "ffn_up_shexp", "attn_v", "attn_q", "attn_k", "attn_output"]:
        ts = sorted((int(t["name"].split(".")[1]), t["type"]) for t in tensors if t["name"].startswith("blk.") and t["name"].split(".")[2] == nm)
        if ts:
            print(f"{nm:16s} types by layer:", "".join(ty.replace("Q", "").replace("_K", "") for _, ty in ts))
    if len(sys.argv) > 3 and sys.argv[2] == "--json":
        json.dump({"version": ver, "data_start": data_start, "kv": {k: v for k, v in kv.items() if not (isinstance(v, list) and len(v) > 64)},
                   "tensors": tensors}, open(sys.argv[3], "w"), indent=1)

