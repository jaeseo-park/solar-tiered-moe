"""ctypes binding of the sx engine (engine/build/sx.dll) + tokenizer helpers."""
import ctypes as C
import os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DLL = os.environ.get("SX_DLL") or os.path.join(ROOT, "engine", "build", "sx.dll")  # SX_DLL: another build (e.g. engine/build_v2/sx.dll)
MODEL = os.path.join(ROOT, "models", "Solar-Open-100B.i1-Q4_K_M.gguf")
TOKENIZER = os.path.join(ROOT, "models", "tokenizer", "tokenizer.json")
NV = 196608
EOS_IDS = (2, 24, 25)  # <|endoftext|>, <|end|>, <|flush|>: generation_config eos_token_id


class SxConfig(C.Structure):
    _fields_ = [("ctx", C.c_int), ("ram_cache_gib", C.c_double), ("ram_reserve_gib", C.c_double),
                ("vram_cache_gib", C.c_double), ("vram_reserve_gib", C.c_double), ("n_threads", C.c_int),
                ("io_qd", C.c_int), ("io_chunk_kib", C.c_int), ("prefetch", C.c_int), ("half_life", C.c_int),
                ("promote_per_token", C.c_int), ("prefill_chunk", C.c_int), ("verbose", C.c_int), ("trace", C.c_int),
                ("keepalive", C.c_int), ("vram_half_life", C.c_int)]


class SxStats(C.Structure):
    _fields_ = [(n, C.c_int64) for n in ("tokens_decoded", "tokens_prefilled", "sel_vram", "sel_ram", "sel_inflight", "sel_miss",
                                         "bytes_demand", "bytes_prefetch", "prefetch_issued", "prefetch_used", "promotions")] + \
               [(n, C.c_double) for n in ("t_decode", "t_gpu_wait", "t_cpu", "t_io_wait", "t_prefill", "ram_cache_gib", "vram_cache_gib")] + \
               [("ram_slots", C.c_int), ("vram_slots", C.c_int), ("ram_resident", C.c_int64), ("vram_resident", C.c_int64),
                ("io_busy_s", C.c_double), ("io_bytes", C.c_int64)] + \
               [(n, C.c_double) for n in ("t_dec_setup", "t_dec_cpu", "t_dec_stall", "t_dec_head", "t_gpu_front", "t_dec_gpu_wait")] + \
               [(n, C.c_int64) for n in ("dec_layers_stalled", "dec_prefetch_issued", "dec_prefetch_used", "dec_bytes_demand",
                                         "dec_bytes_prefetch")] + \
               [(n, C.c_int64 * 8) for n in ("pred_tot", "pred_hit", "pred_nr_tot", "pred_nr_hit")] + \
               [(n, C.c_double) for n in ("t_pf_attn", "t_pf_moe", "t_pf_wait")] + [(n, C.c_int64) for n in ("pf_h2d_bytes", "pf_big_calls")] + \
               [(n, C.c_int64) for n in ("ram_shrinks", "ram_slots_released", "ram_slots_regrown", "ram_slots_active")] + \
               [(n, C.c_double) for n in ("t_pf_attn_gpu", "t_pf_moe_gpu", "t_pf_cp_free", "t_pf_cp_io", "t_pf_cp_copy")] + \
               [(n, C.c_int64) for n in ("vram_shrinks", "vram_slots_released", "vram_slots_regrown", "vram_slots_active", "vram_budget_mib",
                                         "vram_usage_mib")]

    def as_dict(self):
        d = {}
        for k, _ in self._fields_:
            v = getattr(self, k)
            d[k] = list(v) if isinstance(v, C.Array) else v
        return d


_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = C.CDLL(DLL)
        _lib.sx_default_config.argtypes = [C.POINTER(SxConfig)]
        _lib.sx_create.argtypes = [C.c_char_p, C.POINTER(SxConfig)]
        _lib.sx_create.restype = C.c_void_p
        _lib.sx_destroy.argtypes = [C.c_void_p]
        _lib.sx_reset.argtypes = [C.c_void_p]
        _lib.sx_pos.argtypes = [C.c_void_p]
        _lib.sx_pos.restype = C.c_int
        _lib.sx_set_pos.argtypes = [C.c_void_p, C.c_int]
        _lib.sx_set_pos.restype = C.c_int
        fp = C.POINTER(C.c_float)
        _lib.sx_prefill.argtypes = [C.c_void_p, C.POINTER(C.c_int), C.c_int, fp]
        _lib.sx_prefill.restype = C.c_int
        _lib.sx_decode.argtypes = [C.c_void_p, C.c_int, fp]
        _lib.sx_decode.restype = C.c_int
        _lib.sx_get_stats.argtypes = [C.c_void_p, C.POINTER(SxStats)]
        _lib.sx_reset_stats.argtypes = [C.c_void_p]
        _lib.sx_get_trace.argtypes = [C.c_void_p, C.POINTER(C.c_int16), C.c_int]
        _lib.sx_get_trace.restype = C.c_int
    return _lib


def default_config(**kw):
    c = SxConfig()
    lib().sx_default_config(C.byref(c))
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def log_softmax(x):
    m = float(x.max())
    return x - (m + np.log(np.exp(x - m, dtype=np.float64).sum()))


class Engine:
    def __init__(self, model=MODEL, **cfg):
        self.cfg = default_config(**cfg)
        self.h = lib().sx_create(model.encode("utf-8"), C.byref(self.cfg))
        if not self.h:
            raise RuntimeError("sx_create failed")
        self.logits = np.zeros(NV, dtype=np.float32)
        self._lp = self.logits.ctypes.data_as(C.POINTER(C.c_float))

    def close(self):
        if self.h:
            lib().sx_destroy(self.h)
            self.h = None

    def reset(self):
        lib().sx_reset(self.h)

    @property
    def pos(self):
        return lib().sx_pos(self.h)

    def set_pos(self, p):
        return lib().sx_set_pos(self.h, int(p))

    def prefill(self, ids, want_logits=True):
        arr = (C.c_int * len(ids))(*ids)
        return lib().sx_prefill(self.h, arr, len(ids), self._lp if want_logits else None)

    def decode(self, tok, want_logits=True):
        return lib().sx_decode(self.h, int(tok), self._lp if want_logits else None)

    def stats(self):
        s = SxStats()
        lib().sx_get_stats(self.h, C.byref(s))
        return s.as_dict()

    def reset_stats(self):
        lib().sx_reset_stats(self.h)

    def trace(self, cap=1 << 16):
        buf = np.zeros((cap, 48, 8), dtype=np.int16)
        n = lib().sx_get_trace(self.h, buf.ctypes.data_as(C.POINTER(C.c_int16)), cap)
        return buf[:min(n, cap)]

    def topk(self, k=10):
        lp = log_softmax(self.logits)
        idx = np.argpartition(-lp, k)[:k]
        idx = idx[np.argsort(-lp[idx])]
        return [[int(i), float(lp[i])] for i in idx], lp

    def generate(self, ids, n, n_probs=0, stop_ids=EOS_IDS, on_token=None):
        """greedy generation; returns dict(tokens, probs, t_send, token_times)"""
        want = n_probs > 0
        t_send = time.perf_counter()
        tok = self.prefill(ids, want)
        toks, probs, times = [], [], []
        while True:
            now = time.perf_counter()
            toks.append(tok)
            times.append(now - t_send)
            if want:
                top, lp = self.topk(n_probs)
                probs.append({"id": tok, "logprob": float(lp[tok]), "top": top})
            if on_token:
                on_token(tok)
            if len(toks) >= n or tok in stop_ids or self.pos >= self.cfg.ctx:
                break
            tok = self.decode(tok, want)
        return {"tokens": toks, "probs": probs, "t_send": t_send, "token_times": times}


_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(TOKENIZER)
        _tok = t.compile() if hasattr(t, "compile") and not hasattr(t, "encode") else t
    return _tok


def encode(text):
    return tokenizer().encode(text, add_special_tokens=False).ids


def decode_ids(ids, skip_special=False):
    return tokenizer().decode(list(ids), skip_special_tokens=skip_special)


def decode_stream(prompt_ids=None):
    """incremental UTF-8-safe detokenizer: ds.step(id) -> str or None"""
    return tokenizer().decode_stream(ids=list(prompt_ids) if prompt_ids else None, skip_special_tokens=False)
