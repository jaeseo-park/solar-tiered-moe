"""Interactive Korean chat with Solar-Open-100B on the sx engine (terminal).

  /reset        new conversation        /think      toggle reasoning mode (shows the model's thinking)
  /temp X       sampling temperature (0 = greedy; default 0.8, top-p 0.95)
  /max N        max new tokens per answer (default 3072)
  /stats        engine statistics       /exit       quit
Live decode speed is shown in the window title while generating and after every answer.
"""
import ctypes, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
if not sys.stdin.isatty():  # piped input (a console already reads Unicode)
    sys.stdin.reconfigure(encoding="utf-8")
import sx
from prompts import chat_ids, SYSTEM

BEGIN, END, THINK, CONTENT, FLUSH, CALLS, EOT = 20, 21, 22, 23, 24, 25, 2
DIM, RST, CYAN, YEL = "\x1b[2m", "\x1b[0m", "\x1b[36m", "\x1b[33m"


def set_title(s):
    try:
        ctypes.windll.kernel32.SetConsoleTitleW(s)
    except Exception:
        pass


def enable_vt():
    try:
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        m = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(m)):
            k.SetConsoleMode(h, m.value | 0x0004)
    except Exception:
        pass


def sample(logits, temp, top_p, rng):
    if temp <= 0:
        return int(np.argmax(logits))
    k = 256
    idx = np.argpartition(-logits, k)[:k]
    z = logits[idx].astype(np.float64) / temp
    z -= z.max()
    p = np.exp(z)
    p /= p.sum()
    o = np.argsort(-p)
    cp = np.cumsum(p[o])
    keep = o[: int(np.searchsorted(cp, top_p) + 1)]
    q = p[keep] / p[keep].sum()
    return int(idx[keep[rng.choice(len(keep), p=q)]])


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class Chat:
    def __init__(self, eng):
        self.eng = eng
        self.messages = []
        self.kv = []  # token ids currently in the KV cache
        self.think = False
        self.temp, self.top_p = 0.8, 0.95
        self.max_new = 3072
        self.rng = np.random.default_rng()

    def reset(self):
        self.messages, self.kv = [], []
        self.eng.reset()

    def respond(self, user, max_new=None):
        eng = self.eng
        max_new = max_new or self.max_new
        msgs = self.messages + [("user", user)]
        ids = chat_ids(msgs, reasoning_effort="high" if self.think else "low")  # message text cannot inject control tokens
        if len(ids) + 16 >= eng.cfg.ctx:
            print(f"{YEL}[context full: /reset to start over]{RST}")
            return
        p = common_prefix(self.kv, ids)
        p = min(p, len(ids) - 1)
        eng.set_pos(p)
        sampling = self.temp > 0
        t0 = time.perf_counter()
        tok = eng.prefill(ids[p:], want_logits=sampling)
        if sampling:
            tok = sample(eng.logits, self.temp, self.top_p, self.rng)
        ttft = time.perf_counter() - t0
        self.kv = list(ids)
        state = "start"  # start -> (think -> between ->) content
        content, n_gen, t_first = [], 0, time.perf_counter()
        ds = sx.decode_stream()
        interrupted = False
        sys.stdout.write(f"{CYAN}Solar ▸{RST} ")
        try:
            while True:
                n_gen += 1
                if tok in (EOT, FLUSH, CALLS) or (tok == END and state != "think"):
                    break
                if tok == THINK and state == "start":
                    state = "think"
                    sys.stdout.write(f"{DIM}(생각 중) ")
                elif tok == END and state == "think":
                    state = "between"
                    sys.stdout.write(f"{RST}\n{CYAN}Solar ▸{RST} ")
                elif tok == CONTENT:
                    state = "content"
                elif tok == BEGIN or (state == "between" and tok not in (CONTENT,)):
                    pass  # "<|begin|>assistant" between the think block and the answer
                else:
                    piece = ds.step(tok)
                    if piece:
                        sys.stdout.write(piece)
                        sys.stdout.flush()
                    if state in ("content", "start"):
                        content.append(tok)
                if n_gen >= max_new or eng.pos >= eng.cfg.ctx - 1:
                    break
                if n_gen % 4 == 0:
                    dt = time.perf_counter() - t_first
                    set_title(f"Solar-Open-100B · {(n_gen - 1) / dt:.2f} tok/s · {n_gen} tokens")
                self.kv.append(tok)
                nxt = eng.decode(tok, want_logits=sampling)
                tok = sample(eng.logits, self.temp, self.top_p, self.rng) if sampling else nxt
        except KeyboardInterrupt:
            interrupted = True
        dt = time.perf_counter() - t_first
        rate = (n_gen - 1) / dt if n_gen > 1 and dt > 0 else 0.0
        text = sx.decode_ids(content, skip_special=True).strip()
        self.messages = msgs + [("assistant", text)]
        set_title(f"Solar-Open-100B · {rate:.2f} tok/s")
        print(f"{RST}\n{DIM}── {n_gen} tokens · {rate:.2f} tok/s · TTFT {ttft:.2f} s (prefill {len(ids) - p} tokens)"
              f"{' · interrupted' if interrupted else ''} ──{RST}")


def main():
    enable_vt()
    print(f"{CYAN}Solar-Open-100B (i1-Q4_K_M) on the sx engine{RST} — loading…", flush=True)
    t0 = time.perf_counter()
    eng = sx.Engine(verbose=0)
    sx.tokenizer()
    s = eng.stats()
    print(f"{DIM}loaded in {time.perf_counter() - t0:.1f} s · RAM expert cache {s['ram_cache_gib']:.1f} GiB · "
          f"VRAM expert cache {s['vram_cache_gib']:.1f} GiB · ctx {eng.cfg.ctx}{RST}")
    print(f"{DIM}/reset 새 대화 · /think 추론 모드 · /temp X 온도 · /max N 최대 토큰 · /stats 통계 · /exit 종료{RST}\n")
    chat = Chat(eng)
    while True:
        try:
            user = input(f"{YEL}나 ▸{RST} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            chat.reset()
            print(f"{DIM}[새 대화]{RST}")
            continue
        if user == "/think":
            chat.think = not chat.think
            print(f"{DIM}[추론 모드 {'켜짐' if chat.think else '꺼짐'}]{RST}")
            continue
        if user.startswith("/temp"):
            try:
                chat.temp = float(user.split()[1])
                print(f"{DIM}[temperature {chat.temp}]{RST}")
            except Exception:
                print(f"{DIM}usage: /temp 0.8{RST}")
            continue
        if user.startswith("/max"):
            try:
                chat.max_new = max(1, int(user.split()[1]))
                print(f"{DIM}[max new tokens {chat.max_new}]{RST}")
            except Exception:
                print(f"{DIM}usage: /max 512{RST}")
            continue
        if user == "/stats":
            s = eng.stats()
            sel = max(1, s["sel_vram"] + s["sel_ram"] + s["sel_inflight"] + s["sel_miss"])
            print(f"{DIM}decoded {s['tokens_decoded']} prefilled {s['tokens_prefilled']} · experts from VRAM {100*s['sel_vram']/sel:.1f}% "
                  f"RAM {100*s['sel_ram']/sel:.1f}% NVMe {100*(s['sel_inflight']+s['sel_miss'])/sel:.1f}% · "
                  f"NVMe read {s['io_bytes']/1e9:.1f} GB · VRAM promotions {s['promotions']}{RST}")
            continue
        chat.respond(user)
        print()
    eng.close()


if __name__ == "__main__":
    main()
