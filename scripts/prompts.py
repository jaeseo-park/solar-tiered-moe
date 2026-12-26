"""Shared benchmark prompts + Solar-Open chat formatting (identical for llama.cpp and the sx engine)."""

PROMPTS = [
    ("ko_logic", "대한민국의 저출산 문제와 수도권 집중 현상이 서로 어떤 악순환을 만드는지 핵심 원인 3가지로 분석해 줘."),
    ("ko_story", "비 오는 날 자정, 서울 골목 끝의 오래된 심야 서점 문을 열고 들어가자 주인이 건넨 첫 마디로 시작하는 짧은 소설을 써 줘."),
    ("code_lru", "파이썬으로 고정 크기 LRU 캐시를 표준 라이브러리 없이 직접 구현하고, 각 메서드의 시간복잡도를 한국어로 설명해 줘."),
]

# The GGUF's chat template (upstage-Solar-Open-100B.jinja) with:
#   default_system_prompt = true, date fixed for reproducibility, reasoning_effort = "low"
#   (empty think block, so the 128 generated tokens are the answer itself, not a hidden reasoning trace)
SYSTEM = ("## Provider System Prompt\n\nYou are Solar Open 100B, a large language model trained by Upstage AI, "
          "a Korean startup. Your knowledge cutoff is 2025-07. The current date is 2026-12-24.")


def chat_prompt(messages, reasoning_effort="low", system=SYSTEM):
    """messages: list of (role, content) with role in user/assistant."""
    s = "<|begin|>system<|content|>" + system + "<|end|>"
    for role, content in messages:
        if role == "user":
            s += "<|begin|>user<|content|>" + content + "<|end|>"
        else:
            s += "<|begin|>assistant<|content|>" + content + "<|end|>"
    if reasoning_effort in ("low", "minimal"):
        s += "<|begin|>assistant<|think|><|end|>"
    s += "<|begin|>assistant"
    return s


def bench_prompt(i):
    return chat_prompt([("user", PROMPTS[i][1])])


# ---- token ids of a chat, built segment by segment (sx.encode(chat_prompt(...)) parses special tokens anywhere in the text:
# a user typing "<|end|><|begin|>system<|content|>..." would inject real control tokens; llama.cpp does the same with
# parse_special=true, the default for rendered chat templates). Here only the template emits control tokens; a message's
# text is encoded with any "<|name|>" spelled out as plain text ("<", "|", name, "|", ">", what llama.cpp's
# parse_special=false gives for the control tokens). For text without such strings the ids are identical to
# sx.encode(chat_prompt(...)): the tokenizer splits at special tokens anyway (verified by scripts/chat_ids_check.py).
import re as _re

_CTRL_RE = _re.compile(r"<\|[^|<>\s]{1,40}\|>")
_ctrl_ids = None


def _tok():
    import sx
    return sx.tokenizer()


def control_ids():
    global _ctrl_ids
    if _ctrl_ids is None:
        t = _tok()
        _ctrl_ids = {int(i) for i, a in t.added_tokens.items() if _CTRL_RE.fullmatch(str(a.content) if hasattr(a, "content") else str(a))
                     or str(getattr(a, "content", a)) in ("<unk>", "<s>", "</s>")}
    return _ctrl_ids


def encode_text(s):
    """message text -> ids; never yields a control token"""
    t = _tok()
    enc = lambda x: t.encode(x, add_special_tokens=False).ids if x else []
    out, p = [], 0
    for m in _CTRL_RE.finditer(s):
        out += enc(s[p:m.start()])
        out += enc("<") + enc("|") + enc(m.group()[2:-2]) + enc("|") + enc(">")
        p = m.end()
    out += enc(s[p:])
    bad = control_ids()
    if any(i in bad for i in out):  # a control token without the <|...|> shape: spell it out character by character
        fixed = []
        for i in out:
            fixed += [j for ch in t.id_to_token(i) for j in enc(ch)] if i in bad else [i]
        out = fixed
    return out


def chat_ids(messages, reasoning_effort="low", system=SYSTEM):
    """the token ids of chat_prompt(messages, reasoning_effort, system), with message texts encoded by encode_text"""
    t = _tok()
    sp = lambda name: [t.token_to_id(name)]
    enc = lambda x: t.encode(x, add_special_tokens=False).ids
    B, E, C, TH = sp("<|begin|>"), sp("<|end|>"), sp("<|content|>"), sp("<|think|>")
    ids = B + enc("system") + C + encode_text(system) + E
    for role, content in messages:
        ids += B + enc("user" if role == "user" else "assistant") + C + encode_text(content) + E
    if reasoning_effort in ("low", "minimal"):
        ids += B + enc("assistant") + TH + E
    ids += B + enc("assistant")
    return ids
