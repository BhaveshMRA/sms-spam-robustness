import random, re
import pandas as pd

LEET = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "5", "t": "7"}
SLANG = {"you": "u", "your": "ur", "are": "r", "please": "pls", "today": "2day", "tomorrow": "2moro",
         "for": "4", "to": "2", "great": "gr8", "thanks": "thx", "message": "msg", "account": "acc",
         "free": "fr33", "now": "nw", "call": "cal", "claim": "clm", "bank": "bnk", "number": "no."}
HOMO = {"a": "а", "e": "е", "o": "о", "c": "с", "p": "р", "x": "х", "i": "і"}   # Cyrillic look-alikes
KEYS = "abcdefghijklmnopqrstuvwxyz"

def typo(w, r):
    i = r.randrange(len(w)); op = r.choice("idsr")
    if op == "i": return w[:i] + r.choice(KEYS) + w[i:]          # insert
    if op == "d" and len(w) > 2: return w[:i] + w[i+1:]          # delete
    if op == "s" and i < len(w) - 1: return w[:i] + w[i+1] + w[i] + w[i+2:]   # swap
    return w[:i] + r.choice(KEYS) + w[i+1:]                       # replace

def swap_chars(w, r, table):
    idx = [i for i, ch in enumerate(w) if ch.lower() in table]
    if not idx: return w
    i = r.choice(idx); return w[:i] + table[w[i].lower()] + w[i+1:]

KINDS = {
    "typo":  typo,
    "leet":  lambda w, r: swap_chars(w, r, LEET),
    "slang": lambda w, r: SLANG.get(w.lower(), w),
    "homoglyph": lambda w, r: swap_chars(w, r, HOMO),
}
SEEN = ["typo", "leet"]            # used for training copies and the "seen noise" test
UNSEEN = ["slang", "homoglyph"]    # test only: never used in training

def add_noise(text, rate, kinds, r):
    out = []
    for w in str(text).split(" "):
        # leave links, phone numbers and amounts alone so labels stay true
        if w and r.random() < rate and not re.search(r"http|www|\d{3,}", w) and re.search(r"[A-Za-z]", w):
            pre, core, post = re.match(r"^(\W*)(.*?)(\W*)$", w).groups()   # keep punctuation around the word
            for kind in r.sample(kinds, len(kinds)):              # try kinds in random order until one changes the word
                new = KINDS[kind](core, r)
                if new != core: w = pre + new + post; break
        out.append(w)
    return " ".join(out)

def noisy_copy(df, kinds, rate=None, seed=0):
    """rate=None -> random 0-30% per message (training copies); else fixed rate (test)."""
    r = random.Random(seed)
    rates = [r.uniform(0, 0.3) if rate is None else rate for _ in range(len(df))]
    return df.assign(text=[add_noise(t, p, kinds, r) for t, p in zip(df["text"], rates)])
