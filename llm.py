import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from e3_data import training_set

MODEL = "llama3.1:8b-instruct-q4_K_M"
DEFINE = ("Spam means unwanted or harmful messages: scams, phishing, fake prizes, loan or betting offers and mass promotions. "
          "Ham means normal messages: personal chat, and genuine alerts from banks, shops or services such as OTPs, bills and delivery updates. ")
# matched budget: 6 prompts = {plain, defined} x {0, 4, 8 examples}
PROMPTS = {f"{'defined' if d else 'plain'}-{k}shot": (d, k) for d in (False, True) for k in (0, 4, 8)}

def template(name, data, seed=0):
    """Prompt text with a {sms} slot. Examples come from the training data only."""
    defined, k = PROMPTS[name]
    text = "You are an SMS spam filter. " + (DEFINE if defined else "") + "Reply with exactly one word: spam or ham.\n\n"
    if k:
        df = training_set(data); df = df[df.text.str.len() < 160]
        ex = pd.concat([df[df.label == y].sample(k // 2, random_state=seed) for y in (0, 1)]).sample(frac=1, random_state=seed)
        text += "".join(f"SMS: {t}\nAnswer: {'spam' if y else 'ham'}\n\n" for t, y in zip(ex.text, ex.label))
    return text + "SMS: {sms}\nAnswer:"

def ask(sms, tmpl):
    """Spam score = log P('spam') - log P('ham') for the model's first answer word."""
    body = {"model": MODEL, "prompt": tmpl.replace("{sms}", str(sms)[:500]), "stream": False,
            "options": {"temperature": 0, "num_predict": 1, "seed": 0}, "logprobs": True, "top_logprobs": 10}
    req = urllib.request.Request("http://localhost:11434/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
    top = json.load(urllib.request.urlopen(req, timeout=120))["logprobs"][0]["top_logprobs"]
    lp = {"spam": -30.0, "ham": -30.0}
    for t in top:
        w = t["token"].strip().lower()
        for k in lp:
            if w and k.startswith(w): lp[k] = max(lp[k], t["logprob"])
    return lp["spam"] - lp["ham"]

def scorer(tmpl, workers=4):
    def score(texts):
        with ThreadPoolExecutor(workers) as ex: return list(ex.map(lambda t: ask(t, tmpl), texts))
    return score

def small_val(data, n_super=1000, per_template=20, seed=0):
    """The LLM is slow, so every prompt is scored on the same fixed validation sample."""
    v = {ds: dict(splits) for ds, splits in data.items()}
    v["super"]["val"] = data["super"]["val"].sample(n_super, random_state=seed).reset_index(drop=True)
    v["clove"]["val"] = (data["clove"]["val"].sample(frac=1, random_state=seed)
                         .groupby("group").head(per_template).reset_index(drop=True))
    return v

if __name__ == "__main__":   # python llm.py plain-0shot
    from evaluate import load_splits, val_score
    name, data = sys.argv[1], load_splits()
    t0 = time.time(); r = val_score(scorer(template(name, data)), small_val(data))
    r.pop("cut")
    print({"prompt": name, "min": round((time.time() - t0) / 60, 1), **{k: round(float(v), 3) for k, v in r.items()}})