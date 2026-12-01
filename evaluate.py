import numpy as np, pandas as pd
from noise import noisy_copy, SEEN, UNSEEN

def load_splits():
    d = {n: pd.read_csv(f"splits/{n}.csv") for n in ("uci", "super", "clove")}
    return {n: {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")} for n, df in d.items()}

def cutoff_at_fpr(scores, labels, fpr=0.01):
    """Score above which only `fpr` of real (label 0) messages fall."""
    return np.quantile(np.asarray(scores)[np.asarray(labels) == 0], 1 - fpr)

def metrics(scores, labels, cut, groups=None):
    y, p = np.asarray(labels), np.asarray(scores) > cut
    tp, fn = (p & (y == 1)).sum(), (~p & (y == 1)).sum()
    fp, tn = (p & (y == 0)).sum(), (~p & (y == 0)).sum()
    out = {"F1": 2 * tp / max(2 * tp + fp + fn, 1), "miss %": 100 * fn / max(tp + fn, 1),
           "false alarm %": 100 * fp / max(fp + tn, 1)}
    if groups is not None:   # CloveAI: real templates where most messages get blocked
        g = pd.DataFrame({"g": groups, "y": y, "p": p})[y == 0].groupby("g")["p"].mean()
        out["real templates blocked"] = f"{(g > 0.5).sum()}/{len(g)}"
    return out

def test_versions(df, rate=0.2, seed=1):
    return {"clean": df, "seen noise": noisy_copy(df, SEEN, rate, seed), "unseen noise": noisy_copy(df, UNSEEN, rate, seed)}

def evaluate(score_fn, data, name, fpr=0.01):
    """score_fn(list of texts) -> spam scores. Cut-off is set once, on Super validation."""
    val = data["super"]["val"]
    cut = cutoff_at_fpr(score_fn(val["text"].tolist()), val["label"], fpr)
    rows = []
    for ds in ("uci", "super", "clove"):
        for version, df in test_versions(data[ds]["test"]).items():
            m = metrics(score_fn(df["text"].tolist()), df["label"], cut, df["group"] if ds == "clove" else None)
            rows.append({"model": name, "test set": ds, "version": version, **m})
    return pd.DataFrame(rows)

def val_score(score_fn, data, fpr=0.01):
    """Selection score on validation only. Unseen noise and test sets are never used here."""
    val = data["super"]["val"]
    s_clean = score_fn(val["text"].tolist())
    cut = cutoff_at_fpr(s_clean, val["label"], fpr)
    noisy = noisy_copy(val, SEEN, 0.2, seed=2)
    f1_clean = metrics(s_clean, val["label"], cut)["F1"]
    f1_noisy = metrics(score_fn(noisy["text"].tolist()), noisy["label"], cut)["F1"]
    cv = data["clove"]["val"]
    c = metrics(score_fn(cv["text"].tolist()), cv["label"], cut, cv["group"])
    u = data["uci"]["val"]
    return {"select F1": (f1_clean + f1_noisy) / 2, "Super F1": f1_clean, "Super noisy F1": f1_noisy,
            "UCI F1": metrics(score_fn(u["text"].tolist()), u["label"], cut)["F1"],
            "Clove F1": c["F1"], "Clove false alarm %": c["false alarm %"],
            "Clove real templates blocked": int(c["real templates blocked"].split("/")[0]), "cut": cut}
