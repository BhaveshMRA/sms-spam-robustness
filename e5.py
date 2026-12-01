"""E5 + E6: every chosen model on the same locked test messages, plus speed and size.
python e5.py --dry      -> practice run on validation messages (safe to repeat)
python e5.py            -> the real test: run once. Scores are saved, so a crash resumes where it stopped."""
import warnings; warnings.filterwarnings("ignore")
import hashlib, os, pickle, sys, time, numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from evaluate import load_splits, cutoff_at_fpr, metrics, test_versions
from features import Features, NBSVM
from noise import noisy_copy, SEEN
from e3_data import training_set

DRY = "--dry" in sys.argv
OUT = "e5_dry" if DRY else "e5_scores"; os.makedirs(OUT, exist_ok=True)
data = load_splits()
LOCKED = {"uci": "0f3d01780a", "super": "9868a002e3", "clove": "884f45f51f"}   # from the split step
for ds, h in LOCKED.items():
    assert hashlib.md5("".join(sorted(data[ds]["test"].text)).encode()).hexdigest()[:10] == h, f"{ds} test set changed"

# Same messages for every model. Cut-off: the 1,000 Super validation messages the LLM prompts were picked on.
val = data["super"]["val"]; cut_df = val.sample(1000, random_state=0)
pool = {"super": val.drop(cut_df.index), "uci": data["uci"]["val"], "clove": data["clove"]["val"]} if DRY else \
       {ds: data[ds]["test"] for ds in ("super", "uci", "clove")}
tests = {"super": pool["super"].sample(1000, random_state=1),
         "uci": pool["uci"].sample(min(500, len(pool["uci"])), random_state=1),
         "clove": pool["clove"].sample(frac=1, random_state=1).groupby("group").head(20)}   # 20 per template

# ---- the chosen models (feature setups from the ablation, one budget of 6 tries per family) ----
LINEAR = {"LR baseline": (dict(), LogisticRegression, False),
          "LR best":     (dict(masking=True, normaliser=True, char_ngrams=True), LogisticRegression, False),
          "SVM best":    (dict(masking=True, normaliser=True), LinearSVC, True),
          "NB-SVM best": (dict(masking=True, char_ngrams=True), NBSVM, True)}

def linear(name):
    feats, clf, noisy = LINEAR[name]
    tr = training_set(data)
    if noisy: tr = pd.concat([tr, noisy_copy(tr, SEEN, rate=None, seed=0)])
    c = clf() if clf is NBSVM else clf(class_weight="balanced", **({"max_iter": 2000} if clf is LogisticRegression else {}))
    m = make_pipeline(Features(**feats), c).fit(tr.text, tr.label)
    return m.decision_function, len(pickle.dumps(m)) / 1e6

def distilbert():
    import bert
    from transformers import AutoModelForSequenceClassification
    m = AutoModelForSequenceClassification.from_pretrained("distilbert_lr5e-05_clean").to(bert.DEVICE).eval()
    return bert.scorer(m), sum(p.numel() for p in m.parameters()) * 4 / 1e6

def llama():
    import llm
    return llm.scorer(llm.template("defined-4shot", data)), 4920.8   # size of the Ollama model file

MODELS = {**{n: (lambda n=n: linear(n)) for n in LINEAR},
          "DistilBERT (lr 5e-5, clean)": distilbert, "Llama 3.1 8B (defined-4shot)": llama}

for name, build in MODELS.items():
    path = f"{OUT}/{name}.csv"
    if os.path.exists(path): print("already scored:", name); continue
    t0 = time.time(); score, size = build(); train_min = (time.time() - t0) / 60
    cut = cutoff_at_fpr(score(cut_df.text.tolist()), cut_df.label)
    rows = []
    for ds, df in tests.items():
        for version, d in test_versions(df).items():
            t1 = time.time(); s = score(d.text.tolist()); ms = 1000 * (time.time() - t1) / len(d)
            rows.append(d[["group", "label"]].assign(set=ds, version=version, score=s, ms=ms))
    pd.concat(rows).assign(cut=cut, size_mb=size, train_min=train_min).to_csv(path, index=False)
    print("scored:", name, flush=True)

# ---- metrics with 95% intervals: resample whole groups (templates / near-duplicates), 1,000 times ----
def boot_f1(d, cut, reps=1000):
    r = np.random.default_rng(0); idx = list(d.groupby("group").indices.values())
    s, y = d.score.values, d.label.values
    f = [metrics(s[i], y[i], cut)["F1"] for i in (np.concatenate([idx[j] for j in r.integers(0, len(idx), len(idx))]) for _ in range(reps))]
    return np.percentile(f, [2.5, 97.5])

res = []
for name in MODELS:
    sc = pd.read_csv(f"{OUT}/{name}.csv"); cut = sc.cut.iloc[0]
    for (ds, version), d in sc.groupby(["set", "version"], sort=False):
        m = metrics(d.score, d.label, cut, d.group if ds == "clove" else None); lo, hi = boot_f1(d, cut)
        res.append({"model": name, "test set": ds, "version": version, **m, "F1 low": lo, "F1 high": hi,
                    "ms per msg": d.ms.iloc[0], "size MB": sc.size_mb.iloc[0]})
res = pd.DataFrame(res); res.to_csv(f"results_e5{'_dry' if DRY else ''}.csv", index=False)

res["F1 [95%]"] = res.apply(lambda r: f"{r['F1']:.3f} [{r['F1 low']:.2f}-{r['F1 high']:.2f}]", axis=1)
print("\nsizes:", {ds: len(d) for ds, d in tests.items()}, "| CloveAI templates:", tests["clove"].group.nunique())
print("\nF1 [95% interval]"); print(res.pivot(index="model", columns=["test set", "version"], values="F1 [95%]").loc[list(MODELS)].to_string())
print("\nFalse alarm %"); print(res.pivot(index="model", columns=["test set", "version"], values="false alarm %").loc[list(MODELS)].round(1).to_string())
print("\nCloveAI real templates blocked"); print(res[res["test set"] == "clove"].pivot(index="model", columns="version", values="real templates blocked").loc[list(MODELS)].to_string())
speed = res[(res["test set"] == "super") & (res.version == "clean")].set_index("model")[["ms per msg", "size MB"]]
print("\nSpeed and size (clean Super test, this laptop)"); print(speed.loc[list(MODELS)].round(2).to_string())