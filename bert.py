import warnings; warnings.filterwarnings("ignore")
import time, sys, numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from evaluate import load_splits, val_score
from noise import noisy_copy, SEEN
from e3_data import training_set

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"   # Mac GPU
NAME = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(NAME)

def batches(texts, size):
    for i in range(0, len(texts), size): yield texts[i:i + size]

def encode(texts):
    return tok(list(texts), truncation=True, max_length=64, padding=True, return_tensors="pt").to(DEVICE)

def train(df, lr, epochs=2, seed=0):
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(NAME, num_labels=2).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    w = torch.tensor([1.0, (df.label == 0).sum() / (df.label == 1).sum()], device=DEVICE, dtype=torch.float)  # balance classes
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)
    steps = epochs * ((len(df) + 31) // 32); sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.0, steps)
    model.train()
    for ep in range(epochs):
        d = df.sample(frac=1, random_state=seed + ep)
        for t, y in zip(batches(d.text.tolist(), 32), batches(d.label.tolist(), 32)):
            loss = loss_fn(model(**encode(t)).logits, torch.tensor(y, device=DEVICE))
            loss.backward(); opt.step(); sched.step(); opt.zero_grad()
    return model.eval()

def scorer(model):
    @torch.no_grad()
    def score(texts):
        out = []
        for t in batches(list(texts), 256):
            lg = model(**encode(t)).logits.float(); out.append((lg[:, 1] - lg[:, 0]).cpu().numpy())
        return np.concatenate(out)
    return score

if __name__ == "__main__":
    data = load_splits()
    lr, noisy = float(sys.argv[1]), sys.argv[2] == "noisy"
    tr = training_set(data)
    if noisy: tr = pd.concat([tr, noisy_copy(tr, SEEN, rate=None, seed=0)])
    t0 = time.time(); model = train(tr, lr); t1 = time.time()
    model.save_pretrained(f"distilbert_lr{lr}_{'noisy' if noisy else 'clean'}")   # save before scoring
    r = val_score(scorer(model), data); t2 = time.time()
    print({"lr": lr, "noisy": noisy, "train msgs": len(tr), "train min": round((t1 - t0) / 60, 1), "eval min": round((t2 - t1) / 60, 1),
           **{k: round(v, 3) for k, v in r.items() if k != "cut"}})
