import re, unicodedata
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

URL = re.compile(r"(https?://|www\.)\S+|\b[\w-]+\.(com|in|net|org|co|uk|info|xyz|ly)(/\S*)?\b", re.I)
PHONE = re.compile(r"\+?\d[\d\s-]{8,}\d")
MONEY = re.compile(r"(₹|rs\.?|inr|£|\$|€|usd)\s?\d[\d,.]*|\d[\d,.]*\s?(rs|inr|pounds?|rupees?|/-)", re.I)

def mask(t, money=False):
    """Replace links and phone numbers (and, optionally, amounts) with tags.
    Also removes the http/https shortcut in CloveAI."""
    t = URL.sub(" URLTAG ", str(t))
    if money: t = MONEY.sub(" MONEYTAG ", t)
    return PHONE.sub(" PHONETAG ", t)

LEET_BACK = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
def normalise(t):
    """Lowercase, undo digit-for-letter swaps inside words, shorten repeated letters (soooo -> soo).
    No slang dictionary: slang is kept as unseen test noise."""
    t = unicodedata.normalize("NFKC", str(t)).lower()
    t = re.sub(r"\b(?=\w*[a-z])[\w@$]+\b", lambda m: m.group(0).translate(LEET_BACK), t)
    return re.sub(r"(.)\1{2,}", r"\1\1", t)

class Prep(BaseEstimator, TransformerMixin):
    def __init__(self, masking=False, money_masking=False, normaliser=False):
        self.masking, self.money_masking, self.normaliser = masking, money_masking, normaliser
    def fit(self, X, y=None): return self
    def transform(self, X):
        X = [mask(t, self.money_masking) if (self.masking or self.money_masking) else str(t) for t in X]
        return [normalise(t) if self.normaliser else t for t in X]

def structural(texts):
    """Length, digit share, capital share, links, '!' count, from the raw text; scaled to roughly 0-1."""
    rows = []
    for t in map(str, texts):
        n = max(len(t), 1)
        rows.append([min(n / 300, 1), sum(c.isdigit() for c in t) / n, sum(c.isupper() for c in t) / n,
                     min(len(URL.findall(t)), 3) / 3, min(t.count("!"), 5) / 5])
    return csr_matrix(np.array(rows))

class Features(BaseEstimator, TransformerMixin):
    def __init__(self, masking=False, money_masking=False, normaliser=False, char_ngrams=False, structural=False):
        self.masking, self.money_masking, self.normaliser = masking, money_masking, normaliser
        self.char_ngrams, self.structural = char_ngrams, structural
    def fit(self, X, y=None):
        self.prep_ = Prep(self.masking, self.money_masking, self.normaliser)
        P = self.prep_.transform(X)
        self.word_ = TfidfVectorizer(sublinear_tf=True, min_df=1).fit(P)
        self.char_ = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit(P) if self.char_ngrams else None
        return self
    def transform(self, X):
        P = self.prep_.transform(X)
        parts = [self.word_.transform(P)]
        if self.char_: parts.append(self.char_.transform(P))
        if self.structural: parts.append(structural(X))
        return hstack(parts).tocsr()

class NBSVM(BaseEstimator, ClassifierMixin):
    """Wang & Manning (2012): scale features by naive-Bayes log-count ratios, then a linear classifier."""
    def __init__(self, C=1.0, alpha=1.0): self.C, self.alpha = C, alpha
    def fit(self, X, y):
        y = np.asarray(y); B = (X > 0).astype(float)
        p = self.alpha + B[y == 1].sum(0); q = self.alpha + B[y == 0].sum(0)
        self.r_ = csr_matrix(np.log((p / p.sum()) / (q / q.sum())))
        self.clf_ = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced").fit(X.multiply(self.r_).tocsr(), y)
        self.classes_ = self.clf_.classes_; return self
    def decision_function(self, X): return self.clf_.decision_function(X.multiply(self.r_).tocsr())
