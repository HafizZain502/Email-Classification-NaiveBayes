"""Leakage-checked evaluation of the Multinomial Naive Bayes spam filter.

The dataset holds real (if old) mailing-list and spam messages. This script never
prints message text from the dataset; the worked example uses fictional messages.

1. Loads spam_or_not_spam.csv (3,000 rows: 2,500 ham, 500 spam), drops the one
   empty message and applies the notebook's cleaning function.
2. Keeps identical and near-identical texts together: messages linked by TF-IDF
   cosine >= 0.9 form one group, and a stratified *group* split puts every member
   of a group on the same side (20% test).
3. Fits CountVectorizer + MultinomialNB in one pipeline on the training rows only.
4. Measures near-duplicates across the split (TF-IDF cosine >= 0.9, fitted on
   training text), for the notebook's random split and for the group split.
5. Chooses a spam threshold from out-of-fold training scores under a stated cost
   (a legitimate email sent to spam costs 10, a missed spam costs 1).
6. Replays the notebook's confusion matrix.

Run:  python evaluate.py   (writes results/metrics.json)
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "spam_or_not_spam.csv"
SEED = 42
COST_FALSE_POSITIVE = 10.0  # legitimate email hidden in the spam folder
COST_FALSE_NEGATIVE = 1.0   # spam reaching the inbox
# Naive Bayes scores pile up at 0 and 1, so thresholds are set on the log-odds scale:
# 0 means 50%, 4.6 about 99%, 9.2 about 99.99%.
THRESHOLDS = np.round(np.arange(-10, 40.5, 0.5), 1)
NEAR_DUP = 0.9

FICTIONAL = [
    ("ham", "hi team the quarterly report is attached please review the numbers before friday"),
    ("ham", "reminder your dentist appointment is confirmed for tuesday at 3pm reply to reschedule"),
    ("ham", "congratulations on the new job lets celebrate with dinner this weekend"),
    ("ham", "your free trial of the analytics course ends today click here to keep your access"),
    ("spam", "you have won a free prize claim your cash now click here limited offer"),
    ("spam", "cheap meds online no prescription order now and save money"),
]


def clean_text(text) -> str:
    """Same steps as the notebook (cell 5)."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\W", " ", text)
    text = text.lower()
    text = re.sub(r"\s+[a-zA-Z]\s+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def load(path: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    if list(df.columns) != ["email", "label"] or len(df) != 3000:
        raise ValueError("Expected 3,000 rows with columns email, label")
    df = df.dropna(subset=["email"]).copy()
    df["clean"] = df["email"].map(clean_text)
    df["exact"] = df["clean"].map(lambda t: hashlib.sha1(t.strip().encode()).hexdigest())
    df["group"] = near_duplicate_groups(df["clean"].tolist())
    return df


def near_duplicate_groups(texts: list[str], cutoff: float = NEAR_DUP) -> np.ndarray:
    """Connected components of the 'cosine >= cutoff' graph. Used only to form split
    groups; the model's vocabulary is still fitted on training text alone."""
    m = TfidfVectorizer().fit_transform(texts)
    sims = (m @ m.T).toarray() >= cutoff
    _, labels = connected_components(csr_matrix(sims), directed=False)
    return labels


def pipeline() -> Pipeline:
    return Pipeline([("vectorise", CountVectorizer()), ("nb", MultinomialNB())])


def group_split(df: pd.DataFrame):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr, te = next(sgkf.split(df["clean"], df["label"], df["group"]))
    return df.iloc[tr], df.iloc[te]


def near_duplicates(train_text, test_text, cutoff: float = 0.9) -> int:
    vec = TfidfVectorizer().fit(train_text)
    a, b = vec.transform(test_text), vec.transform(train_text)
    best = np.zeros(a.shape[0])
    for start in range(0, a.shape[0], 200):
        sims = (a[start:start + 200] @ b.T).toarray()
        best[start:start + 200] = sims.max(axis=1)
    return int((best >= cutoff).sum())


def counts(y, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"ham_correct": int(tn), "ham_flagged_as_spam": int(fp),
            "spam_missed": int(fn), "spam_caught": int(tp)}


def log_odds(model: Pipeline, text) -> np.ndarray:
    """Spam-vs-ham log-odds from the joint log-likelihoods (no rounding to 0 or 1)."""
    x = model.named_steps["vectorise"].transform(text)
    jll = model.named_steps["nb"].predict_joint_log_proba(x)
    return jll[:, 1] - jll[:, 0]


def cost_curve(y, s) -> list[dict]:
    y = np.asarray(y)
    rows = []
    for t in THRESHOLDS:
        pred = (s >= t).astype(int)
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        rows.append({"threshold": float(t), "false_positives": fp, "false_negatives": fn,
                     "cost_per_1000": 1000 * (COST_FALSE_POSITIVE * fp + COST_FALSE_NEGATIVE * fn) / len(y)})
    return rows


def explain(model: Pipeline, text: str, top: int = 5) -> dict:
    vec, nb = model.named_steps["vectorise"], model.named_steps["nb"]
    x = vec.transform([text])
    vocab = np.array(vec.get_feature_names_out())
    idx = x.nonzero()[1]
    weight = nb.feature_log_prob_[1, idx] - nb.feature_log_prob_[0, idx]  # spam vs ham, per occurrence
    order = np.argsort(weight)[::-1]
    return {"p_spam": float(model.predict_proba([text])[0, 1]),
            "words_pushing_spam": [(str(vocab[idx[i]]), round(float(weight[i]), 2)) for i in order[:top]],
            "words_pushing_ham": [(str(vocab[idx[i]]), round(float(weight[i]), 2)) for i in order[::-1][:top]],
            "unseen_words": [w for w in text.split() if w not in vec.vocabulary_]}


def historical_replay() -> dict:
    """Notebook cells 3-9: clean, random 80/20 split (seed 42), count vectors, NB."""
    raw = pd.read_csv(DATA)
    text = raw["email"].map(clean_text)
    X_tr, X_te, y_tr, y_te = train_test_split(text, raw["label"], test_size=0.2, random_state=42)
    pred = pipeline().fit(X_tr, y_tr).predict(X_te)
    return {"confusion_matrix": confusion_matrix(y_te, pred).tolist(),
            "notebook_reported": [[505, 0], [6, 89]],
            "near_duplicates_test_vs_train": near_duplicates(X_tr, X_te),
            "exact_duplicates_test_in_train": int(X_te.str.strip().isin(set(X_tr.str.strip())).sum()),
            "n_test": int(len(y_te))}


def main() -> dict:
    df = load()
    train, test = group_split(df)
    model = pipeline().fit(train["clean"], train["label"])
    p_test = model.predict_proba(test["clean"])[:, 1]
    s_test = log_odds(model, test["clean"])
    s_oof = np.zeros(len(train))
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, va in folds.split(train["clean"], train["label"], train["group"]):
        m = pipeline().fit(train["clean"].iloc[tr], train["label"].iloc[tr])
        s_oof[va] = log_odds(m, train["clean"].iloc[va])
    oof_curve = cost_curve(train["label"], s_oof)
    chosen = min(oof_curve, key=lambda r: (r["cost_per_1000"], -r["threshold"]))["threshold"]
    test_curve = cost_curve(test["label"], s_test)
    fictional = []
    for expected, text in FICTIONAL:
        e = explain(model, text)
        fictional.append({"expected": expected, "text": text, "predicted": "spam" if e["p_spam"] >= 0.5 else "ham", **e})
    out = {
        "dataset": {"rows_used": int(len(df)), "ham": int((df.label == 0).sum()), "spam": int((df.label == 1).sum()),
                    "exact_duplicate_rows_after_cleaning": int(df["exact"].duplicated().sum()),
                    "rows_in_near_duplicate_groups": int(df["group"].duplicated(keep=False).sum()),
                    "near_duplicate_groups": int((df["group"].value_counts() > 1).sum()),
                    "groups_with_mixed_labels": int((df.groupby("group")["label"].nunique() > 1).sum())},
        "group_split": {
            "n_train": int(len(train)), "n_test": int(len(test)),
            "test_spam": int(test.label.sum()), "test_ham": int((test.label == 0).sum()),
            "groups_shared_across_split": int(len(set(train.group) & set(test.group))),
            "near_duplicates_test_vs_train": near_duplicates(train["clean"], test["clean"]),
            "always_ham_baseline": counts(test["label"], np.zeros(len(test), dtype=int)),
            "naive_bayes_at_0_5": counts(test["label"], (p_test >= 0.5).astype(int)),
            "cost_rule": {"false_positive": COST_FALSE_POSITIVE, "false_negative": COST_FALSE_NEGATIVE},
            "naive_bayes_at_log_odds_0": counts(test["label"], (s_test >= 0).astype(int)),
            "log_odds_threshold_chosen_on_training_oof": chosen,
            "naive_bayes_at_chosen_threshold": counts(test["label"], (s_test >= chosen).astype(int)),
            "share_of_test_scores_below_0_01_or_above_0_99": float(((p_test < 0.01) | (p_test > 0.99)).mean()),
            "cost_curve_test": test_curve, "cost_curve_training_oof": oof_curve,
        },
        "fictional_examples": fictional,
        "historical_replay": historical_replay(),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(out, indent=2))
    g = out["group_split"]
    print("Dataset:", out["dataset"])
    print({k: v for k, v in g.items() if not k.startswith("cost_curve")})
    for f in fictional:
        print(f"[{f['expected']}->{f['predicted']} p={f['p_spam']:.3f}] {f['text']}\n   spam words {f['words_pushing_spam']}")
    print("Historical:", out["historical_replay"])
    return out


if __name__ == "__main__":
    main()
