"""Train and register fraud classifiers; freeze the eval set and the baseline.

    python scripts/train.py                 # registers 1.0.0 (LR) and 1.1.0 (HGB), writes baseline
    python scripts/train.py --feedback      # also fold feedback.jsonl corrections into training

Data: ULB/Worldline credit-card fraud (OpenML id 1597, ODbL), 284,807 real
transactions, 492 fraud. It is downloaded once into data/raw/ (gitignored) and
subsampled: ALL frauds + 15,000 random legit rows, then split 80/20 stratified.
The frozen eval slice is committed as data/eval.jsonl so `make eval` needs no download.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from serving.features import KEY_FEATURE, N_V, bin_proportions, log_amount  # noqa: E402
from serving.jsonl import read_jsonl  # noqa: E402

SEED = 42
NAME = "fraud"
N_LEGIT = 15_000
THRESHOLD = 0.5
LABELS = {"negative": "legit", "positive": "fraud"}


def load_data():
    """Return X (n, 29: V1..V28, Amount) and y (0 legit / 1 fraud), subsampled."""
    d = fetch_openml(data_id=1597, as_frame=True, data_home=str(ROOT / "data" / "raw"), parser="auto")
    X = d.data[[f"V{i}" for i in range(1, N_V + 1)] + ["Amount"]].to_numpy(dtype=float)
    y = d.target.astype(int).to_numpy()
    rng = np.random.default_rng(SEED)
    fraud_idx = np.flatnonzero(y == 1)
    legit_idx = rng.choice(np.flatnonzero(y == 0), size=N_LEGIT, replace=False)
    keep = np.sort(np.concatenate([fraud_idx, legit_idx]))
    return X[keep], y[keep]


def split():
    X, y = load_data()
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def write_eval_set(X, y, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row, label in zip(X, y):
            f.write(json.dumps({"v": [round(float(x), 6) for x in row[:N_V]],
                                "amount": round(float(row[N_V]), 2), "label": int(label)}) + "\n")


def feedback_samples(feedback_log: Path, pred_log: Path):
    """Turn corrections into extra training rows (only known labels, only logged inputs)."""
    inputs = {r["prediction_id"]: r["input"] for r in read_jsonl(pred_log) if "input" in r}
    to_int = {LABELS["negative"]: 0, LABELS["positive"]: 1}
    X, y = [], []
    for fb in read_jsonl(feedback_log):
        if fb.get("prediction_id") in inputs and fb.get("correct") in to_int:
            inp = inputs[fb["prediction_id"]]
            X.append(list(inp["v"]) + [inp["amount"]])
            y.append(to_int[fb["correct"]])
    return np.array(X, dtype=float).reshape(-1, N_V + 1), np.array(y, dtype=int)


def register(version: str, estimator, X_eval, y_eval, extra: dict) -> float:
    folder = ROOT / "models" / NAME / version
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(estimator, folder / "model.pkl", compress=3)
    ap = float(average_precision_score(y_eval, estimator.predict_proba(X_eval)[:, 1]))
    meta = {
        "name": NAME, "version": version, "type": "sklearn-pkl", "artifact": "model.pkl",
        "positive_class": "1", "labels": LABELS, "threshold": THRESHOLD,
        "input": {"v": N_V, "amount": "float >= 0"},
        "metrics": {"average_precision": round(ap, 4)},
        "sklearn_version": sklearn.__version__, "seed": SEED, **extra,
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"registered {NAME}/{version}: average_precision={ap:.4f}")
    return ap


def write_baseline(version: str, ap: float, X_train, X_eval) -> None:
    key = np.array([log_amount(a) for a in X_train[:, N_V]])
    edges = np.unique(np.quantile(key, np.linspace(0.1, 0.9, 9))).tolist()
    baseline = {
        "metric": "average_precision", "direction": "higher_better", "value": round(ap, 4),
        "eval_set": "data/eval.jsonl", "n": int(len(X_eval)), "seed": SEED,
        "model": NAME, "version": version,
        "feature_distribution": {
            "feature": KEY_FEATURE, "bin_edges": edges,
            "proportions": bin_proportions(key, edges), "n": int(len(key)),
        },
    }
    out = ROOT / "metrics" / "baseline.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(baseline, indent=2) + "\n")
    print(f"baseline recorded: {baseline['metric']}={baseline['value']} ({baseline['direction']})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feedback", action="store_true", help="add feedback corrections to the training set")
    ap.add_argument("--versions", nargs="*", default=["1.0.0", "1.1.0"])
    ap.add_argument("--no-baseline", action="store_true", help="do not overwrite metrics/baseline.json")
    args = ap.parse_args()

    X_train, X_eval, y_train, y_eval = split()
    write_eval_set(X_eval, y_eval, ROOT / "data" / "eval.jsonl")

    n_fb = 0
    if args.feedback:
        Xf, yf = feedback_samples(ROOT / "feedback.jsonl", ROOT / "logs" / "predictions.jsonl")
        n_fb = len(yf)
        if n_fb:
            X_train, y_train = np.vstack([X_train, Xf]), np.concatenate([y_train, yf])
        print(f"feedback rows added: {n_fb}")

    candidates = {
        "1.0.0": (make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
                  {"algorithm": "StandardScaler+LogisticRegression(class_weight=balanced)"}),
        "1.1.0": (HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=SEED),
                  {"algorithm": "HistGradientBoosting(class_weight=balanced)"}),
    }
    first = None
    for version in args.versions:
        estimator, extra = candidates[version]
        estimator.fit(X_train, y_train)
        extra.update(train_rows=int(len(y_train)), train_frauds=int(y_train.sum()), feedback_rows=n_fb)
        score = register(version, estimator, X_eval, y_eval, extra)
        first = first or (version, score)
    if not args.no_baseline and first:
        write_baseline(first[0], first[1], X_train, X_eval)


if __name__ == "__main__":
    main()
