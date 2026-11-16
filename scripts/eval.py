"""make eval: recompute the metric on the frozen eval set and gate on regression.

Direction-aware: only a *worse* result beyond the threshold fails; an
improvement never does.  Exit code 1 = regression gate failed.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from serving.jsonl import read_jsonl  # noqa: E402
from serving.registry import ModelRegistry  # noqa: E402

THRESHOLD = 0.10


def regression(baseline: float, current: float, direction: str) -> float:
    """Relative regression; positive = worse, negative = better."""
    if direction == "higher_better":
        return (baseline - current) / baseline
    if direction == "lower_better":
        return (current - baseline) / baseline
    raise ValueError(f"unknown direction {direction!r}")


def gate_passes(reg: float, threshold: float = THRESHOLD) -> bool:
    return reg <= threshold


def compute_metric(model, rows: list[dict], degrade: float = 0.0, seed: int = 42) -> float:
    """Average precision (PR-AUC) of the fraud score on the eval rows.
    `degrade` replaces that share of scores with random noise (used only to
    prove the gate can fail)."""
    X = np.array([list(r["v"]) + [r["amount"]] for r in rows], dtype=float)
    y_true = np.array([int(r["label"]) for r in rows])
    scores = model.score(X)
    if degrade > 0:
        rng = np.random.default_rng(seed)
        mask = rng.random(len(scores)) < degrade
        scores = scores.copy()
        scores[mask] = rng.random(int(mask.sum()))
    return float(average_precision_score(y_true, scores))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--degrade", type=float, default=0.0, help="randomise this share of predictions (gate test)")
    ap.add_argument("--version", default=None, help="model version to evaluate (default: baseline's)")
    args = ap.parse_args()

    baseline = json.loads((ROOT / "metrics" / "baseline.json").read_text())
    version = args.version or baseline["version"]
    rows = list(read_jsonl(ROOT / baseline["eval_set"]))
    model = ModelRegistry(ROOT / "models").load(baseline["model"], version)

    value = round(compute_metric(model, rows, args.degrade, baseline["seed"]), 4)
    reg = regression(baseline["value"], value, baseline["direction"])
    passed = gate_passes(reg)
    result = {
        "metric": baseline["metric"], "direction": baseline["direction"],
        "value": value, "baseline_value": baseline["value"],
        "regression": round(reg, 4), "threshold": THRESHOLD, "passed": passed,
        "n": len(rows), "model": baseline["model"], "version": version, "degrade": args.degrade,
    }
    (ROOT / "metrics").mkdir(exist_ok=True)
    (ROOT / "metrics" / "eval.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    print(f"regression gate: {'PASS' if passed else 'FAIL'} (regression {reg:+.4f}, limit {THRESHOLD})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
