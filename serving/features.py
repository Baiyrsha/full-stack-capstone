"""Key input feature + Population Stability Index, shared by serving and scripts."""
from typing import Sequence

import numpy as np

N_V = 28  # anonymised PCA components V1..V28 of the creditcard dataset
KEY_FEATURE = "log_amount"
PSI_FLAG_THRESHOLD = 0.2  # rule of thumb: <0.1 stable, 0.1-0.2 moderate, >0.2 shift


def log_amount(amount: float) -> float:
    """log(1 + amount): transaction amounts are heavy-tailed, the log is what we bin."""
    return float(np.log1p(max(float(amount), 0.0)))


def to_vector(v: Sequence[float], amount: float) -> np.ndarray:
    """Model input: V1..V28 followed by Amount, shape (1, 29)."""
    return np.asarray(list(v) + [amount], dtype=float).reshape(1, -1)


def bin_proportions(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    """Share of values per bin. `edges` are the interior cut points, so
    len(edges)+1 bins, the first and last being open-ended."""
    values = np.asarray(values, dtype=float)
    idx = np.searchsorted(np.asarray(edges, dtype=float), values, side="right")
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    return (counts / max(counts.sum(), 1.0)).tolist()


def psi(expected: Sequence[float], actual: Sequence[float], eps: float = 1e-4) -> float:
    """PSI = sum((a - e) * ln(a / e)); eps avoids log(0) on empty bins."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))
