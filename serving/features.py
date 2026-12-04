"""Ключевой входной признак + Population Stability Index (PSI).

Модуль общий для сервиса (serving/app.py пишет log_amount в лог предсказаний)
и для скриптов (train.py строит baseline-распределение, feedback_stats.py
считает дрейф). Одна реализация в одном месте = train и monitor гарантированно
бинят признак одинаково.
"""
from typing import Sequence  # тип "любая последовательность" (list, tuple, np.ndarray) для подсказок

import numpy as np  # векторные вычисления: бины, логарифмы, суммы

N_V = 28  # число анонимизированных PCA-компонент V1..V28 в датасете creditcard
KEY_FEATURE = "log_amount"  # имя признака, по которому меряем дрейф входа (ключ в логе и baseline)
PSI_FLAG_THRESHOLD = 0.2  # эмпирическое правило: <0.1 стабильно, 0.1-0.2 умеренно, >0.2 сдвиг -> flag


def log_amount(amount: float) -> float:
    """log(1 + amount): суммы транзакций с тяжёлым хвостом, бинить удобнее логарифм."""
    # max(..., 0.0) — защита от отрицательной суммы (log1p(<-1) дал бы NaN);
    # float(...) в конце — чтобы вернуть обычный Python float, а не np.float64 (сериализуется в JSON)
    return float(np.log1p(max(float(amount), 0.0)))


def to_vector(v: Sequence[float], amount: float) -> np.ndarray:
    """Вход модели: V1..V28, затем Amount, форма (1, 29) — одна строка-объект."""
    # list(v) + [amount] склеивает 28 компонент и сумму в 29 чисел (тот же порядок, что при обучении);
    # reshape(1, -1) делает из вектора матрицу из одной строки — sklearn ждёт 2D-вход
    return np.asarray(list(v) + [amount], dtype=float).reshape(1, -1)


def bin_proportions(values: Sequence[float], edges: Sequence[float]) -> list[float]:
    """Доля значений в каждом бине. `edges` — внутренние границы, поэтому бинов
    len(edges)+1, первый и последний открыты (-inf..edge0, edgeN..+inf)."""
    values = np.asarray(values, dtype=float)  # приводим вход к массиву float
    # searchsorted находит индекс бина для каждого значения; side="right" — значение,
    # равное границе, уходит в правый бин (как в np.digitize по умолчанию)
    idx = np.searchsorted(np.asarray(edges, dtype=float), values, side="right")
    # bincount считает, сколько значений попало в каждый индекс; minlength гарантирует,
    # что пустые бины в конце тоже будут (с нулём), длина всегда len(edges)+1
    counts = np.bincount(idx, minlength=len(edges) + 1).astype(float)
    # нормируем в доли; max(..., 1.0) защищает от деления на 0 при пустом входе
    return (counts / max(counts.sum(), 1.0)).tolist()


def psi(expected: Sequence[float], actual: Sequence[float], eps: float = 1e-4) -> float:
    """PSI = sum((a - e) * ln(a / e)); eps не даёт взять log(0) на пустых бинах."""
    e = np.clip(np.asarray(expected, dtype=float), eps, None)  # baseline-доли, нули подняты до eps
    a = np.clip(np.asarray(actual, dtype=float), eps, None)  # живые доли, нули подняты до eps
    # каждый член (a-e)*ln(a/e) >= 0 (знаки множителей совпадают), поэтому PSI >= 0,
    # и он равен 0 только при совпадении распределений
    return float(np.sum((a - e) * np.log(a / e)))
