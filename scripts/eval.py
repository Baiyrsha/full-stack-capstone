"""make eval: пересчитать метрику на замороженном eval-наборе и проверить регрессию.

Gate учитывает направление метрики: падает только *ухудшение* сверх порога,
улучшение не валит никогда. Код выхода 1 = gate не пройден (CI/make остановятся).
"""
import argparse  # аргументы командной строки (--degrade, --version)
import json  # чтение baseline.json, запись eval.json
import sys  # sys.exit с кодом, sys.path
from pathlib import Path  # пути

import numpy as np  # матрица признаков, шум для --degrade
from sklearn.metrics import average_precision_score  # метрика: AP = площадь под PR-кривой

ROOT = Path(__file__).resolve().parent.parent  # корень репозитория (scripts/..)
sys.path.insert(0, str(ROOT))  # чтобы `import serving...` работал при запуске `python scripts/eval.py`
from serving.jsonl import read_jsonl  # noqa: E402  # чтение eval.jsonl
from serving.registry import ModelRegistry  # noqa: E402  # тот же реестр, что и в сервисе

THRESHOLD = 0.10  # допустимая относительная регрессия: 10 %


def regression(baseline: float, current: float, direction: str) -> float:
    """Относительная регрессия; положительная = хуже, отрицательная = лучше."""
    if direction == "higher_better":  # AP, F1, accuracy: падение значения — плохо
        return (baseline - current) / baseline  # метрика упала -> число > 0
    if direction == "lower_better":  # MAE, RMSE: рост значения — плохо
        return (current - baseline) / baseline  # метрика выросла -> число > 0
    raise ValueError(f"unknown direction {direction!r}")  # опечатка в baseline.json не должна молча пройти


def gate_passes(reg: float, threshold: float = THRESHOLD) -> bool:
    # проходит, если ухудшение не больше 10 %; любое улучшение (reg < 0) проходит всегда
    return reg <= threshold


def compute_metric(model, rows: list[dict], degrade: float = 0.0, seed: int = 42) -> float:
    """Average precision (PR-AUC) fraud-скора на eval-строках.
    `degrade` заменяет такую долю скоров случайным шумом (только чтобы доказать,
    что gate умеет падать)."""
    X = np.array([list(r["v"]) + [r["amount"]] for r in rows], dtype=float)  # (n, 29): V1..V28 + Amount
    y_true = np.array([int(r["label"]) for r in rows])  # истинные метки 0/1
    scores = model.score(X)  # P(fraud) для всех строк одним вызовом
    if degrade > 0:  # режим порчи модели
        rng = np.random.default_rng(seed)  # фиксированный seed -> порча тоже воспроизводима
        mask = rng.random(len(scores)) < degrade  # какие строки испортить
        scores = scores.copy()  # не портим исходный массив
        scores[mask] = rng.random(int(mask.sum()))  # заменяем скоры равномерным шумом
    return float(average_precision_score(y_true, scores))  # AP в [0, 1], детерминирован для фикс. данных


def main() -> int:
    ap = argparse.ArgumentParser()  # парсер аргументов
    ap.add_argument("--degrade", type=float, default=0.0, help="randomise this share of predictions (gate test)")
    ap.add_argument("--version", default=None, help="model version to evaluate (default: baseline's)")
    args = ap.parse_args()  # разбираем argv

    baseline = json.loads((ROOT / "metrics" / "baseline.json").read_text())  # записанный baseline
    version = args.version or baseline["version"]  # по умолчанию проверяем версию baseline (1.0.0)
    rows = list(read_jsonl(ROOT / baseline["eval_set"]))  # тот же замороженный eval-набор
    model = ModelRegistry(ROOT / "models").load(baseline["model"], version)  # загрузка модели

    value = round(compute_metric(model, rows, args.degrade, baseline["seed"]), 4)  # текущая метрика
    reg = regression(baseline["value"], value, baseline["direction"])  # регрессия с учётом направления
    passed = gate_passes(reg)  # итог gate
    result = {  # всё, что нужно аудитору, в одном файле
        "metric": baseline["metric"], "direction": baseline["direction"],
        "value": value, "baseline_value": baseline["value"],
        "regression": round(reg, 4), "threshold": THRESHOLD, "passed": passed,
        "n": len(rows), "model": baseline["model"], "version": version, "degrade": args.degrade,
    }
    (ROOT / "metrics").mkdir(exist_ok=True)  # на случай чистого клона без metrics/
    (ROOT / "metrics" / "eval.json").write_text(json.dumps(result, indent=2) + "\n")  # пишем metrics/eval.json
    print(json.dumps(result))  # машиночитаемый вывод
    print(f"regression gate: {'PASS' if passed else 'FAIL'} (regression {reg:+.4f}, limit {THRESHOLD})")  # человекочитаемый
    return 0 if passed else 1  # код выхода: 1 остановит make / CI


if __name__ == "__main__":
    sys.exit(main())  # передаём код выхода оболочке
