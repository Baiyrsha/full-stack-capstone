"""make monitor: сводка исправлений + проверка дрейфа входного распределения.

Пишет metrics/feedback_stats.json (сводка feedback + блок дрейфа) и
metrics/drift.json (только дрейф).

Feedback — канал исправлений, смещённый в сторону ошибок, поэтому correction_rate
НЕ является оценкой accuracy. Сигнал для переобучения — *что именно* исправляют:
переходы predicted -> correct и метки, в которые/из которых исправляют.

Дрейф: PSI ключевого признака (log_amount) в logs/predictions.jsonl против
обучающего распределения из metrics/baseline.json. Это независимо от gate
регрессии, который смотрит только на метрику на замороженном eval-наборе.
"""
import json  # чтение baseline, запись отчётов
import os  # пути логов из окружения
import sys  # sys.exit, sys.path
from collections import Counter  # подсчёт частот переходов/меток
from pathlib import Path  # пути

ROOT = Path(__file__).resolve().parent.parent  # корень репозитория
sys.path.insert(0, str(ROOT))  # чтобы импортировать serving.*
from serving.features import KEY_FEATURE, PSI_FLAG_THRESHOLD, bin_proportions, psi  # noqa: E402  # те же бины/PSI, что в train
from serving.jsonl import read_jsonl  # noqa: E402  # устойчивое к обрывкам чтение логов

MIN_DRIFT_SAMPLES = 100  # PSI на меньшем числе строк — шум, а не сигнал
DRIFT_WINDOW = 1000      # сравниваем только последние предсказания, чтобы старый трафик не маскировал новый сдвиг


def summarise_feedback(entries: list[dict]) -> dict:
    # исправления — записи, где модель ошиблась по мнению пользователя
    corrections = [e for e in entries if e.get("predicted") != e.get("correct")]
    n = len(entries)  # всего записей feedback (исправления + подтверждения)
    return {
        "feedback_entries": n,  # сколько feedback пришло
        "corrections": len(corrections),  # из них исправлений
        "correction_rate": round(len(corrections) / n, 4) if n else None,  # доля исправлений; None, если feedback нет
        # главный сигнал: направление ошибок, напр. {"fraud->legit": 30} = много ложных тревог
        "corrected_transitions": dict(Counter(f"{e['predicted']}->{e['correct']}" for e in corrections)),
        "corrected_to": dict(Counter(e["correct"] for e in corrections)),  # в какую метку исправляли
        "corrected_from": dict(Counter(e["predicted"] for e in corrections)),  # какую метку исправляли
        "note": "correction_rate is over feedback entries only; users report errors far more than "
                "confirmations, so it is not model accuracy.",  # напоминание, как НЕ читать correction_rate
    }


def drift_report(predictions: list[dict], baseline: dict, window: int = DRIFT_WINDOW) -> dict:
    dist = baseline["feature_distribution"]  # бины и доли обучающей выборки (записаны train.py)
    # значения признака из последних `window` предсказаний (старые строки отбрасываются)
    values = [p[KEY_FEATURE] for p in predictions if KEY_FEATURE in p][-window:]
    report = {"feature": dist["feature"], "window": window, "n_live": len(values), "n_baseline": dist["n"],
              "threshold": PSI_FLAG_THRESHOLD, "min_samples": MIN_DRIFT_SAMPLES}  # общие поля отчёта
    if len(values) < MIN_DRIFT_SAMPLES:  # слишком мало данных — честно говорим "не знаю"
        return {**report, "psi": None, "status": "insufficient_data"}
    live = bin_proportions(values, dist["bin_edges"])  # бинируем живые данные ТЕМИ ЖЕ границами, что baseline
    value = psi(dist["proportions"], live)  # PSI baseline vs live
    return {**report, "psi": round(value, 4), "status": "flag" if value > PSI_FLAG_THRESHOLD else "pass",
            "live_proportions": [round(p, 4) for p in live]}  # доли по бинам — видно, куда сместилось


def main() -> int:
    # пути можно переопределить env (как в сервисе); по умолчанию — файлы в корне репозитория
    feedback = list(read_jsonl(Path(os.getenv("FEEDBACK_LOG", ROOT / "feedback.jsonl"))))
    predictions = list(read_jsonl(Path(os.getenv("PREDICTIONS_LOG", ROOT / "logs" / "predictions.jsonl"))))
    baseline = json.loads((ROOT / "metrics" / "baseline.json").read_text())  # baseline-распределение признака

    drift = drift_report(predictions, baseline)  # дрейф входа
    stats = {**summarise_feedback(feedback), "predictions_logged": len(predictions), "input_drift": drift}  # общий отчёт

    out = ROOT / "metrics"  # папка отчётов
    out.mkdir(exist_ok=True)  # на чистом клоне её может не быть
    (out / "feedback_stats.json").write_text(json.dumps(stats, indent=2) + "\n")  # полный отчёт
    (out / "drift.json").write_text(json.dumps(drift, indent=2) + "\n")  # только дрейф
    print(json.dumps(stats, indent=2))  # вывод в консоль
    return 0  # monitor — отчёт, а не gate: всегда 0 (решение о retrain принимает человек)


if __name__ == "__main__":
    sys.exit(main())  # код выхода оболочке
