"""Юнит-тесты чистых функций: gate, PSI, сводка feedback, дрейф, JSONL, реестр."""
import json  # проверка содержимого файла

import pytest  # parametrize, approx, raises

from eval import gate_passes, regression  # gate регрессии (scripts/eval.py)
from feedback_stats import MIN_DRIFT_SAMPLES, drift_report, summarise_feedback  # monitor (scripts/feedback_stats.py)
from serving.features import bin_proportions, log_amount, psi  # признаки и PSI
from serving.jsonl import append_jsonl, read_jsonl  # append-only лог
from serving.registry import ModelRegistry, RegistryError, semver_key  # реестр


# --- gate регрессии ----------------------------------------------------------
@pytest.mark.parametrize("direction,base,cur,passes", [
    ("higher_better", 0.9, 0.82, True),    # -8.9 %: в пределах лимита
    ("higher_better", 0.9, 0.80, False),   # -11 %: регрессия
    ("higher_better", 0.9, 0.99, True),    # улучшение не валит никогда
    ("lower_better", 10.0, 10.9, True),    # MAE +9 %: в пределах
    ("lower_better", 10.0, 11.5, False),   # MAE +15 %: регрессия
    ("lower_better", 10.0, 5.0, True),     # MAE упала: лучшая модель обязана пройти
])
def test_gate_is_direction_aware(direction, base, cur, passes):
    assert gate_passes(regression(base, cur, direction)) is passes  # итог gate совпадает с ожиданием


def test_regression_rejects_unknown_direction():
    with pytest.raises(ValueError):  # опечатка в direction — ошибка, а не молчаливый PASS
        regression(1, 1, "sideways")


# --- PSI ---------------------------------------------------------------------
def test_psi_zero_for_identical_and_positive_for_shift():
    p = [0.25, 0.25, 0.25, 0.25]  # равномерное распределение
    assert psi(p, p) == pytest.approx(0.0)  # одинаковые распределения -> 0
    assert psi(p, [0.7, 0.1, 0.1, 0.1]) > 0.2  # сильный сдвиг -> выше порога flag


def test_bin_proportions_open_ended_and_sums_to_one():
    props = bin_proportions([-5, 0.5, 1.5, 99], [0, 1])  # границы 0 и 1 -> 3 бина
    assert props == [0.25, 0.25, 0.5]  # -5 в (-inf,0); 0.5 в [0,1); 1.5 и 99 в [1,+inf)


def test_log_amount_clamps_negative():
    assert log_amount(-3) == 0.0 and log_amount(0) == 0.0  # отрицательная сумма не даёт NaN


# --- сводка feedback ---------------------------------------------------------
def test_summarise_feedback_counts_corrections_only():
    fb = [{"predicted": "legit", "correct": "fraud"}, {"predicted": "legit", "correct": "fraud"},
          {"predicted": "fraud", "correct": "legit"}, {"predicted": "fraud", "correct": "fraud"}]  # 3 исправления + 1 подтверждение
    s = summarise_feedback(fb)  # сводка
    assert s["feedback_entries"] == 4 and s["corrections"] == 3 and s["correction_rate"] == 0.75  # счётчики
    assert s["corrected_transitions"] == {"legit->fraud": 2, "fraud->legit": 1}  # подтверждение не попало
    assert s["corrected_to"] == {"fraud": 2, "legit": 1}  # куда исправляли


def test_summarise_feedback_empty():
    assert summarise_feedback([])["correction_rate"] is None  # нет feedback — нет доли (не делим на 0)


def _baseline():
    # мини-baseline: 3 границы -> 4 равных бина
    return {"feature_distribution": {"feature": "log_amount", "bin_edges": [1.0, 2.0, 3.0],
                                     "proportions": [0.25] * 4, "n": 1000}}


def test_drift_insufficient_data():
    assert drift_report([{"log_amount": 1.5}] * 5, _baseline())["status"] == "insufficient_data"  # 5 < 100 строк


def test_drift_passes_on_same_and_flags_on_shift():
    same = [{"log_amount": x} for x in [0.5, 1.5, 2.5, 3.5] * (MIN_DRIFT_SAMPLES // 4)]  # по 25 % в каждом бине
    shifted = [{"log_amount": 3.5}] * MIN_DRIFT_SAMPLES  # всё в последнем бине
    assert drift_report(same, _baseline())["status"] == "pass"  # то же распределение
    assert drift_report(shifted, _baseline())["status"] == "flag"  # сдвиг пойман


# --- jsonl -------------------------------------------------------------------
def test_append_jsonl_recovers_from_torn_line(tmp_path):
    p = tmp_path / "log.jsonl"  # временный лог
    append_jsonl(p, {"a": 1})  # нормальная запись
    with open(p, "ab") as f:
        f.write(b'{"torn":')  # имитация крэша посреди записи
    append_jsonl(p, {"b": 2})  # следующая запись после "перезапуска"
    assert list(read_jsonl(p)) == [{"a": 1}, {"b": 2}]  # обрывок пропущен, новая запись не склеилась
    assert p.read_text().startswith(json.dumps({"a": 1}, separators=(",", ":")))  # первая запись не тронута


# --- реестр ------------------------------------------------------------------
def test_semver_ordering():
    assert semver_key("1.10.0") > semver_key("1.9.9")  # числовое, а не строковое сравнение
    with pytest.raises(RegistryError):
        semver_key("1.0")  # не semver


def test_registry_default_active_is_highest(tmp_path):
    for v in ("1.0.0", "1.2.0", "1.10.0"):  # три фиктивные версии
        d = tmp_path / "m" / v
        d.mkdir(parents=True)
        (d / "meta.json").write_text("{}")  # meta.json достаточно, чтобы версия считалась зарегистрированной
    assert ModelRegistry(tmp_path).active_version("m") == "1.10.0"  # по умолчанию активна наибольшая semver
