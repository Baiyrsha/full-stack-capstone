"""Отправляет строки eval в живой сервис — чтобы прогнать логирование, мониторинг и дрейф.

    python scripts/simulate.py --n 600            # случайные строки eval: дрейфа быть не должно
    python scripts/simulate.py --n 300 --shift 8  # Amount x8: дрейф должен быть помечен flag
    python scripts/simulate.py --n 50 --feedback  # ещё и сообщать об ошибках модели через /feedback
"""
import argparse  # аргументы командной строки
import json  # тела запросов/ответов
import os  # SERVICE_URL
import random  # воспроизводимая случайная выборка
import sys  # sys.exit, sys.path
import urllib.error  # noqa: F401  # HTTPError (бросается urlopen при 4xx/5xx)
import urllib.request  # HTTP-клиент без внешних зависимостей
from pathlib import Path  # пути

ROOT = Path(__file__).resolve().parent.parent  # корень репозитория
sys.path.insert(0, str(ROOT))  # чтобы импортировать serving.*
from serving.jsonl import read_jsonl  # noqa: E402  # чтение eval.jsonl

BASE = os.getenv("SERVICE_URL", "http://localhost:8000")  # адрес сервиса
LABELS = {0: "legit", 1: "fraud"}  # числовая метка датасета -> строковая метка сервиса


def post(path: str, payload: dict) -> dict:
    # POST с JSON-телом, возвращает распарсенный JSON-ответ
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:  # 30 с — запас на медленную эмуляцию
        return json.load(resp)


def main() -> int:
    ap = argparse.ArgumentParser()  # парсер
    ap.add_argument("--n", type=int, default=600)  # сколько запросов отправить
    ap.add_argument("--shift", type=float, default=1.0, help="multiply Amount to simulate input drift")
    ap.add_argument("--feedback", action="store_true", help="send a correction for every wrong prediction")
    ap.add_argument("--seed", type=int, default=7)  # seed выборки -> повторяемый прогон
    args = ap.parse_args()  # разбираем argv

    baseline = json.loads((ROOT / "metrics" / "baseline.json").read_text())  # модель/версия/eval_set
    rows = list(read_jsonl(ROOT / baseline["eval_set"]))  # строки с известной истинной меткой
    rng = random.Random(args.seed)  # свой генератор, не глобальный
    sample = rng.sample(rows, min(args.n, len(rows)))  # выборка без повторов
    url = f"/infer/{baseline['model']}/{baseline['version']}"  # /infer/fraud/1.0.0
    wrong = 0  # сколько исправлений отправлено
    for row in sample:  # по каждой строке
        out = post(url, {"v": row["v"], "amount": row["amount"] * args.shift})  # инференс (с возможным сдвигом суммы)
        truth = LABELS[int(row["label"])]  # истинная метка строки
        if args.feedback and out["prediction"] != truth:  # модель ошиблась — "аналитик" это сообщает
            # как настоящий пользователь, сообщаем только об ошибках (поэтому correction_rate = 1.0)
            post("/feedback", {"prediction_id": out["prediction_id"], "predicted": out["prediction"], "correct": truth})
            wrong += 1  # +1 исправление
    print(f"sent {len(sample)} requests (shift x{args.shift}); corrections sent: {wrong}")  # итог
    return 0  # успех


if __name__ == "__main__":
    sys.exit(main())  # код выхода оболочке
