"""make bench: латентность/пропускная способность живого сервиса на фиксированной выборке.

Пишет metrics/benchmark.csv. Только стандартная библиотека — запускается везде,
откуда доступен стек. Трафик бенча попадает в лог предсказаний как обычные
запросы (это настоящий инференс), поэтому запускайте его до симуляции дрейфа.
"""
import csv  # запись benchmark.csv
import json  # тело запросов, baseline.json
import os  # SERVICE_URL из окружения
import statistics  # медиана
import sys  # sys.exit, sys.path
import time  # perf_counter/monotonic для замеров
import urllib.request  # HTTP-клиент без внешних зависимостей
from pathlib import Path  # пути

ROOT = Path(__file__).resolve().parent.parent  # корень репозитория
sys.path.insert(0, str(ROOT))  # чтобы импортировать serving.*
from serving.jsonl import read_jsonl  # noqa: E402  # чтение eval.jsonl

BASE = os.getenv("SERVICE_URL", "http://localhost:8000")  # адрес сервиса, можно переопределить
N_REQUESTS = 200  # фиксированное число запросов -> сравнимые прогоны


def post(url: str, payload: dict, timeout: float = 10) -> None:
    # собираем POST с JSON-телом
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # отправляем; не-2xx бросит HTTPError
        resp.read()  # дочитываем ответ — время включает полную передачу


def wait_healthy(deadline_s: float = 120) -> None:
    """Контейнер может ещё стартовать (под эмуляцией arm64 это медленно)."""
    end = time.monotonic() + deadline_s  # крайний срок ожидания
    while True:  # опрашиваем /health до успеха или таймаута
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=5) as resp:  # пробуем /health
                if resp.status == 200:  # сервис готов
                    return
        except OSError:  # соединение отклонено/сброшено — сервис ещё не поднялся
            pass
        if time.monotonic() > end:  # ждали слишком долго — выходим с понятной ошибкой
            raise SystemExit(f"service at {BASE} not healthy after {deadline_s}s")
        time.sleep(2)  # пауза между попытками


def main() -> int:
    wait_healthy()  # не начинаем замеры, пока сервис не готов
    baseline = json.loads((ROOT / "metrics" / "baseline.json").read_text())  # оттуда имя модели/версия/eval_set
    rows = list(read_jsonl(ROOT / baseline["eval_set"]))[:50]  # фиксированные первые 50 строк eval
    url = f"{BASE}/infer/{baseline['model']}/{baseline['version']}"  # /infer/fraud/1.0.0
    post(url, {"v": rows[0]["v"], "amount": rows[0]["amount"]}, timeout=120)  # прогрев, не замеряется
    latencies = []  # время каждого запроса, мс
    start = time.perf_counter()  # старт общего замера
    for i in range(N_REQUESTS):  # последовательные запросы (одно соединение за раз)
        t0 = time.perf_counter()  # старт одного запроса
        row = rows[i % len(rows)]  # циклически по 50 строкам
        post(url, {"v": row["v"], "amount": row["amount"]})  # сам запрос
        latencies.append((time.perf_counter() - t0) * 1000)  # секунды -> миллисекунды
    wall = time.perf_counter() - start  # общее время
    latencies.sort()  # сортировка для перцентилей
    summary = {
        "requests": N_REQUESTS,  # сколько запросов
        "throughput_rps": round(N_REQUESTS / wall, 1),  # запросов в секунду
        "p50_ms": round(statistics.median(latencies), 2),  # медиана
        "p95_ms": round(latencies[int(0.95 * len(latencies)) - 1], 2),  # 95-й перцентиль (190-й из 200)
        "max_ms": round(latencies[-1], 2),  # худший запрос
    }
    (ROOT / "metrics").mkdir(exist_ok=True)  # папка для результата
    with open(ROOT / "metrics" / "benchmark.csv", "w", newline="") as f:  # newline="" — без пустых строк на Windows
        writer = csv.DictWriter(f, fieldnames=list(summary))  # колонки = ключи summary
        writer.writeheader()  # строка заголовков
        writer.writerow(summary)  # строка значений
    print(summary)  # вывод в консоль
    return 0  # успех


if __name__ == "__main__":
    sys.exit(main())  # код выхода оболочке
