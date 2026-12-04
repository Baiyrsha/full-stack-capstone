"""Сервис скоринга мошеннических транзакций на платформе P1.

Канонические эндпоинты: GET /health, GET /models, POST /infer/{name}/{version},
GET /metrics, POST /models/activate/{name}/{version}.
Добавка капстоуна: POST /feedback (исправление, привязанное к залогированному предсказанию).
"""
import math  # math.isfinite — проверка, что модель не вернула NaN/inf
import os  # переменные окружения (пути задаются в docker-compose.yml)
import time  # perf_counter — замер латентности инференса
import uuid  # генерация уникального prediction_id
from contextlib import asynccontextmanager  # lifespan-хук FastAPI (код на старте/остановке)
from datetime import datetime, timezone  # timestamp записей в UTC
from pathlib import Path  # пути к логам и моделям
from typing import Optional  # параметры, которые могут быть None

from fastapi import FastAPI, HTTPException, Request, Response  # веб-фреймворк
# клиент Prometheus: свой реестр метрик, счётчики, гистограмма, сериализация в текстовый формат
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field  # схемы и валидация тела запроса

from serving.features import KEY_FEATURE, N_V, log_amount, to_vector  # признаки (общие с train/monitor)
from serving.jsonl import append_jsonl, read_jsonl  # append-only логи
from serving.registry import ModelNotFound, ModelRegistry, RegistryError  # реестр моделей

ROOT = Path(__file__).resolve().parent.parent  # корень репозитория (serving/..), дефолт для путей


class InferRequest(BaseModel):
    # ровно 28 чисел; иначе FastAPI сам вернёт 422 ещё до вызова модели
    v: list[float] = Field(min_length=N_V, max_length=N_V, description="PCA components V1..V28")
    # сумма >= 0, NaN и бесконечность запрещены
    amount: float = Field(ge=0, allow_inf_nan=False, description="transaction amount")


class FeedbackRequest(BaseModel):
    prediction_id: str = Field(min_length=1, max_length=64)  # id из ответа /infer (uuid4.hex = 32 символа)
    predicted: str = Field(min_length=1, max_length=32)  # что вернула модель
    correct: str = Field(min_length=1, max_length=32)  # правильная метка от аналитика
    note: Optional[str] = Field(default=None, max_length=500)  # необязательный комментарий, длина ограничена


def now_iso() -> str:
    # текущее время UTC в ISO-8601 с миллисекундами, напр. 2026-12-04T10:07:27.882+00:00
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def make_prediction_record(prediction_id: str, req: InferRequest, name: str, version: str,
                           label: str, score: float) -> dict:
    """Одна строка logs/predictions.jsonl. Вход храним целиком: дрейфу нужен
    ключевой признак, а переобучению по feedback нужны все признаки."""
    return {
        "prediction_id": prediction_id,  # ключ, по которому /feedback найдёт эту запись
        "ts": now_iso(),  # когда сделано предсказание
        "model": name, "version": version,  # какая модель/версия отвечала (нужно для feedback и аудита)
        "input": {"v": req.v, "amount": req.amount},  # сырой вход — train.py --feedback использует его
        KEY_FEATURE: round(log_amount(req.amount), 6),  # готовый log_amount — feedback_stats считает по нему PSI
        "prediction": label, "score": round(score, 6),  # результат модели
    }


def find_prediction(pred_log: Path, prediction_id: str) -> Optional[dict]:
    """Последняя строка лога с этим id или None."""
    found = None  # пока ничего не нашли
    for rec in read_jsonl(pred_log):  # линейный проход по логу, O(n) — ограничение описано в MODEL_CARD
        if rec.get("prediction_id") == prediction_id:  # совпал id
            found = rec  # запоминаем (берём последнее вхождение)
    return found


def validate_feedback(fb: FeedbackRequest, pred: Optional[dict], labels: set[str]) -> None:
    """Бросает HTTPException(4xx), если feedback не согласуется с реальным предсказанием."""
    if pred is None:  # такого prediction_id в логе нет — feedback ни к чему не привязан
        raise HTTPException(404, f"unknown prediction_id {fb.prediction_id!r}")
    if fb.predicted != pred["prediction"]:  # клиент утверждает, что модель сказала не то, что она сказала
        raise HTTPException(409, f"predicted={fb.predicted!r} does not match the logged prediction {pred['prediction']!r}")
    if fb.correct not in labels:  # исправление должно быть меткой этой модели (legit/fraud)
        raise HTTPException(422, f"correct must be one of {sorted(labels)}")


def create_app(models_dir: Optional[Path] = None, pred_log: Optional[Path] = None,
               feedback_log: Optional[Path] = None) -> FastAPI:
    # Фабрика приложения: тесты передают временные пути, прод берёт их из env (docker-compose.yml).
    models_dir = Path(models_dir or os.getenv("MODELS_DIR", ROOT / "models"))  # где лежит реестр
    pred_log = Path(pred_log or os.getenv("PREDICTIONS_LOG", ROOT / "logs" / "predictions.jsonl"))  # лог /infer
    feedback_log = Path(feedback_log or os.getenv("FEEDBACK_LOG", ROOT / "feedback.jsonl"))  # лог /feedback

    registry = ModelRegistry(models_dir)  # реестр моделей этого приложения
    prom = CollectorRegistry()  # свой реестр метрик: тесты создают много app, глобальный дал бы "duplicate metric"
    # Счётчик всех HTTP-запросов; Prometheus добавит суффикс -> http_requests_total
    http_total = Counter("http_requests", "HTTP requests", ["method", "path", "status"], registry=prom)
    # Счётчик предсказаний по модели/версии/метке -> infer_requests_total (доля fraud — доменная метрика)
    infer_total = Counter("infer_requests", "Predictions served", ["model", "version", "prediction"], registry=prom)
    # Гистограмма времени самого model.score (без сети/JSON) -> infer_latency_seconds_bucket/sum/count
    infer_latency = Histogram("infer_latency_seconds", "Inference latency", ["model", "version"], registry=prom)
    # Принятые feedback-записи -> feedback_total (без меток, поэтому виден в /metrics сразу со значением 0)
    feedback_total = Counter("feedback", "Feedback entries accepted", registry=prom)
    # Из них — реальные исправления (predicted != correct) -> feedback_corrections_total (на нём алерт)
    corrections_total = Counter("feedback_corrections", "Feedback entries where predicted != correct", registry=prom)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # грузим активную версию каждой модели на старте, чтобы первый запрос не был "холодным"
        for name in registry.names():  # все модели в models/
            try:
                registry.load(name, "active")  # загрузить и положить в кеш
            except RegistryError:
                pass  # битая модель не должна ронять /health; /infer сам сообщит об ошибке
        yield  # здесь приложение работает; после yield был бы код остановки (не нужен)

    app = FastAPI(title="fraud-scoring", version="1.0.0", lifespan=lifespan)  # само приложение
    app.state.registry = registry  # доступ к реестру извне (удобно в отладке/тестах)

    @app.middleware("http")
    async def count_requests(request: Request, call_next):
        response = await call_next(request)  # сначала обрабатываем запрос
        route = request.scope.get("route")  # сматченный маршрут (None, если 404 по пути)
        path = route.path if route else "unmatched"  # шаблон, не сырой URL: число значений метки ограничено
        http_total.labels(request.method, path, str(response.status_code)).inc()  # +1 запрос
        return response  # отдаём ответ клиенту без изменений

    @app.get("/health")
    def health():
        return {"status": "ok"}  # liveness: процесс жив и отвечает (используется Docker HEALTHCHECK)

    @app.get("/models")
    def models():
        return {"models": registry.list_models()}  # все версии + флаг active + метрики из meta.json

    @app.post("/models/activate/{name}/{version}")
    def activate(name: str, version: str):
        try:
            registry.activate(name, version)  # переключение версии в рантайме, без рестарта
        except ModelNotFound as e:  # такой версии нет
            raise HTTPException(404, str(e))
        except RegistryError as e:  # версия есть, но не загружается
            raise HTTPException(500, str(e))
        return {"name": name, "active": version}  # подтверждение

    @app.post("/infer/{name}/{version}")
    def infer(name: str, version: str, req: InferRequest):  # req уже провалидирован pydantic
        try:
            version = registry.resolve(name, version)  # "active" -> конкретная версия (её и залогируем)
            model = registry.load(name, version)  # из кеша или с диска
        except ModelNotFound as e:  # неизвестная модель/версия или попытка path traversal
            raise HTTPException(404, str(e))
        except RegistryError as e:  # битый артефакт
            raise HTTPException(500, str(e))
        t0 = time.perf_counter()  # старт замера
        score = float(model.score(to_vector(req.v, req.amount))[0])  # P(fraud) для единственной строки
        infer_latency.labels(name, version).observe(time.perf_counter() - t0)  # записываем время в гистограмму
        if not math.isfinite(score):  # модель выдала NaN/inf — не отдаём мусор и не логируем его
            raise HTTPException(422, "model returned a non-finite score")
        label = model.label_for(score)  # порог -> "fraud"/"legit"
        prediction_id = uuid.uuid4().hex  # случайный 128-битный id, коллизии практически исключены
        # СНАЧАЛА пишем в лог, потом отвечаем: любой выданный клиенту id гарантированно есть в логе
        append_jsonl(pred_log, make_prediction_record(prediction_id, req, name, version, label, score))
        infer_total.labels(name, version, label).inc()  # +1 предсказание с этой меткой
        return {"prediction_id": prediction_id, "model": name, "version": version,
                "prediction": label, "score": round(score, 6)}  # ответ клиенту

    @app.post("/feedback")
    def feedback(fb: FeedbackRequest):  # fb уже провалидирован pydantic
        pred = find_prediction(pred_log, fb.prediction_id)  # ищем исходное предсказание в логе
        labels = set()  # допустимые метки; пустое множество, если предсказания нет
        if pred is not None:  # предсказание нашлось — берём метки той модели, что его делала
            try:
                labels = set(registry.load(pred["model"], pred["version"]).labels.values())  # {"legit","fraud"}
            except RegistryError:  # версию удалили из реестра после предсказания
                raise HTTPException(409, "the model that made this prediction is no longer registered")
        validate_feedback(fb, pred, labels)  # 404 / 409 / 422 при несоответствии
        # запись feedback: модель и версию берём из лога, а не от клиента — им нельзя подменить
        record = {"ts": now_iso(), "prediction_id": fb.prediction_id, "model": pred["model"],
                  "version": pred["version"], "predicted": fb.predicted, "correct": fb.correct,
                  "note": fb.note}
        append_jsonl(feedback_log, record)  # только дописывание, файл никогда не переписывается
        feedback_total.inc()  # +1 принятый feedback (Prometheus видит поток исправлений)
        if fb.predicted != fb.correct:  # это именно исправление, а не подтверждение
            corrections_total.inc()  # +1 исправление
        return {"status": "recorded", "prediction_id": fb.prediction_id,
                "is_correction": fb.predicted != fb.correct}  # подтверждение клиенту

    @app.get("/metrics")
    def metrics():
        # текстовый формат экспозиции Prometheus (именно его скрейпит prometheus.yml)
        return Response(generate_latest(prom), media_type=CONTENT_TYPE_LATEST)

    return app  # готовое приложение


app = create_app()  # модульный объект для `uvicorn serving.app:app` (Dockerfile CMD)
