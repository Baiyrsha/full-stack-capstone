"""Интеграционные тесты HTTP-API (канонические эндпоинты + /feedback)."""
import json  # разбор строк логов


def infer(client, payload, version="1.0.0"):
    # хелпер: успешный /infer, возвращает тело ответа
    r = client.post(f"/infer/fraud/{version}", json=payload)
    assert r.status_code == 200, r.text  # при ошибке покажет тело ответа
    return r.json()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}  # ровно канонический ответ


def test_models_lists_registered_versions(client):
    models = client.get("/models").json()["models"]  # список версий
    assert {(m["name"], m["version"]) for m in models} >= {("fraud", "1.0.0"), ("fraud", "1.1.0")}  # обе есть
    assert sum(m["active"] for m in models) == 1  # активна ровно одна версия


def test_infer_logs_prediction_and_returns_id(client, payload):
    body = infer(client, payload)  # одно предсказание
    assert body["prediction"] in {"legit", "fraud"}  # метка из словаря модели
    lines = [json.loads(x) for x in client.pred_log.read_text().splitlines()]  # лог предсказаний
    assert len(lines) == 1 and lines[0]["prediction_id"] == body["prediction_id"]  # id из ответа есть в логе
    assert lines[0]["input"]["amount"] == 12.5 and "log_amount" in lines[0]  # вход и признак дрейфа сохранены


def test_infer_rejects_bad_input(client):
    assert client.post("/infer/fraud/1.0.0", json={"v": [0.0] * 3, "amount": 1}).status_code == 422  # не 28 чисел
    assert client.post("/infer/fraud/1.0.0", json={"v": [0.0] * 28, "amount": -1}).status_code == 422  # сумма < 0


def test_infer_unknown_and_traversal(client, payload):
    assert client.post("/infer/fraud/9.9.9", json=payload).status_code == 404  # нет такой версии
    assert client.post("/infer/nope/1.0.0", json=payload).status_code == 404  # нет такой модели
    assert client.post("/infer/fraud/..%2F..", json=payload).status_code == 404  # попытка выйти из models/


def test_activate_switches_active_alias(client, payload):
    assert client.post("/models/activate/fraud/1.0.0").status_code == 200  # активируем 1.0.0
    assert infer(client, payload, "active")["version"] == "1.0.0"  # alias active указывает на неё
    assert client.post("/models/activate/fraud/1.1.0").status_code == 200  # переключаем
    assert infer(client, payload, "active")["version"] == "1.1.0"  # alias переключился без рестарта
    assert client.post("/models/activate/fraud/7.7.7").status_code == 404  # несуществующую — нельзя


def test_feedback_appends_linked_record(client, payload):
    pid = infer(client, payload)["prediction_id"]  # первое предсказание
    pred = infer(client, payload)  # второе предсказание не должно мешать поиску первого
    r = client.post("/feedback", json={"prediction_id": pid, "predicted": "legit", "correct": "fraud"})
    assert r.status_code == 200 and r.json()["is_correction"] is True  # принято, это исправление
    rows = [json.loads(x) for x in client.feedback_log.read_text().splitlines()]  # feedback.jsonl
    assert len(rows) == 1 and rows[0]["prediction_id"] == pid and rows[0]["correct"] == "fraud"  # ссылается на pid
    assert pred["prediction_id"] != pid  # id уникальны


def test_feedback_is_append_only(client, payload):
    pid = infer(client, payload)["prediction_id"]  # предсказание
    pred = "legit" if infer(client, payload)["prediction"] == "legit" else "fraud"  # фактическая метка модели
    for _ in range(2):  # два feedback на одно предсказание
        client.post("/feedback", json={"prediction_id": pid, "predicted": pred, "correct": "legit"})
    assert len(client.feedback_log.read_text().splitlines()) == 2  # обе строки на месте, ничего не перезаписано


def test_feedback_rejects_unknown_prediction(client):
    r = client.post("/feedback", json={"prediction_id": "nope", "predicted": "legit", "correct": "fraud"})
    assert r.status_code == 404  # id нет в логе
    assert not client.feedback_log.exists()  # и в feedback.jsonl ничего не записано


def test_feedback_rejects_mismatch_and_bad_label(client, payload):
    body = infer(client, payload)  # предсказание
    wrong = "fraud" if body["prediction"] == "legit" else "legit"  # метка, которую модель НЕ выдавала
    r = client.post("/feedback", json={"prediction_id": body["prediction_id"], "predicted": wrong, "correct": wrong})
    assert r.status_code == 409  # predicted не совпадает с логом
    r = client.post("/feedback", json={"prediction_id": body["prediction_id"],
                                       "predicted": body["prediction"], "correct": "banana"})
    assert r.status_code == 422  # неизвестная метка
    assert not client.feedback_log.exists()  # отклонённое не записывается


def test_metrics_exposes_feedback_total_from_start(client, payload):
    assert "feedback_total 0.0" in client.get("/metrics").text  # счётчик виден сразу (запрос Prometheus не пустой)
    body = infer(client, payload)  # предсказание
    client.post("/feedback", json={"prediction_id": body["prediction_id"],
                                   "predicted": body["prediction"], "correct": "fraud"})  # feedback
    text = client.get("/metrics").text  # снова метрики
    assert "feedback_total 1.0" in text and "infer_requests_total" in text  # счётчики выросли
