"""Общие фикстуры pytest: изолированное приложение и типовой вход."""
import sys  # sys.path
from pathlib import Path  # пути

import pytest  # фикстуры
from fastapi.testclient import TestClient  # HTTP-клиент поверх ASGI-приложения без запуска сервера

ROOT = Path(__file__).resolve().parent.parent  # корень репозитория
sys.path.insert(0, str(ROOT))  # `import serving...`
sys.path.insert(0, str(ROOT / "scripts"))  # `import eval`, `import feedback_stats` в юнит-тестах

from serving.app import create_app  # noqa: E402  # фабрика приложения


@pytest.fixture
def client(tmp_path):
    # реальные модели из models/, но логи во временной папке теста — тесты не пачкают репозиторий
    app = create_app(models_dir=ROOT / "models", pred_log=tmp_path / "predictions.jsonl",
                     feedback_log=tmp_path / "feedback.jsonl")
    c = TestClient(app)  # клиент для запросов к app
    # прикрепляем пути к клиенту, чтобы тесты могли читать логи
    c.pred_log, c.feedback_log = tmp_path / "predictions.jsonl", tmp_path / "feedback.jsonl"
    return c


@pytest.fixture
def payload():
    return {"v": [0.0] * 28, "amount": 12.5}  # валидный вход: 28 нулей и сумма 12.5
