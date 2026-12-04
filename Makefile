# Канонические цели платформы P1 + цели капстоуна (eval / bench / monitor / retrain).

# python3 на macOS/Linux; если его нет (Windows, некоторые venv) — python
PYTHON ?= $(shell command -v python3 >/dev/null 2>&1 && python3 -c "" >/dev/null 2>&1 && echo python3 || echo python)

# цели — не файлы: make всегда выполняет их, даже если есть файл с таким именем
.PHONY: build run down logs eval bench monitor test retrain clean

# собрать образ сервиса (linux/arm64 задан в docker-compose.yml и Dockerfile)
build:
	docker compose build

# сначала touch: отсутствующий файл для bind-mount Docker создал бы как ДИРЕКТОРИЮ
run:
	mkdir -p logs
	touch feedback.jsonl logs/predictions.jsonl
	docker compose up -d --build

# остановить стек (тома с данными Prometheus/Grafana сохраняются)
down:
	docker compose down

# хвост логов сервиса в реальном времени
logs:
	docker compose logs -f --tail=100 service

# пересчитать AP на data/eval.jsonl; код выхода != 0, если метрика ухудшилась > 10 % (с учётом направления)
eval:
	$(PYTHON) scripts/eval.py

# латентность / пропускная способность живого сервиса -> metrics/benchmark.csv
bench:
	$(PYTHON) scripts/bench.py

# сводка feedback (correction_rate, исправляемые классы) + дрейф входа (PSI) -> metrics/feedback_stats.json
monitor:
	$(PYTHON) scripts/feedback_stats.py

# юнит- и API-тесты
test:
	$(PYTHON) -m pytest -q

# distinction: retrain по feedback -> регистрация NEW_VERSION -> активация, только если gate пройден
# использование: make retrain NEW_VERSION=1.2.0
# каждая строка рецепта — отдельная команда; если eval вернёт 1, make остановится и curl не выполнится
retrain:
	@test -n "$(NEW_VERSION)" || (echo "usage: make retrain NEW_VERSION=x.y.z" && exit 2)
	$(PYTHON) scripts/train.py --feedback --new-version $(NEW_VERSION)
	$(PYTHON) scripts/eval.py --version $(NEW_VERSION)
	curl -fsS -X POST http://localhost:8000/models/activate/fraud/$(NEW_VERSION)

# остановить стек вместе с томами (-v) и удалить сгенерированные артефакты
clean:
	docker compose down -v
	rm -rf metrics/eval.json metrics/benchmark.csv metrics/feedback_stats.json metrics/drift.json \
	       logs/predictions.jsonl .pytest_tmp
