# Базовый образ: slim-Python. Платформа linux/arm64 (Apple Silicon iMac) задаётся снаружи:
# `platform: linux/arm64` в docker-compose.yml и `platforms: linux/arm64` в CI.
# Константа в FROM --platform даёт предупреждение BuildKit FromPlatformFlagConstDisallowed.
FROM python:3.11-slim

# не писать .pyc; не буферизовать stdout -> логи сразу видны в `make logs`
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# рабочая папка внутри контейнера
WORKDIR /app

# сначала только requirements: слой с зависимостями кешируется и не пересобирается при правке кода
COPY requirements.txt .
# закреплённые версии из requirements.txt; без кеша pip — образ меньше
RUN pip install --no-cache-dir -r requirements.txt

# код сервиса
COPY serving ./serving
# модели запекаются в образ (в compose дополнительно монтируются read-only, чтобы новые версии были видны без пересборки)
COPY models ./models

# папка для лога предсказаний (в compose на неё монтируется ./logs хоста)
RUN mkdir -p /app/logs

# порт uvicorn
EXPOSE 8000
# Docker сам проверяет /health; таймаут 10 с — запас на медленный старт Python под эмуляцией
HEALTHCHECK --interval=15s --timeout=10s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=2)"

# запуск ASGI-сервера: модуль serving.app, объект app, слушать все интерфейсы
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
