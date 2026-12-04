# capstone-fraud: скоринг мошеннических транзакций с петлёй обратной связи

Это небольшой ML-сервис, который выдаёт для каждой карточной транзакции вероятность мошенничества и метку `fraud` или `legit`. Сервис работает на платформе Project 1 (FastAPI + Prometheus + Grafana, `linux/arm64`) и умеет «узнавать, что он ошибся»:

- каждое предсказание логируется с уникальным `prediction_id`;
- аналитик присылает исправление через `POST /feedback`, привязанное к этому id;
- `make monitor` сводит исправления в сигнал для переобучения и отдельно проверяет дрейф входного распределения (PSI);
- `make eval` охраняет качество: если метрика ухудшилась больше чем на 10 % относительно записанного baseline, он падает с кодом 1. Направление метрики учитывается.

Подробнее о системе:

- [REPORT.md](REPORT.md): что построено, что измерено, где слабые места, память в рамках 16 GB;
- [MODEL_CARD.md](MODEL_CARD.md): жизненный цикл данные → обслуживание → мониторинг → feedback → переобучение и честные режимы отказа.

---

## Содержание

1. [Задача и метрика](#1-задача-и-метрика)
2. [Архитектура](#2-архитектура)
3. [Быстрый старт](#3-быстрый-старт)
4. [Цели Makefile](#4-цели-makefile)
5. [API](#5-api)
6. [Петля обратной связи](#6-петля-обратной-связи)
7. [Gate регрессии метрики (`make eval`)](#7-gate-регрессии-метрики-make-eval)
8. [Дрейф входа (`make monitor`)](#8-дрейф-входа-make-monitor)
9. [Мониторинг: Prometheus и Grafana](#9-мониторинг-prometheus-и-grafana)
10. [Реестр моделей и версии](#10-реестр-моделей-и-версии)
11. [Переобучение (`make retrain`)](#11-переобучение-make-retrain)
12. [Данные и обучение](#12-данные-и-обучение)
13. [Тесты и CI](#13-тесты-и-ci)
14. [Структура репозитория](#14-структура-репозитория)
15. [Форматы файлов](#15-форматы-файлов)
16. [Проверки аудита (шаги 1–6)](#16-проверки-аудита-шаги-16)
17. [Конфигурация](#17-конфигурация)
18. [Устранение неполадок](#18-устранение-неполадок)
19. [Ограничения](#19-ограничения)

---

## 1. Задача и метрика

**Пользователь:** аналитик антифрода, разбирающий очередь подозрительных транзакций. Модель ничего не блокирует. Она только решает, что смотреть первым.

**Вход:** 28 анонимизированных PCA-компонент `V1..V28` и сумма `amount`. Источник данных: ULB/Worldline, OpenML id 1597.

**Выход:** `score`, то есть P(fraud), и метка `fraud`, если score ≥ 0.5, иначе `legit`.

**Метрика:** average precision (AP, площадь под PR-кривой), направление `higher_better`. Accuracy при 3 % мошенничества бессмысленна: модель, которая всегда отвечает `legit`, получила бы 97 %. AP показывает, насколько хорошо модель ставит мошеннические транзакции выше легитимных.

| версия | алгоритм | AP | precision@0.5 | recall@0.5 |
|---|---|---|---|---|
| `fraud/1.0.0` (baseline) | StandardScaler + LogisticRegression | 0.9462 | 0.568 | 0.939 |
| `fraud/1.1.0` | HistGradientBoosting | 0.9374 | 0.926 | 0.888 |

---

## 2. Архитектура

```
                    ┌──────────────── docker compose (linux/arm64) ────────────────┐
  клиент / аналитик │                                                               │
  ─── POST /infer ──┼──► service :8000 (FastAPI, serving/app.py)                    │
  ─── POST /feedback┼──►   │  ├─ ModelRegistry (serving/registry.py)                 │
                    │      │  │     models/fraud/<ver>/model.pkl + meta.json         │
                    │      │  ├─ append ─► logs/predictions.jsonl  (каждый /infer)   │
                    │      │  ├─ append ─► feedback.jsonl          (каждый /feedback)│
                    │      │  └─ GET /metrics ◄── скрейп каждые 5 с ── prometheus :9090
                    │      │                                     alerts.yml ─┘  │     │
                    │      │                                  grafana :3000 ◄───┘     │
                    └──────┼────────────────────────────────────────────────────────┘
                           │ (bind-mount: логи видны на хосте)
  хост:  make eval    ─► scripts/eval.py          ─► metrics/eval.json      (gate, exit 1)
         make monitor ─► scripts/feedback_stats.py ─► metrics/feedback_stats.json + drift.json
         make bench   ─► scripts/bench.py          ─► metrics/benchmark.csv
         make retrain ─► train.py --feedback ─► eval.py ─► POST /models/activate
```

Ключевые решения:

- **Логи пишутся только дописыванием.** `serving/jsonl.py::append_jsonl` записывает каждую запись одним `write()`, делает `fsync` и защищён от оборванной строки после крэша. Файл никогда не переписывается.
- **Сначала лог, потом ответ.** `/infer` пишет строку в лог до того, как вернуть `prediction_id`. Поэтому любой id, полученный клиентом, гарантированно есть в логе, и `/feedback` его найдёт.
- **Модель и версию в feedback берёт сервер.** Их достают из лога предсказаний, а не из тела запроса, так что клиент не может их подменить.
- **Один модуль признаков.** `serving/features.py` используют и сервис, и `train.py`, и `feedback_stats.py`. Бины baseline и живых данных гарантированно считаются одинаково.
- **Свой `CollectorRegistry` на каждое приложение.** Тесты создают много экземпляров app, и с глобальным реестром метрик получили бы ошибку «duplicate metric».

---

## 3. Быстрый старт

Требования:

- Docker Engine с Compose v2;
- Python 3.10+ на хосте для скриптов;
- `make` и `curl`.

```bash
git clone https://01.tomorrow-school.ai/git/achilikb/full-stack-capstone
cd full-stack-capstone

make run                                  # сборка образа и запуск service + prometheus + grafana
sleep 30
curl -s http://localhost:8000/health      # {"status":"ok"}
docker compose ps                         # все три контейнера Up, service (healthy)

python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt       # зависимости для скриптов на хосте

make eval                                 # gate регрессии: PASS, exit 0
make bench                                # латентность -> metrics/benchmark.csv
python3 scripts/simulate.py --n 600 --feedback   # трафик и исправления
make monitor                              # сводка feedback + PSI -> metrics/feedback_stats.json
make test                                 # 28 тестов

make down                                 # остановить стек
```

Адреса:

- API: http://localhost:8000, интерактивная документация FastAPI на http://localhost:8000/docs;
- Prometheus: http://localhost:9090, таргеты на `/targets`, алерты на `/alerts`;
- Grafana: http://localhost:3000, логин `admin` / `admin`, дашборд «Fraud service» подключается автоматически.

### Windows (PowerShell)

На Windows интерпретатор обычно называется `python`, а не `python3`, и venv активируется иначе:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # если запрещено: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-dev.txt
make eval                             # Makefile сам выберет python, если python3 не найден
python scripts/simulate.py --n 600 --feedback
make monitor
```

Если `make` нет совсем, используйте те же команды напрямую: `docker compose up -d --build`, `python scripts/eval.py` и т.д. Перед первым запуском создайте пустые файлы:

```powershell
New-Item -ItemType Directory -Force logs
New-Item -ItemType File -Force feedback.jsonl, logs/predictions.jsonl
```

Во всех примерах ниже на Windows пишите `python` вместо `python3`.

---

## 4. Цели Makefile

| цель | что делает |
|---|---|
| `make build` | `docker compose build` (linux/arm64) |
| `make run` | создаёт `logs/`, `feedback.jsonl`, `logs/predictions.jsonl`, затем `docker compose up -d --build` |
| `make down` | `docker compose down`, тома сохраняются |
| `make logs` | `docker compose logs -f --tail=100 service` |
| `make eval` | AP на `data/eval.jsonl` → `metrics/eval.json`; **exit 1 при регрессии > 10 %** |
| `make bench` | 200 последовательных запросов → `metrics/benchmark.csv` (p50/p95/max, rps) |
| `make monitor` | `feedback_stats.py` → `metrics/feedback_stats.json` и `metrics/drift.json` |
| `make test` | `pytest -q` |
| `make retrain NEW_VERSION=x.y.z` | переобучение по feedback → gate → активация (distinction) |
| `make clean` | `docker compose down -v` и удаление сгенерированных артефактов |

Файлы монтируются как bind-mount. `make run` создаёт их через `touch` заранее, потому что иначе Docker создал бы на их месте директории.

---

## 5. API

### `GET /health`

```json
{"status": "ok"}
```

### `GET /models`

```json
{"models": [
  {"name": "fraud", "version": "1.0.0", "type": "sklearn-pkl", "metrics": {"average_precision": 0.9462}, "active": false},
  {"name": "fraud", "version": "1.1.0", "type": "sklearn-pkl", "metrics": {"average_precision": 0.9374}, "active": true}
]}
```

По умолчанию активна наибольшая semver-версия.

### `POST /infer/{name}/{version}`

`version` может быть конкретной (`1.0.0`) или псевдонимом `active`.

```bash
curl -s -X POST http://localhost:8000/infer/fraud/1.0.0 \
  -H 'Content-Type: application/json' \
  -d '{"v":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0],"amount":12.5}'
```

```json
{"prediction_id": "9a490e71b4544bfcb47d2f8fd365c471", "model": "fraud", "version": "1.0.0",
 "prediction": "legit", "score": 0.029783}
```

| код | когда |
|---|---|
| 200 | предсказание сделано и залогировано |
| 404 | нет такой модели или версии, либо невалидная ссылка (в том числе попытка `../`) |
| 422 | `v` не из 28 чисел, `amount < 0`, NaN/inf |
| 500 | артефакт версии не загружается |

### `POST /models/activate/{name}/{version}`

Переключает версию в рантайме, без рестарта. Модель загружается сразу, поэтому битая версия даёт ошибку здесь, а не на первом запросе.

```json
{"name": "fraud", "active": "1.0.0"}
```

Возвращает 404, если версии нет. Активная версия хранится в памяти процесса и после рестарта сбрасывается на наибольшую semver.

### `POST /feedback`

```json
{"prediction_id": "9a490e71...", "predicted": "legit", "correct": "fraud", "note": "chargeback 2026-12-10"}
```

| код | когда |
|---|---|
| 200 | `{"status":"recorded","prediction_id":"…","is_correction":true}` и одна строка дописана в `feedback.jsonl` |
| 404 | `prediction_id` нет в `logs/predictions.jsonl` |
| 409 | `predicted` не совпадает с тем, что модель реально вернула, или версия модели удалена из реестра |
| 422 | `correct` не является меткой модели (`legit`/`fraud`); поля пустые или слишком длинные |

При любой ошибке `feedback.jsonl` не меняется.

### `GET /metrics`

Отдаёт текстовый формат Prometheus:

| метрика | тип | метки | смысл |
|---|---|---|---|
| `http_requests_total` | counter | method, path (шаблон маршрута), status | все HTTP-запросы |
| `infer_requests_total` | counter | model, version, prediction | предсказания по меткам (из них считается доля fraud) |
| `infer_latency_seconds` | histogram | model, version | время самого `model.score` |
| `feedback_total` | counter | — | принятые feedback; виден сразу со значением 0 |
| `feedback_corrections_total` | counter | — | из них исправления (predicted ≠ correct) |

---

## 6. Петля обратной связи

```
POST /infer  ──►  logs/predictions.jsonl  {prediction_id, ts, model, version, input, log_amount, prediction, score}
     │ возвращает prediction_id
     ▼
POST /feedback {prediction_id, predicted, correct}
     │ проверка: id есть в логе? predicted совпадает? correct допустима?
     ▼
feedback.jsonl  (только дописывание)   +  feedback_total / feedback_corrections_total в /metrics
     ▼
make monitor ─► metrics/feedback_stats.json
                  correction_rate, corrected_transitions, corrected_to, corrected_from
     ▼
make retrain NEW_VERSION=… ─► новая версия ─► gate ─► активация
```

Пример полного цикла:

```bash
PID=$(curl -s -X POST localhost:8000/infer/fraud/1.0.0 -H 'Content-Type: application/json' \
  -d "{\"v\":[$(python3 -c 'print(",".join(["0"]*28))')],\"amount\":12.5}" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['prediction_id'])")
curl -s -X POST localhost:8000/feedback -H 'Content-Type: application/json' \
  -d "{\"prediction_id\":\"$PID\",\"predicted\":\"legit\",\"correct\":\"fraud\"}"
tail -n 1 feedback.jsonl           # строка со ссылкой на $PID
make monitor && cat metrics/feedback_stats.json
```

**Как читать сводку.** Пользователи сообщают об ошибках гораздо чаще, чем подтверждают верные ответы, поэтому `correction_rate` **не является accuracy**. Сигнал для действия даёт `corrected_transitions`:

- много `fraud->legit` означает много ложных тревог: стоит поднять порог или перейти на 1.1.0 (precision 0.93);
- много `legit->fraud` означает, что модель пропускает мошенничество, и нужно переобучение или более низкий порог.

---

## 7. Gate регрессии метрики (`make eval`)

`scripts/eval.py` пересчитывает AP на замороженном `data/eval.jsonl` (3 099 строк, seed 42) и сравнивает результат с `metrics/baseline.json`.

```
higher_better:  regression = (baseline − eval) / baseline
lower_better:   regression = (eval − baseline) / baseline
FAIL (exit 1), если regression > 0.10. Улучшение (regression < 0) не валит gate никогда.
```

Gate не симметричный. Проверка вида `|eval − baseline| / baseline` завалила бы улучшившуюся модель с lower-better метрикой, например упавший MAE. Это покрыто тестами в `tests/test_units.py::test_gate_is_direction_aware`.

Проверка, что gate действительно умеет падать:

```bash
make eval                                    # AP 0.9462, regression 0.0000, PASS, exit 0
python3 scripts/eval.py --degrade 0.5        # AP 0.5449, regression 0.4241, FAIL, exit 1
python3 scripts/eval.py --version 1.1.0      # AP 0.9374, regression 0.0093, PASS
```

`--degrade p` заменяет долю `p` скоров случайным шумом с фиксированным seed, так что и порча воспроизводима.

Однострочник аудита:

```bash
python3 -c "import json; b=json.load(open('metrics/baseline.json')); e=json.load(open('metrics/eval.json')); d=b['direction']; reg=((b['value']-e['value'])/b['value']) if d=='higher_better' else ((e['value']-b['value'])/b['value']); print('regression', round(reg,4), 'PASS' if reg<=0.10 else 'FAIL')"
```

---

## 8. Дрейф входа (`make monitor`)

Эта проверка не зависит от gate регрессии. Входные данные могут сместиться, пока AP на замороженном наборе остаётся прежним.

- **Признак:** `log_amount = log1p(amount)`. Суммы имеют тяжёлый хвост, и логарифм бинится устойчивее.
- **Эталон:** децили `log_amount` обучающей выборки. 9 внутренних границ дают 10 бинов; они записаны в `metrics/baseline.json → feature_distribution`.
- **Живые данные:** последние 1 000 строк `logs/predictions.jsonl` (`DRIFT_WINDOW`), чтобы старый трафик не маскировал новый сдвиг.
- **Статистика:** `PSI = Σ (a − e) · ln(a / e)`. Пустые бины поднимаются до `1e-4`, чтобы не брать log(0).
- **Решение:**
  - `pass`, если PSI ≤ 0.2;
  - `flag`, если PSI > 0.2;
  - `insufficient_data`, если строк меньше 100.

Демонстрация:

```bash
python3 scripts/simulate.py --n 1000              # обычный трафик  -> PSI ≈ 0.06, pass
python3 scripts/simulate.py --n 1000 --shift 8    # Amount ×8       -> PSI ≈ 1.90, flag
make monitor
```

---

## 9. Мониторинг: Prometheus и Grafana

- `monitoring/prometheus.yml`: скрейп `service:8000/metrics` каждые 5 с, job `service`.
- `monitoring/alerts.yml`:
  - `ServiceDown`: `up == 0` дольше 1 минуты;
  - `CorrectionSpike`: `increase(feedback_corrections_total[10m]) > 5`.
- `monitoring/grafana-provisioning/`: datasource Prometheus с фиксированным `uid: prometheus` и провайдер дашбордов.
- `monitoring/grafana-dashboard.json`:

| панель | запрос |
|---|---|
| Inference rate by prediction | `sum by (prediction) (rate(infer_requests_total[1m]))` |
| Inference latency p95 | `histogram_quantile(0.95, sum by (le) (rate(infer_latency_seconds_bucket[1m])))` |
| Feedback entries | `sum(feedback_total)` |
| Corrections | `sum(feedback_corrections_total)` |
| Fraud flag share (доменная метрика) | `fraud rate / total rate` за 5 минут |
| HTTP requests by status | `sum by (path, status) (rate(http_requests_total[1m]))` |

JSON не поддерживает комментарии, поэтому дашборд описан здесь.

Проверка:

```bash
curl -s http://localhost:9090/api/v1/targets                              # health: "up"
curl -s 'http://localhost:9090/api/v1/query?query=feedback_total'         # result не пустой
curl -s http://localhost:9090/api/v1/alerts                               # CorrectionSpike: firing после simulate --feedback
```

---

## 10. Реестр моделей и версии

```
models/fraud/1.0.0/model.pkl   # sklearn Pipeline (joblib, compress=3)
models/fraud/1.0.0/meta.json   # type, artifact, labels, threshold, metrics, sklearn_version, seed, ...
```

- Версия считается зарегистрированной, если в её папке есть `meta.json`.
- `meta.json["type"]` выбирает загрузчик (`serving/registry.py::LOADERS`). Сейчас поддерживается `sklearn-pkl`. Новый формат (`onnx`, `gguf`) добавляется одной функцией, эндпоинты при этом не меняются.
- Имена и версии проверяются регулярками `^[a-z0-9][a-z0-9_-]*$` и `^\d+\.\d+\.\d+$`. Это заодно защищает от path traversal.
- Сортировка идёт по числовому semver, так что `1.10.0` > `1.9.0`.
- Модели загружаются лениво и кешируются. Активная версия грузится при старте (lifespan), чтобы первый запрос не был «холодным».
- `model.pkl` — это pickle, и при загрузке он исполняет код. Папка `models/` считается доверенной.
- Версия scikit-learn в `requirements.txt` должна совпадать с `meta.json["sklearn_version"]`.

---

## 11. Переобучение (`make retrain`)

```bash
make retrain NEW_VERSION=1.2.0
```

1. `train.py --feedback --new-version 1.2.0`:
   - соединяет `feedback.jsonl` с входами из `logs/predictions.jsonl`;
   - **отбрасывает feedback по строкам eval-набора**: обучение на них было бы утечкой eval в модель и обесценило бы gate;
   - добавляет оставшиеся строки к исходной обучающей выборке;
   - обучает логистическую регрессию и регистрирует `models/fraud/1.2.0/`;
   - существующие версии и `baseline.json` никогда не перезаписываются: retrain с уже существующей версией завершается ошибкой.
2. `eval.py --version 1.2.0` проверяет gate против **исходного** baseline. При FAIL make останавливается, и активации не будет.
3. `curl -X POST /models/activate/fraud/1.2.0`.

Откат: `curl -X POST localhost:8000/models/activate/fraud/1.0.0`.

---

## 12. Данные и обучение

```bash
python3 scripts/train.py
```

Скрипт скачивает OpenML 1597 в `data/raw/` (этот каталог в .gitignore) и делает следующее:

1. Сабсемплирует данные: все 492 fraud плюс 15 000 случайных legit (seed 42), всего 15 492 строки, 3.2 % fraud.
2. Делит выборку стратифицированно 80/20: train 12 393 строки, eval 3 099 строк, из них 98 fraud.
3. Записывает `data/eval.jsonl` (замороженный, закоммичен).
4. Регистрирует `fraud/1.0.0` (LR) и `fraud/1.1.0` (HGB).
5. Пишет `metrics/baseline.json`: AP версии 1.0.0, направление, seed и распределение `log_amount`.

Повторный запуск даёт ту же AP 0.9462, это проверено. Обучение занимает меньше минуты на CPU. Признак `Time` не используется: это секунды от начала окна сбора, и в проде он не имеет смысла.

---

## 13. Тесты и CI

```bash
make test        # 28 тестов, около 3 с
```

- `tests/test_api.py` проверяет все эндпоинты через `TestClient`. Логи пишутся во временную папку, репозиторий не пачкается. Покрыто:
  - логирование `/infer` и выдача `prediction_id`;
  - 404, 409 и 422 у `/feedback`;
  - то, что feedback только дописывается;
  - path traversal;
  - переключение `active`;
  - `feedback_total` в `/metrics`.
- `tests/test_units.py` проверяет чистые функции:
  - gate с учётом направления, включая улучшение lower-better;
  - PSI и бины;
  - сводку feedback;
  - статусы дрейфа;
  - восстановление JSONL после оборванной строки;
  - semver.
- `.github/workflows/ci.yml` на каждый push и PR запускает `make test` и `make eval` (gate), а также собирает arm64-образ через QEMU и buildx.

---

## 14. Структура репозитория

```
├── Makefile                      # build | run | down | logs | eval | bench | monitor | test | retrain | clean
├── docker-compose.yml            # service + prometheus(9090) + grafana(3000), platform: linux/arm64
├── Dockerfile                    # python:3.11-slim arm64, uvicorn, HEALTHCHECK
├── requirements.txt              # рантайм (закреплённые версии)
├── requirements-dev.txt          # + pytest, httpx
├── README.md  REPORT.md  MODEL_CARD.md
├── serving/
│   ├── app.py                    # эндпоинты P1 + /feedback, логирование, метрики Prometheus
│   ├── registry.py               # semver-реестр models/<name>/<version>/
│   ├── features.py               # log_amount, бины, PSI (общие для сервиса и скриптов)
│   └── jsonl.py                  # append-only JSONL с fsync и защитой от обрывков
├── scripts/
│   ├── train.py                  # обучение, регистрация, заморозка eval и baseline, --feedback retrain
│   ├── eval.py                   # gate регрессии (make eval)
│   ├── feedback_stats.py         # сводка feedback и PSI (make monitor)
│   ├── bench.py                  # латентность (make bench)
│   └── simulate.py               # генератор трафика, feedback и дрейфа для демонстрации
├── models/fraud/{1.0.0,1.1.0}/   # model.pkl + meta.json
├── monitoring/
│   ├── prometheus.yml  alerts.yml  grafana-dashboard.json
│   └── grafana-provisioning/{datasources,dashboards}/
├── data/eval.jsonl               # замороженный eval-набор (data/raw/ в .gitignore)
├── metrics/baseline.json         # baseline, направление и распределение признака (eval/benchmark/feedback_stats генерируются)
├── logs/                         # predictions.jsonl (генерируется)
├── feedback.jsonl                # генерируется, в .gitignore
├── tests/                        # conftest.py, test_api.py, test_units.py
└── .github/workflows/ci.yml
```

---

## 15. Форматы файлов

**`logs/predictions.jsonl`**, одна строка на каждый `/infer`:

```json
{"prediction_id":"9a49…","ts":"2026-12-04T10:07:27.120+00:00","model":"fraud","version":"1.0.0",
 "input":{"v":[…28 чисел…],"amount":12.5},"log_amount":2.60269,"prediction":"legit","score":0.029783}
```

**`feedback.jsonl`**, одна строка на каждый принятый `/feedback`:

```json
{"ts":"2026-12-04T10:07:27.882+00:00","prediction_id":"9a49…","model":"fraud","version":"1.0.0",
 "predicted":"legit","correct":"fraud","note":null}
```

**`metrics/baseline.json`**: `metric`, `direction`, `value`, `eval_set`, `n`, `seed`, `model`, `version`, `feature_distribution{feature, bin_edges, proportions, n}`.

**`metrics/eval.json`**: `metric`, `direction`, `value`, `baseline_value`, `regression`, `threshold`, `passed`, `n`, `model`, `version`, `degrade`.

**`metrics/feedback_stats.json`**: `feedback_entries`, `corrections`, `correction_rate`, `corrected_transitions`, `corrected_to`, `corrected_from`, `predictions_logged`, `input_drift{feature, window, n_live, psi, threshold, status, live_proportions}`.

**`metrics/benchmark.csv`**: `requests,throughput_rps,p50_ms,p95_ms,max_ms`.

---

## 16. Проверки аудита (шаги 1–6)

```bash
# 1. чистый клон, стек поднимается
make run && sleep 30
curl -s http://localhost:8000/health
docker compose ps
# 2. Prometheus
curl -s http://localhost:9090/api/v1/targets
curl -s 'http://localhost:9090/api/v1/query?query=feedback_total'
# 3. gate
make eval; cat metrics/eval.json metrics/baseline.json
# 4. feedback (команды из раздела 6), затем
make monitor && cat metrics/feedback_stats.json
# 5. заголовки MODEL_CARD
for h in "## Problem & Intended Use" "## Data" "## Serve" "## Monitor" "## Feedback" "## Retrain" "## Failure Modes"; do \
  grep -qF "$h" MODEL_CARD.md && echo "found: $h" || echo "MISSING: $h"; done
# 6. заголовок REPORT
grep -c "## Hardware constraints (16 GB)" REPORT.md   # 1
make down
```

---

## 17. Конфигурация

| переменная | по умолчанию | где используется |
|---|---|---|
| `MODELS_DIR` | `./models` (`/app/models` в контейнере) | `serving/app.py` |
| `PREDICTIONS_LOG` | `./logs/predictions.jsonl` | `serving/app.py`, `feedback_stats.py` |
| `FEEDBACK_LOG` | `./feedback.jsonl` | `serving/app.py`, `feedback_stats.py` |
| `SERVICE_URL` | `http://localhost:8000` | `bench.py`, `simulate.py` |
| `PYTHON` | `python3`, иначе `python` | Makefile (`make eval PYTHON=python`) |

Константы в коде:

- `THRESHOLD = 0.10`: порог gate (`scripts/eval.py`);
- `PSI_FLAG_THRESHOLD = 0.2`: порог флага дрейфа (`serving/features.py`);
- `MIN_DRIFT_SAMPLES = 100` и `DRIFT_WINDOW = 1000`: минимум строк и окно для PSI (`scripts/feedback_stats.py`);
- `threshold = 0.5`: порог метки fraud (`meta.json` каждой версии).

---

## 18. Устранение неполадок

| симптом | причина и решение |
|---|---|
| `feedback.jsonl` оказался директорией | стек запустили через `docker compose up` без `make run`. Выполните `docker compose down`, `rm -rf feedback.jsonl` и затем `make run` |
| `service (unhealthy)` на x86 | arm64-образ работает под эмуляцией QEMU и стартует медленно. Подождите около 30–60 с |
| `make bench` или `simulate.py` падает с timeout | сервис ещё стартует. `bench.py` сам ждёт `/health` до 120 с |
| `Python was not found` в make | на Windows нет `python3`. Запускайте `make eval PYTHON=python` |
| `InconsistentVersionWarning` от sklearn | версия scikit-learn не совпадает с `meta.json["sklearn_version"]`. Установите версии из `requirements.txt` |
| запрос `feedback_total` пустой | Prometheus ещё не сделал скрейп. Подождите 5–10 с и проверьте `/api/v1/targets` |

---

## 19. Ограничения

Подробно они описаны в REPORT.md («Where It Is Weak») и MODEL_CARD.md («Failure Modes»). Коротко:

- деплой только локальный, облака нет;
- precision завышена из-за 3.2 % fraud против реальных 0.17 %;
- данные покрывают только два дня 2013 года;
- PSI смотрит только на `amount`;
- у `/feedback` нет аутентификации;
- лог растёт без ротации и сканируется линейно;
- активная версия хранится в памяти процесса.
