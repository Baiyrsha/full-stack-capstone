"""Хелперы для append-only JSON-lines логов (общие для сервиса и скриптов).

Формат JSONL: одна JSON-запись на строку. Используется для
logs/predictions.jsonl (каждый /infer) и feedback.jsonl (каждый /feedback).
"""
import json  # сериализация/парсинг записей
import os  # os.fsync и os.SEEK_END
import threading  # Lock — uvicorn выполняет sync-эндпоинты в пуле потоков
from pathlib import Path  # работа с путями
from typing import Iterator  # тип возвращаемого генератора

# Один процесс-глобальный замок: два потока не смогут писать в файл одновременно
# и перемешать байты двух записей.
_append_lock = threading.Lock()


def append_jsonl(path: Path, record: dict) -> None:
    """Дописывает одну запись одной строкой. Существующее содержимое не переписывается.

    Строка пишется одним write() и сбрасывается на диск через fsync. Если прошлый
    крэш оставил оборванную последнюю строку без '\\n', сначала добавляется перевод
    строки — новая запись начинается с новой строки и не склеивается с обрывком.
    """
    path = Path(path)  # принимаем и str, и Path
    path.parent.mkdir(parents=True, exist_ok=True)  # создаём logs/ при первом запуске
    # компактный JSON (без пробелов) + обязательный '\n' — граница записи;
    # ensure_ascii=False оставляет кириллицу в note читаемой
    line = json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n"
    with _append_lock:  # критическая секция: проверка хвоста + запись атомарны для потоков
        with open(path, "ab+") as f:  # 'a' — только дописывание в конец, '+' — можно читать хвост, 'b' — байты
            f.seek(0, os.SEEK_END)  # встаём в конец, чтобы узнать размер
            if f.tell() > 0:  # файл не пустой — проверим последний байт
                f.seek(-1, os.SEEK_END)  # на один байт назад от конца
                if f.read(1) != b"\n":  # последняя строка оборвана (крэш посреди записи)
                    line = "\n" + line  # закрываем обрывок, новая запись пойдёт с новой строки
            f.write(line.encode("utf-8"))  # в режиме 'a' запись всегда идёт в конец файла
            f.flush()  # из буфера Python в буфер ОС
            os.fsync(f.fileno())  # из буфера ОС на диск: запись переживёт падение контейнера


def read_jsonl(path: Path) -> Iterator[dict]:
    """Генерирует записи; нет файла -> пусто; пустые/оборванные/битые строки пропускаются."""
    path = Path(path)  # принимаем и str, и Path
    if not path.is_file():  # файла ещё нет (не было ни одного запроса) — просто ничего не отдаём
        return
    with open(path, "r", encoding="utf-8") as f:  # читаем как текст UTF-8
        for line in f:  # построчно — файл не грузится в память целиком
            line = line.strip()  # убираем '\n' и пробелы по краям
            if not line:  # пустая строка — пропуск
                continue
            try:
                rec = json.loads(line)  # парсим одну запись
            except json.JSONDecodeError:  # оборванная при крэше строка — не валим весь отчёт
                continue
            if isinstance(rec, dict):  # учитываем только объекты, не списки/числа
                yield rec  # отдаём запись вызывающему (лениво)
