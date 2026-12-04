"""Semver-реестр моделей поверх models/<name>/<version>/ (артефакт + meta.json).

meta.json["type"] выбирает загрузчик, поэтому не-ONNX модель не нужно
заворачивать в фиктивный model.onnx. Модели грузятся лениво по (name, version)
и кешируются в памяти.
"""
import json  # чтение meta.json
import re  # регулярки для имени модели и semver
import threading  # Lock — к реестру обращаются из нескольких потоков uvicorn
from pathlib import Path  # пути к папкам моделей

import joblib  # загрузка sklearn-моделей, сохранённых train.py через joblib.dump
import numpy as np  # приведение входа к массиву

# Имя модели: строчные латинские буквы/цифры, затем ещё '_' и '-'. Никаких '/', '.', '\'.
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
# Версия: строго MAJOR.MINOR.PATCH из цифр, например 1.10.0.
SEMVER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


class RegistryError(Exception):
    """Базовый класс ошибок реестра (битый meta.json, неизвестный type ...) -> HTTP 500."""


class ModelNotFound(RegistryError):
    """Модель/версия не зарегистрирована или ссылка невалидна -> HTTP 404."""
    pass


def semver_key(version: str) -> tuple[int, int, int]:
    """Ключ сортировки: '1.10.0' -> (1, 10, 0). Строковая сортировка дала бы 1.10 < 1.9."""
    m = SEMVER_RE.match(version)  # проверяем формат
    if not m:  # не semver — это ошибка, а не "просто другая строка"
        raise RegistryError(f"not a semver version: {version!r}")
    return tuple(int(x) for x in m.groups())  # type: ignore[return-value]  # три числа для сравнения кортежей


class SklearnModel:
    """Обёртка над sklearn-оценщиком/пайплайном с predict_proba; положительный класс = fraud."""

    def __init__(self, meta: dict, estimator):
        self.meta = meta  # весь meta.json — пригодится (labels, threshold, positive_class)
        self.estimator = estimator  # сама обученная модель (Pipeline или HistGradientBoosting)
        self.labels = meta["labels"]  # {"negative": "legit", "positive": "fraud"}
        self.threshold = float(meta.get("threshold", 0.5))  # порог вероятности для метки fraud

    def score(self, X: np.ndarray) -> np.ndarray:
        """P(положительный класс) для каждой строки X."""
        proba = self.estimator.predict_proba(np.asarray(X, dtype=float))  # матрица (n, число_классов)
        classes = list(self.estimator.classes_)  # порядок классов, как его запомнил sklearn, напр. [0, 1]
        # берём колонку именно положительного класса, не полагаясь на то, что она вторая
        return proba[:, classes.index(int(self.meta["positive_class"]))]

    def label_for(self, score: float) -> str:
        # score >= порога -> "fraud", иначе -> "legit"
        return self.labels["positive"] if score >= self.threshold else self.labels["negative"]


def _load_sklearn(folder: Path, meta: dict) -> SklearnModel:
    # pickle выполняет код при загрузке: models/ — доверенная папка, её заполняет только оператор.
    return SklearnModel(meta, joblib.load(folder / meta["artifact"]))  # meta["artifact"] = "model.pkl"


# Таблица загрузчиков: значение meta.json["type"] -> функция. Новый формат (onnx, gguf)
# добавляется одной строкой сюда, эндпоинты не меняются.
LOADERS = {"sklearn-pkl": _load_sklearn}


class ModelRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)  # корень реестра, обычно ./models
        self._cache: dict[tuple[str, str], SklearnModel] = {}  # (name, version) -> загруженная модель
        self._active: dict[str, str] = {}  # name -> явно активированная версия (в памяти процесса)
        self._lock = threading.Lock()  # защищает _cache и _active от гонок между потоками

    def _folder(self, name: str, version: str) -> Path:
        # строгие паттерны заодно блокируют path traversal ("..", "/", "\")
        if not NAME_RE.match(name) or not SEMVER_RE.match(version):
            raise ModelNotFound(f"invalid model reference {name}/{version}")
        folder = self.root / name / version  # models/fraud/1.0.0
        if not (folder / "meta.json").is_file():  # версия считается зарегистрированной, только если есть meta.json
            raise ModelNotFound(f"{name}/{version} is not registered")
        return folder

    def versions(self, name: str) -> list[str]:
        base = self.root / name  # models/fraud
        if not NAME_RE.match(name) or not base.is_dir():  # невалидное имя или нет папки — версий нет
            return []
        # подпапки с semver-именем и meta.json внутри = зарегистрированные версии
        found = [p.name for p in base.iterdir()
                 if SEMVER_RE.match(p.name) and (p / "meta.json").is_file()]
        return sorted(found, key=semver_key)  # по возрастанию semver: последняя = самая новая

    def names(self) -> list[str]:
        if not self.root.is_dir():  # нет папки models — нет моделей
            return []
        # имена моделей = подпапки, у которых есть хотя бы одна версия
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and self.versions(p.name))

    def active_version(self, name: str) -> str:
        """Активированная версия; по умолчанию — наибольшая semver."""
        with self._lock:  # читаем _active под замком
            if name in self._active:  # кто-то вызывал /models/activate
                return self._active[name]
        versions = self.versions(name)  # иначе — смотрим, что лежит на диске
        if not versions:  # модели нет вообще
            raise ModelNotFound(f"no versions registered for {name!r}")
        return versions[-1]  # последняя после сортировки = наибольшая версия

    def activate(self, name: str, version: str) -> None:
        self._folder(name, version)  # 404, если такой версии нет
        self.load(name, version)  # грузим сразу: битую модель узнаем сейчас, а не на первом запросе
        with self._lock:  # запись в _active под замком
            self._active[name] = version

    def resolve(self, name: str, version: str) -> str:
        """`active` — псевдоним текущей активной версии (POST /infer/fraud/active)."""
        return self.active_version(name) if version == "active" else version

    def list_models(self) -> list[dict]:
        out = []  # результат для GET /models
        for name in self.names():  # по каждой модели
            active = self.active_version(name)  # какая версия сейчас обслуживает "active"
            for v in self.versions(name):  # по каждой её версии
                meta = json.loads((self.root / name / v / "meta.json").read_text())  # читаем метаданные
                out.append({"name": name, "version": v, "type": meta.get("type"),
                            "metrics": meta.get("metrics", {}), "active": v == active})
        return out

    def load(self, name: str, version: str) -> SklearnModel:
        version = self.resolve(name, version)  # "active" -> конкретная версия
        key = (name, version)  # ключ кеша
        with self._lock:  # проверяем кеш под замком
            if key in self._cache:  # уже загружена — отдаём без чтения диска
                return self._cache[key]
        folder = self._folder(name, version)  # валидация + путь (404 при ошибке)
        meta = json.loads((folder / "meta.json").read_text())  # метаданные версии
        loader = LOADERS.get(meta.get("type"))  # выбираем загрузчик по type
        if loader is None:  # неизвестный формат артефакта
            raise RegistryError(f"unsupported model type {meta.get('type')!r}")
        model = loader(folder, meta)  # загрузка с диска — вне замка, она медленная
        with self._lock:  # кладём в кеш под замком
            self._cache[key] = model
        return model
