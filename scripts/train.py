"""Обучение и регистрация fraud-классификаторов; заморозка eval-набора и baseline.

    python scripts/train.py                                       # 1.0.0 (LR) и 1.1.0 (HGB) + baseline
    python scripts/train.py --feedback --new-version 1.2.0        # переобучение с исправлениями из feedback.jsonl

Данные: ULB/Worldline credit-card fraud (OpenML id 1597, ODbL), 284 807 реальных
транзакций, 492 мошеннических. Скачиваются один раз в data/raw/ (в .gitignore)
и сабсемплируются: ВСЕ fraud + 15 000 случайных legit, затем стратифицированный
сплит 80/20. Замороженный eval-срез закоммичен как data/eval.jsonl, поэтому
`make eval` не требует скачивания.
"""
import argparse  # аргументы командной строки
import json  # meta.json, baseline.json, eval.jsonl
import sys  # sys.path
from pathlib import Path  # пути

import joblib  # сохранение моделей в model.pkl
import numpy as np  # массивы, квантили
import sklearn  # версия sklearn пишется в meta.json (pickle совместим только с той же версией)
from sklearn.datasets import fetch_openml  # загрузка датасета с OpenML
from sklearn.ensemble import HistGradientBoostingClassifier  # модель 1.1.0
from sklearn.linear_model import LogisticRegression  # модель 1.0.0 (baseline)
from sklearn.metrics import average_precision_score  # метрика
from sklearn.model_selection import train_test_split  # стратифицированный сплит
from sklearn.pipeline import make_pipeline  # scaler + LR в одном объекте (один артефакт)
from sklearn.preprocessing import StandardScaler  # стандартизация для LR

ROOT = Path(__file__).resolve().parent.parent  # корень репозитория
sys.path.insert(0, str(ROOT))  # чтобы импортировать serving.*
from serving.features import KEY_FEATURE, N_V, bin_proportions, log_amount  # noqa: E402  # общие признаки/бины
from serving.jsonl import read_jsonl  # noqa: E402  # чтение логов и eval

SEED = 42  # единый seed: сабсемпл, сплит, модели -> полная воспроизводимость
NAME = "fraud"  # имя модели в реестре
N_LEGIT = 15_000  # сколько legit-строк оставить (все 492 fraud берутся целиком)
THRESHOLD = 0.5  # порог метки fraud, пишется в meta.json
LABELS = {"negative": "legit", "positive": "fraud"}  # строковые метки сервиса


def load_data():
    """Возвращает X (n, 29: V1..V28, Amount) и y (0 legit / 1 fraud) после сабсемпла."""
    # data_home=data/raw — кеш скачанного датасета (в git не попадает)
    d = fetch_openml(data_id=1597, as_frame=True, data_home=str(ROOT / "data" / "raw"), parser="auto")
    # берём V1..V28 и Amount в фиксированном порядке; Time не используем (смысл только внутри окна сбора)
    X = d.data[[f"V{i}" for i in range(1, N_V + 1)] + ["Amount"]].to_numpy(dtype=float)
    y = d.target.astype(int).to_numpy()  # метки "0"/"1" -> int
    rng = np.random.default_rng(SEED)  # генератор с фиксированным seed
    fraud_idx = np.flatnonzero(y == 1)  # индексы всех мошеннических строк
    legit_idx = rng.choice(np.flatnonzero(y == 0), size=N_LEGIT, replace=False)  # 15 000 legit без повторов
    keep = np.sort(np.concatenate([fraud_idx, legit_idx]))  # объединяем и сортируем -> детерминированный порядок
    return X[keep], y[keep]  # подвыборка


def split():
    X, y = load_data()  # данные
    # 80/20, stratify=y сохраняет долю fraud в обеих частях
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)


def write_eval_set(X, y, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)  # data/
    with open(path, "w", encoding="utf-8") as f:  # перезапись: вызывается только при первичной заморозке
        for row, label in zip(X, y):  # по каждой eval-строке
            # округление 6 знаков (V) и 2 (Amount) — компактно и стабильно; row_key() округляет так же
            f.write(json.dumps({"v": [round(float(x), 6) for x in row[:N_V]],
                                "amount": round(float(row[N_V]), 2), "label": int(label)}) + "\n")


def row_key(v, amount) -> tuple:
    """Округлено как в write_eval_set — чтобы сопоставить залогированный вход со строкой eval."""
    return tuple(round(float(x), 6) for x in v) + (round(float(amount), 2),)  # хешируемый ключ строки


def feedback_samples(feedback_log: Path, pred_log: Path):
    """Превращает исправления в доп. обучающие строки (только известные метки, только залогированные входы)."""
    # prediction_id -> исходный вход из лога предсказаний
    inputs = {r["prediction_id"]: r["input"] for r in read_jsonl(pred_log) if "input" in r}
    to_int = {LABELS["negative"]: 0, LABELS["positive"]: 1}  # "legit"->0, "fraud"->1
    X, y = [], []  # накопители
    for fb in read_jsonl(feedback_log):  # по каждой записи feedback
        # берём только feedback с известным входом и допустимой меткой
        if fb.get("prediction_id") in inputs and fb.get("correct") in to_int:
            inp = inputs[fb["prediction_id"]]  # вход того предсказания
            X.append(list(inp["v"]) + [inp["amount"]])  # 29 признаков
            y.append(to_int[fb["correct"]])  # правильная метка — от человека, не от модели
    # reshape(-1, 29) — корректная форма даже для пустого списка
    return np.array(X, dtype=float).reshape(-1, N_V + 1), np.array(y, dtype=int)


def register(version: str, estimator, X_eval, y_eval, extra: dict) -> float:
    folder = ROOT / "models" / NAME / version  # models/fraud/<version>
    folder.mkdir(parents=True, exist_ok=True)  # создаём папку версии
    joblib.dump(estimator, folder / "model.pkl", compress=3)  # артефакт (сжатый)
    ap = float(average_precision_score(y_eval, estimator.predict_proba(X_eval)[:, 1]))  # AP на eval
    meta = {  # всё, что нужно реестру и человеку
        "name": NAME, "version": version, "type": "sklearn-pkl", "artifact": "model.pkl",  # type -> загрузчик
        "positive_class": "1", "labels": LABELS, "threshold": THRESHOLD,  # как превращать скор в метку
        "input": {"v": N_V, "amount": "float >= 0"},  # контракт входа
        "metrics": {"average_precision": round(ap, 4)},  # метрика этой версии
        "sklearn_version": sklearn.__version__, "seed": SEED, **extra,  # воспроизводимость + алгоритм/размеры
    }
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")  # пишем meta.json
    print(f"registered {NAME}/{version}: average_precision={ap:.4f}")  # лог
    return ap  # метрика нужна для baseline


def write_baseline(version: str, ap: float, X_train, X_eval) -> None:
    key = np.array([log_amount(a) for a in X_train[:, N_V]])  # log_amount по обучающей выборке
    # внутренние границы децилей (10 %..90 %); unique убирает дубли, если квантили совпали
    edges = np.unique(np.quantile(key, np.linspace(0.1, 0.9, 9))).tolist()
    baseline = {
        "metric": "average_precision", "direction": "higher_better", "value": round(ap, 4),  # метрика + направление
        "eval_set": "data/eval.jsonl", "n": int(len(X_eval)), "seed": SEED,  # на чём и как мерили
        "model": NAME, "version": version,  # какая версия дала baseline
        "feature_distribution": {  # эталон для PSI в make monitor
            "feature": KEY_FEATURE, "bin_edges": edges,
            "proportions": bin_proportions(key, edges), "n": int(len(key)),
        },
    }
    out = ROOT / "metrics" / "baseline.json"  # путь baseline
    out.parent.mkdir(exist_ok=True)  # metrics/
    out.write_text(json.dumps(baseline, indent=2) + "\n")  # пишем baseline
    print(f"baseline recorded: {baseline['metric']}={baseline['value']} ({baseline['direction']})")  # лог


def main() -> None:
    ap = argparse.ArgumentParser()  # парсер
    ap.add_argument("--feedback", action="store_true",
                    help="retrain with feedback corrections; registers --new-version, keeps the baseline")
    ap.add_argument("--new-version", default=None, help="version to register for a --feedback retrain (e.g. 1.2.0)")
    ap.add_argument("--versions", nargs="*", default=["1.0.0", "1.1.0"])  # какие версии обучить в обычном режиме
    ap.add_argument("--no-baseline", action="store_true", help="do not overwrite metrics/baseline.json")
    args = ap.parse_args()  # разбираем argv

    if args.feedback:
        # Retrain по feedback никогда не перезаписывает зарегистрированную версию и не
        # двигает baseline: gate сравнивает новую модель со СТАРЫМ baseline.
        if not args.new_version:  # без новой версии некуда регистрировать
            ap.error("--feedback requires --new-version")
        if (ROOT / "models" / NAME / args.new_version).exists():  # такая версия уже есть — не затираем
            ap.error(f"{NAME}/{args.new_version} already exists; choose a new version")
        args.no_baseline = True  # baseline замороженный

    # data/eval.jsonl замораживается один раз; при retrain перезаписывается только если его нет
    X_train, X_eval, y_train, y_eval = split()  # тот же детерминированный сплит
    eval_path = ROOT / "data" / "eval.jsonl"  # путь eval-набора
    if not eval_path.exists() or not args.feedback:  # первичное обучение — (пере)записываем eval
        write_eval_set(X_eval, y_eval, eval_path)

    n_fb = 0  # сколько feedback-строк добавлено
    if args.feedback:
        Xf, yf = feedback_samples(ROOT / "feedback.jsonl", ROOT / "logs" / "predictions.jsonl")  # исправления
        # выбрасываем feedback по входам из замороженного eval: обучение на них — утечка eval
        # в модель, и gate регрессии потерял бы смысл
        eval_keys = {row_key(r["v"], r["amount"]) for r in read_jsonl(eval_path)}  # ключи всех eval-строк
        keep = np.array([row_key(x[:N_V], x[N_V]) not in eval_keys for x in Xf], dtype=bool)  # маска "не из eval"
        print(f"feedback rows dropped (overlap with eval set): {int((~keep).sum())}")  # сколько отброшено
        Xf, yf = Xf[keep], yf[keep]  # оставляем только безопасные строки
        n_fb = len(yf)  # итоговое число
        if n_fb:  # добавляем к обучающей выборке
            X_train, y_train = np.vstack([X_train, Xf]), np.concatenate([y_train, yf])
        print(f"feedback rows added: {n_fb}")  # лог

    candidates = {  # версия -> (оценщик, описание для meta.json)
        # class_weight=balanced компенсирует 3 % fraud
        "1.0.0": (make_pipeline(StandardScaler(),
                                LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
                  {"algorithm": "StandardScaler+LogisticRegression(class_weight=balanced)"}),
        "1.1.0": (HistGradientBoostingClassifier(max_iter=200, class_weight="balanced", random_state=SEED),
                  {"algorithm": "HistGradientBoosting(class_weight=balanced)"}),
    }
    if args.feedback:
        # переобучаем baseline-алгоритм (логистическая регрессия) под новой версией
        candidates[args.new_version] = candidates["1.0.0"]
        args.versions = [args.new_version]  # обучаем только её
    first = None  # (версия, AP) первой обученной — она станет baseline
    for version in args.versions:  # по каждой версии
        estimator, extra = candidates[version]  # модель и описание
        estimator.fit(X_train, y_train)  # обучение
        extra.update(train_rows=int(len(y_train)), train_frauds=int(y_train.sum()), feedback_rows=n_fb)  # размеры
        score = register(version, estimator, X_eval, y_eval, extra)  # сохранить + meta.json
        first = first or (version, score)  # запоминаем только первую
    if not args.no_baseline and first:  # в обычном режиме — пишем baseline
        write_baseline(first[0], first[1], X_train, X_eval)


if __name__ == "__main__":
    main()  # точка входа
