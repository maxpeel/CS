"""Проверка сохранённых прогнозов и выбора параметров без обучения и оценки на тесте."""
import json
from itertools import product

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from baseline import THRESHOLDS, labels
from gnn import load, predict
from split_runs import OUT, REPORT, development, digest, graph
from train_gnn import DEST, DOC, MODES, OPTIONS, SEEDS
from verify_baseline import checked, recalc, require


def read(name, directory=DEST):
    return json.loads((directory / name).read_bytes())


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)


def independent(model, g):
    """Прямой расчёт одного графа в плотной таблице, без пакетных матриц сети."""
    calls = {c: i for i, c in enumerate(model["vocabulary"])}
    totals = g.frequencies()
    processes = sorted({p for p, c, _ in g.edges if c in calls}, reverse=True)
    rows = {p: i for i, p in enumerate(processes)}
    a = np.zeros((len(rows), len(calls)))
    if model["messages"]:
        for p, c, count in g.edges:
            if c in calls:
                a[rows[p], calls[c]] = np.log1p(count) / 6
    z = (np.log1p([totals[c] for c in calls]) - model["mean"]) / model["scale"]
    w = model["weights"]
    h = np.tanh(a @ w["W"] + w["b"])
    replies = np.sum(h * w["v"], axis=1)
    updated = z + replies @ a / 5
    pooled = np.tanh(updated @ w["W"] + w["a"])
    return expit(pooled.dot(w["u"]) + replies.sum()/5 + w["bias"][0])


def verify_search(val, summary):
    grid = read("grid.json")
    records = read("candidates.json")
    raw = {(r["mode"], r["epoch"], r["seed"]): r["scores"] for r in records}
    epochs = OPTIONS["epochs"]
    require(len(records) == len(raw) and set(raw) == set(product(MODES, epochs, SEEDS)),
            "Неполный набор оценок")
    require(all(len(v) == len(val) and all(0 <= s <= 1 for s in v) for v in raw.values()),
            "Неверный диапазон оценок")
    keys = [(r["mode"], r["epoch"], r["threshold"]) for r in grid]
    require(keys == list(product(MODES, epochs, THRESHOLDS)), "Неполный перебор")
    for (mode, epoch, t), row in zip(keys, grid):
        values = []
        for seed, run in zip(SEEDS, row["runs"], strict=True):
            require(seed == run["seed"], "Неверный seed")
            recalc(labels(val), raw[mode, epoch, seed], t, run)
            values.append(run["macro_f1"])
        close([row["mean"], row["sd"]], [np.mean(values), np.std(values, ddof=1)])
    best = summary["selected"]
    for epoch, item in zip(epochs, summary["search"], strict=True):
        require(item["epoch"] == epoch, "Неверная эпоха")
        for mode in MODES:
            rows = [r for r in grid if r["mode"] == mode and r["epoch"] == epoch]
            rows.sort(key=lambda r: (round(abs(r["threshold"] - 0.5), 3), r["threshold"]))
            winner = max(rows, key=lambda r: r["mean"])
            require(item[mode] == {k: winner[k] for k in ("threshold", "mean", "sd")},
                    "Выбор порога")
            if epoch == best["epoch"]:
                require(winner == best[mode], "Результаты выбранной сети")
        close(item["joint"], np.mean([item[m]["mean"] for m in MODES]))
    selected = max(summary["search"], key=lambda r: r["joint"])
    require((selected["epoch"], selected["joint"]) == (best["epoch"], best["joint"]),
            "Выбор длительности обучения")
    return raw


def verify():
    frozen, report = read("frozen.json"), read("summary.json")
    names = {f"{m}-{s}" for m in MODES for s in SEEDS}
    paths = sorted(n + ".json" for n in names | {"candidates", "grid", "validation",
                                                  "summary", "frozen"})
    expected = "".join(f"{digest(DEST / p)}  {p}\n" for p in paths).encode()
    require(expected == (DEST / "SHA256SUMS").read_bytes(), "Контрольные суммы результатов")
    require(report == read("summary.json", DOC) and frozen == read("frozen.json", DOC),
            "Изменились итоги или зафиксированные параметры")
    (tr, val), hashes = development()
    base = read("model.json", OUT)
    ref = read("baseline.json", REPORT)["selected"]
    require(frozen["split_sha256"] == base["split_sha256"] == digest(OUT / "split.json")
            and frozen["baseline"] == dict(C=ref["C"], threshold=ref["threshold"],
                                           sha256=digest(OUT / "model.json"))
            and (base["C"], base["threshold"]) == (ref["C"], ref["threshold"]), "Регрессия")
    require((len(tr), len(val), len(base["vocabulary"])) ==
            (report["train"], report["validation"], report["vocabulary_size"]), "Размеры")
    best = report["selected"]
    require(frozen["options"] == OPTIONS and frozen["messages"] == MODES
            and frozen["seeds"] == SEEDS and frozen["epoch"] == best["epoch"]
            and frozen["thresholds"] == {m: best[m]["threshold"] for m in MODES}, "Настройки")
    raw = verify_search(val, report)
    graphs = [graph(r, hashes) for r in val]
    vocab = set(base["vocabulary"])
    missing = [sum(w for _, c, w in g.edges if c not in vocab) for g in graphs]
    require(sum(missing) == report["unknown_events"] and len(set().union(
        *(g.calls for g in graphs)) - vocab) == report["unknown_types"], "Неизвестные типы")
    records = read("validation.json")
    require(set(records) == set(frozen["networks"]) == names, "Состав моделей")
    for mode, seed in product(MODES, SEEDS):
        name = f"{mode}-{seed}"
        model = load(DEST / (name + ".json"), frozen["networks"][name])
        t = frozen["thresholds"][mode]
        require(all(model[k] == base[k] for k in ("scale", "mean", "vocabulary", "transform",
                                                  "unknown", "split_sha256")), "Преобразования")
        require(model["messages"] is MODES[mode] and model["width"] == OPTIONS["width"]
                and model["seed"] == seed and model["epoch"] == frozen["epoch"]
                and model["threshold"] == t, "Конфигурация модели")
        saved = checked(val, records[name], t)
        close(saved, raw[mode, model["epoch"], seed])
        actual = [predict(model, g) for g in graphs]
        close(saved, [r["score"] for r in actual])
        close(saved, [independent(model, g) for g in graphs])
        require([p["label"] for p in actual] == [r["predicted"] for r in records[name]]
                and [p["unknown_events"] for p in actual] == missing, "Прогнозы сети")
    for other in ("baseline", "control"):
        delta = report["differences"][other]
        values = np.array([r["macro_f1"] for r in best["gnn"]["runs"]])
        values -= (ref["macro_f1"] if other == "baseline" else
                   np.array([r["macro_f1"] for r in best["control"]["runs"]]))
        close(delta["values"], values)
        close([delta["mean"], delta["sd"]], [values.mean(), values.std(ddof=1)])
    print("OK", len(names), "models,", len(names)*len(val), "predictions,",
          len(raw)*len(THRESHOLDS), "metric sets")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()
