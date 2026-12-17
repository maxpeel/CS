"""Независимая проверка границ групп, параметров и сохранённых прогнозов."""
from collections import Counter
from hashlib import sha256
import json

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from baseline import CS, THRESHOLDS, labels, predict
from split_runs import OUT, REPORT, development, graph, inputs


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name):
    return json.loads((OUT / name).read_bytes())


def check_pairs():
    rows, hashes = inputs()
    items = read("split.json")["items"]
    groups = np.array([r["group"] for r in items])
    totals = []
    for row in rows:
        c = Counter()
        for _, call, w in graph(row, hashes).edges:
            c[call] += w
        require(c.total() == int(row["valid"]), "Число событий")
        totals.append(c)
    columns = sorted(set().union(*totals))
    x = np.array([[c[k] for k in columns] for c in totals], dtype=np.int64)
    sizes = x.sum(axis=1)
    n = 0
    for i, v in enumerate(x):
        diff = np.abs(v - x[:i]).sum(axis=1)
        close = diff * 500 <= sizes[i] + sizes[:i]
        require(np.all(groups[:i][close] == groups[i]), "Разделена близкая пара")
        require(np.all(diff > 0), "Совпадение частот в эталонном корпусе")
        n += int(close.sum())
    spec = json.loads((REPORT / "split.json").read_bytes())
    require(spec["limit"] == 0.002 and n == spec["audit"]["close"], "Число близких пар")
    return n


def recalc(y, raw, threshold, ref):
    p = np.array(raw) >= threshold
    cm = confusion_matrix(y, p, labels=[0, 1])
    require(cm.tolist() == ref["matrix"] and len(y) == ref["n"], "Матрица ошибок")
    expected = dict(macro_f1=f1_score(y, p, average="macro"), f1=f1_score(y, p),
                    recall=recall_score(y, p), precision=precision_score(y, p, zero_division=0),
                    fpr=cm[0, 1] / cm[0].sum())
    for key, v in expected.items():
        require(abs(v - ref[key]) < 1e-12, "Метрика " + key)


def checked(rows, records, threshold):
    require([r["run"] for r in rows] == [p["run"] for p in records], "Состав валидации")
    require(labels(rows) == [p["label"] for p in records], "Метки")
    require(all(0 <= p["score"] <= 1 and int(p["score"] >= threshold) == p["predicted"]
                for p in records), "Решения")
    return [p["score"] for p in records]


def verify():
    (tr, val), hashes = development()
    pairs = check_pairs()
    model = read("model.json")
    report = read("baseline.json")
    selected = report["selected"]
    require(model["split_sha256"] == sha256((OUT / "split.json").read_bytes()).hexdigest(),
            "Другая версия разбиения")
    counts = [graph(r, hashes).frequencies() for r in tr]
    vocab = sorted(set().union(*counts))
    require(vocab == model["vocabulary"] and len(vocab) == report["vocabulary_size"], "Словарь")
    x = np.log1p([[c[k] for k in vocab] for c in counts])
    for key, v in [("mean", x.mean(0)), ("scale", np.where(x.std(0) == 0, 1, x.std(0)))]:
        np.testing.assert_allclose(v, model[key], rtol=1e-12, atol=1e-12)
    values = [predict(model, graph(r, hashes)) for r in val]
    records = read("validation.json")
    raw = checked(val, records, model["threshold"])
    np.testing.assert_allclose([p["score"] for p in values], raw, rtol=0, atol=1e-12)
    require(sum(p["unknown_events"] for p in values) == report["unknown_events"], "Новые вызовы")
    grid = read("grid.json")
    candidates = read("candidates.json")
    require([(r["C"], r["threshold"]) for r in grid] ==
            [(c, t) for c in CS for t in THRESHOLDS], "Неполная сетка")
    for c, best in zip(CS, report["best_by_C"], strict=True):
        options = [r for r in grid if r["C"] == c]
        scores = checked(val, candidates[str(c)], best["threshold"])
        for r in options:
            recalc(labels(val), scores, r["threshold"], r)
        require(best == max(sorted(options, key=lambda r: (round(abs(r["threshold"] - 0.5), 3),
                                                         r["threshold"])),
                            key=lambda r: r["macro_f1"]), "Выбор порога")
    require(max(report["best_by_C"], key=lambda r: r["macro_f1"]) == selected
            and model["C"] == selected["C"] and model["threshold"] == selected["threshold"]
            and records == candidates[str(model["C"])], "Выбор модели")
    controls = read("diagnostics.json")
    diagnostics = read("diagnostic_scores.json")
    for name, ref in controls["checks"].items():
        raw = checked(val, diagnostics[name], controls["threshold"])
        recalc(labels(val), raw, controls["threshold"], ref)
        if "held_sources" in ref:
            ix = [i for i, r in enumerate(val) if r["source"] in name.split("_")]
            recalc([int(val[i]["label"]) for i in ix], [raw[i] for i in ix],
                   controls["threshold"], ref["held_sources"])
    for name in ("baseline.json", "diagnostics.json"):
        require(read(name) == json.loads((REPORT / name).read_bytes()), "Итоги " + name)
    print("OK", pairs, "pairs,", len(grid), "settings,", len(diagnostics), "controls,", selected)


if __name__ == "__main__":
    verify()
