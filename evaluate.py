"""Итоговое сравнение на заранее отложенных запусках. Обучения и подбора здесь нет."""
from collections import Counter
from hashlib import sha256
import json
from statistics import mean, stdev

from threadpoolctl import threadpool_limits

import baseline
import gnn
from split_runs import OUT, REPORT, development, digest, encoded, graph, inputs

NET = OUT.parent / "05"
DEST = OUT.parent / "06"
DOC = REPORT.parent / "06"
LOCK = REPORT.parent / "05" / "frozen.json"
SEEDS = (17, 43, 89)
MODES = ("gnn", "control")
NAMES = ("baseline",) + tuple(f"{m}-{s}" for m in MODES for s in SEEDS)


def read(path):
    return json.loads(path.read_bytes())


def frozen_models():
    lock = read(LOCK)
    if (LOCK.read_bytes() != (NET / "frozen.json").read_bytes()
            or digest(OUT / "split.json") != lock["split_sha256"]
            or digest(OUT / "model.json") != lock["baseline"]["sha256"]
            or lock["seeds"] != list(SEEDS) or set(lock["networks"]) != set(NAMES[1:])):
        raise ValueError("Изменилось разбиение или состав моделей")
    base = read(OUT / "model.json")
    if (base["split_sha256"] != lock["split_sha256"] or len(base["vocabulary"]) != 174
            or any(base[k] != lock["baseline"][k] for k in ("threshold", "C"))):
        raise ValueError("Неверная конфигурация регрессии")
    models = {"baseline": base}
    for name in NAMES[1:]:
        mode, seed = name.split("-")
        model = gnn.load(NET / (name + ".json"), lock["networks"][name])
        expected = dict(epoch=lock["epoch"], width=lock["options"]["width"], seed=int(seed),
                        threshold=lock["thresholds"][mode], messages=lock["messages"][mode])
        if (any(model[k] != v for k, v in expected.items()) or
                any(model[k] != base[k] for k in
                    ("vocabulary", "mean", "scale", "transform", "unknown", "split_sha256"))):
            raise ValueError("Нарушена фиксация сети")
        models[name] = model
    return models


def select(rows, items):
    by_run = {r["run"]: r for r in rows}
    ids = [i["run"] for i in items]
    if len(by_run) != len(rows) or len(ids) != len(rows) or set(ids) != set(by_run):
        raise ValueError("Нарушено соответствие запусков")
    return [by_run[i["run"]] for i in items if i["part"] == "test"]


def test_inputs():
    development()
    rows, hashes = inputs()
    items = read(OUT / "split.json")["items"]
    test = select(rows, items)
    if (Counter(baseline.labels(test)) != {0: 182, 1: 115}
            or len({i["group"] for i in items if i["part"] == "test"}) != 257):
        raise ValueError("Изменился состав теста")
    return test, [graph(row, hashes) for row in test]


def predict_all(models, rows, graphs):
    result = {}
    for name, model in models.items():
        predict = baseline.predict if name == "baseline" else gnn.predict
        values = []
        for r, g in zip(rows, graphs, strict=True):
            p = predict(model, g)
            values.append(dict(run=r["run"], label=int(r["label"]), predicted=p["label"],
                               score=p["score"], unknown_events=p["unknown_events"]))
        result[name] = values
    return result


def spread(values):
    return dict(values=values, mean=mean(values), sd=stdev(values))


def summarize(records, models, rows, graphs):
    if set(records) != set(NAMES):
        raise ValueError("Нужны все семь моделей")
    known = set(models["baseline"]["vocabulary"])
    unknown = Counter()
    missing = []
    for g in graphs:
        counts = {k: v for k, v in g.frequencies().items() if k not in known}
        unknown.update(counts)
        missing.append(sum(counts.values()))
    y = baseline.labels(rows)
    results = {}
    votes = Counter()
    for name in NAMES:
        t = models[name]["threshold"]
        scores = []
        for r, p, n in zip(rows, records[name], missing, strict=True):
            s = p["score"]
            if (p["run"] != r["run"] or p["label"] != int(r["label"])
                    or not 0 <= s <= 1 or p["predicted"] != int(s >= t)
                    or p["unknown_events"] != n):
                raise ValueError("Ошибка в сохранённом прогнозе")
            scores.append(s)
            votes[r["run"]] += int(p["predicted"] != p["label"])
        results[name] = dict(threshold=t, **baseline.metrics(y, scores, t))
    by_mode = {m: spread([results[f"{m}-{s}"]["macro_f1"] for s in SEEDS]) for m in MODES}
    differences = {}
    for other in ("baseline", "control"):
        ref = ([results["baseline"]["macro_f1"]] * len(SEEDS) if other == "baseline"
               else by_mode[other]["values"])
        differences[other] = spread([a-b for a, b in zip(by_mode["gnn"]["values"], ref)])
    errors = {str(c): [sum(votes[r["run"]] == k for r in rows if int(r["label"]) == c)
                       for k in range(len(NAMES)+1)] for c in (0, 1)}
    return dict(frozen_sha256=digest(LOCK), seeds=SEEDS, models=results,
                matrix_axes=dict(rows="actual", columns="predicted", order=["clean", "malicious"]),
                macro_f1=by_mode, gnn_minus=differences, errors_by_number_of_wrong_models=errors,
                unknown_types=len(unknown), unknown_events=unknown.total(),
                runs_with_unknown=sum(n > 0 for n in missing))


def preserve(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Сохранённый результат отличается: {path.name}")
    else:
        path.write_bytes(data)


def evaluate():
    models = frozen_models()
    rows, graphs = test_inputs()
    records = predict_all(models, rows, graphs)
    DEST.mkdir(exist_ok=True)
    path = DEST / "predictions.json"
    preserve(path, encoded(records))
    report = summarize(read(path), models, rows, graphs)
    preserve(DEST / "summary.json", encoded(report))
    manifest = "".join(f"{digest(DEST / n)}  {n}\n" for n in ("predictions.json", "summary.json"))
    preserve(DEST / "SHA256SUMS", manifest.encode("ascii"))
    DOC.mkdir(exist_ok=True)
    preserve(DOC / "summary.json", encoded(report))
    print(len(rows), "runs,", len(rows)*len(models), "predictions,", sha256(manifest.encode()).hexdigest())


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
