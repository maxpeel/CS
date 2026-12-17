"""Сверка прогнозов с графами и независимый пересчёт результатов из сохранённых оценок."""
from collections import Counter
import math

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from evaluate import (DEST, DOC, LOCK, NAMES, OUT, SEEDS, digest, encoded, frozen_models,
                      graph, inputs, read)
from split_runs import development
from verify_baseline import checked, recalc, require
from verify_gnn import independent


def score(model, g):
    if "messages" in model:
        return independent(model, g)
    counts = g.frequencies()
    terms = [(math.log1p(counts[c])-m)*w/s for c, m, s, w in
             zip(model["vocabulary"], model["mean"], model["scale"], model["weights"], strict=True)]
    return expit(math.fsum(terms) + model["intercept"])


def verify():
    development()
    rows, hashes = inputs()
    parts = read(OUT / "split.json")["items"]
    runs = {i["run"] for i in parts if i["part"] == "test"}
    test = [r for r in rows if r["run"] in runs]
    require(len(test) == len(runs) == 297, "Размер теста")
    graphs = [graph(r, hashes) for r in test]
    models = frozen_models()
    report = read(DEST / "summary.json")
    records = read(DEST / "predictions.json")
    manifest = "".join(f"{digest(DEST / p)}  {p}\n" for p in ("predictions.json", "summary.json"))
    require(manifest.encode() == (DEST / "SHA256SUMS").read_bytes(), "Манифест результатов")
    require(encoded(report) == (DOC / "summary.json").read_bytes()
            and report["frozen_sha256"] == digest(LOCK) and report["seeds"] == list(SEEDS)
            and set(report["models"]) == set(records) == set(NAMES), "Состав сравнения")
    require(report["matrix_axes"] == dict(rows="actual", columns="predicted",
                                          order=["clean", "malicious"]), "Оси матрицы")
    vocab = set(models["baseline"]["vocabulary"])
    extra = [sum(w for _, c, w in g.edges if c not in vocab) for g in graphs]
    require(sum(extra) == report["unknown_events"]
            and np.count_nonzero(extra) == report["runs_with_unknown"]
            and len(set().union(*(g.calls for g in graphs)) - vocab) == report["unknown_types"],
            "Неизвестные типы")
    y = np.array([int(r["label"]) for r in test])
    wrong = np.zeros(len(test), dtype=int)
    for name, model in models.items():
        ref = report["models"][name]
        t = model["threshold"]
        raw = checked(test, records[name], t)
        require(t == ref["threshold"] and extra == [r["unknown_events"] for r in records[name]],
                "Порог или неизвестные события")
        recalc(y, raw, t, ref)
        np.testing.assert_allclose(raw, [score(model, g) for g in graphs], rtol=0, atol=1e-12)
        wrong += (np.array(raw) >= t) != y
    for c in (0, 1):
        hist = np.bincount(wrong[y == c], minlength=8).tolist()
        require(hist == report["errors_by_number_of_wrong_models"][str(c)], "Общие ошибки")
    def series(mode):
        return np.array([report["models"][f"{mode}-{s}"]["macro_f1"] for s in SEEDS])
    a, b = series("gnn"), series("control")
    for key, name, values in [("macro_f1", "gnn", a), ("macro_f1", "control", b),
                              ("gnn_minus", "baseline", a-report["models"]["baseline"]["macro_f1"]),
                              ("gnn_minus", "control", a-b)]:
        item = report[key][name]
        np.testing.assert_allclose([*item["values"], item["mean"], item["sd"]],
                                   [*values, values.mean(), values.std(ddof=1)], rtol=0, atol=1e-12)
    verify_errors(read(DEST / "errors.json"), records, test, graphs, wrong, rows, parts, hashes)
    print("OK", len(test)*len(records), "scores, 7 matrices,", np.count_nonzero(wrong),
          "runs with errors")


def verify_errors(data, records, test, graphs, wrong, rows, parts, hashes):
    ids = [i["run"] for i in parts if i["part"] == "train"]
    training = [graph({"run": uid}, hashes).frequencies() for uid in ids]
    label = {r["run"]: int(r["label"]) for r in rows}
    require([e["index"] for e in data["errors"]] == np.flatnonzero(wrong).tolist(), "Список ошибок")
    for e in data["errors"]:
        i = e["index"]
        g = graphs[i]
        uid = test[i]["run"]
        scores = {n: records[n][i]["score"] for n in NAMES}
        names = [n for n in NAMES if records[n][i]["predicted"] != label[uid]]
        counts = g.frequencies()
        require(e["run"] == uid and e["label"] == label[uid] and e["wrong"] == names
                and scores == e["scores"] and e["events"] == counts.total()
                and e["calls"] == len(counts) and e["processes"] == len(g.processes)
                and e["edges"] == len(g.edges), "Описание ошибки")
        distances = [sum(abs(counts[k]-x[k]) for k in counts.keys() | x.keys())
                     / (counts.total()+x.total()) for x in training]
        best = min(distances)
        require(e["distance"] == best and best > 0.002 and e["nearest_labels"] ==
                [label[u] for u, d in zip(ids, distances) if d == best], "Ближайший профиль")
    for s in SEEDS:
        for name in ("baseline", f"control-{s}"):
            changes = Counter()
            for p, q in zip(records[name], records[f"gnn-{s}"], strict=True):
                if p["predicted"] != q["predicted"]:
                    changes[str(p["label"]), "fixed" if q["predicted"] == p["label"] else "added"] += 1
            for c in ("0", "1"):
                require(data["switches"][str(s)][name][c] ==
                        {k: changes[c, k] for k in ("fixed", "added")}, "Парные изменения")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        verify()
