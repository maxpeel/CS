"""Анализ расхождений на одних и тех же запусках после итогового сравнения."""
from collections import Counter

import numpy as np
from scipy.spatial.distance import cdist

from evaluate import DEST, NAMES, SEEDS, development, encoded, graph, preserve, read, test_inputs


def switches(y, before, after):
    """Сколько ошибок исчезло и сколько появилось при замене модели в каждом классе."""
    counts = Counter(zip(y, before, after, strict=True))
    return {str(c): dict(fixed=counts[c, 1-c, c], added=counts[c, c, 1-c]) for c in (0, 1)}


def nearest(tr, cases):
    # Только диагностика по полным частотам в тех же единицах, что и при группировке.
    calls = sorted(set().union(*tr, *cases))
    def matrix(rows):
        return np.array([[r.get(k, 0) for k in calls] for r in rows])
    distances = cdist(matrix(cases), matrix(tr), metric="braycurtis")
    for row in distances:
        yield float(row.min()), np.flatnonzero(row == row.min()).tolist()


def analyze():
    rows, graphs = test_inputs()
    predictions = read(DEST / "predictions.json")
    y = [int(r["label"]) for r in rows]
    labels = {}
    for name in NAMES:
        records = predictions[name]
        if [(p["run"], p["label"]) for p in records] != [(r["run"], c) for r, c in zip(rows, y)]:
            raise ValueError("Неверная привязка прогноза")
        labels[name] = [p["predicted"] for p in records]
    pairs = {}
    for s in SEEDS:
        pairs[str(s)] = {k: switches(y, labels[k], labels[f"gnn-{s}"])
                         for k in ("baseline", f"control-{s}")}
    errors = []
    for i, (row, g) in enumerate(zip(rows, graphs)):
        wrong = [n for n in NAMES if labels[n][i] != y[i]]
        if wrong:
            errors.append(dict(run=row["run"], index=i, label=y[i], wrong=wrong,
                               processes=len(g.processes), calls=len(g.calls),
                               events=g.frequencies().total(), edges=len(g.edges),
                               scores={n: predictions[n][i]["score"] for n in NAMES}))
    if errors:
        (train, _), hashes = development()
        counts = [graph(r, hashes).frequencies() for r in train]
        cases = [graphs[e["index"]].frequencies() for e in errors]
        for e, (distance, indices) in zip(errors, nearest(counts, cases), strict=True):
            e.update(distance=distance, nearest_labels=[int(train[j]["label"]) for j in indices])
    return dict(switches=pairs, errors=errors)


if __name__ == "__main__":
    result = analyze()
    preserve(DEST / "errors.json", encoded(result))
    print(len(result["errors"]), "runs with errors", result["switches"])
