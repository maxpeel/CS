"""Логистическая регрессия по суммам вызовов на одном запуске."""
from collections import Counter
import json
import warnings

import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from split_runs import OUT, development, digest, encoded, graph

CS = (0.01, 0.1, 1.0, 10.0)
THRESHOLDS = tuple(i / 100 for i in range(10, 91, 5))


def matrix(counts, vocabulary):
    return np.log1p([[c.get(k, 0) for k in vocabulary] for c in counts])


def fit(counts, labels, c):
    vocabulary = sorted(set().union(*counts))
    scale = StandardScaler()
    x = scale.fit_transform(matrix(counts, vocabulary))
    model = LogisticRegression(C=c, penalty="l2", solver="lbfgs", tol=1e-8, max_iter=3000)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, labels)
    return dict(vocabulary=vocabulary, mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
                weights=model.coef_[0].tolist(), intercept=model.intercept_.item(), C=c,
                transform="log1p", unknown="ignore", iterations=model.n_iter_.item())


def scores(model, counts):
    x = matrix(counts, model["vocabulary"])
    z = (x - model["mean"]) / model["scale"]
    return expit((z * model["weights"]).sum(axis=1) + model["intercept"])


def predict(model, run_graph):
    values = run_graph.frequencies()
    score = scores(model, [values]).item()
    return dict(score=score, label=int(score >= model["threshold"]),
                unknown_events=sum(values[k] for k in values.keys() - set(model["vocabulary"])))


def metrics(y, scores_, threshold):
    y = np.asarray(y)
    if (set(y) != {0, 1} or y.shape != np.shape(scores_) or not np.isfinite(scores_).all()
            or not 0 <= threshold <= 1):
        raise ValueError("Нужны оба класса и по одной оценке на запуск")
    pred = (np.asarray(scores_) >= threshold).astype(int)
    tn, fp, fn, tp = np.bincount(2*y + pred, minlength=4).tolist()
    f1 = 2*tp / (2*tp + fp + fn)
    return dict(n=len(y), matrix=[[tn, fp], [fn, tp]], precision=tp / (tp + fp) if tp+fp else 0,
                recall=tp / (tp + fn), f1=f1, fpr=fp / (tn + fp),
                macro_f1=(f1 + 2*tn / (2*tn + fp + fn)) / 2)


def rank(item):
    return (-item["macro_f1"], item["C"], abs(round(100*item["threshold"]) - 50),
            item["threshold"])


def predictions(rows, scores_, threshold):
    return [dict(run=r["run"], label=int(r["label"]), score=float(s),
                 predicted=int(s >= threshold)) for r, s in zip(rows, scores_, strict=True)]


def labels(rows):
    return [int(r["label"]) for r in rows]


def save(name, obj):
    dest = OUT / name
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(encoded(obj))
    tmp.replace(dest)


def train():
    (train_rows, val_rows), hashes = development()
    x, v = [[graph(r, hashes).frequencies() for r in part] for part in (train_rows, val_rows)]
    grid, models, candidates = [], {}, {}
    for c in CS:
        model = fit(x, labels(train_rows), c)
        raw = scores(model, v)
        options = [dict(C=c, threshold=t, **metrics(labels(val_rows), raw, t)) for t in THRESHOLDS]
        best = min(options, key=rank)
        grid.extend(options)
        candidates[str(c)] = predictions(val_rows, raw, best["threshold"])
        models[c] = model | dict(threshold=best["threshold"])
    winner = min(grid, key=rank)
    best_model = models[winner["C"]] | dict(split_sha256=digest(OUT / "split.json"))
    save("model.json", best_model)
    save("candidates.json", candidates)
    save("validation.json", candidates[str(winner["C"])])
    unknown = Counter()
    for counts in v:
        unknown.update({k: counts[k] for k in counts.keys() - set(best_model["vocabulary"])})
    report = dict(selected=winner, vocabulary_size=len(best_model["vocabulary"]),
                  unknown_types=len(unknown), unknown_events=unknown.total(),
                  best_by_C=[min((r for r in grid if r["C"] == c), key=rank) for c in CS])
    save("grid.json", grid)
    save("baseline.json", report)
    print(report)


if __name__ == "__main__":
    train()
