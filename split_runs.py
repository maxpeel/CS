"""Построение и контроль единственного группового разбиения KernelDriver."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import random

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import pdist

from graphs import DOC, CHECKSUMS, GRAPHS, RunGraph, kept_runs

OUT = GRAPHS.parent / "04"
REPORT = DOC.parent / "04"
PARTS = ("train", "validation", "test")
SEED = 413
LIMIT = 0.002


def encoded(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("ascii")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inputs():
    rows = kept_runs(DOC / "runs.csv")
    checks = CHECKSUMS.read_text("ascii").splitlines()
    hashes = {line.split()[1]: line.split()[0] for line in checks}
    if (set(hashes) != {r["run"] + ".json" for r in rows} or len(checks) != len(rows)
            or any(not r["sample_key"] or not r["digest"] or r["label"] not in ("0", "1")
                   for r in rows)):
        raise ValueError("Неполные входные данные")
    return rows, hashes


def graph(row, hashes):
    name = row["run"] + ".json"
    path = GRAPHS / name
    if digest(path) != hashes[name]:
        raise ValueError("Изменён граф")
    return RunGraph.load(path)


def components(rows, counts):
    # Только для сверки пар. Эта матрица не передаётся в обучение.
    calls = sorted(set().union(*counts))
    x = np.array([[c[k] for k in calls] for c in counts], dtype=float)
    distances = pdist(x, "braycurtis")
    a, b = np.triu_indices(len(rows), 1)
    mask = distances <= LIMIT
    edges = list(zip(a[mask], b[mask]))
    stats = dict(pairs=len(distances), equal_counts=int(np.count_nonzero(distances == 0)),
                 close=len(edges), mixed_pairs=sum(rows[i]["label"] != rows[j]["label"]
                                                  for i, j in edges),
                 sensitivity={str(t): int(np.count_nonzero(distances <= t))
                              for t in (0.001, 0.005)})
    for field in ("sample_key", "digest"):
        seen = {}
        for i, r in enumerate(rows):
            first = seen.setdefault(r[field], i)
            if first != i:
                edges.append((first, i))
        stats[field + "_unique"] = len(seen)
    n = len(rows)
    indices = tuple(zip(*edges)) if edges else ([], [])
    matrix = coo_matrix((np.ones(len(edges)), indices), shape=(n, n))
    size, groups = connected_components(matrix, directed=False)
    stats.update(groups=size, largest=int(np.bincount(groups).max()))
    return groups.tolist(), edges, stats


def assign(rows, groups):
    buckets = defaultdict(list)
    for i, g in enumerate(groups):
        buckets[g].append(i)
    order = sorted(buckets)
    random.Random(SEED).shuffle(order)
    order.sort(key=lambda g: -len(buckets[g]))
    # Пятикратные целевые числа по источникам и классам, без округления.
    keys = [(r["source"], r["label"], "repeat" if len(buckets[g]) > 1 else "single")
            for r, g in zip(rows, groups)]
    totals = Counter(k for pair in keys for k in pair)
    targets = [{k: ratio * v for k, v in totals.items()} for ratio in (3, 1, 1)]
    used = [Counter() for _ in PARTS]
    mapping = {}
    for g in order:
        delta = Counter(k for i in buckets[g] for k in keys[i])

        def cost(j):
            return sum(5*v * (10*used[j][k] - 2*targets[j][k] + 5*v) / targets[j][k]
                       for k, v in delta.items())

        j = min(range(3), key=cost)
        used[j].update(delta)
        mapping[g] = PARTS[j]
    return [mapping[g] for g in groups]


def validate(rows, groups, parts, edges):
    if len(rows) != len(groups) or len(rows) != len(parts) or set(parts) != set(PARTS):
        raise ValueError("Неполное разбиение")
    for values in (groups, *([r[k] for r in rows] for k in ("run", "digest", "sample_key"))):
        seen = {}
        if any(seen.setdefault(key, p) != p for key, p in zip(values, parts)):
            raise ValueError("Пересечение частей")
    if any(parts[i] != parts[j] for i, j in edges):
        raise ValueError("Разделены близкие запуски")
    result = {}
    for part in PARTS:
        ix = [i for i, p in enumerate(parts) if p == part]
        classes = Counter(rows[i]["label"] for i in ix)
        if set(classes) != {"0", "1"}:
            raise ValueError("Потерян класс")
        result[part] = dict(n=len(ix), groups=len({groups[i] for i in ix}),
                            classes=classes, sources=Counter(rows[i]["source"] for i in ix))
    return result


def make_split():
    rows, hashes = inputs()
    counts = [graph(r, hashes).frequencies() for r in rows]
    groups, edges, stats = components(rows, counts)
    parts = assign(rows, groups)
    summary = validate(rows, groups, parts, edges)
    manifest = dict(runs_sha=digest(DOC / "runs.csv"), graphs_sha=digest(CHECKSUMS),
                    items=[dict(run=r["run"], group=g, part=p)
                           for r, g, p in zip(rows, groups, parts)])
    data = encoded(manifest)
    summary.update(seed=SEED, limit=LIMIT, audit=stats, split_sha256=sha256(data).hexdigest())
    return data, summary


def development():
    """Проверить привязку к данным и вернуть только обучение и валидацию."""
    rows, hashes = inputs()
    path = OUT / "split.json"
    spec = json.loads((REPORT / "split.json").read_bytes())
    manifest = json.loads(path.read_bytes())
    items = manifest["items"]
    if (digest(path) != spec["split_sha256"] or manifest["runs_sha"] != digest(DOC / "runs.csv")
            or manifest["graphs_sha"] != digest(CHECKSUMS)
            or [i["run"] for i in items] != [r["run"] for r in rows]):
        raise ValueError("Разбиение или входы изменились")
    parts = [i["part"] for i in items]
    groups = [i["group"] for i in items]
    for p, stats in validate(rows, groups, parts, []).items():
        if stats != spec[p]:
            raise ValueError("Неверный состав части")
    return [[r | {"group": g} for r, g, p in zip(rows, groups, parts) if p == wanted]
            for wanted in PARTS[:2]], hashes


if __name__ == "__main__":
    data, report = make_split()
    OUT.mkdir(exist_ok=True)
    for path, content in [(REPORT / "split.json", encoded(report)), (OUT / "split.json", data)]:
        if path.exists() and path.read_bytes() != content:
            raise ValueError("Разбиение не совпало с сохранённым")
        if not path.exists():
            path.write_bytes(content)
    print(report)
