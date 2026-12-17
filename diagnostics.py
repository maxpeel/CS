"""Проверки длины, вклада других процессов и переноса между группами сбора."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile

from baseline import fit, labels, metrics, predictions, save, scores
from normalize import CACHE, META, event, inventory_rows
from split_runs import development, graph, digest


def separate(pair):
    """Найти профиль целевого PID по счётчикам, не сохраняя сам PID."""
    row, hashes = pair
    g = graph(row, hashes)
    profiles = defaultdict(Counter)
    for p, c, w in g.edges:
        profiles[p][c] = w
    folder = row["folder"]
    path = CACHE / (folder.replace("/", "_") + ".zip")
    if digest(path) != inventory_rows()[folder]["cache_sha256"]:
        raise ValueError("Изменён кэш")
    candidates = list(profiles.values())
    with ZipFile(path) as z:
        target = int(META.fullmatch(z.read("name.txt").strip())[2])
        left = set(g.calls)
        while len({tuple(sorted(c.items())) for c in candidates}) > 1:
            # Сначала проверяем небольшие файлы, различающие много профилей.
            def priority(call):
                diversity = len({c[call] for c in candidates})
                size = z.getinfo(call + ".txt").file_size
                return (-(diversity - 1) / (size + 10000), call)

            call = min(left, key=priority)
            left.remove(call)
            total = 0
            for line, count in Counter(z.read(call + ".txt").split(b"\n")).items():
                result = event(line, call.encode("ascii"))
                if isinstance(result, tuple) and result[1] == target:
                    total += count
            candidates = [c for c in candidates if c[call] == total]
            if not candidates:
                raise ValueError("Не найден профиль целевого процесса")
    full = g.frequencies()
    return full, candidates[0], full - candidates[0]


def main():
    (tr, val), hashes = development()
    rows = tr + val
    with ProcessPoolExecutor(max_workers=6) as pool:
        full, target, rest = zip(*pool.map(separate, ((r, hashes) for r in rows), chunksize=8))
    length = [Counter(events=c.total()) for c in full]
    relative = [Counter({k: v * 100000 / c.total() for k, v in c.items()}) for c in full]
    checks, results = {}, {}

    def evaluate(name, features, exclude=()):
        blocked = {r["group"] for r in tr if r["source"] in exclude}
        train = [i for i, r in enumerate(tr) if r["group"] not in blocked]
        x = [features[i] for i in train]
        y = labels([tr[i] for i in train])
        model = fit(x, y, 1.0)
        raw = scores(model, features[len(tr):])
        results[name] = predictions(val, raw, 0.5)
        checks[name] = dict(train=len(y), **metrics(labels(val), raw, 0.5))

    for name, data in [("full", full), ("length", length), ("relative", relative),
                       ("target", target), ("others", rest)]:
        evaluate(name, data)
    # Для каждой пары источников оставляем в обучении только остальные группы.
    sources = [sorted({r["source"] for r in tr if r["label"] == k}) for k in ("0", "1")]
    for a in sources[0]:
        for b in sources[1]:
            name = a + "_" + b
            evaluate(name, full, (a, b))
            held = [p for r, p in zip(val, results[name]) if r["source"] in (a, b)]
            checks[name]["held_sources"] = metrics([p["label"] for p in held],
                                                    [p["score"] for p in held], 0.5)
    report = dict(C=1.0, threshold=0.5, checks=checks,
                  other_fraction=sum(c.total() for c in rest) / sum(c.total() for c in full))
    save("diagnostic_scores.json", results)
    save("diagnostics.json", report)
    print({k: (v["train"], v.get("held_sources", v)["macro_f1"]) for k, v in checks.items()})
    print(report["other_fraction"])


if __name__ == "__main__":
    main()
