"""Совместный выбор длительности обучения и отдельного порога для каждой архитектуры."""
import json
from statistics import mean, stdev

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from baseline import THRESHOLDS, labels, metrics, predictions
from gnn import fit, forward, pack
from split_runs import OUT, REPORT, development, digest, encoded, graph

DEST = OUT.parent / "05"
DOC = REPORT.parent / "05"
SEEDS = [17, 43, 89]
MODES = {"gnn": True, "control": False}
OPTIONS = dict(width=32, rate=0.01, penalty=0.0005, epochs=[15, 35, 70, 120])


def summarize(values):
    return dict(mean=mean(values), sd=stdev(values))


def select(grid):
    choices = []
    for epoch in OPTIONS["epochs"]:
        result = {}
        for mode in MODES:
            def rank(row):
                return (-row["mean"], abs(round(100 * row["threshold"]) - 50), row["threshold"])
            result[mode] = min((r for r in grid if r["epoch"] == epoch and r["mode"] == mode),
                               key=rank)
        joint = mean(r["mean"] for r in result.values())
        choices.append(dict(epoch=epoch, joint=joint, **result))
    return max(choices, key=lambda r: (r["joint"], -r["epoch"])), choices


def save(name, data):
    path = DEST / name
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encoded(data))
    tmp.replace(path)
    return digest(path)


def train():
    (tr, val), hashes = development()
    base = json.loads((OUT / "model.json").read_bytes())
    split = digest(OUT / "split.json")
    if base["split_sha256"] != split:
        raise ValueError("Регрессия обучалась на другом разбиении")
    transform = {k: base[k] for k in ("vocabulary", "mean", "scale", "unknown", "transform")}
    graphs = [[graph(r, hashes) for r in rows] for rows in (tr, val)]
    if sorted(set().union(*(g.calls for g in graphs[0]))) != transform["vocabulary"]:
        raise ValueError("Словарь не совпадает с обучающей частью")
    y, truth = np.array(labels(tr)), labels(val)
    grid, scores, weights = [], {}, {}
    for mode, messages in MODES.items():
        x, valid = [pack(part, transform, messages) for part in graphs]
        for seed in SEEDS:
            for epoch, params in fit(x, y, seed, **OPTIONS):
                key = mode, epoch, seed
                scores[key] = expit(forward(valid, params)[0])
                weights[key] = params
        for epoch in OPTIONS["epochs"]:
            for t in THRESHOLDS:
                runs = [dict(seed=s, **metrics(truth, scores[mode, epoch, s], t)) for s in SEEDS]
                grid.append(dict(mode=mode, epoch=epoch, threshold=t, runs=runs,
                                 **summarize([r["macro_f1"] for r in runs])))
    best, choices = select(grid)
    epoch = best["epoch"]
    DEST.mkdir(exist_ok=True)
    files, selected = {}, {}
    for mode, messages in MODES.items():
        t = best[mode]["threshold"]
        for seed in SEEDS:
            name = f"{mode}-{seed}"
            params = weights[mode, epoch, seed]
            model = dict(**transform, messages=messages, seed=seed, epoch=epoch, threshold=t,
                         width=OPTIONS["width"], split_sha256=split,
                         weights={k: p.tolist() for k, p in params.items()})
            files[name] = save(name + ".json", model)
            selected[name] = predictions(val, scores[mode, epoch, seed], t)
    save("validation.json", selected)
    save("grid.json", grid)
    save("candidates.json", [dict(mode=m, epoch=e, seed=s, scores=v.tolist())
                             for (m, e, s), v in scores.items()])
    baseline = json.loads((REPORT / "baseline.json").read_bytes())["selected"]
    if (base["C"], base["threshold"]) != (baseline["C"], baseline["threshold"]):
        raise ValueError("Нарушена фиксация регрессии")
    deltas = {}
    for other in ("baseline", "control"):
        diff = [r["macro_f1"] - (baseline if other == "baseline" else
                best["control"]["runs"][i])["macro_f1"] for i, r in enumerate(best["gnn"]["runs"])]
        deltas[other] = dict(values=diff, **summarize(diff))
    report = dict(validation=len(val), train=len(tr), vocabulary_size=len(base["vocabulary"]),
                  unknown_events=sum(valid.unknown), unknown_types=len(set().union(
                      *(g.calls for g in graphs[1])) - set(base["vocabulary"])),
                  selected=best, differences=deltas,
                  search=[dict(epoch=c["epoch"], joint=c["joint"], **{
                      m: {k: c[m][k] for k in ("mean", "sd", "threshold")} for m in MODES})
                          for c in choices])
    save("summary.json", report)
    frozen = dict(split_sha256=split, seeds=SEEDS, options=OPTIONS, epoch=epoch,
                  messages=MODES, thresholds={m: best[m]["threshold"] for m in MODES},
                  baseline=dict(C=base["C"], threshold=base["threshold"],
                                sha256=digest(OUT / "model.json")), networks=files)
    save("frozen.json", frozen)
    names = [name + ".json" for name in files] + [
        "candidates.json", "grid.json", "validation.json", "summary.json", "frozen.json"]
    manifest = "".join(f"{digest(DEST / f)}  {f}\n" for f in sorted(names))
    (DEST / "SHA256SUMS").write_bytes(manifest.encode("ascii"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        train()
