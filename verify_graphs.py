"""Сверка каждого ребра с таблицей событий без повторного вызова построителя."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from hashlib import sha256
import json
from statistics import median

from graphs import CHECKSUMS, DOC, GRAPHS, OUT, RunGraph, kept_runs


def recount(raw, graph):
    """Перечитать канонический нормализованный CSV по байтам, сгруппировать по типу."""
    lines = raw.splitlines()
    if not lines or lines[0] != b"time_raw,process,call,multiplicity":
        raise ValueError("Неверный заголовок таблицы")
    by_call = defaultdict(Counter)
    for line in lines[1:]:
        _, process, call, weight = line.split(b",")
        by_call[call][process] += int(weight)
    expected = {(p.decode(), c.decode()): w for c, group in by_call.items()
                for p, w in group.items()}
    if expected != {(p, c): w for p, c, w in graph.edges}:
        raise ValueError("Рёбра или веса расходятся с CSV")
    if {c.decode(): group.total() for c, group in by_call.items()} != graph.frequencies():
        raise ValueError("Расходятся частоты вызовов")
    return len(lines) - 1


def verify(row):
    key = row["run"]
    raw = gzip.decompress((OUT / (key + ".csv.gz")).read_bytes())
    path = GRAPHS / (key + ".json")
    graph = RunGraph.load(path)
    groups = recount(raw, graph)
    events = sum(w for _, _, w in graph.edges)
    if (sha256(raw).hexdigest() != row["digest"] or groups != int(row["groups"])
            or events != int(row["valid"]) or len(graph.processes) != int(row["processes"])):
        raise ValueError(f"{key}: расхождение с таблицей запусков")
    counts = dict(processes=len(graph.processes), calls=len(graph.calls),
                  nodes=len(graph.processes) + len(graph.calls), edges=len(graph.edges),
                  events=events, rows=groups)
    return counts, graph.calls, f"{sha256(path.read_bytes()).hexdigest()}  {path.name}\n"


def audit(workers):
    rows = kept_runs(DOC / "runs.csv")
    if {p.name for p in GRAPHS.glob("*.json")} != {r["run"] + ".json" for r in rows}:
        raise ValueError("Набор графов не совпадает с набором принятых запусков")
    if {p.name for p in OUT.glob("*.csv.gz")} != {r["run"] + ".csv.gz" for r in rows}:
        raise ValueError("Набор CSV не совпадает с набором принятых запусков")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        counts, calls, checks = zip(*pool.map(verify, rows))
    if CHECKSUMS.read_bytes() != "".join(checks).encode("ascii"):
        raise ValueError("Изменились контрольные суммы графов")
    ref = json.loads((DOC / "summary.json").read_bytes())
    for label, group in [("all", ref["runs"]), *ref["classes"].items()]:
        part = [item for row, item in zip(rows, counts) if label == "all" or row["label"] == label]
        if (len(part) != group["after"] or sum(x["events"] for x in part) != group["events_saved"]
                or sum(x["rows"] for x in part) != group["rows_saved"]):
            raise ValueError(f"Группа {label}: расхождение со сводкой отбора")
    types = len(set().union(*calls))
    if types != ref["call_types"]:
        raise ValueError("Изменилось число типов вызовов")
    totals, ranges = {}, {}
    for field in counts[0]:
        values = [item[field] for item in counts]
        totals[field] = sum(values)
        ranges[field] = [min(values), median(values), max(values)]
    return dict(graphs=len(rows), distinct_calls=types, totals=totals, min_median_max=ranges)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = audit(args.workers)
    report = json.dumps(result, indent=2) + "\n"
    (OUT.parent / "graph_check.json").write_text(report, encoding="ascii", newline="\n")
    print(report, end="")
    if result != json.loads((DOC.parent / "03" / "summary.json").read_bytes()):
        raise ValueError("Полученный результат отличается от сводки графов")
