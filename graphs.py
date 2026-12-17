"""Один ориентированный двудольный граф на нормализованный запуск."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re

from normalize import DOC, OUT, read_run


GRAPHS = OUT.parent / "graphs"
CHECKSUMS = OUT.parent / "graphs.sha256"


@dataclass(frozen=True)
class RunGraph:
    """Единственный тип ребра: локальный процесс → тип вызова, вес в событиях."""

    edges: tuple[tuple[str, str, int], ...]

    def __post_init__(self):
        if not self.edges:
            raise ValueError("Нет событий")
        previous = None
        for process, call, weight in self.edges:
            if not (isinstance(process, str) and re.fullmatch(r"p[1-9][0-9]*", process)
                    and isinstance(call, str) and re.fullmatch(r"(Nt|Zw)[A-Za-z0-9_]+", call)
                    and type(weight) is int and weight > 0):
                raise ValueError("Неверное направление, тип узла или вес")
            if previous is not None and (process, call) <= previous:
                raise ValueError("Повтор ребра или нарушен порядок хранения")
            previous = process, call

    @property
    def processes(self):
        return sorted({p for p, _, _ in self.edges})

    @property
    def calls(self):
        return sorted({c for _, c, _ in self.edges})

    def frequencies(self):
        totals = Counter()
        for _, call, weight in self.edges:
            totals[call] += weight
        return totals

    def encode(self):
        graph = dict(processes=self.processes, calls=self.calls, edges=self.edges)
        return (json.dumps(graph, separators=(",", ":")) + "\n").encode("ascii")

    @classmethod
    def load(cls, path):
        """Принимать только каноническую запись, включая точный состав узлов."""
        raw = path.read_bytes()
        obj = json.loads(raw)
        if not isinstance(obj, dict) or not isinstance(obj.get("edges"), list):
            raise ValueError("В графе нет списка рёбер")
        if not all(isinstance(edge, list) and len(edge) == 3 for edge in obj["edges"]):
            raise ValueError("Неверный формат ребра")
        graph = cls(tuple(map(tuple, obj["edges"])))
        if graph.encode() != raw:
            raise ValueError("Граф не соответствует формату или списку узлов")
        return graph


def build(file):
    """Вход — открытый текстовый CSV без метки. Время и порядок не участвуют."""
    weights = Counter()
    for _, process, call, count in read_run(file):
        weights[process, call] += count
    return RunGraph(tuple((p, c, w) for (p, c), w in sorted(weights.items())))


def kept_runs(path):
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [r["run"] for r in rows]
    if len(keys) != len(set(keys)) or not all(re.fullmatch("[0-9a-f]{20}", k) for k in keys):
        raise ValueError("Неверный или повторный ключ запуска")
    kept = [r for r in rows if r["reason"] == "keep"]
    if not kept:
        raise ValueError("Нет принятых запусков")
    return sorted(kept, key=lambda r: r["run"])


def convert(row):
    key = row["run"]
    raw = gzip.decompress((OUT / (key + ".csv.gz")).read_bytes())
    if sha256(raw).hexdigest() != row["digest"]:
        raise ValueError(f"{key}: изменился нормализованный CSV")
    graph = build(io.TextIOWrapper(io.BytesIO(raw), encoding="ascii", newline=""))
    if (len(graph.processes) != int(row["processes"])
            or graph.frequencies().total() != int(row["valid"])):
        raise ValueError(f"{key}: нарушен баланс событий или процессов")
    data = graph.encode()
    dest = GRAPHS / (key + ".json")
    tmp = dest.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return f"{sha256(data).hexdigest()}  {dest.name}\n"


def build_all(workers):
    rows = kept_runs(DOC / "runs.csv")
    if {p.name for p in OUT.glob("*.csv.gz")} != {r["run"] + ".csv.gz" for r in rows}:
        raise ValueError("Состав нормализованных таблиц расходится с отбором")
    GRAPHS.mkdir(parents=True, exist_ok=True)
    if {p.name for p in GRAPHS.glob("*.json")} - {r["run"] + ".json" for r in rows}:
        raise ValueError("В папке графов есть посторонние JSON")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        manifest = "".join(pool.map(convert, rows))
    tmp = CHECKSUMS.with_suffix(".tmp")
    tmp.write_text(manifest, encoding="ascii", newline="\n")
    tmp.replace(CHECKSUMS)
    print(f"Graphs: {len(rows)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--file", type=Path, help="Показать граф одного CSV или CSV.GZ")
    inputs.add_argument("--all", action="store_true", help="Обработать принятые запуски")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.all:
        build_all(args.workers)
    else:
        opener = gzip.open if args.file.suffix.lower() == ".gz" else open
        try:
            with opener(args.file, "rt", encoding="ascii", newline="") as stream:
                print(build(stream).encode().decode("ascii"), end="")
        except (OSError, EOFError, ValueError, csv.Error) as error:
            parser.error(str(error))
