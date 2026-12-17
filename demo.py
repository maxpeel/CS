"""Прогноз GNN для одного нормализованного запуска без метки."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import zlib

import gnn
from draw_graph import render
from graphs import build


ROOT = Path(__file__).resolve().parent
CLASSES = ("чистый запуск", "вредоносный запуск")


def read_graph(path):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        if not stream.read(1):
            raise ValueError("Пустой файл")
        stream.seek(0)
        return build(stream)


def load_model(root=ROOT):
    """Берём первую инициализацию из списка, зафиксированного до оценки."""
    lock = json.loads((root / "docs/05/frozen.json").read_bytes())
    seed = lock["seeds"][0]
    name = f"gnn-{seed}"
    path = root / "data/05" / (name + ".json")
    if not path.is_file():
        raise ValueError(f"Нет весов data/05/{path.name}. См. раздел об установке в README.md")
    model = gnn.load(path, lock["networks"][name])
    if (model["seed"] != seed or not model["messages"]
            or model["threshold"] != lock["thresholds"]["gnn"]
            or model["split_sha256"] != lock["split_sha256"]
            or model["epoch"] != lock["epoch"] or model["width"] != lock["options"]["width"]):
        raise ValueError("Параметры сети расходятся с docs/05/frozen.json")
    return model


def classify(graph, model):
    unknown = sorted(set(graph.calls) - set(model["vocabulary"]))
    events = graph.frequencies().total()
    if len(unknown) == len(graph.calls):
        raise ValueError(f"Все типы вне словаря. Событий без признаков {events}. Прогноз невозможен")
    prediction = gnn.predict(model, graph)
    label = prediction["label"]
    return dict(model="GNN", seed=model["seed"], predicted=label, class_name=CLASSES[label],
                score=prediction["score"], threshold=model["threshold"],
                processes=len(graph.processes), events=events, call_types=len(graph.calls),
                edges=len(graph.edges), unknown_types=unknown,
                unknown_events=prediction["unknown_events"], graph=json.loads(graph.encode()))


def save(out, result, svg):
    """Записать оба файла вместе. При повторе оставить идентичные файлы на месте."""
    data = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    files = {"result.json": data.encode("utf8"), "graph.svg": svg}
    if out.exists():
        if all((out / n).is_file() and (out / n).read_bytes() == b for n, b in files.items()):
            return
        raise ValueError("Каталог результата уже существует. Укажите новый каталог через --out")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        for name, blob in files.items():
            (Path(tmp) / name).write_bytes(blob)
        Path(tmp).rename(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Один CSV или CSV.GZ")
    parser.add_argument("--out", type=Path, default=Path("data/07/demo"),
                        help="Новый каталог для result.json и graph.svg")
    args = parser.parse_args(argv)
    try:
        graph = read_graph(args.file)
        result = classify(graph, load_model())
        save(args.out, result, render(graph, result["unknown_types"]))
    except (OSError, EOFError, zlib.error, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(f"Прогноз GNN (seed {result['seed']}) — {result['class_name']}")
    print(f"Оценка {result['score']:.5f}, порог {result['threshold']:.2f}")
    print(f"Процессов {result['processes']}, событий {result['events']}, "
          f"типов вызовов {result['call_types']}, рёбер {result['edges']}")
    if result["unknown_types"]:
        print("Типы вне словаря — " + ", ".join(result["unknown_types"]))
        print(f"Из признаков исключено событий {result['unknown_events']}")
    print(args.out / "result.json")
    print(args.out / "graph.svg")


if __name__ == "__main__":
    # При перенаправлении вывода Windows может выбрать кодировку без кириллицы.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    main()
