"""Вторая проверка набора методов и объёма по выводу Windows tar.exe."""
from collections import Counter, defaultdict
import csv
import json
import subprocess

from acquire import DOC, RAW, ensure
from stage import ARCHIVE


def verify(lines):
    folders = defaultdict(dict)
    for line in lines:
        if not line.startswith("-"):
            continue
        fields = line.split()
        folder, filename = fields[-1].rsplit("/", 1)
        if filename in folders[folder]:
            raise ValueError("Повтор пути")
        folders[folder][filename] = int(fields[4])
    with (DOC / "inventory.csv").open(encoding="utf8") as stream:
        inv = {r["folder"]: r for r in csv.DictReader(stream)}
    with (DOC / "runs.csv").open(encoding="utf8") as stream:
        runs = {r["folder"]: r for r in csv.DictReader(stream)}
    if not (folders.keys() == inv.keys() == runs.keys()):
        raise ValueError("Несовпадение списков каталогов")
    all_methods = set.union(*(set(f) for f in folders.values())) - {"name.txt"}
    if len(all_methods) != 277:
        raise ValueError("Изменился набор методов")
    counts = Counter()
    missing = {}
    for folder, sizes in folders.items():
        row = inv[folder]
        if (len(sizes), sum(n > 0 for n in sizes.values()), sum(sizes.values())) != tuple(
                int(row[k]) for k in ("files", "nonempty", "bytes")):
            raise ValueError(folder)
        label = int(folder.split("/")[1].startswith("ProcessIdVirusShare"))
        if label != int(runs[folder]["label"]):
            raise ValueError("Конфликт классов")
        absent = all_methods - sizes.keys()
        if len(absent) == len(all_methods):
            state = "no_valid_events"
        elif "name.txt" not in sizes:
            state = "no_metadata"
        elif absent:
            state = "incomplete_files"
            missing[folder] = len(absent)
        else:
            state = "complete"
        decision = runs[folder]["reason"]
        if state != "complete" and state != decision:
            raise ValueError((folder, state, decision))
        counts[state] += 1
    return dict(directories=len(folders), methods=len(all_methods), counts=counts,
                missing_files=missing, total_files=sum(len(v) for v in folders.values()),
                total_bytes=sum(sum(v.values()) for v in folders.values()))


if __name__ == "__main__":
    ensure([ARCHIVE])
    with subprocess.Popen(["tar.exe", "-tvf", str(RAW / ARCHIVE)], stdout=subprocess.PIPE,
                          encoding="ascii") as proc:
        result = verify(proc.stdout)
    if proc.returncode:
        raise RuntimeError("Не удалось прочитать каталог tar")
    (DOC / "inventory_check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
