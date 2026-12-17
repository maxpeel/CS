"""Контроль балансов и идентичности нормализованных данных. Без разбиения выборки."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from hashlib import sha256
import json
from statistics import median

from acquire import DOC
from normalize import AUDIT, OUT, REJECT, HEADER, run_id
from stage import CACHE


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(folder):
    uid = run_id(folder)
    info = json.loads((AUDIT / f"{uid}.json").read_bytes())
    cache = CACHE / (folder.replace("/", "_") + ".zip")
    require(sha256(cache.read_bytes()).hexdigest() == info["cache_sha256"], folder)
    require(info["label"] == int("VirusShare" in folder) and info["folder"] == folder
            and info["run"] == uid, folder)
    require(info["fragments"] == sum(info[k] for k in ("valid", "padding", *REJECT)), uid)
    path = OUT / f"{uid}.csv.gz"
    require(path.exists() == (info["reason"] == "keep"), uid)
    if path.exists():
        data = gzip.decompress(path.read_bytes())
        require(sha256(data).hexdigest() == info["digest"], uid)
        lines = iter(data.splitlines())
        require(next(lines).decode() == ",".join(HEADER), uid)
        processes, types = set(), set()
        n = total = 0
        # Независимый пересчёт из сохранённых записей, без вызова normalize/read_run.
        for line in lines:
            t, pid, name, amount = line.split(b",")
            processes.add(pid)
            types.add(name)
            total += int(amount)
            n += 1
        require((n, total, len(processes)) == (info["groups"], info["valid"], info["processes"]), uid)
        return info, sorted(x.decode() for x in types)
    return info, []


def profile(rows):
    kept = [r for r in rows if r["reason"] == "keep"]
    def summary(field):
        values = [r[field] for r in kept]
        return [min(values), median(values), max(values)]
    reasons = Counter(r["reason"] for r in rows)
    totals = {k: sum(r[k] for r in rows) for k in ("fragments", "padding", *REJECT, "valid")}
    saved = sum(r["valid"] for r in kept)
    return dict(before=len(rows), after=len(kept), decisions=reasons, line_counts=totals,
                valid_in_rejected=totals["valid"] - saved, events_saved=saved,
                rows_saved=sum(r["groups"] for r in kept),
                unique_names=len({r["sample_key"] for r in kept}),
                unique_normalized=len({r["digest"] for r in kept}),
                with_ties=sum(r["tied_times"] > 0 for r in kept),
                ambiguous_runs=sum(r["ambiguous_keys"] > 0 for r in kept),
                root_arg_matches=sum(r["target_as_arg"] for r in kept),
                creation_args=sum(r["create_args"] for r in kept),
                distinct_endpoints_found=sum(r["joined_args"] for r in kept),
                processes_min_median_max=summary("processes"),
                events_min_median_max=summary("valid"))


def main(workers):
    with (DOC / "inventory.csv").open(encoding="utf8") as f:
        inventory = list(csv.DictReader(f))
    folders = [r["folder"] for r in inventory]
    require(len(folders) == len(set(folders)) == len({run_id(f) for f in folders}) == 2050,
            "Число каталогов")
    records = []
    methods = set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for inv, (record, seen) in zip(inventory, pool.map(verify, folders)):
            require(record["cache_sha256"] == inv["cache_sha256"], inv["folder"])
            if record["reason"] == "keep":
                require(int(inv["files"]) == 278, "Неполный каталог " + inv["folder"])
            methods.update(seen)
            records.append(record)
    kept = [r for r in records if r["reason"] == "keep"]
    require({p.name for p in OUT.glob("*.csv.gz")} == {r["run"] + ".csv.gz" for r in kept},
            "Лишние или отсутствующие нормализованные файлы")
    stats = {"runs": profile(records), "call_types": len(methods),
             "classes": {str(i): profile([r for r in records if r["label"] == i]) for i in (0, 1)},
             "sources": {s: profile([r for r in records if r["source"] == s])
                         for s in sorted({r["source"] for r in records})}}
    for key in ["sample_key", "digest"]:
        groups = defaultdict(set)
        for r in kept:
            groups[r[key]].add(r["label"])
        stats["conflicting_" + key] = sum(len(labels) > 1 for labels in groups.values())
    (DOC / "filtering.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
    fields = ["run", "label", "source", "folder", "reason", "sample_key", "digest",
              "fragments", "padding", *REJECT, "valid", "groups", "processes", "ambiguous_keys",
              "min_time", "max_time", "tied_times", "create_args", "joined_args", "target_as_arg"]
    with (DOC / "runs.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"OK: {len(records)} runs, {len(kept)} normalized files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
