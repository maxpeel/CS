"""Сверка EMW-DS по полному вектору счётчиков, без приписывания PID именам."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import re

from acquire import RAW, FILES, DOC, ensure
from emw import catalog, identity, batches, blocks


def summarize(info):
    label, scenario, key = identity(info.filename)
    counts = Counter()
    extras = Counter()
    tokens = set()
    total = 0
    for lines in batches(blocks(info)):
        total += len(lines)
        for line, n in Counter(lines).items():
            if not line:
                extras["blank"] += n
            elif line == b"Attaching 1 probe...":
                extras["header"] += n
            elif m := re.fullmatch(rb"(.+): ([0-9]{1,6})", line):
                counts[int(m[2])] += n
                if re.fullmatch(rb"[a-f0-9]{15}", m[1]):
                    tokens.add(m[1])
            else:
                extras["other"] += n
    return label, scenario, key, counts, extras, total, tokens


def main():
    ensure([k for k in FILES if k != "KernelDriver.7z"])
    mapping = {}
    for row in (RAW / "syscall_64.tbl").read_text("utf8").splitlines():
        if row[:1].isdigit():
            num, abi, name, *_ = row.split()
            if abi in ("common", "64"):
                mapping[name] = int(num)
    hist = defaultdict(list)
    with (RAW / "ebpf_malware.csv").open(encoding="utf8", newline="") as f:
        r = csv.reader(f)
        fields = next(r)
        assert fields[0] == "run_id" and fields[-1] == "label"
        ids = [mapping[k] for k in fields[1:-1]]
        for row in r:
            if len(row) != len(fields):
                raise ValueError("Неверная длина строки CSV")
            hist[row[-1], tuple(map(int, row[1:-1]))].append(row[0])
    source = Counter()
    signatures = {}
    report = defaultdict(Counter)
    for (label, _), values in hist.items():
        source[label] += len(values)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, (label, scenario, key, counts, extras, total, tokens) in enumerate(
                pool.map(summarize, catalog()), 1):
            signatures[label, key, scenario] = tokens
            c = report[label + "_" + scenario]
            c.update(extras)
            c["files"] += 1
            c["lines"] += total
            c["events"] += sum(counts.values())
            c["unmapped_events"] += sum(counts[k] for k in counts.keys() - set(ids))
            vector = tuple(counts[k] for k in ids)
            candidates = hist[label, vector]
            if candidates and not (counts.keys() - set(ids)):
                c["counter_match"] += 1
                candidates.pop()
            else:
                c["unmatched"] += 1
            if i % 200 == 0:
                print(i, flush=True)
    extra = Counter()
    for (label, _), values in hist.items():
        extra[label] += len(values)
    overlap = Counter()
    for (label, key, mode), values in signatures.items():
        if mode == "idle" and values & signatures[label, key, "simulated"]:
            overlap[label] += 1
    output = dict(columns=len(ids), csv_labels=source, csv_unmatched=extra,
                  common_hex15_for_same_suffix=overlap, logs=report)
    (DOC / "emw_check.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
