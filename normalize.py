"""Из таблиц KernelDriver в обезличенные события одного запуска."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import zipfile

from acquire import DOC, RAW
from stage import CACHE, FOLDER, MEMBER

OUT = RAW.parent / "normalized"
AUDIT = RAW.parent / "audit"
HEADER = ["time_raw", "process", "call", "multiplicity"]
ROW = re.compile(rb"Time=([0-9]{1,19}),Pid=([0-9]{1,10}),MethodName=((?:Nt|Zw)[A-Za-z0-9_]+),"
                 rb"ProcessName=([^\x00\r\n]*?)\r?")
ARG = re.compile(rb",arg1=([0-9]{1,10})$")
META = re.compile(rb"([^,\r\n\x00]+),pid=([0-9]{1,10})")
REJECT = ("missing_fields", "broken", "method_mismatch", "invalid_pid", "blank_image",
          "ambiguous_pid")
LIMIT = 2**32 - 1


def event(line, method):
    """Возвращает причину пропуска или проверенные поля одной строки."""
    m = ROW.fullmatch(line)
    if not m:
        return "missing_fields" if line.startswith(b"MethodName=") else "broken"
    if m[3] != method:
        return "method_mismatch"
    pid = int(m[2])
    if not 0 < pid <= LIMIT:
        return "invalid_pid"
    image = m[4]
    arg = None
    if method in (b"ZwCreateProcessEx", b"ZwCreateThread"):
        suffix = ARG.search(image)
        if suffix:
            image = image[:suffix.start()]
            arg = int(suffix[1])
    if not image:
        return "blank_image"
    if b"Time=" in image or b"MethodName=" in image or b",Pid=" in image:
        return "broken"
    return int(m[1]), pid, image.lower(), arg


def batches(f):
    """Деление только по LF. Хвост без LF остаётся отдельным фрагментом."""
    tail = b""
    while block := f.read(2**20):
        parts = (tail + block).split(b"\n")
        tail = parts.pop()
        if parts:
            yield parts
    if tail:
        yield [tail]


def normalize(z):
    counts = Counter()
    names = defaultdict(set)
    grouped = Counter()
    creates = []
    examples = {}
    for name in z.namelist():
        if not MEMBER.fullmatch(name):
            raise ValueError("Недопустимый тип файла")
        if name == "name.txt":
            continue
        method = name[:-4].encode("ascii")
        line_no = 0
        with z.open(name) as f:
            for lines in batches(f):
                counts["fragments"] += len(lines)
                for line, k in Counter(lines).items():
                    if not line.strip(b"\r\x00"):
                        counts["padding"] += k
                        continue
                    result = event(line, method)
                    if isinstance(result, str):
                        counts[result] += k
                        if result not in examples:
                            examples[result] = [name, line_no + lines.index(line) + 1]
                        continue
                    tick, pid, image, arg = result
                    names[pid].add(image)
                    grouped[tick, pid, method] += k
                    if method == b"ZwCreateProcessEx" and arg:
                        creates.extend([(tick, pid, arg)] * k)
                line_no += len(lines)
    targets = Counter(child for _, _, child in creates)
    ambiguous = {pid for pid in names if len(names[pid]) != 1 or targets[pid] > 1}
    keys = {pid: f"p{i}" for i, pid in enumerate(sorted(names.keys() - ambiguous), 1)}
    times = defaultdict(set)
    normalized = []
    for (tick, pid, method), k in grouped.items():
        if pid in ambiguous:
            counts["ambiguous_pid"] += k
            continue
        times[tick].add(method)
        normalized.append((tick, keys[pid], method.decode("ascii"), k))
        counts["valid"] += k
    # Каноническое хранение по типу и локальному ключу, без заявления о порядке.
    normalized.sort(key=lambda t: (t[2], t[1], t[0]))
    meta = z.read("name.txt").strip() if "name.txt" in z.namelist() else b""
    target = META.fullmatch(meta)
    reason = "keep"
    sample_key = ""
    if not normalized:
        reason = "no_valid_events"
    elif not meta:
        reason = "no_metadata"
    elif not target:
        reason = "invalid_metadata"
    else:
        root = int(target[2])
        title = target[1].replace(b"\\", b"/").rsplit(b"/", 1)[-1].lower()
        sample_key = sha256(title).hexdigest()
        if root in ambiguous:
            reason = "ambiguous_target"
        elif root not in keys:
            reason = "target_unseen"
        elif next(iter(names[root])).replace(b"\\", b"/").rsplit(b"/", 1)[-1] != title:
            reason = "target_name_mismatch"
        counts["target_as_arg"] = int(any(c == root and p in keys and p != c
                                          for _, p, c in creates))
    if counts["fragments"] != sum(counts[n] for n in (*REJECT, "padding", "valid")):
        raise ValueError("Ошибка баланса строк")
    stats = {k: counts[k] for k in ("fragments", "padding", *REJECT, "valid", "target_as_arg")}
    stats.update(reason=reason, sample_key=sample_key, processes=len(keys),
                 ambiguous_keys=len(ambiguous), groups=len(normalized),
                 min_time=min(times, default=None), max_time=max(times, default=None),
                 tied_times=sum(len(v) > 1 for v in times.values()),
                 create_args=len(creates),
                 joined_args=sum(p in keys and c in keys and p != c for _, p, c in creates))
    return normalized, stats, examples


def run_id(folder):
    return sha256(folder.encode("ascii")).hexdigest()[:20]


@lru_cache(maxsize=1)
def inventory_rows():
    with (DOC / "inventory.csv").open(encoding="utf8") as f:
        return {r["folder"]: r for r in csv.DictReader(f)}


def decision(reason, files):
    # В этой версии полный каталог содержит 277 файлов вызовов и name.txt.
    # Пустые файлы входят в inventory, но не сохраняются в кэше.
    if reason not in ("no_metadata", "no_valid_events", "invalid_metadata") and files != 278:
        return "incomplete_files"
    return reason


def process(folder):
    match = FOLDER.fullmatch(folder)
    if not match:
        raise ValueError(folder)
    path = CACHE / (folder.replace("/", "_") + ".zip")
    uid = run_id(folder)
    digest = sha256(path.read_bytes()).hexdigest()
    item = inventory_rows()[folder]
    if digest != item["cache_sha256"]:
        raise ValueError("Изменился кэш " + folder)
    audit = AUDIT / f"{uid}.json"
    with zipfile.ZipFile(path) as z:
        rows, info, examples = normalize(z)
    info["reason"] = decision(info["reason"], int(item["files"]))
    dest = OUT / f"{uid}.csv.gz"
    encoded = io.StringIO(newline="")
    w = csv.writer(encoded, lineterminator="\n")
    w.writerow(HEADER)
    w.writerows(rows)
    body = encoded.getvalue().encode("ascii")
    if info["reason"] == "keep":
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(body, compresslevel=1, mtime=0))
        tmp.replace(dest)
    else:
        dest.unlink(missing_ok=True)
    info.update(folder=folder, run=uid, label=int("VirusShare" in match[1]),
                source=match[1], digest=sha256(body).hexdigest(), cache_sha256=digest,
                first_issue=examples)
    audit.write_text(json.dumps(info, sort_keys=True), encoding="utf8")
    return uid


def read_run(file):
    """Чтение распакованного нормализованного CSV без метки. Никакого словаря."""
    r = csv.reader(file, strict=True)
    if next(r, None) != HEADER:
        raise ValueError("Ожидается заголовок " + ",".join(HEADER))
    seen = False
    for i, row in enumerate(r, 2):
        if not (len(row) == 4 and re.fullmatch(r"[0-9]{1,19}", row[0])
                and re.fullmatch(r"p[1-9][0-9]*", row[1])
                and re.fullmatch(r"(?:Nt|Zw)[A-Za-z0-9_]+", row[2])
                and re.fullmatch(r"[1-9][0-9]{0,9}", row[3])):
            raise ValueError(f"Некорректная строка {i}")
        seen = True
        yield int(row[0]), row[1], row[2], int(row[3])
    if not seen:
        raise ValueError("Нет событий")


def main(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    AUDIT.mkdir(parents=True, exist_ok=True)
    with (DOC / "inventory.csv").open(encoding="utf8") as f:
        items = list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n, (uid, item) in enumerate(zip(pool.map(process, [x["folder"] for x in items]), items), 1):
            info = json.loads((AUDIT / f"{uid}.json").read_bytes())
            if info["cache_sha256"] != item["cache_sha256"]:
                raise ValueError("Изменился кэш " + item["folder"])
            if n % 100 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)
