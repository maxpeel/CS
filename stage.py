"""Проверка полного каталога KernelDriver и потоковая упаковка по наблюдениям."""
import csv
import hashlib
import itertools
import os
import re
import shutil
import time
import zipfile
from pathlib import Path

from acquire import RAW, DOC, ensure

ARCHIVE = "KernelDriver.7z"
CACHE = RAW.parent / "cache"
FOLDER = re.compile(r"ProcessId/(ProcessId(?:Clean(?:Hippo|Pippo|Zero)?|VirusShare(?:500|1000)))/([0-9]+)")
MEMBER = re.compile(r"(?:name|(?:Nt|Zw)[a-zA-Z0-9_]+)\.txt")


def library():
    if os.name == "nt":
        os.environ["LIBARCHIVE"] = str(Path(os.environ["SystemRoot"]) / "System32/archiveint.dll")
    import libarchive
    return libarchive


def members(reader):
    for item in reader:
        if item.isdir:
            continue
        folder, filename = item.pathname.rsplit("/", 1)
        if not (item.isfile and FOLDER.fullmatch(folder) and MEMBER.fullmatch(filename)):
            raise ValueError(f"Неожиданный элемент {item.pathname!r}")
        yield folder, filename, item


def inventory(reader):
    result = {}
    for folder, name, item in members(reader):
        sizes = result.setdefault(folder, {})
        if name in sizes or not 0 <= item.size <= 300_000_000:
            raise ValueError(f"Повтор либо неверный размер {item.pathname}")
        sizes[name] = item.size
    return result


def stage():
    ensure([ARCHIVE])
    lib = library()
    path = str(RAW / ARCHIVE)
    with lib.file_reader(path) as reader:
        sizes = inventory(reader)
    CACHE.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(CACHE).free < 5 * 1024**3:
        raise OSError("Нужно место под кэш и результаты")
    print(len(sizes), sum(map(len, sizes.values())), sum(sum(v.values()) for v in sizes.values()))
    seen = set()
    start = time.monotonic()
    with lib.file_reader(path, block_size=1048576) as reader:
        stream = (row for row in members(reader) if row[2].size)
        for folder, entries in itertools.groupby(stream, key=lambda row: row[0]):
            if folder in seen:
                raise ValueError("Нарушена группировка архива")
            seen.add(folder)
            tmp = CACHE / "writing.tmp"
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for _, name, item in entries:
                    entry = zipfile.ZipInfo(name)
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    entry._compresslevel = 1
                    with z.open(entry, "w") as out:
                        for block in item.get_blocks(1048576):
                            out.write(block)
                if {e.filename: e.file_size for e in z.infolist()} != {n:v for n,v in sizes[folder].items() if v}:
                    raise ValueError(folder)
            target = CACHE / (folder.replace("/", "_") + ".zip")
            tmp.replace(target)
            if len(seen) % 50 == 0:
                print(len(seen), round(time.monotonic() - start, 1), flush=True)
    if seen != set(sizes):
        raise ValueError("Неполный набор запусков")
    with (DOC / "inventory.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["folder", "files", "nonempty", "bytes", "cache_sha256"])
        for folder, sizes_by_file in sorted(sizes.items()):
            with (CACHE / (folder.replace("/", "_") + ".zip")).open("rb") as part:
                digest = hashlib.file_digest(part, "sha256").hexdigest()
            w.writerow([folder, len(sizes_by_file), sum(bool(n) for n in sizes_by_file.values()),
                        sum(sizes_by_file.values()), digest])


if __name__ == "__main__":
    stage()
