"""Получение только проверенных журналов, таблицы частот и справочника."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
DOC = ROOT / "docs" / "02"
FILES = json.loads((DOC / "files.json").read_text(encoding="utf-8"))


def check(path, meta):
    if path.stat().st_size != meta["size"]:
        raise ValueError(f"Неверный размер {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError(f"SHA-256 не совпадает для {path}")


def ensure(names, download=False):
    RAW.mkdir(parents=True, exist_ok=True)
    for name in names:
        target, meta = RAW / name, FILES[name]
        if not target.exists() and download:
            if shutil.disk_usage(RAW).free < meta["size"] + 1024**3:
                raise OSError("Недостаточно места для загрузки")
            tmp = target.with_suffix(target.suffix + ".partial")
            subprocess.run(["curl.exe", "--fail", "--location", "--silent", "--show-error",
                            "--retry", "3", "--proto", "=https", "--output", str(tmp),
                            meta["url"]], check=True)
            check(tmp, meta)
            tmp.replace(target)
        check(target, meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--all", action="store_true", help="Также проверить EMW-DS и таблицу Linux")
    args = parser.parse_args()
    selected = list(FILES) if args.all else ["KernelDriver.7z"]
    ensure(selected, args.download)
    print(f"SHA-256 OK: {len(selected)}")
