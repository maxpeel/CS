"""Чтение зафиксированного многотомного ZIP EMW-DS без распаковки на диск."""
import re
import struct
import zipfile
import zlib
from contextlib import ExitStack

from acquire import RAW

PARTS = [f"dataset.z{i:02d}" for i in range(1, 10)] + ["dataset.zip"]
LAYOUT = re.compile(r"dataset/(clean|infected)_(idle|simulated)_environment/"
                    r"(clean|infe)_(idle|sim)_([0-9a-f]{4})\.log")


def identity(name):
    m = LAYOUT.fullmatch(name)
    if not m:
        raise ValueError(f"Неизвестный путь в ZIP {name!r}")
    label, scenario, prefix, mode, key = m.groups()
    if not label.startswith(prefix) or not scenario.startswith(mode):
        raise ValueError(f"Несогласованная метка {name!r}")
    return label.upper(), scenario, key


def catalog():
    with zipfile.ZipFile(RAW / PARTS[-1]) as z:
        logs = [x for x in z.infolist() if not x.is_dir()]
    ids = {identity(x.filename) for x in logs}
    if len(ids) != len(logs):
        raise ValueError("Повтор идентификатора журнала")
    return sorted(logs, key=lambda x: x.filename)


def blocks(info):
    """Смещение в каталоге отсчитывается от начала соответствующего тома."""
    identity(info.filename)
    if info.compress_type != 8 or info.flag_bits or not 0 <= info.volume < len(PARTS):
        raise ValueError("Неожиданный формат тома")
    with ExitStack() as stack:
        part = info.volume
        f = stack.enter_context((RAW / PARTS[part]).open("rb"))
        f.seek(info.header_offset)
        header = f.read(30)
        n, extra = struct.unpack_from("<HH", header, 26)
        if header[:4] != b"PK\x03\x04" or f.read(n) != info.filename.encode("ascii"):
            raise ValueError("Неверный локальный заголовок")
        f.seek(extra, 1)
        remaining = info.compress_size
        decoder = zlib.decompressobj(-15)
        total = crc = 0
        while remaining or decoder.unconsumed_tail:
            chunk = decoder.unconsumed_tail
            if not chunk:
                chunk = f.read(min(65536, remaining))
                if not chunk:
                    part += 1
                    if part >= len(PARTS):
                        raise ValueError("Оборванный архив")
                    f = stack.enter_context((RAW / PARTS[part]).open("rb"))
                    continue
                remaining -= len(chunk)
            block = decoder.decompress(chunk, 2**20)
            total += len(block)
            if total > info.file_size or decoder.unused_data:
                raise ValueError("Размер не соответствует каталогу")
            crc = zlib.crc32(block, crc)
            yield block
        if not decoder.eof or crc != info.CRC or total != info.file_size:
            raise ValueError(f"Ошибка целостности {info.filename}")


def batches(chunks):
    tail = b""
    for block in chunks:
        lines = (tail + block).split(b"\n")
        tail = lines.pop()
        if len(tail) > 65536:
            raise ValueError("Слишком длинная строка")
        if lines:
            yield lines
    if tail:
        yield [tail]
