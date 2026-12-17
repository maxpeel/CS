"""Проверки формата на учебных фрагментах и на локальных материалах."""
import csv
import gzip
import io
import unittest
import zipfile

import emw
import normalize as n
import stage


def fixture(body, meta=b"C:/Documents/tool.exe,pid=7", create=b""):
    handle = io.BytesIO()
    with zipfile.ZipFile(handle, "w") as z:
        if meta is not None:
            z.writestr("name.txt", meta)
        z.writestr("ZwReadFile.txt", body)
        if create:
            z.writestr("ZwCreateProcessEx.txt", create)
    with zipfile.ZipFile(handle) as z:
        return n.normalize(z)


LINE = b"Time=42,Pid=7,MethodName=ZwReadFile,ProcessName=\\Documents\\tool.exe\r\n"


class Reading(unittest.TestCase):
    def test_incomplete_directory(self):
        self.assertEqual(n.decision("keep", 278), "keep")
        self.assertEqual(n.decision("keep", 274), "incomplete_files")
        self.assertEqual(n.decision("target_unseen", 99), "incomplete_files")
        self.assertEqual(n.decision("no_metadata", 277), "no_metadata")
        self.assertEqual(n.decision("no_valid_events", 1), "no_valid_events")

    def test_repetitions_and_local_ids(self):
        rows, st, _ = fixture(LINE * 3 + LINE.replace(b"42", b"43"))
        self.assertEqual(rows, [(42, "p1", "ZwReadFile", 3), (43, "p1", "ZwReadFile", 1)])
        self.assertEqual((st["reason"], st["valid"]), ("keep", 4))

    def test_bad_lines_and_diagnostic(self):
        body = (LINE + b"Time=42,Pid=Time=43,Pid=\nMethodName=ZwReadFile,ProcessName=X\n"
                + LINE.replace(b"Read", b"Write") + LINE.replace(b"Pid=7", b"Pid=0")
                + LINE.replace(b"\\Documents\\tool.exe", b"") + b"\0\0")
        _, st, sample = fixture(body)
        for k in ("valid", "broken", "missing_fields", "method_mismatch", "invalid_pid",
                  "blank_image", "padding"):
            self.assertEqual(st[k], 1, k)
        self.assertEqual(sample["broken"], ["ZwReadFile.txt", 2])

    def test_ambiguous_process(self):
        other = LINE.replace(b"7,", b"9,")
        rows, st, _ = fixture(LINE + other + other.replace(b"tool", b"new"))
        self.assertEqual((len(rows), st["ambiguous_pid"]), (1, 2))
        self.assertEqual(st["reason"], "keep")
        self.assertEqual(fixture(LINE + LINE.replace(b"tool", b"new") + other)[1]["reason"],
                         "ambiguous_target")

    def test_metadata(self):
        for meta, reason in [(None, "no_metadata"), (b"x", "invalid_metadata"),
                             (b"tool.exe,pid=8", "target_unseen"),
                             (b"test.exe,pid=7", "target_name_mismatch")]:
            self.assertEqual(fixture(LINE, meta)[1]["reason"], reason)

    def test_empty(self):
        self.assertEqual(fixture(b"")[1]["reason"], "no_valid_events")
        for text in ("", ",".join(n.HEADER) + "\n"):
            with self.assertRaises(ValueError):
                list(n.read_run(io.StringIO(text)))

    def test_creation_does_not_replace_caller(self):
        create = b"Time=41,Pid=3,MethodName=ZwCreateProcessEx,ProcessName=parent.exe,arg1=7\n"
        rows, st, _ = fixture(LINE, create=create)
        self.assertEqual(st["joined_args"], 1)
        self.assertIn((41, "p1", "ZwCreateProcessEx", 1), rows)
        self.assertIn((42, "p2", "ZwReadFile", 1), rows)
        self.assertEqual(fixture(LINE, create=create * 2)[1]["reason"], "ambiguous_target")

    def test_chunk_boundary(self):
        stream = io.BytesIO(b"a" * (2**20 - 2) + b"xyz\nb\nc")
        parts = [line for batch in n.batches(stream) for line in batch]
        self.assertEqual([len(x) for x in parts], [2**20 + 1, 1, 1])
        self.assertEqual(list(emw.batches([b"a\nbc", b"d\n"])), [[b"a"], [b"bcd"]])

    def test_unknown_well_formed_call(self):
        data = ",".join(n.HEADER) + "\n42,p1,NtFutureType,1\n"
        self.assertEqual(list(n.read_run(io.StringIO(data))), [(42, "p1", "NtFutureType", 1)])
        with self.assertRaisesRegex(ValueError, "2"):
            list(n.read_run(io.StringIO(data.replace(",1\n", ",0\n"))))

    def test_bad_member(self):
        self.assertIsNone(stage.MEMBER.fullmatch("../ZwReadFile.txt"))
        self.assertIsNone(stage.MEMBER.fullmatch("file.exe"))
        with self.assertRaises(ValueError):
            emw.identity("dataset/clean_idle_environment/invalid.log")


class RealData(unittest.TestCase):
    def check_class(self, label):
        table = n.DOC / "runs.csv"
        if not table.exists():
            self.skipTest("Сначала подготовьте KernelDriver и выполните аудит")
        with table.open(encoding="utf8", newline="") as stream:
            item = next((r for r in csv.DictReader(stream)
                         if r["reason"] == "keep" and r["label"] == label), None)
        self.assertIsNotNone(item)
        self.assertIsNotNone(stage.FOLDER.fullmatch(item["folder"]))
        self.assertEqual(n.run_id(item["folder"]), item["run"])
        archive = item["folder"].replace("/", "_") + ".zip"
        with zipfile.ZipFile(n.CACHE / archive) as z:
            rows, info, _ = n.normalize(z)
        self.assertEqual(info["reason"], "keep")
        for key in ("valid", "missing_fields", "tied_times"):
            self.assertEqual(info[key], int(item[key]), key)
        path = n.OUT / (item["run"] + ".csv.gz")
        with gzip.open(path, "rt", encoding="ascii", newline="") as f:
            self.assertEqual(rows, list(n.read_run(f)))
        self.assertEqual(len(rows), int(item["groups"]))
        self.assertEqual(sum(row[3] for row in rows), int(item["valid"]))

    def test_kernel_clean(self):
        self.check_class("0")

    def test_kernel_infected(self):
        self.check_class("1")

    @unittest.skipUnless((n.RAW / "dataset.zip").exists(), "EMW-DS не загружен")
    def test_emw_catalog_and_crc(self):
        logs = emw.catalog()
        self.assertEqual(len(logs), 2934)
        self.assertEqual(sum(x.file_size for x in logs), 38611991874)
        for label in ("CLEAN", "INFECTED"):
            x = next(x for x in logs if emw.identity(x.filename)[0] == label)
            data = b"".join(emw.blocks(x))
            self.assertTrue(data.startswith(b"Attaching 1 probe...\n"))
            x.CRC ^= 1
            with self.assertRaises(ValueError):
                list(emw.blocks(x))


if __name__ == "__main__":
    unittest.main()
