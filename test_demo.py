"""Сквозной запуск, обработка ошибок и независимая сверка учебного примера."""
from contextlib import redirect_stderr, redirect_stdout
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

import demo
import gnn
from graphs import RunGraph


EXAMPLE = demo.ROOT / "docs/03/example.csv"
PUBLIC = demo.ROOT / "docs/07"
WEIGHTS = demo.ROOT / "data/05/gnn-17.json"
HEADER = b"time_raw,process,call,multiplicity\n"


class DemoTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "run.csv"
        self.out = self.root / "out"

    def rejected(self, data, message):
        self.file.write_bytes(data)
        errors, output = io.StringIO(), io.StringIO()
        with redirect_stderr(errors), redirect_stdout(output), self.assertRaises(SystemExit) as stop:
            demo.main([str(self.file), "--out", str(self.out)])
        self.assertEqual(stop.exception.code, 2)
        self.assertIn(message, errors.getvalue())
        self.assertEqual(output.getvalue(), "")
        self.assertFalse(self.out.exists())

    def test_empty(self):
        self.rejected(b"", "Пустой файл")
        self.rejected(HEADER, "Нет событий")

    def test_broken_and_labelled(self):
        self.rejected(HEADER + b"1,p1,ZwReadFile,2\n2,p2,ZwClose,0\n", "Некорректная строка 3")
        self.rejected(HEADER.rstrip() + b",label\n1,p1,ZwClose,1,0\n", "Ожидается заголовок")

    def test_gzip_and_bom(self):
        compressed = self.file.with_suffix(".csv.gz")
        compressed.write_bytes(gzip.compress(b"\xef\xbb\xbf" + EXAMPLE.read_bytes()))
        self.assertEqual(demo.read_graph(compressed), demo.read_graph(EXAMPLE))
        compressed.write_bytes(compressed.read_bytes()[:-2])
        with self.assertRaises(EOFError):
            demo.read_graph(compressed)

    def test_unknown(self):
        graph = demo.read_graph(EXAMPLE)
        model = dict(vocabulary=graph.calls, mean=[0]*3, scale=[1]*3, seed=17, messages=True,
                     weights=gnn.initialize(3, 4, 17), threshold=0.5)
        extra = (("p9", "NtFutureType", 7),)
        mixed = RunGraph(graph.edges + extra)
        report = demo.classify(mixed, model)
        self.assertEqual(report["unknown_types"], ["NtFutureType"])
        self.assertEqual(report["unknown_events"], 7)
        self.assertEqual([report[k] for k in ("processes", "events", "call_types", "edges")],
                         [3, 15, 4, 5])
        self.assertEqual(report["score"], demo.classify(graph, model)["score"])
        with self.assertRaisesRegex(ValueError, "Все типы вне словаря"):
            demo.classify(RunGraph(extra), model)

    def test_matrix(self):
        graph = RunGraph((("p1", "ZwWriteFile", 1234), ("p2", "NtFutureType", 7)))
        svg = demo.render(graph, ["NtFutureType"])
        labels = list(ElementTree.fromstring(svg).itertext())
        for value in ("p1", "p2", "ZwWriteFile", "NtFutureType *", "1234", "7"):
            self.assertIn(value, labels)

    def test_published_example(self):
        data = json.loads((PUBLIC / "result.json").read_bytes())
        self.assertEqual(data["graph"]["edges"], [
            ["p1", "ZwOpenFile", 1], ["p1", "ZwReadFile", 4],
            ["p2", "ZwReadFile", 2], ["p2", "ZwWriteFile", 1]])
        self.assertEqual([data[k] for k in ("processes", "events", "call_types", "edges")],
                         [2, 8, 3, 4])
        self.assertEqual([data[k] for k in ("seed", "threshold", "predicted", "unknown_events")],
                         [17, 0.5, 1, 0])
        self.assertAlmostEqual(data["score"], 0.75927, places=5)
        self.assertEqual(data["class_name"], "вредоносный запуск")
        graph = demo.read_graph(EXAMPLE)
        self.assertEqual(json.loads(graph.encode()), data["graph"])
        self.assertEqual(demo.render(graph), (PUBLIC / "graph.svg").read_bytes())

    def test_missing_and_changed_weights(self):
        lock = "docs/05/frozen.json"
        (self.root / lock).parent.mkdir(parents=True)
        (self.root / lock).write_bytes((demo.ROOT / lock).read_bytes())
        with self.assertRaisesRegex(ValueError, "Нет весов"):
            demo.load_model(self.root)
        path = self.root / "data/05/gnn-17.json"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "Изменились"):
            demo.load_model(self.root)

    def test_preserve(self):
        demo.save(self.out, {"events": 2}, b"<svg/>")
        demo.save(self.out, {"events": 2}, b"<svg/>")
        with self.assertRaisesRegex(ValueError, "--out"):
            demo.save(self.out, {"events": 3}, b"changed")
        self.assertEqual(json.loads((self.out / "result.json").read_bytes()), {"events": 2})
        self.assertEqual((self.out / "graph.svg").read_bytes(), b"<svg/>")

    @unittest.skipUnless(WEIGHTS.is_file(), "Для прогноза нужны локальные веса GNN")
    def test_command(self):
        cmd = [sys.executable, str(demo.ROOT / "demo.py"), str(EXAMPLE)]
        run = subprocess.run(cmd, cwd=self.root, capture_output=True, encoding="utf8", timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("вредоносный запуск", run.stdout)
        self.assertIn("0.75927", run.stdout)
        output = self.root / "data/07/demo"
        actual = json.loads((output / "result.json").read_bytes())
        expected = json.loads((PUBLIC / "result.json").read_bytes())
        self.assertAlmostEqual(actual.pop("score"), expected.pop("score"), delta=1e-12)
        self.assertEqual(actual, expected)
        self.assertEqual((output / "graph.svg").read_bytes(), (PUBLIC / "graph.svg").read_bytes())
