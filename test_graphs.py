"""Ручные эталоны для графов. Корпус для этих тестов не требуется."""
import io
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from graphs import RunGraph, build, kept_runs
from verify_graphs import recount


EXAMPLE = Path(__file__).resolve().parent / "docs" / "03" / "example.csv"
HEADER = "time_raw,process,call,multiplicity\n"
EDGES = (("p1", "ZwOpenFile", 1), ("p1", "ZwReadFile", 4),
         ("p2", "ZwReadFile", 2), ("p2", "ZwWriteFile", 1))


def sample():
    with EXAMPLE.open(encoding="ascii", newline="") as f:
        return build(f)


class GraphTests(unittest.TestCase):
    def test_hand_count(self):
        graph = sample()
        self.assertEqual(graph.processes, ["p1", "p2"])
        self.assertEqual(graph.calls, ["ZwOpenFile", "ZwReadFile", "ZwWriteFile"])
        self.assertEqual(graph.edges, EDGES)
        self.assertEqual(graph.frequencies(), {"ZwOpenFile": 1, "ZwReadFile": 6, "ZwWriteFile": 1})
        self.assertEqual(graph.frequencies().total(), 8)
        self.assertEqual(recount(EXAMPLE.read_bytes(), graph), 5)

    def test_drawing_labels(self):
        svg = ET.parse(EXAMPLE.with_suffix(".svg"))
        nodes = [n.text for n in svg.findall(".//*[@data-node]")]
        self.assertCountEqual(nodes, sample().processes + sample().calls)
        edges = [(e.get("data-from"), e.get("data-to"), int(e.text))
                 for e in svg.findall(".//*[@data-from]")]
        self.assertCountEqual(edges, EDGES)

    def test_same_frequencies_different_structure(self):
        # Два запуска с одинаковыми суммарными частотами. Порядок столбцов: read, write, open, close.
        shared = "5,p1,ZwReadFile,2\n6,p2,ZwOpenFile,2\n"
        a = build(io.StringIO(HEADER + shared + "5,p1,ZwWriteFile,1\n7,p2,ZwClose,1\n"))
        b = build(io.StringIO(HEADER + shared + "5,p2,ZwWriteFile,1\n7,p1,ZwClose,1\n"))
        self.assertEqual(a.frequencies(), b.frequencies())
        self.assertEqual(a.frequencies().total(), 6)
        self.assertNotEqual(a.edges, b.edges)
        self.assertEqual((len(a.calls) + len(a.processes), len(a.edges)), (6, 4))
        self.assertEqual({p for p, c, _ in a.edges if c in ("ZwReadFile", "ZwWriteFile")}, {"p1"})
        self.assertEqual({p for p, c, _ in b.edges if c in ("ZwReadFile", "ZwWriteFile")},
                         {"p1", "p2"})

    def test_ignore_clock_order_and_grouping(self):
        text = ("9,p2,ZwWriteFile,1\n9,p2,ZwReadFile,2\n"
                "0,p1,ZwReadFile,4\n2,p1,ZwOpenFile,1\n")
        self.assertEqual(build(io.StringIO(HEADER + text)).encode(), sample().encode())

    def test_only_local_keys(self):
        renamed = EXAMPLE.read_text("ascii").replace("p1,", "p77,")
        graph = build(io.StringIO(renamed))
        self.assertEqual(graph.processes, ["p2", "p77"])
        self.assertCountEqual([(p.replace("p77", "p1"), c, w) for p, c, w in graph.edges], EDGES)
        self.assertEqual(set(json.loads(graph.encode())), {"processes", "calls", "edges"})

    def test_new_call_and_large_weight(self):
        text = "0,p1,NtFutureType,9999999999\n1,p1,NtFutureType,1\n0,p1,ZwFutureType,1\n"
        graph = build(io.StringIO(HEADER + text))
        self.assertEqual(graph.edges, (("p1", "NtFutureType", 10_000_000_000),
                                       ("p1", "ZwFutureType", 1)))

    def test_bad_input(self):
        for text in ("", HEADER, HEADER + "2,p1,ZwReadFile,0\n",
                     HEADER + "2,p1,ZwReadFile,1,0\n", HEADER + "2,p0,ZwReadFile,1\n"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                build(io.StringIO(text))
        with self.assertRaisesRegex(ValueError, "строка 3"):
            build(io.StringIO(HEADER + "1,p1,ZwReadFile,1\n2,p2,wrong,3\n"))

    def test_round_trip_and_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "graph.json"
            file.write_bytes(sample().encode())
            self.assertEqual(RunGraph.load(file), sample())
            for bad in [dict(label=1), dict(processes=["p1"]), dict(calls=[]),
                        dict(edges=EDGES + EDGES), dict(edges=[["ZwReadFile", "p1", 4]]),
                        dict(edges=[["p1", "ZwReadFile", True]])]:
                data = json.loads(sample().encode()) | bad
                file.write_bytes((json.dumps(data, separators=(",", ":")) + "\n").encode())
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    RunGraph.load(file)

    def test_recount_detects_redistribution(self):
        # Сумма и частоты верны, но один вызов приписан другому процессу.
        altered = RunGraph((EDGES[0], ("p1", "ZwReadFile", 3), ("p2", "ZwReadFile", 3), EDGES[3]))
        self.assertEqual(altered.frequencies(), sample().frequencies())
        with self.assertRaisesRegex(ValueError, "Рёбра"):
            recount(EXAMPLE.read_bytes(), altered)

    def test_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runs.csv"
            header = "run,reason\n"
            keep = "a" * 20 + ",keep\n"
            path.write_text(header + keep + "b" * 20 + ",no_metadata\n", encoding="ascii")
            self.assertEqual([row["run"] for row in kept_runs(path)], ["a" * 20])
            for rows in (keep + keep, "../outside,keep\n", "c" * 20 + ",no_metadata\n"):
                path.write_text(header + rows, encoding="ascii")
                with self.assertRaises(ValueError):
                    kept_runs(path)


if __name__ == "__main__":
    unittest.main()
