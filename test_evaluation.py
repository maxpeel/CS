"""Проверки состава теста, сохранения прогнозов, парных сравнений и рисунка."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from error_analysis import nearest, switches
from evaluate import DOC, NAMES, preserve, read, select, summarize
from plot_results import figure
from test_graphs import sample


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(run=str(i), label=str(i % 2)) for i in range(4)]
        self.models = {n: dict(threshold=0.5, vocabulary=["ZwReadFile"]) for n in NAMES}
        self.records = {n: [dict(run=str(i), label=i % 2, score=s,
                                 predicted=int(s >= 0.5), unknown_events=2)
                            for i, s in enumerate([0.1, 0.5, 0.8, 0.2])] for n in NAMES}
        self.graphs = [sample()] * 4

    def report(self):
        return summarize(self.records, self.models, self.rows, self.graphs)

    def test_only_test_by_key(self):
        items = [dict(run=k, part=p) for k, p in zip("2130", ["test", "train", "test", "validation"])]
        self.assertEqual(select(self.rows, items), [self.rows[2], self.rows[3]])
        items[0]["run"] = "0"
        with self.assertRaises(ValueError):
            select(self.rows, items)

    def test_boundary_and_counts(self):
        result = self.report()
        m = result["models"]["baseline"]
        self.assertEqual(m["matrix"], [[1, 1], [1, 1]])
        for key in ("precision", "recall", "f1", "macro_f1", "fpr"):
            self.assertEqual(m[key], 0.5)
        self.assertEqual(result["unknown_events"], 8)
        self.assertEqual(result["unknown_types"], 2)
        self.assertEqual(result["errors_by_number_of_wrong_models"]["1"], [1]+[0]*6+[1])

    def test_paired_sd(self):
        self.records["gnn-43"][2].update(score=0.1, predicted=0)
        self.records["gnn-43"][3].update(score=0.8, predicted=1)
        delta = self.report()["gnn_minus"]["control"]
        self.assertEqual(delta["values"], [0, 0.5, 0])
        self.assertAlmostEqual(delta["mean"], 1/6)
        self.assertAlmostEqual(delta["sd"], (1/12)**0.5)

    def test_corrupt_prediction(self):
        original = deepcopy(self.records)
        for key, value in [("score", float("nan")), ("score", -1), ("predicted", 1),
                           ("run", "2"), ("label", 1), ("unknown_events", 1)]:
            self.records = deepcopy(original)
            self.records["control-89"][0][key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.report()

    def test_incomplete(self):
        self.records["gnn-17"].pop()
        with self.assertRaises(ValueError):
            self.report()
        self.records.pop("gnn-17")
        with self.assertRaises(ValueError):
            self.report()

    def test_preserve(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "results.json"
            preserve(p, b"[]")
            preserve(p, b"[]")
            with self.assertRaises(ValueError):
                preserve(p, b"{}")
            self.assertEqual(p.read_bytes(), b"[]")

    def test_error_changes_and_ties(self):
        self.assertEqual(switches([0, 0, 1], [1, 0, 0], [0, 1, 1]),
                         {"0": {"fixed": 1, "added": 1}, "1": {"fixed": 1, "added": 0}})
        self.assertEqual(list(nearest([{"a": 1}, {"a": 4}], [{"a": 2}])), [(1/3, [0, 1])])

    def test_published_figure(self):
        data = read(DOC / "summary.json")
        svg = (DOC / "comparison.svg").read_bytes()
        self.assertEqual(figure(data), svg)
        root = ElementTree.fromstring(svg)
        self.assertEqual(len(root.findall(".//{*}circle")), 7)
        values = list(root.itertext())
        for model in data["models"].values():
            self.assertIn(f"{model['macro_f1']:.4f}".replace(".", ","), values)


if __name__ == "__main__":
    unittest.main()
