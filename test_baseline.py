"""Учебные примеры для контроля группировки, признаков и оценки."""
from collections import Counter
import json
import unittest

from baseline import fit, metrics, predict, rank
from graphs import RunGraph
from split_runs import assign, components, encoded, validate
from verify_baseline import checked, recalc


def fixture():
    return [dict(run=str(i), label=str(i % 2), source="a" if i % 2 else "b",
                 sample_key=str(i), digest=str(i)) for i in range(30)]


class PartitionTests(unittest.TestCase):
    def test_chain_and_name(self):
        rows = fixture()[:5]
        rows[3]["sample_key"] = rows[0]["sample_key"]
        counts = [Counter(read=k) for k in (1000, 1004, 1008, 3000, 5000)]
        g, _, s = components(rows, counts)
        self.assertEqual(s["close"], 2)
        self.assertEqual(s["mixed_pairs"], 2)
        self.assertEqual(len(set(g[:4])), 1)
        self.assertNotEqual(g[-1], g[0])

    def test_boundary_and_identical(self):
        counts = [Counter(write=k) for k in (499, 501, 501, 505)]
        groups, _, stats = components(fixture()[:4], counts)
        self.assertEqual(stats["equal_counts"], 1)
        self.assertEqual(stats["close"], 3)
        self.assertEqual(len(set(groups)), 2)

    def test_repeatable(self):
        rows = fixture()
        g, edges, _ = components(rows, [Counter(read=k+1) for k in range(len(rows))])
        parts = assign(rows, g)
        self.assertEqual(parts, assign(rows, g))
        self.assertEqual(sum(v["n"] for v in validate(rows, g, parts, edges).values()), 30)

    def test_leak(self):
        rows = fixture()
        parts = ["train", "validation", "test"] * 10
        groups = list(range(30))
        with self.assertRaises(ValueError):
            validate(rows, groups, parts, [(1, 2)])
        for key in ("sample_key", "digest", "run"):
            altered = rows.copy()
            altered[0] = rows[0] | {key: rows[1][key]}
            with self.assertRaises(ValueError):
                validate(altered, groups, parts, [])
        groups[2] = groups[0]
        with self.assertRaises(ValueError):
            validate(rows, groups, parts, [])

    def test_wrong_rows(self):
        with self.assertRaises(ValueError):
            checked(fixture()[:1], [dict(run="outside")], 0.5)


class FrequencyTests(unittest.TestCase):
    def test_roundtrip_unknown_and_distribution(self):
        model = fit([{"ZwRead": k} for k in (1, 2, 5, 8)], [0, 0, 1, 1], 1.0)
        model = json.loads(encoded(model | dict(threshold=0.5)))
        a = RunGraph((("p1", "ZwRead", 8),))
        b = RunGraph((("p1", "ZwRead", 3), ("p2", "ZwFuture", 4), ("p2", "ZwRead", 5)))
        self.assertEqual(model["vocabulary"], ["ZwRead"])
        self.assertEqual(predict(model, a)["label"], 1)
        self.assertEqual(predict(model, a)["score"], predict(model, b)["score"])
        self.assertEqual(predict(model, b)["unknown_events"], 4)

    def test_hand_count(self):
        y = [0, 0, 0, 1, 1]
        raw = [0.2, 0.5, 0.3, 0.8, 0.9]
        m = metrics(y, raw, 0.5)
        self.assertEqual(m["matrix"], [[2, 1], [0, 2]])
        self.assertEqual(m["macro_f1"], 0.8)
        self.assertEqual(m["fpr"], 1/3)
        recalc(y, raw, 0.5, m)
        with self.assertRaises(ValueError):
            recalc(y, raw, 0.5, m | dict(recall=0.7))

    def test_no_alarm(self):
        m = metrics([0, 1], [0.1, 0.2], 0.5)
        self.assertEqual(m["precision"], 0)
        self.assertEqual(m["macro_f1"], 1/3)

    def test_invalid(self):
        for y, raw in [([0], [0.4]), ([0, 1], [0.1]), ([0, 1], [0, float("nan")])]:
            with self.assertRaises(ValueError):
                metrics(y, raw, 0.5)

    def test_ties(self):
        choices = [dict(C=c, threshold=t, macro_f1=0.7)
                   for c, t in [(1, 0.5), (0.1, 0.55), (0.1, 0.45)]]
        self.assertEqual(min(choices, key=rank), choices[-1])


if __name__ == "__main__":
    unittest.main()
