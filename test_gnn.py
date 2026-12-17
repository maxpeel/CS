"""Учебные графы с известными частотами, направлениями сообщений и перестановками."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from gnn import digest, fit, forward, initialize, load, objective, pack, predict
from graphs import RunGraph
from train_gnn import MODES, OPTIONS, select


def example(swap=False, rename=False):
    first, second = ("p80", "p3") if rename else ("p1", "p2")
    a, b = (second, first) if swap else (first, second)
    return RunGraph(tuple(sorted([(first, "ZwReadFile", 2), (a, "ZwWriteFile", 1),
                                  (second, "ZwOpenFile", 2), (b, "ZwClose", 1)])))


class NetworkTest(unittest.TestCase):
    def setUp(self):
        self.a, self.b = example(), example(swap=True)
        self.t = dict(vocabulary=self.a.calls, mean=[0]*4, scale=[1]*4)
        self.params = initialize(4, 3, 17)

    def test_messages(self):
        x = pack([self.a], self.t, True)
        expected = np.log1p([[0, 0, 2, 1], [1, 2, 0, 0]]) / 6
        np.testing.assert_allclose(x.incoming.toarray(), expected)
        np.testing.assert_allclose(x.outgoing.toarray(), expected.T / 5)
        np.testing.assert_allclose(x.z, np.log1p([[1, 2, 2, 1]]))
        _, h, types, _ = forward(x, self.params)
        np.testing.assert_allclose(h, np.tanh(expected @ self.params["W"]))
        np.testing.assert_allclose(types, x.z + (expected.T @ h @ self.params["v"]) / 5)

    def test_same_totals(self):
        self.assertEqual(self.a.frequencies(), self.b.frequencies())
        on, off = [pack([self.a, self.b], self.t, flag) for flag in (True, False)]
        np.testing.assert_array_equal(on.z, off.z)
        np.testing.assert_array_equal(on.pool.toarray(), off.pool.toarray())
        self.assertEqual(off.incoming.nnz + off.outgoing.nnz, 0)
        self.assertNotAlmostEqual(*forward(on, self.params)[0], places=10)
        self.assertAlmostEqual(*forward(off, self.params)[0], places=13)

    def test_redistribute_weights(self):
        runs = [RunGraph((("p1", "ZwReadFile", k), ("p2", "ZwReadFile", 6-k)))
                for k in (4, 3)]
        on, off = [pack(runs, self.t, flag) for flag in (True, False)]
        self.assertNotAlmostEqual(*forward(on, self.params)[0])
        self.assertAlmostEqual(*forward(off, self.params)[0])

    def test_permutation_and_batch(self):
        for flag in (True, False):
            x = pack([self.b, example(rename=True), self.a], self.t, flag)
            actual = forward(x, self.params)[0]
            expected = forward(pack([self.a], self.t, flag), self.params)[0].item()
            np.testing.assert_allclose(actual[1:], expected, atol=1e-13, rtol=0)

    def test_unknown(self):
        extra = RunGraph(self.a.edges + (("p9", "NtOther", 7),))
        for flag in (True, False):
            x = pack([self.a, extra], self.t, flag)
            self.assertEqual(x.unknown, [0, 7])
            self.assertAlmostEqual(*forward(x, self.params)[0])
            only = pack([RunGraph((("p9", "NtOther", 7),))], self.t, flag)
            self.assertEqual(only.pool.shape, (1, 0))
            self.assertTrue(np.isfinite(forward(only, self.params)[0]).all())

    def test_gradient(self):
        y = np.array([1, 0])
        eps = 1e-5
        for flag in (True, False):
            x = pack([self.a, self.b], self.t, flag)
            def loss():
                return objective(x, y, self.params, 0.001)
            grads = loss()[1]
            for name, arr in self.params.items():
                for idx in np.ndindex(arr.shape):
                    old = arr[idx]
                    arr[idx] = old + eps
                    high = loss()[0]
                    arr[idx] = old - eps
                    low = loss()[0]
                    arr[idx] = old
                    self.assertAlmostEqual(grads[name][idx], (high-low)/(2*eps), places=8)

    def test_shared_epoch_and_ties(self):
        grid = [dict(mode=m, epoch=e, threshold=t, mean=0.7)
                for m in MODES for e in OPTIONS["epochs"] for t in (0.8, 0.6, 0.4)]
        result, _ = select(grid)
        self.assertEqual(result["epoch"], 15)
        self.assertEqual(result["gnn"]["threshold"], 0.4)
        grid.extend([dict(mode="gnn", epoch=35, threshold=0.5, mean=0.9),
                     dict(mode="control", epoch=70, threshold=0.55, mean=0.95)])
        result, _ = select(grid)
        self.assertEqual(result["epoch"], 70)
        self.assertEqual(result["control"]["threshold"], 0.55)

    def test_fit_and_load(self):
        x = pack([self.a, self.b], self.t, True)
        y = np.array([1, 0])
        steps = dict(fit(x, y, 17, width=3, rate=0.01, penalty=0.001, epochs=[1, 4]))
        self.assertFalse(np.array_equal(steps[1]["W"], steps[4]["W"]))
        model = dict(self.t, width=3, messages=True, threshold=0.5,
                     weights={k: v.tolist() for k, v in steps[4].items()})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            path.write_bytes(json.dumps(model).encode())
            ref = digest(path)
            pred = predict(load(path, ref), self.a)
            self.assertEqual(pred["label"], int(forward(x, steps[4])[0][0] >= 0))
            path.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                load(path, ref)


if __name__ == "__main__":
    unittest.main()
