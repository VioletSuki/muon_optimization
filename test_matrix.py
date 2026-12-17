"""Fast independent checks of synthetic data, matrix maps, updates and CSV contracts."""
import csv
import gzip
import json
import tempfile
import unittest
from itertools import product
from pathlib import Path

import numpy as np

import matrix as mx


def config():
    return json.loads((mx.ROOT / "matrix_config.json").read_text(encoding="utf-8"))


def load(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class MatrixTests(unittest.TestCase):
    def test_zero(self):
        for shape in [(2, 4), (3, 3), (7, 2)]:
            z = np.zeros(shape)
            p, rank = mx.polar(z)
            self.assertEqual(rank, 0)
            np.testing.assert_array_equal(p, z)
            for q in config()["q"]:
                np.testing.assert_array_equal(mx.ns(z, q, 1e-7), z)
                np.testing.assert_array_equal(mx.ns(z, q, 0.), z)
            self.assertIsNone(mx.direction_stats(z, p)["cosine"])
            self.assertIsNone(mx.direction_stats(z, p)["rel_err"])

    def test_diag(self):
        z = np.diag([100., 1.])
        for q, expected in [(4, 0.12949), (5, 0.42753)]:
            distance = np.linalg.norm(mx.ns(z, q, 1e-7) - np.eye(2))
            self.assertAlmostEqual(distance, expected, places=5)

    def test_geometry(self):
        rng = np.random.default_rng(0)
        for (m, n), r in product([(7, 7), (13, 7), (7, 12)], [1, 3, 7]):
            u, v = mx.orthogonal(rng, m, r), mx.orthogonal(rng, n, r)
            s = np.geomspace(1, 0.01, r)
            z = (u * s) @ v.T
            p, rank = mx.polar(z)
            self.assertEqual(rank, r)
            np.testing.assert_allclose(p, u @ v.T, atol=1e-13)
            self.assertAlmostEqual(np.vdot(z, p), sum(s))
            self.assertAlmostEqual(np.linalg.norm(p)**2, r)
            np.testing.assert_allclose(p.T @ p, v @ v.T, atol=1e-13)
            np.testing.assert_allclose(p @ p.T, u @ u.T, atol=1e-13)
            x = s / (np.linalg.norm(s) + 1e-7)
            for q in range(1, 11):
                x = 3.4445 * x - 4.775 * x**3 + 2.0315 * x**5
                d = mx.ns(z, q, 1e-7)
                np.testing.assert_allclose(d, (u * x) @ v.T, atol=2e-10)
                self.assertLessEqual(np.linalg.norm(d), 1.21 * np.sqrt(r) + 1e-10)
                self.assertGreaterEqual(np.vdot(z, d), 0.68 * (np.linalg.norm(z) - 1e-7))

    def test_data_and_gradient(self):
        cfg = config()
        for kappa in cfg["optimize"]["kappas"]:
            a, b, w0 = mx.problem(cfg, 11, kappa)
            self.assertAlmostEqual(np.linalg.cond(a), kappa, places=8)
            star = np.linalg.lstsq(a, b, rcond=None)[0]
            self.assertLess(mx.loss(a, b, star), 1e-24)
            w = w0 + np.random.default_rng(8).standard_normal(w0.shape) / 10
            analytic, diff = mx.grad(a, b, w), np.zeros_like(w)
            h = 1e-5
            for index in np.ndindex(w.shape):
                plus, minus = w.copy(), w.copy()
                plus[index] += h
                minus[index] -= h
                diff[index] = (mx.loss(a, b, plus) - mx.loss(a, b, minus)) / (2*h)
            self.assertLess(np.linalg.norm(analytic - diff) / np.linalg.norm(analytic), 1e-8)

    def test_solvers(self):
        cfg = config()
        data = mx.problem(cfg, 12, 30)
        plain = mx.Solver(cfg, data, "SVD", 0.02)
        matched = mx.Solver(cfg, data, "SVD", 0.02, True)
        for _ in range(256):
            np.testing.assert_array_equal(plain.step(), matched.step())
        for method in mx.methods(cfg):
            solver = mx.Solver(cfg, data, method, 0.02, True)
            for _ in range(3):
                step = solver.step()
                self.assertAlmostEqual(np.linalg.norm(step), np.sqrt(min(solver.w.shape)))
        adam = mx.Solver(cfg, data, "AdamW", 0.01)
        g = mx.grad(*data)
        first = adam.step()
        np.testing.assert_allclose(first, g / (abs(g) + cfg["optimize"]["adamw"]["eps"]))
        sgd = mx.Solver(cfg, data, "SGD", 0.5)
        sgd.step()
        np.testing.assert_allclose(sgd.w, -0.5 * g)
        np.testing.assert_array_equal(data[-1], 0.)

    def test_budgets(self):
        cfg = config()
        for method, beta in [("SVD", 0.), ("SVD", 0.9), ("NS4", 0.9), ("NS5", 0.9)]:
            rows = []
            item = mx.bound_run(cfg, 11, 30, method, beta, 64, lambda **r: rows.append(r))
            self.assertEqual([r["t"] for r in rows], list(range(64)))
            self.assertAlmostEqual(item["avg"], np.mean([r["grad_norm"] for r in rows]))
            self.assertAlmostEqual(item["e0"], rows[0]["err"])
            self.assertLessEqual(item["avg"], item["bound"])
            if beta == 0.:
                exact = item["gap"] / (64 * item["eta"]) + item["L"] * item["eta"] * 16 / 2
                self.assertAlmostEqual(item["bound"], exact)
            for old, new in zip(rows, rows[1:]):
                limit = beta * (old["err"] + item["L"] * item["eta"] * item["B"])
                self.assertLessEqual(new["err"], limit + 1e-10)

    def test_smoke(self):
        cfg = config()
        cfg["q"] = [4, 5]
        cfg["optimize"].update(steps=5, seeds=[13], kappas=[30], tune_seeds=[100])
        cfg["bounds"].update(budgets=[8], seeds=[13])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            mx.fixed(cfg, out)
            mx.bounds(cfg, out)
            mx.optimize(cfg, out)
            self.assertEqual(len(load(out / "bound_steps.csv.gz")), 8 * 4)
            self.assertEqual(len(load(out / "final.csv")), 11)
            self.assertEqual(len(load(out / "curves.csv")), 11 * 6)
            self.assertEqual(len(load(out / "directions.csv.gz")), 9 * 5)
            for item in load(out / "final.csv"):
                self.assertTrue(np.isfinite(float(item["loss"])))
                self.assertGreater(float(item["seconds"]), 0.)


if __name__ == "__main__":
    unittest.main()
