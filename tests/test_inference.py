"""Run with python -B -m unittest -v in this directory."""

import csv
import hashlib
import json
import math
import unittest
from decimal import Decimal
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from scanlift import compare


def direct_t(blocks, draws):
    """Rebuild the individual rows in every draw, independently of inference.py."""

    def estimate(sample):
        losses = [d for block in sample for d in block]
        gain = mean(losses)
        scores = [sum(x - gain for x in block) for block in sample]
        return gain, stdev(scores) * math.sqrt(len(sample)) / len(losses)

    gain, se = estimate(blocks)
    roots = []
    for row in draws:
        effect, uncertainty = estimate([blocks[j] for j in row])
        roots.append((effect - gain) / uncertainty)
    roots.sort()
    p = (1 + sum(t >= gain / se for t in roots)) / (len(roots) + 1)
    k = (len(roots) + 1) // 40
    return gain, se, p, [gain - roots[-k] * se, gain - roots[k - 1] * se]


class MostTests(unittest.TestCase):
    def test_paired_and_grouped_against_direct_statistics(self):
        blocks = np.repeat(np.arange(12), [1, 2, 3] * 4)
        ids = np.arange(len(blocks))
        u = np.random.default_rng(42).standard_normal(len(ids))
        base, scans = u + 4.16, np.full(len(ids), 4.0)
        codes = np.column_stack((u + 4.1, u + 4.7))
        for groups in (None, blocks):
            report = compare(ids, base, scans, codes, groups=groups, reps=999)
            unit = ids if groups is None else groups
            g = len(set(unit))
            draws = np.random.default_rng(421).integers(g, size=(999, g))
            for name, losses in (("history", base), ("code", codes.mean(axis=1))):
                by_block = [(losses - scans)[unit == j].tolist() for j in range(g)]
                effect, se, p, ci = direct_t(by_block, draws)
                item = report[name]
                self.assertEqual(item["method"], "bootstrap-t")
                self.assertAlmostEqual(item["gain"], effect)
                self.assertAlmostEqual(item["se"], se)
                self.assertEqual(item["p"], p)
                np.testing.assert_allclose(item["ci95"], ci, atol=1e-14)
            self.assertAlmostEqual(report["code"]["mcse"], 0.30)
            self.assertLess(report["code"]["p"], 0.05)
            self.assertGreater(report["code"]["holm"], 0.05)
            self.assertEqual(report["code"]["holm"], 2 * report["code"]["p"])
            self.assertEqual(report["history"]["holm"], report["history"]["p"])

    def test_unequal_blocks_and_deletion(self):
        report = compare(
            [3, 8, 10, 50],
            [10, 1, 1, 1],
            [2] * 4,
            [[2]] * 4,
            groups=["A", "B", "B", "B"],
        )
        h = report["history"]
        self.assertEqual((report["n"], report["units"]), (4, 2))
        self.assertEqual(h["gain"], 1.25)
        self.assertEqual(h["se"], 3.375)
        self.assertEqual(h["loo_product"], [-1, 2])
        self.assertEqual(h["loo_unit"], [-1, 8])
        self.assertTrue(h["descriptive_only"])
        self.assertEqual(h["method"], "basic")
        self.assertIsNone(report["code"]["mcse"])
        json.dumps(report, allow_nan=False)

    def test_no_pseudoreplication_and_holm_tie(self):
        values = np.arange(1, 21, dtype=float)

        def run(repeat):
            return compare(
                values * 17,
                values,
                np.full(20, 7.5),
                np.tile(values[:, None], (1, repeat)),
            )

        one, repeated = run(1), run(101)
        self.assertEqual(run(1), one)
        self.assertEqual(repeated["n"], 20)
        for key in ("gain", "se", "p", "ci95", "holm"):
            self.assertEqual(one["history"][key], repeated["code"][key])
        for name in ("history", "code"):
            self.assertEqual(one[name]["holm"], 2 * one[name]["p"])

    def test_no_variation(self):
        for x in (0.0, 0.1):
            report = compare(range(12), [x] * 12, [x] * 12, [[x] * 3] * 12)
            json.dumps(report, allow_nan=False)
            for name in ("history", "code"):
                item = report[name]
                self.assertEqual((item["gain"], item["p"], item["holm"]), (0, 1, 1))
                self.assertEqual(item["ci95"], [0, 0])
                self.assertEqual(item["ties"], 12)
                self.assertTrue(item["descriptive_only"])
        result = compare(range(12), [2] * 12, [1] * 12, [[1]] * 12)
        self.assertEqual(result["history"]["method"], "degenerate")
        self.assertEqual(result["history"]["p"], 1)

    def test_bad_input(self):
        class Indexed(list):
            index = [3, 1, 8]

        data = dict(
            product=[1, 3, 8], base=[1, 1, 1], scans=[1, 1, 1], random=[[1, 2]] * 3
        )
        for invalid in (
            dict(product=[1, 3, 1]),
            dict(product=["a", "", "b"]),
            dict(product=[1, 2, np.nan]),
            dict(base=Indexed([1, 2, 3])),
            dict(scans=np.ma.array([1, 2, 3], mask=[0, 0, 1])),
            dict(base=[1, 2]),
            dict(scans=[[1], [2], [3]]),
            dict(base=[1, 2, -1]),
            dict(scans=[1, np.inf, 3]),
            dict(random=[[np.nan]] * 3),
            dict(random=[[1] * 3] * 2),
            dict(random=[]),
            dict(random=[[]] * 3),
            dict(random=[[1] * 3] * 3),
            dict(groups=[1, None, 2]),
            dict(groups=[1] * 3),
            dict(groups=[1, 2]),
            dict(reps=False),
            dict(reps=0),
            dict(seed=-1),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compare(**(data | invalid))

    def test_history_file(self):
        path = Path(__file__).with_name("reference.csv")
        if not path.is_file():
            self.skipTest("optional local B3 data missing")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(
            digest, "b1e36eb9248792271363041535a78e48ee03c1e9f0bf575868594198c9c2d0ee"
        )
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        differences = [Decimal(r["survey_mse"]) - Decimal(r["all_mse"]) for r in rows]
        args = (
            [int(r["product"]) for r in rows],
            [float(r["survey_mse"]) for r in rows],
            [float(r["all_mse"]) for r in rows],
            np.zeros((len(rows), 1)),
        )
        # A placeholder column isolates the history contrast. No real code experiment here.
        h = compare(*args)["history"]
        self.assertAlmostEqual(h["gain"], float(mean(differences)), places=14)
        self.assertAlmostEqual(
            h["se"], float(stdev(differences)) / math.sqrt(28), places=14
        )
        self.assertLess(h["loo_product"][1], 0)
        self.assertAlmostEqual(h["p"], 0.7466)
        blocked = compare(*args, groups=[int(r["week"]) // 13 for r in rows])
        self.assertEqual(blocked["sizes"], [3, 3, 5, 12, 1, 2, 2])
        self.assertGreater(blocked["history"]["loo_unit"][1], 0)

    def test_synthetic_null(self):
        for grouped in (False, True):
            rng = np.random.default_rng(1284)
            groups = np.repeat(np.arange(14), [1, 3] * 7) if grouped else None
            coverage = rejects = 0
            for seed in range(500):
                d = rng.standard_normal(28)
                if grouped:
                    d += rng.standard_normal(14)[groups]
                h = compare(
                    range(28),
                    8 + d,
                    np.full(28, 8.0),
                    np.full((28, 2), 8.0),
                    groups=groups,
                    seed=seed,
                    reps=999,
                )["history"]
                coverage += int(h["ci95"][0] <= 0 <= h["ci95"][1])
                rejects += int(h["p"] <= 0.05)
            self.assertTrue(450 <= coverage <= 495, coverage)
            self.assertTrue(5 <= rejects <= 50, rejects)


if __name__ == "__main__":
    unittest.main()
