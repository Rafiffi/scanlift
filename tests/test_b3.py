"""Cross-check the packaged observations, not just toy data."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scanlift.blocks import shifts
from scanlift.forecast import design, verify
from scanlift.run import report, require_reference

import scanlift
from scanlift import compare

D = Path(scanlift.__file__).parent / "data"


class Reference(unittest.TestCase):
    def test_forecast(self):
        with np.load(D / "main.npz", allow_pickle=False) as z:
            verify(z, Path(__file__).with_name("reference.csv"))
            self.assertEqual(z["random"].shape, (28, 4096))
            self.assertEqual(z["n"].sum(), 105)
            ids, b, s, r = [z[k] for k in ("product", "base", "scans", "random")]
            observed = compare(ids, b, s, r, reps=49999)
            self.assertEqual(observed["history"]["p"], 0.74452)
            self.assertEqual(observed["code"]["p"], 0.59932)
            self.assertEqual(observed["history"]["holm"], 1.0)
            self.assertEqual(observed["code"]["holm"], 1.0)
            self.assertEqual(int((r.mean(axis=1) > s).sum()), 20)
            # Contrast of improvements cancels their common baseline.
            d = (b - s)[:, None] - (b[:, None] - r)
            self.assertAlmostEqual(observed["code"]["gain"], d.mean(), 14)
            self.assertAlmostEqual(
                observed["code"]["mcse"], d.mean(axis=0).std(ddof=1) / 64, 14
            )
            self.assertLess(d.mean(), 0)
            self.assertGreater(np.median(d.mean(axis=0)), 0)
            self.assertEqual(sum(r.mean(axis=0) < s.mean()), 1823)

    def test_controls(self):
        with np.load(D / "calendar_check.npz") as z, np.load(D / "main.npz") as x:
            self.assertEqual(set(x["product"]) - set(z["product"]), {13, 28, 31})
            self.assertEqual(z["n"].sum(), 93)
            kept = np.isin(x["product"], z["product"])
            for k in ("fixed_base", "fixed_scans", "fixed_random"):
                np.testing.assert_array_equal(x[k][kept], z[k])
            self.assertLess(z["fixed_base"].mean(), z["fixed_scans"].mean())
            self.assertLess(z["fixed_scans"].mean(), z["fixed_random"].mean())
        rows = list(shifts(D))
        self.assertEqual([r[0] for r in rows if r[4] < 0.05], [11, 12])
        self.assertTrue(all(r[-1] for r in rows))

    def test_integrity(self):
        require_reference(D)
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)
            for name in ["main.npz", "tree.npz", "tree.json", "calendar_check.npz"]:
                (f / name).write_bytes((D / name).read_bytes())
            with (f / "tree.npz").open("ab") as stream:
                stream.write(b"!")
            with self.assertRaises(ValueError):
                report(f)
            with self.assertRaises(ValueError):
                design(f / "main.npz")
            self.assertFalse((f / "results.json").exists())

    def test_indices(self):
        class Series(list):
            def __init__(self, values, labels):
                super().__init__(values)
                self.index = labels

        ids = [11, 12, 17]
        b = [1.0, 2.0, 3.0]
        r = [[2.0], [3.0], [4.0]]
        for order in [
            [12, 11, 17],
            [12, 12, 17],
            [1, 2, 3],
            ["a", "b", "c"],
            [1, 2, None],
        ]:
            with self.assertRaises(ValueError):
                compare(ids, Series(b, order), b, r)
        for key in ["base", "scans", "random", "groups"]:
            for order in [[12, 11, 17], [12, 12, 17], [11, 12, 999]]:
                args = dict(product=ids, base=b, scans=b, random=r, groups=ids)
                args[key] = Series(args[key], order)
                with self.assertRaises(ValueError):
                    compare(**args)
        self.assertEqual(compare(ids, b, b, r), compare(ids, Series(b, ids), b, r))
        self.assertEqual(compare(ids, b, b, r), compare(ids, b, b, Series(r, ids)))
        self.assertEqual(
            compare(ids, b, b, r),
            compare(Series(ids, [0, 1, 2]), Series(b, [0, 1, 2]), b, r),
        )
        with self.assertRaises(ValueError):
            compare(Series(ids, [0, 1, 2]), Series(b, [1, 0, 2]), b, r)

    def test_mask(self):
        x = np.ones(12)
        with self.assertRaises(ValueError):
            compare(range(12), np.ma.array(x, mask=x == 1), x, x[:, None])

    def test_saved_tree(self):
        with np.load(D / "tree.npz") as z:
            self.assertEqual(z["random"].shape, (56, 1))
            test = compare(z["product"], z["base"], z["scans"], z["random"], reps=49999)
            self.assertIsNone(test["code"]["mcse"])
            self.assertEqual(test["code"]["p"], 0.24648)
            self.assertEqual(test["history"]["p"], 0.0028)
            self.assertAlmostEqual(test["code"]["gain"], 0.006283887003280304)
