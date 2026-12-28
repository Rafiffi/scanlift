"""Regression tests at the public API, CLI and saved-report boundaries."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scanlift.cli import compare_csv
from scanlift.run import assess

from scanlift import compare_losses, compare_predictions, reproduce


class Public(unittest.TestCase):
    def test_api_units_and_inputs(self):
        y = [2, 3, 4, 5]
        for metric, gain in [("mae", 0.75), ("mse", -2.25)]:
            answer = compare_predictions(
                range(4), y, np.add(y, 2), [2, 3, 4, 10], metric=metric
            )
            self.assertEqual(answer["metric"], metric)
            self.assertEqual(answer["baseline"]["gain"], gain)
            self.assertTrue(answer["baseline"]["descriptive_only"])
            self.assertNotIn("controls", answer)
            self.assertNotIn("holm", answer["baseline"])
            self.assertNotIn("scans_mse", answer)
            self.assertNotIn("mse", answer["baseline"])
            json.dumps(answer, allow_nan=False)

    def test_signed_cancellation(self):
        for order in [[0, 1, 2], [0, 2, 1], [1, 2, 0]]:
            a = np.array([1e16, 1, 0])[order]
            b = np.array([0, 0, 1e16])[order]
            self.assertEqual(compare_losses(range(3), a, b)["baseline"]["gain"], 1 / 3)

    def test_cli_and_integer_ids_share_seed_order(self):
        base = [2, 6, 6, 1, 8, 1, 8, 0, 7, 7, 7, 6]
        ids = list(range(1, 13))
        direct = compare_predictions(ids, [0] * 12, base, [3] * 12, metric="mae")
        with tempfile.TemporaryDirectory() as where:
            file = Path(where) / "sample.csv"
            csv = "id,actual,baseline,candidate\n" + "".join(
                f"{i},0,{b},3\n" for i, b in zip(ids, base)
            )
            file.write_text(csv)
            self.assertEqual(compare_csv(file, metric="mae"), direct)
            for bad in ("1e-500", "9007199254740993", "NaN", "1e500"):
                file.write_text(csv.replace(",0,", f",{bad},", 1))
                with self.assertRaises(ValueError):
                    compare_csv(file)
        with self.assertRaises(ValueError):
            compare_losses(
                range(3),
                [1] * 3,
                [1] * 3,
                [np.array([True]), np.array([7]), np.array([9])],
            )
        for labels in [ids, list(map(str, ids))]:
            grouped = compare_predictions(
                ids, [0] * 12, base, [3] * 12, groups=labels, metric="mae"
            )
            self.assertEqual(grouped["baseline"], direct["baseline"])
        self.assertEqual(compare_losses(["01", "1", 1], [1] * 3, [1] * 3)["units"], 3)

    def test_module_entry_points(self):
        for module in ("scanlift", "scanlift.run", "scanlift.blocks"):
            check = subprocess.run(
                [sys.executable, "-B", "-Werror", "-m", module, "--help"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(check.returncode, 0, check.stderr)
            self.assertIn("usage:", check.stdout)

    def test_numeric_extremes(self):
        for magnitudes, expected in [([1e20, 1, 1], 1.0), ([1, 1e-19, 1e-19], 1e-19)]:
            row = compare_losses(range(3), magnitudes, [0.0] * 3)["baseline"]
            self.assertEqual(row["loo_row"][0], expected)
            self.assertEqual(row["loo_unit"][0], expected)
        for base, model in [
            ([1e-320] * 3, [1.0] * 3),
            ([2**53 + 1, 1.0, 1.0], [2**53, 1.0, 1.0]),
            ([1e-200, 2e-200, 3e-200], [0.0] * 3),
        ]:
            with self.assertRaises(ValueError):
                compare_losses(range(3), base, model)

    def test_identical_forecasts_no_phantom_wins(self):
        for value in (0.0, 0.1):
            x = np.full(12, value)
            result = assess(
                dict(
                    product=np.arange(12),
                    base=x,
                    scans=x,
                    random=np.tile(x[:, None], 3),
                ),
                reps=999,
            )
            self.assertEqual(result["code"]["change_rmse_pct"], 0.0 if value else None)
            self.assertEqual(result["code"]["wins"], 0)
            self.assertEqual(result["code"]["ties"], 12)
            self.assertEqual(result["code"]["draw_ties"], 3)
            self.assertEqual(result["code"]["win_sign_p"], 1.0)
            self.assertIsNone(result["code"]["paired_t_p"])
            json.dumps(result, allow_nan=False)

    def test_date_index_cannot_masquerade_as_numbers(self):
        class Values(list):
            pass

        y = Values([1, 2, 3])
        for kind in ("int64", "datetime64[ns]", "timedelta64[ns]"):
            y.index = np.array([1, 2, 3], dtype=kind)
            if kind == "int64":
                compare_predictions([1, 2, 3], y, y, y)
            else:
                with self.assertRaises(ValueError):
                    compare_predictions([1, 2, 3], y, y, y)

    def test_csv_and_replay_guards(self):
        with tempfile.TemporaryDirectory() as where:
            csv = Path(where) / "input.csv"
            good = "id,actual,baseline,candidate,group,control_1\na,0,2,0,x,2\nb,1,3,1,y,1\nc,2,4,3,x,3\n"
            csv.write_text(good)
            answer = compare_csv(csv, metric="mae")
            self.assertEqual(answer["units"], 2)
            self.assertAlmostEqual(answer["baseline"]["gain"], 5 / 3)
            self.assertIn("holm", answer["controls"])
            with self.assertRaises(ValueError):
                reproduce(where)
            self.assertEqual(csv.read_text(), good)
            for bad in [
                good.replace("control_1", "group"),
                good.replace(",1,", ",,"),
                good.replace("control_1", "control"),
                good.replace("a,0", "a,nan"),
                good.replace("a,0", "b,0"),
            ]:
                csv.write_text(bad)
                with self.assertRaises(ValueError):
                    compare_csv(csv)
