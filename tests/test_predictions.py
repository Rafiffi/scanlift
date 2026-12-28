"""Tests for held-out predictions. Run with unittest after installation."""

import unittest
from fractions import Fraction

import numpy as np
from scanlift.inference import compare
from scanlift.predictions import compare_predictions


class Indexed(list):
    """A labelled input without an optional dataframe dependency."""

    def __init__(self, values, keys):
        super().__init__(values)
        self.index = keys


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.data = dict(
            ids=[5, 6, 8, 9],
            actual=[1, 4, 0, 9],
            baseline=[4, 4, 0, 9],
            candidate=[2, 2, 1, 8],
        )
        self.draws = [[1, 3], [2, 4], [0, -3], [8, 11]]
        self.options = dict(groups=["x", "y", "y", "z"], seed=7, reps=79)

    def test_gain_changes_sign_by_metric_and_scales_by_degree(self):
        # Baseline absolute errors sum to 3, candidate errors to 5.
        # Their squared sums are 9 and 7 respectively.
        for metric, gain, power in (("mae", -0.5, 1), ("mse", 0.5, 2)):
            for scale, shift in ((1, 0), (-8, 13), (2.0**-80, 0)):
                data = self.data.copy()
                for key in ("actual", "baseline", "candidate"):
                    data[key] = shift + scale * np.array(data[key])
                with self.subTest(metric=metric, scale=scale):
                    result = compare_predictions(**data, metric=metric, **self.options)
                    self.assertEqual(result["metric"], metric)
                    self.assertEqual(
                        result["history"]["gain"], gain * abs(scale) ** power
                    )
                    self.assertIsNone(result.get("code"))

    def test_exact_integer_oracle(self):
        rng = np.random.default_rng(1284)
        for k in range(64):
            n = 3 + k % 13
            ids = rng.permutation(n)
            y, b, c, u, v = rng.integers(-500, 501, (5, n), dtype=np.int16)
            for metric, degree in (("mse", 2), ("mae", 1)):

                def total(pred):
                    return sum(abs(int(a) - int(p)) ** degree for a, p in zip(y, pred))

                history = Fraction(total(b) - total(c), n)
                code = Fraction(total(u) + total(v) - 2 * total(c), 2 * n)
                for draws in (None, np.column_stack((u, v))):
                    result = compare_predictions(
                        ids, y, b, c, draws, metric=metric, groups=ids % 3, reps=79
                    )
                    self.assertEqual(result["history"]["gain"], float(history))
                    if draws is not None:
                        self.assertEqual(result["code"]["gain"], float(code))

    def test_full_report_from_hand_calculated_losses(self):
        for metric, base, candidate, controls in (
            ("mse", [9, 0, 0, 0], [1, 4, 1, 1], [[0, 4], [4, 0], [0, 9], [1, 4]]),
            ("mae", [3, 0, 0, 0], [1, 2, 1, 1], [[0, 2], [2, 0], [0, 3], [1, 2]]),
        ):
            expected = compare(
                self.data["ids"], base, candidate, controls, **self.options
            )
            data = self.data | {"controls": self.draws} | self.options
            for name in (
                "ids",
                "actual",
                "baseline",
                "candidate",
                "controls",
                "groups",
            ):
                data[name] = Indexed(data[name], list("abcd"))
            with self.subTest(metric=metric):
                result = compare_predictions(**data, metric=metric)
                self.assertEqual(result, expected | {"metric": metric})

    def test_unsigned_and_read_only_inputs(self):
        data = {k: np.array(v, dtype=np.uint8) for k, v in self.data.items()}
        data["controls"] = np.array(self.draws, dtype=np.float32)
        for v in data.values():
            v.setflags(write=False)
        result = compare_predictions(**data, reps=79)
        self.assertEqual(result["history"]["gain"], 0.5)
        self.assertEqual(result["code"]["gain"], 1.0)

    def test_row_identity(self):
        data = self.data | {"controls": self.draws} | self.options
        for name in ("actual", "baseline", "candidate", "controls", "groups"):
            for keys in ([5, 6, 9, 8], [5, 6, 8, 8], [5, 6, 8, None]):
                with self.subTest(name=name, keys=keys), self.assertRaises(ValueError):
                    compare_predictions(**(data | {name: Indexed(data[name], keys)}))
        with self.assertRaises(ValueError):
            compare_predictions(**(data | {"ids": Indexed(data["ids"], [0, 0, 1, 2])}))

    def test_check_row_keys_before_array_conversion(self):
        class Misaligned:
            index = [6, 5, 8, 9]

            def __array__(self, *args, **kwargs):
                raise AssertionError("an invalid index was discarded")

        with self.assertRaises(ValueError):
            compare_predictions(**self.data, controls=Misaligned(), reps=79)

    def test_invalid_inputs(self):
        masked = np.ma.array([1, 2, 3, 4], mask=[0, 0, 1, 0])
        rows = [np.ma.array([1, 2], mask=[0, 1])] * 4
        for invalid in (
            dict(metric="rmse"),
            dict(metric=["mse"]),
            dict(ids=[1, 2, 1, 3]),
            dict(baseline=[[1]] * 4),
            dict(candidate=[1]),
            dict(actual=0),
            dict(controls=np.empty((4, 0))),
            dict(controls=np.zeros((4, 4))),
            dict(controls=np.zeros((2, 4))),
            dict(controls=[1, 2, 3, 4]),
            dict(actual=masked),
            dict(controls=rows),
            dict(baseline=[1, 2, None, 4]),
            dict(candidate=[1, 2, np.inf, 4]),
            dict(controls=[[0, np.nan]] * 4),
            dict(actual=[1, 2, 3, True]),
            dict(candidate=[1, 2, 3, "4"]),
            dict(candidate=[1j] * 4),
            dict(controls=[[0, False]] * 4),
            dict(actual=np.arange(4).astype("timedelta64[ns]")),
            dict(controls=[np.array([1], dtype="timedelta64[ns]")] * 4),
            dict(baseline=[2**53 + 1] * 4),
            dict(candidate=np.full(4, 2**53 + 1)),
            dict(controls=[[1e200]] * 4),
            dict(actual=[0] * 4, candidate=[1e-200] * 4),
            dict(actual=[1e308] * 4, baseline=[-1e308] * 4, metric="mae"),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                compare_predictions(**(self.data | invalid), reps=79)


if __name__ == "__main__":
    unittest.main()
