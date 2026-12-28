"""Convert paired, held-out point forecasts to losses for Scanlift."""

from numbers import Integral, Real

import numpy as np

from .inference import _labels, compare, compare_pair


def _check_rows(ids, **vectors):
    """Check all row keys before converting any measurement to an array."""
    expected = _labels(ids, None, "ids")
    n = len(expected)
    if n < 2 or len(set(expected)) != n:
        raise ValueError("need at least two rows with unique ids")
    for name, vector in (("ids", ids), *vectors.items()):
        index = getattr(vector, "index", None)
        if index is None or callable(index):  # e.g. list.index
            continue
        keys = _labels(index, n, f"{name}.index")
        if name == "ids":
            if len(set(keys)) != n:
                raise ValueError("ids.index must be unique")
            expected = keys
        elif keys != expected:
            raise ValueError(f"{name}.index must match the ids row order")
    return n


def _numbers(values, n, name):
    """Make a private float64 buffer without dropping masks or coercing strings."""
    sequence = isinstance(values, (list, tuple))
    for row in values if sequence else (values,):
        if np.ma.is_masked(row):
            raise ValueError(f"{name} contains masked entries")
        # Object conversion can turn nanosecond dates into integer counts.
        if isinstance(row, np.ndarray) and row.dtype.kind in "Mm":
            raise ValueError(f"{name} cannot contain dates or durations")
    # A mixed Python list such as [1, True] otherwise becomes an integer array.
    raw = np.asarray(values, dtype=object if sequence else None)
    if name == "controls":
        if raw.ndim != 2 or raw.shape[0] != n or raw.shape[1] in (0, n):
            raise ValueError(
                "controls must have shape (rows, draws) with draws > 0 and draws != rows"
            )
    elif raw.shape != (n,):
        raise ValueError(f"{name} must have one value per id")

    if raw.dtype.kind == "O":
        for value in raw.flat:
            if not isinstance(value, Real) or isinstance(value, (bool, np.timedelta64)):
                raise ValueError(f"{name} must contain real numbers")
            if isinstance(value, Integral) and int(float(value)) != int(value):
                raise ValueError(f"{name} contains an inexact float64 integer")
            if value and not float(value):
                raise ValueError(f"{name} contains a value too small for float64")
    elif raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")

    out = raw.astype(np.float64, copy=True)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} must contain only finite numbers")
    if raw.dtype.kind in "iu" and raw.itemsize >= 8:
        if not np.array_equal(out.astype(raw.dtype), raw):
            raise ValueError(f"{name} contains an inexact float64 integer")
    return out


def compare_predictions(
    ids,
    actual,
    baseline,
    candidate,
    controls=None,
    *,
    metric="mse",
    groups=None,
    seed=421,
    reps=4999,
):
    """Compare fixed out-of-sample forecasts for one target per unique row.

    Positive gain means the candidate reduces mean squared error (mse) or
    mean absolute error (mae). Each controls column is a shared draw across
    rows. Square control matrices are ambiguous and rejected. For indexed
    inputs the row order must match ids.index, or ids if it has no index.
    Unlabelled inputs are positional. Supply groups for whole-block resampling.
    Use a common scale suitable for float64 arithmetic. No rows are dropped.
    """
    if not isinstance(metric, str) or metric not in ("mse", "mae"):
        raise ValueError("metric must be 'mse' or 'mae'")
    n = _check_rows(
        ids,
        actual=actual,
        baseline=baseline,
        candidate=candidate,
        controls=controls,
        groups=groups,
    )
    transform = np.square if metric == "mse" else np.abs

    def losses(values, name):
        buf = _numbers(values, n, name)
        np.subtract(buf, y if buf.ndim == 1 else y[:, None], out=buf)
        return transform(buf, out=buf)

    try:
        with np.errstate(over="raise", invalid="raise", under="raise"):
            y = _numbers(actual, n, "actual")
            base = losses(baseline, "baseline")
            trial = losses(candidate, "candidate")
            if controls is not None:
                draws = losses(controls, "controls")
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("rescale all inputs to avoid float64 range errors") from exc

    options = dict(groups=groups, seed=seed, reps=reps)
    if controls is None:
        result = compare_pair(ids, base, trial, **options)
    else:
        result = compare(ids, base, trial, draws, **options)
    return {**result, "metric": metric}
