"""Paired bootstrap of fixed losses, optionally by whole non-overlapping blocks."""

import math
from numbers import Integral, Real

import numpy as np


def _labels(x, n, name):
    if np.ma.is_masked(x):
        raise ValueError(f"{name} cannot have masked entries")
    # Nanosecond dates silently turn into integer keys when cast to object.
    if getattr(getattr(x, "dtype", None), "kind", "") in ("M", "m"):
        raise ValueError(f"{name} must use explicit numeric or text labels")
    a = np.asarray(x, dtype=object)
    if a.ndim != 1 or (n is not None and len(a) != n):
        raise ValueError(f"{name} must be a vector with one ID per product")
    for v in a:
        if isinstance(v, str) and v.strip():
            continue
        if (
            isinstance(v, Real)
            and not isinstance(v, (bool, np.timedelta64))
            and math.isfinite(v)
        ):
            continue
        raise ValueError(f"{name} has a missing or invalid ID")
    return a.tolist()


def _unit_order(label):
    """Align the order of integer IDs and their plain CSV strings without merging IDs."""
    if not isinstance(label, str):
        return (0, label, 0)
    if len(label) < 100 and label.removeprefix("-").isdecimal():
        number = int(label)
        if str(number) == label:
            return (0, number, 1)
    return (1, label, 0)


def _loss(x, n, name):
    if np.ma.is_masked(x):
        raise ValueError(f"{name} cannot have masked entries")
    if isinstance(x, (tuple, list)):
        # Prevent implicit promotion of mixed booleans or masked rows.
        for value in x:
            row = (
                value
                if isinstance(value, (tuple, list, np.ndarray)) and np.ndim(value) > 0
                else (value,)
            )
            if isinstance(value, np.ndarray) and value.dtype.kind not in "iuf":
                raise ValueError(f"{name} must contain real numeric rows")
            for number in row:
                if isinstance(number, Integral) and abs(int(number)) > 2**53:
                    raise ValueError(
                        f"{name} must be representable as float64, rescale losses"
                    )
            if isinstance(value, (bool, np.bool_)) or np.ma.is_masked(value):
                raise ValueError(f"{name} cannot have boolean or masked entries")
            if isinstance(value, (list, tuple)) and any(
                isinstance(v, (bool, np.bool_)) or np.ma.is_masked(v) for v in value
            ):
                raise ValueError(f"{name} cannot have boolean or masked entries")
    a = np.asarray(x)
    if name == "random":
        if a.ndim != 2 or a.shape[0] != n or not a.shape[1]:
            raise ValueError(
                "random must have shape (products, draws), check orientation"
            )
        if a.shape[1] == n:
            raise ValueError("square random matrix has ambiguous orientation")
    elif a.shape != (n,):
        raise ValueError(f"{name} must have one MSE per product")
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be numeric")
    if a.dtype.kind in "iu" and a.size and int(a.max()) > 2**53:
        raise ValueError(f"{name} must be representable as float64, rescale losses")
    a = a.astype(float, copy=False)
    if not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError(f"{name} must contain finite nonnegative losses")
    return a


def _resample(sizes, residuals, seed, reps):
    """Same draws for both contrasts. Return bootstrap errors and their SEs."""
    g = len(sizes)
    generator = np.random.default_rng(seed)
    errors = np.empty((reps, residuals.shape[1]))
    se = np.empty_like(errors)
    batch = max(1, 200_000 // g)
    for start in range(0, reps, batch):
        part = slice(start, min(start + batch, reps))
        idx = generator.integers(g, size=(part.stop - start, g))
        counts = sizes[idx]
        total = counts.sum(axis=1)
        for j in range(residuals.shape[1]):
            sampled = residuals[idx, j]
            errors[part, j] = sampled.sum(axis=1) / total
            sampled -= counts * errors[part, j, None]
            se[part, j] = np.sqrt((sampled**2).sum(axis=1) * g / (g - 1)) / total
    return errors, se


def _test(gain, se, errors, errors_se, g, tolerance):
    """Upper-tail bootstrap-t test and equal-tail interval, both on the gain scale."""
    reps = len(errors)
    if se <= tolerance:
        # A constant sample contains no information about sampling variation.
        return dict(
            method="degenerate",
            p=1.0,
            ci95=[gain, gain],
            zero_se_draws=reps,
            descriptive_only=True,
        )

    valid = errors_se > tolerance
    missing = int(reps - valid.sum())
    # Rank for a one-sided 2.5% tail, allowing for the +1 Monte Carlo rule.
    rank = (reps + 1) // 40
    if missing < rank:
        method = "bootstrap-t"
        roots = errors[valid] / errors_se[valid] * se
        # Charge undefined draws against rejection, conservatively in both tails.
        tail = rank - 1 - missing
        extreme = missing
    else:
        # No finite studentized bounds guaranteed. Keep every resample.
        method = "basic"
        roots = errors * math.sqrt(g / (g - 1))
        tail = max(0, rank - 1)
        extreme = 0

    roots.sort()
    extreme += int(np.count_nonzero(roots >= gain - tolerance))
    return dict(
        method=method,
        p=(extreme + 1) / (reps + 1),
        ci95=[float(gain - roots[-1 - tail]), float(gain - roots[tail])],
        zero_se_draws=missing,
        descriptive_only=(g < 10 or method == "basic" or reps < 999),
    )


def compare(product, base, scans, random, *, groups=None, seed=421, reps=4999):
    """Compare paired MSEs in the supplied row order. Positive gains favor scans.

    Each random column is one code realization shared across all products.
    Inference conditions on the fitted predictions and these realizations.
    Provide preassigned, nonoverlapping blocks in groups, one ID per product.
    """
    if random is None:
        raise ValueError("use compare_pair for a single comparison")
    return _compare(product, base, scans, random, groups=groups, seed=seed, reps=reps)


def compare_pair(ids, baseline, candidate, *, groups=None, seed=421, reps=4999):
    """Test one paired contrast of nonnegative losses. Positive gain favors candidate.

    The history key denotes baseline minus candidate. No multiplicity correction
    is applied to this single test. Aggregation across rows gives equal row weight.
    """
    return _compare(ids, baseline, candidate, None, groups=groups, seed=seed, reps=reps)


def _compare(product, base, scans, random, *, groups, seed, reps):
    try:
        return _calculate(
            product, base, scans, random, groups=groups, seed=seed, reps=reps
        )
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("numerical range exceeded, rescale all losses") from error


def _calculate(product, base, scans, random, *, groups, seed, reps):
    for name, value, minimum in (("seed", seed, 0), ("reps", reps, 1)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    seed, reps = int(seed), int(reps)
    ids = _labels(product, None, "product")
    n = len(ids)
    if n < 2 or len(set(ids)) != n:
        raise ValueError("need at least two products and a unique ID per product")
    # Unlabelled vectors are positional. Never discard index information
    # without checking it against the product vector first.
    expected = ids
    for name, vector in (
        ("product", product),
        ("base", base),
        ("scans", scans),
        ("random", random),
        ("groups", groups),
    ):
        index = getattr(vector, "index", None)
        if index is None or callable(index):
            continue
        labels = _labels(index, n, name + ".index")
        if len(set(labels)) != n:
            raise ValueError(f"{name} has duplicate row labels")
        if name == "product":
            expected = labels
        elif labels != expected:
            raise ValueError(f"{name} rows do not follow the product index")
    units = ids if groups is None else _labels(groups, n, "groups")
    names = sorted(set(units), key=_unit_order)
    g = len(names)
    if g < 2:
        raise ValueError("need at least two distinct resampling units")
    index = {name: j for j, name in enumerate(names)}
    block = np.array([index[v] for v in units])
    sizes = np.bincount(block)
    base = _loss(base, n, "base")
    scans = _loss(scans, n, "scans")
    competitors = [("history", base)]
    r = 0
    if random is not None:
        random = _loss(random, n, "random")
        r = random.shape[1]
        competitors.append(("code", random))

    with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
        # Difference first so that identical losses give exact ties for any r.
        delta = (base - scans)[:, None]
        if random is not None:
            by_code = random - scans[:, None]
            delta = np.column_stack((delta, by_code.mean(axis=1)))
        # Sum signed improvements accurately when very large gains and losses cancel.
        gains = np.array([math.fsum(column) / n for column in delta.T])
        centered = delta - gains
        residuals = np.zeros((g, len(competitors)))
        np.add.at(residuals, block, centered)
        se = np.sqrt((residuals**2).sum(axis=0) * g / (g - 1)) / n
        errors, errors_se = _resample(sizes, residuals, seed, reps)
        loo = gains - centered / (n - 1)
        loo_unit = gains - residuals / (n - sizes[:, None])
        # Extremely influential rows or clusters can cancel all remaining
        # precision in the fast subtraction. Recompute just those deletions.
        for deletion, membership in [(loo, np.arange(n)), (loo_unit, block)]:
            for i, j in np.argwhere(
                (gains != 0) & (np.abs(deletion) <= 1e-8 * np.abs(gains))
            ):
                if gains[j] and deletion[i, j] != gains[j]:
                    keep = membership != i
                    deletion[i, j] = math.fsum(delta[keep, j]) / keep.sum()
        report = dict(
            n=n,
            draws=r,
            units=g,
            unit="product" if groups is None else "block",
            sizes=sizes.tolist(),
            seed=seed,
            reps=reps,
            conditional=True,
            scans_mse=float(scans.mean()),
        )
        for j, (name, competitor) in enumerate(competitors):
            mean = float(competitor.mean())
            gain = float(gains[j])
            tol = 32 * np.finfo(float).eps * np.max(np.abs(delta[:, j]))
            test = _test(gain, float(se[j]), errors[:, j], errors_se[:, j], g, tol)
            relative = gain / mean if mean else None
            if relative is not None and not math.isfinite(relative):
                raise ValueError("relative gain outside floating-point range")
            report[name] = dict(
                gain=gain,
                mse=mean,
                relative_gain=relative,
                se=float(se[j]),
                ties=int(np.count_nonzero(delta[:, j] == 0)),
                loo_product=[float(loo[:, j].min()), float(loo[:, j].max())],
                loo_unit=[float(loo_unit[:, j].min()), float(loo_unit[:, j].max())],
                **test,
            )
        if random is None:
            return report
        # Keep dependence within a code realization. Do not divide by sqrt(n*r).
        report["code"]["mcse"] = (
            float(by_code.mean(axis=0).std(ddof=1) / np.sqrt(r)) if r > 1 else None
        )

    small, large = sorted(
        (report["history"], report["code"]), key=lambda item: item["p"]
    )
    small["holm"] = min(1.0, 2 * small["p"])
    large["holm"] = max(small["holm"], large["p"])
    return report
