"""Forward forecasts of log sales. No target-quarter variables enter X.

Reimplements the Q4 order simulation with full leave-product-out
regularisation selection for every control. Models share no fitted scaler.
"""

import csv
import hashlib
from pathlib import Path

import numpy as np

HASH = "fdbb3a58392a2e4eaca14fb6c12f9d7231c037c6e3bee9337cda6baa63eb91a6"
PEN = np.array([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])


def design(source, strict=False):
    source = Path(source)
    if hashlib.sha256(source.read_bytes()).hexdigest() != HASH:
        raise ValueError(
            "This design requires the exact B3 CSV. Use compare() for other loss data."
        )
    with source.open(encoding="latin-1", newline="") as stream:
        raw = list(csv.DictReader(stream))

    def p(r):
        return int(r["productid.sur"])

    def q(r):
        return int(r["post.launch.Q"])

    fourth = {p(r): r for r in raw if q(r) == 4}
    keys = sorted(fourth)
    idx = {key: i for i, key in enumerate(keys)}
    mismatch = [
        k for k, r in fourth.items() if int(r["week"]) != int(r["firstsellweek"]) + 39
    ]
    if sorted(mismatch) != [13, 28, 31] or len(keys) != 56:
        raise ValueError("Unexpected calendar or product identifiers")
    later = sorted(
        (p(r), q(r), r)
        for r in raw
        if q(r) > 4 and (not strict or p(r) not in mismatch)
    )
    group, end, x, y = [], [], [], []
    cutoff = np.array([int(fourth[k]["firstsellweek"]) + 51 for k in keys])
    scans = np.array(
        [
            [float(fourth[k][s]) for s in ("vS_1", "aI_1", "AI_2", "vmPFC_2")]
            for k in keys
        ]
    )
    for key, quarter, row in later:
        a = fourth[key]
        x.append(
            [
                np.log(float(a["price"])),
                np.log(0.01 + float(a["promotion"])),
                int(a["launch.date.missing"]),
                *[int(a["category"]) == i for i in (2, 3, 4)],
                *[quarter == j for j in (6, 7, 8)],
                np.log(float(a["sales_per_ret"])),
                np.log(float(a["ret.frac"])),
                *[float(a[k]) for k in ("success", "desir", "pipug")],
            ]
        )
        group.append(idx[key])
        end.append(int(row["week"]) + 12)
        y.append(np.log(float(row["sales_per_ret"])) - x[-1][9])
        if end[-1] != cutoff[group[-1]] + 13 * (quarter - 4):
            raise ValueError("Inconsistent outcome quarter")
    test = np.intersect1d(np.unique(group), np.flatnonzero(cutoff > 168))
    return (
        np.asarray(keys),
        np.asarray(group),
        np.asarray(end),
        cutoff,
        test,
        np.asarray(x),
        np.asarray(y),
        scans,
    )


def coefficients(g):
    # Sufficient statistics for [X, y, 1]. All six penalties fitted on each fold.
    n = g[..., -1, -1, None, None]
    mu = g[..., -1:, :-1] / n
    cov = g[..., :-1, :-1] / n - mu.swapaxes(-1, -2) @ mu
    sd = np.sqrt(np.maximum(np.diagonal(cov[..., :-1, :-1], axis1=-1, axis2=-2), 0.0))
    scale = np.divide(1.0, sd, out=np.zeros_like(sd), where=sd > 1.0e-6)
    xx = cov[..., :-1, :-1] * scale[..., :, None] * scale[..., None, :]
    xy = cov[..., :-1, -1] * scale
    system = xx[..., None, :, :] + PEN[:, None, None] * np.eye(xx.shape[-1])
    slopes = (
        np.linalg.solve(system, xy[..., None, :, None])[..., 0] * scale[..., None, :]
    )
    intercept = mu[..., -1, None] - np.sum(
        slopes * mu[..., :-1], axis=-1, keepdims=True
    )
    return np.concatenate([slopes, -np.ones_like(intercept), intercept], axis=-1)


def losses(train, hold):
    c = coefficients(train)
    mse = np.sum((c @ hold) * c, axis=-1) / hold[..., -1, -1, None]
    if not np.isfinite(mse).all() or np.min(mse) < -1e-8:
        raise ValueError("Invalid prediction losses")
    return np.maximum(mse, 0.0)


def predict(data, extra=None, frozen=False):
    keys, group, end, cutoff, test, x, y, _ = data
    count = 1 if extra is None else len(extra)
    X = np.broadcast_to(x, (count, *x.shape))
    if extra is not None:
        if extra.shape != (count, len(keys), 4) or not np.isfinite(extra).all():
            raise ValueError("Need four finite features per product and draw")
        X = np.concatenate((X, extra[:, group]), axis=2)
    a = np.concatenate(
        (X, np.broadcast_to(np.column_stack((y, np.ones_like(y))), (count, len(y), 2))),
        axis=-1,
    )
    outer = a[..., :, None] * a[..., None, :]
    errors, choices = [], []
    cache = {}
    for p in test:
        limit = 168 if frozen else cutoff[p]
        fit = end <= limit
        if np.any(group[fit] == p) or np.any(end[group == p] - 12 <= cutoff[p]):
            raise ValueError("Training leak")
        if limit not in cache:
            first = np.unique(group[fit], return_index=True)[1]
            blocks = np.add.reduceat(outer[:, fit], first, axis=1)
            total = blocks.sum(axis=1)
            risk = losses(total[:, None] - blocks, blocks).mean(axis=1)
            best = risk.argmin(axis=1)
            cf = coefficients(total)[np.arange(count), best]
            cache[limit] = (best, cf)
        best, cf = cache[limit]
        delta = np.sum(a[:, group == p] * cf[:, None], axis=-1)
        errors.append(np.mean(delta**2, axis=-1))
        choices.append(PEN[best])
    return np.array(errors), np.array(choices)


def _batch(job):
    data, features = job
    return (predict(data, features)[0], predict(data, features, True)[0])


def generate(source, strict=False, draws=4096, seed=61377, workers=1):
    """Return one loss per product. The same code draw is used across all dates."""
    from concurrent.futures import ProcessPoolExecutor

    if not isinstance(draws, int) or draws < 2 or workers < 1:
        raise ValueError("Need at least two codes and one worker")
    data = design(source, strict)
    keys, group, _, cut, test, _, _, brain = data
    output = dict(
        product=keys[test],
        week=cut[test],
        n=np.array([(group == p).sum() for p in test]),
    )
    for frozen, prefix in [(False, ""), (True, "fixed_")]:
        for label, feat in [("base", None), ("scans", brain[None])]:
            loss, choice = predict(data, feat, frozen)
            output[prefix + label] = loss[:, 0]
            output[prefix + label + "_lambda"] = choice[:, 0]
    codes = np.random.default_rng(seed).standard_normal((draws, len(keys), 4))
    jobs = [(data, codes[j : j + 8]) for j in range(0, draws, 8)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            batches = list(pool.map(_batch, jobs))
    else:
        batches = list(map(_batch, jobs))
    for j, key in enumerate(["random", "fixed_random"]):
        output[key] = np.concatenate([x[j] for x in batches], axis=1)
    return output


def verify(prediction, reference):
    with Path(reference).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for name in ["product", "week", "n"]:
        np.testing.assert_array_equal(prediction[name], [int(r[name]) for r in rows])
    for key, model in [("base", "survey"), ("scans", "all")]:
        for ext, ref in [("", "_mse"), ("_lambda", "_penalty")]:
            np.testing.assert_allclose(
                prediction[key + ext],
                [float(r[model + ref]) for r in rows],
                atol=1e-8,
                rtol=1e-8,
            )
