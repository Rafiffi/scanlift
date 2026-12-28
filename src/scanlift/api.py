"""Domain-neutral reports for precomputed losses and held-out predictions."""

from .inference import compare, compare_pair
from .predictions import compare_predictions as _scores


def _neutral(report, metric):
    """Use loss names independent of the historical B3 application."""
    report = report.copy()
    report["metric"] = metric
    report["candidate_loss"] = report.pop("scans_mse")
    if report["unit"] == "product":
        report["unit"] = "row"
    for old, new in (("history", "baseline"), ("code", "controls")):
        if old in report:
            row = report.pop(old).copy()
            row["loss"] = row.pop("mse")
            row["loo_row"] = row.pop("loo_product")
            report[new] = row
    return report


def compare_losses(
    ids, baseline, candidate, controls=None, *, groups=None, seed=421, reps=4999
):
    """Test improvement in mean paired, precomputed nonnegative losses.

    Supply equal-length vectors with one loss per distinct row ID. Optional control
    columns are shared draws across all rows. Pass preassigned block IDs in groups
    to resample whole blocks. Positive gain favors the candidate.
    """
    kwargs = dict(groups=groups, seed=seed, reps=reps)
    if controls is None:
        raw = compare_pair(ids, baseline, candidate, **kwargs)
    else:
        raw = compare(ids, baseline, candidate, controls, **kwargs)
    return _neutral(raw, "loss")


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
    """Compare fixed held-out predictions by MSE or MAE.

    Pass one outcome per distinct row ID. Unlabelled arrays are positional.
    Optional controls is a matrix of predictions (rows, shared draws).
    The baseline and controls entries report mean loss reduction, one-sided
    p and two-sided ci95. Check descriptive_only before interpreting either.
    """
    raw = _scores(
        ids,
        actual,
        baseline,
        candidate,
        controls,
        metric=metric,
        groups=groups,
        seed=seed,
        reps=reps,
    )
    return _neutral(raw, metric)
