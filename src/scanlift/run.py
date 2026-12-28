"""CLI for the two paired questions in the B3 order simulation."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .forecast import HASH
from .inference import compare


def assess(z, prefix="", groups=None, reps=49999):
    product = z["product"]
    b, s, r = (z[prefix + k] for k in ("base", "scans", "random"))
    res = compare(product, b, s, r, groups=groups, reps=reps)
    for k in ("history", "code"):
        a = res[k]
        differences = b - s if k == "history" else (r - s[:, None]).mean(axis=1)
        change = a["relative_gain"]
        if change is None:
            a["change_rmse_pct"] = None
        elif change >= 1:
            a["change_rmse_pct"] = -100.0
        else:
            a["change_rmse_pct"] = float(100 * np.expm1(0.5 * np.log1p(-change)))
        a["wins"] = int(np.sum(differences > 0))
        if groups is None:
            a["paired_t_p"] = (
                float(stats.ttest_1samp(differences, 0.0, alternative="greater").pvalue)
                if np.ptp(differences) > 0
                else None
            )
            nonzero = int(np.count_nonzero(differences))
            a["win_sign_p"] = (
                float(
                    stats.binomtest(
                        a["wins"], nonzero, 0.5, alternative="greater"
                    ).pvalue
                )
                if nonzero
                else 1.0
            )
    if r.shape[1] > 1:
        gain = (r - s[:, None]).mean(axis=0)
        res["code"].update(
            code_draws_better=int(np.sum(gain < 0)),
            draw_ties=int(np.sum(gain == 0)),
            draw_gain_percentiles=np.percentile(gain, [1, 5, 50, 95, 99]).tolist(),
            top_one_percent_removed=float(
                np.sort(gain)[: -int(np.ceil(len(gain) * 0.01))].mean()
            ),
            seed_quarters_mean=[
                float(x.mean()) for x in np.array_split(gain, min(4, len(gain)))
            ],
        )
    return res


# Only the B3 reference files may claim this source in a standalone replay.
REFERENCE = {
    "calendar_check.npz": "595a59837b05f89d659eae5e19b0aca3c43de5ba97d596cf214b98171188556e",
    "main.npz": "cef0c22aec56ba4b26bab88f80cbf581e2f9ce1c9f49edcb4340135fd999dff0",
    "tree.json": "744ab765dfc10da4df2005bd811afd6a6f341172f26bd346cff32c93267e0129",
    "tree.npz": "42945ab18ca0fd2fc3688e53ee303b53587ca6bd3aa8da02ef0804639c8d1d1b",
}


def require_reference(folder):
    for name, expected in REFERENCE.items():
        path = Path(folder) / name
        if (
            not path.is_file()
            or hashlib.sha256(path.read_bytes()).hexdigest() != expected
        ):
            raise ValueError(
                f"{name} differs from the reference release. Rebuild with --source or use compare() on your own data."
            )


def report(dest, reps=49999):
    require_reference(dest)
    return _write_report(dest, reps)


def _write_report(dest, reps):
    dest = Path(dest)
    out = {
        "source_sha256": HASH,
        "alpha": 0.05,
        "alternative": "greater gain favours scans",
        "gain_definition": "mean paired MSE difference, competitor minus scans, log sales per store",
        "warning": "Conditional product approximation. Overlap in fitting sets, dates, common respondents and markets; no causal or profit test.",
        "primary_family": ["main.product.history", "main.product.code"],
        "other_checks": "Exploratory sensitivities only. No correction across exploratory choices.",
    }
    files = ["main", "calendar_check", "tree"]
    for name in files:
        with np.load(dest / (name + ".npz"), allow_pickle=False) as z:
            fields = {"product": assess(z, reps=reps)}
            if name != "tree":
                fields.update(
                    week=assess(z, groups=z["week"], reps=reps),
                    thirteen_weeks=assess(z, groups=z["week"] // 13, reps=reps),
                    frozen=assess(z, "fixed_", reps=reps),
                    frozen_week=assess(z, "fixed_", z["week"], reps=reps),
                    frozen_thirteen_weeks=assess(
                        z, "fixed_", z["week"] // 13, reps=reps
                    ),
                )
                fields["rows"] = int(z["n"].sum())
            else:
                fields["product"]["history_label"] = (
                    "market only (tree). No survey. Squared errors averaged within product across held-out appearances."
                )
                fields["product"]["code_label"] = (
                    "loss already averaged over OOS appearances under 1000 overlapping splits"
                )
            out[name] = fields
            with (dest / (name + "_products.csv")).open(
                "w", encoding="utf-8", newline=""
            ) as fp:
                w = csv.writer(fp)
                w.writerow(
                    [
                        "product",
                        "week",
                        "held_out_quarters",
                        "base_mse",
                        "scans_mse",
                        "random_mse",
                        "base_minus_scans",
                        "random_minus_scans",
                    ]
                )
                for i, p in enumerate(z["product"]):
                    b, s, r = z["base"][i], z["scans"][i], z["random"][i].mean()
                    w.writerow(
                        [
                            p,
                            *(
                                [z["week"][i], z["n"][i]]
                                if name != "tree"
                                else ["", ""]
                            ),
                            b,
                            s,
                            r,
                            b - s,
                            (z["random"][i] - s).mean(),
                        ]
                    )
    out["tree"]["original_metrics"] = json.loads(
        (dest / "tree.json").read_text(encoding="utf8")
    )
    (dest / "results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )
    return out


def rebuild(folder, source, workers=1):
    """Refit both ridge designs and the historical tree sensitivity."""
    from . import forecast, trees

    folder = Path(folder)
    for strict, label in [(False, "main"), (True, "calendar_check")]:
        data = forecast.generate(source, strict, draws=4096, workers=workers)
        np.savez_compressed(folder / (label + ".npz"), **data)
    ids, b, s, r, info = trees.run(source, draws=1000)
    np.savez_compressed(
        folder / "tree.npz", product=ids, base=b, scans=s, random=r[:, None]
    )
    (folder / "tree.json").write_bytes(
        json.dumps(info, ensure_ascii=False, indent=2)
        .replace("\n", "\r\n")
        .encode("utf-8")
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="directory for paired losses and results")
    p.add_argument(
        "--source", type=Path, help="rebuild forecasts from the original B3 CSV"
    )
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--reps", type=int, default=49999)
    args = p.parse_args()
    if args.reps < 999:
        p.error("Use at least 999 draws for the B3 report")
    if args.source:
        if args.workers < 1:
            p.error("workers must be positive")
        if args.folder.exists() and any(args.folder.iterdir()):
            p.error("Refit requires an empty destination")
        args.folder.mkdir(parents=True, exist_ok=True)
        rebuild(args.folder, args.source, args.workers)
        out = _write_report(args.folder, args.reps)
    else:
        out = report(args.folder, args.reps)
    for label in ("main", "calendar_check", "tree"):
        print(label)
        for key in ("history", "code"):
            x = out[label]["product"][key]
            print(
                key,
                "RMSE change %",
                round(x["change_rmse_pct"], 4),
                "MSE gain",
                round(x["gain"], 6),
                "p",
                x["p"],
                "Holm within pair",
                x["holm"],
                "95% CI",
                x["ci95"],
            )


if __name__ == "__main__":
    main()
