"""Compare predictions from the example CSV, including two shared control draws."""

from pathlib import Path

from scanlift.cli import compare_csv

for metric in ("mse", "mae"):
    report = compare_csv(Path(__file__).with_name("forecast.csv"), metric=metric)
    for key in ("baseline", "controls"):
        row = report[key]
        print(metric, key, "gain", row["gain"], "CI", row["ci95"], "Holm", row["holm"])
