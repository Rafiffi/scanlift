"""Descriptive stress test. Keep every possible origin of a 13-week block."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .inference import compare
from .run import require_reference


def shifts(dest):
    dest = Path(dest)
    require_reference(dest)
    yield from _shifts(dest)


def _shifts(dest):
    with np.load(dest / "calendar_check.npz", allow_pickle=False) as data:
        for j in range(13):
            r = compare(
                data["product"],
                data["fixed_base"],
                data["fixed_scans"],
                data["fixed_random"],
                groups=(data["week"] + j) // 13,
                reps=49999,
                seed=421,
            )
            a = r["code"]
            yield [
                j,
                r["units"],
                a["gain"],
                a["p"],
                a["holm"],
                *a["ci95"],
                a["descriptive_only"],
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    rows = list(shifts(folder))
    write_boundaries(folder, rows)


def write_boundaries(folder, rows):
    with (folder / "boundaries.csv").open("w", newline="", encoding="utf-8") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "offset",
                "blocks",
                "gain",
                "p",
                "holm",
                "lower95",
                "upper95",
                "descriptive_only",
            ]
        )
        w.writerows(rows)
    print(
        "Exploratory code comparison only. Range across 13 offsets:",
        min(r[4] for r in rows),
        max(r[4] for r in rows),
    )


if __name__ == "__main__":
    main()
