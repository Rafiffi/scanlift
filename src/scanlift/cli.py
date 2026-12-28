"""Command-line entry point for Scanlift."""

import argparse
import csv
import json
import sys
import urllib.error
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import __version__, compare_predictions
from .reproduction import reproduce


def _parse_number(raw):
    try:
        value = Decimal(raw)
        number = float(value)
    except (InvalidOperation, OverflowError, ValueError) as error:
        raise ValueError("Invalid decimal measurement in the CSV") from error
    if (
        not value.is_finite()
        or (value and number == 0.0)
        or (value == value.to_integral_value() and value != Decimal.from_float(number))
    ):
        raise ValueError("CSV measurement outside safe float64 range")
    return number


def compare_csv(path, **options):
    """Load one row per held-out unit. Fail on missing or unexpected columns."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        fields = reader.fieldnames or []
        required = {"id", "actual", "baseline", "candidate"}
        controls = [
            key for key in fields if key.startswith("control_") and key[8:].strip()
        ]
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError(
                "CSV needs unique fields including id, actual, baseline, candidate"
            )
        extra = set(fields) - required - {"group"} - set(controls)
        if extra:
            raise ValueError(
                f"Unknown columns {sorted(extra)}. Use control_1, control_2, ..."
            )
        rows = list(reader)
    if not rows or any(
        None in row or any(not v or not v.strip() for v in row.values()) for row in rows
    ):
        raise ValueError("Check CSV for empty fields or malformed rows")
    return compare_predictions(
        [row["id"].strip() for row in rows],
        *(
            [_parse_number(row[key]) for row in rows]
            for key in ("actual", "baseline", "candidate")
        ),
        [[_parse_number(row[k]) for k in controls] for row in rows]
        if controls
        else None,
        groups=[row["group"].strip() for row in rows] if "group" in fields else None,
        **options,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Compare fixed forecasts or reproduce the B3 analysis."
    )
    parser.add_argument(
        "--version", action="version", version=f"scanlift {__version__}"
    )
    commands = parser.add_subparsers(dest="action", required=True)
    rep = commands.add_parser(
        "reproduce", help="replay B3 offline, or refit from the original CSV"
    )
    rep.add_argument("folder", type=Path, help="empty or new output directory")
    choice = rep.add_mutually_exclusive_group()
    choice.add_argument("--source", type=Path, help="original published B3 CSV")
    choice.add_argument(
        "--download",
        action="store_true",
        help="download and verify the original CSV from OSF",
    )
    rep.add_argument("--workers", type=int, default=1, help="parallel refit workers")
    comp = commands.add_parser(
        "compare", help="compare predictions from a CSV and print JSON"
    )
    comp.add_argument("csv", type=Path)
    comp.add_argument("--metric", choices=("mse", "mae"), default="mse")
    comp.add_argument("--seed", type=int, default=421)
    comp.add_argument("--reps", type=int, default=4999)
    if (
        len(sys.argv) > 1
        and not sys.argv[1].startswith("-")
        and sys.argv[1] not in commands.choices
    ):
        from .run import main as legacy

        return legacy()
    args = parser.parse_args()
    try:
        if args.action == "compare":
            result = compare_csv(
                args.csv, metric=args.metric, seed=args.seed, reps=args.reps
            )
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            report = reproduce(
                args.folder,
                source=args.source,
                download=args.download,
                workers=args.workers,
            )
            print(
                "B3 primary comparisons verified. Positive MSE gain favors the scan model."
            )
            for label, key in [("Baseline", "history"), ("Random controls", "code")]:
                row = report["main"]["product"][key]
                print(
                    f"{label}: gain {row['gain']:.8f}, one-sided p {row['p']:.5f}, Holm p {row['holm']:.5f}"
                )
            print(
                "Conditional on the fitted forecasts. See results.json and verification.json."
            )
    except (OSError, ValueError, csv.Error, urllib.error.URLError) as error:
        parser.error(str(error))
