"""Replay the B3 example from computed losses or refit from the exact OSF input."""

import json
import shutil
import urllib.request
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import blocks, run
from .forecast import HASH

SOURCE = "https://osf.io/download/eb6d2/"
DATA = Path(__file__).with_name("data")


def fetch_source():
    """Fetch only the published B3 CSV, never an arbitrary user-supplied URL."""
    with urllib.request.urlopen(SOURCE, timeout=90) as stream:
        raw = stream.read(1_000_001)
    if sha256(raw).hexdigest() != HASH:
        raise ValueError(
            f"Unexpected B3 input. Use the original OSF file with SHA-256 {HASH}."
        )
    return raw


def verify_losses(folder):
    """Check all paired loss cells and exact design labels against packaged arrays."""
    checked = 0
    maximum = 0.0
    for name in ("main.npz", "calendar_check.npz", "tree.npz"):
        with (
            np.load(DATA / name, allow_pickle=False) as ref,
            np.load(Path(folder) / name, allow_pickle=False) as new,
        ):
            if set(ref.files) != set(new.files):
                raise ValueError(f"Different fields in {name}")
            for key in ref.files:
                a, b = ref[key], new[key]
                if a.shape != b.shape or not np.isfinite(b).all():
                    raise ValueError(f"Invalid values or shape in {name}:{key}")
                if key.removeprefix("fixed_") in ("base", "scans", "random"):
                    error = float(np.max(np.abs(a - b)))
                    maximum = max(error, maximum)
                    checked += a.size
                    if error > 1e-8:
                        raise ValueError(
                            f"Loss mismatch in {name}:{key}, maximum absolute error {error}"
                        )
                elif not np.array_equal(a, b):
                    raise ValueError(f"Design or penalty mismatch in {name}:{key}")
    return {"loss_cells": checked, "max_abs_error": maximum, "atol": 1e-8}


def reproduce(folder, *, source=None, download=False, workers=1):
    """Verify a replay or a refit. Write into a new or empty directory."""
    if source is not None and download:
        raise ValueError("Choose either source or download")
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    destination = Path(folder)
    if destination.exists() and (
        not destination.is_dir() or any(destination.iterdir())
    ):
        raise ValueError("Choose a new or empty output directory")
    run.require_reference(DATA)
    destination.mkdir(parents=True, exist_ok=True)
    if download:
        source = destination / "revised_1_8q.csv"
        source.write_bytes(fetch_source())
    if source is None:
        for name in run.REFERENCE:
            shutil.copyfile(DATA / name, destination / name)
    else:
        run.rebuild(destination, Path(source), workers)
    audit = verify_losses(destination)
    result = run._write_report(destination, 49_999)
    blocks.write_boundaries(destination, list(blocks._shifts(destination)))
    primary = result["main"]["product"]
    for key, gain, p in [
        ("history", -0.004899802972408232, 0.74452),
        ("code", -0.0005783784617885154, 0.59932),
    ]:
        row = primary[key]
        if (
            abs(row["gain"] - gain) > 1e-8
            or abs(row["p"] - p) > 0.000021
            or row["holm"] != 1.0
        ):
            raise ValueError(f"Primary result {key} outside reproduction tolerance")
    audit.update(
        mode="replay" if source is None else "refit",
        primary_checked=True,
        source_sha256=HASH,
    )
    (destination / "verification.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    return result
