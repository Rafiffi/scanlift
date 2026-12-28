"""Reproduce the B3 historical CART sensitivity check.

The market tree uses information from the quarter being scored. This is a
historical comparison and cannot be used to place orders at the end of Q4.
"""

import csv
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np

_LEAF = 5
_SPLIT_SEED = 20261224
_CODE_SEED = 88017
_NAMES = ("rynek", "fMRI", "losowe_cechy")


@lru_cache(maxsize=512)
def _denominator(n):
    k = np.arange(_LEAF, n - _LEAF + 1)[:, None]
    return k * (n - k)


def _tree(x, y, train):
    """Unpruned CART, original stable sort and first maximum by cut then feature."""
    fit = np.empty_like(y)
    columns = np.arange(x.shape[1])

    def split(t, rows):
        n = len(t)
        node_y = y[t]
        mean = node_y.mean()
        if n >= 2 * _LEAF:
            data = x[t]
            order = data.argsort(axis=0, kind="stable")
            # Keep all leading terms in the sum, but score only legal leaf sizes.
            stop = n - _LEAF + 1
            cumulative = (node_y - mean)[order[: stop - 1]].cumsum(axis=0)
            gain = cumulative[_LEAF - 1 :] ** 2 * n / _denominator(n)
            xs = data[order[_LEAF - 1 : stop], columns]
            gain[xs[:-1] == xs[1:]] = -1.0
            i, j = divmod(int(gain.argmax()), x.shape[1])
            if gain[i, j] > 1e-12:
                threshold = (xs[i, j] + xs[i + 1, j]) / 2
                left = x[rows, j] <= threshold
                cut = i + _LEAF
                split(t[order[:cut, j]], rows[left])
                split(t[order[cut:, j]], rows[~left])
                return
        fit[rows] = mean

    split(train, np.arange(len(y)))
    return fit


def _data(source):
    with source.open(encoding="latin-1", newline="") as stream:
        rows = list(csv.DictReader(stream))

    def col(key):
        return np.array([float(row[key]) for row in rows])

    sale = col("sales_per_ret")
    lo, hi = np.percentile(sale, [5, 100], method="hazen")
    keep = (sale > lo) & (sale < hi)
    pid = col("productid.sur")
    q = col("post.launch.Q")
    if (
        len(rows) != 434
        or keep.sum() != 411
        or not np.isin(q, np.arange(1, 9)).all()
        or len(set(zip(pid, q))) != len(rows)
        or not np.array_equal(pid, pid.astype(int))
    ):
        raise ValueError("Expected the original B3 product-quarter panel")
    q = q[keep]
    ids, first, index = np.unique(
        pid[keep].astype(int), return_index=True, return_inverse=True
    )
    early = q <= 4
    if (
        not np.array_equal(ids, [*range(1, 56), 57])
        or early.sum() != 197
        or np.unique(index[~early]).size != len(ids)
    ):
        raise ValueError("Unexpected product IDs or Q1–Q4/Q5–Q8 coverage")
    cat = col("category")[keep]
    market = np.column_stack(
        [
            np.log(col("price")[keep]),
            np.log(col("promotion")[keep] + 0.01),
            col("launch.date.missing")[keep],
            *(cat == c for c in (2, 3, 4)),
            *(q == j for j in range(2, 9)),
        ]
    )
    scans = np.column_stack([col(k)[keep] for k in ("vS_1", "aI_1", "AI_2", "vmPFC_2")])
    if not np.array_equal(scans, scans[first][index]):
        raise ValueError("Expected the same four scan signals in all rows of a product")
    y0 = np.log(col("ret.frac")[keep])
    y1 = np.log(sale[keep])
    if not all(np.isfinite(a).all() for a in (market, scans, y0, y1)):
        raise ValueError("Non-finite inputs or outcomes in the retained panel")
    filters = {
        "wiersze_csv": len(rows),
        "p5": float(lo),
        "p100": float(hi),
        "regula": "p5 < sales_per_ret < p100, percentyle Hazena z całego CSV",
        "pozostalo": int(keep.sum()),
        "produkty": len(ids),
        "Q1_Q4": int(early.sum()),
        "Q5_Q8": int((~early).sum()),
        "bez_Q1_Q4_po_filtrze": ids[
            ~np.isin(np.arange(len(ids)), index[early])
        ].tolist(),
    }
    return ids, index, early, market, scans, y0, y1, filters


def _summary(rmse):
    """Descriptive statistics over overlapping splits, as in drzewo.json."""
    base = rmse[0]
    out = {}
    for name, scores in zip(_NAMES, rmse):
        diff = rmse[1, :, 1] - scores[:, 1]
        pct = 100 * (1 - scores[:, 1] / base[:, 1])
        out[name] = {
            "fMRI_lepsze_niz_ten_model": int((diff < 0).sum()),
            "percentyle_2.5_97.5_RMSE_fMRI_minus_ten_model": np.percentile(
                diff, [2.5, 97.5]
            ).tolist(),
            "srednie_RMSE_dystrybucja_sprzedaz": scores.mean(axis=0).tolist(),
            "zmniejszenie_RMSE_proc": (
                100 * (1 - scores.mean(axis=0) / base.mean(axis=0))
            ).tolist(),
            "wygrane_sprzedaz": int((scores[:, 1] < base[:, 1]).sum()),
            "percentyle_2.5_97.5_zmniejszenia_sprzedaz": np.percentile(
                pct, [2.5, 97.5]
            ).tolist(),
        }
    return out


def run(source, draws=1000):
    """Return observed product IDs, three paired OOS sales MSE vectors and metadata.

    Each test appearance contributes the squared error of each retained Q5–Q8
    row. All three models see exactly the same train and test rows. A short
    run may leave products untested. Those IDs are omitted from all vectors.
    """
    if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 1:
        raise ValueError("draws must be a positive integer")
    draws = int(draws)
    source = Path(source)
    ids, index, early, market, scans, y0, y1, filters = _data(source)
    with_scans = np.column_stack([market, scans])
    groups = np.random.default_rng(_SPLIT_SEED).random((draws, len(ids))) < 0.4
    code_rng = np.random.default_rng(_CODE_SEED)
    rmse = np.empty((len(_NAMES), draws, 2))
    totals = np.zeros((len(_NAMES), len(ids)))
    count = np.zeros(len(ids), dtype=int)
    for d, group in enumerate(groups):
        held = group[index]
        train = np.flatnonzero(~held | early)
        test = np.flatnonzero(held & ~early)
        if not len(test):
            raise ValueError(f"No test rows in draw {d}")
        test_ids = index[test]
        count += np.bincount(test_ids, minlength=len(ids))
        # A new code per product and split, fixed across its early and late rows.
        code = code_rng.standard_normal((len(ids), 4))[index]
        for m, x in enumerate((market, with_scans, np.column_stack([market, code]))):
            residual = y0 - _tree(x, y0, train)
            pred = _tree(np.column_stack([x, residual]), y1, train)
            sq = (y1[test] - pred[test]) ** 2
            totals[m] += np.bincount(test_ids, weights=sq, minlength=len(ids))
            rmse[m, d] = np.sqrt(np.mean(residual[test] ** 2)), np.sqrt(sq.mean())
    tested = count > 0
    base, fmri, noise = totals[:, tested] / count[tested]
    appearances = groups.sum(axis=0)
    info = {
        "sha256_csv": hashlib.sha256(source.read_bytes()).hexdigest(),
        "podzialy": draws,
        "min_lisc": _LEAF,
        "filtry": filters,
        "seed_podzialy": _SPLIT_SEED,
        "seed_kody": _CODE_SEED,
        "dobor": "Losowanie każdego rzeczywistego ID z prawdopodobieństwem 0,4. Test obejmuje jego Q5–Q8.",
        "kody": "Cztery N(0,1) na produkt, stałe w obrębie podziału, losowane ponownie w każdym podziale.",
        "wyniki": {"wczesne_kwartaly_w_treningu": _summary(rmse)},
        "produkty_testowane": int(tested.sum()),
        "wiersze_testowe_z_powtorzeniami": int(count.sum()),
        "podzialy_testowe_na_produkt_min_max": [
            int(appearances.min()),
            int(appearances.max()),
        ],
        "miara": "Wektor MSE uśrednia kwadraty błędów log(sales_per_ret) w obrębie produktu po wierszach testowych i powtórzeniach.",
        "ograniczenia": [
            "Filtr sprzedaży obejmuje wynik testowy. Cena, promocja i reszta z log(ret.frac) dotyczą ocenianego kwartału.",
            "Trening obejmuje wczesne wiersze produktów testowanych oraz także późniejsze daty innych produktów.",
            "Średnie RMSE, wygrane i percentyle opisują współzależne podziały. Percentyle nie są przedziałami ufności.",
        ],
    }
    return ids[tested], base, fmri, noise, info
