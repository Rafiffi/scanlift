# Scanlift

**Does a new feature improve forecasts beyond the baseline and a random-feature control?** Scanlift estimates the reduction in held-out loss, its uncertainty and a one-sided p-value. It works with paired predictions or precomputed losses.

The bundled example reanalyzes a product sales dataset. In our forward simulation the scan model had a slightly higher average squared error than both competitors. Neither test supported an improvement. This finding is conditional on these forecasts and does not establish equivalence.

## Install

Python 3.10 or later. NumPy and SciPy are installed automatically. From a downloaded and unpacked release or a Git checkout, run this in the directory containing pyproject.toml.

```bash
python -m pip install .
python -m scanlift --version
```

Once version 1.1.0 is on [PyPI](https://pypi.org/project/scanlift/1.1.0/), install it by name.

```bash
python -m pip install scanlift==1.1.0
python -m scanlift --version
```

For the GitHub version you can install the tagged source directly.

```bash
python -m pip install "scanlift @ https://github.com/Rafiffi/scanlift/archive/refs/tags/v1.1.0.zip"
```

## Reproduce the numbers offline

```bash
python -m scanlift reproduce b3-output
```

Choose an empty or new folder. The command checks the packaged arrays, reruns 49,999 bootstrap draws and verifies the primary results. See `results.json`, `verification.json`, product-level CSVs and `boundaries.csv` in the output folder.

| Comparator for the scan model | Mean MSE reduction | 95% interval | One-sided p | Holm p |
|---|---:|---:|---:|---:|
| History, market and survey | −0.004900 | [−0.023118, 0.008608] | 0.74452 | 1.00000 |
| Same inputs plus four random features | −0.000578 | [−0.009523, 0.004196] | 0.59932 | 1.00000 |

Positive values favor the scan model. Each of 28 products receives equal weight. The 4,096 random feature draws share these products. The intervals are marginal and two-sided. The p-values test improvement in mean squared log-sales error. These are Scanlift's analyses of [the published data](https://osf.io/m7caf/). The original study addressed additional questions.

## Refit from the original CSV

```bash
python -m scanlift reproduce b3-refit --download --workers 4
```

This optional command contacts OSF, verifies the downloaded CSV by SHA-256, trains the models and compares 434,556 computed loss entries with the saved arrays. It can take several minutes. Use `--source path/to/revised_1_8q.csv` instead of `--download` for a local copy. The raw CSV is not distributed with Scanlift. [Design, data provenance and limitations](https://github.com/Rafiffi/scanlift/blob/main/docs/replication.md).

## Compare your own forecasts

```python
from scanlift import compare_predictions

result = compare_predictions(
    ids=list("ABCDEFGHIJKL"),
    actual=[51, 67, 88, 31, 62, 65, 54, 22, 78, 55, 82, 90],
    baseline=[50, 62, 84, 34, 59, 64, 55, 25, 79, 57, 84, 93],
    candidate=[53, 68, 86, 32, 61, 68, 55, 24, 79, 51, 85, 91],
    metric="mae",
    seed=421,
    reps=4999,
)
row = result["baseline"]
print(row["gain"], row["ci95"], row["p"], row["descriptive_only"])
```

Here the candidate saves about 0.58 units of absolute error per observation. For predictions from random-feature models, add `controls` as a matrix with one row per ID and one column per shared draw. Inspect `result["controls"]` and both `holm` values.

If you have already computed losses, use `compare_losses(ids, baseline, candidate, controls=None)`. Supply nonnegative losses with lower values preferred. For related observations, pass preassigned non-overlapping block IDs in `groups`. A generic bootstrap of individual rows can mislead on time series.

From a checkout, the same interface accepts [a CSV](https://github.com/Rafiffi/scanlift/blob/main/examples/forecast.csv).

```bash
scanlift compare examples/forecast.csv --metric mae
```

## Before making a decision

Use genuinely held-out forecasts. Fix the loss, direction and unit before looking at results. Check `descriptive_only`, the interval, the size of the gain and sensitivity to individual units. The procedure conditions on the fitted models. It cannot detect training leakage or establish causal effects, profit or general performance on future data.

[API and statistical assumptions](https://github.com/Rafiffi/scanlift/blob/main/docs/api.md) · [Reproduction guide](https://github.com/Rafiffi/scanlift/blob/main/docs/replication.md) · [Development and verification](https://github.com/Rafiffi/scanlift/blob/main/docs/development.md)

The code is available under the MIT license. The cited dataset and paper remain subject to their own terms.
