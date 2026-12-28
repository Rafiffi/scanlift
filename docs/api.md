# Statistical interface

Choose the unit and loss before comparing forecasts. A positive gain means the candidate reduced the competitor's mean loss. Each input row gets equal weight, even when resampling whole groups. Return values are ordinary JSON-compatible dictionaries.

## Python API

```python
from scanlift import compare_losses, compare_predictions

losses = compare_losses(
    ids=["north", "south", "east", "west"],
    baseline=[2., 2., 2., 2.],
    candidate=[0., 0., 0., 5.],
    controls=[[1., 3.], [2., 1.], [3., 1.], [2., 3.]],
    groups=["A", "A", "B", "B"],
    seed=421, reps=4999,
)
print(losses["baseline"]["gain"])              # 0.75
print(losses["controls"]["descriptive_only"])  # True, only two blocks
```

* `compare_losses(ids, baseline, candidate, controls=None, *, groups=None, seed=421, reps=4999)` accepts fixed, finite, nonnegative per-row losses. Examples include squared error, absolute error, Brier loss or a business cost supplied by the caller.
* `compare_predictions(ids, actual, baseline, candidate, controls=None, *, metric="mse", groups=None, seed=421, reps=4999)` scores point predictions against one actual value per row. The metric can be `mse` or `mae`. Negative outcomes or forecasts are allowed. The same absolute errors [0, 0, 0, 5] versus [2, 2, 2, 2] save 0.75 under MAE and cost 2.25 under MSE.
* `reproduce(folder, *, source=None, download=False, workers=1)` returns the [B3 report](replication.md). On platforms that spawn processes, guard parallel refits in scripts with `if __name__ == "__main__":`.
* The 1.0 entry point `compare(product, base, scans, random, *, groups=None, seed=421, reps=4999)` retains the historical labels for MSE. `compare_pair` is a low-level single-contrast helper. Use the top-level functions above for metric-neutral reports.

### Row identity

Provide at least two unique string or finite numeric IDs. Arrays without labels follow the given order. If a vector has a row index, it must exactly match the ID vector's index or, for unindexed IDs, its values. Scanlift does not sort, join or impute. Use explicit string labels for dates. Avoid mixed types that lose precision during float64 conversion. Keep values on a numerically reasonable scale.

Optional controls have shape (rows, draws). Each column contains forecasts or losses for one complete random-feature realization across units. A square matrix is rejected because orientation is ambiguous. A shared control draw is also the unit for Monte Carlo uncertainty. Match training data, tuning, transformations and test splits across competitors. Compare to the mean loss across draws, not the loss of their ensemble prediction.

Groups must be fixed in advance, with at least two independent blocks. Cluster by the dependence structure of the application. For example, group forecasts from a common store when stores are plausibly independent. Blocks do not automatically repair serial dependence, shared model selection or overlapping training sets.

## Estimator and tests

For each row form the competitor loss minus candidate loss. For random controls first average these paired differences over columns. The reported gain is the arithmetic mean of the row differences. Subtracting improvements over the same baseline cancels that baseline, so the second contrast compares candidate and controls directly.

Draw the same resampled units for both contrasts. For G groups and N rows, let S_g be the sum of centered differences within group g. The standard error is sqrt(G / (G − 1) × sum(S_g²)) / N. Each resample draws G whole groups with replacement. Recompute the mean and standard error using its actual row count. The bootstrap-t root is the resampled change from the observed mean divided by its resampled standard error.

The alternative is a positive mean gain. Count upper-tail roots at least as large as the observed gain divided by its standard error and use (count + 1) / (reps + 1). Invert equal-tail bootstrap-t quantiles for a two-sided 95% interval. Undefined roots count against rejection and widen both tails. At or above floor((reps + 1) / 40) undefined roots, use the centered basic bootstrap with finite-group adjustment and flag the result as descriptive. Zero observed variation returns a point interval, a conservative p placeholder of 1 and a descriptive flag. A constant sample cannot calibrate uncertainty.

The model targets mean loss under the assumed resampling scheme. The one-sided p-value and two-sided interval answer different questions. Fewer than ten resampling units, fewer than 999 draws, the basic fallback and degenerate samples receive `descriptive_only=true`. These rules are warnings. Passing them does not ensure calibration, especially with skewed losses. The bootstrap does not refit models inside each resample.

| Field | Interpretation |
|---|---|
| n, units, sizes, draws | Rows, resampling units, rows in each group and control columns |
| candidate_loss, metric | Mean loss and measurement type |
| baseline, controls | Comparator summaries. The second exists only with controls |
| gain, loss, relative_gain | Absolute improvement, mean competitor loss, improvement divided by competitor loss or null at zero |
| p, ci95, se | One-sided p, marginal two-sided 95% interval and standard error |
| holm | Adjusted p for the two comparisons when controls are present. No adjustment for other analyses |
| method, zero_se_draws, descriptive_only | Bootstrap method, unstable resamples and warning flag |
| loo_row, loo_unit | Min and max gain after deleting one row or one resampling unit |
| ties | Rows with zero paired difference |
| mcse | Standard deviation of mean gain across draws divided by sqrt(draws), null with one draw. This assumes independent draws |

## CSV interface

Use `scanlift compare FILE.csv --metric mae --reps 4999 --seed 421`. The output is JSON. Use UTF-8, comma separators, a header, decimal points and the four required fields `id,actual,baseline,candidate`. Optional fields are `group` and named columns such as `control_1,control_2`. Empty fields, extra columns and duplicate IDs fail. The CLI keeps trimmed ID and group labels as strings, including leading zeros. Plain integer strings share the same sampling order as their integer counterparts. The labels '01', '1' and the integer 1 remain distinct in Python. Use the same text labels across interfaces for exact reproducibility. The CLI parses values as float64 and rejects nonzero entries converted to zero and inexact integer conversions. Use modest scales and pre-validate source precision if the measurements are large.

Near a decision threshold, simulation noise can move a p-value across the threshold. Plan enough replicates in advance. With p around 0.05, approximate simulation error is 0.0031 at 4,999 draws and 0.0010 at 49,999 draws. Report the seed and sensitivity. Do not select a seed or draw count to obtain a preferred decision.
