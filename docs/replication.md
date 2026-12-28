# Reproducing the B3 analysis

**Our forward test did not find evidence that scan features reduced average prediction error.** It concerns held-out log sales per store on one sample. It cannot settle the value of neuroscience in other applications.

## Data and scope

Paulo Albuquerque, Anita Tusche, Marton Varga, Nadine Gier, Bernd Weber and Hilke Plassmann, [Do fMRI Data Improve Predictions of Product Adoption by Store Managers and Sales per Store of Consumer Packaged Goods?](https://doi.org/10.1177/00222437261457044), Journal of Marketing Research. See [the OSF project](https://osf.io/m7caf/) and [the analysis CSV](https://osf.io/download/eb6d2/).

The forward split, random-feature control, comparisons and bootstrap here are Scanlift's reanalysis. The original paper has a broader scope. Our software does not reconstruct participants' scans, audit the original acquisition process or independently replicate the study on new observations.

Input file `revised_1_8q.csv` has the following SHA-256.

```text
fdbb3a58392a2e4eaca14fb6c12f9d7231c037c6e3bee9337cda6baa63eb91a6
```

The package contains computed loss arrays, design identifiers and aggregated diagnostics. No copy of the input CSV is distributed. OSF availability and terms are controlled by the original providers.

## Two paths

1. Run `python -m scanlift reproduce b3-replay` to verify packaged files and recompute statistics offline. This exercises the inference code on the saved loss arrays.
2. Run `python -m scanlift reproduce b3-refit --download --workers 4` or `python -m scanlift reproduce b3-refit --source revised_1_8q.csv --workers 4` to refit from the CSV. Use a new directory on each run. The download stays in your output folder. For parallel runs set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1 before starting Python. Reduce workers on memory-constrained machines.

Successful completion writes `verification.json` last. The refit compares all 434,556 loss entries to the packaged arrays with absolute tolerance 1e-8, checks shapes, product IDs, counts, dates and penalties, and checks primary p-values to 0.000021 and Holm values to 1. A failure leaves diagnostic files. Use the verification record to distinguish a completed run. The packaged reference environment was Windows, Python 3.14.3, NumPy 2.4.2, SciPy 1.17.0. Floating-point ties and tree splits can differ on other platforms. Reproduce in that environment if a check fails.

## Forecast protocol

* Estimate the change in log sales per store from the fourth quarter to each observed quarter 5–8. Features include fourth-quarter sales, distribution, price, promotion, category, launch information, target quarter and three survey columns. The scan model adds four recorded features. A second comparator adds four independent standard normal features per product, fixed across dates for each realization.
* For each eligible product with a cutoff after week 168, train on outcomes already observed by its cutoff. Standardize in the training fold. Choose ridge penalties from 0.001, 0.01, 0.1, 1, 10 and 100 by leaving each training product out. Retune per comparator and realization. The frozen sensitivity uses week 168 for all training cutoffs.
* Compute a product's MSE across its observed target quarters, then give products equal weight. There are 28 held-out products and 105 target rows. The primary comparisons in `results.json` are `main.product.history` and `main.product.code`. They compare the scan model with the baseline and with the baseline augmented by random features. The latter uses 4,096 draws with seed 61377. The paired bootstrap uses seed 421 and 49,999 draws. Apply Holm within this family of two tests.
* The calendar sensitivity excludes products 13, 28 and 31 with inconsistent fourth-quarter timing. It retains 25 products and 93 target rows. Calendar groups use the cutoff week. `boundaries.csv` varies the origin of 13-week blocks for the frozen calendar control. The resulting p-values are exploratory, with few groups.
* The separate CART diagnostic uses 1,000 overlapping splits and averages squared errors over test appearances for each product. Its comparator omits the survey. Selection and some predictors use contemporaneous sales-quarter information. This historical comparison cannot evaluate prospective ordering at the fourth-quarter cutoff. The legacy `tree.json` keys and notes are in Polish.

## Reading the result

On 20 of the 28 products, scan loss was below mean random-control loss. The exploratory one-sided sign test (p = 0.01785) addresses frequency of wins. It does not account for their sizes. The mean paired gain versus controls was negative (−0.000578), with bootstrap p = 0.59932. Both statements can hold. Removing product 31 alone changes the mean gain to +0.001287. That sensitivity is a reason for caution, not a basis for dropping the product. The share of random realizations with smaller overall MSE is a separate descriptive statistic.

Products overlap in calendar time, fitting samples, survey respondents and market. Neither product bootstrap nor calendar sensitivity guarantees independent errors. The intervals condition on the realized fits and controls. They do not measure profitability or the full uncertainty of training a new model.

[Statistical API](api.md) · [Verification and contribution guide](development.md)
