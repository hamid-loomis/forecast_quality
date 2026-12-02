# Comparing forecast runs

`compare_forecast_accuracy.py` compares the NRMSE_RMS distributions produced for multiple
forecast runs.

## Run a comparison

```powershell
python .\compare_forecast_accuracy.py `
  --folder ".\forecast_accuracy_output" `
  --base-denom-group 1-5
```

The script recursively finds `forecast_accuracy_by_series.csv` files inside folders named
`base-denom-1-5` or `base-denom-6-14`. Each summary must represent exactly one forecast run date.

By default, outputs are written to:

```text
forecast_accuracy_output\comparison\base-denom-<group>
```

Use `--out` to override that location.

## Distribution reports

- `nrmse_rms_run_statistics.csv` contains per-run series, score, zero, and plotted counts plus
  median and mean plotted NRMSE_RMS.
- `nrmse_rms_comparison.png` contains date-labeled, small-multiple histograms with common
  scales.

Exact-zero and blank scores are omitted from the plotted distribution. The positive values use a
shared logarithmic scale.

## Statistical tests

Tests use series with a positive, nonblank NRMSE_RMS in every run.

### Global test

The global comparison is a Friedman repeated-measures rank test and is saved to
`nrmse_rms_global_test.csv`. At least three runs and at least one series with complete positive
scores are required. Kendall's W is reported as an effect-size measure.

### Pairwise tests

Pairwise differences use two-sided Wilcoxon signed-rank tests and Holm-adjusted p-values. Results
are saved to `nrmse_rms_pairwise_tests.csv`, including:

- Paired series count
- Number of nonzero differences
- Median `run_b - run_a` NRMSE_RMS difference
- Wilcoxon statistic
- Raw and Holm-adjusted p-values

Statistical significance should be read alongside the median differences and plotted
distributions; a significant result does not by itself establish practical importance.
