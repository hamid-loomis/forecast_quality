# Forecast accuracy

`evaluate_forecast_accuracy.py` calculates horizon-wide NRMSE_RMS for each
`(unique_id, ForecastRunDate)` group.

## Run an evaluation

```powershell
python .\evaluate_forecast_accuracy.py `
  --file "<combined-file.csv.gz>" `
  --out "<accuracy-folder>"
```

The input can be one combined CSV/CSV.GZ file, one pandas pickle, or a folder of these.

Pickles (for example `preprocessing/output/forecast_demand_scored-*.pkl`) require
`--trust-pickle`. `preprocessing/join_forecast_demand.py` writes the columns the evaluator
reads:

- `actual_match_status`: `no_actual_row` where `actual_filled` is true, otherwise `matched`.
- `horizon_days`: `ds` minus `ForecastRunDate` in calendar days.
- `best_forecast_normalized` and `actualDemand_normalized`: raw values divided by `denom_value`,
  which must be positive. Used only with `--value-scale normalized`.

```powershell
python .\evaluate_forecast_accuracy.py `
  --file ".\preprocessing\output\forecast_demand_scored-2026-10-29.pkl" `
  --trust-pickle `
  --out "<accuracy-folder>"
```

## Value scale

Use `--value-scale normalized` to score `best_forecast_normalized` and
`actualDemand_normalized` (both divided by `denom_value`) instead of the raw values:

```powershell
python .\evaluate_forecast_accuracy.py `
  --file "<combined-file.csv.gz>" `
  --value-scale normalized `
  --out "<accuracy-folder>"
```

The default is `raw`. Summaries record the chosen scale in `value_scale`. NRMSE_RMS is unchanged by
normalization because the denominator scales with the numerator.

## Scoring eligibility

A row is scored when:

- `actual_match_status` is `matched`
- forecast and actual values are finite
- `horizon_days` is zero or greater

Rows with negative horizons, missing actuals, invalid actuals, or invalid forecasts are excluded
and counted in the summary. Zero-horizon rows are scored.

## Metrics

### NRMSE_RMS

```text
nrmse_rms =
    sqrt(sum((forecast - actual)^2) / sum(actual^2))
```

Both sums use the same scored periods. This metric is unitless and handles negative and positive
actual values through squared magnitude.

- `0` means perfect predictions.
- `1` means forecast error RMS equals the actual-value RMS.
- Values greater than `1` indicate error larger than the actual-value RMS.
- Perfect all-zero forecasts and actuals produce `0`.
- A nonzero forecast error with an all-zero actual scale is blank because the ratio is undefined.
- A group with no scored periods is blank.

NRMSE_RMS is a per-series normalization; it does not eliminate the weighting introduced when a
pooled run-level ratio is calculated over all rows.

## Base-denomination groups

Use:

```powershell
--base-denom-group 1-5
--base-denom-group 6-14
```

Ranges are inclusive and applied before scoring. Write each group to a separate output folder.

## Outputs

`forecast_accuracy_by_series.csv` contains one row per series and run date, including:

- Forecast and scored horizon bounds
- `forecast_rows` and `scored_periods`
- Exclusion counts
- `nrmse_rms`

When the combined input includes historical score metadata, the summary also
retains the final and activity scores, series type/status, cap values and flags,
cap state, score match status, score as-of date, and score-file provenance. This
allows accuracy to be compared across regular/intermittent and capped/un-capped
groups without rejoining a second time. The evaluator fails if any of these
series-level fields changes between horizon rows for the same forecast series.

`nrmse_rms_histogram.png` shows positive values on a logarithmic scale and reports exact-zero
and blank counts. The log scale is used because the distribution can span several orders of
magnitude; equal visual widths represent multiplicative rather than additive differences.

## Weekly aggregate accuracy

`evaluate_weekly_forecast_accuracy.py` evaluates weekly forecast and actual
totals rather than daily timing:

```powershell
python .\evaluate_weekly_forecast_accuracy.py `
  --file ".\forecast_accuracy_output\october-29-2026\forecast_actuals.csv.gz" `
  --base-denom-group "1-5" `
  --out ".\forecast_accuracy_output\october-29-2026\weekly-accuracy\base-denom-1-5"
```

Weeks are Monday through Sunday. The script sums signed forecast and actual
values only for scored days:

```text
weekly_error = sum(best_forecast) - sum(actualDemand)
weekly_nrmse_rms = sqrt(weekly_error² / weekly_actual²)
```

This intentionally measures weekly volume agreement; forecast errors on
different days can offset within the weekly totals.

The weekly detail distinguishes `complete`, `horizon_partial`, `data_partial`,
and `unscored` weeks. A complete week has seven forecast calendar days and
seven scored days. The series/horizon output excludes all partial and unscored
weeks, then pools their weekly squared-error and actual-squared components:

```text
horizon_weekly_nrmse =
  sqrt(sum(complete_week_error²) / sum(complete_week_actual²))
```

The evaluator writes:

- `forecast_accuracy_by_week.csv`
- `forecast_accuracy_by_series_weekly.csv`
- `weekly_nrmse_rms_histogram.png`

Historical score, series type, cap state, and source provenance are retained
when the combined input contains them.

## Error histogram

`plot_error_histogram.py` plots the absolute forecast error for each scored row
(`best_forecast - actualDemand` on the chosen value scale), using the same log-scale style as the
NRMSE_RMS histogram:

```powershell
python .\plot_error_histogram.py `
  --file ".\forecast_accuracy_output\october-29-2026\forecast_actuals.csv.gz" `
  --base-denom-group 1-5 `
  --value-scale normalized `
  --out ".\forecast_accuracy_output\october-29-2026\error-histogram\base-denom-1-5\normalized"
```

The plot reports exact-zero, over-forecast, and under-forecast row counts.
