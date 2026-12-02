# Forecast accuracy

`evaluate_forecast_accuracy.py` calculates horizon-wide NRMSE_RMS for each
`(unique_id, ForecastRunDate)` group.

## Run an evaluation

```powershell
python .\evaluate_forecast_accuracy.py `
  --file "<combined-file.csv.gz>" `
  --out "<accuracy-folder>"
```

The input can be one combined CSV/CSV.GZ file or a folder of combined files.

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

`nrmse_rms_histogram.png` shows positive values on a logarithmic scale and reports exact-zero
and blank counts. The log scale is used because the distribution can span several orders of
magnitude; equal visual widths represent multiplicative rather than additive differences.
