# Forecast data profiling

`profile_forecasts.py` runs data-quality checks on one export or every export in a folder.

## Run a profile

```powershell
python .\profile_forecasts.py `
  --folder ".\october 2026 r2 forecasts" `
  --trust-pickle
```

Use `--file` for one export. Results are written to `--out`, which defaults to
`profile_output`.

## Outputs

| File | Contents |
| --- | --- |
| `file_summary.csv` | One row per file with row and series counts, date coverage, observations, hard-check columns, and `checks_failed` |
| `model_stats.csv` | One row per file and model with descriptive statistics, zero and negative shares, and `best_model` selection frequency |
| `series_flags.csv` | One row per file, series, and flag with run date, affected-period count, and example values when available |

Model columns are columns beginning with `LGBM_`, `RF_`, or `XGB_`.

## Fixed-schedule checks

Provide `--step-days` and `--expected-periods` together when the expected forecast schedule is
known:

```powershell
python .\profile_forecasts.py `
  --file "<forecast-file>" `
  --step-days 1 `
  --expected-periods 35 `
  --out ".\profile_output\fixed-schedule" `
  --trust-pickle
```

The `missing_periods` warning checks for gaps and short tails from each series' first observed
date. It does not detect a missing start before the first observed date or a completely missing
series. Omit both options when the schedule varies or is unknown.

## Hard checks

| Check | Passes when |
| --- | --- |
| `required_columns` | Required pipeline columns are present |
| `unique_keys` | No duplicate `(unique_id, ds)` pairs exist |
| `no_nulls` | No required data is null |
| `single_run_date` | `ForecastRunDate` has one value |
| `run_date_matches_filename` | `ForecastRunDate` matches the dated filename, when applicable |
| `calendar_consistent` | `iso_week` and `month` agree with `ds` |
| `best_model_known` | Every `best_model` names a model column |
| `best_forecast_finite` | Every `best_forecast` is numeric and finite |
| `best_forecast_matches_model` | `best_forecast` matches the selected model within 0.01 |
| `denom_value_positive` | Every `denom_value` is greater than zero |

## Review flags and observations

Flags cover all exported dates, including dates before the run date.

- `invalid_forecast` identifies a file-level finite-value failure.
- `negative_forecast`, `all_zero_forecast`, and `ends_before_run_date` are review warnings,
  not hard failures.
- Observations include pre-run rows, pre-run series, rows per series, the most-selected model,
  and the negative and zero shares of `best_forecast`.
