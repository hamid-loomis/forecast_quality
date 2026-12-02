# Comparing historical scores with forecast error

`join_scores_forecast_accuracy.py` joins one historical score row per series to
the one-row-per-series output from `evaluate_forecast_accuracy.py`. The comparison
uses the historical score based on data through the day before the forecast run,
without duplicating it across the forecast horizon.

## Inputs

- A `forecast_accuracy_by_series.csv` file containing `nrmse_rms`
- A historical-demand score CSV containing:
  - `clientId`
  - `c3BranchId`
  - `clientDenomId`
  - `baseDenomId`
  - `as_of_date`
  - `score_0_to_5`
  - `scoring_method`
  - `score_status`
  - `status`
  - `is_intermittent`
  - `score_cap`
  - `score_cap_applied`
  - `recent_inactive_run_cap_triggered`
  - `reason`
  - `evidence`

## Run the join

```powershell
python .\join_scores_forecast_accuracy.py `
  --scores-file ".\scores\<as-of-YYYY-MM-DD-score-snapshot>.csv" `
  --accuracy-file ".\forecast_accuracy_output\october-29-2026\accuracy\base-denom-1-5\forecast_accuracy_by_series.csv" `
  --out ".\score_comparison_output\october-29-2026-scores-vs-errors.csv"
```

By default, the script requires:

```text
ForecastRunDate = as_of_date + 1 day
```

This prevents a score built from the wrong observation window from being compared
with a forecast. Use `--score-lead-days N` only when the score-to-forecast cadence
is intentionally different.

## Join behavior

The join is left-to-right:

```text
forecast accuracy series
LEFT JOIN historical score
ON clientId, c3BranchId, clientDenomId, baseDenomId
```

The script preserves one row per forecast series. All score columns except the
four join IDs are copied with a `historical_` prefix, including
`historical_score_0_to_5`. `score_match_status` is `matched` or `no_score_row`.
Duplicate score or accuracy series fail rather than multiplying rows.

For analysis, two normalized grouping columns are added:

| Column | Values | Meaning |
| --- | --- | --- |
| `historical_series_type` | `regular`, `intermittent`, `insufficient_data` | The score's `scoring_method` |
| `historical_score_cap_state` | `applied`, `condition_only`, `none`, `no_score_row` | Whether a cap reduced the score, the inactive-run condition existed without reducing it, or there was no cap/match |

The raw score fields remain available with a `historical_` prefix for drill-down.
In particular:

- `historical_scoring_method` and `historical_is_intermittent` identify regular
  versus intermittent series.
- `historical_score_cap`, `historical_score_cap_applied`, and
  `historical_recent_inactive_run_cap_triggered` show the configured cap and
  whether the cap or its triggering condition applied.
- `historical_reason` and `historical_evidence` explain score and cap conditions.

Rows suitable for correlation or model comparison have:

- `score_match_status = matched`
- a nonblank `historical_score_0_to_5`
- a nonblank `nrmse_rms`

## Plot NRMSE_RMS by series type and score group

Generate focused shared-axis histograms for the enriched accuracy summary:

```powershell
python .\plot_nrmse_by_score.py `
  --accuracy-file ".\forecast_accuracy_output\october-29-2026\accuracy\base-denom-1-5\forecast_accuracy_by_series.csv" `
  --out ".\forecast_accuracy_output\october-29-2026\score-error-comparison"
```

The default score groups are:

- Group 1: `[0, 1.5)`
- Group 2: `[1.5, 2.5)`
- Group 3: `[2.5, 3.5)`
- Group 4: `[3.5, 4.5)`
- Group 5: `[4.5, 5]`
- `no_score`: blank score or no matched score row

Rows are separated by `regular`, `intermittent`, `insufficient_data`, and
`unknown` series type. NRMSE values greater than zero use a shared logarithmic
scale so heavy tails remain visible. Exact-zero and blank NRMSE values are
reported as counts in each panel rather than plotted. To override the score
boundaries, pass comma-separated edges beginning with 0 and ending with 5:

```powershell
--score-bin-edges "0,1,2,3,4,5"
```

The output folder contains six focused plots:

- `nrmse_rms_regular_by_score_group.png`
- `nrmse_rms_intermittent_by_score_group.png`
- `nrmse_rms_insufficient_data_by_score_group.png`
- `nrmse_rms_all_series_overall.png`
- `nrmse_rms_regular_overall.png`
- `nrmse_rms_intermittent_overall.png`

The score-group plots show only populated score groups and omit `unknown` type
and `no_score` rows. The overall plots aggregate across score groups.

It also contains:

- `nrmse_rms_score_group_statistics.csv`
- `nrmse_rms_score_group_bins.csv`
- `nrmse_rms_cap_state_audit.csv`

The cap-state audit keeps `applied`, `condition_only`, `none`, and
`no_score_row` separate without crowding the main histogram.

## October 29 custom run

For the October 29 forecast, the score file must have one `as_of_date` of
`2026-10-28`, for example:

```powershell
python .\join_scores_forecast_accuracy.py `
  --scores-file ".\scores\historical-demand-scores-2026-10-28.csv" `
  --accuracy-file ".\forecast_accuracy_output\october-29-2026\accuracy\base-denom-1-5\forecast_accuracy_by_series.csv" `
  --out ".\score_comparison_output\october-29-2026-scores-vs-errors.csv"
```

The current `scores\historical-demand-scores.csv` is based on `2026-11-28`, so
the script correctly rejects it for the October 29 output. Use the October 28
score snapshot to avoid leakage from later actual demand.
