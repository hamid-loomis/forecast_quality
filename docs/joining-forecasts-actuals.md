# Joining forecasts to actual demand

`combine_forecasts_actuals.py` creates one combined row per forecast series and target day.

## Run the join

```powershell
python .\combine_forecasts_actuals.py `
  --forecast-file "<forecast-file>" `
  --out "<combined-file.csv.gz>" `
  --trust-pickle
```

By default, actuals come from the newest `all-demand` export in `PROD-data`. Use
`--actuals-file` to pin an exact snapshot or `--actuals-folder` to search another folder.

## Join keys

The join uses:

- `clientId`
- `c3BranchId`
- `clientDenomId`
- calendar day (`ds` compared with the normalized `activityDate`)

The client, branch, and denomination values are parsed from the forecast `unique_id`.
`EntityTypeId` and `baseDenomId` are retained from the forecast but are not join keys and are not
required in the actuals export.

## Duplicate and ambiguity rules

- Duplicate forecast `(unique_id, ds)` rows fail.
- Different forecast IDs that map to the same PROD key and day fail.
- Multiple actual rows for a requested key and day fail, including duplicates split across
  processing chunks.
- The script does not multiply forecast rows to accommodate duplicate actuals.

## Match status

| Status | Meaning |
| --- | --- |
| `matched` | A demand row exists and `actualDemand` is finite and numeric, including zero |
| `invalid_actual` | A matching row exists, but demand is null, nonnumeric, or infinite |
| `no_actual_row` | No demand row matches the requested series and day |

Blank actual values remain blank; they are never converted to zero.

## Combined output

The combined output retains the selected forecast fields and adds:

- `actualDemand`
- `actual_match_status`
- `horizon_days`, calculated as target day minus forecast run day
- `forecast_file`
- `actuals_file`

Forecast and actual values are not rescaled. Confirm unit and sign conventions before evaluation.
Negative horizons are retained in the combined file but excluded from forward-accuracy metrics.
