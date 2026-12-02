# Forecast quality

Utilities for reading, profiling, joining, and evaluating forecast exports against PROD demand.

## Quick start

```powershell
python -m pip install -r requirements.txt
python .\profile_forecasts.py --folder ".\october 2026 r2 forecasts" --trust-pickle
python .\combine_forecasts_actuals.py --forecast-file "<forecast-file>" --out "<combined.csv.gz>" --trust-pickle
python .\evaluate_forecast_accuracy.py --file "<combined.csv.gz>" --out "<accuracy-folder>"
python .\join_scores_forecast_accuracy.py --scores-file "<scores.csv>" --accuracy-file "<accuracy-folder>\forecast_accuracy_by_series.csv" --out "<scores-vs-errors.csv>"
```

## Workflow

1. [Read forecast and PROD-data exports](docs/forecast-data.md)
2. [Profile forecast data quality](docs/forecast-profiling.md)
3. [Join forecasts to actual demand](docs/joining-forecasts-actuals.md)
4. [Calculate NRMSE_RMS](docs/forecast-accuracy.md)
5. [Compare forecast runs](docs/comparing-forecast-runs.md)
6. [Compare historical scores with forecast error](docs/comparing-scores-forecast-errors.md)

## Data access and safety

- [Remote server and local data transfer](docs/remote-server-data.md)
- Many exports contain pickles, even when the filename ends in `.csv`. Use
  `--trust-pickle` only with data from trusted sources because pickles can execute code.
