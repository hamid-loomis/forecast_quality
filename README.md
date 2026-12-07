# Forecast quality

Utilities for reading, profiling, joining, and evaluating forecast exports against PROD demand.

## Quick start

```powershell
python -m pip install -r requirements.txt
python .\profile_forecasts.py --folder ".\october 2026 r2 forecasts" --trust-pickle
python .\evaluate_forecast_accuracy.py --file "<combined.csv.gz>" --out "<accuracy-folder>"
```

## Workflow

1. [Read forecast and PROD-data exports](docs/forecast-data.md)
2. [Profile forecast data quality](docs/forecast-profiling.md)
3. [Calculate NRMSE_RMS](docs/forecast-accuracy.md)
4. [Compare forecast runs](docs/comparing-forecast-runs.md)

## Data access and safety

- [Remote server and local data transfer](docs/remote-server-data.md)
- [Staging and running code on the remote server](docs/remote-code-execution.md)
- Many exports contain pickles, even when the filename ends in `.csv`. Use
  `--trust-pickle` only with data from trusted sources because pickles can execute code.
