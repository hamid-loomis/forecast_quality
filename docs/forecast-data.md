# Forecast and PROD-data exports

## Setup

```powershell
python -m pip install -r requirements.txt
```

For remote paths and instructions for copying data locally, see
[Remote server and local data transfer](remote-server-data.md).

## Dated export names

`forecast_reader.py` selects the newest dated export matching:

```text
<prefix>-<uuid>-YYYY-MM-DD.csv|pkl
```

Selection fails instead of falling back to an older export when the folder is unavailable,
the newest export cannot be read, or multiple files share the newest date.

The default forecast prefix is `all-models-with-selection-constrained`. PROD-data commonly
uses `demand`, `all-demand`, or `dims`.

## Read the newest export

```powershell
# Forecasts
python .\forecast_reader.py `
  --folder ".\october 2026 r2 forecasts" `
  --trust-pickle

# PROD demand
python .\forecast_reader.py `
  --folder ".\PROD-data" `
  --prefix all-demand `
  --trust-pickle
```

If `--folder` is omitted, `FORECAST_DATA_DIR` is used.

From Python:

```python
from forecast_reader import load_latest_forecast

path, df = load_latest_forecast(
    r".\PROD-data",
    prefix="all-demand",
    trust_pickle=True,
)
```

## Read a specific export

```python
from forecast_reader import read_export

df = read_export(
    r".\october 2026 r2 forecasts\example-2026-10-27.csv",
    trust_pickle=True,
)
```

The reader accepts a plain CSV, a pandas pickle, or a ZIP containing exactly one payload.
It checks the payload signature rather than relying only on the filename extension.

## Pickle safety

Some `.csv` exports are ZIP archives containing a pandas pickle. Pickles can execute arbitrary
code during loading. Use `--trust-pickle` or `trust_pickle=True` only for exports from a trusted
producer and a folder that untrusted users cannot modify.
