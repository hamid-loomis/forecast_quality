# Data from the server

Server: `\\10.98.12.125` (company VPN required)

| Data | Server folder | Prefix |
|---|---|---|
| Forecasts | `\\10.98.12.125\october 2026 r2 forecasts` | *(default)* |
| PROD demand | `\\10.98.12.125\PROD-data` | `demand` or `all-demand` |
| PROD dims | `\\10.98.12.125\PROD-data` | `dims` |

## Username and password

Your login (`logicpath\<username>`) is stored in Windows Credential Manager,
not in this project. Windows created that entry when you signed in to the
folder in File Explorer. To make sure it stays saved after a restart, run this
once and type your password when asked:

```powershell
cmdkey /add:10.98.12.125 /user:logicpath\<username> /pass
```

Run it again after changing your password.

## Read the newest file from the server

```powershell
python .\forecast_reader.py --folder "\\10.98.12.125\october 2026 r2 forecasts" --trust-pickle
python .\forecast_reader.py --folder "\\10.98.12.125\PROD-data" --prefix demand --trust-pickle
```

In Python:

```python
from forecast_reader import load_latest_forecast

path, demand = load_latest_forecast(r"\\10.98.12.125\PROD-data", prefix="demand", trust_pickle=True)
```

## Copy new data to the local folder

```powershell
robocopy "\\10.98.12.125\october 2026 r2 forecasts" ".\october 2026 r2 forecasts" *.csv
robocopy "\\10.98.12.125\PROD-data" ".\PROD-data" *.csv *.pkl
```

This copies only new or changed files. Local files are never deleted.
