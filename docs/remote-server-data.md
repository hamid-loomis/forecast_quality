# Remote server data

Server: `\\10.98.12.125` (company VPN required). Use the IP, not `A1-VLPFC01-D`, which does not resolve from the PC.

## Read the newest file

```powershell
python .\forecast_reader.py --folder "\\10.98.12.125\october 2026 r2 forecasts" --trust-pickle
python .\forecast_reader.py --folder "\\10.98.12.125\PROD-data" --prefix demand --trust-pickle
```

Prefixes for PROD-data: `demand`, `all-demand`, `dims`.

## Update the local folder with new data

```powershell
robocopy "\\10.98.12.125\PROD-data" ".\PROD-data" /E
robocopy "\\10.98.12.125\october 2026 r2 forecasts" ".\october 2026 r2 forecasts" *.csv
```

This copies only new or changed files. Local files are never deleted.

## Username and password

Your login (`logicpath\<username>`) is saved in Windows Credential Manager, not in this project. To save it so it survives a restart, run this once and type your password at the prompt:

```powershell
cmdkey /add:10.98.12.125 /user:logicpath\<username> /pass
```

Run it again after changing your password.
