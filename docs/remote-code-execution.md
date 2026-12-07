# Push code to the remote server

Server: `10.98.12.125`. Code is pushed into the collector folder `D:\Hamid-Code-Push` on the server, under a subfolder named for the project. This uses the `D$` admin share and needs local admin rights on the server.

## Choose the project name

Ask the user for `<project>`, a short folder name with letters, digits, and hyphens (for example `forecast-prod`). Do not guess it.

## Push the code

```powershell
$project = '<project>'
$dest = "\\10.98.12.125\D$\Hamid-Code-Push\$project"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
robocopy ".\preprocessing" "$dest\preprocessing" *.py /E /XD output __pycache__
Copy-Item '.\preprocessing\prepare_forecast.py' $dest -Force
```

Copy only the code the job needs. Never copy `output` folders or data; they can be gigabytes. The `*.py /XD output __pycache__` filter in the command above keeps only the code.

## Run it on the server

Open Remote Desktop to `10.98.12.125`, then double-click:

```text
D:\Hamid-Code-Push\<project>\run_<project>.bat
```

Create this `.bat` in the project folder during the push. It must use absolute `D:\Hamid-Code-Push\<project>\...` paths and write its log to the same folder. The log file ends with `EXIT=0` on success.

```bat
@echo off
cd /d D:\Hamid-Code-Push\<project>
"D:\shared\anaconda3\python.exe" prepare_forecast.py --input "D:\october 2026 r2 forecasts\all-models-with-selection-constrained-ea2f0427-e585-4d2d-9c00-2531ac7197d9-2026-10-29.csv" --output "D:\Hamid-Code-Push\<project>\output\forecasts_preprocessed_2026-10-29.pkl" > "D:\Hamid-Code-Push\<project>\run.log" 2>&1
echo EXIT=%ERRORLEVEL% >> "D:\Hamid-Code-Push\<project>\run.log"
```

Remote launch from the PC is not set up: it worked once and then was refused. Use Remote Desktop.
