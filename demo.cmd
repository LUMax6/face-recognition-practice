@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Missing project Python environment.
    pause
    exit /b 1
)
if not exist "models\orl-metric.pt" (
    echo Missing demonstration checkpoint.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app.py --checkpoint models/orl-metric.pt --database metric-demo.sqlite3 --image demo_samples/01_s14.png --camera-backend msmf
if errorlevel 1 pause

