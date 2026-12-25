@echo off
rem Double-click to start the app on this computer. Works offline once the data and models are built.
rem Everything else (ports, waiting, opening the browser) is in scripts\run_local.py.
title Monsoon and Crop Yield Intelligence
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo The Python environment is missing. Set it up once, with internet, from this folder:
    echo.
    echo     python -m venv .venv
    echo     .venv\Scripts\python -m pip install -e ".[dev,app]"
    echo.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" scripts\run_local.py %*
if errorlevel 1 pause
