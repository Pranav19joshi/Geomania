@echo off
REM Creates .venv and installs requirements.txt, keeping downloads in this folder.
setlocal
cd /d "%~dp0"

set "TMP=%CD%\.cache\tmp"
set "TEMP=%CD%\.cache\tmp"
set "PIP_CACHE_DIR=%CD%\.cache\pip"
if not exist "%TEMP%" mkdir "%TEMP%"

if not exist ".venv\Scripts\python.exe" (
    where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
)
if not exist ".venv\Scripts\python.exe" (
    echo Could not create .venv. Install Python 3 from python.org and try again.
    exit /b 1
)

REM Saved in .venv\pip.ini, so later manual installs use the same cache.
.venv\Scripts\python.exe -m pip config --site set global.cache-dir "%PIP_CACHE_DIR%" || exit /b 1
.venv\Scripts\python.exe -m pip install -r requirements.txt
