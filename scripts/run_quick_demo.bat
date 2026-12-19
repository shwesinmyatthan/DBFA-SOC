@echo off
setlocal EnableDelayedExpansion
cd /d "%~dp0.."
python -c "import numpy, scipy, torch" >nul 2>nul
if errorlevel 1 (
  if not exist .venv\Scripts\python.exe python -m venv .venv
  set PY=.venv\Scripts\python.exe
  !PY! -m pip install --quiet --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-demo.txt
) else (
  set PY=python
)
!PY! scripts\verify_manifests.py
if errorlevel 1 exit /b 1
!PY! scripts\run_quick_demo.py
if errorlevel 1 exit /b 1
