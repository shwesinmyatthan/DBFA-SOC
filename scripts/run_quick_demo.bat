@echo off
python scripts\verify_manifests.py
if errorlevel 1 exit /b 1
python scripts\run_quick_demo.py
if errorlevel 1 exit /b 1
