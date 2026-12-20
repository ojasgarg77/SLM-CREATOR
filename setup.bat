@echo off
cd /d "%~dp0"
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH.
    pause
    exit /b 1
)
python bootstrap.py
if %errorlevel% neq 0 (
    echo Setup encountered an error.
    pause
    exit /b 1
)
pause
