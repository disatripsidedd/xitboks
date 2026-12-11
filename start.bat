@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Starting Hitbox (full 4-model v7 ensemble)...
if exist "%~dp0.venv\Scripts\python.exe" (
    "%~dp0.venv\Scripts\python.exe" -u "%~dp0app.py"
) else (
    python -u "%~dp0app.py"
)
pause
