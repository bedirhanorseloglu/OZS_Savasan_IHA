@echo off
chcp 65001 >nul
cd /d "%~dp0"
title Savasan IHA - Canli 3B Simulasyon

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" live_simulation.py
) else (
    python live_simulation.py
)

if errorlevel 1 (
    echo.
    echo Simulasyon bir hata ile kapandi. Detaylar yukarida goruntulenmektedir.
    pause
)
