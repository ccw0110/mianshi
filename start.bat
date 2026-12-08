@echo off
setlocal
cd /d "%~dp0"
title Interview Assistant

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo Startup failed with exit code %EXIT_CODE%.
    echo Review the error above and the latest file in the logs folder.
    echo You can also double-click check.bat for an offline self-check.
    pause
)

exit /b %EXIT_CODE%
