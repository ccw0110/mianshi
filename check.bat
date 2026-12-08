@echo off
setlocal
cd /d "%~dp0"
title Interview Assistant Self-Check

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0check.ps1"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if "%EXIT_CODE%"=="0" (
    echo Self-check completed. WARN items can be fixed before the interview.
) else (
    echo Self-check found a blocking problem. Review the messages above.
)
echo No external network check was performed.
pause
exit /b %EXIT_CODE%
