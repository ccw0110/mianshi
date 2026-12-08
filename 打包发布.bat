@echo off
setlocal
cd /d "%~dp0"
title Build Cloud Portable Interview Assistant

powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0build_cloud_portable.ps1"
set "EXIT_CODE=%ERRORLEVEL%"

echo.
if not "%EXIT_CODE%"=="0" (
    echo Packaging failed with exit code %EXIT_CODE%.
    echo Please keep this window open and check the error above.
) else (
    echo Cloud portable build completed. The ZIP file is in the dist folder.
)
pause
exit /b %EXIT_CODE%
