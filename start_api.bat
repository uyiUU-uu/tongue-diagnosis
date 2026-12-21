@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
title TongueAPI - Live Log
cd /d "%~dp0"

rem Foreground log; also mirrored to logs\api_server.log by run_api.py.
set "KMP_DUPLICATE_LIB_OK=TRUE"
set "PYTHONHOME="
set "PYTHONPATH=%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "PY="
for /f "delims=" %%p in ('powershell -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0scripts\select_python.ps1"') do set "PY=%%p"
if not defined PY set "PY=python"

set "PORT=8000"
if defined TONGUE_PORT set "PORT=%TONGUE_PORT%"

echo ========================================
echo   TongueAPI - http://localhost:%PORT%
echo   Live log: image intake / inference / analysis timing shown below.
echo   Press Ctrl+C to stop. Keep this window open.
echo ========================================
echo.
"%PY%" -u "%~dp0scripts\run_api.py" --host 127.0.0.1 --port %PORT% --proxy-headers --forwarded-allow-ips 127.0.0.1 --no-access-log
set "API_EXIT_CODE=%errorlevel%"
echo.
echo   Service exited with code %API_EXIT_CODE%.
echo   If not stopped manually, check the log above and logs\api_server.log.
pause
exit /b %API_EXIT_CODE%
