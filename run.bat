@echo off
chcp 65001 >nul
cd /d "%~dp0"
title LeashAI Server (Port 8005)

echo [LeashAI] Checking port 8005...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /R ":8005[ \t]"') do (
    if not "%%a"=="0" (
        echo [LeashAI] Stopping old process on port 8005 ^(PID: %%a^)...
        taskkill /F /PID %%a >nul 2>&1
    )
)

set "PYTHON_EXE=python"
if exist "%~dp0.venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
) else if exist "%~dp0venv\Scripts\python.exe" (
    set "PYTHON_EXE=%~dp0venv\Scripts\python.exe"
)

echo [LeashAI] Using Python: %PYTHON_EXE%
echo [LeashAI] Starting backend at http://127.0.0.1:8005 ...
"%PYTHON_EXE%" -m uvicorn main:app --host 127.0.0.1 --port 8005 --reload

echo.
echo [LeashAI] Server stopped.
pause
