@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found - running setup.bat first...
    call setup.bat
    if not exist ".venv\Scripts\python.exe" (
        echo [ERROR] Setup did not finish. See messages above.
        pause
        exit /b 1
    )
)

echo === Starting assistant server ===
echo Site will open at http://localhost:8000
.venv\Scripts\python.exe -m webapp.run
pause