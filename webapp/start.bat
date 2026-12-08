@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."

set NEED_SETUP=
if not exist ".venv\Scripts\python.exe" set NEED_SETUP=1
if not exist ".venv\.setup_complete" set NEED_SETUP=1

if defined NEED_SETUP (
    echo Setup is required - running setup.bat ...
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