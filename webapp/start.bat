@echo off
REM Локальный запуск веб-версии (без публичного доступа).
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0.."

if not exist ".venv\Scripts\python.exe" (
    echo [Ошибка] Не найдено виртуальное окружение .venv
    echo.
    echo Создайте его один раз из корня проекта:
    echo     python -m venv .venv
    echo     .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo === Starting assistant server ===
echo Site will open at http://localhost:8000
.venv\Scripts\python.exe -m webapp.run
pause
