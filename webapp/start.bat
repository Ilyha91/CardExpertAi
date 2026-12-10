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

REM If my-qwen-lora is missing and a model is in upload\, prepare it in Ollama.
REM GGUF is imported directly; safetensors is converted to GGUF first (slow).
where ollama >nul 2>nul || goto model_ready
ollama list | findstr /C:"my-qwen-lora" >nul 2>nul
if not errorlevel 1 goto model_ready
.venv\Scripts\python.exe tools\create_model.py --check >nul 2>nul
if errorlevel 1 goto model_ready
echo Model found in upload\ - preparing my-qwen-lora (this can take a few minutes) ...
.venv\Scripts\python.exe tools\create_model.py

:model_ready
echo === Starting assistant server ===
echo Site will open at http://localhost:8000
.venv\Scripts\python.exe -m webapp.run
pause