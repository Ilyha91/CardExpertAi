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

REM If a GGUF model is in upload\ and my-qwen-lora is missing, create it from GGUF.
REM Ollama on Windows cannot import safetensors, so safetensors is not auto-imported.
where ollama >nul 2>nul || goto model_ready
ollama list | findstr /C:"my-qwen-lora" >nul 2>nul
if not errorlevel 1 goto model_ready
.venv\Scripts\python.exe tools\create_model.py --check-gguf >nul 2>nul
if not errorlevel 1 goto make_model
.venv\Scripts\python.exe tools\create_model.py --check >nul 2>nul
if errorlevel 1 goto model_ready
echo Note: upload\ has safetensors but no .gguf. Ollama needs GGUF - see upload\README.md
goto model_ready

:make_model
echo GGUF found in upload\ - creating my-qwen-lora in Ollama ...
.venv\Scripts\python.exe tools\create_model.py

:model_ready
echo === Starting assistant server ===
echo Site will open at http://localhost:8000
.venv\Scripts\python.exe -m webapp.run
pause