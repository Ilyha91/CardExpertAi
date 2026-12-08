@echo off
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

echo === 1. Checking Python and Ollama ===
where python >nul 2>nul || (echo [ERROR] Python not found in PATH. Install Python 3.11+ & pause & exit /b 1)
where ollama >nul 2>nul || (echo [ERROR] Ollama not found in PATH. Install it from https://ollama.com & pause & exit /b 1)

echo === 2. Creating virtual environment ===
if not exist ".venv\Scripts\python.exe" python -m venv .venv

echo === 3. Installing requirements.txt ===
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] pip install failed - check the internet connection and run this file again.
    pause
    exit /b 1
)

echo === 4. Downloading Hugging Face models (embeddings + reranker) ===
.venv\Scripts\python.exe tools\download_models.py

echo === 5. Ollama models ===
ollama list | findstr /C:"qwen2.5:3b" >nul 2>nul
if errorlevel 1 goto pull_base
echo qwen2.5:3b is already installed - skipping pull.
goto base_done

:pull_base
echo Pulling qwen2.5:3b ... this needs access to registry.ollama.ai
ollama pull qwen2.5:3b
if errorlevel 1 (
    echo.
    echo [WARN] Could not pull qwen2.5:3b - registry.ollama.ai seems unreachable.
    echo        If this model is already installed, ignore this message.
    echo        Otherwise get it another way ^(proxy/VPN, or import a local .gguf file^).
    pause
)

:base_done
echo.
echo Fine-tuned model my-qwen-lora - how to get it?
echo   [1] Skip - use the base qwen2.5:3b, switchable in the UI
echo   [2] Build locally from the LoRA adapter - downloads ~6 GB, slow
echo   [3] The model is already in the upload\ folder
choice /c 123 /n /m "Your choice [1/2/3]: "

if errorlevel 3 goto model_upload
if errorlevel 2 goto model_build
goto model_skip

:model_build
echo Building the fine-tuned model...
.venv\Scripts\python.exe tools\build_model.py
if exist "QLora\qwen_3b_merged\model.safetensors" goto model_qlora
echo [ERROR] Build failed - see messages above. Skipping the fine-tuned model.
goto setup_done

:model_qlora
pushd QLora
echo Creating my-qwen-lora in Ollama...
ollama create my-qwen-lora -f Modelfile
if errorlevel 1 (
    echo Retrying with Modelfile-gguf ...
    ollama create my-qwen-lora -f Modelfile-gguf
)
popd
goto setup_done

:model_upload
echo Creating my-qwen-lora from the model in the upload\ folder ...
.venv\Scripts\python.exe tools\create_model.py
goto setup_done

:model_skip
echo Skipping the fine-tuned model. Choose "Qwen2.5-3B (Base)" in the UI.

:setup_done
echo === 6. Secrets ===
if not exist env.py copy env.example.py env.py

echo === 7. Environment check ===
.venv\Scripts\python.exe tools\check_env.py

echo ok > ".venv\.setup_complete"

echo.
echo Setup complete.
echo   Streamlit: .venv\Scripts\python.exe -m streamlit run chat.py
echo   Web API  : webapp\start.bat   http://localhost:8000
pause