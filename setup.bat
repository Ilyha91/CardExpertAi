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

echo === 3. Installing dependencies ===
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt

echo === 4. Downloading Hugging Face models (embeddings + reranker) ===
.venv\Scripts\python.exe tools\download_models.py

echo === 5. Building models in Ollama ===
ollama pull qwen2.5:3b
pushd "QLora\my_lora_3b_gguf"
ollama create my-qwen-lora -f Modelfile
popd

echo === 6. Secrets ===
if not exist env.py copy env.example.py env.py

echo.
echo Setup complete.
echo   Streamlit: .venv\Scripts\python.exe -m streamlit run chat.py
echo   Web API  : webapp\start.bat   http://localhost:8000
pause
