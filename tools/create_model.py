# Создание модели my-qwen-lora в Ollama из того, что лежит в папке upload/.
#
# Поддерживаются варианты:
#   upload/model.safetensors (+ config.json, tokenizer*)   -> импорт папки safetensors
#   upload/<подпапка>/model.safetensors                    -> то же, если скачали папкой
#   upload/*.gguf  или  upload/<подпапка>/*.gguf           -> импорт одного GGUF
#
# Запуск из корня проекта:
#     create_model.bat
# или
#     .venv\Scripts\python.exe tools\create_model.py
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPLOAD = ROOT / "upload"
NAME = "my-qwen-lora"


def find_source() -> str | None:
    # Порядок важен: сначала GGUF — это «родной» формат для Ollama, импорт
    # safetensors в свежих сборках бывает капризным (ошибки вида
    # «unsupported MLX architecture»). Папку safetensors берём, если GGUF нет.
    if not UPLOAD.exists():
        return None
    bases = (UPLOAD, *[d for d in UPLOAD.iterdir() if d.is_dir()])
    for base in bases:
        for gguf in sorted(base.glob("*.gguf")):
            return "./" + gguf.relative_to(ROOT).as_posix()
    for base in bases:
        if (base / "model.safetensors").exists():
            return "./" + base.relative_to(ROOT).as_posix()
    return None


def main() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if not UPLOAD.exists():
        raise SystemExit(f"Нет папки {UPLOAD}")

    # Режим проверки: используется в start.bat — есть ли модель в upload/.
    if "--check" in sys.argv:
        sys.exit(0 if find_source() else 1)

    source = find_source()
    if not source:
        raise SystemExit(
            "В папке upload/ ничего не найдено.\n"
            "Положите туда либо model.safetensors (+ config.json, tokenizer*), либо один .gguf."
        )
    # Modelfile кладём в корень проекта — тогда путь FROM верен при любом запуске.
    modelfile = ROOT / "Modelfile.upload"
    modelfile.write_text(
        f"FROM {source}\nPARAMETER temperature 0.1\nPARAMETER stop \"<|im_end|>\"\n",
        encoding="utf-8",
    )
    print("Найдена модель:", source)
    print("Modelfile:", modelfile.name)
    print("Создаём модель", NAME, "в Ollama (это может занять время)...")

    rc = subprocess.call(["ollama", "create", NAME, "-f", modelfile.name], cwd=str(ROOT))
    if rc != 0:
        raise SystemExit("ollama create завершился с ошибкой — см. сообщения выше")

    print("Готово. Проверьте:  ollama list")


if __name__ == "__main__":
    main()
