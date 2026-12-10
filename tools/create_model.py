# Создание модели my-qwen-lora в Ollama из того, что лежит в папке upload/.
#
# Что поддерживается:
#   upload/*.gguf  или upload/<подпапка>/*.gguf  -> импорт GGUF (рекомендуется)
#   upload/model.safetensors (+ config.json, tokenizer*) -> импорт папки safetensors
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


def find_source():
    # Сначала GGUF: это родной формат для Ollama. Импорт safetensors в свежих
    # сборках бывает капризным (ошибки вида unsupported MLX architecture).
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


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if not UPLOAD.exists():
        raise SystemExit("Нет папки " + str(UPLOAD))

    # Режим проверки: используется в start.bat - есть ли модель в upload/.
    if "--check" in sys.argv:
        sys.exit(0 if find_source() else 1)

    source = find_source()
    if not source:
        raise SystemExit(
            "В папке upload/ ничего не найдено.\n"
            "Положите туда один .gguf либо model.safetensors (+ config.json, tokenizer*)."
        )

    if not source.lower().endswith(".gguf"):
        print("! ВНИМАНИЕ: выбран импорт safetensors.")
        print("  В части сборок Ollama он падает с unsupported MLX architecture.")
        print("  Надёжный путь - положить в upload файл .gguf и запустить снова.")
        print()

    # Modelfile кладём в корень проекта: тогда путь FROM верен при любом запуске.
    modelfile = ROOT / "Modelfile.upload"
    modelfile.write_text(
        'FROM {s}\nPARAMETER temperature 0.1\nPARAMETER stop "<{p}im_end{p}>"\n'.format(s=source, p="|"),
        encoding="utf-8",
    )
    print("Найдена модель:", source)
    print("Modelfile:", modelfile.name)
    print("Создаём модель", NAME, "в Ollama (это может занять время)...")

    rc = subprocess.call(["ollama", "create", NAME, "-f", modelfile.name], cwd=str(ROOT))
    if rc != 0:
        raise SystemExit(
            "ollama create завершился с ошибкой - см. сообщения выше.\n"
            "Если ошибка про unsupported MLX architecture - дело в импорте safetensors:\n"
            "положите в upload файл .gguf и запустите снова."
        )

    print("Готово. Проверьте:  ollama list")


if __name__ == "__main__":
    main()