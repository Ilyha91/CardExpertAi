# Создание модели my-qwen-lora в Ollama из того, что лежит в папке upload/.
#
# Что поддерживается:
#   upload/*.gguf  или upload/<подпапка>/*.gguf  -> импорт GGUF (рекомендуется)
#   upload/model.safetensors (+ config.json, tokenizer*) -> импорт папки safetensors
#
# Режимы:
#   (без флагов)   создать my-qwen-lora
#   --check        тихо: есть ли модель в upload/ (0 - есть, 1 - нет)
#   --check-gguf   тихо: есть ли в upload/ именно .gguf
#
# Почему GGUF: Ollama надёжно принимает только GGUF. Импорт папки safetensors
# в части сборок падает с "unsupported MLX architecture" (на Windows это тупик).
# Если у вас только safetensors - конвертируйте: tools/convert_to_gguf.py.
#
# Запуск из корня проекта:
#     create_model.bat
# или
#     .venv\Scripts\python.exe tools\create_model.py
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPLOAD = ROOT / "upload"
TMP_UPLOADS = ROOT / "uploads"
NAME = "my-qwen-lora"


def _bases(folder):
    # Смотрим саму папку и один уровень вложенности: модель часто скачивается
    # целой папкой (например upload/CardExpert/model.safetensors).
    if not folder.exists():
        return []
    return [folder, *[d for d in folder.iterdir() if d.is_dir()]]


def find_gguf(folder=UPLOAD):
    for base in _bases(folder):
        for gguf in sorted(base.glob("*.gguf")):
            return "./" + gguf.relative_to(ROOT).as_posix()
    return None


def find_safetensors(folder=UPLOAD):
    for base in _bases(folder):
        if (base / "model.safetensors").exists():
            return "./" + base.relative_to(ROOT).as_posix()
    return None


def find_source(folder=UPLOAD):
    # GGUF в приоритете: это родной формат для Ollama.
    return find_gguf(folder) or find_safetensors(folder)


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    # Тихие режимы для start.bat: проверить, есть ли модель в upload/.
    if "--check-gguf" in sys.argv:
        sys.exit(0 if find_gguf() else 1)
    if "--check" in sys.argv:
        sys.exit(0 if find_source() else 1)

    if shutil.which("ollama") is None:
        raise SystemExit("Ollama не найдена в PATH. Установите её с https://ollama.com")

    source = find_source()
    if not source:
        print("В папке upload/ модели нет.")
        if find_source(TMP_UPLOADS):
            print()
            print("Но модель нашлась в uploads\\ - это временная папка веб-приложения,")
            print("модель туда класть не нужно. Перенесите её в upload\\ и запустите снова:")
            print("    move uploads\\<папка с моделью> upload\\")
        else:
            print("Положите туда один .gguf либо model.safetensors (+ config.json, tokenizer*).")
        raise SystemExit(1)

    if not source.lower().endswith(".gguf"):
        # Ollama импортировать safetensors не умеет (на Windows падает с
        # "unsupported MLX architecture"), поэтому сначала делаем GGUF.
        src_dir = (ROOT / source.lstrip("./")).resolve()
        out_gguf = UPLOAD / "model.gguf"
        print("В upload\\ только safetensors, а Ollama принимает только GGUF.")
        print("Конвертируем: скачается конвертер llama.cpp, это займёт несколько минут.")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        try:
            import convert_to_gguf
            convert_to_gguf.convert(src_dir, out_gguf)
        except Exception as e:  # noqa: BLE001
            print()
            print("Не удалось сделать GGUF:", e)
            print("Положите в upload\\ готовый .gguf и запустите снова.")
            raise SystemExit(1)
        source = "./" + out_gguf.relative_to(ROOT).as_posix()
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
        print()
        print("ollama create завершился с ошибкой - см. сообщения выше.")
        print("Проверьте, что Ollama запущена (ollama list) и в upload\\ лежит целый .gguf.")
        raise SystemExit(1)

    print("Готово. Проверьте:  ollama list")


if __name__ == "__main__":
    main()