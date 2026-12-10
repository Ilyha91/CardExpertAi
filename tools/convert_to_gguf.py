# Конвертация модели из safetensors (то, что скачивается с Hugging Face) в GGUF.
#
# Зачем это нужно: Ollama надёжно принимает только GGUF. Импорт папки safetensors
# в части сборок падает с "unsupported MLX architecture" - особенно на Windows.
#
# Что делает скрипт:
#   1) находит папку с model.safetensors (в upload/ или по --dir)
#   2) доустанавливает пакет gguf, если его нет
#   3) скачивает llama.cpp (нужен его конвертер convert_hf_to_gguf.py)
#   4) конвертирует модель в upload/model.gguf (по умолчанию F16)
#
# После этого запустите create_model.bat - модель соберётся уже из GGUF.
#
# Нужен интернет (GitHub и PyPI), ~15 ГБ свободного места и несколько минут
# времени. Конвертация идёт в один поток и грузит процессор.
#
# Запуск из корня проекта:
#     .venv\Scripts\python.exe tools\convert_to_gguf.py
#     .venv\Scripts\python.exe tools\convert_to_gguf.py --dir upload\CardExpert --outtype q8_0
import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPLOAD = ROOT / "upload"
CACHE = ROOT / ".cache"
LLAMA = CACHE / "llama.cpp"
ZIP_URL = "https://codeload.github.com/ggerganov/llama.cpp/zip/refs/heads/master"


def find_safetensors_dir(start):
    # Папка с model.safetensors: либо сама start, либо один уровень вложенности
    # (модель часто скачивается целой папкой).
    if not start.exists():
        return None
    for base in [start, *[d for d in start.iterdir() if d.is_dir()]]:
        if (base / "model.safetensors").exists():
            return base
    return None


def ensure_llama():
    # Конвертер лежит в репозитории llama.cpp, поэтому забираем его архивом.
    if (LLAMA / "convert_hf_to_gguf.py").exists():
        print("llama.cpp уже скачан:", LLAMA)
        return LLAMA
    CACHE.mkdir(parents=True, exist_ok=True)
    zip_path = CACHE / "llama.cpp.zip"
    print("Скачиваем llama.cpp (нужен его конвертер)...")
    urllib.request.urlretrieve(ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(CACHE)
    unpacked = CACHE / "llama.cpp-master"
    if unpacked.exists():
        if LLAMA.exists():
            shutil.rmtree(LLAMA, ignore_errors=True)
        unpacked.rename(LLAMA)
    zip_path.unlink()
    if not (LLAMA / "convert_hf_to_gguf.py").exists():
        raise SystemExit("Не удалось получить llama.cpp - проверьте интернет.")
    return LLAMA


def ensure_gguf_package():
    # В репозитории llama.cpp есть свой gguf-py, но подстрахуемся: если пакета
    # gguf нет вообще, поставим его - конвертер импортирует gguf.
    try:
        import gguf  # noqa: F401
        return
    except ImportError:
        print("Ставим пакет gguf...")
        rc = subprocess.call([sys.executable, "-m", "pip", "install", "gguf"])
        if rc != 0:
            raise SystemExit("Не удалось поставить gguf - проверьте интернет.")


def convert(src, out, outtype: str = "f16"):
    # Конвертирует папку с model.safetensors в GGUF и возвращает путь к файлу.
    # Вынесено отдельно, чтобы этим могли пользоваться и create_model.py.
    llama = ensure_llama()
    ensure_gguf_package()
    cmd = [
        sys.executable,
        str(llama / "convert_hf_to_gguf.py"),
        str(src),
        "--outfile", str(out),
        "--outtype", outtype,
    ]
    print("Конвертируем:")
    print("  из :", src)
    print("  в  :", out, "(" + outtype + ")")
    rc = subprocess.call(cmd, cwd=str(llama))
    if rc != 0:
        raise RuntimeError("Конвертация не удалась - см. сообщения выше.")
    return out


def main():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="safetensors -> GGUF")
    parser.add_argument("--dir", default=None, help="папка с model.safetensors (по умолчанию ищем в upload/)")
    parser.add_argument("--outfile", default=None, help="куда сохранить .gguf (по умолчанию upload/model.gguf)")
    parser.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0"],
                        help="точность вывода (f16 по умолчанию)")
    args = parser.parse_args()

    src = Path(args.dir) if args.dir else find_safetensors_dir(UPLOAD)
    if not src or not (src / "model.safetensors").exists():
        raise SystemExit(
            "Не нашёл model.safetensors. Положите модель в upload\\ (или укажите --dir)."
        )
    out = Path(args.outfile) if args.outfile else (UPLOAD / "model.gguf")

    try:
        convert(src, out, args.outtype)
    except RuntimeError as e:
        raise SystemExit(str(e))

    print()
    print("Готово:", out)
    print("Теперь запустите create_model.bat - модель соберётся из GGUF.")


if __name__ == "__main__":
    main()
