# Готовим модели Hugging Face (эмбеддер и реранкер): скачиваем, если их нет в кэше.
#
# Запуск (из корня проекта):
#     .venv\Scripts\python.exe tools\download_models.py
#
# Если huggingface.co недоступен или медленный, укажите зеркало:
#     set HF_ENDPOINT=https://hf-mirror.com
import os
import sys
from pathlib import Path

MODELS = ("deepvk/USER-bge-m3", "BAAI/bge-reranker-base")
CACHE = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"


def cached(name: str) -> bool:
    return (CACHE / ("models--" + name.replace("/", "--"))).exists()


def main() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if os.environ.get("HF_ENDPOINT"):
        print("HF_ENDPOINT =", os.environ["HF_ENDPOINT"])

    missing = [m for m in MODELS if not cached(m)]
    if not missing:
        print("Модели уже в кэше:", CACHE)
        return

    print("Скачиваем:", ", ".join(missing))
    from sentence_transformers import SentenceTransformer, CrossEncoder

    for name in missing:
        print("...", name)
        if "reranker" in name.lower():
            CrossEncoder(name)
        else:
            SentenceTransformer(name)
    print("Готово.")


if __name__ == "__main__":
    main()
