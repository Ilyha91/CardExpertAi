# Проверка окружения проекта: что установлено и что доступно.
# Показывает по шагам: Python, зависимости, модели Hugging Face, базу знаний
# (Chroma), Ollama и файлы с данными.
#
# Запуск из корня проекта:
#     .venv\Scripts\python.exe tools\check_env.py
import os
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "data_store"
MODULES = ("torch", "transformers", "sentence_transformers", "langchain",
           "langchain_ollama", "chromadb", "fastapi", "streamlit")
HF_MODELS = ("models--deepvk--USER-bge-m3", "models--BAAI--bge-reranker-base")


def mark(flag: bool) -> str:
    return "[OK]  " if flag else "[FAIL]"


def main() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print("=== Python ===")
    print("[OK]  ", sys.version.split()[0], "->", sys.executable)
    print("       корень проекта:", ROOT)

    print("\n=== Зависимости ===")
    for name in MODULES:
        try:
            __import__(name)
            print("[OK]  ", name)
        except Exception as e:  # noqa: BLE001
            print("[FAIL]", name, "->", e)

    print("\n=== Модели Hugging Face ===")
    hub = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
    print("       кэш:", hub)
    for name in HF_MODELS:
        print(mark((hub / name).exists()), name)

    print("\n=== База знаний (Chroma) ===")
    db = STORE / "chroma_db"
    print(mark(db.exists()), db)
    if db.exists():
        try:
            import chromadb

            col = chromadb.PersistentClient(path=str(db)).get_collection("bank_cards_assistant")
            print("[OK]   чанков в коллекции:", col.count())
        except Exception as e:  # noqa: BLE001
            print("[FAIL] не открывается:", e)
    else:
        print("       соберите базу:  .venv\\Scripts\\python.exe index.py")

    print("\n=== Ollama ===")
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=1.5):
            print("[OK]   Ollama отвечает на 127.0.0.1:11434")
    except OSError as e:
        print("[FAIL] Ollama недоступна ->", e, "(запустите: ollama serve)")

    print("\n=== Файлы данных ===")
    print(mark((ROOT / "env.py").exists()), "env.py (секреты)")
    print(mark((STORE / "docstore.json").exists()), "data_store/docstore.json")
    print(mark((STORE / "data").exists()), "data_store/data (документы)")


if __name__ == "__main__":
    main()
