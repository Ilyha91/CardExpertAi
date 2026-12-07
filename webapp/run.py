# Точка входа для запуска сервера.
#
# Запуск из корня проекта:
#     .venv\\Scripts\\python.exe -m webapp.run
#
# или просто:
#     .venv\\Scripts\\python.exe -m uvicorn webapp.app:app --host 0.0.0.0 --port 8000
import sys

import uvicorn

# На Windows консоль имеет codepage 850, из-за чего кириллица в логах
# превращается в "кракозябры". Принудительно переключаем stdout/stderr на UTF-8.
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

if __name__ == "__main__":
    uvicorn.run(
        "webapp.app:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )