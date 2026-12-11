# Настройки приложения.
#
# Пути считаем от корня проекта, поэтому запускать можно откуда угодно —
# chroma_db, data и docstore всё равно найдутся.
import hmac
import os
from pathlib import Path

# Корень проекта — папка, в которой лежит webapp/
BASE_DIR = Path(__file__).resolve().parent.parent


# ChromaDB работает через нативные библиотеки (SQLite + HNSW) и НЕ открывает
# индекс, если в пути есть кириллица (или любые не-ASCII символы). Это
# проверено на практике, поэтому путь проверяем сразу и громко предупреждаем.
def non_ascii_path() -> str | None:
    # Возвращает путь, если в нём есть не-ASCII символы, иначе None.
    try:
        str(BASE_DIR).encode("ascii")
    except UnicodeEncodeError:
        return str(BASE_DIR)
    return None


NON_ASCII_PATH = non_ascii_path()


def warn_non_ascii_path() -> None:
    # Заметное предупреждение про кириллицу в пути (печатаем в лог).
    if not NON_ASCII_PATH:
        return
    line = "=" * 72
    print(line)
    print("ВНИМАНИЕ: в пути к проекту есть кириллица (не-ASCII символы):")
    print("  " + NON_ASCII_PATH)
    print("ChromaDB (SQLite + HNSW) не открывает по такому пути индекс,")
    print("поэтому база знаний не заработает.")
    print("Перенесите проект в путь из латинских букв, например:")
    print("  C:\\projects\\CardExpertAi")
    print(line)

# Все данные проекта (документы, векторная база, docstore) лежат в data_store/
STORE_DIR = BASE_DIR / "data_store"

# Векторная база (та же папка, что в index.py и chat.py)
CHROMA_DIR = STORE_DIR / "chroma_db"

# Исходные документы по 6 категориям
DATA_DIR = STORE_DIR / "data"

# docstore с родительскими чанками — нужен только Streamlit-версии (chat.py)
DOCSTORE_PATH = STORE_DIR / "docstore.json"

# Коллекция в ChromaDB (должна совпадать с index.py)
COLLECTION_NAME = "bank_cards_assistant"

# Модель эмбеддингов (должна совпадать с index.py и chat.py)
EMBEDDING_MODEL = "deepvk/USER-bge-m3"

# Модель для реранкера
RERANKER_MODEL = "BAAI/bge-reranker-base"

# Доступные LLM из Ollama: отображаемое имя -> фактический тег модели
MODELS = {
    "Qwen2.5-3B (Fine-Tuned)": "my-qwen-lora",
    "Qwen2.5-3B (Базовый)": "qwen2.5:3b",
}
DEFAULT_MODEL = "Qwen2.5-3B (Fine-Tuned)"

# Параметры генерации (влияют на скорость ответа)
# Сколько максимум токенов в ответе: меньше — быстрее.
NUM_PREDICT = 400
# Размер окна контекста: сюда должны влезть промпт и найденные куски.
NUM_CTX = 4096
# Держать модель в памяти между запросами, чтобы не ждать загрузки каждый раз.
# -1 = держать всегда, либо строка вида "30m".
KEEP_ALIVE = -1
# Пункт «Все источники» в интерфейсе (должен совпадать с текстом в UI).
ALL_SOURCES = "Все источники"

# Пароль администратора для раздела «Документы».
# Можно задать через переменную окружения ADMIN_PASSWORD, иначе останется дефолтный.
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "cardadmin")

# Максимальный размер загружаемого файла, МБ.
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "50"))


def check_admin_password(password: str) -> bool:
    # Сравниваем пароли за постоянное время. Именно в байтах: hmac.compare_digest
    # для str принимает только ASCII, иначе кириллица в пароле даёт TypeError.
    return hmac.compare_digest(
        str(password or "").encode("utf-8"),
        ADMIN_PASSWORD.encode("utf-8"),
    )

# Категории документов (совпадают с index.py) — имя папки, тег и описание для UI.
CATEGORIES = [
    {"key": "01_laws", "tag": "законы", "label": "Законы"},
    {"key": "02_cbr_regulations", "tag": "положения ЦБ", "label": "Положения ЦБ"},
    {"key": "03_payment_systems", "tag": "платёжные системы", "label": "Платёжные системы"},
    {"key": "04_clarifications", "tag": "разъяснения", "label": "Разъяснения ЦБ"},
    {"key": "05_articles", "tag": "статьи", "label": "Статьи"},
    {"key": "06_court_practise", "tag": "судебная практика", "label": "Судебная практика"},
]