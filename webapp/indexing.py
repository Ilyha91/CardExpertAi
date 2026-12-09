# Индексация одного файла (используется при загрузке через сайт).
#
# По сути то же, что делает index.py, но по одному документу за раз: берём файл
# и категорию, режем на чанки с меткой source_type и добавляем в уже готовую
# коллекцию ChromaDB (базу не пересоздаём).
#
# Сплиттеры тут отличаются от index.py — так и задумано:
#   - index.py делает «родителей» (1500 символов) и «детей» (400) и кладёт
#     родителей в docstore.json — это нужно Streamlit-версии (chat.py);
#   - здесь документ режется сразу на куски покрупнее (800–1000 символов),
#     потому что веб-версия отдаёт их модели напрямую, без docstore.
#
# Сплиттер по категории выбирается так же, как в index.py:
#   - законы               -> splitter_laws     (по статьям)
#   - разъяснения, статьи  -> splitter_faq      (по вопросам)
#   - остальные            -> splitter_standard (по абзацам)
from pathlib import Path
import hashlib

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config

# Сплиттеры
splitter_laws = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    length_function=len,
    separators=["\n\nСтатья ", "\nСтатья ", "\n\n", "\n", " "],
)

splitter_standard = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    length_function=len,
    separators=["\n\n", "\n", " ", ""],
)

splitter_faq = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=0,
    length_function=len,
    separators=["\n\nВопрос ", "\nВопрос ", "\n\n", "\n", " ", ""],
)


def _splitter_for_category(category_key: str) -> RecursiveCharacterTextSplitter:
    # Выбирает сплиттер по категории (как в index.py).
    if category_key == "01_laws":
        return splitter_laws
    if category_key in ("04_clarifications", "05_articles"):
        return splitter_faq
    return splitter_standard


def load_document(file_path: Path, category_key: str):
    # Читает один файл (PDF или TXT) и режет его на чанки с метками.
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        docs = PyPDFLoader(str(file_path)).load()
    elif suffix in (".txt", ".md"):
        try:
            docs = TextLoader(str(file_path), encoding="utf-8").load()
        except (UnicodeDecodeError, RuntimeError):
            # Файл не в UTF-8 (частая история с русскими .txt) — читаем мягко,
            # заменяя непонятные байты, вместо падения с ошибкой 500.
            text = file_path.read_text(encoding="utf-8", errors="replace")
            docs = [Document(page_content=text, metadata={"source": str(file_path)})]
    else:
        raise ValueError(f"Неподдерживаемый формат файла: {suffix}")

    tag = next(
        (c["tag"] for c in config.CATEGORIES if c["key"] == category_key),
        category_key,
    )
    splitter = _splitter_for_category(category_key)
    chunks = splitter.split_documents(docs)
    for chunk in chunks:
        chunk.metadata["source_type"] = tag
        chunk.metadata["source"] = file_path.name  # короткое имя файла
    return chunks


def file_hash(path: Path) -> str:
    # Считаем хэш файла — по нему понимаем, что документ уже в базе.
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def document_exists(vectorstore, filename: str, fhash: str) -> bool:
    # Проверяем, нет ли в базе чанков этого файла.
    # В старых базах source хранится полным путём (data\01_laws\law_1.pdf),
    # поэтому сравниваем по имени файла, а не строкой целиком.
    try:
        data = vectorstore.get(include=["metadatas"])
        metas = data.get("metadatas") or []
    except Exception:
        return False
    for m in metas:
        src = str(m.get("source", "")).replace("\\", "/")
        if src.rsplit("/", 1)[-1] != filename:
            continue
        stored = m.get("file_hash")
        # У старых чанков хэша нет — тогда считаем файл уже проиндексированным,
        # чтобы не наплодить дубликатов.
        if not stored or stored == fhash:
            return True
    return False


def add_document(vectorstore, file_path: Path, category_key: str) -> int:
    # Добавляет файл в базу. Возвращает, сколько чанков добавилось (0 — если он уже был).
    fhash = file_hash(file_path)
    if document_exists(vectorstore, file_path.name, fhash):
        return 0  # уже проиндексирован — ничего не добавляем

    chunks = load_document(file_path, category_key)
    if not chunks:
        return 0

    for chunk in chunks:
        chunk.metadata["file_hash"] = fhash
        chunk.metadata.setdefault("page", 0)

    # Пишем прямо в существующую коллекцию. Если ids не задавать,
    # Chroma выдаст их сама.
    vectorstore.add_documents(chunks)
    return len(chunks)