import os
import json
import uuid
import time
import hashlib
from pathlib import Path

# Если модели Hugging Face уже в кэше — работаем offline: иначе библиотека
# ходит на huggingface.co проверять ревизию и может «зависнуть» без доступа.
_hub = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
if all((_hub / m).exists() for m in ("models--deepvk--USER-bge-m3", "models--BAAI--bge-reranker-base")):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from gigachat.exceptions import RateLimitError
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_gigachat.chat_models import GigaChat

try:
    from env import domain_credentials
except ImportError:  # env.py может отсутствовать — тогда доступен только Qwen
    domain_credentials = ""

# ChromaDB не открывает индекс, если в пути есть кириллица — сообщаем об этом сразу.
try:
    from webapp.config import warn_non_ascii_path
except ImportError:  # запуск не из корня проекта
    def warn_non_ascii_path():
        return

warn_non_ascii_path()

# Обогащаем только эти папки (FAQ, статьи, судебная практика)
FOLDERS_TO_ENRICH = [
    "data_store/data/04_clarifications/",
    "data_store/data/05_articles/",
    "data_store/data/06_court_practise/"
]

data_base = [
    "data_store/data/01_laws/", "data_store/data/02_cbr_regulations/",
    "data_store/data/03_payment_systems/",
    "data_store/data/04_clarifications/", "data_store/data/05_articles/",
    "data_store/data/06_court_practise/"
]
data_base_tag = {
    "data_store/data/01_laws/": "законы",
    "data_store/data/02_cbr_regulations/": "положения ЦБ",
    "data_store/data/03_payment_systems/": "платёжные системы",
    "data_store/data/04_clarifications/": "разъяснения",
    "data_store/data/05_articles/": "статьи",
    'data_store/data/06_court_practise/': 'судебная практика'
}

# Клиент GigaChat создаём только когда он реально понадобится — чтобы модуль
# можно было импортировать и без ключа (например, из веб-версии).
_llm = None


def get_llm():
    global _llm
    if _llm is None:
        _llm = GigaChat(credentials=domain_credentials, model="GigaChat-3-Ultra", verify_ssl_certs=False)
    return _llm


def make_id(text: str) -> str:
    # ID чанка считаем из его текста: при повторной сборке чанк обновится, а не задвоится.
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def make_ids(chunks) -> list:
    # ID из текста чанка, но без повторов: одинаковый текст в разных местах
    # дал бы одинаковые ID, и Chroma упала бы на дубликате.
    seen = {}
    ids = []
    for c in chunks:
        base = make_id(c.page_content)
        n = seen.get(base, 0)
        seen[base] = n + 1
        ids.append(base if n == 0 else f"{base}-{n}")
    return ids


parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
child_splitter_laws = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50,
                                                     separators=["\n\nСтатья ", "\nСтатья ", "\n\n", "\n", " "])
child_splitter_faq = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50,
                                                    separators=["\n\nВопрос ", "\nВопрос ", "\n\n", "\n", " "])
child_splitter_standard = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
docstore = {}
all_child_chunks = []
def enrich_chunk(text, doc_name, current, total):
    # Генерация контекста для чанка через GigaChat
    prompt = f"Документ: {doc_name}. Фрагмент: {text}. Напиши 1 короткое предложение, объясняющее, к какому разделу относится этот фрагмент. Начни с 'Этот фрагмент...'"
    for attempt in range(3):
        try:
            time.sleep(0.5)  # Пауза между запросами
            context = get_llm().invoke(prompt).content
            return f"[Контекст: {context[:150]}] {text}"
        except RateLimitError:
            print(f"\n⚠️ [{current}] 429 Ошибка. Ждем 15 секунд...")
            time.sleep(15)
        except Exception as e:
            print(f"\n⚠️ [{current}] Ошибка: {e}. Ждем 5 сек...")
            time.sleep(5)
    print(f"\n❌ [{current}] Не удалось обогатить.")
    return text
print("Начинаем обработку документов...")
enrich_counter = 0
for folder in data_base:
    try:
        loader = DirectoryLoader(folder, glob="**/*.pdf", loader_cls=PyPDFLoader)
        documents = loader.load()
        try:
            txt_loader = DirectoryLoader(folder, glob="**/*.txt", loader_cls=TextLoader,
                                         loader_kwargs={'encoding': 'utf-8'})
            documents.extend(txt_loader.load())
        except:
            pass
        source_type = data_base_tag.get(folder, "")
        file_hash = ""
        # Проверяем, нужно ли обогащать эту папку
        should_enrich = folder in FOLDERS_TO_ENRICH
        if should_enrich:
            print(f"\n🧠 Включено обогащение контекстом для: {folder}")
        else:
            print(f"\n⚡ Быстрая обработка (без LLM): {folder}")

        for doc in documents:
            doc_name = os.path.basename(doc.metadata.get("source", "unknown"))
            # Оставляем короткое имя файла и считаем хэш — по ним веб-версия
            # понимает, что документ уже проиндексирован, и не добавит его второй раз.
            doc.metadata["source"] = doc_name
            src = doc.metadata.get("source_path") or os.path.join(folder, doc_name)
            if os.path.exists(src):
                with open(src, "rb") as fh:
                    file_hash = hashlib.sha256(fh.read()).hexdigest()
            else:
                file_hash = ""
            parent_chunks = parent_splitter.split_documents([doc])
            for p_chunk in parent_chunks:
                parent_id = str(uuid.uuid4())
                p_chunk.metadata["source_type"] = source_type
                p_chunk.metadata["parent_id"] = parent_id
                p_chunk.metadata["file_hash"] = file_hash
                docstore[parent_id] = p_chunk.page_content
                if "01_laws" in folder:
                    current_splitter = child_splitter_laws
                elif "04_clarifications" in folder or "05_articles" in folder:
                    current_splitter = child_splitter_faq
                else:
                    current_splitter = child_splitter_standard
                child_chunks = current_splitter.split_documents([p_chunk])
                for c_chunk in child_chunks:
                    c_chunk.metadata["parent_id"] = parent_id
                    c_chunk.metadata["source_type"] = source_type
                    # Обогащаем ТОЛЬКО если папка в списке FOLDERS_TO_ENRICH
                    if should_enrich:
                        enrich_counter += 1
                        print(f"⏳ Обогащение чанка #{enrich_counter}...", end="\r")
                        c_chunk.page_content = enrich_chunk(c_chunk.page_content, doc_name, enrich_counter, 0)
                    all_child_chunks.append(c_chunk)
    except FileNotFoundError:
        print(f"⚠️ {folder} не найдена.")
# Сохраняем родителей
with open("data_store/docstore.json", "w", encoding="utf-8") as f:
    json.dump(docstore, f, ensure_ascii=False, indent=4)
print(f"\n💾 Сохранено {len(docstore)} родительских чанков в data_store/docstore.json")
# Создаем ВБД
embeddings = HuggingFaceEmbeddings(model_name="deepvk/USER-bge-m3", encode_kwargs={"normalize_embeddings": True})
ids = make_ids(all_child_chunks)
vectorstore = Chroma.from_documents(
    documents=all_child_chunks,
    embedding=embeddings,
    persist_directory="./data_store/chroma_db",
    collection_name="bank_cards_assistant",
    # ID берём из текста чанка: при повторном запуске чанки перезапишутся,
    # а не продублируются.
    ids=ids,
)
print(f"🚀 База успешно создана! Всего детских чанков: {len(all_child_chunks)}")

# Чистая пересборка: убираем чанки, которых больше нет в свежем наборе
# (например, после правки или удаления документа).
try:
    existing = set(vectorstore.get().get("ids") or [])
    stale = list(existing - set(ids))
    if stale:
        vectorstore.delete(ids=stale)
        print(f"🧹 Удалено устаревших чанков: {len(stale)}")
except Exception as e:  # noqa: BLE001
    print(f"⚠️ Не удалось очистить устаревшие чанки: {e}")