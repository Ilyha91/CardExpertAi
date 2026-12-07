import os
import json
import uuid
import time
from gigachat.exceptions import RateLimitError
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader, TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_gigachat.chat_models import GigaChat
from env import domain_credentials

# Обогащаем только эти папки (FAQ, статьи, судебная практика)
FOLDERS_TO_ENRICH = [
    "data/04_clarifications/",
    "data/05_articles/",
    "data/06_court_practise/"
]

data_base = [
    "data/01_laws/", "data/02_cbr_regulations/", "data/03_payment_systems/",
    "data/04_clarifications/", "data/05_articles/", "data/06_court_practise/"
]
data_base_tag = {
    "data/01_laws/": "законы", "data/02_cbr_regulations/": "положения ЦБ",
    "data/03_payment_systems/": "платёжные системы", "data/04_clarifications/": "разъяснения",
    "data/05_articles/": "статьи", 'data/06_court_practise/': 'судебная практика'
}

# Инициализация LLM для генерации контекста
llm = GigaChat(credentials=domain_credentials, model="GigaChat-3-Ultra", verify_ssl_certs=False)
parent_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=200)
child_splitter_laws = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50,
                                                     separators=["\n\nСтатья ", "\nСтатья ", "\n\n", "\n", " "])
child_splitter_faq = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50,
                                                    separators=["\n\nВопрос ", "\nВопрос ", "\n\n", "\n", " "])
child_splitter_standard = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
docstore = {}
all_child_chunks = []
def enrich_chunk(text, doc_name, current, total):
    # Генерация контекст для чанка через GigaCha
    prompt = f"Документ: {doc_name}. Фрагмент: {text}. Напиши 1 короткое предложение, объясняющее, к какому разделу относится этот фрагмент. Начни с 'Этот фрагмент...'"
    for attempt in range(3):
        try:
            time.sleep(0.5)  # Пауза между запросами
            context = llm.invoke(prompt).content
            return f"[Контекст: {context[:150]}] {text}"
        except RateLimitError:
            print(f"\n⚠️ [{current}/{total}] 429 Ошибка. Ждем 15 секунд...")
            time.sleep(15)
        except Exception as e:
            print(f"\n⚠️ Ошибка: {e}. Ждем 5 сек...")
            time.sleep(5)
    print(f"\n❌ [{current}/{total}] Не удалось обогатить.")
    return text
print("Начинаем обработку документов...")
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
        # Проверяем, нужно ли обогащать эту папку
        should_enrich = folder in FOLDERS_TO_ENRICH
        if should_enrich:
            print(f"\n🧠 Включено обогащение контекстом для: {folder}")
        else:
            print(f"\n⚡ Быстрая обработка (без LLM): {folder}")

        for doc in documents:
            doc_name = os.path.basename(doc.metadata.get("source", "unknown"))
            parent_chunks = parent_splitter.split_documents([doc])
            for p_chunk in parent_chunks:
                parent_id = str(uuid.uuid4())
                p_chunk.metadata["source_type"] = source_type
                p_chunk.metadata["parent_id"] = parent_id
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
                        print(f"⏳ Обогащение чанка...", end="\r")
                        c_chunk.page_content = enrich_chunk(c_chunk.page_content, doc_name, 0, 0)
                    all_child_chunks.append(c_chunk)
    except FileNotFoundError:
        print(f"⚠️ {folder} не найдена.")
# Сохраняем родителей
with open("docstore.json", "w", encoding="utf-8") as f:
    json.dump(docstore, f, ensure_ascii=False, indent=4)
print(f"\n💾 Сохранено {len(docstore)} родительских чанков в docstore.json")
# Создаем ВБД
embeddings = HuggingFaceEmbeddings(model_name="deepvk/USER-bge-m3", encode_kwargs={"normalize_embeddings": True})
vectorstore = Chroma.from_documents(
    documents=all_child_chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="bank_cards_assistant"
)
print(f"🚀 База успешно создана! Всего детских чанков: {len(all_child_chunks)}")
