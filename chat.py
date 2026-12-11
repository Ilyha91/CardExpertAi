import os
import base64
from pathlib import Path

# Если модели Hugging Face уже в кэше — работаем offline: иначе библиотека
# ходит на huggingface.co проверять ревизию и может «зависнуть» без доступа.
_hub = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
if all((_hub / m).exists() for m in ("models--deepvk--USER-bge-m3", "models--BAAI--bge-reranker-base")):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import streamlit as st
import json
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_gigachat.chat_models import GigaChat

try:
    from env import domain_credentials
except ImportError:  # env.py может отсутствовать — тогда доступен только Qwen
    domain_credentials = ""
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_core.retrievers import BaseRetriever
import re

# Простая токенизация для BM25: режем текст на слова и приводим к нижнему
# регистру. Морфологию это не решает, но ищет заметно лучше, чем обычный split().
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize_ru(text: str):
    return _TOKEN_RE.findall(text.lower())


# Обёртка с фильтром по источнику. В нашей версии langchain-community
# BM25Retriever не умеет фильтровать, поэтому отсеиваем результаты сами.
class FilteredRetriever(BaseRetriever):
    base: BaseRetriever
    source_type: str

    def _get_relevant_documents(self, query, *, run_manager):
        docs = self.base.invoke(query)
        return [
            d for d in docs
            if (d.metadata or {}).get("source_type") == self.source_type
        ]


# Какие модели реально стоят в Ollama — нужно для авто-подмены дообученной.
def _ollama_models() -> set:
    import json as _json
    import time as _time
    import urllib.request

    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    # Несколько попыток: холодный старт Ollama отвечает не сразу, а пустой
    # список ломает выбор модели.
    for attempt in range(3):
        try:
            with urllib.request.urlopen(host + "/api/tags", timeout=5) as resp:
                data = _json.load(resp)
            return {m.get("name", "") for m in data.get("models", [])}
        except Exception:
            if attempt < 2:
                _time.sleep(1.5)
    return set()


def _installed(tags: set, tag: str) -> bool:
    return any(n == tag or n.startswith(tag + ":") for n in tags)


_OLLAMA_TAGS = _ollama_models()


def qwen_tag(model_name: str) -> str:
    # Тег Ollama для выбранной модели Qwen. Если дообученной нет в Ollama,
    # молча берём базовую, чтобы приложение не падало.
    want = "my-qwen-lora" if "Fine" in model_name else "qwen2.5:3b"
    if not _OLLAMA_TAGS or _installed(_OLLAMA_TAGS, want):
        return want
    return "qwen2.5:3b"


# Ретривер для подтягивания родительских чанков
class ParentDocRetriever(BaseRetriever):
    base_retriever: BaseRetriever
    docstore: dict
    def _get_relevant_documents(self, query, *, run_manager):
        child_docs = self.base_retriever.invoke(query)
        parent_ids = set()
        parent_docs = []
        for doc in child_docs:
            p_id = doc.metadata.get("parent_id")
            if p_id and p_id not in parent_ids:
                parent_ids.add(p_id)
                if p_id in self.docstore:
                    parent_docs.append(Document(
                        page_content=self.docstore[p_id],
                        metadata=doc.metadata
                    ))
        return parent_docs


# Настройка страницы
st.set_page_config(page_title="AI Ассистент", page_icon="💳", layout="wide", initial_sidebar_state="expanded")

# ChromaDB не открывает индекс, если в пути есть кириллица — предупреждаем сразу.
try:
    from webapp.config import NON_ASCII_PATH as _non_ascii_path
except ImportError:  # запуск не из корня проекта
    _non_ascii_path = None
if _non_ascii_path:
    st.error(
        "В пути к проекту есть кириллица: " + _non_ascii_path
        + ". ChromaDB не откроет базу знаний — перенесите проект в путь из "
        "латинских букв, например C:\\projects\\CardExpertAi."
    )

# Установка фона
def set_background(image_file):
    if os.path.exists(image_file):
        with open(image_file, "rb") as f:
            img_data = f.read()
        b64_encoded = base64.b64encode(img_data).decode()
        # Автоматически определяем формат (gif, png или jpeg)
        ext = image_file.split('.')[-1].lower()
        mime_type = "image/gif" if ext == "gif" else f"image/{ext}"
        page_bg_img = f"""
        <style>
        /* Фон */
        [data-testid="stAppViewContainer"] {{
            background-image: url("data:{mime_type};base64,{b64_encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
        }}
        /* Скрываем шапку */
        header, [data-testid="stHeader"] {{
            display: none !important;
            visibility: hidden !important;
        }}
        /* Сайдбар */
        [data-testid="stSidebar"] {{
            background-color: rgba(255, 255, 255, 0.6) !important;
            backdrop-filter: blur(10px);
        }}
        /* Нижняя панель */
        [data-testid="stBottom"], 
        [data-testid="stBottomBlockContainer"],
        [data-testid="stBottom"] > div,
        [data-testid="stBottomBlockContainer"] > div,
        .stChatFloatingInputContainer,
        .stChatFloatingInputContainer > div {{
            background-color: transparent !important;
            background: transparent !important;
            box-shadow: none !important;
        }}
        /* Поле ввода */
        [data-testid="stChatInput"],
        .stChatInput,
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] > div > div {{
            background-color: rgba(255, 255, 255, 0.8) !important;
            border-radius: 20px !important;
            border: 1px solid rgba(255, 255, 255, 0.9) !important;
            backdrop-filter: blur(10px) !important;
            box-shadow: 0 4px 10px rgba(0,0,0,0.1) !important;
        }}
        [data-testid="stChatInput"] textarea,
        .stChatInput textarea {{
            background-color: transparent !important;
            color: #333 !important;
        }}
        </style>
        """
        st.markdown(page_bg_img, unsafe_allow_html=True)
    else:
        st.error(f"Файл {image_file} не найден!")
# Устанавливаем gif на фон
set_background("background.gif")
st.markdown("""<style>#MainMenu {visibility: hidden;}</style>""", unsafe_allow_html=True)

# Дополнительные стили: лендинг-хедер, полоса платёжных систем, «стеклянные» панели.
st.markdown("""
<style>
/* Контент на прозрачном фоне */
.block-container { padding-top: 1.1rem !important; max-width: 1150px; }
[data-testid="stAppViewContainer"] > section.main,
.main, .block-container, [data-testid="stApp"] { background: transparent !important; }

/* Верхняя навигация */
.hero-bar {
    display: flex; align-items: center; justify-content: space-between;
    gap: 20px; flex-wrap: wrap;
    background: linear-gradient(90deg, rgba(214,246,236,0.9), rgba(255,255,255,0.82));
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255,255,255,0.7);
    border-radius: 18px; padding: 10px 20px;
    box-shadow: 0 4px 18px rgba(11,31,58,0.08);
}
.hero-brand { display: flex; align-items: center; gap: 12px; font-weight: 700; font-size: 17px; color: #16233a; }
.hero-logo {
    width: 40px; height: 40px; border-radius: 12px;
    background: linear-gradient(135deg, #eafbf4, #d5f5ea);
    display: flex; align-items: center; justify-content: center; font-size: 20px;
}
.hero-nav { display: flex; gap: 18px; color: #35435c; font-size: 14px; font-weight: 500; }
.hero-user { display: flex; align-items: center; gap: 8px; font-size: 14px; font-weight: 600; color: #16233a; }

/* Полоса платёжных систем */
.brands-strip {
    display: flex; justify-content: center; align-items: center; gap: 30px; flex-wrap: wrap;
    background: rgba(255,255,255,0.86); backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.7); border-radius: 44px;
    padding: 14px 36px; margin: 18px auto; width: max-content; max-width: 95%;
    box-shadow: 0 4px 18px rgba(11,31,58,0.08);
}
.b-visa { color: #1a1f71; font-weight: 800; font-style: italic; font-size: 24px; }
.b-mc i { width: 24px; height: 24px; border-radius: 50%; display: inline-block; }
.b-mc i:first-child { background: #eb001b; }
.b-mc i:last-child { background: #f79e1b; margin-left: -10px; }
.b-apple { font-size: 24px; font-weight: 600; color: #111; }
.b-gpay { font-size: 24px; font-weight: 600; color: #5f6368; }
.b-gpay b { color: #4285f4; }
.b-mir { color: #0f9d58; font-weight: 800; font-size: 24px; }
.b-union { color: #0b3f8f; font-weight: 800; font-style: italic; font-size: 18px; }

/* Заголовок ассистента */
.ai-head { display: flex; align-items: center; gap: 12px; margin: 22px 0 8px; }
.ai-dot {
    width: 12px; height: 12px; border-radius: 50%; background: #12c48b;
    box-shadow: 0 0 0 0 rgba(18,196,139,0.5); animation: aiPulse 2s infinite;
}
@keyframes aiPulse {
    0% { box-shadow: 0 0 0 0 rgba(18,196,139,0.5); }
    70% { box-shadow: 0 0 0 10px rgba(18,196,139,0); }
    100% { box-shadow: 0 0 0 0 rgba(18,196,139,0); }
}
.ai-title { font-size: 22px; font-weight: 700; color: #16233a; line-height: 1.1; }
.ai-sub { font-size: 13px; color: #5f6b80; }

/* Сайдбар (стекло) */
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.74) !important;
    backdrop-filter: blur(16px);
    border-right: 1px solid rgba(255,255,255,0.6);
}

/* Сообщения чата */
[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.9) !important;
    backdrop-filter: blur(10px);
    border: 1px solid rgba(255,255,255,0.8);
    border-radius: 18px !important;
    box-shadow: 0 4px 18px rgba(11,31,58,0.08);
    padding: 12px 16px; margin-bottom: 8px;
}
/* Сообщение пользователя — сине-фиолетовый градиент */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, #6ea8ff, #9a7bff) !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) * { color: #fff !important; }

/* Кнопки */
.stButton > button, .stDownloadButton > button {
    background: linear-gradient(135deg, #4f7bff, #8b5cff) !important;
    color: #fff !important; border: none !important;
    border-radius: 12px !important; font-weight: 600;
    box-shadow: 0 6px 16px rgba(111,92,255,0.3);
}
.stButton > button:hover { filter: brightness(1.06); }
</style>
""", unsafe_allow_html=True)

# Верхняя панель и полоса платёжных систем (как на макете)
st.markdown("""
<div class="hero-bar">
  <div class="hero-brand"><div class="hero-logo">💳</div> Ассистент по картам</div>
  <div class="hero-nav"><span>Главная</span><span>Возможности</span></div>
  <div class="hero-user">👤 Пользователь</div>
</div>
<div class="brands-strip">
  <span class="b-visa">VISA</span>
  <span class="b-mc"><i></i><i></i></span>
  <span class="b-apple">&#63743;Pay</span>
  <span class="b-gpay"><b>G</b>Pay</span>
  <span class="b-mir">МИР</span>
  <span class="b-union">UnionPay</span>
</div>
""", unsafe_allow_html=True)
with st.sidebar:
    st.title("Настройки")
    source_filter = st.selectbox(
        "Искать только в:",
        ["Все источники", "законы", "положения ЦБ", "платёжные системы", "разъяснения", "статьи", "судебная практика"]
    )
    # Список моделей
    model_choice = st.selectbox(
        "Выберите модель:",
        (
            "Qwen2.5-3B",
            "Qwen2.5-3B_Fine_Tuned",
            "GigaChat-3-Ultra",
            "GigaChat-2-Max",
            "GigaChat-2-Pro",
            "GigaChat-2"
        )
    )
    if st.button("🗑️ Очистить историю"):
        st.session_state.messages = []
        st.rerun()
    if _OLLAMA_TAGS and not _installed(_OLLAMA_TAGS, "my-qwen-lora"):
        st.caption("⚠️ Дообученная модель не найдена в Ollama — используется базовая qwen2.5:3b.")
st.markdown("""
<div class="ai-head">
  <div class="ai-dot"></div>
  <div>
    <div class="ai-title">ИИ-Ассистент</div>
    <div class="ai-sub">Онлайн &nbsp;•&nbsp; Среднее время ответа 2 сек</div>
  </div>
</div>
""", unsafe_allow_html=True)


# Кэширование: тяжёлые модели грузятся один раз за всё время работы приложения,
# независимо от выбранной модели и фильтра источников.
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="deepvk/USER-bge-m3",
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource(show_spinner=False)
def get_reranker():
    model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
    return CrossEncoderReranker(model=model, top_n=3)


# База и BM25 не зависят ни от модели, ни от фильтра — собираем их один раз.
@st.cache_resource(show_spinner=False)
def get_bm25_data():
    vectorstore = Chroma(
        persist_directory="./data_store/chroma_db",
        embedding_function=get_embeddings(),
        collection_name="bank_cards_assistant",
    )
    all_data = vectorstore.get()
    bm25_retriever = BM25Retriever.from_documents(
        [
            Document(page_content=text, metadata=meta)
            for text, meta in zip(all_data["documents"], all_data["metadatas"])
        ],
        preprocess_func=tokenize_ru,
    )
    # k побольше: часть результатов отсеет фильтр по источнику,
    # и до реранкера должно дойти достаточно кандидатов.
    bm25_retriever.k = 50
    with open("data_store/docstore.json", "r", encoding="utf-8") as f:
        docstore = json.load(f)
    return vectorstore, bm25_retriever, docstore


def build_chain(model_name: str, filter_source: str):
    vectorstore, bm25_retriever, docstore = get_bm25_data()

    if "GigaChat" in model_name:
        if not domain_credentials or str(domain_credentials).strip() == "":
            raise ValueError(
                "❌ Ошибка: Ключ GigaChat (domain_credentials) пуст. Добавьте его в файл env.py или выберите локальную модель Qwen.")
        LLM = GigaChat(
            credentials=domain_credentials,
            scope="GIGACHAT_API_PERS",
            model=model_name,
            verify_ssl_certs=False,
            temperature=0.1
        )
    else:
        LLM = ChatOllama(
            model=qwen_tag(model_name),
            temperature=0.1,
            num_predict=400,   # ограничиваем длину ответа — так быстрее
            num_ctx=4096,      # окно контекста задаём явно, иначе промпт может обрезаться
            keep_alive=-1,     # держим модель в памяти, чтобы не ждать загрузки каждый раз
        )
    # Системный промпт
    system_prompt = (
        "Ты — профессиональный банковский консультант. Твоя задача — ответить на вопрос пользователя, используя ТОЛЬКО текст ниже.\n\n"
        "Текст:\n{context}\n\n"
        "Если в тексте нет прямого ответа, напиши: 'Информация не найдена'.\n"
        "Отвечай кратко, по делу."
    )
    prompt = ChatPromptTemplate.from_messages([('system', system_prompt), ("human", "{input}")])
    question_answer_chain = create_stuff_documents_chain(LLM, prompt)

    # Фильтр по источнику ставим и на векторный поиск, и на BM25 —
    # иначе ключевой поиск подмешивал бы куски из других категорий.
    search_kwargs = {"k": 5}
    if filter_source != "Все источники":
        search_kwargs["filter"] = {"source_type": {"$eq": filter_source}}
    vector_retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)
    if filter_source != "Все источники":
        # У BM25 в этой версии фильтра нет — оборачиваем его в свою обёртку.
        bm25_retriever = FilteredRetriever(
            base=bm25_retriever, source_type=filter_source
        )

    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.4, 0.6]
    )

    compression_retriever = ContextualCompressionRetriever(
        base_compressor=get_reranker(),
        base_retriever=hybrid_retriever
    )

    parent_retriever = ParentDocRetriever(
        base_retriever=compression_retriever,
        docstore=docstore
    )
    return create_retrieval_chain(parent_retriever, question_answer_chain)


# Запуск пайплайна с обработкой ошибки ключа от gigachat
if "rag_chain" not in st.session_state or st.session_state.get("config") != (model_choice, source_filter):
    with st.status("⚙️ Инициализация...", expanded=True) as status:
        try:
            st.write(f"Выбрана модель: {model_choice}")
            st.session_state.rag_chain = build_chain(model_choice, source_filter)
            st.session_state.config = (model_choice, source_filter)
            status.update(label="✅ Готово!", state="complete", expanded=False)
        except ValueError as e:
            # Перехватываем нашу ошибку с ключом
            status.update(label="❌ Ошибка конфигурации", state="error", expanded=True)
            st.error(str(e))
            st.stop()  # Останавливаем выполнение скрипта, чтобы не было каскадных ошибок ниже
        except Exception as e:
            status.update(label="❌ Неизвестная ошибка", state="error", expanded=True)
            st.error(f"Ошибка инициализации: {e}")
            st.stop()
# Обновление поискового индекса: BM25 кэшируется, поэтому документы, добавленные
# через веб-версию, не видны тут до перезапуска. Кнопка сбрасывает кэш и цепочку.
with st.sidebar:
    st.divider()
    if st.button("🔄 Обновить поисковый индекс"):
        get_bm25_data.clear()
        st.session_state.pop("rag_chain", None)
        st.rerun()

# Инициализация истории и чата
if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
if query := st.chat_input("Напишите ваш вопрос..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        try:
            # Отдаём ответ по кусочкам: пользователь видит первые слова сразу,
            # не дожидаясь, пока модель договорит до конца.
            stream = st.session_state.rag_chain.stream({"input": query})
            first = next(stream)
            answer = st.write_stream(iter([first.get("answer", "")]))

            def rest():
                for chunk in stream:
                    if chunk.get("answer"):
                        yield chunk["answer"]

            answer += st.write_stream(rest()) or ""
            with st.expander("📚 Источники (Родительские документы)"):
                for i, doc in enumerate(first.get("context", [])):
                    st.markdown(f"**Источник {i + 1}** (Тип: {doc.metadata.get('source_type')})")
                    st.info(f"{doc.page_content[:400]}...")
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            st.error(f"Ошибка при генерации ответа: {e}")