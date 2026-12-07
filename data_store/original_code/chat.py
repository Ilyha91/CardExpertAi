import os
import base64
import streamlit as st
import json
from langchain_chroma import Chroma
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_gigachat.chat_models import GigaChat
from env import domain_credentials
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_core.retrievers import BaseRetriever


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
st.title("💳 Ассистент по банковским картам")


# Кэширование, чтобы запускалось один раз при первом старте, а не при каждом новом запросе
@st.cache_resource(show_spinner=False)
def initialization(model_name: str, filter_source: str):
    embeddings = HuggingFaceEmbeddings(model_name="deepvk/USER-bge-m3", encode_kwargs={"normalize_embeddings": True})
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings,
                         collection_name="bank_cards_assistant")
    with open("docstore.json", "r", encoding="utf-8") as f:
        docstore = json.load(f)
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
        LLM = ChatOllama(model="my-qwen-lora" if "Fine" in model_name else "qwen2.5:3b", temperature=0.1)
    # Системный промпт
    system_prompt = (
        "Ты — профессиональный банковский консультант. Твоя задача — ответить на вопрос пользователя, используя ТОЛЬКО текст ниже.\n\n"
        "Текст:\n{context}\n\n"
        "Если в тексте нет прямого ответа, напиши: 'Информация не найдена'.\n"
        "Отвечай кратко, по делу."
    )
    prompt = ChatPromptTemplate.from_messages([('system', system_prompt), ("human", "{input}")])
    question_answer_chain = create_stuff_documents_chain(LLM, prompt)

    # Гибридный поиск
    all_data = vectorstore.get()
    all_child_chunks = [Document(page_content=text, metadata=meta) for text, meta in
                        zip(all_data['documents'], all_data['metadatas'])]
    bm25_retriever = BM25Retriever.from_documents(all_child_chunks)
    bm25_retriever.k = 5

    # Metadata Filtering
    search_kwargs = {"k": 5}
    if filter_source != "Все источники":
        search_kwargs["filter"] = {"source_type": filter_source}
    vector_retriever = vectorstore.as_retriever(search_kwargs=search_kwargs)

    hybrid_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.4, 0.6]
    )

    # Реранкер
    reranker_model = HuggingFaceCrossEncoder(model_name='BAAI/bge-reranker-base')
    reranker = CrossEncoderReranker(model=reranker_model, top_n=3)
    compression_retriever = ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=hybrid_retriever
    )

    # Обёртка основного ретривер уже в parent_retriever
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
            st.session_state.rag_chain = initialization(model_choice, source_filter)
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
        with st.spinner("🔍 Ищу ответ..."):
            try:
                response = st.session_state.rag_chain.invoke({"input": query})
                answer = response["answer"]
                st.markdown(answer)
                with st.expander("📚 Источники (Родительские документы)"):
                    for i, doc in enumerate(response["context"]):
                        st.markdown(f"**Источник {i + 1}** (Тип: {doc.metadata.get('source_type')})")
                        st.info(f"{doc.page_content[:400]}...")
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as e:
                st.error(f"Ошибка при генерации ответа: {e}")