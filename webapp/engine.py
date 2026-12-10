# RAG-движок: гибридный поиск (BM25 + векторы) + реранкер + LLM.
#
# Та же логика, что и в chat.py, только собранная в класс — так удобнее:
#   - пересобирать BM25, когда в базу добавили новые документы;
#   - переключать модель Qwen на лету;
#   - запускать генерацию в отдельном потоке, чтобы не подвешивать FastAPI.
import json
import os
import re
import threading
import time
import urllib.request

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from rank_bm25 import BM25Okapi

from . import config


_WORD = re.compile(r"\w+", re.UNICODE)


def _ollama_base() -> str:
    # Приводим OLLAMA_HOST к виду http://host:port — Ollama допускает запись без схемы.
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434").strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host


OLLAMA_HOST = _ollama_base()


def _ollama_models() -> set:
    # Спрашиваем у Ollama, какие модели установлены (теги вида name:tag).
    # Пробуем несколько раз: при холодном старте (или пока Ollama грузит модель)
    # она отвечает не сразу, а пустой список ломает выбор модели.
    url = OLLAMA_HOST.rstrip("/") + "/api/tags"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.load(resp)
            return {m.get("name", "") for m in data.get("models", [])}
        except Exception:  # noqa: BLE001
            if attempt < 2:
                time.sleep(1.5)
    return set()


def _installed(tags: set, tag: str) -> bool:
    return any(n == tag or n.startswith(tag + ":") for n in tags)


def _fast_tokenize(text: str):
    # Режем текст на слова простым регэкспом (без NLTK — так в разы быстрее).
    return _WORD.findall(text.lower())


class FastBM25Retriever(BaseRetriever):
    # BM25, который умеет искать в пределах одного источника.
    #
    # Свой, а не стандартный из langchain_community, по трём причинам:
    #   - токенизатор проще (слова в нижнем регистре) — для русского так лучше;
    #   - можно сразу ограничить поиск одной категорией (source_type),
    #     в обычном BM25Retriever фильтра нет;
    #   - индекс держим локально, без лишней обвязки pydantic.

    k: int = 5

    class Config:
        arbitrary_types_allowed = True

    def __init__(self, docs, k: int = 5, filter_source: str | None = None):
        # bm25 держим не в полях pydantic, а просто в атрибутах объекта.
        super().__init__()
        object.__setattr__(self, "_docs", docs)
        object.__setattr__(self, "_corpus", [_fast_tokenize(d.page_content) for d in docs])
        object.__setattr__(self, "_bm25", BM25Okapi(self._corpus))
        object.__setattr__(self, "_filter_source", filter_source or None)
        object.__setattr__(self, "k", k)

    def _get_relevant_documents(self, query: str):
        tokens = _fast_tokenize(query)
        scores = self._bm25.get_scores(tokens)
        # Если включён фильтр — сначала убираем чужие источники, и только
        # потом берём top-k. Иначе BM25 отдал бы лучшие куски из других категорий.
        if self._filter_source:
            want = self._filter_source
            scores = [
                s if (self._docs[i].metadata or {}).get("source_type") == want else float("-inf")
                for i, s in enumerate(scores)
            ]
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top = order[: self.k]
        return [self._docs[i] for i in top if scores[i] > 0]

SYSTEM_PROMPT = (
    "Ты — профессиональный банковский консультант. Твоя задача — ответить на "
    "вопрос пользователя, используя ТОЛЬКО текст ниже.\n\n"
    "Текст:\n{context}\n\n"
    "Если в тексте нет прямого ответа, напиши: 'Информация не найдена'.\n"
    "Отвечай кратко, по делу, используя списки, если это необходимо."
)


class RAGEngine:
    # Один экземпляр на процесс: владеет embeddings, Chroma и цепочкой.

    def __init__(self):
        self._lock = threading.RLock()
        self.embeddings = HuggingFaceEmbeddings(
            model_name=config.EMBEDDING_MODEL,
            encode_kwargs={"normalize_embeddings": True},
        )
        self.vectorstore = Chroma(
            persist_directory=str(config.CHROMA_DIR),
            embedding_function=self.embeddings,
            collection_name=config.COLLECTION_NAME,
        )
        # Реранкер загружается один раз (дорогая модель).
        self.reranker_model = HuggingFaceCrossEncoder(
            model_name=config.RERANKER_MODEL
        )
        self.reranker = CrossEncoderReranker(model=self.reranker_model, top_n=5)

        self._chain = None
        self._chain_model = None
        self._chains = {}       # display -> qa-цепочка (кэш по модели)
        self._retrievers = {}   # filter_source -> retriever (кэш по фильтру)
        self.model_tag = None
        self.status = "starting"
        self.error = None
        # Что реально установлено в Ollama (нужно для авто-подмены модели).
        self.ollama_tags = _ollama_models()
        self.preferred_model = config.DEFAULT_MODEL
        self.fallback_used = False
        self._build_chain(self._pick_model())

    def _pick_model(self) -> str:
        # Если дообученной модели нет в Ollama — берём первую доступную
        # (базовую) и помечаем, что была подмена.
        if not self.ollama_tags:
            return config.DEFAULT_MODEL
        for display, tag in config.MODELS.items():
            if _installed(self.ollama_tags, tag):
                self.fallback_used = display != self.preferred_model
                return display
        return config.DEFAULT_MODEL

    def refresh_tags(self) -> set:
        # Перечитываем список моделей Ollama: модель могли доустановить уже
        # после старта приложения, и тогда старый список врал бы.
        tags = _ollama_models()
        if tags:
            self.ollama_tags = tags
        return self.ollama_tags

    def available_models(self) -> list:
        # Что реально есть в Ollama (в порядке config.MODELS).
        tags = self.refresh_tags()
        if not tags:
            return list(config.MODELS.keys())
        found = [d for d, t in config.MODELS.items() if _installed(tags, t)]
        return found or list(config.MODELS.keys())

    def model_status(self):
        # Один запрос к Ollama — и список моделей, и признак подмены.
        # Признак считаем по свежему списку, а не по флагу со старта: иначе
        # надпись «дообученная не установлена» залипала бы навсегда.
        tags = self.refresh_tags()
        if not tags:
            return list(config.MODELS.keys()), False
        found = [d for d, t in config.MODELS.items() if _installed(tags, t)]
        preferred = config.MODELS.get(self.preferred_model)
        fallback = bool(preferred) and not _installed(tags, preferred) and bool(found)
        return (found or list(config.MODELS.keys())), fallback

    # Сборка поиска
    def _build_hybrid_retriever(self, filter_source=None):
        # Собирает BM25 по текущему содержимому базы (на диске он не хранится).
        all_data = self.vectorstore.get()
        docs = all_data.get("documents") or []
        metas = all_data.get("metadatas") or []
        chunks = [
            Document(page_content=t, metadata=m)
            for t, m in zip(docs, metas)
        ]
        bm25 = FastBM25Retriever(chunks, k=5, filter_source=filter_source)
        search_kwargs = {"k": 3}
        if filter_source:
            # Берём кандидатов с запасом — часть отсеет фильтр по источнику.
            search_kwargs = {"k": 10, "filter": {"source_type": {"$eq": filter_source}}}
        vector = self.vectorstore.as_retriever(search_kwargs=search_kwargs)
        hybrid = EnsembleRetriever(
            retrievers=[bm25, vector],
            weights=[0.4, 0.6],
        )
        return ContextualCompressionRetriever(
            base_compressor=self.reranker,
            base_retriever=hybrid,
        )

    def get_retriever(self, filter_source=None):
        # Отдаёт ретривер под выбранный фильтр и запоминает его, чтобы не собирать заново.
        key = filter_source or ""
        with self._lock:
            if key not in self._retrievers:
                self._retrievers[key] = self._build_hybrid_retriever(filter_source)
            return self._retrievers[key]

    def _get_chain(self, model_display: str):
        # Цепочка «вопрос-ответ» для модели. Собирается один раз и переиспользуется.
        with self._lock:
            if model_display not in self._chains:
                tag = config.MODELS.get(model_display)
                if not tag:
                    raise ValueError(f"Неизвестная модель: {model_display}")
                llm = ChatOllama(
                    model=tag,
                    temperature=0.1,
                    num_predict=config.NUM_PREDICT,
                    num_ctx=config.NUM_CTX,
                    keep_alive=config.KEEP_ALIVE,
                )
                prompt = ChatPromptTemplate.from_messages([
                    ("system", SYSTEM_PROMPT),
                    ("human", "{input}"),
                ])
                self._chains[model_display] = create_stuff_documents_chain(llm, prompt)
            return self._chains[model_display]

    def _build_chain(self, model_display: str):
        self._chain = self._get_chain(model_display)
        self._chain_model = model_display
        self.model_tag = config.MODELS.get(model_display)

    # То, что использует веб-приложение
    def get_model(self):
        return self._chain_model, self.model_tag

    def set_model(self, model_display: str):
        with self._lock:
            if model_display not in config.MODELS:
                raise ValueError(f"Неизвестная модель: {model_display}")
            self._build_chain(model_display)
            self.fallback_used = False  # модель выбрана вручную
            return self._chain_model

    def reload_retriever(self):
        # Сбрасываем BM25 — после загрузки файлов его нужно собрать заново.
        with self._lock:
            self._retrievers.clear()

    def doc_count(self) -> int:
        try:
            return self.vectorstore._collection.count()
        except Exception:
            return 0

    @staticmethod
    def _to_sources(context) -> list:
        sources = []
        for doc in context:
            md = doc.metadata or {}
            sources.append({
                "source": md.get("source", "Неизвестный файл"),
                "page": md.get("page", "?"),
                "source_type": md.get("source_type", ""),
                "snippet": (doc.page_content or "")[:500],
            })
        return sources

    def retrieve(self, question: str, filter_source=None):
        # Ищет нужные куски текста (без обращения к модели).
        return self.get_retriever(filter_source).invoke(question)

    def warmup(self):
        # Лёгкий прогрев: собираем поиск и просим модель сгенерировать ОДИН токен.
        # Полноценный ответ тут не нужен — Ollama обрабатывает запросы по очереди,
        # и долгий прогрев задерживал бы первый реальный вопрос пользователя.
        try:
            self.get_retriever(None)
        except Exception:  # noqa: BLE001
            pass
        if self.model_tag is None:
            return
        # Отдельный клиент с лимитом в 1 токен: у ChatOllama нельзя делать
        # bind(num_predict=...) — этот аргумент уходит прямо в Client.chat()
        # и падает с «unexpected keyword argument 'num_predict'».
        warm = ChatOllama(
            model=self.model_tag,
            temperature=0.1,
            num_predict=1,
            keep_alive=config.KEEP_ALIVE,
        )
        warm.invoke("ping")

    def ask(self, question: str, filter_source=None) -> dict:
        # Поиск + ответ. Во время генерации блокировку не держим,
        # поэтому запросы не ждут друг друга в очереди.
        docs = self.retrieve(question, filter_source)
        chain = self._chain
        response = chain.invoke({"input": question, "context": docs})
        answer = response if isinstance(response, str) else response.get("answer", "")
        return {"answer": answer, "sources": self._to_sources(docs)}

    def stream(self, question: str, filter_source=None, on_first_doc=None):
        # Отдаёт ответ по кусочкам (токенам). Источники — сразу, до генерации.
        docs = self.retrieve(question, filter_source)
        if on_first_doc:
            on_first_doc(self._to_sources(docs))
        chain = self._chain
        for chunk in chain.stream({"input": question, "context": docs}):
            if isinstance(chunk, str):
                yield chunk
            else:
                text = chunk.get("answer") or ""
                if text:
                    yield text

    def ask_async(self, question: str, on_done, on_error, filter_source=None):
        # То же, что ask, но в отдельном потоке — результат придёт в колбэки.
        def _run():
            start = time.time()
            # Пробуем дважды: первый запрос иногда уходит на «прогрев» Ollama.
            for attempt in range(2):
                try:
                    best = self.ask(question, filter_source)
                    best["elapsed"] = round(time.time() - start, 2)
                    on_done(best)
                    return
                except Exception as e:  # noqa: BLE001
                    if attempt == 1:
                        on_error(str(e))
                        return
                    time.sleep(2)
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return t

    def stream_async(self, question: str, on_token, on_done, on_error,
                     filter_source=None, on_sources=None):
        # Потоковая версия в отдельном потоке: токены, источники и итог
        # приходят в колбэки on_sources / on_token / on_done / on_error.
        def _run():
            start = time.time()
            for attempt in range(2):
                parts = []
                try:
                    for token in self.stream(question, filter_source,
                                             on_first_doc=on_sources):
                        parts.append(token)
                        on_token(token)
                    on_done({
                        "answer": "".join(parts),
                        "elapsed": round(time.time() - start, 2),
                    })
                    return
                except Exception as e:  # noqa: BLE001
                    # Повторяем только если ещё ничего не отдали: иначе клиент
                    # увидит продублированный текст.
                    if attempt == 1 or parts:
                        on_error(str(e))
                        return
                    time.sleep(2)
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        return t