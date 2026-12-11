# FastAPI-приложение: API для сайта + раздача статики.
#
# Что тут есть:
#   GET  /api/health            — всё ли в порядке, какая модель, сколько чанков
#   POST /api/chat              — задать вопрос (ответ обычным JSON)
#   POST /api/chat/stream       — задать вопрос (ответ приходит по кусочкам, SSE)
#   POST /api/model             — сменить модель
#   POST /api/auth              — вход администратора
#   POST /api/documents         — список загруженных файлов (только админ)
#   POST /api/documents/upload  — загрузить и проиндексировать файл (только админ)
#   POST /api/documents/rebuild — пересобрать BM25 (только админ)
import asyncio
import json
import logging
import os
import shutil
import socket
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import config
from .engine import RAGEngine
from . import indexing

log = logging.getLogger("webapp")

STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_DIR = config.BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# Движок один на весь процесс — создаём его при первом обращении.
engine: RAGEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> RAGEngine:
    global engine
    if engine is None:
        with _engine_lock:
            if engine is None:
                engine = RAGEngine()
    return engine


async def _warmup():
    # Готовим движок (база, эмбеддер, реранкер) и модель заранее,
    # чтобы первый вопрос не ждал загрузки.
    try:
        eng = await asyncio.to_thread(get_engine)
    except Exception as e:  # noqa: BLE001
        log.warning("Не удалось загрузить движок (Chroma/эмбеддер/реранкер): %s", e)
        return
    try:
        await asyncio.to_thread(eng.warmup)
        log.info("Прогрев модели завершён")
    except Exception as e:  # noqa: BLE001
        text = str(e).lower()
        hint = ""
        if "10061" in text or "refused" in text or "connection" in text:
            hint = " Похоже, Ollama не запущена — запустите её (ollama serve)."
        log.warning("Модель недоступна, прогрев не удался: %s%s", e, hint)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Если в пути проекта кириллица — ChromaDB индекс не откроет, скажем об этом сразу.
    config.warn_non_ascii_path()
    # Прогрев запускаем в фоне и сразу отдаём управление — иначе сервер
    # «висит» несколько минут, пока грузятся модели, и кажется, что не запустился.
    if os.environ.get("WARMUP_ON_START", "1") != "0":
        asyncio.create_task(_warmup())
    yield


app = FastAPI(title="AI Ассистент по банковским картам", lifespan=lifespan)


# Модели запросов
class ChatRequest(BaseModel):
    question: str
    filter_source: str | None = None


class ModelRequest(BaseModel):
    model: str


class AuthRequest(BaseModel):
    password: str


class DocsRequest(BaseModel):
    password: str = ""


def _check_admin(password: str) -> None:
    if not config.check_admin_password(password):
        raise HTTPException(status_code=401, detail="Требуется вход администратора")


def _clean_filter(value: str | None) -> str | None:
    # «Все источники» и пустая строка — это «без фильтра».
    if not value or value == config.ALL_SOURCES:
        return None
    return value


def _ollama_alive() -> bool:
    # Быстрая проверка: запущена ли Ollama. Адрес берём из OLLAMA_HOST —
    # так же, как это делает движок.
    host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    host = host.replace("http://", "").replace("https://", "").rstrip("/")
    hostname, _, port = host.partition(":")
    try:
        with socket.create_connection((hostname or "127.0.0.1", int(port or 11434)), timeout=0.6):
            return True
    except (OSError, ValueError):
        return False


# API
@app.get("/api/health")
def health():
    # Движок тут специально не создаём: во время прогрева это заблокировало бы
    # ответ. Просто сообщаем, готов ли он и доступна ли Ollama.
    ready = engine is not None
    display = config.DEFAULT_MODEL
    tag = config.MODELS.get(config.DEFAULT_MODEL)
    models = list(config.MODELS.keys())
    fallback = False
    if ready:
        display, tag = engine.get_model()
        # Список моделей и признак подмены берём по свежему состоянию Ollama.
        models, fallback = engine.model_status()
    return {
        "status": "ok",
        "ready": ready,
        "model": display,
        "model_tag": tag,
        "doc_count": engine.doc_count() if ready else 0,
        "models": models,
        "sources": [config.ALL_SOURCES] + [c["tag"] for c in config.CATEGORIES],
        "ollama": _ollama_alive(),
        "fallback": fallback,
        "path_ok": config.NON_ASCII_PATH is None,
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Вопрос пустой")

    eng = get_engine()
    result = {}
    done = threading.Event()
    loop = asyncio.get_running_loop()

    def on_done(r):
        result.update(r)
        loop.call_soon_threadsafe(done.set)

    def on_error(e):
        result["error"] = e
        loop.call_soon_threadsafe(done.set)

    eng.ask_async(
        req.question.strip(), on_done, on_error,
        filter_source=_clean_filter(req.filter_source),
    )
    finished = await asyncio.to_thread(done.wait, 300)  # ждём ответа до 5 минут

    if not finished:
        raise HTTPException(
            status_code=504,
            detail="Превышено время ожидания ответа модели (5 минут).",
        )
    if "error" in result:
        raise HTTPException(status_code=500, detail=result["error"])
    return JSONResponse({
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "elapsed": result.get("elapsed"),
    })


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    # Тот же вопрос, но ответ отдаём потоком (Server-Sent Events).
    #
    # Сначала приходят источники, потом — кусочки ответа (token), в конце done.
    # Так пользователь видит первые слова, не дожидаясь конца генерации.
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Вопрос пустой")

    eng = get_engine()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    filter_source = _clean_filter(req.filter_source)

    def emit(event: dict):
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def on_sources(sources):
        emit({"event": "sources", "data": sources})

    def on_token(token):
        emit({"event": "token", "data": token})

    def on_done(r):
        emit({"event": "done", "data": {"elapsed": r.get("elapsed")}})

    def on_error(e):
        emit({"event": "error", "data": str(e)})

    eng.stream_async(
        req.question.strip(), on_token, on_done, on_error,
        filter_source=filter_source, on_sources=on_sources,
    )

    async def event_stream():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event["event"] in ("done", "error"):
                break

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/model")
def set_model(req: ModelRequest):
    eng = get_engine()
    try:
        eng.set_model(req.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"model": req.model}


# Админ-эндпоинты
@app.post("/api/auth")
def auth(req: AuthRequest):
    if config.check_admin_password(req.password):
        return {"ok": True}
    return JSONResponse(status_code=401, content={"detail": "Неверный пароль"})


@app.post("/api/documents")
def documents(req: DocsRequest):
    # Список файлов из базы. Пароль шлём в теле запроса, а не в адресе,
    # чтобы он не попадал в логи.
    _check_admin(req.password)
    eng = get_engine()
    all_data = eng.vectorstore.get(include=["metadatas"])
    metas = all_data.get("metadatas") or []
    files = {}
    for m in metas:
        src = m.get("source", "Неизвестный файл")
        files.setdefault(src, {"chunks": 0, "source_type": m.get("source_type", "")})
        files[src]["chunks"] += 1
    return {"files": files, "doc_count": eng.doc_count()}


@app.post("/api/documents/upload")
async def upload_document(
    password: str = Form(...),
    category: str = Form(...),
    file: UploadFile = File(...),
):
    _check_admin(password)

    valid = {c["key"] for c in config.CATEGORIES}
    if category not in valid:
        raise HTTPException(status_code=400, detail="Некорректная категория")

    fname = Path(file.filename).name
    suffix = Path(fname).suffix.lower()
    if suffix not in (".pdf", ".txt", ".md"):
        raise HTTPException(status_code=400, detail="Поддерживаются только PDF, TXT и MD")

    # 1. Сохраняем файл в свою временную папку (уникальную для этого запроса),
    #    чтобы две одновременные загрузки с одинаковым именем не мешали друг другу
    tmp_dir = UPLOAD_DIR / uuid.uuid4().hex
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / fname
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    too_big = False
    try:
        with open(tmp_path, "wb") as out:
            while True:
                chunk = await asyncio.to_thread(file.file.read, 1024 * 1024)
                if not chunk:
                    break
                written += len(chunk)
                if written > limit:
                    too_big = True
                    break
                out.write(chunk)
        if too_big:
            raise HTTPException(
                status_code=413,
                detail=f"Файл больше {config.MAX_UPLOAD_MB} МБ",
            )

        # 2. Кладём копию в нужную категорию — чтобы корневой index.py её тоже видел
        category_dir = config.DATA_DIR / category
        category_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(tmp_path, category_dir / fname)

        # 3. Индексируем в ChromaDB
        eng = get_engine()
        try:
            added = await asyncio.to_thread(
                indexing.add_document, eng.vectorstore, tmp_path, category
            )
        except Exception as e:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=f"Ошибка индексации: {e}")

        if added:
            # Пересобираем BM25, чтобы новый файл сразу искался и по ключевым словам
            eng.reload_retriever()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if added == 0:
        return {"status": "duplicate", "chunks": 0, "file": fname}
    return {"status": "ready", "chunks": added, "file": fname, "category": category}


@app.post("/api/documents/rebuild")
def rebuild_retriever(req: DocsRequest):
    _check_admin(req.password)
    eng = get_engine()
    eng.reload_retriever()
    return {"status": "ok"}


# Отдаём сайт и статику
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/favicon.ico")
def favicon():
    return Response(status_code=204)


@app.get("/background.gif")
def background_gif():
    # Фон интерфейса: gif лежит в корне проекта, рядом с папкой webapp/.
    gif = config.BASE_DIR / "background.gif"
    if gif.exists():
        return FileResponse(str(gif), media_type="image/gif")
    return Response(status_code=404)