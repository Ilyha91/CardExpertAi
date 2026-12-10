# 💳 AI-ассистент по банковским картам и платёжным системам

Доменно-ориентированный RAG-ассистент: отвечает на вопросы по банковским
картам, чарджбэкам, блокировкам ЦБ и правилам платёжных систем, опираясь
**только** на загруженную базу документов. Если ответа в базе нет — честно
пишет «Информация не найдена».

## Содержание
- [Возможности](#возможности)
- [Стек технологий](#стек-технологий)
- [Как это работает](#как-это-работает)
- [Структура проекта](#структура-проекта)
- [Запуск с нуля](#запуск-с-нуля)
- [Интерфейс 1: Streamlit](#интерфейс-1-streamlit)
- [Интерфейс 2: веб-версия (FastAPI)](#интерфейс-2-веб-версия-fastapi)
- [База знаний](#база-знаний)
- [Оценка качества (eval)](#оценка-качества-eval)
- [API веб-версии](#api-веб-версии)
- [Примечания и ограничения](#примечания-и-ограничения)

## Возможности
- Гибридный поиск: **BM25** (ключевые слова) + **векторный** поиск (эмбеддинги),
  затем **реранкинг** кросс-энкодером.
- Ответ строится только по найденным фрагментам (это снижает галлюцинации).
- **Два интерфейса**: Streamlit (`chat.py`) и веб-приложение на FastAPI (`webapp/`).
- **Потоковая** выдача ответа (SSE / `st.write_stream`) — первые слова видны сразу.
- **Фильтр по источнику**: законы, положения ЦБ, платёжные системы, разъяснения,
  статьи, судебная практика.
- Выбор модели: дообученный **Qwen2.5-3B (LoRA)** или базовый **Qwen2.5-3B**;
  в Streamlit-версии ещё и **GigaChat**.
- Админ-раздел: загрузка **PDF/TXT/MD** с индексацией на лету (без пересборки базы).
- Скрипт **оценки качества поиска** (`eval/`): Recall@k, Precision@k, MRR, Hit Rate.

## Стек технологий
| Слой | Технологии |
| --- | --- |
| Язык | Python 3.11–3.14 |
| Оркестрация RAG | LangChain, langchain-classic, langchain-community, langchain-chroma, langchain-ollama, langchain-huggingface |
| Векторная база | ChromaDB |
| Ключевой поиск | rank-bm25 |
| Эмбеддинги | `deepvk/USER-bge-m3` (Hugging Face) |
| Реранкер | `BAAI/bge-reranker-base` |
| LLM | Ollama (Qwen2.5-3B и LoRA), опционально GigaChat |
| Интерфейс 1 | Streamlit |
| Интерфейс 2 | FastAPI + Uvicorn (+ HTML/CSS/JS) |
| Дообучение | PEFT / LoRA (QLoRA) |

## Как это работает
1. **Индексация** (`index.py`): документы из `data_store/data/` режутся на чанки,
   для части категорий контекст обогащается через GigaChat, затем текст
   эмбеддится и складывается в ChromaDB (`data_store/chroma_db/`).
2. **Поиск на запрос**: гибрид BM25 + векторы → реранкинг (топ-3 фрагмента).
3. **Генерация**: найденные фрагменты уходят в LLM (через Ollama), и модель
   отвечает только по ним.

## Структура проекта
```
LLM_domain_agent_final/
├── chat.py               # Streamlit-версия интерфейса
├── index.py              # сборка базы знаний (чанки + ChromaDB + docstore)
├── setup.bat             # установка одной командой (venv, зависимости, модели)
├── create_model.bat      # создать модель my-qwen-lora из папки upload/
├── upload/               # сюда кладётся скачанная модель (в git не попадает)
├── requirements.txt      # зависимости
├── background.gif        # фон интерфейса
├── env.example.py        # шаблон секретов (env.py в репозиторий не попадает)
├── tools/
│   ├── download_models.py # скачивание моделей Hugging Face (эмбеддер + реранкер)
│   ├── build_model.py     # сборка дообученной модели (base + LoRA → merge)
│   ├── create_model.py    # сборка модели в Ollama из папки upload/
│   ├── convert_to_gguf.py # safetensors → GGUF (если Ollama не берёт safetensors)
│   ├── check_env.py       # проверка окружения по шагам
│   └── publish_to_hf.py   # публикация модели на Hugging Face
├── data_store/           # данные проекта
│   ├── data/             # исходные документы (6 категорий, PDF)
│   ├── chroma_db/        # векторная база ChromaDB
│   ├── docstore.json     # родительские чанки для Streamlit-версии
│   ├── original_code/    # архив первых версий chat.py / index.py
│   └── README.md
├── eval/                 # оценка качества поиска (golden-набор + скрипт)
├── QLora/                # дообучение (LoRA): скрипты, датасет, LoRA-адаптер, Modelfile
└── webapp/               # FastAPI-версия
    ├── app.py            # API + раздача фронтенда
    ├── engine.py         # RAG-движок (поиск + реранкер + LLM)
    ├── indexing.py       # индексация одного файла (загрузка через сайт)
    ├── config.py         # пути, модели, параметры генерации
    ├── run.py            # запуск uvicorn
    ├── start.bat         # локальный запуск (двойной клик)
    └── static/           # index.html, style.css, app.js
```

## Запуск с нуля

Репозиторий воспроизводим: код, документы и векторная база уже внутри, а модели
(LLM в Ollama и Hugging Face) ставятся скриптом.

Нужно установить заранее: **Python 3.11+** (проверено на 3.14) и **[Ollama](https://ollama.com)**.

### Быстро: одна команда
```bat
setup.bat
```
Скрипт сам: создаст `.venv`, поставит зависимости, скачает модели Hugging Face,
скачает базовую модель в Ollama, соберёт дообученную `my-qwen-lora` из LoRA-адаптера
и создаст `env.py`. После этого переходите к запуску интерфейса.

### Вручную (по шагам)

**1) Виртуальное окружение и зависимости**
```bat
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2) Модели Hugging Face** (эмбеддер + реранкер, ~2.4 ГБ, качаются один раз)
```bat
.venv\Scripts\python.exe tools\download_models.py
```
Если `huggingface.co` недоступен или медленный — используйте зеркало:
```bat
set HF_ENDPOINT=https://hf-mirror.com
.venv\Scripts\python.exe tools\download_models.py
```

**3) Модель в Ollama**

Базовой модели достаточно, чтобы работали все функции проекта:
```bat
ollama pull qwen2.5:3b
```

Дообученную `my-qwen-lora` можно получить тремя способами — см. раздел
[«Дообученная модель»](#дообученная-модель-три-способа) ниже.

**4) Секреты** (только если нужен GigaChat)
```bat
copy env.example.py env.py
```
и впишите ключ в `env.py`. Для веб-версии и локальных моделей Qwen ключ не нужен.


## Дообученная модель: три способа

> Важно: современная Ollama **больше не поддерживает LoRA-адаптеры** в Modelfile
> (`Error: LoRA adapters are no longer supported`). Поэтому дообученную модель
> можно подключить только как целую (слитую). Способы ниже — на выбор.

> Проще всего — запустить `setup.bat` и выбрать вариант в меню (он сам сделает нужные шаги).

### Способ A — скачать готовую модель (быстро)
Слитая модель публикуется на Hugging Face:
**`https://huggingface.co/Ilyha12/CardExpert/tree/main`**

> **Нужен GGUF.** Ollama надёжно принимает только GGUF, а прямой импорт
> safetensors в части сборок падает с `unsupported MLX architecture`
> (на Windows это тупик). Если в репозитории модели есть `.gguf` — берите его.
> Если только safetensors — сначала конвертируйте:
> ```bat
> .venv\Scripts\python.exe tools\convert_to_gguf.py
> ```

1. Скачайте модель и положите в папку **`upload/`** (можно и подпапкой) —
   что именно туда класть, написано в `upload/README.md`.
   Не путайте с `uploads/` — это временная папка веб-приложения.
2. Создайте модель в Ollama:
   ```bat
   create_model.bat
   ollama list
   ```
   Скрипт сам найдёт модель в `upload/`, соберёт `Modelfile.upload` и выполнит
   `ollama create my-qwen-lora`. Если `my-qwen-lora` уже есть в `ollama list` —
   ничего делать не нужно.

### Способ B — собрать локально из LoRA-адаптера
Адаптер лежит в репозитории (`QLora/my_lora_adapter_3B_another_Batch/`, 28 МБ).
Скрипт скачает базовую `Qwen/Qwen2.5-3B`, применит адаптер и сольёт веса:
```bat
.venv\Scripts\python.exe tools\build_model.py
```
Понадобится загрузка базовой модели с Hugging Face (~6 ГБ), ~10 ГБ свободной ОЗУ
и несколько минут. Если HF недоступен — `set HF_ENDPOINT=https://hf-mirror.com`
перед запуском.

Важно: `build_model.py` только **собирает** модель в `QLora/qwen_3b_merged/` —
в Ollama она попадает отдельным шагом:
```bat
cd QLora
ollama create my-qwen-lora -f Modelfile
cd ..
ollama list
```

### Способ C — обойтись базовой моделью
Ничего дополнительно делать не нужно: в интерфейсе (сайдбар) выберите
**«Qwen2.5-3B (Базовый)»** вместо «Qwen2.5-3B (Fine-Tuned)». Все функции проекта —
гибридный поиск, реранкер, источники, админ-загрузка, `eval` — работают и так.

### Как опубликовать свою модель на Hugging Face
1. Получите токен с правом **write**: https://huggingface.co/settings/tokens
2. Задайте токен и запустите скрипт (из корня проекта):
   ```bat
   set HF_TOKEN=hf_xxxxxxxx
   .venv\Scripts\python.exe tools\publish_to_hf.py --repo <ваш_логин>/qwen2.5-3b-card-lora
   ```
   Скрипт создаст репозиторий, зальёт `QLora/qwen_3b_merged` (safetensors) и
   добавит карточку модели.
3. Необязательно — залить ещё и GGUF:
   ```bat
   .venv\Scripts\python.exe tools\publish_to_hf.py --repo <ваш_логин>/name --gguf QLora\qwen-3b-merged.gguf
   ```
4. Полученную ссылку впишите в «Способ A» выше.

> Нужен доступ к huggingface.co из вашей сети. Если сайт блокируется — используйте
> прокси/VPN; иначе загрузка ~6 ГБ оборвётся по таймауту.


## Интерфейс 1: Streamlit
```bat
.venv\Scripts\python.exe -m streamlit run chat.py
```
Откроется в браузере (обычно http://localhost:8501). Запускать **из корня проекта**.

## Интерфейс 2: веб-версия (FastAPI)
```bat
webapp\start.bat
```
или
```bat
.venv\Scripts\python.exe -m webapp.run
```
Сайт: http://localhost:8000. Админ-раздел «Документы» — пароль по умолчанию
`cardadmin` (свой можно задать переменной окружения `ADMIN_PASSWORD`).

## База знаний
- Исходные документы — в `data_store/data/` (6 категорий).
- Векторная база — в `data_store/chroma_db/`.
- Полная пересборка (из корня проекта):
  ```bat
  .venv\Scripts\python.exe index.py
  ```
- Через сайт можно добавлять отдельные файлы без полной пересборки
  (админ-раздел «Документы»).

## Оценка качества (eval)
```bat
copy eval\golden.example.jsonl eval\golden.jsonl
.venv\Scripts\python.exe eval\run_eval.py --dry-run      REM проверить набор
.venv\Scripts\python.exe eval\run_eval.py --selftest     REM проверить формулы
.venv\Scripts\python.exe eval\run_eval.py                REM полный прогон
```
Подробнее — в `eval/README.md`.

## API веб-версии
| Метод | Путь | Назначение |
| --- | --- | --- |
| GET | `/api/health` | статус, модель, число чанков, список источников |
| POST | `/api/chat` | вопрос → полный JSON-ответ |
| POST | `/api/chat/stream` | вопрос → поток токенов (SSE) |
| POST | `/api/model` | переключить модель |
| POST | `/api/auth` | вход администратора |
| POST | `/api/documents` | список загруженных файлов |
| POST | `/api/documents/upload` | загрузка файла (multipart) |
| POST | `/api/documents/rebuild` | пересобрать BM25-индекс |

## Примечания и ограничения
- Локальные модели работают на **CPU** — первый ответ может занимать минуты
  (дальше модель остаётся в памяти благодаря `keep_alive`).
- Генерацию ускоряет квантование модели (например, Q4_K_M вместо F16).
- Веса моделей (`*.gguf`, `*.safetensors`) в репозиторий не входят — их нужно
  получить отдельно (см. раздел «Ollama и модель»).
- Ollama импортирует **только GGUF**. Папку safetensors часть сборок не
  принимает (`unsupported MLX architecture`, на Windows это тупик) —
  конвертируйте её: `tools/convert_to_gguf.py`.
- Папки `upload/` (модель) и `uploads/` (временные файлы веб-приложения) —
  разные; модель кладётся в `upload/`.
- Пароль администратора по умолчанию `cardadmin` — смените его перед публикацией
  (переменная окружения `ADMIN_PASSWORD`).
- Документы в `data_store/data/` — публичные нормативные акты и материалы; при
  публикации убедитесь, что у вас есть право их распространять.
- Секреты хранятся в `env.py`, который не публикуется (см. `.gitignore`).
- Если `registry.ollama.ai` недоступен из вашей сети, `ollama pull` падает с
  `TLS handshake timeout`. В этом случае базовую модель нужно получить другим
  способом: через прокси/VPN либо импортом локального `.gguf`. `setup.bat`
  учитывает это — пропускает pull, если модель уже установлена, и вместо ошибки
  выводит предупреждение. То же касается Hugging Face: если сайт недоступен,
  используйте зеркало `set HF_ENDPOINT=https://hf-mirror.com`.
