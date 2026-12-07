# data_store — данные проекта

Здесь лежит всё «тяжёлое» и данные, чтобы корень проекта оставался чистым.

```
data_store/
  data/            — исходные документы по 6 категориям (PDF/TXT)
  chroma_db/       — векторная база ChromaDB (коллекция bank_cards_assistant)
  docstore.json    — словарь «родительских» чанков для Streamlit-версии (chat.py)
  original_code/   — версии index.py и chat.py ДО правок (бэкап)
```

Пути к этим файлам прописаны в:
- `webapp/config.py` (`STORE_DIR`, `CHROMA_DIR`, `DATA_DIR`, `DOCSTORE_PATH`);
- `chat.py` (`./data_store/chroma_db`, `data_store/docstore.json`);
- `index.py` (`data_store/data/...`, `data_store/docstore.json`, `./data_store/chroma_db`).

Пересборка базы (обязательно запускать из корня проекта):

```bat
.venv\Scripts\python.exe index.py
```

`original_code/` — просто архив, запускать оттуда ничего не нужно.
