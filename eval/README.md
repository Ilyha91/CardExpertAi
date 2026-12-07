# eval — оценка качества RAG

Измеряем качество **поиска (retrieval)** на «золотом наборе» вопросов и
сравниваем режимы: только векторы / только BM25 / полный гибрид с реранкером.

## Файлы

```
eval/
  golden.example.jsonl — пример набора (30 вопросов + 8 «ловушек»). Скопируйте в golden.jsonl и отредактируйте.
  run_eval.py          — скрипт оценки (Recall@k, Precision@k, MRR, Hit Rate).
  README.md            — этот файл.
```

## Быстрый старт

```bat
cd C:\Users\prost\PycharmProjects\LLM_domain_agent

REM 1) подготовить свой набор
copy eval\golden.example.jsonl eval\golden.jsonl

REM 2) проверить набор без загрузки моделей (быстро)
.venv\Scripts\python.exe eval\run_eval.py --dry-run

REM 3) проверить, что формулы считаются правильно (без моделей)
.venv\Scripts\python.exe eval\run_eval.py --selftest

REM 4) полный прогон (загрузит эмбеддер, Chroma и реранкер — это не быстро)
.venv\Scripts\python.exe eval\run_eval.py
.venv\Scripts\python.exe eval\run_eval.py --k 5 --modes full,vector,bm25 --verbose
```

Перед полным прогоном убедитесь, что база `data_store/chroma_db` собрана
(`index.py`) и модели скачаны (эмбеддер `deepvk/USER-bge-m3`, реранкер
`BAAI/bge-reranker-base`).

## Формат строки golden.jsonl

```json
{"question": "Как отменить подписку и вернуть списанные деньги?",
 "expected_sources": ["money_return.pdf"],
 "answerable": true,
 "expected_answer_keywords": ["возврат", "заявление"]}
```

- `question` — вопрос пользователя;
- `expected_sources` — имена файлов (совпадают с `metadata["source"]` в базе),
  которые должны попасть в топ; для «ловушек» — пустой список;
- `answerable` — `false` для вопросов, ответа на которые в базе быть не должно
  (тест на честный отказ «Информация не найдена»);
- `expected_answer_keywords` — обязательные слова в ответе (для будущей оценки
  генерации; на retrieval-метрики не влияет).

## Метрики

| Метрика | Что показывает | Хорошо |
| --- | --- | --- |
| **Recall@k** | доля эталонных источников, попавших в топ-k | ≥ 0.9 |
| **Precision@k** | доля релевантных среди топ-k | чем выше |
| **MRR** | 1/позиция первого правильного источника | ближе к 1 |
| **Hit Rate** | доля вопросов, где найден хотя бы один эталон | ≥ 0.9 |

## Как доказать «улучшение» (A/B)

Заполните таблицу по одному и тому же набору — это и есть аблация:

| Версия | Recall@5 | MRR | HitRate |
| --- | --- | --- | --- |
| vector (только векторы) | | | |
| bm25 (только лексика) | | | |
| full (гибрид + реранкер) | | | |

Дальше сюда же добавляются строки «+ морфология в BM25», «+ RRF» и т.п. —
и видно, сколько процентов даёт каждое улучшение.

## Важно

`golden.example.jsonl` — заготовка: `expected_sources` проставлены по смыслу
имён файлов и **требуют проверки** под реальное содержимое документов.
