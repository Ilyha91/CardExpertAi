# Оценка качества поиска (retrieval) RAG-ассистента по банковским картам.
#
# Считает Recall@k, Precision@k, MRR и Hit Rate на «золотом наборе» вопросов из
# eval/golden.jsonl и сравнивает режимы поиска:
#   - vector — только векторный поиск (Chroma);
#   - bm25   — только BM25 (лексический);
#   - full   — полный пайплайн (гибрид BM25+вектор + реранкер), как в webapp/engine.py.
#
# Запуск из корня проекта:
#     .venv\\Scripts\\python.exe eval\\run_eval.py
#     .venv\\Scripts\\python.exe eval\\run_eval.py --k 5 --modes full,vector,bm25
#     .venv\\Scripts\\python.exe eval\\run_eval.py --verbose      # по каждому вопросу
#     .venv\\Scripts\\python.exe eval\\run_eval.py --dry-run      # проверить набор, без моделей
#     .venv\\Scripts\\python.exe eval\\run_eval.py --selftest     # проверить формулы, без моделей
#
# Формат строки golden.jsonl (JSON Lines, пустые строки и строки с '#' игнорируются):
#     {"question": "...", "expected_sources": ["file.pdf"], "answerable": true,
#      "expected_answer_keywords": ["..."]}
#
# Если golden.jsonl нет, скрипт возьмёт golden.example.jsonl — скопируйте его в
# golden.jsonl и замените вопросы на свои.
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Кириллица в консоли Windows
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

DEFAULT_GOLDEN = ROOT / "eval" / "golden.jsonl"
EXAMPLE_GOLDEN = ROOT / "eval" / "golden.example.jsonl"


def load_golden(path: Path) -> list[dict]:
    # Читает golden-набор (JSONL) в список словарей.
    items: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"Ошибка JSON в {path}:{ln}: {e}")
            obj.setdefault("answerable", True)
            obj.setdefault("expected_sources", [])
            items.append(obj)
    return items


def unique_sources(docs) -> list[str]:
    # Уникальные имена источников в порядке появления (для Recall/Precision/MRR).
    seen: set[str] = set()
    out: list[str] = []
    for d in docs:
        src = (getattr(d, "metadata", None) or {}).get("source", "")
        if src and src not in seen:
            seen.add(src)
            out.append(src)
    return out


def eval_question(found_sources: list[str], expected: list[str], k: int) -> dict:
    # Считает метрики для одного вопроса.
    expected_set = set(expected)
    top = found_sources[:k]
    hits = [s for s in top if s in expected_set]
    recall = len(set(hits)) / len(expected_set) if expected_set else 0.0
    precision = len(set(hits)) / len(top) if top else 0.0
    rr = 0.0
    for i, s in enumerate(top):
        if s in expected_set:
            rr = 1.0 / (i + 1)
            break
    return {"hit": bool(hits), "recall": recall, "precision": precision, "rr": rr}


def aggregate(rows: list[dict]) -> dict:
    # Усредняет метрики по всем вопросам.
    n = len(rows)
    if not n:
        return {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "hit_rate": 0.0}
    return {
        "recall": sum(r["recall"] for r in rows) / n,
        "precision": sum(r["precision"] for r in rows) / n,
        "mrr": sum(r["rr"] for r in rows) / n,
        "hit_rate": sum(1 for r in rows if r["hit"]) / n,
    }


def build_retrievers(engine, modes: set, k: int) -> dict:
    # Возвращает {имя_режима: функция(вопрос) -> список Document}.
    from langchain_core.documents import Document

    fns: dict = {}
    if "vector" in modes:
        vs_retr = engine.vectorstore.as_retriever(search_kwargs={"k": k})
        fns["vector"] = lambda q: vs_retr.invoke(q)
    if "bm25" in modes:
        from webapp.engine import FastBM25Retriever

        data = engine.vectorstore.get()
        docs = [
            Document(page_content=t, metadata=m)
            for t, m in zip(data.get("documents") or [], data.get("metadatas") or [])
        ]
        bm25 = FastBM25Retriever(docs, k=k)
        fns["bm25"] = lambda q: bm25.invoke(q)
    if "full" in modes:
        fns["full"] = lambda q: engine.retrieve(q)
    return fns


def _selftest_retriever(items: list):
    # Фиктивный ретривер: на каждый отвечаемый вопрос возвращает ВСЕ эталонные источники.
    from langchain_core.documents import Document

    mapping = {
        it["question"]: it.get("expected_sources", [])
        for it in items
        if it.get("answerable", True)
    }

    def fn(q):
        return [Document(page_content="…", metadata={"source": s}) for s in mapping.get(q, [])]

    return fn


def run(items: list, retriever_fns: dict, k: int, verbose: bool):
    # Прогоняет набор через все режимы и собирает метрики.
    results = {name: {"rows": [], "traps": 0, "trap_returned": 0} for name in retriever_fns}
    answerable = [it for it in items if it.get("answerable", True)]
    traps = [it for it in items if not it.get("answerable", True)]

    for it in answerable:
        expected = it.get("expected_sources", [])
        for name, fn in retriever_fns.items():
            try:
                docs = fn(it["question"])
            except Exception as e:  # noqa: BLE001
                print(f"  ! [{name}] ошибка на «{it['question'][:45]}…»: {e}")
                docs = []
            m = eval_question(unique_sources(docs), expected, k)
            m["question"] = it["question"]
            results[name]["rows"].append(m)
            if verbose:
                flag = "OK " if m["hit"] else "MISS"
                print(f"  [{name:<6}] {flag} recall={m['recall']:.2f} rr={m['rr']:.2f} | {it['question'][:60]}")

    for it in traps:
        for name, fn in retriever_fns.items():
            try:
                found = unique_sources(fn(it["question"]))
            except Exception:  # noqa: BLE001
                found = []
            results[name]["traps"] += 1
            if found:
                results[name]["trap_returned"] += 1

    return results, len(answerable), len(traps)


def print_report(results: dict, n_answer: int, n_trap: int, k: int) -> None:
    print(f"\nЗолотой набор: {n_answer} отвечаемых вопросов, {n_trap} «ловушек». k = {k}\n")
    header = (f"{'режим':<10}{'Recall@' + str(k):>12}{'Precision@' + str(k):>14}"
              f"{'MRR':>8}{'HitRate':>10}")
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        a = aggregate(r["rows"])
        print(f"{name:<10}{a['recall']:>12.3f}{a['precision']:>14.3f}"
              f"{a['mrr']:>8.3f}{a['hit_rate']:>10.3f}")
    print()
    for name, r in results.items():
        if r["traps"]:
            print(f"«Ловушки» [{name}]: поиск вернул фрагменты в "
                  f"{r['trap_returned']}/{r['traps']} случаях "
                  f"(для генерации — это тест на честный отказ «Информация не найдена»).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Оценка retrieval-качества RAG-ассистента")
    ap.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN, help="путь к golden.jsonl")
    ap.add_argument("--k", type=int, default=5, help="глубина выдачи для метрик (по умолчанию 5)")
    ap.add_argument("--modes", default="full,vector,bm25", help="через запятую: full,vector,bm25")
    ap.add_argument("--verbose", action="store_true", help="печатать результат по каждому вопросу")
    ap.add_argument("--dry-run", action="store_true", help="только проверить набор, без моделей")
    ap.add_argument("--selftest", action="store_true", help="проверить формулы на фиктивном ретривере")
    args = ap.parse_args()

    golden = args.golden
    if not golden.exists():
        if EXAMPLE_GOLDEN.exists():
            print(f"! {golden} не найден — использую пример {EXAMPLE_GOLDEN.name}.")
            print("  Скопируйте его в golden.jsonl и заполните своими вопросами.\n")
            golden = EXAMPLE_GOLDEN
        else:
            raise SystemExit(f"Не найден файл золотого набора: {golden}")

    items = load_golden(golden)
    answerable = [it for it in items if it.get("answerable", True)]
    traps = [it for it in items if not it.get("answerable", True)]
    print(f"Файл: {golden}")
    print(f"Загружено вопросов: {len(items)} (отвечаемых: {len(answerable)}, ловушек: {len(traps)})")

    if args.dry_run:
        for it in items:
            if it.get("answerable", True):
                mark = "OK " if it.get("expected_sources") else "?? "
            else:
                mark = "TRAP"
            print(f"  {mark} {it['question']}")
        print("\n--dry-run: набор корректен, модели не загружались.")
        return

    modes = {m.strip() for m in args.modes.split(",") if m.strip()}

    if args.selftest:
        results, na, nt = run(items, {"selftest": _selftest_retriever(items)}, args.k, args.verbose)
        print_report(results, na, nt, args.k)
        agg = aggregate(results["selftest"]["rows"])
        assert agg["hit_rate"] == 1.0, "selftest: Hit Rate должен быть 1.0"
        assert abs(agg["mrr"] - 1.0) < 1e-9, "selftest: MRR должен быть 1.0"
        assert abs(agg["recall"] - 1.0) < 1e-9, "selftest: Recall должен быть 1.0"
        print("selftest пройден: формулы считаются корректно.")
        return

    from webapp.engine import RAGEngine

    print("Загрузка движка (эмбеддер, Chroma, реранкер)… это может занять время.")
    engine = RAGEngine()
    retriever_fns = build_retrievers(engine, modes, args.k)
    print(f"Режимы: {', '.join(retriever_fns) or '(нет)'}")
    results, na, nt = run(items, retriever_fns, args.k, args.verbose)
    print_report(results, na, nt, args.k)


if __name__ == "__main__":
    main()
