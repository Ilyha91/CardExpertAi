# Публикация дообученной модели на Hugging Face Hub.
#
# Что нужно заранее:
#   1) аккаунт на huggingface.co и токен с правом write:
#        https://huggingface.co/settings/tokens
#   2) задать токен в переменной окружения:
#        set HF_TOKEN=hf_xxxxxxxx
#   3) доступ к huggingface.co из вашей сети (если сайт блокируется — нужен прокси/VPN).
#
# Запуск из корня проекта:
#     .venv\Scripts\python.exe tools\publish_to_hf.py --repo <логин>/qwen2.5-3b-card-lora
#
# По умолчанию заливается папка QLora/qwen_3b_merged (формат safetensors).
# Чтобы залить ещё и GGUF, добавьте: --gguf QLora\qwen-3b-merged.gguf
# Приватный репозиторий: добавьте: --private
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CARD = """---
base_model: Qwen/Qwen2.5-3B
library_name: transformers
tags: [lora, qwen2.5, rag, russian, banking, chargeback]
license: other
---

# Qwen2.5-3B + LoRA — ассистент по банковским картам

Слитая (base + LoRA) версия модели для доменного RAG-ассистента по банковским
картам, чарджбэкам и правилам платёжных систем.

Использование в Ollama:

1. Скачайте этот репозиторий в папку, например `qwen2.5-3b-card-lora`.
2. Рядом положите файл `Modelfile`:

```
FROM ./qwen2.5-3b-card-lora
PARAMETER temperature 0.1
PARAMETER stop "<|im_end|>"
```

3. Создайте модель:

```bat
ollama create my-qwen-lora -f Modelfile
```

Адаптер обучался на парах «вопрос → ответ» (`QLora/Lora_set/lora_dataset.jsonl`).

Лицензия базовой модели — Qwen Research License (для 3B — некоммерческая);
проверьте условия перед использованием.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Загрузка дообученной модели на Hugging Face Hub")
    ap.add_argument("--repo", required=True, help="например: Ilyha91/qwen2.5-3b-card-lora")
    ap.add_argument("--folder", default=str(ROOT / "QLora" / "qwen_3b_merged"), help="папка с safetensors-моделью")
    ap.add_argument("--gguf", default="", help="путь к .gguf (необязательно)")
    ap.add_argument("--private", action="store_true", help="создать приватный репозиторий")
    args = ap.parse_args()

    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit(
            "Не задан токен. Создайте его на https://huggingface.co/settings/tokens (право write)\n"
            "и выполните:  set HF_TOKEN=hf_xxxxxxxx"
        )

    folder = Path(args.folder)
    if not (folder / "model.safetensors").exists():
        raise SystemExit(f"В {folder} нет model.safetensors. Соберите модель: tools\\build_model.py")

    from huggingface_hub import HfApi

    api = HfApi(token=token)
    print("Создаём репозиторий:", args.repo)
    api.create_repo(repo_id=args.repo, repo_type="model", private=args.private, exist_ok=True)

    card_path = folder / "README.md"
    if not card_path.exists():
        card_path.write_text(CARD, encoding="utf-8")

    print("Загружаем папку:", folder, "(может занять долго)")
    api.upload_folder(folder_path=str(folder), repo_id=args.repo, repo_type="model")

    if args.gguf:
        gguf = Path(args.gguf)
        print("Загружаем GGUF:", gguf)
        api.upload_file(
            path_or_fileobj=str(gguf), path_in_repo=gguf.name,
            repo_id=args.repo, repo_type="model",
        )

    print("Готово:", f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
