# Сборка дообученной модели локально: базовый Qwen2.5-3B + LoRA-адаптер → слияние.
# Результат складывается в QLora/qwen_3b_merged/ (формат Hugging Face, safetensors).
#
# Запуск (из корня проекта):
#     .venv\Scripts\python.exe tools\build_model.py
#
# Потом собрать модель в Ollama:
#     cd QLora
#     ollama create my-qwen-lora -f Modelfile
#
# Если huggingface.co недоступен или медленный, задайте зеркало:
#     set HF_ENDPOINT=https://hf-mirror.com
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "Qwen/Qwen2.5-3B"
ADAPTER = ROOT / "QLora" / "my_lora_adapter_3B_another_Batch"
OUT = ROOT / "QLora" / "qwen_3b_merged"


def main() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    if os.environ.get("HF_ENDPOINT"):
        print("HF_ENDPOINT =", os.environ["HF_ENDPOINT"])

    if not ADAPTER.exists():
        raise SystemExit(f"Не найден LoRA-адаптер: {ADAPTER}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print("Загружаем базовую модель:", BASE_MODEL, "(~6 ГБ, это займёт время)")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16)

    print("Применяем LoRA-адаптер:", ADAPTER.name)
    model = PeftModel.from_pretrained(model, str(ADAPTER))

    print("Сливаем веса...")
    model = model.merge_and_unload()

    OUT.mkdir(parents=True, exist_ok=True)
    print("Сохраняем в:", OUT)
    model.save_pretrained(OUT)
    tokenizer.save_pretrained(OUT)
    print("Готово. Дальше:  cd QLora && ollama create my-qwen-lora -f Modelfile")


if __name__ == "__main__":
    main()
