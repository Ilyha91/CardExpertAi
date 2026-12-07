# Web-интерфейс ассистента (FastAPI вместо Streamlit).
#
# Если модели Hugging Face уже лежат в кэше, включаем offline-режим: иначе
# библиотека лезет на huggingface.co проверять ревизию и может «зависнуть»,
# когда доступ к сайту закрыт или очень медленный.
import os
from pathlib import Path

_HF_MODELS = ("models--deepvk--USER-bge-m3", "models--BAAI--bge-reranker-base")


def _enable_hf_offline_if_cached() -> None:
    hub = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")) / "hub"
    if all((hub / name).exists() for name in _HF_MODELS):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


_enable_hf_offline_if_cached()
