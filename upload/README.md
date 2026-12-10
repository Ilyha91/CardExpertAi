# upload — сюда кладётся готовая дообученная модель

Папка для **готовой модели**, которую нужно подключить к проекту. В git она не
попадает (кроме этого файла).

> **Не путать с `uploads/`** — там веб-приложение держит временные файлы
> загрузки документов. Модель туда класть **не нужно**: скрипты её оттуда
> не берут, а только подскажут перенести.

## Главное: нужен GGUF

Ollama надёжно принимает только **GGUF**. Импорт папки safetensors в части
сборок падает с `unsupported MLX architecture` — на Windows это тупик. Именно
поэтому при попытке подключить safetensors появляется такая ошибка.

Положите сюда **одно из двух**:

1. **Один GGUF-файл** (рекомендуется), например `upload/qwen-3b-merged.gguf`.
   Это «родной» формат для Ollama — импортируется надёжнее всего.

2. **Модель в формате safetensors** (то, что скачивается с Hugging Face):
   ```
   upload/
     model.safetensors
     config.json
     generation_config.json
     tokenizer.json
     tokenizer_config.json
     chat_template.jinja
   ```
   Можно и подпапкой: `upload/qwen2.5-3b-card-lora/...`
   Импорт safetensors может не сработать (см. «Главное: нужен GGUF» выше).
   Тогда сначала конвертируйте модель в GGUF:
   ```bat
   .venv\Scripts\python.exe tools\convert_to_gguf.py
   ```
   Скрипт скачает конвертер llama.cpp и создаст `upload/model.gguf`.
   Дальше — как в пункте 1.

Затем создайте модель в Ollama:

```bat
create_model.bat
```

Скрипт сам найдёт модель в этой папке, соберёт `Modelfile.upload` и выполнит
`ollama create my-qwen-lora`. Проверка:

```bat
ollama list
```
должна показать `my-qwen-lora`.

После этого приложение использует её как **«Qwen2.5-3B (Fine-Tuned)»**.

> Если `my-qwen-lora` уже есть в `ollama list` — ничего делать не нужно:
> модель уже подключена, папка `upload/` в этом случае не требуется.
