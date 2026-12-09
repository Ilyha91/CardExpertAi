# upload — сюда кладётся готовая дообученная модель

Папка для **готовой модели**, которую нужно подключить к проекту. В git она не
попадает (кроме этого файла).

> Не путать с `uploads/` — там веб-приложение держит временные файлы загрузки.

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
   Учтите: импорт safetensors в свежих сборках Ollama бывает капризным
   (например, «unsupported MLX architecture») — тогда лучше взять GGUF.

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
