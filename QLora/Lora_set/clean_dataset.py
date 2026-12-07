import json

input_file = "done_lora_dataset.jsonl"  # Имя вашего файла
output_file = "lora_dataset.jsonl"

with open(input_file, "r", encoding="utf-8") as f_in, open(output_file, "w", encoding="utf-8") as f_out:
    for line in f_in:
        data = json.loads(line)

        # Убираем "Вопрос: " из начала
        if data["instruction"].startswith("Вопрос: "):
            data["instruction"] = data["instruction"][8:]

        # Убираем "Ответ: " из начала
        if data["output"].startswith("Ответ: "):
            data["output"] = data["output"][7:]

        f_out.write(json.dumps(data, ensure_ascii=False) + "\n")

print("✅ Файл очищен! Теперь используйте 'lora_dataset_clean.jsonl' для обучения.")