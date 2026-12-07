import json
import re

with open("documentation.txt", "r", encoding="utf-8") as f:
    content = f.read()

dataset = []

# Разделяем текст по маркеру "Вопрос X:"
blocks = re.split(r'(?=Вопрос \d+:)', content)

for block in blocks:
    block = block.strip()
    if not block:
        continue

    # Ищем вопрос и ответ
    q_match = re.search(r'Вопрос \d+:\s*(.*)', block)
    a_match = re.search(r'Идеальный ответ:\s*(.*)', block, re.DOTALL)

    if q_match and a_match:
        question = q_match.group(1).strip()
        # Убираем переносы строк внутри ответа
        answer = a_match.group(1).strip().replace('\n', ' ')

        dataset.append({
            "instruction": question,
            "input": "",
            "output": answer
        })

# Записываем в JSONL
with open("lora_dataset.jsonl", "w", encoding="utf-8") as f:
    for item in dataset:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"✅ Успешно создано {len(dataset)} пар для обучения!")