# Пример файла с секретами.
# Скопируйте его в env.py и вставьте свой ключ GigaChat:
#     copy env.example.py env.py
# Файл env.py в репозиторий не попадает (см. .gitignore) — секреты публиковать нельзя.

# Ключ авторизации GigaChat (Authorization key из личного кабинета developers.sber.ru).
# Нужен только для:
#   - обогащения контекста при сборке базы (index.py);
#   - модели GigaChat в Streamlit-версии (chat.py).
# Веб-версии (webapp/) и локальным моделям Qwen ключ не требуется.
domain_credentials = ""
