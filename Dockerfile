# Використання офіційного Python образу
FROM python:3.10-slim

# Встановлення робочої директорії
WORKDIR /app

# Копіювання файлу залежностей
COPY requirements.txt .

# Встановлення залежностей
RUN pip install --no-cache-dir -r requirements.txt

# Копіювання коду програми
COPY svm_classifier.py .

# Створення директорії для результатів
RUN mkdir -p /app/output

# Команда для запуску програми
CMD ["python", "svm_classifier.py"]

