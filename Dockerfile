FROM python:3.10-slim

WORKDIR /app

# Копируем зависимости
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем приложение
COPY . .

# Создаём директории
RUN mkdir -p uploads downloads

# Порт
EXPOSE 5555

CMD ["python", "app.py"]
