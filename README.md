# Transcriber Web Interface

<img width="743" height="824" alt="image" src="https://github.com/user-attachments/assets/9a03cb37-1380-4190-a236-662fa6640e0e" />


Веб-интерфейс для транскрибации аудио/видео с поддержкой:
- **Whisper Large v3** (универсальный, многоязычный)
- **GigaAM** (русский, с диаризацией)
- **LLM анализ** транскрибированного текста

## Установка

1. Клонируйте репозиторий:
```bash
git clone https://github.com/greebo3661/transcriber.git
cd transcriber
```

2. Создайте `.env` из примера:
```bash
cp .env.example .env
nano .env  # заполните настройки
```

3. Запустите через Docker:
```bash
docker compose up -d --build
```

4. Откройте в браузере: `http://localhost:5555`

## Конфигурация

Настройки в `.env`:

- `ORCHESTRATOR_URL` - URL оркестра LLM (например `http://192.168.1.100:8000`)
- `API_KEY` - ключ API для оркестра
- `FLASK_SECRET_KEY` - секретный ключ Flask (генерируйте случайный)
- `FLASK_PORT` - порт веб-интерфейса (по умолчанию 5555)
- `LLM_MODEL` - модель для анализа текста (по умолчанию `qwen3-14b`)

## Возможности

### Транскрибация
- Поддержка форматов: WAV, MP3, OGG, FLAC, M4A, AAC, WMA, MP4, AVI, MKV, MOV
- Whisper: автодетект языка, VAD фильтр, диаризация, word-level timestamps
- GigaAM: автоматическая диаризация для русского языка

### LLM Анализ
- Кастомный промпт для анализа транскрибации
- Сохранение промпта в localStorage
- Скачивание результатов в TXT

## Технологии

- **Backend**: Flask, Python 3.10
- **Frontend**: Vanilla JS, CSS
- **Deploy**: Docker, Docker Compose

## Лицензия

MIT
