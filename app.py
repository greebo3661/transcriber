import os
import uuid
import time
import requests
from pathlib import Path
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB

# Конфигурация из .env
ORCHESTRATOR_URL = os.getenv('ORCHESTRATOR_URL')
API_KEY = os.getenv('API_KEY')
LLM_MODEL = os.getenv('LLM_MODEL', 'qwen3-14b')

# Директории
UPLOAD_DIR = Path('uploads')
DOWNLOAD_DIR = Path('downloads')
UPLOAD_DIR.mkdir(exist_ok=True)
DOWNLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'aac', 'wma', 'mp4', 'avi', 'mkv', 'mov'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def call_orchestrator(endpoint, method='GET', **kwargs):
    """Вызов API оркестра с авторизацией"""
    url = f"{ORCHESTRATOR_URL}/{endpoint.lstrip('/')}"
    headers = kwargs.pop('headers', {})
    headers['Authorization'] = f'Bearer {API_KEY}'
    
    try:
        if method == 'GET':
            response = requests.get(url, headers=headers, **kwargs)
        elif method == 'POST':
            response = requests.post(url, headers=headers, **kwargs)
        response.raise_for_status()
        return response
    except requests.RequestException as e:
        app.logger.error(f"Orchestrator error: {e}")
        raise

def wait_for_llm_ready(max_wait=45, poll_interval=3):
    """Ожидание готовности LLM после switch"""
    start_time = time.time()
    
    while time.time() - start_time < max_wait:
        try:
            response = call_orchestrator(
                'v1/chat/completions',
                method='POST',
                json={
                    "model": LLM_MODEL,
                    "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 5
                },
                timeout=10
            )
            
            data = response.json()
            
            # Проверяем что нет ошибки Loading model
            if 'error' not in data:
                app.logger.info("LLM is ready")
                return True
            
        except Exception as e:
            app.logger.info(f"Waiting for LLM... ({e})")
        
        time.sleep(poll_interval)
    
    return False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/status')
def get_status():
    """Получить статус оркестра"""
    try:
        response = call_orchestrator('status')
        return jsonify(response.json())
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/switch/<service>')
def switch_service(service):
    """Переключить сервис"""
    try:
        response = call_orchestrator(f'switch/{service}', method='POST')
        return jsonify(response.json())
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/transcribe', methods=['POST'])
def transcribe():
    """Транскрибация файла"""
    if 'file' not in request.files:
        return jsonify({'error': 'Файл не загружен'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Файл не выбран'}), 400
    
    if not allowed_file(file.filename):
        return jsonify({'error': 'Недопустимый формат файла'}), 400
    
    # Параметры
    service = request.form.get('service', 'whisper-large-v3')
    use_llm = request.form.get('use_llm', 'false') == 'true'
    llm_prompt = request.form.get('llm_prompt', '')
    
    try:
        # Переключаем сервис
        app.logger.info(f"Switching to {service}")
        call_orchestrator(f'switch/{service}', method='POST')
        
        # Готовим файл
        filename = secure_filename(file.filename)
        files_data = {'file': (filename, file.stream, file.content_type)}
        
        app.logger.info(f"Transcribing with {service}")
        
        # Транскрибация через оркестратор
        response = call_orchestrator(
            'api/v1/transcribe',
            method='POST',
            files=files_data,
            timeout=600
        )
        
        result = response.json()
        
        # Результат уже в правильном формате от оркестратора
        transcribed_text = result.get('text')
        
        # LLM анализ (если нужен)
        if use_llm and transcribed_text and llm_prompt:
            app.logger.info(f"Running LLM analysis")
            try:
                llm_result = run_llm_analysis(transcribed_text, llm_prompt)
                result['llm_analysis'] = llm_result
                
                # Сохраняем результат LLM локально
                llm_filename = f"{result.get('task_id', uuid.uuid4())}_llm_analysis.txt"
                llm_path = DOWNLOAD_DIR / llm_filename
                with open(llm_path, 'w', encoding='utf-8') as f:
                    f.write(llm_result)
                
                result['files']['llm'] = f'/download/{llm_filename}'
                
            except Exception as e:
                app.logger.error(f"LLM analysis error: {e}")
                result['llm_error'] = str(e)
        
        return jsonify(result)
        
    except Exception as e:
        app.logger.error(f"Transcription error: {e}")
        return jsonify({'error': str(e)}), 500

def run_llm_analysis(text, user_prompt):
    """LLM анализ"""
    app.logger.info(f"Switching to {LLM_MODEL}")
    call_orchestrator(f'switch/{LLM_MODEL}', method='POST')
    
    # Ждём готовности
    if not wait_for_llm_ready():
        raise Exception("LLM timeout")
    
    messages = [
        {"role": "system", "content": "Ты — помощник для анализа транскрибированного текста. Отвечай чётко и по делу."},
        {"role": "user", "content": f"Текст транскрибации:\n\n{text}\n\nЗадание: {user_prompt}"}
    ]
    
    app.logger.info("Sending LLM request...")
    response = call_orchestrator(
        'v1/chat/completions',
        method='POST',
        json={
            "model": LLM_MODEL,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 4000
        },
        timeout=180
    )
    
    data = response.json()
    
    if 'choices' in data and len(data['choices']) > 0:
        choice = data['choices'][0]
        message = choice.get('message', {})
        
        # Берём content, если пустой — reasoning_content
        content = message.get('content', '').strip()
        if not content:
            content = message.get('reasoning_content', '').strip()
        
        if not content:
            raise Exception(f"LLM вернул пустой ответ: {data}")
        
        return content
    else:
        raise Exception(f"LLM не вернул choices: {data}")

@app.route('/download/<filename>')
def download_file(filename):
    """Скачивание"""
    try:
        file_path = DOWNLOAD_DIR / secure_filename(filename)
        if not file_path.exists():
            return "Файл не найден", 404
        return send_file(file_path, as_attachment=True, download_name=filename)
    except Exception as e:
        app.logger.error(f"Download error: {e}")
        return str(e), 500

if __name__ == '__main__':
    port = int(os.getenv('FLASK_PORT', 5555))
    app.run(host='0.0.0.0', port=port, debug=False)
