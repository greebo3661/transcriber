import os
import uuid
import time
import requests
import smtplib
from pathlib import Path
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.application import MIMEApplication
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY')
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

ORCHESTRATOR_URL = os.getenv('ORCHESTRATOR_URL')
API_KEY = os.getenv('API_KEY')
LLM_MODEL = os.getenv('LLM_MODEL', 'qwen3-14b')

SMTP_HOST = os.getenv('SMTP_HOST')
SMTP_PORT = int(os.getenv('SMTP_PORT', 587)) if os.getenv('SMTP_PORT') else None
SMTP_USER = os.getenv('SMTP_USER')
SMTP_PASS = os.getenv('SMTP_PASS')
SMTP_FROM = os.getenv('SMTP_FROM', 'Transcriber <noreply@example.com>')

UPLOAD_DIR = Path('uploads')
DOWNLOAD_DIR = Path('downloads')
UPLOAD_DIR.mkdir(exist_ok=True)
DOWNLOAD_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'aac', 'wma', 'mp4', 'avi', 'mkv', 'mov'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def call_orchestrator(endpoint, method='GET', **kwargs):
    url = f"{ORCHESTRATOR_URL}/{endpoint.lstrip('/')}"
    headers = kwargs.pop('headers', {})
    headers['Authorization'] = f'Bearer {API_KEY}'

    try:
        if method == 'GET':
            response = requests.get(url, headers=headers, **kwargs)
        elif method == 'POST':
            response = requests.post(url, headers=headers, **kwargs)
        else:
            raise ValueError(f"Unsupported method: {method}")
        response.raise_for_status()
        return response
    except requests.RequestException as e:
        app.logger.error(f"Orchestrator error: {e}")
        raise


def send_email(to_email, subject, body, attachments=None):
    if not SMTP_HOST or not SMTP_USER or not to_email:
        return False

    try:
        msg = MIMEMultipart()
        msg['Subject'] = subject
        msg['From'] = SMTP_FROM
        msg['To'] = to_email
        msg.attach(MIMEText(body, _charset='utf-8'))

        if attachments:
            for filename, filepath in attachments:
                try:
                    with open(filepath, 'rb') as f:
                        part = MIMEApplication(f.read(), Name=filename)
                    part['Content-Disposition'] = f'attachment; filename="{filename}"'
                    msg.attach(part)
                except Exception as e:
                    app.logger.error(f"Attachment error {filepath}: {e}")

        with smtplib.SMTP(SMTP_HOST, SMTP_PORT) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASS)
            server.sendmail(SMTP_FROM, [to_email], msg.as_string())

        app.logger.info(f"Email sent to {to_email}")
        return True
    except Exception as e:
        app.logger.error(f"Email error: {e}")
        return False


def wait_for_llm_ready(max_wait=45, poll_interval=3):
    start_time = time.time()
    while time.time() - start_time < max_wait:
        try:
            response = call_orchestrator(
                'v1/chat/completions',
                method='POST',
                json={"model": LLM_MODEL, "messages": [{"role": "user", "content": "hi"}], "max_tokens": 5},
                timeout=10
            )
            data = response.json()
            if 'error' not in data:
                return True
        except Exception as e:
            app.logger.info(f"Waiting for LLM... ({e})")
        time.sleep(poll_interval)
    return False


def download_from_orchestrator(file_url: str) -> Path:
    """
    Качает файл с оркестра во внутренний DOWNLOAD_DIR и возвращает локальный путь.
    Ожидает URL вида /api/v1/dl/<filename>.
    """
    # выдираем только путь от /api/...
    url = f"{ORCHESTRATOR_URL}/{file_url.lstrip('/')}"
    local_filename = file_url.split('/')[-1]
    local_path = DOWNLOAD_DIR / local_filename

    # если уже скачали раньше — не трогаем
    if local_path.exists():
        return local_path

    headers = {'Authorization': f'Bearer {API_KEY}'}
    resp = requests.get(url, headers=headers, stream=True, timeout=300)
    resp.raise_for_status()

    with open(local_path, 'wb') as f:
        for chunk in resp.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)

    return local_path


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/status')
def get_status():
    try:
        response = call_orchestrator('status')
        return jsonify(response.json())
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/switch/<service>')
def switch_service(service):
    try:
        response = call_orchestrator(f'switch/{service}', method='POST')
        return jsonify(response.json())
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/transcribe', methods=['POST'])
def transcribe():
    if 'file' not in request.files:
        return jsonify({'error': 'File not uploaded'}), 400

    file = request.files['file']
    if not file.filename or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file'}), 400

    service = request.form.get('service', 'whisper-large-v3')
    use_llm = request.form.get('use_llm', 'false') == 'true'
    llm_prompt = request.form.get('llm_prompt', '')
    email = request.form.get('email', '').strip()

    try:
        app.logger.info(f"Switching to {service}")
        call_orchestrator(f'switch/{service}', method='POST')

        filename = secure_filename(file.filename)
        files_data = {'file': (filename, file.stream, file.content_type)}

        app.logger.info(f"Transcribing with {service}")
        response = call_orchestrator('api/v1/transcribe', method='POST', files=files_data, timeout=600)
        result = response.json()

        transcribed_text = result.get('text')

        # --- Качаем и нормализуем файлы от оркестра ---
        raw_files = result.get('files') if isinstance(result.get('files'), dict) else {}
        normalized_files = {}
        for file_type, file_url in raw_files.items():
            try:
                local_path = download_from_orchestrator(file_url)
                normalized_files[file_type] = f'/download/{local_path.name}'
            except Exception as e:
                app.logger.error(f"Failed to download {file_type} from orchestrator ({file_url}): {e}")
        result['files'] = normalized_files

        # --- LLM анализ ---
        if use_llm and transcribed_text and llm_prompt:
            try:
                call_orchestrator(f'switch/{LLM_MODEL}', method='POST')
                if not wait_for_llm_ready():
                    raise Exception("LLM timeout")

                llm_response = call_orchestrator(
                    'v1/chat/completions',
                    method='POST',
                    json={
                        "model": LLM_MODEL,
                        "messages": [
                            {"role": "system", "content": "Анализируй транскрибированный текст."},
                            {"role": "user", "content": f"Текст:\n\n{transcribed_text}\n\nЗадание: {llm_prompt}"}
                        ],
                        "temperature": 0.7,
                        "max_tokens": 4000
                    },
                    timeout=180
                )

                llm_data = llm_response.json()
                if 'choices' in llm_data and len(llm_data['choices']) > 0:
                    llm_analysis = llm_data['choices'][0].get('message', {}).get('content', '')
                    if llm_analysis:
                        result['llm_analysis'] = llm_analysis
                        llm_filename = f"{result.get('task_id', uuid.uuid4())}_llm_analysis.txt"
                        llm_path = DOWNLOAD_DIR / llm_filename
                        with open(llm_path, 'w', encoding='utf-8') as f:
                            f.write(llm_analysis)
                        result['files']['llm'] = f'/download/{llm_filename}'
            except Exception as e:
                app.logger.error(f"LLM error: {e}")
                result['llm_error'] = str(e)

        # --- Почта ---
        if email:
            attachments = []

            # txt/json от оркестра + llm
            if 'files' in result and isinstance(result['files'], dict):
                for file_type, file_url in result['files'].items():
                    if '/download/' in file_url:
                        local_filename = file_url.split('/')[-1]
                        local_path = DOWNLOAD_DIR / local_filename
                        if local_path.exists():
                            attachments.append((local_filename, str(local_path)))
                        else:
                            app.logger.warning(f"Attachment path not found: {local_path}")

            email_body = f"""📄 Файл: {result.get('filename', 'N/A')}
⏱️ Длительность: {result.get('duration', 'N/A')} сек
🚀 Время обработки: {result.get('processing_time', 'N/A')} сек
🌍 Язык: {result.get('language', 'N/A')}

📝 Текст:

{transcribed_text or 'N/A'}"""

            if result.get('llm_analysis'):
                email_body += f"\n\n🤖 Анализ LLM:\n\n{result['llm_analysis']}"

            if send_email(email, f"Транскрибация: {result.get('filename')}", email_body, attachments):
                result['email_sent'] = True
            else:
                result['email_error'] = 'Failed to send email'

        return jsonify(result)
    except Exception as e:
        app.logger.error(f"Transcription error: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/download/<filename>')
def download_file(filename):
    try:
        file_path = DOWNLOAD_DIR / secure_filename(filename)
        if not file_path.exists():
            return "File not found", 404
        return send_file(file_path, as_attachment=True, download_name=filename)
    except Exception as e:
        return str(e), 500


if __name__ == '__main__':
    port = int(os.getenv('FLASK_PORT', 5555))
    app.run(host='0.0.0.0', port=port, debug=False)
