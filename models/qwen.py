import base64
import io
import json
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

MODELS = Path(r'D:\manga recap\models')
SERVER = MODELS / 'llama.cpp-b12292/llama-server.exe'
MODEL = MODELS / 'Qwen3.5-4B-GGUF/Qwen3.5-4B-Q8_0.gguf'
PROJECTOR = MODEL.with_name('mmproj-F16.gguf')
LOG_DIR = Path(__file__).resolve().parents[1] / 'llama_logs'
THINKING_BUDGET = 256


@contextmanager
def local_server(*, vision=False):
    for path in (SERVER, MODEL, PROJECTOR) if vision else (SERVER, MODEL):
        if not path.is_file():
            raise RuntimeError(f'Missing file: {path}')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    command = [SERVER, '-m', MODEL, '--host', '127.0.0.1', '--port', str(port),
               '-c', '8192', '-np', '1', '--no-warmup',
               '--reasoning-budget', str(THINKING_BUDGET)]
    command.extend(['--mmproj', PROJECTOR, '--no-mmproj-offload', '--image-max-tokens', '768']
                   if vision else ['--no-mmproj'])
    LOG_DIR.mkdir(exist_ok=True)
    for fallback in (False, True):
        with NamedTemporaryFile(dir=LOG_DIR, suffix='.log', delete=False) as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        path = Path(log.name)
        try:
            deadline = time.monotonic() + 120
            while process.poll() is None:
                try:
                    with urlopen(base + '/health', timeout=2):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f'Timed out loading Qwen. See {path}')
                    time.sleep(0.25)
            else:
                lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
                gpu_oom = any('cuda' in line.lower() and ('out of memory' in line.lower()
                              or 'failed to allocate' in line.lower()) for line in lines)
                if gpu_oom and not fallback:
                    print('GPU memory full. Retrying with fewer GPU layers...', flush=True)
                    command.extend(['-ngl', '12', '--no-kv-offload'])
                    continue
                tail = '\n'.join(lines[-10:])
                raise RuntimeError(f'llama-server exited with code {process.returncode}.\n{tail}\nLog: {path}')
            yield base + '/v1/chat/completions'
            return
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def post(url, body):
    request = Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except (OSError, ValueError) as error:
        raise RuntimeError(f'{url}: {error}') from error


def qwen(endpoint, task, *, thinking=False, schema=None, image=None, **data):
    content = json.dumps(data, ensure_ascii=False)
    if image is not None:
        buffer = io.BytesIO()
        image.save(buffer, 'PNG')
        url = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
        content = [{'type': 'image_url', 'image_url': {'url': url}}, {'type': 'text', 'text': content}]
    response_format = {'type': 'json_object'}
    if schema is not None:
        response_format = {'type': 'json_schema', 'json_schema': {'name': 'result', 'schema': schema}}
    response = post(endpoint, {
        'stream': False,
        'temperature': 0.45,
        'chat_template_kwargs': {'enable_thinking': thinking},
        'response_format': response_format,
        'max_tokens': 768 + (THINKING_BUDGET if thinking else 0),
        'messages': [
            {'role': 'system', 'content': task},
            {'role': 'user', 'content': content},
        ],
    })
    try:
        result = json.loads(response['choices'][0]['message']['content'])
        if isinstance(result, dict):
            return result
    except (KeyError, IndexError, TypeError, ValueError):
        pass
    raise RuntimeError('Qwen returned an invalid response. Try again.')
