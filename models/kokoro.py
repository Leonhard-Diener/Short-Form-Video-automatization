import os
import subprocess
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

MODEL_DIR = Path(os.getenv('KOKORO_DIR', r'D:\manga recap\models\kokoro-int8-multi-lang-v1_0'))
VOICE = 7  # af_nova
SPEED = 0.84
VOICE_FILTERS = (
    'equalizer=f=220:t=q:w=1:g=1.5,'
    'equalizer=f=3700:t=q:w=1.5:g=-2.5,'
    'deesser=i=0.25:m=0.35:f=0.5,'
    'highshelf=f=6500:g=-2,'
    'acompressor=threshold=0.08:ratio=1.6:attack=12:release=120'
)


def filter_voice(samples, sample_rate):
    result = subprocess.run(
        ['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(sample_rate), '-ac', '1',
         '-i', 'pipe:0', '-af', VOICE_FILTERS, '-f', 'f32le', 'pipe:1'],
        input=samples.astype('<f4').tobytes(), capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f'Voice filtering failed: {result.stderr.decode(errors="replace")}')
    filtered = np.frombuffer(result.stdout, dtype='<f4')
    if filtered.size != samples.size or not filtered.any() or not np.isfinite(filtered).all():
        raise RuntimeError('FFmpeg returned invalid voice audio.')
    # Match the original RMS level while keeping peaks below clipping.
    gain = np.sqrt(np.mean(samples ** 2) / np.mean(filtered ** 2))
    return filtered * min(gain, 0.95 / np.max(np.abs(filtered)))


def load_voice():
    for name in ('model.int8.onnx', 'voices.bin', 'tokens.txt', 'espeak-ng-data'):
        if not (MODEL_DIR / name).exists():
            raise FileNotFoundError(f'Missing {name}. Set KOKORO_DIR to the Kokoro v1.0 model directory.')
    kokoro = sherpa_onnx.OfflineTtsKokoroModelConfig(
        model=str(MODEL_DIR / 'model.int8.onnx'), voices=str(MODEL_DIR / 'voices.bin'),
        tokens=str(MODEL_DIR / 'tokens.txt'), data_dir=str(MODEL_DIR / 'espeak-ng-data'),
        # Use eSpeak directly: the bundled English lexicon silently drops unknown words.
        lang='en-us',
    )
    model = sherpa_onnx.OfflineTtsModelConfig(kokoro=kokoro, num_threads=4)
    return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model))


def synthesize(script):
    text = script.read_text(encoding='utf-8-sig').strip()
    if not text:
        raise ValueError('The script is empty.')
    output = Path(__file__).resolve().parents[1] / 'data' / 'audio' / script.with_suffix('.wav').name
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f'Audio already exists: {output}')
    print('Generating English voiceover with Kokoro...', flush=True)
    audio = load_voice().generate(text, sid=VOICE, speed=SPEED)
    samples = np.asarray(audio.samples)
    if not samples.any() or not np.isfinite(samples).all():
        raise RuntimeError('Kokoro returned invalid audio.')
    samples = filter_voice(samples, audio.sample_rate)
    with output.open('xb') as file, wave.open(file, 'wb') as wav:
        wav.setparams((1, 2, audio.sample_rate, 0, 'NONE', 'not compressed'))
        wav.writeframes((samples.clip(-1, 1) * 32767).astype('<i2').tobytes())
    print(f'Voiceover: {output} ({len(samples) / audio.sample_rate:.1f}s)')
    return output
