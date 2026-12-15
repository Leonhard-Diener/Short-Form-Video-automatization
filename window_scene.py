"""Generate a travelling interior shot with a spoken interruption."""
import argparse
import json
import subprocess
import wave
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np
import sherpa_onnx
from PIL import Image, ImageOps

from animate_scene import FPS, SIZE, TEXT, draw, export_video, fields, place_speaker, standing_layer
from models.qwen import MODELS, local_server, qwen
from speaker import mouth_track


VOICES = {'Thorsten': 'thorsten-high', 'Ramona': 'ramona-low', 'Kerstin': 'kerstin-low'}
VOICE = dict(enum=list(VOICES))
SCRIPT = fields(interior=TEXT, scenery=TEXT, host_voice=VOICE, pa_voice=VOICE)
TASK = '''Plan a fictional short video based on the request. Return JSON.
Use only the location and operator specified by the user. Do not infer either from language.
interior: English image prompt describing the empty passenger compartment and colors,
seen straight on from inside. Include a large side window, empty floor to stand on.
scenery: English landscape image prompt, distant landmarks and nearby scenery only.
Cast distinct voices appropriate to each role. Thorsten is male; Ramona and Kerstin are female.'''


def write_dialogue(endpoint, plan):
    lines = fields(opening=TEXT, announcement=TEXT, reaction=TEXT)
    edited = qwen(endpoint, '''Schreibe einen kurzen, fiktiven Dialog in natürlichem Deutsch.
opening: Der stehende Sprecher redet direkt zur Kamera. Genau zwei kurze Sätze, maximal 24 Wörter.
Nenne das Verkehrsmittel und bei Verspätung die Wartezeit in Minuten. Die Fahrt läuft noch. Kein Hallo.
Erfinde keinen Orts- oder Firmennamen. Die Sprache bestimmt nicht den Schauplatz.
announcement: Eine höfliche Lautsprecherdurchsage mit Anrede nennt den Grund für den Halt.
reaction: Ein ironischer Satz, höchstens acht Wörter. Keine Wiederholung der Dauer.
Nur gesprochener Text, keine Regieanweisungen. Zahlen als Wörter. Halte dich an den Auftrag.''',
                  schema=lines, thinking=True, auftrag=plan['description'])
    if not all(isinstance(edited.get(key), str) and edited[key].strip() for key in lines['required']):
        raise ValueError('Unvollständiger Dialog von Qwen')
    plan.update(edited)


def plan_window(endpoint, description):
    plan = qwen(endpoint, TASK, schema=SCRIPT, thinking=True, request=description)
    if plan['host_voice'] == plan['pa_voice']:
        other = [name for name in VOICES if name != plan['host_voice']]
        choice = qwen(endpoint, 'Choose a different voice for the public announcement.',
                      schema=fields(voice=dict(enum=other)), scene=description)
        plan['pa_voice'] = choice['voice']
    plan['description'] = description
    write_dialogue(endpoint, plan)
    if plan['host_voice'] == plan['pa_voice']:
        raise ValueError('Die beiden Rollen brauchen unterschiedliche Stimmen.')
    return plan


def generate(folder, plan):
    (folder / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf8')
    draw('Portrait format. Inside view, straight on. ' + plan['interior'] +
         ' One very large rectangular window with a dark frame on the right half.'
         ' The entire glass pane is flat solid vivid chroma magenta #FF00FF. '
         'Nothing visible through it. No pink elsewhere. Open floor, no people, no text.',
         folder / 'interior.png', (576, 1024))
    draw('Wide panoramic view outdoors, ' + plan['scenery'] +
         ' Continuous countryside from edge to edge, level horizon. No frame or window.',
         folder / 'scenery.png', (1024, 576))
    finish(folder, plan)


RATE = 24000


def voice(name, text, pa=False):
    root = MODELS / f'vits-piper-de_DE-{VOICES[name]}'
    config = sherpa_onnx.OfflineTtsVitsModelConfig(
        model=str(next(root.glob('*.onnx'))), tokens=str(root / 'tokens.txt'),
        data_dir=str(root / 'espeak-ng-data'))
    model = sherpa_onnx.OfflineTtsModelConfig(vits=config, num_threads=4)
    engine = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=model))
    audio = engine.generate(text, speed=1.0 if pa else 1.06)
    filters = 'highpass=f=340,lowpass=f=3500,aecho=0.85:0.8:55:0.18' if pa else 'highpass=f=75'
    result = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'f32le', '-ar', str(audio.sample_rate),
                             '-i', '-', '-af', filters, '-ar', str(RATE), '-f', 'f32le', '-'],
                            input=np.asarray(audio.samples, dtype='<f4').tobytes(),
                            stdout=subprocess.PIPE, check=True)
    samples = np.frombuffer(result.stdout, dtype='<f4')
    if not samples.any() or not np.isfinite(samples).all():
        raise ValueError(f'Keine gültige Sprachaufnahme für {name}')
    return samples * min(.9 / np.max(abs(samples)), .12 / np.sqrt(np.mean(samples**2)))


def save_voice(output, track):
    with wave.open(str(output), 'wb') as wav:
        wav.setparams((1, 2, RATE, 0, 'NONE', ''))
        wav.writeframes((track * 32767).astype('<i2').tobytes())


def dialogue(folder, plan):
    opening = voice(plan['host_voice'], plan['opening'])
    announcement = voice(plan['pa_voice'], plan['announcement'], pa=True)
    reaction = voice(plan['host_voice'], plan['reaction'])
    pause = np.zeros(RATE // 2)
    start = len(opening) + len(pause)
    end = start + len(announcement)
    track = np.concatenate([opening, pause, announcement, pause, reaction, pause])
    output = folder / 'dialogue.wav'
    save_voice(output, track)
    speech = mouth_track(output, FPS)
    speech[start * FPS // RATE : end * FPS // RATE + 1] = 0
    return output, speech, start / RATE


def pane_mask(interior):
    r, g, b = np.asarray(interior, dtype=np.int16).transpose(2, 0, 1)
    mask = (np.minimum(r, b) - g > 40).astype('uint8')
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    ids = np.flatnonzero(stats[:, 4] > mask.size * .025)
    ids = ids[ids != 0]
    if not len(ids):
        raise ValueError('Kein freistellbares Fenster im Innenraum gefunden.')
    panes = np.isin(labels, ids).astype('uint8') * 255
    return Image.fromarray(cv2.dilate(panes, np.ones((3, 3), np.uint8)))


def travel(t, stop):
    """Constant velocity, then linear braking to rest at the announcement."""
    brake = min(3, stop / 2)
    start = stop - brake
    elapsed = min(t, stop)
    return (elapsed - max(0, elapsed - start)**2 / (2 * brake)) / (start + brake / 2)


def window_frames(interior, scenery, mask, host, speech, stop):
    x, y, right, bottom = mask.getbbox()
    width, height = right - x, bottom - y
    mask = mask.crop((x, y, right, bottom))
    panorama = ImageOps.fit(scenery, (max(width * 3, round(height * scenery.width / scenery.height)), height))
    images, keys = standing_layer(host)
    cx, feet, size, _ = keys[0]
    w = round(SIZE[0] * size / 100)
    h = round(SIZE[1] * host['height'] / 100)
    sprites = [im.resize((w, h), Image.Resampling.LANCZOS) for im in images]
    position = (round(cx * SIZE[0] / 100 - w / 2), round(feet * SIZE[1] / 100 - h))
    for index, mouth in enumerate(speech):
        offset = round((panorama.width - width) * travel(index / FPS, stop))
        frame = interior.copy()
        frame.paste(panorama.crop((offset, 0, offset + width, height)), (x, y), mask)
        frame.paste(sprites[mouth], position, sprites[mouth])
        yield frame


def finish(folder, plan):
    with Image.open(folder / 'interior.png') as image:
        interior = ImageOps.fit(image.convert('RGB'), SIZE)
    with Image.open(folder / 'scenery.png') as image:
        scenery = image.convert('RGB')
    mask = pane_mask(interior)
    preview = interior.copy()
    preview.paste(ImageOps.fit(scenery, SIZE), mask=mask)
    host = {'view': 'front'}
    bounds = [round(100 * n / d) for n, d in zip(mask.getbbox(), SIZE * 2)]
    place_speaker(preview, host, plan['description'], bounds)
    audio, speech, stop = dialogue(folder, plan)
    plan.update(speaker=host, stop=stop)
    (folder / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf8')
    sequence = window_frames(interior, scenery, mask, host, speech, stop)
    export_video(folder / 'scene.mp4', sequence, audio)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('description')
    args = parser.parse_args()
    folder = Path(mkdtemp(prefix='scene-', dir=Path.cwd()))
    print(folder, flush=True)
    with local_server() as endpoint:
        plan = plan_window(endpoint, args.description)
    generate(folder, plan)
