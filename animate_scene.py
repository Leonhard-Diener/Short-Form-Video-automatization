import argparse
import json
import subprocess
from pathlib import Path
from tempfile import mkdtemp

import numpy as np
from PIL import Image, ImageOps

from generate_smiley import ART_STYLE, FLUX, MODELS
from models.qwen import local_server, qwen

SIZE = (720, 1280)
FPS = 30
TASK = '''Plan one vertical 2D shot. Return JSON. Write short English image prompts.
background: empty stationary scenery only. Describe the height of each surface as a
percentage from the top. Leave space for the action. Never include layered subjects.
layers: back to front, one per independently moving object. Describe only the isolated
subject and its orientation in prompt. Set glass true for see-through parts.
keys: 2 to 6 equally spaced poses over the shot. Each pose is [x,y,width,angle].
x,y locate the bottom center in percent from top left. Match the supporting surface.
Width is percent of frame width. Angle is clockwise degrees. Repeat poses for pauses.
Keep the subject visible unless asked to enter or exit. Use the same viewpoint throughout.'''


def fields(**properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


TEXT = dict(type='string', minLength=1)
POSE = dict(type='array', minItems=4, maxItems=4, items=dict(type='number'))
LAYER = fields(prompt=TEXT, glass=dict(type='boolean'),
               keys=dict(type='array', minItems=2, maxItems=6, items=POSE))
SCHEMA = fields(background=TEXT, layers=dict(type='array', minItems=1, maxItems=8, items=LAYER))


def validate(plan):
    layers = plan['layers']
    if not isinstance(layers, list) or not 1 <= len(layers) <= 8:
        raise ValueError('1–8 Ebenen erwartet')
    for text in [plan['background'], *(layer['prompt'] for layer in layers)]:
        if not isinstance(text, str) or not text.strip() or text.startswith('-'):
            raise ValueError('Bildbeschreibung fehlt oder ist ungültig')
    for layer in layers:
        keys = layer['keys']
        if not isinstance(layer['glass'], bool) or not isinstance(keys, list) or not 2 <= len(keys) <= 6:
            raise ValueError('Ungültige Ebene')
        for x, y, width, angle in keys:
            if not all(type(v) in (float, int) for v in (x, y, width, angle)) or not (
                    -100 <= x <= 200 and -100 <= y <= 200 and 0 < width <= 200 and abs(angle) <= 7200):
                raise ValueError('Ungültige Position, Breite oder Drehung')


def draw(prompt, output, size):
    subprocess.run([
        MODELS / 'sd-vulkan-bb5af6a/sd-cli.exe',
        '--diffusion-model', FLUX / 'flux-2-klein-4b-Q8_0.gguf',
        '--llm', FLUX / 'Qwen3-4B-Q8_0.gguf', '--vae', FLUX / 'flux2-vae.safetensors',
        '--backend', 'te=cpu', '--vae-tiling', '--mmap', '--steps', '4', '--cfg-scale', '1',
        '-W', str(size[0]), '-H', str(size[1]), '-p', f'{prompt} {ART_STYLE}', '-o', output,
    ], check=True)
    with Image.open(output) as image:
        return image.convert('RGB')


def cutout(image, glass):
    # shortcut: FLUX must reserve magenta for empty space and cyan for glass.
    r, g, b = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)
    key = np.clip((np.minimum(r, b) - g - 25) / 95, 0, 1)
    if key.mean() < .05 or key.mean() > .99:
        raise ValueError('FLUX hat keine brauchbare magentafarbene Freistellfläche erzeugt.')
    alpha = 1 - key
    if glass:
        pane = np.clip((np.minimum(g, b) - r - 45) / 95, 0, 1)
        alpha *= 1 - .7 * pane
    rgba = image.convert('RGBA')
    rgba.putalpha(Image.fromarray(np.uint8(alpha * 255)))
    bounds = rgba.getbbox()
    if not bounds:
        raise ValueError('Leere Ebene')
    return rgba.crop(bounds)


def frames(background, layers, count):
    w, h = background.size
    for t in np.linspace(0, 1, count):
        frame = background.copy()
        for image, keys in layers:
            pos = t * (len(keys) - 1)
            i = min(int(pos), len(keys) - 2)
            x, y, width, angle = keys[i] + (keys[i + 1] - keys[i]) * (pos - i)
            scale = min(width * w / 100 / image.width, 2 * h / image.height)
            size = tuple(max(1, round(d * scale)) for d in image.size)
            sprite = image.resize(size, Image.Resampling.LANCZOS)
            if angle:
                sprite = sprite.rotate(-angle, Image.Resampling.BICUBIC, expand=True)
            left = round(x * w / 100 - sprite.width / 2)
            top = round(y * h / 100 - (size[1] + sprite.height) / 2)
            frame.paste(sprite, (left, top), sprite)
        yield frame


def animate(description, seconds):
    with local_server() as endpoint:
        plan = qwen(endpoint, TASK, schema=SCHEMA, description=description, seconds=seconds)
    validate(plan)
    folder = Path(mkdtemp(prefix='scene-', dir=Path.cwd()))
    print(folder, flush=True)
    (folder / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf8')
    background = draw(plan['background'], folder / 'background.png', (576, 1024))
    layers = []
    for i, layer in enumerate(plan['layers']):
        prompt = (f"{layer['prompt']}. Single complete object, centered with margin. "
                  'Pure solid hot magenta (#FF00FF) background including all gaps. '
                  'No magenta on the object, no scenery, floor, shadows or gradients.')
        if layer['glass']:
            prompt += ' Fill only transparent panes with pure bright cyan (#00FFFF).'
        image = draw(prompt, folder / f'raw-{i}.png', (768, 768))
        sprite = cutout(image, layer['glass'])
        sprite.save(folder / f'layer-{i}.png')
        layers.append((sprite, np.asarray(layer['keys'], dtype=float)))

    video = folder / 'scene.mp4'
    cmd = ['ffmpeg', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
           '-s', '%dx%d' % SIZE, '-r', str(FPS), '-i', '-', '-c:v', 'libx264',
           '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(video)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin:
            for frame in frames(ImageOps.fit(background, SIZE), layers, seconds * FPS):
                encoder.stdin.write(frame.tobytes())
    if encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, cmd)
    print(video)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('description')
    parser.add_argument('--seconds', type=int, default=6)
    args = parser.parse_args()
    if args.seconds < 1:
        parser.error('--seconds muss positiv sein')
    animate(args.description, args.seconds)
