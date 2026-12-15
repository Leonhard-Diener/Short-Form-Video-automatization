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
TASK = '''Plan one vertical 2D side-view animation. Return JSON, short English prompts.
background: one natural English illustration prompt for a scenic landscape or setting.
Describe distant details, middle distance and foreground. Name the color and location
of each travel surface. Keep them level across the frame. No moving subjects.
layers: one per moving subject, back to front. prompt: only appearance and facing
direction of the isolated object, no location, scenery or action. glass=true for windows.
chroma: choose a background color absent from the subject and unlike its details.
Use green for pink or purple subjects, magenta for green ones. Reserve cyan for glass.
Do not include the chroma color in the object prompt.
surface: color directly under the object, as named in background. Use free for flight.
keys: start and end [x,y,width,angle] in percent from top left. x,y are bottom center.
For travel right use [[15,60,30,0],[85,60,30,0]], reverse for left. Adapt y to each
surface and width to distance. Match facing to travel. Use extra poses only for turns.
Each moving layer must change position, size or clockwise angle in degrees.'''


def fields(**properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


TEXT = dict(type='string', minLength=1)
POSE = dict(type='array', minItems=4, maxItems=4, items=dict(type='number'))
COLORS = {'blue': (45, 136, 197), 'green': (99, 148, 79), 'gray': (100, 100, 100),
          'brown': (148, 100, 60), 'tan': (215, 187, 131), 'white': (240, 240, 240)}
CHROMA = {'magenta': '#FF00FF', 'green': '#00FF00', 'blue': '#0000FF', 'yellow': '#FFFF00'}
LAYER = fields(prompt=TEXT, chroma=dict(enum=list(CHROMA)), glass=dict(type='boolean'), surface=dict(enum=[*COLORS, 'free']),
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
        if layer.get('chroma') not in CHROMA:
            raise ValueError('Choose a valid chroma color for each layer.')
        if layer['surface'] not in (*COLORS, 'free'):
            raise ValueError('Unknown surface color')
        keys = layer['keys']
        if not isinstance(layer['glass'], bool) or not isinstance(keys, list) or not 2 <= len(keys) <= 6:
            raise ValueError('Ungültige Ebene')
        if all(key == keys[0] for key in keys):
            raise ValueError('No movement: use different start and end poses for each layer.')
        for x, y, width, angle in keys:
            if not all(type(v) in (float, int) for v in (x, y, width, angle)) or not (
                    -100 <= x <= 200 and -100 <= y <= 200 and 0 < width <= 200 and abs(angle) <= 7200):
                raise ValueError('Ungültige Position, Breite oder Drehung')


def draw(prompt, output, size):
    subprocess.run([
        MODELS / 'sd-vulkan-bb5af6a/sd-cli.exe',
        '--diffusion-model', FLUX / 'flux-2-klein-4b-Q8_0.gguf',
        '--llm', FLUX / 'Qwen3-4B-Q8_0.gguf', '--vae', FLUX / 'flux2-vae.safetensors',
        '--backend', 'te=cpu', '--max-vram', '4.3', '--vae-tiling', '--mmap', '--steps', '4', '--cfg-scale', '1',
        '-W', str(size[0]), '-H', str(size[1]), '-p', f'{prompt} {ART_STYLE}', '-o', output,
    ], check=True)
    with Image.open(output) as image:
        return image.convert('RGB')


def cutout(image, glass, chroma='magenta'):
    r, g, b = np.asarray(image, dtype=np.float32).transpose(2, 0, 1)
    if chroma == 'magenta':
        strength = np.minimum(r, b) - g
    elif chroma == 'green':
        strength = g - np.maximum(r, b)
    elif chroma == 'blue':
        strength = b - np.maximum(r, g)
    elif chroma == 'yellow':
        strength = np.minimum(r, g) - b
    else:
        raise ValueError(f'Unbekannte Freistellfarbe: {chroma}')
    border = np.median(np.concatenate((strength[[0, -1]].ravel(), strength[:, [0, -1]].ravel())))
    key = np.clip((strength / max(50, border) - .12) / .48, 0, 1)
    if border < 50 or key.mean() < .05 or key.mean() > .99:
        raise ValueError(f'FLUX hat keine brauchbare Freistellfläche erzeugt: {chroma}.')
    alpha = 1 - key
    if glass:
        pane = np.clip((np.minimum(g, b) - r - 45) / 95, 0, 1)
        alpha *= 1 - .7 * pane
    rgba = image.convert('RGBA')
    rgba.putalpha(Image.fromarray(np.uint8(alpha * 255)))
    # Ignore scattered key-color noise when locating the object's contact edge.
    solid = alpha > .5
    threshold = max(1, min(image.size) // 256)
    rows = np.flatnonzero(solid.sum(axis=1) >= threshold)
    cols = np.flatnonzero(solid.sum(axis=0) >= threshold)
    if not rows.size or not cols.size:
        raise ValueError('Leere Ebene')
    return rgba.crop((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))


def align(background, layer):
    keys = np.array(layer['keys'], dtype=float)
    color = COLORS.get(layer['surface'])
    if color is None or np.ptp(keys[:, 1]) > 0:
        return keys
    # Match the planned contact point to a broad strip of the generated surface.
    pixels = np.asarray(background.resize((48, 100)), dtype=float)
    error = np.median(np.linalg.norm(pixels - color, axis=2), axis=1)
    score = np.convolve(np.pad(error, 3, mode='edge'), np.ones(7) / 7, mode='valid')
    row = np.argmin(score + abs(np.arange(100) - keys[0, 1]) * .65)
    if score[row] < 95:
        keys[:, 1] = row + .5
    return keys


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


def check_surfaces(endpoint, plan):
    for layer in plan['layers']:
        if layer['surface'] != 'free':
            continue
        result = qwen(endpoint, 'What surface supports this subject in the scene? '
                      'Return its color. Blue includes water. Only use free for airborne subjects.',
                      schema=fields(surface=LAYER['properties']['surface']),
                      subject=layer['prompt'], scene=plan['background'])
        layer['surface'] = result['surface']


def animate(description, seconds):
    with local_server() as endpoint:
        task = TASK
        for attempt in range(3):
            plan = qwen(endpoint, task, schema=SCHEMA, thinking=True, description=description, seconds=seconds)
            try:
                validate(plan)
                check_surfaces(endpoint, plan)
                break
            except ValueError as error:
                if attempt == 2:
                    raise
                task = f'{TASK}\nCorrect this error: {error}'
    folder = Path(mkdtemp(prefix='scene-', dir=Path.cwd()))
    print(folder, flush=True)
    (folder / 'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf8')
    background = draw('Side view, orthographic landscape. ' + plan['background'],
                      folder / 'background.png', (576, 1024))
    for i, layer in enumerate(plan['layers']):
        chroma = layer['chroma']
        prompt = (f"{layer['prompt']}. Single complete object, centered with margin. "
                  f'Pure solid bright {chroma} ({CHROMA[chroma]}) background including all gaps. '
                  f'No {chroma} on the object, no scenery, floor, shadows or gradients.')
        if layer['glass']:
            prompt += ' Fill only transparent panes with pure bright cyan (#00FFFF).'
        draw(prompt, folder / f'raw-{i}.png', (768, 768))
    render(folder, plan, background, seconds)


def render(folder, plan, background, seconds):
    layers = []
    for i, layer in enumerate(plan['layers']):
        with Image.open(folder / f'raw-{i}.png') as raw:
            image = raw.convert('RGB')
        sprite = cutout(image, layer['glass'], layer.get('chroma', 'magenta'))
        sprite.save(folder / f'layer-{i}.png')
        layers.append((sprite, align(background, layer)))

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
