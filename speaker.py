import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps

VIEWS = ('front', 'left', 'right', 'half-left', 'half-right', 'back')


def mouth_track(audio, fps):
    """Classify short energy windows of a clean narration track, before music is added."""
    data = subprocess.run(['ffmpeg', '-v', 'error', '-i', audio, '-vn', '-ac', '1',
                           '-ar', str(fps * 400), '-f', 's16le', '-'],
                          stdout=subprocess.PIPE, check=True).stdout
    samples = np.frombuffer(data, dtype='<i2').astype(float)
    if not samples.size:
        raise ValueError('Leere Tonspur')
    blocks = np.pad(samples, (0, -len(samples) % 400)).reshape(-1, 400)
    rms = np.sqrt(np.mean(blocks ** 2, axis=1))
    level = np.convolve(np.pad(rms, 1), [.2, .6, .2], 'valid')
    reference = max(120, np.percentile(level[level > 30], 90) if level.max() > 30 else 0)
    return np.digitize(level, [max(35, reference * .085), reference * .52])


def portrait(view, mouth):
    """Draw the same character on a fixed canvas for every mouth pose."""
    canvas = Image.new('RGBA', (240, 520))
    d = ImageDraw.Draw(canvas)
    ink, skin, teal, gold = '#202139', '#ffd4ad', '#228889', '#ffbc55'
    back = view == 'back'
    side = view in ('left', 'right')
    offset = 48 if side else 0 if view == 'front' else 24
    for x in (93, 147):
        d.rounded_rectangle((x-23, 342, x+23, 493), 14, '#393e60', ink, 5)
        d.rounded_rectangle((x-27, 482, x+30, 519), 12, '#ffefce', ink, 5)
    d.rounded_rectangle((39, 224, 201, 358), 48, teal, ink, 6)
    for x in (56, 184):
        d.ellipse((x-16, 337, x+16, 377), skin, ink, 5)
    d.rounded_rectangle((65, 228, 175, 372), 20, '#32afa6', ink, 6)
    d.rounded_rectangle((63, 206, 177, 264), 25, gold, ink, 5)
    if not back:
        for x in (107, 133):
            d.line((x, 259, x, 293), ink, 5)
        d.polygon([(90, 317), (150, 317), (163, 349), (77, 349)], teal)
    d.ellipse((14, 19, 222, 220), ink)
    if not back:
        d.ellipse((32+offset//3, 54, 209+offset//3, 235), skin, ink, 5)
        if not offset:
            d.ellipse((184, 142, 221, 184), skin, ink, 4)
        d.ellipse((19+offset, 142, 56+offset, 184), skin, ink, 4)
        for x in ([183] if side else [82+offset, 158+offset]):
            d.ellipse((x-14, 135, x+13, 172), ink)
            d.ellipse((x-8, 151, x+7, 167), '#347f88')
            d.ellipse((x-8, 140, x, 148), 'white')
            d.line((x-16, 136, x+13, 133), ink, 5)
            d.line((x-12, 180, x+9, 180), '#ef967f', 5)
        x = 120 + offset + (25 if side else 0)
        if mouth:
            d.ellipse((x-14, 189, x+14, 191+mouth*10), '#702e43', ink, 3)
            d.line((x-6, 187+mouth*10, x+6, 187+mouth*10), '#ff9993', 4)
        else:
            d.arc((x-14, 180, x+14, 198), 12, 168, ink, 4)
    d.polygon([(31,170),(6,107),(29,102),(1,68),(49,66),(33,22),(82,40),
               (116,0),(129,27),(195,8),(183,36),(235,53),(211,67),(235,119),
               (188,92),(199,122),(142,92),(151,129),(99,95),(67,138),(62,114)], ink)
    d.polygon([(32,80),(86,48),(164,41),(130,55),(151,55),(76,78),(90,62)], '#45476b')
    if not back:
        d.line((40,98,61,87), gold, 7)
        d.line((45,110,66,99), gold, 6)
    return ImageOps.mirror(canvas) if view.endswith('left') else canvas


def poses(view):
    folder = Path(__file__).with_name('speaker')
    if not (folder / f'{view}-closed.png').exists():
        return [portrait(view, i) for i in range(3)]
    images = []
    for state in ('closed', 'half', 'open'):
        path = folder / f'{view}-{state}.png'
        if state == 'half' and not path.exists():
            path = folder / f'{view}-open.png'
        with Image.open(path) as image:
            images.append(image.convert('RGBA'))
    if len({im.size for im in images}) != 1:
        raise ValueError('Alle Mundbilder müssen dieselbe Leinwandgröße haben.')
    return images


def behind_glass(sprite, images, x):
    """Choose the window nearest the requested horizontal position, in object space."""
    r, g, b, a = np.asarray(sprite).transpose(2, 0, 1)
    mask = ((a > 20) & (a < 155) & (r < np.minimum(g, b))).astype('uint8')
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    minimum = max(10, mask.size * .003, stats[1:, 4].max(initial=0) * .25)
    panes = [i for i in range(1, len(stats)) if stats[i, 4] >= minimum]
    if not panes:
        raise ValueError('Keine durchsichtige Scheibe für den Sprecher gefunden.')
    pane = min(panes, key=lambda i: abs(centers[i, 0] - x * sprite.width / 100))
    _, top, width, height, _ = map(int, stats[pane])
    clip = Image.fromarray(np.uint8(labels == pane) * 255)
    result = []
    for image in images:
        size = min(width, round(height * .85))
        person = Image.new('RGBA', sprite.size)
        person.alpha_composite(image.resize((size, round(size * image.height / image.width))),
                               (round(centers[pane, 0] - size/2), top + height//12))
        person.putalpha(ImageChops.multiply(person.getchannel('A'), clip))
        result.append(Image.alpha_composite(person, sprite))
    return result
