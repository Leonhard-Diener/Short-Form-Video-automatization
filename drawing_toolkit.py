import os
import re
from pathlib import Path

import drawsvg as draw
import resvg_py
from models.qwen import local_server, qwen


def curve(sx, sy, ex, ey, bend, **style):
    # bend ist die vertikale Abweichung in der Mitte der Kurve.
    return draw.Path(fill='none', **style).M(sx, sy).Q(
        (sx + ex) / 2, (sy + ey) / 2 + 2 * bend, ex, ey)


# Pflichtfelder und Standardwerte dienen auch als Parameterliste im Prompt.
outline = dict(fill='#4080FF', stroke='none', stroke_width=1)
line = dict(stroke='#222222', stroke_width=2)
functions = {
    'curve': (curve, 'sx sy ex ey bend', line),
    'rectangle': (draw.Rectangle, 'x y width height', outline),
    'circle': (draw.Circle, 'cx cy r', outline),
    'ellipse': (draw.Ellipse, 'cx cy rx ry', outline),
    'line': (draw.Line, 'sx sy ex ey', line),
    'arc': (draw.Arc, 'cx cy r start_deg end_deg', dict(**line, cw=True, fill='none')),
    'text': (draw.Text, 'text x y', dict(font_size=12, fill='#222222')),
}

DRAWING_TASK = '''
Zerlege das Motiv aus prompt selbst in Grundformen. Antworte nur mit JSON:
{"shapes":[{"type":"circle","cx":0,"cy":0,"r":30,"fill":"#4080FF"}]}
Pro Liste 1 bis 8 Formen, große Flächen zuerst, Details darüber. Lasse Standardwerte weg.
Nutze text nur für verlangte Beschriftungen, keine Emojis als Bildersatz.

Zeichne ein einzelnes Motiv um (0,0). Rechts und unten sind positiv.
Die Fläche reicht von x=-100 bis 100 und y=-50 bis 50. Lass etwas Rand.
Platziere Details relativ zur Hauptform. Für symmetrische Paare um die Mitte
verwende gleiches y, gleiche Größe und entgegengesetzte x-Werte.
Nur für mehrere Motive: {"type":"group","cx":40,"cy":0,"size":80,"shapes":[...]}.
Innerhalb einer Gruppe gilt x und y von -50 bis 50, Mitte (0,0). Keine Untergruppen.

Weitere Regeln: cx,cy = Mitte; r,rx,ry = Radien. x,y = linke obere Ecke beim
Rechteck, linke Grundlinie beim Text. line und curve gehen von sx,sy bis ex,ey.
Bei curve verschiebt bend die Mitte nach unten (positiv) oder oben (negativ).
Für einfache gebogene Linien benutze curve. Bogenwinkel
in Grad ab rechts, cw=true im Uhrzeigersinn, bei arc fill immer none.
Zahlen ohne Einheiten, Größen positiv. Farben als "#RRGGBB" oder "none".
Nur folgende Funktionen und Felder zusätzlich zu group: Pflichtfelder | optionale Standardwerte
''' + '\n'.join(
    f'{name}: {required or "-"} | ' + ', '.join(f'{k}={v}' for k, v in defaults.items())
    for name, (_, required, defaults) in functions.items()
)


def append_shapes(parent, shapes, grouped=False):
    if not isinstance(shapes, list) or not 1 <= len(shapes) <= 8:
        raise ValueError('shapes muss 1 bis 8 Elemente enthalten')
    for item in shapes:
        if not isinstance(item, dict) or not isinstance(item.get('type'), str):
            raise ValueError('Zeichenbefehl mit type erwartet')
        params = item.copy()
        name = params.pop('type')
        if name == 'group' and not grouped:
            required, defaults = 'shapes', dict(cx=0, cy=0, size=90)
        elif name in functions:
            constructor, required, defaults = functions[name]
        else:
            raise ValueError(f'Unbekannte oder verschachtelte Funktion: {name}')

        fields = set(required.split())
        if not fields <= params.keys() <= fields.union(defaults):
            raise ValueError(f'Falsche Parameter für {name}: {list(params)}')
        p = defaults | params
        for key, value in p.items():
            if key == 'shapes':
                continue
            if key in ('fill', 'stroke'):
                valid = isinstance(value, str) and re.fullmatch(r'#[0-9a-fA-F]{6}|none', value)
            elif key == 'text':
                valid = isinstance(value, str)
            elif key == 'cw':
                valid = isinstance(value, bool)
            else:
                valid = type(value) in (int, float) and -360 <= value <= 360
                if key in ('width', 'height', 'r', 'rx', 'ry', 'size', 'stroke_width', 'font_size'):
                    valid = valid and value > 0
            if not valid:
                raise ValueError(f'Ungültiger Wert für {name}.{key}: {value}')

        if name == 'group':
            radius = min(p['size'] / 2, 50)
            for key, limit in [('cx', 100), ('cy', 50)]:
                p[key] = max(radius - limit, min(p[key], limit - radius))
            group = draw.Group(transform=f"translate({p['cx']} {p['cy']}) scale({radius / 50})")
            append_shapes(group, p['shapes'], grouped=True)
            parent.append(group)
        else:
            parent.append(constructor(**p))


def render(data):
    drawing = draw.Drawing(200, 100, origin='center')
    append_shapes(drawing, data.get('shapes'))
    return resvg_py.svg_to_bytes(svg_string=drawing.as_svg())


if __name__ == '__main__':
    with local_server() as endpoint:
        ai_output = qwen(endpoint, DRAWING_TASK, prompt='Zeichne einen simplen Smiley mit mund und augen')
    Path('output.png').write_bytes(render(ai_output))
    os.startfile('output.png')
