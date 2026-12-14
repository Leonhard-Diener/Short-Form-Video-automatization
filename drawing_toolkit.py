import os
import re
from pathlib import Path

import drawsvg as draw
import resvg_py
from models.qwen import local_server, qwen


def smiley(cx=0, cy=0, r=42, fill='#FFD43B', expression='happy'):
    # Alle Details sind relativ zum Kopfradius definiert.
    face = draw.Group(transform=f'translate({cx} {cy}) scale({r / 40})')
    ink = '#24202A'
    face.append(draw.Circle(0, 0, 39, fill=fill, stroke=ink, stroke_width=2))
    for x in (-13, 13):
        face.append(draw.Ellipse(x, -10, 4, 6, fill=ink))
    mouth = {
        'happy': 'M-19 8 Q0 32 19 8',
        'sad': 'M-17 20 Q0 0 17 20',
        'neutral': 'M-15 13 H15',
    }
    if expression not in mouth:
        raise ValueError('expression: happy, sad oder neutral erwartet')
    face.append(draw.Path(d=mouth[expression], fill='none', stroke=ink,
                          stroke_width=4, stroke_linecap='round'))
    return face


# Pflichtfelder und Standardwerte dienen auch als Parameterliste im Prompt.
outline = dict(fill='#4080FF', stroke='none', stroke_width=1)
line = dict(stroke='#222222', stroke_width=2)
functions = {
    'smiley': (smiley, '', dict(cx=0, cy=0, r=42, fill='#FFD43B', expression='happy')),
    'rectangle': (draw.Rectangle, 'x y width height', outline),
    'circle': (draw.Circle, 'cx cy r', outline),
    'ellipse': (draw.Ellipse, 'cx cy rx ry', outline),
    'line': (draw.Line, 'sx sy ex ey', line),
    'arc': (draw.Arc, 'cx cy r start_deg end_deg', dict(**line, cw=True, fill='none')),
    'text': (draw.Text, 'text x y', dict(font_size=12, fill='#222222')),
}

DRAWING_TASK = '''
Zeichne das Motiv aus prompt. Antworte nur mit einem JSON-Objekt mit der Liste
shapes. Jeder Eintrag hat genau function und parameters. Lasse Standardwerte weg.
Für jeden Smiley immer genau einen smiley verwenden. Kopf, Augen und Mund sind
bereits enthalten. Beispiel für einen einfachen Smiley:
{"shapes":[{"function":"smiley","parameters":{}}]}
expression: happy, sad oder neutral. fill färbt den Kopf.

Für eigene zusammengesetzte Motive nutze group. Beispiel für einen Baum links:
{"shapes":[{"function":"group","parameters":{"cx":-45,"cy":0,"size":80,"shapes":[{"function":"rectangle","parameters":{"x":-6,"y":0,"width":12,"height":45,"fill":"#884422"}},{"function":"circle","parameters":{"cx":0,"cy":-15,"r":30,"fill":"#228844"}}]}}]}
group benötigt shapes, optional cx=0, cy=0, size=90 (Seitenlänge). Keine Untergruppen.
In der Gruppe zeichnest du relativ zur Mitte (0,0), x und y von -50 bis 50.
Auf der Zeichenfläche gilt x von -100 bis 100 und y von -50 bis 50.
Rechts und unten sind positiv. Pro Liste 1 bis 8 Elemente, Hintergrund zuerst.
Plane zuerst die Hauptform. Halte Details darin, ordne symmetrische Paare mit
gleichem Abstand zur Mitte an und prüfe, ob alles ins Bild passt.

Weitere Regeln: cx,cy = Mitte; r,rx,ry = Radien. x,y = linke obere Ecke beim
Rechteck, linke Grundlinie beim Text. Linien von sx,sy bis ex,ey. Bogenwinkel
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
        if not isinstance(item, dict) or item.keys() != {'function', 'parameters'}:
            raise ValueError('function und parameters erwartet')
        name, params = item['function'], item['parameters']
        if not isinstance(name, str) or not isinstance(params, dict):
            raise ValueError('Ungültiger Zeichenbefehl')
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
            elif key in ('text', 'expression'):
                valid = isinstance(value, str)
            elif key == 'cw':
                valid = isinstance(value, bool)
            else:
                valid = type(value) in (int, float) and -360 <= value <= 360
                if key in ('width', 'height', 'r', 'rx', 'ry', 'size', 'stroke_width', 'font_size'):
                    valid = valid and value > 0
            if not valid:
                raise ValueError(f'Ungültiger Wert für {name}.{key}: {value}')

        if name in ('group', 'smiley'):
            radius = p['size'] / 2 if name == 'group' else p['r']
            radius = min(radius, 50)
            for key, limit in [('cx', 50 if grouped else 100), ('cy', 50)]:
                p[key] = max(radius - limit, min(p[key], limit - radius))
            if name == 'group':
                group = draw.Group(transform=f"translate({p['cx']} {p['cy']}) scale({radius / 50})")
                append_shapes(group, p['shapes'], grouped=True)
                parent.append(group)
                continue
            p['r'] = radius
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
