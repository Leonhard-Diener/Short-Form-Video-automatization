import json
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import drawsvg as draw
import resvg_py
from models.qwen import local_server, qwen


def curve(sx, sy, ex, ey, bend, **style):
    # bend ist die vertikale Abweichung in der Mitte der Kurve.
    return draw.Path(fill='none', **style).M(sx, sy).Q(
        (sx + ex) / 2, (sy + ey) / 2 + 2 * bend, ex, ey)


outline = dict(fill='#4080FF', stroke='none', stroke_width=1)
line = dict(stroke='#222222', stroke_width=2)
functions = {
    'group': (draw.Group, 'shapes', dict(cx=0, cy=0, size=90)),
    'curve': (curve, 'sx sy ex ey bend', line),
    'rectangle': (draw.Rectangle, 'x y width height', outline),
    'circle': (draw.Circle, 'cx cy r', outline),
    'ellipse': (draw.Ellipse, 'cx cy rx ry', outline),
    'line': (draw.Line, 'sx sy ex ey', line),
    'arc': (draw.Arc, 'cx cy r start_deg end_deg', dict(**line, cw=True, fill='none')),
    'text': (draw.Text, 'text x y', dict(font_size=12, fill='#222222')),
}

DRAWING_TASK = '''
Zeichne das Motiv aus prompt mit 1–8 Grundformen pro Liste. Nur JSON:
{"shapes":[{"type":"circle","cx":0,"cy":0,"r":30,"fill":"#4080FF"}]}
Mitte (0,0), x=-100..100 nach rechts, y=-50..50 nach unten. Erst Hauptform,
dann Details darin. Symmetrie: ±x, gleiches y. Text nur für Beschriftungen.
group braucht eine eigene shapes-Liste mit 1-8 Grundformen, keine Untergruppen.
Lokale Koordinaten ±50, size = Seitenlänge. Ohne Rand: stroke="none".
cx,cy = Mitte; x,y = links oben (Text: Grundlinie). curve: bend nach unten (+) oder oben (-).
arc: Grad ab rechts, cw im Uhrzeigersinn. Farben #RRGGBB oder none. Größen positiv.
Typ: Pflichtfelder | optionale Standardwerte
''' + '\n'.join(
    f'{name}: {required} | {json.dumps(defaults)}'
    for name, (_, required, defaults) in functions.items()
)


def valid(key, value):
    if key in ('fill', 'stroke'):
        return isinstance(value, str) and re.fullmatch(r'#[0-9a-fA-F]{6}|none', value)
    if key == 'text':
        return isinstance(value, str)
    if key == 'cw':
        return isinstance(value, bool)
    if type(value) not in (int, float) or not -360 <= value <= 360:
        return False
    if key == 'stroke_width':
        return value >= 0
    return key not in ('width', 'height', 'r', 'rx', 'ry', 'size', 'font_size') or value > 0


def append_shapes(parent, shapes):
    if not isinstance(shapes, list) or not 1 <= len(shapes) <= 8:
        raise ValueError('shapes muss 1 bis 8 Elemente enthalten')
    for item in shapes:
        if not isinstance(item, dict) or not isinstance(item.get('type'), str):
            raise ValueError('Zeichenbefehl mit type erwartet')
        params = item.copy()
        name = params.pop('type')
        if name not in functions or (name == 'group' and isinstance(parent, draw.Group)):
            raise ValueError(f'Unbekannte oder verschachtelte Funktion: {name}')
        constructor, required, defaults = functions[name]
        fields = set(required.split())
        if missing := fields - params.keys():
            raise ValueError(f'{name}: Pflichtfelder fehlen: {sorted(missing)}')
        if extra := params.keys() - fields.union(defaults):
            raise ValueError(f'{name}: Unbekannte Felder: {sorted(extra)}')
        for key, value in params.items():
            if key != 'shapes' and not valid(key, value):
                raise ValueError(f'Ungültiger Wert für {name}.{key}: {value}')
        p = defaults | params
        if name == 'group':
            radius = min(p['size'] / 2, 50)
            for key, limit in [('cx', 100), ('cy', 50)]:
                p[key] = max(radius - limit, min(p[key], limit - radius))
            group = draw.Group(transform=f"translate({p['cx']} {p['cy']}) scale({radius / 50})")
            append_shapes(group, p['shapes'])
            parent.append(group)
        else:
            parent.append(constructor(**p))


def shapes_schema(allow_group=True):
    variants = []
    for name, (_, required, defaults) in functions.items():
        if name == 'group' and not allow_group:
            continue
        fields = required.split()
        properties = {'type': {'const': name}}
        for key in [*fields, *defaults]:
            if key == 'shapes':
                properties[key] = shapes_schema(False)
            elif key in ('text', 'fill', 'stroke'):
                properties[key] = {'type': 'string'}
            elif key == 'cw':
                properties[key] = {'type': 'boolean'}
            else:
                properties[key] = {'type': 'number'}
        variants.append({'type': 'object', 'required': ['type', *fields],
                         'properties': properties, 'additionalProperties': False})
    return {'type': 'array', 'minItems': 1, 'maxItems': 8, 'items': {'oneOf': variants}}


DRAWING_SCHEMA = {
    'type': 'object', 'required': ['shapes'], 'additionalProperties': False,
    'properties': {'shapes': shapes_schema()},
}


def render(data):
    drawing = draw.Drawing(200, 100, origin='center')
    append_shapes(drawing, data.get('shapes'))
    return resvg_py.svg_to_bytes(svg_string=drawing.as_svg())


if __name__ == '__main__':
    with local_server() as endpoint:
        ai_output = qwen(endpoint, DRAWING_TASK, thinking=True, schema=DRAWING_SCHEMA,
                         prompt='Zeichne einen simplen Smiley mit mund und augen')
    png = render(ai_output)
    with NamedTemporaryFile(dir='.', prefix='output-', suffix='.png', delete=False) as file:
        file.write(png)
    output = Path(file.name)
    try:
        output = output.replace('output.png')
    except OSError as error:
        print(f'{error} – Bild gespeichert als {output.name}')
    os.startfile(output)
