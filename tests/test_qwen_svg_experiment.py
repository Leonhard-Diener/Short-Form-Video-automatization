from io import BytesIO
from unittest import TestCase

from PIL import Image

from qwen_svg_experiment import render


class DrawingTest(TestCase):
    def test_zero_stroke_keeps_circle_fill(self):
        circle = dict(type='circle', cx=0, cy=0, r=10, stroke_width=0, stroke='#FF0000')
        image = Image.open(BytesIO(render({'shapes': [circle]})))
        self.assertEqual(image.getpixel((100, 50)), (64, 128, 255, 255))
        with self.assertRaises(ValueError):
            render({'shapes': [circle | {'stroke_width': -1}]})

    def test_group_requires_children(self):
        for group in [dict(type='group', cx=0, cy=0, size=90), dict(type='group', shapes=[])]:
            with self.assertRaisesRegex(ValueError, 'shapes'):
                render({'shapes': [group]})

    def test_group_moves_and_scales_curve(self):
        curve = dict(type='curve', sx=-40, sy=0, ex=40, ey=0, bend=20, stroke_width=4)
        group = dict(type='group', cx=-50, size=50, shapes=[curve])
        image = Image.open(BytesIO(render({'shapes': [group]})))
        self.assertGreater(image.getpixel((50, 60))[3], 0)
        self.assertEqual(image.getpixel((50, 50))[3], 0)

    def test_rejects_unexpected_svg_attributes(self):
        with self.assertRaises(ValueError):
            render({'shapes': [dict(type='circle', cx=0, cy=0, r=10, transform='scale(2)')]})
