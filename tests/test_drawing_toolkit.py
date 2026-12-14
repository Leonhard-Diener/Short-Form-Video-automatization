from io import BytesIO
from unittest import TestCase

from PIL import Image

from drawing_toolkit import render


class DrawingTest(TestCase):
    def test_group_moves_and_scales_face_together(self):
        face = {'function': 'smiley', 'parameters': {'r': 40}}
        group = {'function': 'group', 'parameters': {'cx': -50, 'size': 50, 'shapes': [face]}}
        image = Image.open(BytesIO(render({'shapes': [group]})))
        self.assertEqual(image.getbbox(), (30, 30, 70, 70))
        for point in [(43, 45), (56, 45), (50, 60)]:
            self.assertLess(image.getpixel(point)[0], 100)

    def test_rejects_unexpected_svg_attributes(self):
        with self.assertRaises(ValueError):
            render({'shapes': [{'function': 'smiley', 'parameters': {'transform': 'scale(2)'}}]})
