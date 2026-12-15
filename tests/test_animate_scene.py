from unittest import TestCase

import numpy as np
from PIL import Image

from animate_scene import align, cutout, frames


class SceneTest(TestCase):
    def test_chroma_keeps_subject_and_glass_but_removes_gaps(self):
        for key, subject in [('green', 'magenta'), ('magenta', 'lime'),
                             ('blue', 'yellow'), ('yellow', 'blue')]:
            with self.subTest(key=key):
                image = Image.new('RGB', (32, 32), key)
                image.paste(subject, (4, 4, 28, 28))
                image.putpixel((10, 10), image.getpixel((0, 0)))
                image.putpixel((12, 12), (0, 255, 255))
                alpha = cutout(image, True, key).getchannel('A')
                self.assertEqual(alpha.size, (24, 24))
                self.assertEqual(alpha.getpixel((0, 0)), 255)
                self.assertEqual(alpha.getpixel((6, 6)), 0)
                self.assertTrue(0 < alpha.getpixel((8, 8)) < 128)

    def test_wrong_background_does_not_erase_subject(self):
        image = Image.new('RGB', (32, 32), 'magenta')
        image.paste('lime', (4, 4, 28, 28))
        with self.assertRaisesRegex(ValueError, 'green'):
            cutout(image, False, 'green')

    def test_pink_noise_does_not_move_contact_edge(self):
        image = Image.new('RGB', (512, 512), (231, 19, 133))
        image.paste('black', (50, 80, 450, 300))
        image.paste('cyan', (100, 100, 150, 150))
        image.putpixel((0, 511), (0, 0, 0))
        layer = cutout(image, True)
        self.assertEqual(layer.size, (400, 220))
        self.assertTrue(0 < layer.getpixel((60, 30))[3] < 128)

    def test_layer_moves_along_detected_surface(self):
        bg = Image.new('RGB', (100, 100), 'white')
        bg.paste((100, 100, 100), (0, 70, 100, 85))
        keys = align(bg, dict(surface='gray', keys=[[15, 60, 10, 0], [85, 60, 10, 0]]))
        sprite = Image.new('RGBA', (10, 10), 'black')
        for frame, x in zip(frames(bg, [(sprite, keys)], 3), (15, 50, 85), strict=True):
            bottom = np.where(np.asarray(frame)[:, x, 0] == 0)[0].max()
            self.assertTrue(70 <= bottom < 85)
