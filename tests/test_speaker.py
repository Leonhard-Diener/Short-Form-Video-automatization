import tempfile
import wave
from pathlib import Path
from unittest import TestCase

import numpy as np
from PIL import Image, ImageChops

from animate_scene import FPS, frames
from speaker import behind_glass, mouth_track, poses


class SpeakerTest(TestCase):
    def test_silence_quiet_and_loud_voice(self):
        samples = np.tile([1, -1], 6000) * np.repeat([0, 1000, 5000, 0], 3000)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'voice.wav'
            with wave.open(str(path), 'wb') as audio:
                audio.setparams((1, 2, 12000, 0, 'NONE', ''))
                audio.writeframes(samples.astype('<i2').tobytes())
            track = mouth_track(path, FPS)
        self.assertEqual(len(track), FPS)
        self.assertEqual(track[[2, 10, 18, 27]].tolist(), [0, 1, 2, 0])

    def test_mouth_switch_does_not_move_body(self):
        bg = Image.new('RGB', (240, 520), 'white')
        keys = np.array([[50, 100, 100, 0]] * 2)
        still, talking = frames(bg, [(poses('front'), keys)], 2, [0, 2])
        diff = ImageChops.difference(still, talking).getbbox()
        self.assertIsNotNone(diff)
        self.assertLess(diff[3] - diff[1], 32)

    def test_speaker_is_clipped_to_selected_pane(self):
        body = Image.new('RGBA', (400, 200), 'red')
        for x in (20, 220):
            body.paste((0, 255, 255, 76), (x, 20, x + 150, 150))
        closed, _, talking = behind_glass(body, poses('right'), 75)
        diff = ImageChops.difference(body, closed).getbbox()
        self.assertGreaterEqual(diff[0], 220)
        self.assertLessEqual(diff[3], 150)
        self.assertNotEqual(closed.tobytes(), talking.tobytes())
