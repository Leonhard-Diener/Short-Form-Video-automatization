import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from animate_scene import FPS, SIZE, place_speaker
from window_scene import RATE, dialogue, pane_mask, travel, window_frames


class WindowSceneTest(TestCase):
    def test_motion_stops_and_stays_inside_pane(self):
        interior = Image.new('RGB', SIZE, 'gray')
        interior.paste('magenta', (350, 150, 680, 560))
        scenery = Image.linear_gradient('L').rotate(90).convert('RGB')
        host = dict(view='front', x=20, y=90, height=45)
        sequence = window_frames(interior, scenery, pane_mask(interior), host, [0]*4, 2/FPS)
        a, b, c, d = [np.asarray(frame) for frame in sequence]
        self.assertTrue(np.array_equal(a[:, :340], c[:, :340]))
        self.assertFalse(np.array_equal(a, b))
        self.assertTrue(np.array_equal(c, d))
        self.assertLess(travel(4, 4) - travel(3, 4), travel(1, 4))

    @patch('window_scene.voice')
    def test_pa_audio_does_not_move_host_mouth(self, voice):
        voice.return_value = .1 * np.sin(np.arange(RATE))
        with tempfile.TemporaryDirectory() as tmp:
            _, track, stop = dialogue(Path(tmp), dict(host_voice='Thorsten', pa_voice='Ramona',
                                                       opening='a', announcement='b', reaction='c'))
        self.assertEqual(stop, 1.5)
        self.assertEqual(track[2*FPS], 0)
        self.assertGreater(track[3*FPS+5], 0)

    @patch('animate_scene.local_server')
    @patch('animate_scene.qwen')
    def test_placement_uses_rendered_image(self, qwen, server):
        image = Image.new('RGB', (32, 64))
        qwen.side_effect = [dict(panel='left'), dict(y=87, height=50)]
        host = dict(view='front')
        place_speaker(image, host, 'Stand on the left')
        server.assert_called_once_with(vision=True)
        self.assertEqual(qwen.call_args_list[0].kwargs['image'].size, (864, 512))
        self.assertLess(host['x'], 50)
        self.assertEqual(host['y'], 87)
