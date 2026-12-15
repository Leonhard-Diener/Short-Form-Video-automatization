import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import main
import video


class VideoTest(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp)
        self.server = self.enterContext(patch('video.local_server'))
        self.choose = self.enterContext(patch('video.qwen'))

    def test_interactive_trip_keeps_request_and_releases_gpu_before_drawing(self):
        self.choose.return_value = {'format': 'window'}
        with patch.object(sys, 'argv', ['main.py']), patch('builtins.input', return_value='DB Verspätung'), \
                patch('video.plan_window') as plan, patch('video.generate') as generate:
            generate.side_effect = lambda *_: self.server.return_value.__exit__.assert_called_once()
            main.main()
            self.assertTrue(plan.call_args.args[1].startswith('DB Verspätung'))
            self.assertIs(generate.call_args.args[1], plan.return_value)

    def test_report_requires_a_source(self):
        self.choose.return_value = {'format': 'report'}
        with patch('video.pick_topic', side_effect=lambda topic, **kw: kw['on_pick']('local', topic, None, [])):
            with self.assertRaisesRegex(RuntimeError, 'Quelle'):
                video.create_video('Warum fahren Züge?')

    def test_multiple_scenes_share_voice_and_cut_in_order(self):
        self.choose.side_effect = [{'format': 'sketch'}, {'voice': 'Thorsten', 'shots': [
            {'scene': 'A', 'text': 'Hallo'}, {'scene': 'B', 'text': 'Tschüss'}]}]
        with patch('video.animate') as animate, patch('video.join') as join, \
                patch('video.voice', return_value=np.zeros(24000)) as voice:
            output = video.create_video('Ein kurzer Sketch')
            self.assertEqual([c.args for c in voice.call_args_list],
                             [('Thorsten', 'Hallo'), ('Thorsten', 'Tschüss')])
            self.assertEqual([c.args[0] for c in animate.call_args_list], ['A', 'B'])
            self.assertEqual(join.call_args.args, ([output.parent / f'shot-{i}/scene.mp4' for i in (1, 2)], output))

    def test_topic_only_skips_rendering(self):
        with patch.object(sys, 'argv', ['main.py', '--topic-only', 'Reisen']), \
                patch('main.pick_topic', return_value=('Idee', None)):
            main.main()
        self.server.assert_not_called()
