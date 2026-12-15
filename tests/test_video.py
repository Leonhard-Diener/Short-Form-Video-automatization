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
        self.server = self.enterContext(patch('topic_picker.picker.local_server'))
        self.choose = self.enterContext(patch('topic_picker.picker.qwen'))
        self.enterContext(patch('video.qwen', self.choose))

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
        with patch('topic_picker.picker.research_sources', return_value=[]):
            with self.assertRaisesRegex(RuntimeError, 'Quelle'):
                video.create_video('Warum fahren Züge?')

    def test_exact_question_never_goes_through_idea_generation(self):
        question = 'Warum vergeht Zeit im Weltall anders?'
        hit = {'url': 'https://example.org/time', 'text': 'Zeitdilatation'}
        for route in ('report', 'discover'):
            with self.subTest(route=route), patch('topic_picker.picker.research_sources',
                    return_value=[hit]) as search, patch('topic_picker.picker.pick_topic') as ideas:
                self.choose.side_effect = [{'format': route}, {'voice': 'Thorsten', 'shots': [
                    {'text': 'Zeitdilatation', 'scene': 'Zwei Uhren'}]}]
                plan = video.plan_video(question, 'DE', None, '')
                ideas.assert_not_called()
                search.assert_called_once_with(self.server.return_value.__enter__.return_value, question)
                self.assertEqual(plan['topic'], question)
                self.assertEqual(self.choose.call_args.kwargs['frage'], question)

    def test_specific_request_without_question_mark_uses_direct_search(self):
        subject = 'Erkläre die Zeitdilatation anhand zweier Uhren'
        self.choose.return_value = {'format': 'report'}
        with patch.object(sys, 'argv', ['main.py', '--topic-only', subject]), \
                patch('topic_picker.picker.research_sources', return_value=[]) as search:
            main.main()
        search.assert_called_once_with(self.server.return_value.__enter__.return_value, subject)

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
        self.choose.return_value = {'format': 'discover'}
        with patch.object(sys, 'argv', ['main.py', '--topic-only', 'Reisen']), \
                patch('topic_picker.picker.pick_topic', return_value=('Idee', None)) as ideas:
            main.main()
        self.assertIsNone(ideas.call_args.kwargs['region'])
        self.assertNotIn('window', self.choose.call_args.kwargs['schema']['properties']['format']['enum'])
