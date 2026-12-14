import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from narration import write_script


class NarrationTest(unittest.TestCase):
    @patch('narration.qwen')
    def test_saves_only_spoken_text_and_skips_empty_drafts(self, qwen):
        text = 'Why is the whole country worried? Turns out it was just one town.'
        qwen.side_effect = [{'narration': text}, {'narration': ''}]
        sources = [{'url': 'a', 'text': 'Background'}, {'url': 'b', 'text': 'One town'}]
        with TemporaryDirectory() as folder, patch('narration.SCRIPTS', Path(folder)):
            write_script('local', 'Christmas trees', 'b', sources)
            self.assertEqual(qwen.call_args.kwargs['excerpts'], ['One town', 'Background'])
            with self.assertRaises(RuntimeError):
                write_script('local', 'Christmas trees', 'b', sources)
            script, = Path(folder).glob('*.txt')
            self.assertEqual(script.read_text(encoding='utf-8').strip(), text)
