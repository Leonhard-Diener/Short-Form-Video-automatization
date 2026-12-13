import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from topic_picker import DDGSException, local_server, pick_topic


class StartupTest(unittest.TestCase):
    @patch('topic_picker.SERVER', Path(__file__))
    @patch('topic_picker.MODEL', Path(__file__))
    @patch('topic_picker.subprocess.Popen')
    def test_only_gpu_memory_errors_retry(self, launch):
        errors = iter([b'CUDA error: out of memory', b'bad model file'])

        def fail(command, stdout, stderr):
            stdout.write(next(errors))
            return launch.return_value

        launch.side_effect = fail
        launch.return_value.poll.return_value = 1
        with TemporaryDirectory() as folder, patch('topic_picker.LOG_DIR', Path(folder)):
            with self.assertRaisesRegex(RuntimeError, 'bad model file'), local_server():
                self.fail('Server should not be ready')
            self.assertIn('--no-kv-offload', launch.call_args.args[0])
            self.assertEqual(len(list(Path(folder).glob('*.log'))), 2)


def reply(**data):
    return {'choices': [{'message': {'content': json.dumps(data)}}]}


@patch('topic_picker.DDGS')
@patch('topic_picker.post')
class TopicPickerTest(unittest.TestCase):
    def setUp(self):
        server = self.enterContext(patch('topic_picker.local_server'))
        self.session = server.return_value
        self.session.__enter__.return_value = 'http://localhost:9999/v1/chat/completions'

    def test_search_and_select_only_cited_ideas(self, post, ddgs):
        search = ddgs.return_value.text
        search.return_value = [{'href': 'https://example.org', 'body': 'Old stations'}]
        post.side_effect = [
            reply(questions=['German railway history']),
            reply(ideas=[{'question': 'Missing source?', 'id': 0},
                         {'question': 'Where were the stations?', 'id': 1},
                         {'question': 'How old are they?', 'id': 1}]),
        ]
        with patch('topic_picker.random.choice', side_effect=lambda items: items[-1]) as choose:
            self.assertEqual(pick_topic('German trains'), ('How old are they?', 'https://example.org'))
        plan, generate = post.call_args_list
        self.assertEqual(plan.args[0], generate.args[0])
        self.session.__exit__.assert_called_once()
        self.assertIn('German trains', plan.args[1]['messages'][1]['content'])
        self.assertEqual(search.call_args.args[0], 'German railway history')
        self.assertIn('Old stations', generate.args[1]['messages'][1]['content'])
        self.assertEqual(len(choose.call_args.args[0]), 2)

    @patch('topic_picker.urlopen')
    def test_search_failure_uses_wikipedia(self, request, post, ddgs):
        ddgs.return_value.text.side_effect = DDGSException('No results found.')
        request.return_value.__enter__.return_value.read.return_value = json.dumps({
            'pages': [{'key': 'Germany', 'excerpt': 'Germany has 16 states.'}]})
        post.side_effect = [reply(questions=['Germany facts']), reply(ideas=[{'id': 1, 'question': 'How many states?'}])]
        self.assertEqual(pick_topic('germany'), ('How many states?', 'https://en.wikipedia.org/wiki/Germany'))

    @patch('topic_picker.wikipedia_results', return_value=[])
    def test_broad_input_still_produces_a_question_without_sources(self, wiki, post, ddgs):
        ddgs.return_value.text.return_value = []
        questions = ['Which street name is most common in Germany?', 'How many breads does Germany have?']
        post.return_value = reply(questions=questions)
        topic, url = pick_topic('germany')
        self.assertIn(topic, questions)
        self.assertIsNone(url)
        self.assertCountEqual([c.args[0] for c in ddgs.return_value.text.call_args_list], questions)
        self.session.__exit__.assert_called_once()
