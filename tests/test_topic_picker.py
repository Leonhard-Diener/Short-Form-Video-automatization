import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ddgs.exceptions import DDGSException
from models.qwen import local_server
from topic_picker import pick_series_topic, pick_topic
from topic_picker.picker import research_sources
from topic_picker.trends import trending_searches


class StartupTest(unittest.TestCase):
    @patch('models.qwen.SERVER', Path(__file__))
    @patch('models.qwen.MODEL', Path(__file__))
    @patch('models.qwen.subprocess.Popen')
    def test_only_gpu_memory_errors_retry(self, launch):
        errors = iter([b'CUDA error: out of memory', b'bad model file'])

        def fail(command, stdout, stderr):
            stdout.write(next(errors))
            return launch.return_value

        launch.side_effect = fail
        launch.return_value.poll.return_value = 1
        with TemporaryDirectory() as folder, patch('models.qwen.LOG_DIR', Path(folder)):
            with self.assertRaisesRegex(RuntimeError, 'bad model file'), local_server():
                self.fail('Server should not be ready')
            self.assertIn('--no-kv-offload', launch.call_args.args[0])
            self.assertEqual(len(list(Path(folder).glob('*.log'))), 2)


def reply(**data):
    return {'choices': [{'message': {'content': json.dumps(data)}}]}


@patch('topic_picker.research.DDGS')
@patch('models.qwen.post')
class TopicPickerTest(unittest.TestCase):
    def setUp(self):
        self.memes = self.enterContext(patch('topic_picker.picker.find_memes', return_value=[]))
        self.feed = self.enterContext(patch('topic_picker.trends.urlopen', side_effect=TimeoutError))
        server = self.enterContext(patch('topic_picker.picker.local_server'))
        self.session = server.return_value
        self.session.__enter__.return_value = 'http://localhost:9999/v1/chat/completions'

    def test_trends_inspire_questions_but_are_not_sources(self, post, ddgs):
        self.memes.return_value = ['That feeling when the ticket costs more than the flight']
        self.feed.side_effect = None
        self.feed.return_value.__enter__.return_value.read.return_value = (
            b'<rss xmlns:ht="urn:news"><channel><item><title>Rail fares</title>'
            b'<ht:news_item><ht:news_item_title>New tickets</ht:news_item_title></ht:news_item>'
            b'</item></channel></rss>')
        ddgs.return_value.text.return_value = [{'href': 'https://example.org', 'body': 'Tickets'}]
        post.side_effect = [reply(questions=['Why are fares changing?']),
                            reply(ideas=[{'question': 'Why are fares changing?', 'id': 1}])]
        self.assertEqual(pick_topic('trains', region='gb'), ('Why are fares changing?', 'https://example.org'))
        self.assertIn('geo=GB', self.feed.call_args.args[0])
        plan, refine = [json.loads(c.args[1]['messages'][1]['content']) for c in post.call_args_list]
        self.assertEqual(plan['google_trends'], [{'search': 'Rail fares', 'headline': 'New tickets'}])
        self.assertNotIn('google_trends', refine)
        self.assertEqual(plan['meme_examples'], self.memes.return_value)
        self.assertNotIn('meme_examples', refine)

    def test_sports_filtered_before_both_prompts_and_final_pick(self, post, ddgs):
        self.feed.side_effect = None
        self.feed.return_value.__enter__.return_value.read.return_value = (
            b'<rss xmlns:ht="urn:news"><channel><item><title>Lions - Titans</title></item>'
            b'<item><title>Bremen</title><ht:news_item><ht:news_item_title>New season</ht:news_item_title>'
            b'</ht:news_item><ht:news_item><ht:news_item_title>Bundesliga</ht:news_item_title>'
            b'</ht:news_item></item><item><title>Public transport</title></item></channel></rss>')
        ddgs.return_value.text.return_value = [
            {'href': 'https://example.org/sports', 'body': 'Bremen'},
            {'href': 'https://example.org/rail', 'body': 'Rail travel'},
        ]
        post.side_effect = [reply(questions=['German football?', 'German trains?']),
                            reply(ideas=[{'question': 'Why is tennis popular?', 'id': 1}])]
        with patch('topic_picker.picker.research_sources', return_value=[]):
            self.assertEqual(pick_topic('Germany', region='DE'), ('German trains?', None))
        plan, refine = [json.loads(c.args[1]['messages'][1]['content']) for c in post.call_args_list]
        self.assertEqual(plan['google_trends'], [{'search': 'Public transport', 'headline': ''}])
        self.assertEqual([s['text'] for s in refine['sources']], ['Rail travel'])

    def test_series_resumes_and_excludes_repeated_titles(self, post, ddgs):
        ddgs.return_value.text.return_value = [{'href': 'https://example.org', 'body': 'AI'}]
        post.side_effect = [
            reply(questions=['How does AI learn?']),
            reply(ideas=[]),
            reply(questions=['How does AI learn?', 'How does AI correct mistakes?']),
            reply(ideas=[{'question': 'HOW DOES AI LEARN', 'id': 1}]),
        ]
        with TemporaryDirectory() as folder, patch('topic_picker.series.HISTORY', Path(folder) / 'data/history.json'), \
                patch('topic_picker.picker.research_sources', return_value=[]):
            pick_series_topic('AI', 'What is AI?')
            topic, url = pick_series_topic('ai')
        self.assertEqual(topic, 'How does AI correct mistakes?')
        self.assertIsNone(url)
        for call in post.call_args_list[-2:]:
            context = json.loads(call.args[1]['messages'][1]['content'])
            self.assertEqual(context['last_topic'], 'How does AI learn?')
            self.assertEqual(context['earlier_titles'], ['What is AI?'])

    def test_collects_distinct_angles_and_keeps_each_topics_sources(self, post, ddgs):
        ddgs.return_value.text.side_effect = [
            [{'href': 'https://example.org/news', 'body': 'USA Today headlines'}],
            [{'href': 'https://example.org/tax', 'body': 'Sales tax at checkout'}],
            [{'href': 'https://example.org/school', 'body': 'School buses'}],
        ]
        post.side_effect = [reply(questions=['US news', 'US prices', 'US schools']),
                            reply(ideas=[]), reply(ideas=[{'question': 'Why pay more than the price tag?', 'id': 1}]),
                            reply(ideas=[{'question': 'WHY PAY MORE THAN THE PRICE TAG', 'id': 1},
                                         {'question': 'Why are school buses yellow?', 'id': 1}])]
        picked = []
        with patch('topic_picker.picker.random.shuffle'), patch('topic_picker.picker.random.choice',
                side_effect=lambda items: items[0]) as choose:
            pick_topic('USA', on_pick=lambda *args: picked.append(args))
        self.assertEqual([q for q, _ in choose.call_args.args[0]],
                         ['Why pay more than the price tag?', 'Why are school buses yellow?'])
        self.assertEqual(picked[0][2], 'https://example.org/tax')
        self.assertEqual(picked[0][3][0]['text'], 'Sales tax at checkout')

    def test_search_and_select_only_cited_ideas(self, post, ddgs):
        search = ddgs.return_value.text
        search.return_value = [{'href': 'https://example.org', 'body': 'Old stations'}]
        post.side_effect = [
            reply(questions=['German railway history']),
            reply(ideas=[{'question': 'Missing source?', 'id': 0},
                         {'question': 'Where were the stations?', 'id': 1},
                         {'question': 'How old are they?', 'id': 1}]),
        ]
        with patch('topic_picker.picker.random.choice', side_effect=lambda items: items[-1]) as choose:
            self.assertEqual(pick_topic('German trains'), ('How old are they?', 'https://example.org'))
        plan, generate = post.call_args_list
        self.assertEqual(plan.args[0], generate.args[0])
        self.session.__exit__.assert_called_once()
        self.assertIn('German trains', plan.args[1]['messages'][1]['content'])
        self.assertEqual(search.call_args.args[0], 'German railway history')
        self.assertIn('Old stations', generate.args[1]['messages'][1]['content'])
        self.assertEqual(json.loads(generate.args[1]['messages'][1]['content'])['search_question'],
                         'German railway history')
        self.assertEqual(len(choose.call_args.args[0]), 2)

    @patch('topic_picker.research.urlopen')
    def test_model_can_change_provider_and_language_after_failure(self, request, post, ddgs):
        ddgs.return_value.text.side_effect = DDGSException('No results found.')
        request.return_value.__enter__.return_value.read.return_value = json.dumps({
            'pages': [{'key': 'Zeitdilatation', 'excerpt': 'Uhren gehen unterschiedlich schnell.'}]})
        post.side_effect = [reply(action='web', query='Zeit im Weltall'),
                            reply(action='wikipedia', query='Zeitdilatation', language='de'),
                            reply(action='finish', ids=[1, 1, 99])]
        sources = research_sources('local', 'Warum vergeht Zeit im Weltall anders?')
        self.assertEqual([s['url'] for s in sources], ['https://de.wikipedia.org/wiki/Zeitdilatation'])
        self.assertIn('de.wikipedia.org', request.call_args.args[0].full_url)

    def test_model_refines_weak_hits_and_selects_only_relevant_sources(self, post, ddgs):
        ddgs.return_value.text.side_effect = [
            [{'href': 'https://example.org/1', 'body': 'Unrelated'}],
            [{'href': 'https://example.org/2', 'body': 'Evidence'}]]
        post.side_effect = [reply(action='web', query='first'),
                            reply(action='web', query='site:example.org second'),
                            reply(action='finish', ids=[2])]
        with patch('topic_picker.research.wikipedia_results') as wiki:
            sources = research_sources('local', 'Original question')
        wiki.assert_not_called()
        self.assertEqual(sources[0]['text'], 'Evidence')
        self.assertEqual(ddgs.return_value.text.call_args.args[0], 'site:example.org second')
        feedback = json.loads(post.call_args_list[1].args[1]['messages'][1]['content'])
        self.assertEqual(feedback['excerpts'][0]['text'], 'Unrelated')

    def test_repeated_search_is_bounded_and_never_invents_sources(self, post, ddgs):
        ddgs.return_value.text.return_value = []
        post.return_value = reply(action='web', query='same terms')
        self.assertEqual(research_sources('local', 'Original question'), [])
        ddgs.return_value.text.assert_called_once()
        self.assertEqual(post.call_count, 4)

    @patch('topic_picker.picker.research_sources', return_value=[])
    def test_broad_input_still_produces_a_question_without_sources(self, research, post, ddgs):
        ddgs.return_value.text.return_value = []
        questions = ['Which street name is most common in Germany?', 'How many breads does Germany have?']
        post.return_value = reply(questions=questions)
        topic, url = pick_topic('germany')
        self.assertIn(topic, questions)
        research.assert_called_once_with(self.session.__enter__.return_value, topic)
        self.assertIsNone(url)
        self.assertCountEqual([c.args[0] for c in ddgs.return_value.text.call_args_list], questions)
        self.session.__exit__.assert_called_once()
