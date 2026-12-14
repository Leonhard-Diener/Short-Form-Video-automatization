import random

from models.qwen import local_server, qwen
from .progress import progress
from .prompts import PLAN, REFINE, TIKTOK_BRIEF
from .research import find_memes, find_sources
from .sports import is_sports
from .trends import trending_searches


def pick_topic(category, previous=(), region='DE', *, on_pick=None):
    category = category.strip()
    if not category:
        raise ValueError('Enter a subject to search for.')
    if is_sports(category):
        raise ValueError('Sports are excluded. Choose a different subject.')
    previous = [title for title in previous if not is_sports(title)]
    if category.casefold().replace('.', '') in {'usa', 'us', 'united states', 'united states of america'}:
        category = 'United States of America'
    trends = []
    if region:
        progress(0, f'Checking Google Trends ({region})...')
        trends = trending_searches(region)
        if category == 'United States of America':
            trends = [t for t in trends if any(word in (t['search'] + ' ' + t['headline']).casefold()
                                               for word in ('usa', 'u.s.', 'united states', 'american', 'amerika'))]
        if not trends:
            progress(0, 'No trends available. Continuing with evergreen ideas.')
    progress(0, 'Looking for memes and everyday jokes...')
    memes = find_memes(category)
    progress(0, 'Loading Qwen3.5-4B...')
    with local_server() as endpoint:
        result = discover_topic(category, endpoint, previous, trends, on_pick, memes=memes)
    progress(5, 'Topic ready.')
    return result


def discover_topic(category, endpoint, previous, trends, on_pick=None, *, memes=()):
    progress(1, f'Qwen is checking {len(trends)} trends for relevance...' if trends else 'Qwen is exploring different angles...')
    context = {'category': category}
    if previous:
        context.update(last_topic=previous[-1], earlier_titles=previous[-10:-1])
    seen = {title.strip().casefold().rstrip('?.!') for title in previous}
    for attempt in range(2):
        if attempt:
            progress(1, 'Trying fresh ideas without trends...')
        settings = random.sample(['supermarkets', 'family homes', 'restaurants', 'roads', 'schools',
                                  'public bathrooms', 'neighborhoods', 'kitchens', 'cars'], 5)
        ideas = qwen(endpoint, TIKTOK_BRIEF + '\n' + PLAN, google_trends=[] if attempt else trends,
                     meme_examples=[] if attempt else memes, settings_for_broad_country_only=settings,
                     **context).get('questions')
        if not isinstance(ideas, list):
            raise RuntimeError('Qwen returned an invalid question list.')
        questions = list(dict.fromkeys(q.strip() for q in ideas if isinstance(q, str) and q.strip()
                                       and not is_sports(q) and q.strip().casefold().rstrip('?.!') not in seen))[:5]
        if questions:
            break
    else:
        raise RuntimeError('Qwen returned no new non-sports questions.')
    random.shuffle(questions)
    candidates = {}
    for query, results in find_sources(questions, category):
        sources = [{'url': item['href'], 'title': (item.get('title') or '')[:160],
                    'text': item['body'][:800], 'id': index}
                   for index, item in enumerate(results, 1)]
        batch = sourced_ideas(endpoint, {**context, 'search_question': query,
                                         'existing_topics': list(candidates)}, sources)
        added = 0
        for question, url in batch.items():
            key = question.casefold().rstrip('?.!')
            if key in seen or is_sports(question):
                continue
            seen.add(key)
            candidates[question] = (url, sources)
            added += 1
            if added == 2:
                break
    if not candidates:
        progress(3, 'No matching sources. Using unverified questions from Qwen.')
        candidates = dict.fromkeys(questions, (None, []))
    progress(4, f'Picking a topic at random ({len(candidates)} available)...')
    for number, question in enumerate(candidates, 1):
        print(f'  {number}. {question}', flush=True)
    topic, (url, sources) = random.choice(list(candidates.items()))
    if on_pick:
        on_pick(endpoint, topic, url, sources)
    return topic, url


def sourced_ideas(endpoint, context, sources):
    progress(3, f'Qwen is drafting ideas from search results ({len(sources)})...')
    ideas = qwen(endpoint, TIKTOK_BRIEF + '\n' + REFINE, sources=sources, **context).get('ideas')
    candidates = {}
    for idea in ideas if isinstance(ideas, list) else []:
        if not isinstance(idea, dict):
            continue
        question, source = idea.get('question'), idea.get('id')
        if isinstance(question, str) and question.strip() and type(source) is int and 1 <= source <= len(sources):
            candidates[question.strip()] = sources[source - 1]['url']
    return candidates
