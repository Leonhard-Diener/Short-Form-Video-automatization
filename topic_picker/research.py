import json
from html import unescape
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from ddgs import DDGS
from ddgs.exceptions import DDGSException

from .progress import progress
from .sports import is_sports


def wikipedia_results(category):
    url = 'https://en.wikipedia.org/w/rest.php/v1/search/page?' + urlencode({'q': category, 'limit': 8})
    request = Request(url, headers={
        'User-Agent': 'ShortFormVideo/0.1 (https://github.com/Leonhard-Diener/Short-Form-Video-automatization)',
    })
    try:
        with urlopen(request, timeout=10) as response:
            pages = json.load(response)['pages']
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f'Wikipedia search failed: {error}') from error
    return [{'href': 'https://en.wikipedia.org/wiki/' + quote(page['key']),
             'body': unescape(page['excerpt'].replace('<span class="searchmatch">', '').replace('</span>', ''))}
            for page in pages if page.get('key') and page.get('excerpt')]


def usable_results(results):
    return [item for item in results if item.get('body')
            and (item.get('href') or '').startswith(('https://', 'http://'))
            and not is_sports(item.get('title'), item['href'], item['body'])]


def find_memes(category):
    try:
        hits = DDGS(timeout=5).text(f'{category} meme', max_results=8, safesearch='moderate')
    except (DDGSException, OSError):
        return []
    examples = [f"{item.get('title', '')}: {item['body'][:250]}" for item in usable_results(hits)]
    return list(dict.fromkeys(examples))[:4]


def find_sources(questions, category):
    found = False
    for query in questions:
        progress(2, f'Searching: {query}')
        try:
            results = DDGS().text(query, max_results=8)
        except (DDGSException, OSError):
            continue
        results = usable_results(results)
        if results:
            found = True
            yield query, results
    if found:
        return
    progress(2, 'Trying Wikipedia...')
    try:
        results = usable_results(wikipedia_results(category))
    except RuntimeError as error:
        progress(2, str(error))
        return
    if results:
        yield category, results
