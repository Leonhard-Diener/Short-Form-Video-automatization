import json
from html import unescape
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

from ddgs import DDGS
from ddgs.exceptions import DDGSException

from .progress import progress
from .sports import is_sports


def wikipedia_results(category, language):
    if not (len(language) in (2, 3) and language.isascii() and language.isalpha()):
        raise ValueError('Invalid Wikipedia language code')
    base = f'https://{language.lower()}.wikipedia.org'
    url = base + '/w/rest.php/v1/search/page?' + urlencode({'q': category, 'limit': 8})
    request = Request(url, headers={
        'User-Agent': 'ShortFormVideo/0.1 (https://github.com/Leonhard-Diener/Short-Form-Video-automatization)',
    })
    try:
        with urlopen(request, timeout=10) as response:
            pages = json.load(response)['pages']
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f'Wikipedia search failed: {error}') from error
    return [{'href': base + '/wiki/' + quote(page['key']), 'title': page.get('title', ''),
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


def search(query, language=None):
    where = f'Wikipedia ({language})' if language else 'Web'
    progress(2, f'{where}: {query}')
    try:
        results = (wikipedia_results(query, language) if language else
                   DDGS(timeout=10).text(query, max_results=8))
    except (DDGSException, OSError, RuntimeError, ValueError) as error:
        progress(2, f'{where} search failed ({type(error).__name__}).')
        return []
    return usable_results(results)
