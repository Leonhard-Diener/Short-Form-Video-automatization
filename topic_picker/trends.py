import re
from http.client import HTTPException
from urllib.request import urlopen
from xml.etree import ElementTree

from .sports import is_sports


def trending_searches(region):
    if len(region) != 2 or not region.isascii() or not region.isalpha():
        raise ValueError('Use a two-letter Google Trends region, e.g. DE or US.')
    url = f'https://trends.google.com/trending/rss?geo={region.upper()}'
    try:
        with urlopen(url, timeout=5) as response:
            feed = ElementTree.fromstring(response.read(512_000))
    except (OSError, HTTPException, ElementTree.ParseError, LookupError, ValueError):
        return []
    trends = {}
    for item in feed.findall('./channel/item')[:20]:
        term = item.findtext('title', '').strip()
        if re.search(r'\s+(?:[-–—]|vs\.?|gegen|versus)\s+', term, re.I):
            continue
        if is_sports(*item.itertext()):
            continue
        headline = item.findtext('{*}news_item/{*}news_item_title', '').strip()[:150]
        if term:
            trends[term[:100]] = headline
    return [{'search': term, 'headline': headline} for term, headline in trends.items()]
