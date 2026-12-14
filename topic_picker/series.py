import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .picker import pick_topic

HISTORY = Path(__file__).resolve().parents[1] / 'data' / 'series_history.json'


def pick_series_topic(series, last_topic='', region='DE', *, on_pick=None):
    source = HISTORY if HISTORY.exists() else HISTORY.parent.parent / 'series_history.json'
    history = json.loads(source.read_text(encoding='utf-8')) if source.exists() else {}
    key = series.strip().casefold()
    if not isinstance(history, dict) or not isinstance(history.get(key, []), list):
        raise ValueError('Invalid series history.')
    titles = history.setdefault(key, [])
    if last_topic.strip() and titles[-1:] != [last_topic.strip()]:
        titles.append(last_topic.strip())
    topic, url = pick_topic(series, titles, region=region, on_pick=on_pick)
    titles.append(topic)
    HISTORY.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile('w', dir=HISTORY.parent, encoding='utf-8', delete=False) as temp:
        json.dump(history, temp, ensure_ascii=False, indent=2)
    Path(temp.name).replace(HISTORY)
    return topic, url
