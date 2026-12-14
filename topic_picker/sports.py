import re
from urllib.parse import unquote


# The Trends RSS feed has no reliable category field. Check the linked coverage too.
SPORTS = re.compile(
    r'\b(?:sport\w*|(?:motor|winter|wasser|rad|renn|kampf|leistungs|extrem)sport\w*|'
    r'athletes?|athletik|athletics|stadiums?|stadion|stadien|'
    r'\w*(?:football|fußball|fussball|bundesliga|tennis|hockey|basketball|handball|volleyball)\w*|'
    r'soccer|baseball|cricket|rugby|golf|boxing|boxen|mma|ufc|wrestling|darts|biathlon|'
    r'cycling|marathon|skiing|skispringen|olympi\w*|paralympi\w*|esports?|'
    r'formula\s*(?:1|one)|formel\s*1|f1|motogp|nascar|grand prix|super bowl|'
    r'world cup|weltmeister\w*|europameister\w*|wm|dfb|dfl|fifa|uefa|nfl|nba|nhl|mlb|'
    r'premier league|champions league|europa league|la liga|serie a|süper lig|playoffs?|'
    r'fc|fcb|bvb|vfb|vfl|bayern m[üu]nchen|bayern munich|real madrid|werder bremen|'
    r'kicker|espn|torwart|torsch\w*|anpfiff|spieltag|elfmeter|pokal\w*|nationalmannschaft|'
    r'quarterback|touchdowns?|goalkeeper|penalty shootout|hat trick|matchday)\b', re.I)


def is_sports(*fields):
    return any(SPORTS.search(unquote(text).replace('-', ' ').replace('_', ' '))
               for text in fields if text)
