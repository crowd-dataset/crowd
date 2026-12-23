"""The walking check's review queue on the status page (/walks): mapping videos that may be filmed on foot, each with
its 12 frames, to mark one by one.

The queue comes from outside the repo (mini ~/checks/walkcheck: walk_probe scored 12 frames of the mapped segments of
every mapping video that no review plan holds; build_queue.py fetches the sheets and calls save_queue). As on /speed
(speed_review), the page saves a decision per video; nothing leaves the mapping by itself.
"""
import contextlib
import fcntl
import json
import os
import re
import threading
import time

import speed_review

FILE = '_output/proposals/walk_review.json'
SHEETS = '_output/walk_review'
DECISIONS = {'walk': 'A walk', 'part': 'Partly', 'drive': 'Not a walk'}
OPEN, PER_PAGE = 'open', 24
BICYCLE = 4  # vehicle_type of a bicycle: a ride on a path looks like a walk to the probe, so those go last
_lock = threading.Lock()


@contextlib.contextmanager
def locked():
    """One writer at a time: the page and a rebuild of the queue run in separate processes."""
    with _lock, open(FILE + '.lock', 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def load():
    if not os.path.exists(FILE):
        return dict(built=None, cases=[])
    with open(FILE) as f:
        return json.load(f)


def save(data):
    with open(FILE + '.tmp', 'w') as f:
        json.dump(data, f, indent=1)
    os.replace(FILE + '.tmp', FILE)


def order(case):
    """Bicycles last, then the most frames on foot first."""
    return case.get('vehicle') == BICYCLE, -case['frames'], -case['score']


def save_queue(cases):
    """Replaces the queue, keeping each video's decision and every decided video no longer in it; how many it kept."""
    with locked():
        old = {c['video']: c for c in load()['cases'] if c.get('decision')}
        new = {c['video'] for c in cases}
        for c in cases:
            o = old.get(c['video'], {})
            c.update({k: o[k] for k in ('decision', 'note', 'decided', 'applied') if k in o})
        cases = cases + [c for v, c in old.items() if v not in new]
        save(dict(built=time.time(), cases=sorted(cases, key=order)))
    return len(old)


def decide(videos, decision, note=None):
    """Saves the decision (None to undo it) for the videos, and the note when one is given; how many were found. An
    applied one stays as it is."""
    if decision not in DECISIONS and decision is not None:
        raise ValueError(decision)
    videos, n = set(videos), 0
    with locked():
        data = load()
        for c in data['cases']:
            if c['video'] in videos and not c.get('applied'):
                c['decision'], c['decided'] = decision, time.time()
                if note is not None:
                    c['note'] = str(note)[:500]
                n += 1
        if n:
            save(data)
    return n


def view(show, page):
    """What the page shows: the cases of one kind (open, or a decision), PER_PAGE at a time."""
    data = load()
    cases = data['cases']
    counts = {OPEN: sum(not c.get('decision') for c in cases)}
    counts.update({d: sum(c.get('decision') == d for c in cases) for d in DECISIONS})
    show = show if show in counts else OPEN
    sel = [c for c in cases if (c.get('decision') or OPEN) == show]
    pages = max(1, -(-len(sel) // PER_PAGE))
    page = min(max(1, page), pages)
    return dict(cases=sel[(page - 1) * PER_PAGE:page * PER_PAGE], counts=counts, show=show, page=page, pages=pages,
                built=data['built'], total=len(cases))


def valid_sheet(name):
    return re.fullmatch(r'[A-Za-z0-9_-]{11}\.jpg', name)


# /speed's page with sheets for clips and this queue's words, each swap checked: a change there must not pass unseen
SWAPS = [
    ('<title>Sped up?</title>', '<title>Walks?</title>'), ('⏩</text>', '🚶</text>'), ('⏩ Sped up?', '🚶 Walks?'),
    ('mapping videos a speed detector marked, the\n likeliest first; most of them are probably at normal speed',
     'mapping videos that look filmed on foot,\n the likeliest first, bicycles last'),
    ('Mark the sped-up ones, then "Rest of this page is real time"',
     'Mark the walks, then "Rest of this page is no walk"'),
    ('''<div class="clips">{% for w in c.clips %}<video muted loop playsinline preload="none"
  src="speed/clip/{{ c.video }}_{{ w[0] }}.mp4" title="{{ t(w[0] + 1) }}"></video>{% endfor %}</div>''',
     '''<a target="_blank" href="https://youtu.be/{{ c.video }}?t={{ c.start }}"><img loading="lazy"
  style="width:100%;border-radius:6px;display:block" src="walks/sheet/{{ c.video }}.jpg" alt="12 frames"></a>'''),
    ('''score {{ '%.2f' % c.score }}
  {% if c.view in ('snow', 'rain', 'dark') %}· {{ c.view }}?{% endif %} · watch {% for w in c.clips %}<a
 target="_blank"
  href="https://youtu.be/{{ c.video }}?t={{ w[0]|int }}">{{ t(w[0]) }}</a> {% endfor %}</div>''',
     '''{{ c.frames }} of 12 frames on foot
  · {{ c.minutes }} min{{ ' · bicycle' if c.vehicle == 4 }}</div>'''),
    ('sped-up times, e.g.', 'walking times, e.g.'),
    ('Rest of this page is real time → next', 'Rest of this page is no walk → next'),
    ("fetch('speed/decide'", "fetch('walks/decide'"), ("send(left, 'real')", "send(left, 'drive')"),
    ("remove('sped', 'part', 'real')", "remove('walk', 'part', 'drive')"),
    ("!['sped', 'part', 'real'].some(", "!['walk', 'part', 'drive'].some("),
    ('.card.sped{', '.card.walk{'), ('.card.real{', '.card.drive{'),
    ('.sped button[data-d=sped]', '.walk button[data-d=walk]'),
    ('.real button[data-d=real]', '.drive button[data-d=drive]')]


def _page():
    page = speed_review.PAGE
    for a, b in SWAPS:
        if page.count(a) != 1:
            raise ValueError(f'speed_review.PAGE has {page.count(a)} of {a[:60]!r}')
        page = page.replace(a, b)
    return page


PAGE = _page()


def _check():
    a, b, c = (dict(video=v, score=s, frames=n, vehicle=k) for v, s, n, k in (
        ('a', .9, 12, BICYCLE), ('b', .5, 6, 0), ('c', .6, 9, 0)))
    assert [x['video'] for x in sorted([a, b, c], key=order)] == ['c', 'b', 'a']
    assert valid_sheet('OtxpzrLcX1Y.jpg') and not valid_sheet('../x.jpg')
    assert 'speed/' not in PAGE and 'sped' not in PAGE


if __name__ == '__main__':
    _check()
    print(view(OPEN, 1)['counts'])
