"""The speed audit's review queue on the status page (/speed): mapping videos that may be sped up, two short clips
each, to mark one by one.

The queue comes from outside the repo (mini ~/checks/speedaudit: a SpeedNet classifier scored 8-s windows of every
mapping video, rank.py ranks the videos, build_queue.py cuts the clips and calls save_queue). The page saves a decision
per video in the same file; nothing leaves the mapping by itself: taking out what was marked is a separate step.
"""
import contextlib
import fcntl
import json
import os
import re
import threading
import time

FILE = '_output/proposals/speed_review.json'
CLIPS = '_output/speed_review'
DECISIONS = {'sped': 'Sped up', 'part': 'Partly', 'real': 'Real time'}
OPEN, PER_PAGE = 'open', 24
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


def clip_path(video, t):
    return os.path.join(CLIPS, f'{video}_{t}.mp4')


def order(case):
    """Named a time-lapse in the title, then clear views, then snow, rain and dark ones (they score high at normal
    speed too); the highest score first in each."""
    return (not case.get('named'), case.get('view') not in ('clear', 'no clip'), -case['score'])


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


def valid_clip(name):
    return re.fullmatch(r'[A-Za-z0-9_-]{11}_\d+(\.\d+)?\.mp4', name)


def t(sec):
    sec = int(sec or 0)
    return f'{sec // 3600}:{sec // 60 % 60:02d}:{sec % 60:02d}' if sec >= 3600 else f'{sec // 60}:{sec % 60:02d}'


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Sped up?</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22>
<text y=%22.9em%22 font-size=%2290%22>⏩</text></svg>">
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1b1f24;--muted:#667085;--line:#e4e7ec;--link:#2563eb;--ok:#16a34a;--bad:#dc2626;
 --warn:#d97706}
:root[data-theme=dark]{--bg:#0f1115;--card:#171a21;--fg:#e6e8ec;--muted:#8b93a1;--line:#272c36;--link:#60a5fa;
 --ok:#4ade80;--bad:#f87171;--warn:#fbbf24}
*{box-sizing:border-box}body{margin:0;padding:16px;background:var(--bg);color:var(--fg);
 font:14px/1.4 system-ui,-apple-system,"Segoe UI",sans-serif}
a{color:var(--link);text-decoration:none}a:hover{text-decoration:underline}h1{font-size:20px;margin:0 0 4px}
.muted{color:var(--muted)}.small{font-size:12px}nav{margin:10px 0;display:flex;gap:14px;flex-wrap:wrap}
nav .on{font-weight:600;color:var(--fg)}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,430px),1fr));gap:12px}
.card{background:var(--card);border:2px solid var(--line);border-radius:12px;padding:8px 10px}
.card.sped{border-color:var(--bad)}.card.part{border-color:var(--warn)}.card.real{border-color:var(--ok)}
.clips{display:grid;grid-template-columns:1fr 1fr;gap:4px}.clips video{width:100%;aspect-ratio:16/9;background:#000;
 border-radius:6px;display:block}
.title{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;margin:6px 0 2px}
button{padding:5px 12px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--fg);
 cursor:pointer;font:inherit}
.b{display:flex;gap:6px;margin-top:6px;flex-wrap:wrap;align-items:center}
.sped button[data-d=sped]{background:var(--bad);color:#fff}.part button[data-d=part]{background:var(--warn);color:#fff}
.real button[data-d=real]{background:var(--ok);color:#fff}
input{flex:1;min-width:150px;padding:4px 6px;background:var(--bg);color:var(--fg);border:1px solid var(--line);
 border-radius:6px;display:none}.part input{display:block}.err{color:var(--bad)}
#rest{margin:16px 0;padding:9px 16px;font-weight:600}
#theme{position:fixed;right:12px;bottom:12px;z-index:9999;padding:6px 10px;border:1px solid var(--line);
border-radius:16px;background:var(--bg);color:var(--fg);font-size:13px;cursor:pointer}
</style>
{{ theme|safe }}
</head><body>
<h1>⏩ Sped up?</h1>
<div class="muted"><a href=".">pipeline status</a> · {{ v.total }} mapping videos a speed detector marked, the
 likeliest first; most of them are probably at normal speed · built {{ hm(v.built) if v.built else 'never' }}<br>
 Mark the sped-up ones, then "Rest of this page is real time". Choices are saved as you click; the mapping does not
 change until they are applied.</div>
<nav>{% for k, label in [('open', 'To check')] + decisions.items()|list %}<a href="?show={{ k }}"
 class="{{ 'on' if k == v.show }}">{{ label }} ({{ v.counts[k] }})</a>{% endfor %}</nav>
<div class="grid">{% for c in v.cases %}<div class="card {{ c.decision or '' }}" data-video="{{ c.video }}">
 <div class="clips">{% for w in c.clips %}<video muted loop playsinline preload="none"
  src="speed/clip/{{ c.video }}_{{ w[0] }}.mp4" title="{{ t(w[0] + 1) }}"></video>{% endfor %}</div>
 <div class="title" title="{{ c.title }}">{{ c.title or c.video }}</div>
 <div class="small muted">{{ c.rows[0].locality }}, {{ c.rows[0].country }}{{ ' +' ~ (c.rows|length - 1) if
  c.rows|length > 1 }} · score {{ '%.2f' % c.score }}
  {% if c.view in ('snow', 'rain', 'dark') %}· {{ c.view }}?{% endif %} · watch {% for w in c.clips %}<a
 target="_blank"
  href="https://youtu.be/{{ c.video }}?t={{ w[0]|int }}">{{ t(w[0]) }}</a> {% endfor %}</div>
 <div class="b">{% if c.applied %}<span class="muted">{{ decisions[c.decision] }}, applied</span>{% else %}
  {% for k, label in decisions.items() %}<button data-d="{{ k }}">{{ label }}</button>{% endfor %}
  <input placeholder="sped-up times, e.g. 1:20-2:30, 4:00-end" value="{{ c.note or '' }}">{% endif %}
  <span class="small err"></span></div></div>{% endfor %}</div>
{% if not v.cases %}<p class="muted">Nothing here.</p>{% endif %}
{% if v.show == 'open' and v.cases %}<button id="rest">Rest of this page is real time → next</button>{% endif %}
{% if v.pages > 1 %}<nav>{% if v.page > 1 %}<a href="?show={{ v.show }}&page={{ v.page - 1 }}">← previous</a>{%
 endif %}
 <span class="muted">page {{ v.page }} of {{ v.pages }}</span>
 {% if v.page < v.pages %}<a href="?show={{ v.show }}&page={{ v.page + 1 }}">skip to the next →</a>{% endif %}</nav>
{% endif %}
<script>
const seen = new IntersectionObserver(es => es.forEach(e => e.isIntersecting ? e.target.play().catch(() => {})
  : e.target.pause()), {rootMargin: '100px'});
document.querySelectorAll('video').forEach(v => seen.observe(v));
async function send(videos, decision, note) {
  try {
    const r = await fetch('speed/decide', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({videos, decision, note})});
    return r.ok ? '' : 'not saved: ' + r.status;
  } catch (e) { return 'not saved: no connection'; }
}
document.querySelectorAll('.card').forEach(card => {
  const err = card.querySelector('.err'), note = card.querySelector('input');
  card.querySelectorAll('button').forEach(b => b.onclick = async () => {
    const d = card.classList.contains(b.dataset.d) ? null : b.dataset.d;
    err.textContent = await send([card.dataset.video], d, note.value);
    if (err.textContent) return;
    card.classList.remove('sped', 'part', 'real');
    if (d) card.classList.add(d);
    if (d === 'part') note.focus();
  });
  if (note) note.onchange = async () => { err.textContent = await send([card.dataset.video], 'part', note.value); };
});
const rest = document.getElementById('rest');
if (rest) rest.onclick = async () => {
  const left = [...document.querySelectorAll('.card')].filter(c => !['sped', 'part', 'real'].some(
    d => c.classList.contains(d))).map(c => c.dataset.video);
  const err = left.length ? await send(left, 'real') : '';
  if (err) { rest.textContent = err; return; }
  history.scrollRestoration = 'manual';
  location.reload();
};
</script></body></html>"""


def _check():
    a, b, c = (dict(video=v, score=s, view=w, named=n) for v, s, w, n in (
        ('a', .9, 'snow', False), ('b', .5, 'clear', False), ('c', .1, 'clear', True)))
    assert [x['video'] for x in sorted([a, b, c], key=order)] == ['c', 'b', 'a']
    assert valid_clip('OtxpzrLcX1Y_62.4.mp4') and not valid_clip('../x.mp4') and not valid_clip('a/b_1.mp4')


if __name__ == '__main__':
    _check()
    print({k: n for k, n in view(OPEN, 1)['counts'].items()})
