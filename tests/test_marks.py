"""Check /mark on a copy of a real plan: marks reject their videos and never the channel (user, 2026-12-27), and the
page's counter turns red from MARKS_RED marked videos, not before, and back when a mark is taken off; not on a batch
of many channels. Run from the repo with the crowd env's python; PS_DIR names a folder with another
propose_segments.py to test (default: the repo's)."""
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request

sys.path.insert(0, os.environ.get('PS_DIR', '.'))
import propose_segments as ps  # noqa: E402


def undecided(plan):
    return [p for p in plan if p.get('entries') and not any(p.get(k) for k in ps.REVIEW_MARKS)
            and not any(s.get('decision') or s.get('applied') for e in p['entries'] for s in e['segments'])]


for src in sorted(glob.glob('_output/proposals/*/plan.json'), key=os.path.getsize):
    real = json.load(open(src)) if os.path.getsize(src) > 5000 else []
    if len(undecided(real)) >= 4:
        break
real = undecided(real)[:4]
for p in real:
    p['channel_id'] = 'UCtest'
tmp = tempfile.mkdtemp(prefix='marks_test')
d = os.path.join(tmp, 'batch')
os.makedirs(d)
plan_path = os.path.join(d, 'plan.json')
json.dump(real, open(plan_path, 'w'))
port = 18997
code = ('import sys, webbrowser; webbrowser.open = lambda *a, **k: None; '
        f'sys.path.insert(0, {os.environ.get("PS_DIR", ".")!r}); import propose_segments as ps; '
        f'ps.LABELS = {os.path.join(tmp, "labels.csv")!r}; ps.review({plan_path!r}, {port})')
srv = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.DEVNULL,
                       stderr=open(os.path.join(tmp, 'server.log'), 'w'))


def page():
    return urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=10).read().decode()


def mark(video, what):
    return json.load(urllib.request.urlopen(urllib.request.Request(
        f'http://127.0.0.1:{port}/mark', json.dumps(dict(video=video, what=what)).encode(),
        {'Content-Type': 'application/json'})))


RED = 'class="markcount many"'
try:
    for _ in range(90):
        try:
            text = page()
            break
        except OSError:
            time.sleep(1)
    else:
        raise AssertionError('the page did not start: ' + open(os.path.join(tmp, 'server.log')).read()[-800:])
    assert 'fetcher rejects' not in text and 'class="markcount"' in text and RED not in text
    a, b, c, _ = (p['video'] for p in real)
    assert mark(a, 'sped_up') == dict(ok=True, on=True)
    mark(b, 'sped_up')
    assert RED not in page(), 'red at two'
    mark(c, 'ghosts')
    assert RED in page(), 'not red at two sped up and one with ghosts'
    plan = json.load(open(plan_path))
    assert all(s['decision'] == 'reject' for p in plan if p['video'] in (a, b, c)
               for e in p['entries'] for s in e['segments']), 'a marked video not rejected'
    assert not os.path.exists(os.path.join(d, ps.CHANNEL_REJECTED)), 'the channel rejected'
    mark(c, 'ghosts')
    assert RED not in page(), 'still red with one taken off'
    mark(c, 'walk')
    assert RED in page(), 'walks not counted'
    plan = json.load(open(plan_path))
    plan[0]['channel_id'] = 'UCother'
    json.dump(plan, open(plan_path, 'w'))
    assert RED not in page(), 'red on a batch of two channels'
finally:
    srv.terminate()
print('ok')
