"""Check /reject_reason on a copy of a real plan: a whole video rejected with its reason in one request, the reason
kept in the plan and in the labels file (a test copy), changed by a second request, taken back by Undo, an unknown
reason and an unknown video refused; and the page shows the reason buttons. Run from the repo with the crowd env's
python; PS_DIR names a folder with another propose_segments.py to test (default: the repo's)."""
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

src = next(p for p in sorted(glob.glob('_output/proposals/*/plan.json'), key=os.path.getsize)
           if os.path.getsize(p) > 2000
           and any(not s.get('decision') and not s.get('applied')
                   for v in json.load(open(p)) for e in v.get('entries', []) for s in e['segments']))
tmp = '/tmp/reject_reason_test'
d = os.path.join(tmp, 'batch')
shutil.rmtree(tmp, ignore_errors=True)
os.makedirs(d)
shutil.copy(src, os.path.join(d, 'plan.json'))  # the plan alone: the page needs no pictures for this
plan_path = os.path.join(d, 'plan.json')
labels = os.path.join(tmp, 'labels.csv')
v = next(v for v in json.load(open(plan_path))
         if any(not s.get('decision') and not s.get('applied') for e in v.get('entries', []) for s in e['segments']))
port = 18998
code = ('import sys, webbrowser; webbrowser.open = lambda *a, **k: None; '
        f'sys.path.insert(0, {os.environ.get("PS_DIR", ".")!r}); import propose_segments as ps; '
        f'ps.LABELS = {labels!r}; ps.review({plan_path!r}, {port})')
srv = subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.DEVNULL,
                       stderr=open(os.path.join(tmp, 'server.log'), 'w'))


def post(path, body):
    return json.load(urllib.request.urlopen(urllib.request.Request(
        f'http://127.0.0.1:{port}/{path}', json.dumps(body).encode(), {'Content-Type': 'application/json'})))


def video():
    return next(x for x in json.load(open(plan_path)) if x['video'] == v['video'])


def refused(body, code):
    try:
        post('reject_reason', body)
    except urllib.error.HTTPError as e:
        return e.code == code
    return False


try:
    for _ in range(90):
        try:
            page = urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=5).read().decode()
            break
        except Exception:
            time.sleep(1)
    else:
        raise AssertionError('the page did not start: ' + open(os.path.join(tmp, 'server.log')).read()[-800:])
    assert page.count('onclick="rejectWhy(this)"') >= 9 and 'data-why="edited"' in page, 'no reason buttons'
    assert 'why chosen' not in page, 'a reason shown as chosen before any was given'
    assert post('reject_reason', dict(video=v['video'], reason='camera', position=12.34))['ok']
    after = video()
    segs = [s for e in after['entries'] for s in e['segments']]
    assert all(s.get('decision') == 'reject' for s in segs if not s.get('applied')), 'not all rejected'
    assert after['reject_reason'] == 'camera' and 'reject_note' not in after and after.get('undo')
    assert post('reject_reason', dict(video=v['video'], reason='other', note='  sticker on\nthe glass '))['ok']
    after = video()
    assert (after['reject_reason'], after['reject_note']) == ('other', 'sticker on the glass')
    rows = list(csv.DictReader(open(labels)))
    assert [r['label'] for r in rows] == ['reject:camera', 'reject:other: sticker on the glass'], rows
    assert rows[0]['video'] == v['video'] and rows[0]['position_s'] == '12.3' and rows[0]['on'] == '1'
    shown = urllib.request.urlopen(f'http://127.0.0.1:{port}/?rejected=1', timeout=30).read().decode()
    assert 'why chosen' in shown and 'sticker on the glass' in shown, 'the chosen reason is not shown'
    assert refused(dict(video=v['video'], reason='nonsense'), 400) and refused(dict(video='x', reason='camera'), 409)
    post('undo', dict(video=v['video']))
    post('undo', dict(video=v['video']))
    back = video()
    assert 'reject_reason' not in back and [s.get('decision') for e in back['entries'] for s in e['segments']] == \
        [s.get('decision') for e in v['entries'] for s in e['segments']], 'Undo did not take the rejection back'
    print(f'ok: {v["video"]} of {os.path.basename(os.path.dirname(src))} rejected with a reason, changed, shown, '
          'undone; bad requests refused')
finally:
    srv.terminate()
    shutil.rmtree(tmp, ignore_errors=True)
