"""Check that a marker moved on the review page during or after Apply reaches the mapping (user, 2026-12-27: Caledon,
RZwpv4TzU38), on copies of a real plan entry and the mapping, without lookups: moved before Apply, while a segment is
being added, between two segments and after it; not a row that holds another video; the plan's undo still has the move;
no lock left held. Run from the repo with the crowd env's python; PS_DIR names a folder with another
propose_segments.py to test (default: the repo's)."""
import csv
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.environ.get('PS_DIR', '.'))
import add_video  # noqa: E402
import propose_segments as ps  # noqa: E402

csv.field_size_limit(10 ** 9)
tmp = tempfile.mkdtemp(prefix='marker_test')
add_video.FILE_PATH = os.path.join(tmp, 'mapping.csv')
with open('mapping.csv', encoding='utf-8') as f, open(add_video.FILE_PATH, 'w', encoding='utf-8') as out:
    out.writelines(line for i, line in enumerate(f) if i < 40)
plan_path = os.path.join(tmp, 'batch', 'plan.json')
os.makedirs(os.path.dirname(plan_path))
ps.LABELS = os.path.join(tmp, 'labels.csv')
TOWN, V, W = ['Testdorp', None, 'Netherlands'], 'aaaaaaaaaa1', 'aaaaaaaaaa2'


def video(v, segs):
    return dict(video=v, title='Test', analysed=True, vehicle_type=0, upload_date='01012026', channel_id='UCtest',
                note='', located=True, entries=[dict(locality=TOWN, guessed=True, segments=[
                    dict(start=a, end=b, night=0, decision='approve') for a, b in segs])])


def reset(*videos):
    json.dump(list(videos), open(plan_path, 'w'))


def new_row(locality, state, country, aka=None, near=None, at=None):
    row = dict(add_video.load_csv(add_video.FILE_PATH).iloc[0])
    lat, lon = at or (52.0, 5.0)
    return {**row, 'locality': locality, 'state': None, 'country': country, 'iso3': 'NLD', 'locality_aka': '[]',
            'lat': lat, 'lon': lon}


add_video.new_locality_row = new_row
ps.near_others = lambda *a: None
ps.osm_aka = lambda *a: []
ps.webbrowser.open = lambda *a, **k: None
port = 18996
threading.Thread(target=ps.review, args=(plan_path, port), daemon=True).start()


def post(path, **data):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/{path}', json.dumps(data).encode(),
                                 {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(req, timeout=30))


def move(lat, lon, v=V):
    """As the page does: /at, then /at_mapping when the locality is applied."""
    out = post('at', video=v, entry=0, lat=lat, lon=lon)
    return post('at_mapping', video=v, entry=0)['mapping'] if out['applied'] else ''


def rows():
    with open(add_video.FILE_PATH, encoding='utf-8') as f:
        return [r for r in csv.DictReader(f) if r['locality'] == TOWN[0]]


def point():
    r, = rows()
    return float(r['lat']), float(r['lon'])


def apply():
    post('apply')
    for _ in range(120):
        out = json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/apply', timeout=10))
        if not out['running']:
            assert not out.get('error') and not any('not added' in x for x in out['log']), out
            return
        time.sleep(.25)
    raise AssertionError('Apply did not end')


def clear():
    """The mapping without the test's town."""
    df = add_video.load_csv(add_video.FILE_PATH)
    add_video.save_csv(df[df['locality'] != TOWN[0]], add_video.FILE_PATH)


reset(video(V, [(0, 100)]))
for _ in range(60):
    try:
        urllib.request.urlopen(f'http://127.0.0.1:{port}/', timeout=30).read()
        break
    except urllib.error.HTTPError:
        raise
    except OSError:
        time.sleep(.5)

assert move(52.1, 5.1) == '' and not rows()  # before Apply: the plan only, and Apply takes it
apply()
assert point() == (52.1, 5.1), point()
others = [r for r in open(add_video.FILE_PATH, encoding='utf-8') if 'Testdorp' not in r]
assert move(52.2, 5.2) == 'moved in the mapping too' and point() == (52.2, 5.2)  # after it
assert [r for r in open(add_video.FILE_PATH, encoding='utf-8') if 'Testdorp' not in r] == others, 'other rows changed'
p, = json.load(open(plan_path))
assert p['entries'][0]['at'] == [52.2, 5.2] and len(p['undo']) >= 2, 'the move is not in the undo'

add_segments, sent = ps.apply_segments, []


def during(*a):
    """The marker moved while a segment is added: after its row was made, before it is marked applied."""
    add_segments(*a)
    sent.append(move(52.0 + len(sent) / 10 + .3, 5.3))


ps.apply_segments = during
clear()
reset(video(V, [(0, 100)]))
apply()
assert sent == [''] and point() == (52.3, 5.3), (sent, point())
clear()
sent.clear()
reset(video(V, [(0, 100), (200, 300)]))  # between two segments: the first is applied, its row moves at once
apply()
assert sent[1] == 'moved in the mapping too' and point() == (52.4, 5.3), (sent, point())
ps.apply_segments = add_segments

clear()
reset(video(V, [(0, 100)]), video(W, [(0, 100)]))  # two videos of the batch in the town: one row, moved from either
apply()
assert move(52.6, 5.6, W) == 'moved in the mapping too' and point() == (52.6, 5.6)
reset(json.load(open(plan_path))[0])  # W is not this batch's any more: the row is not this page's to move
assert 'other videos' in move(52.7, 5.7) and point() == (52.6, 5.6)
clear()
assert 'has no Testdorp' in move(52.7, 5.7) and not rows()
done = []
t = threading.Thread(target=lambda: [done.append(1) for _ in [0] if [ps.plan_lock(x).__enter__() for x in (
    plan_path, add_video.FILE_PATH)]], daemon=True)
t.start()
t.join(5)
assert done, 'a lock is still held'
print('ok')
