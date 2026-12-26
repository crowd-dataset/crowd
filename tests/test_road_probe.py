"""Check the road probe's cuts (Pavlo, 2026-12-26: highway stretches between towns stayed in the segments): where a
video's signals hold the probe's track (road_scene), the open road it sees for quiet_min_s is cut whatever YOLO
counted, in any light, and a town it sees is kept; without the track the checks before it decide; a drive within
one town (ONE_PLACE) keeps everything; the notes' stretches are found by their three names; the probe's file loads.
Made-up signals, nothing is looked up. Run from the repo with the crowd env's python; PS_DIR names a folder with
another propose_segments.py to test (default: the repo's)."""
import os
import re
import sys

import numpy as np

sys.path[:0] = [os.environ.get('PS_DIR', os.getcwd()), os.getcwd()]
import propose_segments as ps  # noqa: E402
import road_probe  # noqa: E402

assert road_probe.W.shape == (512,) and road_probe.W.dtype == np.float32 and isinstance(road_probe.B, float)
assert ps.road_probe_ask() == {'probe': road_probe.W.tolist(), 'b': road_probe.B}

MIN = 60 * ps.FPS


def signals(minutes, sky=150.0, urban=4.0, street=1.0):
    """A steady drive of this many minutes, by day, with YOLO counting a town's worth of objects all through."""
    n = minutes * MIN
    rng = np.random.default_rng(1)
    return {'motion': np.full(n, 3.0), 'std': np.full(n, 50.0), 'ncc': 0.95 + 0.01 * rng.random(n),
            'sky': np.full(n, sky), 'urban': np.full(n // (ps.URBAN_EVERY_S * ps.FPS), urban),
            'street': np.full(n // (ps.URBAN_EVERY_S * ps.FPS), street)}


def track(minutes, road_from, road_to):
    """The probe's readings every TOWN_EVERY_S: the open road (0.05) from minute road_from to road_to, else a town
    (0.95)."""
    t = np.arange(ps.TOWN_EVERY_S / 2, minutes * 60, ps.TOWN_EVERY_S)
    return np.stack([t, np.where((t >= road_from * 60) & (t < road_to * 60), 0.05, 0.95)], 1)


def kept(segments):
    return [(s['start'], s['end']) for s in segments]


# 20 minutes, the open road from minute 5 to 15: cut though YOLO counts a town all through
sig = {**signals(20), 'road_scene': track(20, 5, 15)}
segments, notes = ps.propose(sig, ps.PARAMS)
assert 'open road 300-900s' in notes, notes
assert len(segments) == 2 and segments[0]['end'] <= 300 and segments[1]['start'] >= 900, kept(segments)
# ... also under a dim sky, where YOLO's counts are not read
segments, notes = ps.propose({**signals(20, sky=90.0), 'road_scene': track(20, 5, 15)}, ps.PARAMS)
assert 'open road 300-900s' in notes, notes
# without the track nothing is cut (the counts say town)
segments, notes = ps.propose(signals(20), ps.PARAMS)
assert len(segments) == 1 and not any(re.match(ps.QUIET_NOTE, x) for x in notes), (kept(segments), notes)
# a town the probe sees stays though YOLO counts nothing (a quiet street), which without the track is rural driving
quiet = signals(20, urban=0.0, street=0.0)
segments, notes = ps.propose({**quiet, 'road_scene': track(20, 0, 0)}, ps.PARAMS)
assert len(segments) == 1 and not any(re.match(ps.QUIET_NOTE, x) for x in notes), (kept(segments), notes)
assert any(x.startswith(('rural driving', 'highway driving')) for x in ps.propose(quiet, ps.PARAMS)[1])
# two minutes of open road are a gap between houses, not a cut (quiet_min_s)
segments, notes = ps.propose({**signals(20), 'road_scene': track(20, 5, 7)}, ps.PARAMS)
assert len(segments) == 1 and not any(x.startswith('open road') for x in notes), (kept(segments), notes)
# a drive within one town keeps everything
segments, notes = ps.propose(sig, ps.ONE_PLACE)
assert len(segments) == 1 and not any(x.startswith('open road') for x in notes), (kept(segments), notes)
# the notes' stretches by all three names
note = 'cut at 5s; open road 300-900s; rural driving 1000-1300s; highway driving 1400-1800s (cut: no town in view)'
assert re.findall(rf'{ps.QUIET_NOTE} (\d+)-(\d+)s', note) == [('300', '900'), ('1000', '1300'), ('1400', '1800')]
print('ok: the probe cuts the open road by day and under a dim sky, keeps a quiet town street, short gaps and a '
      'one-town drive; without its track the old checks decide')
