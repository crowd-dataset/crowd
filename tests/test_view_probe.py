"""Check the kerb and forward probes' part in the proposals (Pavlo, 2026-12-27: "Train it", after waits at traffic
lights were cut as kerb stops): a kerb stop with the probe's score is cut where the score is sure enough for its
length (KERB_SURE) and a hint otherwise; one from signals before the probe (no score) is cut from KERB_CUT_S as
before; the signals keep the scores; the probes' file loads and is asked for by name. Made-up signals, nothing is
looked up. Run from the repo with the crowd env's python; PS_DIR names a folder with another propose_segments.py to
test (default: the repo's)."""
import os
import sys

import numpy as np

sys.path[:0] = [os.environ.get('PS_DIR', os.getcwd()), os.getcwd()]
import propose_segments as ps  # noqa: E402
import view_probe  # noqa: E402

for name in ('KERB', 'FORWARD'):
    W, B = getattr(view_probe, f'{name}_W'), getattr(view_probe, f'{name}_B')
    assert W.shape == (512,) and W.dtype == np.float32 and isinstance(B, float), name
    assert ps.view_probe_ask(name.lower()) == {'probe': W.tolist(), 'b': B}
assert not np.array_equal(view_probe.KERB_W, view_probe.FORWARD_W)

MIN = 60 * ps.FPS


def drive(kerb):
    """20 minutes of a steady drive by day in a town, with these kerb stops in its signals."""
    n = 20 * MIN
    rng = np.random.default_rng(1)
    return {'motion': np.full(n, 3.0), 'std': np.full(n, 50.0), 'ncc': 0.95 + 0.01 * rng.random(n),
            'sky': np.full(n, 150.0), 'urban': np.full(n // (ps.URBAN_EVERY_S * ps.FPS), 4.0),
            'street': np.full(n // (ps.URBAN_EVERY_S * ps.FPS), 1.0), 'kerb': ps.kerb_array(kerb)}


def result(kerb):
    segments, notes = ps.propose(drive(kerb), ps.PARAMS)
    return [(s['start'], s['end']) for s in segments], [x for x in notes if 'kerb' in x]


CUT, HINT = 'parked at the kerb 5:00-', 'stopped at the kerb? 5:00-'
# with the probe's score: 150 s is cut from 0.6, 90 s only from 0.9, 40 s never
for seconds, score, cut in ((150, 0.95, True), (150, 0.6, True), (150, 0.55, False), (90, 0.95, True), (90, 0.9, True),
                            (90, 0.85, False), (90, 0.6, False), (40, 0.99, False)):
    kept, notes = result([(300, 300 + seconds, score)])
    assert len(notes) == 1 and notes[0].startswith(CUT if cut else HINT), (seconds, score, notes)
    assert (len(kept) == 2 and kept[0][1] <= 300 and kept[1][0] >= 300 + seconds) if cut else len(kept) == 1, \
        (seconds, score, kept)
# without a score (signals from before the probe): cut from KERB_CUT_S, a hint under it
for seconds, cut in ((150, True), (ps.KERB_CUT_S, True), (90, False), (40, False)):
    kept, notes = result([(300, 300 + seconds)])
    assert len(notes) == 1 and notes[0].startswith(CUT if cut else HINT), (seconds, notes)
    assert len(kept) == (2 if cut else 1), (seconds, kept)
# no stops, and what the signals keep
assert result([]) == ([(0, 1200)], []) or result([])[1] == [], result([])
assert ps.kerb_array([]).shape == (0, 2) and ps.kerb_array([(1, 2, 0.7), (5, 9, 0.6)]).shape == (2, 3)
assert ps.kerb_array([(1, 2)]).shape == (1, 2)
rows = ps.kerb_rows({'kerb': np.array([[300.0, 450.0]])})
assert rows.shape == (1, 3) and np.isnan(rows[0, 2])
assert ps.kerb_rows({}).shape == (0, 3) and ps.kerb_rows({'kerb': ps.kerb_array([(1, 2, 0.7)])})[0, 2] == 0.7
assert ps.kerb_parked(150, 0.6) and not ps.kerb_parked(119, 0.89) and ps.kerb_parked(60, 0.9)
print('ok: kerb stops are cut by the probe\'s score for their length, hints otherwise; stops without a score as '
      'before; the probes\' file loads')
# _clip_stretches gives the score only when asked (the prompts' stops keep two columns)
real = ps._clip_scores
ps._clip_scores = lambda path, times, work_dir, scenes, ask=None, also=None: {t: 0.7 for t in times}
try:
    assert ps._clip_stretches('x', [(10.0, 50.0)], '.', ps.KERB_SCENES, 3, at=0.6) == [(10.0, 50.0)]
    assert ps._clip_stretches('x', [(10.0, 50.0)], '.', None, 3, at=0.5, ask={},
                              with_score=True) == [(10.0, 50.0, 0.7)]
    assert ps._clip_stretches('x', [(10.0, 50.0)], '.', None, 3, at=0.8, ask={}, with_score=True) == []
finally:
    ps._clip_scores = real
