"""overlay_speedup's steady rule (2026-12-24): a clock running at 1.15x or more all the way is a sped-up video;
real time, real time with small cuts (7Mo0SxO_O3U) and a few misread digits are not. Run from the repo with the crowd
env's python."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import propose_segments as ps  # noqa: E402


def clock(rates, step=30):
    """The signals of a video whose clock, read every `step` s to the whole second, runs at these rates."""
    t = np.arange(len(rates) + 1) * step + 10
    return {'clock': np.column_stack([t, np.floor(30000 + np.r_[0, np.cumsum(np.array(rates) * step)])])}


for rate in (1.2, 1.25, 1.3):
    said = ps.overlay_speedup(clock([rate] * 9))
    assert said and abs(float(said.split('steadily ')[1].split('x')[0]) - rate) < 0.04, (rate, said)  # (whole seconds)
assert ps.overlay_speedup(clock([2.0] * 9))  # the old rule's
assert ps.overlay_speedup(clock([1.2] * 7 + [121.2, 1.2, 7.2, 1.2]))  # cuts between (gNodSF31iyQ)
assert ps.overlay_speedup(clock([1.2] * 20, 60))
for real in ([1.0] * 9, [1.0] * 6 + [1.2, 1.0, 3.0], [1.1] * 9, [1.0, 1.17, 1.33, 1.17, 1.0, 1.17, 1.17, 1.33, 0.9],
             [1.2, 1.2], [1.0] * 5 + [1.2] * 4):
    assert ps.overlay_speedup(clock(real)) is None, real
assert ps.overlay_speedup({}) is None
print('ok')
