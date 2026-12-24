"""Check parse_gps on overlay texts tesseract read from dashcam videos: each format the pipeline knows, the
longitude-first one, and numbers from two OCR lines that are no position (2026-10-23: Maracaibo's dashcam).
Run from the repo with the crowd env's python."""
import pandas as pd

import propose_segments as ps

cases = {
    'W71.6482,N10.6686': (10.6686, -71.6482),
    '2024-12-05 10:01:25 47/ W71.6482,N10.6686': (10.6686, -71.6482),
    'N40.12345 W75.12345': (40.12345, -75.12345),
    '40.12345N 75.12345W': (40.12345, -75.12345),
    '40.123456, -75.123456': (40.123456, -75.123456),
    'GARMIN 29-05-2021 12:05:10 49.29065 -123.13081': (49.29065, -123.13081),
    'lat: 23.18409 lon: 120.48879': (23.18409, 120.48879),
    # a colon after the hemisphere, OCR's ",." and a space after the point (kpGeawJLR3o, 2026-11-17)
    'N:51,.8796 W:2.2013 7 - - 16-10-2026 08:40:06': (51.8796, -2.2013),
    'N:51.8798 W:2. 1963': (51.8798, -2.1963),
    'N: 3 of 12, E: 2 x': None,
    # tesseract's slips without the digit list: "£" for E, ":" or a space for the point, "°" for the minutes mark
    '15:04:58 26km/h N52°4\'36.9", £4°20°8.07" MiVue 886': (52 + 4 / 60 + 36.9 / 3600, 4 + 20 / 60 + 8.07 / 3600),
    '102km/h N52°2\'51 0", £4°29\'0:36" MiVue 886': (52 + 2 / 60 + 51 / 3600, 4 + 29 / 60 + 0.36 / 3600),
    '100km/h N52°3\'27.0", £4°23184" MiVue 886': None,
    # degrees, minutes and seconds (MiVue): the minutes mark lost, and one-digit minutes with it read as "*"
    # (1e3yQC3x8rU, 2026-12-19)
    'N 24°22\'25.2" E 120°35\'20.4"': (24 + 22 / 60 + 25.2 / 3600, 120 + 35 / 60 + 20.4 / 3600),
    'N 24°2240.2" E 120°3520.4"': (24 + 22 / 60 + 40.2 / 3600, 120 + 35 / 60 + 20.4 / 3600),
    'N52*5*3,00" E4*2044,3" MVue 886': (52 + 5 / 60 + 3 / 3600, 4 + 20 / 60 + 44.3 / 3600),
    # longitude first before a word starting with a hemisphere's letter: the channel's name on the overlay
    # (q_UnGMtGKMs's towns in the Red Sea, 2026-12-24)
    'E22.808036 N37.571814 WINDLESS 03/08/2025 04:43:07': (37.571814, 22.808036),
    '£22.808036 N37.571814 WINDLESS': (37.571814, 22.808036),
    '22.808036N 37.571814E WINDLESS': (22.808036, 37.571814),
    '10.6686\n\x0c\n1.6482': None,  # the end of one line and a cut-off number on the next
    '': None,
}
for text, want in cases.items():
    got = ps.parse_gps(text)
    assert got == want or (got and want and all(abs(a - b) < 1e-9 for a, b in zip(got, want))), (text, got, want)
# a track's signs and order from the localities it may be in: longitude read as latitude (q_UnGMtGKMs, 2026-12-24)
greece = pd.DataFrame({'lat': [37.565535], 'lon': [22.807961]})
assert ps.gps_fit([(10, 22.811015, -37.5696)], greece) == [(10, 37.5696, 22.811015)]
assert ps.gps_fit([(10, 37.5696, 22.811015)], greece) == [(10, 37.5696, 22.811015)]
assert ps.gps_fit([(10, 22.9, 43.2)], pd.DataFrame({'lat': [-22.9], 'lon': [-43.2]})) == [(10, -22.9, -43.2)]
assert ps.gps_fit([(10, 22.811015, 120.5)], greece) is None
assert ps._name_key(ps._greek_latin('Μύλοι')) == 'myloi' and ps._greek_latin('Ναύπλιο') == 'nafplio'
print('ok')
