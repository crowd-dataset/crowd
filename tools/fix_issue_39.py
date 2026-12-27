"""Fix issue 39 in the mapping files given (default: mapping.csv): `gmp` values that are not the product of the
locality's metropolitan area, and videos listed under a place they do not show. Safe to run twice: a gmp is changed only
while it still has the wrong value, a video moved only while it is under the wrong place.

The review hub's push does not take these changes from GitHub (review_hub.pull_github_mapping: new and removed videos
and segment times only), so run it on the hub's own mapping.csv too, or its next push undoes them:

    python -m tools.fix_issue_39 mapping.csv mapping-olena.csv mapping-pavlo.csv
"""
import csv
import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # top folder: propose_segments
import propose_segments as ps  # noqa: E402

# (locality, iso3): the national GDP found there; the first 21 are those of the issue, the other 9 equal a national
# GDP in a past World Bank release (WDI archives, NY.GDP.MKTP.CD) to the last digit
WRONG = {('Aleppo', 'SYR'): '23.62283', ('Beirut', 'LBN'): '20.99242', ('Bender', 'MDA'): '16.53944',
         ('Can Tho', 'VNM'): '429.716', ('Chișinău', 'MDA'): '16.53944', ('Colombo', 'LKA'): '84.356',
         ('Kampala', 'UGA'): '48.272', ('Luanda', 'AGO'): '84.722', ('Novi Sad', 'SRB'): '81.34266',
         ('Pristina', 'XKX'): '10.46822', ('Prizren', 'XKX'): '10.46822', ('Rabat', 'MAR'): '141.109',
         ('Reykjavík', 'ISL'): '31.02', ('Sarajevo', 'BIH'): '27.51478', ('Skopje', 'MKD'): '14.761',
         ('Tartu', 'EST'): '41.29125', ('Tiraspol', 'MDA'): '16.53944', ('Tirana', 'ALB'): '22.977',
         ('Tunis', 'TUN'): '48.529', ('Vitebsk', 'BLR'): '71.857', ('Yangon', 'MMR'): '64.815',
         ('Algiers', 'DZA'): '239.9', ('Damascus', 'SYR'): '8.98', ('Juba', 'SSD'): '11.997',
         ('Larnaca', 'CYP'): '33.88693', ('Limassol', 'CYP'): '33.88693', ('Nicosia', 'CYP'): '28.407',
         ('Niš', 'SRB'): '75.187', ('Podgorica', 'MNE'): '7.404', ('Šiauliai', 'LTU'): '77.836'}
# (locality, iso3): (value there, its metropolitan area's). About twice the urban area's (a region's?), Rome with Milan's
# value, Huntington Beach (Los Angeles area) with about that of Huntington, West Virginia, and Novopolotsk with that of
# Minsk, some 200 km away. New values: add_video.get_gmp (OECD); Huntington Beach as Anaheim, in the same area
CORRECTED = {('Aarhus', 'DNK'): ('54.927', '26.779'), ('Coimbra', 'PRT'): ('9.837', '5.327'),
             ('Fukuoka', 'JPN'): ('182.952', '87.868'), ('Huntington Beach', 'USA'): ('19.177', '1224.694'),
             ('Kaunas', 'LTU'): ('14.406', '8.593'), ('Malmö', 'SWE'): ('64.427', '30.339'),
             ('Novopolotsk', 'BLR'): ('19.913', ''), ('Rome', 'ITA'): ('233.596', '175.742'),
             ('Szczecin', 'POL'): ('13.822', '8.524'), ('Valencia', 'ESP'): ('64.435', '42.345'),
             ('Verona', 'ITA'): ('34.169', '18.981')}
GMP = {**{k: (v, '') for k, v in WRONG.items()}, **CORRECTED}
# video: (from, to) as (locality, state, iso3); each checked on frames of the video
MOVES = {'I7I97I5iukE': (('Wellington', 'UT', 'USA'), ('Auckland', '', 'NZL')),  # Mt Wellington
         'kFGZjq4aReM': (('Orlando', 'FL', 'USA'), ('Winnipeg', 'MB', 'CAN')),
         'EeBFciCDzFs': (('Detroit', 'MI', 'USA'), ('Riyadh', '', 'SAU')),
         'dROUnRdiPD0': (('Antwerp', '', 'BEL'), ('Amsterdam', '', 'NLD')),  # the GPS in the picture
         'QNCjmki7Fug': (('Cape Town', '', 'ZAF'), ('Johannesburg', '', 'ZAF')),  # its skyline; Rosebank
         '-gPFmDWgMGE': (('Los Angeles', 'CA', 'USA'), ('Longview', 'WA', 'USA')),
         '7dSyuSrpPBY': (('Mount Washington', 'KY', 'USA'), ('Baltimore', 'MD', 'USA'))}  # Mt Washington, Baltimore
FLAT = ('videos', 'vehicle_type', 'upload_date', 'channel')
NESTED = ('time_of_day', 'start_time', 'end_time')


def items(cell, nested):
    if nested:
        return re.findall(r'\[[^\[\]]*\]', cell[1:-1])
    return [x.strip() for x in cell[1:-1].split(',') if x.strip()]


def move(rows, video, place, to):
    """Put video, with its times and other values, at the end of the row of place `to`. False when it is not at
    `place`."""
    src, dst = (next((r for r in rows if (r['locality'], r['state'], r['iso3']) == k), None) for k in (place, to))
    if src is None or dst is None:  # a row left empty by a first run is gone
        return False
    if video not in items(src['videos'], False) or video in items(dst['videos'], False):
        return False
    n, m = len(items(src['videos'], False)), len(items(dst['videos'], False))
    k = items(src['videos'], False).index(video)
    for c in FLAT + NESTED:
        a, b = items(src[c], c in NESTED), items(dst[c], c in NESTED)
        assert (len(a), len(b)) == (n, m), f'{video}: {c} has another length than videos'
        dst[c] = '[' + ','.join(b + [a[k]]) + ']'
        src[c] = '[' + ','.join(a[:k] + a[k + 1:]) + ']'
    return True


def fix(path):
    with ps.plan_lock(path):
        with open(path, newline='', encoding='utf-8') as f:
            text = f.read()
        rows = list(csv.DictReader(io.StringIO(text)))
        end = '\r\n' if '\r\n' in text else '\n'

        def written():
            out = io.StringIO()
            w = csv.DictWriter(out, rows[0].keys(), lineterminator=end)
            w.writeheader()
            w.writerows(rows)
            return out.getvalue()

        assert written() == text, f'{path}: not written back the same, nothing changed'
        gmps = 0
        for r in rows:
            old, new = GMP.get((r['locality'], r['iso3']), (None, None))
            if old and r['gmp'] and float(r['gmp']) == float(old):
                r['gmp'], gmps = new, gmps + 1
        moved = [v for v, (a, b) in MOVES.items() if move(rows, v, a, b)]
        rows = [r for r in rows if items(r['videos'], False)]
        for n, r in enumerate(rows, 1):
            r['id'] = str(n)
        with open(path, 'w', newline='', encoding='utf-8') as f:
            f.write(written())
    print(f'{path}: {gmps} gmp values corrected, {len(moved)} videos moved, {len(rows)} rows')


if __name__ == '__main__':
    for p in sys.argv[1:] or ['mapping.csv']:
        fix(p)
