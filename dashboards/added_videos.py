"""How many videos each person added to the dataset on each of the last DAYS days, for the review hub.

    python dashboards/added_videos.py [WORK] [OUT]   # nightly, by build_dataset_page.sh after analysis.py

WORK is the dataset page's copy (default ~/dataset-page/work), with analysis_data/video_contributors.csv, which
analysis.py has just brought up to date (who added each video and when: utils/analytics/contributors.py). OUT
(default _output/proposals/added_videos.json next to this repo's top folder): {built, people: [names, most videos
first], days: [{day: YYYY-MM-DD, counts: {name: videos}}, newest first, every day of the DAYS, none added too]}.
Days are this machine's local dates. A video applied in review counts on the day of its first Apply (the plans of
PLANS), not the day of the commit that pushed it: reviews of an evening were often pushed the next morning, so the
days came out one late (user, 2026-10-31). The credit stays with whoever it is.
"""
import collections
import csv
import glob
import json
import os
import sys
import time

from datetime import date, datetime, timedelta
from pathlib import Path

DAYS = 10
WORK = os.path.expanduser('~/dataset-page/work')
OUT = str(Path(__file__).resolve().parent.parent / '_output/proposals/added_videos.json')
PLANS = str(Path(__file__).resolve().parent.parent / '_output/proposals')  # the review plans, CHANNEL/plan.json
MAPPING = str(Path(__file__).resolve().parent.parent / 'mapping.csv')  # the one the review pages on mini apply to
FORM_MAPPING = str(Path(__file__).resolve().parent.parent / 'mapping-pavlo.csv')  # the add_video form's on mini
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.analytics.contributors import MAIN, reviewers, video_ids  # noqa: E402  (mapping.csv's: Pavlo)


def applied_times(plans=PLANS):
    """video -> when a segment of it was first applied in review (a plan's applied is that time since 2026-11-01,
    True before), or first saved by the add_video form (form_added.json, add_video.note_added). Before that, the
    night a video first was in the mapping backups (applied_backfill.json, made once
    on 2026-10-31 from lin5080's backups of mini: noon of the day before that night's 01:30 backup)."""
    try:
        with open(os.path.join(plans, 'applied_backfill.json')) as f:
            times = json.load(f)
    except (OSError, ValueError):
        times = {}
    try:  # ... and videos saved by the add_video form on mini (mapping-pavlo.csv): the day of that save
        with open(os.path.join(plans, 'form_added.json')) as f:
            for video, t in json.load(f).items():
                times[video] = min(t, times.get(video, t))
    except (OSError, ValueError):
        pass
    for path in glob.glob(os.path.join(plans, '*', 'plan.json')):
        try:
            with open(path) as f:
                plan = json.load(f)
        except (OSError, ValueError):
            continue
        for p in plan:
            for t in (s.get('applied') for e in p.get('entries', []) for s in e['segments']):
                if isinstance(t, (int, float)) and not isinstance(t, bool):
                    times[p['video']] = min(t, times.get(p['video'], t))
    return times


def build(work=WORK, out=OUT, today=None, plans=PLANS, mapping=MAPPING, form_mapping=FORM_MAPPING):
    today = today or date.today()
    days = [(today - timedelta(days=i)).isoformat() for i in range(DAYS)]
    applied = applied_times(plans)
    counts = collections.defaultdict(collections.Counter)  # day -> who -> videos
    known = set()
    others = reviewers()  # videos Shadab or Olena added on the hub, in Pavlo's files too (user, 2026-12-25)
    contributors = os.path.join(work, 'analysis_data', 'video_contributors.csv')
    with open(contributors, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            known.add(r['video'])
            added = datetime.fromisoformat(r['added_utc'].replace('Z', '+00:00')).timestamp()
            # a later Apply is another segment of a video added before
            day = datetime.fromtimestamp(min(added, applied.get(r['video'], added))).date().isoformat()
            if day in days:
                who = r['contributor']
                counts[day][others.get(r['video'], who) if who == MAIN else who] += 1
    # added since analysis.py last made video_contributors.csv: the day's reviews before the next night (user,
    # 2026-12-08: "Tue 8 Dec (so far) shows nothing"): the videos of MAPPING it lacks, on the day of their first Apply
    # or form save, or else (applied before Applies had a time again, 2026-12-08) the day it was made; and form saves
    # not merged into MAPPING yet. On mini both go to Pavlo's files (mapping.csv, mapping-pavlo.csv)
    made = datetime.fromtimestamp(os.path.getmtime(contributors)).date().isoformat()
    try:
        with open(mapping, encoding='utf-8') as f:
            have = video_ids(f.read())
    except OSError:
        have = set()
    new = have - known
    try:  # (form saves not merged yet)
        with open(form_mapping, encoding='utf-8') as f:
            have |= video_ids(f.read())
    except OSError:
        pass
    # ... only those in a mapping file: four form saves of 2026-12-10 counted while a correction script had copied
    # mapping.csv over mapping-pavlo.csv without them (user: "they should show up under Pavlo"); such videos are
    # listed as lost instead, for the hub to say so
    recent = {v for v, t in applied.items() if v not in known and datetime.fromtimestamp(t).date().isoformat() >= made}
    new |= recent & have
    try:
        with open(os.path.join(plans, 'form_added.json')) as f:
            form = set(json.load(f))
    except (OSError, ValueError):
        form = set()
    lost = sorted((recent & form) - have)
    for video in new:
        day = datetime.fromtimestamp(applied[video]).date().isoformat() if video in applied else made
        if day in days:
            counts[day][others.get(video, MAIN)] += 1
    total = sum(counts.values(), collections.Counter())
    data = dict(built=time.time(), people=[who for who, _ in total.most_common()],
                days=[dict(day=d, counts=dict(counts[d])) for d in days], lost=lost)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + '.tmp', 'w') as f:
        json.dump(data, f)
    os.replace(out + '.tmp', out)
    return data


if __name__ == '__main__':
    d = build(*sys.argv[1:3])
    print(f"videos added in the last {len(d['days'])} days:", ', '.join(
        f"{who} {sum(x['counts'].get(who, 0) for x in d['days'])}" for who in d['people']) or 'none')
