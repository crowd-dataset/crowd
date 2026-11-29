"""Build the queue of channels done before whose new uploads run_channels.py fetches once the sheet is done.

    python refresh_queue.py

In this order (user, 2026-10-10): 1. the channels subscribed to (_output/subscriptions/channels.txt, "channel id
@handle" per line, read from youtube.com/feed/channels) that have videos in the mapping, or none yet but upload
drives; 2. the sheet's Processed channels and its Offline ones that are online again; 3. its Not finished ones.
Phases 1 and 2 fetch the uploads newer than the channel's newest video in the mapping, phases 3 and 6 every video
not in it. Phase 6 (user, 2026-10-13): the channels added to the sheet from the mapping ("added from the mapping" in
Comments), all their videos not in the mapping, older ones too (user, 2026-11-06; new uploads only before), after
phases 4 and 5 of an earlier queue, which are kept; last of all come the drives through several towns held back in
the plans (run_channels.deferred_todo). Channels whose only country is Russia
are Olena's and left out, as are those whose column E (Processed by) names her (run_channels.OTHERS_BY). Phase 7
(user, 2026-11-28; `--subscriptions-again`, kept by later rebuilds): the subscriptions of phase 1 again, their uploads
newer than the mapping's newest, under keys of their own (run_channels.queue_key) as phase 1's are done. Phase 8
(user, 2026-11-29; `--light`, kept too): the light channels (propose_segments.LIGHT_CHANNELS) in full, every video
not in the mapping, analysed only for parked stops and day and night, under keys 'refresh:URL#light'. Writes
run_channels.REFRESH_QUEUE ([{url, country, name, why, phase, new_only}]) and a readable list beside the
subscriptions.
"""
import collections
import json
import os
import re

import add_video
import propose_segments as ps
import run_channels as rc

SUBSCRIPTIONS = '_output/subscriptions/channels.txt'
SUMMARY = '_output/subscriptions/refresh_queue.md'
HANDLES = '_output/subscriptions/channel_ids.json'  # sheet URL -> channel id (None: no such channel now)
# a drive in the title; walks, rides and talks are something else
DRIVE_TITLE = re.compile(r'\bdriv|dash ?cam|road ?trip|\bpov\b.*\b(?:car|road)|\bhighway\b|\bby car\b', re.I)


def channel_id(url, known):
    """The channel id of a sheet URL (/channel/UC..., @handle), None when YouTube has no such channel now."""
    if url in known:
        return known[url]
    m = re.search(r'/channel/(UC[\w-]{22})', url)
    if m:
        found = ps._api('channels', part='id', id=m.group(1)).get('items')
    else:
        handle = re.search(r'/@([^/?]+)', url)
        found = ps._api('channels', part='id', forHandle='@' + ps.unquote(handle.group(1))).get('items') \
            if handle else None
    known[url] = found[0]['id'] if found else None
    return known[url]


def has_uploads(channel):
    """Whether a channel has any public video (an Offline row whose handle came back with none: Dashcamgh)."""
    try:
        return bool(ps._api('playlistItems', part='id', playlistId='UU' + channel[2:], maxResults=1).get('items'))
    except RuntimeError as e:
        if 'cannot be found' in str(e):  # a channel that never uploaded has no uploads playlist
            return False
        raise


def drives(channel, share=0.3):
    """Whether a channel's latest 30 uploads are mostly drives by their titles (share of them or more)."""
    items = ps._api('playlistItems', part='snippet', playlistId='UU' + channel[2:], maxResults=30).get('items', [])
    titles = [i['snippet']['title'] for i in items]
    return bool(titles) and sum(bool(DRIVE_TITLE.search(t)) for t in titles) >= share * len(titles)


def main():
    df = add_video.load_csv(add_video.FILE_PATH)
    mapped, countries = collections.Counter(), collections.defaultdict(collections.Counter)
    for chans, country in zip(df['channel'], df['country']):
        for c in str(chans).strip('[]').split(','):
            if c.strip().startswith('UC'):
                mapped[c.strip()] += 1
                countries[c.strip()][country] += 1
    try:
        with open(HANDLES) as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    queue, left_out, seen = [], [], set()
    others = set()  # the sheet's channels marked by someone run_channels.OTHERS_BY names: theirs, whatever the status

    def add(cid, url, country, why, phase, new_only=True, in_sheet=True):
        if cid in seen:
            return
        seen.add(cid)
        # "India, USA", "Europe", "Mix": the country most of its mapped videos are in
        if rc.COUNTRY.get(country, country) not in ps.COUNTRIES:
            country = ''
        if not country and countries[cid]:
            (top, n), total = countries[cid].most_common(1)[0], sum(countries[cid].values())
            # ... with a clear majority; a channel spread over many (driveeurope: Japan 4 and France 4 of 16, so
            # Japan, and its "Basel to Geneva" became Switzerland; user, 2026-10-19) gets its home town's country
            country = top if 2 * n > total else ((home := ps.channel_home(cid, df, {})) and home[2]) or top
        if country.strip().lower() == 'russia':
            left_out.append((url, "Russia only: Olena's"))
            return
        if cid in others:
            left_out.append((url, "column E (Processed by) names Olena: hers"))
            return
        queue.append({'url': url, 'country': country, 'name': rc.channel_name(url), 'why': why, 'phase': phase,
                      'new_only': new_only, 'in_sheet': in_sheet})

    # the sheet's channels by id; its URLs keep the search a channel was done with (…/search?query=driving)
    sheet, listed = {}, set()  # listed: every channel the sheet has, whatever its status
    for n, url, status, country in rc.sheet_rows():
        if any(name in rc.PROCESSED_BY.get(url, '').lower() for name in rc.OTHERS_BY):
            try:
                others.add(channel_id(url, known))
            except RuntimeError:
                pass
        added = rc.from_mapping(url)  # left blank until a machine or Olena checks its new uploads (2026-10-28)
        if status not in ('Processed', 'Offline', 'Not finished') and not (added and status in ('', 'Processing')):
            try:
                listed.add(channel_id(url, known))
            except RuntimeError:
                pass
            continue
        try:
            cid = channel_id(url, known)
        except RuntimeError as e:
            left_out.append((url, f'not looked up: {e}'))
            continue
        if cid is None:
            if status != 'Offline':
                left_out.append((url, f'row {n}: no such channel on YouTube now'))
            continue  # Offline and still gone
        sheet.setdefault(cid, (n, url, status, country))
        listed.add(cid)
    # in this order (user, 2026-10-10): 1. the subscriptions, 2. new uploads of the sheet's processed channels
    # (and of those online again), 3. the not finished ones, all their videos not in the mapping
    for line in open(SUBSCRIPTIONS):
        cid, handle = line.split()[:2]
        n, url, status, country = sheet.get(cid, (None, f'https://www.youtube.com/{handle}/videos', None, ''))
        if status == 'Not finished':
            continue  # last, with the not finished ones
        # a subscription the sheet lacks gets a row there once it is worked on (user, 2026-10-12)
        if mapped[cid]:
            add(cid, url, country, f'subscription: {mapped[cid]} videos in the mapping', 1, in_sheet=cid in listed)
            continue
        try:
            drive = drives(cid)
        except RuntimeError as e:
            left_out.append((url, f'subscription: not looked up ({e}): run this again'))
            continue
        if drive:
            add(cid, url, country, 'subscription: uploads drives, none in the mapping yet', 1, in_sheet=cid in listed)
        else:
            left_out.append((url, 'subscription: its latest uploads are no drives'))
    for cid, (n, url, status, country) in sheet.items():
        if rc.from_mapping(url) and status in ('Processed', '', 'Processing'):
            continue  # phase 6, below
        if status == 'Processed' and not mapped[cid]:
            left_out.append((url, f'row {n}: processed, but none of its videos is in the mapping'))
        elif status in ('Processed', 'Offline'):
            try:
                if status == 'Offline' and not has_uploads(cid):  # back, but with nothing to fetch
                    left_out.append((url, f'row {n}: offline, and the channel has no videos'))
                    continue
            except RuntimeError as e:
                left_out.append((url, f'row {n}: not looked up ({e}): run this again'))
                continue
            add(cid, url, country, f'sheet row {n}: ' + ('processed' if status == 'Processed' else 'online again'), 2)
    for cid, (n, url, status, country) in sheet.items():
        if status == 'Not finished':
            add(cid, url, country, f'sheet row {n}: not finished', 3, new_only=False)
    try:  # phases an earlier queue was given by hand (4, 5: highway-titled videos analysed after all), kept
        with open(rc.REFRESH_QUEUE) as f:
            queue += [q for q in json.load(f) if q.get('phase') in (4, 5, 7, 8)]
    except (OSError, ValueError):
        pass
    for cid, (n, url, status, country) in sheet.items():
        if rc.from_mapping(url) and status in ('Processed', '', 'Processing'):
            if mapped[cid]:
                add(cid, url, country, f'sheet row {n}: added from the mapping', 6, new_only=False)
            else:
                left_out.append((url, f'row {n}: added from the mapping, but none of its videos is in it now'))
    with open(HANDLES, 'w') as f:
        json.dump(known, f, indent=1)
    with open(rc.REFRESH_QUEUE + '.tmp', 'w') as f:
        json.dump(queue, f, indent=1)
    os.replace(rc.REFRESH_QUEUE + '.tmp', rc.REFRESH_QUEUE)
    with open(SUMMARY, 'w') as f:
        f.write(f'# Channels to fetch again ({len(queue)}), in this order\n\n'
                + ''.join(f"- {q['phase']}. {q['name']} ({q['country']}): {q['why']}"
                          f"{'' if q['new_only'] else ', all its videos not in the mapping'}\n" for q in queue)
                + f'\n# Left out ({len(left_out)})\n\n' + ''.join(f'- {u}: {why}\n' for u, why in left_out))
    print(f'{len(queue)} channels queued, {len(left_out)} left out: see {SUMMARY}')


def subscriptions_again(tag):
    """Adds phase 7 to the queue: each subscription of phase 1 not rejected, for its uploads newer than the mapping's
    newest, under the key 'refresh:URL#TAG' (run_channels.queue_key), so workers claim and fetch it afresh. Entries
    with that tag already there are kept as they are."""
    with open(rc.REFRESH_QUEUE) as f:
        queue = json.load(f)
    state = rc.load_state()
    have = {q.get('key') for q in queue}
    added = []
    for q in [q for q in queue if q.get('phase') == 1]:
        key = f"refresh:{q['url']}#{tag}"
        if key in have or (state.get('refresh:' + q['url']) or {}).get('status') == 'rejected':
            continue
        added.append(dict(q, phase=7, new_only=True, key=key, why=f"subscription again ({tag}): new uploads"))
    with open(rc.REFRESH_QUEUE + '.tmp', 'w') as f:
        json.dump(queue + added, f, indent=1)
    os.replace(rc.REFRESH_QUEUE + '.tmp', rc.REFRESH_QUEUE)
    print(f'{len(added)} subscriptions queued again as phase 7 ({tag})')


def light_channels(urls, skip=()):
    """Adds phase 8 to the queue: each light channel of urls (its sheet or queue URL; propose_segments.LIGHT_CHANNELS)
    in full under the key 'refresh:URL#light'; skip: URLs left where they are (a worker already on them). Their phase 7
    entries not started anywhere go (phase 8 covers them)."""
    with open(rc.REFRESH_QUEUE) as f:
        queue = json.load(f)
    state = rc.load_state()
    have = {q.get('key') for q in queue}
    known = {q['url'].rstrip('/'): q for q in queue}
    added = []
    for url in urls:
        if url in skip or not ps.light_channel(url):
            continue
        key = f'refresh:{url}#light'
        if key in have:
            continue
        old = known.get(url.rstrip('/'), {})
        added.append(dict(url=url, country=old.get('country', ''), name=old.get('name') or rc.channel_name(url),
                          why='light channel: every video not in the mapping, stops and day and night only', phase=8,
                          new_only=False, in_sheet=old.get('in_sheet', True), key=key))
    lights = {q['url'] for q in added}
    queue = [q for q in queue if not (q.get('phase') == 7 and q['url'] in lights and q.get('key') not in state)]
    with open(rc.REFRESH_QUEUE + '.tmp', 'w') as f:
        json.dump(queue + added, f, indent=1)
    os.replace(rc.REFRESH_QUEUE + '.tmp', rc.REFRESH_QUEUE)
    print(f'{len(added)} light channels queued as phase 8: {", ".join(q["name"] for q in added)}')


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] == ['--light']:  # --light URL ... [--skip URL ...]
        rest = sys.argv[2:]
        cut = rest.index('--skip') if '--skip' in rest else len(rest)
        light_channels(rest[:cut], skip=rest[cut + 1:])
    elif sys.argv[1:2] == ['--subscriptions-again']:
        subscriptions_again(sys.argv[2] if len(sys.argv) > 2 else __import__('time').strftime('%Y-%m-%d'))
    else:
        main()
