"""Work through the channels sheet continuously with the latest propose_segments.py.

From the bottom of the sheet, every channel with no status (column B) is processed chunk by chunk, its row set to
"Processing" so that someone working on the sheet in parallel leaves it alone (and rows others set are left
alone here); each chunk
runs propose_segments.py as a new process, so changes to it apply from the next chunk on. A channel whose videos
are all proposed waits for review and the next channel starts. Progress is kept in
_output/proposals/channels.json, and the batches left to review are listed in _output/proposals/to_review.md.

The sheet cannot be written from here (it needs a Google login): lines starting with "SHEET:" say which row to
set to "Processing" (started here), "Processed" (all its videos proposed) or "Rejected" (it edits its drives),
with "Claude+Pavlo" in column E (Processed by).

    python run_channels.py [--chunk 15] [--max-minutes 110]
"""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import select
import shlex
import socket
import subprocess
import sys
import threading
import time

import requests

import propose_segments as ps

SHEET_CSV = ('https://docs.google.com/spreadsheets/d/18O6C0Ar-JxLoqsrbuSwKAHLOVVkZd26OdEiaIBPoCww'
             '/export?format=csv&gid=0')
SHEET_ID = '18O6C0Ar-JxLoqsrbuSwKAHLOVVkZd26OdEiaIBPoCww'
SHEET_KEY = 'google_sheets_key.json'  # a Google service account's key: only on the reviewing machine, never committed
ROOT = '_output/proposals'
STATE = os.path.join(ROOT, 'channels.json')
TO_REVIEW = os.path.join(ROOT, 'to_review.md')
PAUSE = os.path.join(ROOT, 'pause')  # created while the user travels (Travel calendar)
# the worker's buttons on the pipeline page (dashboards/pipeline_status.py; user, 2026-11-10), apart from PAUSE so
# Resume there never ends a pause for travel or a crowd-city run: Pause lets the running batch finish, then waits;
# Stop ends the running batch at once, then waits; Resume removes both
PAGE_PAUSE = os.path.join(ROOT, 'pause_page')
STOP = os.path.join(ROOT, 'stop')
# the refresh queue's channels claimed on the reviewing machine, one folder each (relative to its home there), so two
# workers never start the same channel between two syncs (user, 2026-11-10: lin5080's two workers joined phase 6)
CLAIMS_HOST, CLAIMS = 'mini', 'crowd-claims'
# the sheet changes still to make, [{row, url, status, by}], for whoever edits the sheet (the hourly check)
SHEET_TODO = os.path.join(ROOT, 'sheet_todo.json')
# channels done before whose new uploads come once the sheet's are all done ([{url, country, name, why}],
# refresh_queue.py; user, 2026-10-10)
REFRESH_QUEUE = os.path.join(ROOT, 'refresh_queue.json')
# the sheet's short country names, as the mapping writes them
COUNTRY = {'USA': 'United States', 'US': 'United States', 'UK': 'United Kingdom', 'UAE': 'United Arab Emirates',
           'Korea': 'South Korea'}
SHEET_COUNTRY = {'United States': 'USA', 'United Kingdom': 'UK', 'United Arab Emirates': 'UAE'}  # as the sheet writes
BLOCKED_WAIT_S = 15 * 60
SILENT_BATCH_S = 45 * 60  # a batch silent this long is stuck (the longest analysis so far: 7 min)
PAUSED_S = 180  # the silence check's own loop stood still this long (it waits 60 s at most): the routine was paused
# a long video may stay silent this part of its length (nOJ658hOlKM, 10 h: stopped at 45 min 31 times in a row on
# mini, 2026-10-16/17; mini analyses an hour of footage in about 6 min)
SILENT_SHARE = 0.5
LONG_VIDEO = re.compile(r'long video: (\d+) min')
ANALYSING = re.compile(r'\] analysing (\S+)')
IDLE_WAIT_S = 10 * 60
QUOTA_WAIT_S = 60 * 60  # the API quota resets at midnight Pacific time


def log(msg):
    print(f'{time.strftime("%H:%M")} {msg}', flush=True)


def rest(left):
    """Waits out this machine's rest from YouTube (ps.rest_machine), a line every 30 min (the pages call a log
    silent for an hour stalled). It ends early once the rest file is gone (deleted after new cookies, 2026-12-12:
    lin5080's workers slept on until the old end)."""
    end, said = time.time() + left, 0.0
    while (left := min(end - time.time(), ps.machine_rest_left())) > 0:
        if time.time() - said >= 30 * 60:
            said = time.time()
            log(f'YouTube asks to sign in: this machine rests from YouTube until '
                f'{time.strftime("%H:%M", time.localtime(end))} (all its workers; a fresh cookies.txt helps)')
        time.sleep(min(left, 60))


PROCESSED_BY = {}  # channel url -> column E (Processed by), as last read


COMMENTS = {}  # sheet URL -> its Comments column (D), filled by sheet_rows


def sheet_rows():
    """[(row number, channel url, status, country)] of the channels sheet."""
    r = requests.get(SHEET_CSV, timeout=60)
    r.raise_for_status()
    rows = list(csv.reader(io.StringIO(r.content.decode('utf-8'))))
    PROCESSED_BY.update({row[0].strip(): row[4].strip() if len(row) > 4 else '' for row in rows[1:] if row})
    COMMENTS.update({row[0].strip(): row[3].strip() if len(row) > 3 else '' for row in rows[1:] if row})
    return [(n, row[0].strip(), row[1].strip(), row[2].strip() if len(row) > 2 else '')
            for n, row in enumerate(rows[1:], 2) if row and row[0].strip()]


def channel_name(url):
    """The folder name propose_segments.py gives the channel."""
    return ps.channel_folder(url)


def country_of(url, sheet_country):
    """The channel's country as the mapping writes it: from the sheet, else the country the channel gives on
    YouTube; None when neither says."""
    name = COUNTRY.get(sheet_country, sheet_country)
    if name in ps.COUNTRIES:
        return name
    handle = re.search(r'youtube\.com/@([^/?]+)', url)
    try:
        items = ps._api('channels', part='snippet', forHandle=handle.group(1)).get('items') if handle else None
        code = items[0]['snippet'].get('country') if items else None
    except Exception:  # no key, quota, network: the channel waits for a country in the sheet
        code = None
    if code:
        for c in ps.COUNTRIES:
            if ps.common.get_iso2_country_code(ps.common.correct_country(c)) == code:
                return c
    return None


def review_counts(name):
    """(videos with something left to decide, videos proposed) in the channel's plan."""
    path = os.path.join(ROOT, name, 'plan.json')
    if not os.path.exists(path):
        return 0, 0
    with open(path) as f:
        plan = [p for p in json.load(f) if 'entries' in p]
    waiting = sum(any(not s.get('decision') and not s.get('applied') for e in p['entries'] for s in e['segments'])
                  for p in plan)
    return waiting, len(plan)


def load_state():
    if os.path.exists(STATE):
        with open(STATE) as f:
            return json.load(f)
    return {}


def save_state(state):
    # channels added meanwhile by sync_workers.py (the workers' channels) stay
    state = {**load_state(), **state}
    tmp = STATE + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, STATE)


def write_to_review(state):
    """The batches left to review, with the command that opens each."""
    lines = ['# Batches to review', '']
    for url, c in state.items():
        waiting, proposed = review_counts(c['name'])
        if waiting:
            done = 'all videos proposed' if c['status'] == 'to review' else 'still being processed'
            lines += [f"- **{c['name']}** (sheet row {c['row']}): {waiting} of {proposed} videos to review, {done}",
                      f"  `/Users/pavlo/opt/anaconda3/bin/python propose_segments.py --review "
                      f"{ROOT}/{c['name']}/plan.json`"]
    if len(lines) == 2:
        lines.append('Nothing to review.')
    with open(TO_REVIEW, 'w') as f:
        f.write('\n'.join(lines) + '\n')


OURS = ('', 'Processing')  # sheet statuses of a channel this routine works on
WHO = 'Claude+Pavlo'  # column E (Processed by) of the channels this routine works on
BY = f', column E (Processed by) to {WHO}'


FROM_MAPPING = 'added from the mapping'  # Comments (column D) of the rows added from the mapping: queue phase 6


def from_mapping(url):
    """Whether the sheet row of url was added from the mapping (its videos were in the mapping before it was on the
    sheet): its new uploads are queue phase 6, never a new channel of the sheet, even with column B blank (user,
    2026-10-28: those not checked yet are blank; Olena takes them from the bottom, the machines from the top)."""
    return COMMENTS.get(url, '').startswith(FROM_MAPPING)


def ours(url, status):
    """Whether this routine may set the sheet row of url: blank or "Processing", or marked by it before (a channel
    found sped up after it was "Processed")."""
    return status.get(url, '') in OURS or PROCESSED_BY.get(url) == WHO


def refresh_rounds(state):
    """The refresh entries of state (deferred ones aside), one a channel, one in progress first: a channel fetched in
    two rounds has two entries (queue_key), and both wrote the sheet: annabawebtv, in progress on mini and its light
    round rejected on lin4080, had row 1066 go from Processing to Processed and back every 10 min (user,
    2026-12-25)."""
    first = {'processing': 0, 'to review': 1, 'reviewed': 1, 'rejected': 2}
    found = {}
    for c in state.values():
        url = c.get('url')
        if c.get('refresh') and not c.get('deferred') and url and (
                url not in found or first.get(c['status'], 3) < first.get(found[url]['status'], 3)):
            found[url] = c
    return list(found.values())


def write_sheet_todo(state, sheet):
    """The status (column B) and Processed by (column E) the sheet should show for the channels worked on here
    and does not yet, in SHEET_TODO."""
    status = {url: s for _, url, s, _ in sheet}
    # Processed once all its videos are proposed, before the review (user, 2026-10-09)
    want = {'processing': 'Processing', 'to review': 'Processed', 'reviewed': 'Processed', 'rejected': 'Rejected'}
    # the row the sheet has the channel in now: rows deleted above it move it up (duplicates removed, 2026-10-13)
    now_at = {u: n for n, u, _, _ in sheet}
    todo = [{'row': now_at.get(url, c['row']), 'url': url, 'status': want[c['status']], 'by': WHO,
             'comment': c.get('comment', '')}
            for url, c in state.items()
            if c['status'] in want and not c.get('refresh') and ours(url, status)
            and (status.get(url, '') != want[c['status']] or PROCESSED_BY.get(url, '') != WHO)]
    # a subscription the sheet lacks: a new row (user, 2026-10-12), then kept up to date like the others
    rows, new = {u: n for n, u, _, _ in sheet}, unlisted()
    todo += [{'row': rows.get(c['url']), 'url': c['url'], 'status': want[c['status']], 'by': WHO,
              'comment': c.get('comment') or 'from the subscriptions',
              'country': c.get('country') or new[c['url']].get('country', '')}
             for c in refresh_rounds(state) if c['url'] in new and c['status'] in want
             and (status.get(c['url']) != want[c['status']] or PROCESSED_BY.get(c['url'], '') != WHO)]
    # a row added from the mapping, left blank until checked: "Processing" once a machine here takes its new
    # uploads, so Olena leaves it, then "Processed" (the review's rejections too: the channel is checked)
    others, checked = others_channels(), {**want, 'rejected': 'Processed'}
    todo += [{'row': now_at[c['url']], 'url': c['url'], 'status': checked[c['status']], 'by': WHO, 'comment': ''}
             for c in refresh_rounds(state) if c['url'] in now_at
             and from_mapping(c['url']) and c['status'] in checked and ours(c['url'], status)
             and not theirs(c['url'], others)
             and (status.get(c['url']) != checked[c['status']] or PROCESSED_BY.get(c['url'], '') != WHO)]
    if todo and os.path.exists(SHEET_KEY):  # the reviewing machine enters them itself
        try:
            todo = write_sheet(todo)
        except Exception as e:  # noqa: BLE001 (the API down or the key revoked: entered by hand meanwhile)
            log(f'SHEET: could not write through the Sheets API ({type(e).__name__}: {str(e)[:200]})')
    with open(SHEET_TODO + '.tmp', 'w') as f:
        json.dump(todo, f, indent=1)
    os.replace(SHEET_TODO + '.tmp', SHEET_TODO)


def unlisted():
    """{url: refresh queue entry} of the queue's channels the sheet lacks (refresh_queue.py: subscriptions)."""
    try:
        with open(REFRESH_QUEUE) as f:
            return {q['url']: q for q in json.load(f) if q.get('in_sheet') is False}
    except (OSError, ValueError):
        return {}


def write_sheet(todo):
    """Enter the sheet's to-do items (column B status, E Processed by, D the comment when D is empty: the user's
    own comments stay) through the Sheets API with the service account key SHEET_KEY (user, 2026-10-12; the sheet
    is shared with the account as editor). A row whose column A is no longer the channel (rows inserted since) is
    left for the next read. Returns the items not entered."""
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2 import service_account
    creds = service_account.Credentials.from_service_account_file(
        SHEET_KEY, scopes=['https://www.googleapis.com/auth/spreadsheets'])
    api, session = f'https://sheets.googleapis.com/v4/spreadsheets/{SHEET_ID}/values', AuthorizedSession(creds)
    for t in [t for t in todo if t['row'] is None]:  # a channel the sheet lacks: a row with all it knows
        session.post(f'{api}/A:E:append', timeout=60, params={'valueInputOption': 'USER_ENTERED',
                                                              'insertDataOption': 'INSERT_ROWS'},
                     json={'values': [[t['url'], t['status'],
                                       SHEET_COUNTRY.get(t.get('country', ''), t.get('country', '')),
                                       t['comment'], t['by']]]}
                     ).raise_for_status()
        log(f"SHEET: added {t['url']} ({t['status']}, {t.get('country', '')}) as a new row through the Sheets API")
    todo = [t for t in todo if t['row'] is not None]
    if not todo:
        return []
    got = session.get(f'{api}:batchGet', timeout=60, params={
        'ranges': [f'A{t["row"]}:E{t["row"]}' for t in todo]})
    got.raise_for_status()
    data, left = [], []
    for t, cells in zip(todo, got.json()['valueRanges']):
        row = (cells.get('values') or [[]])[0] + [''] * 5
        if row[0].strip().rstrip('/') != t['url'].rstrip('/'):
            left.append(t)
            continue
        data += [{'range': f'B{t["row"]}', 'values': [[t['status']]]},
                 {'range': f'E{t["row"]}', 'values': [[t['by']]]}]
        if t['comment'] and not row[3].strip():
            data.append({'range': f'D{t["row"]}', 'values': [[t['comment']]]})
    if data:
        session.post(f'{api}:batchUpdate', timeout=60,
                     json={'valueInputOption': 'USER_ENTERED', 'data': data}).raise_for_status()
        entered = ', '.join(f"row {t['row']} {t['status']}" for t in todo if t not in left)
        log('SHEET: entered through the Sheets API: ' + entered)
    for t in left:
        log(f"SHEET: row {t['row']} is no longer {t['url']}: not entered (rows inserted?), looked up again later")
    return left


def check_reviews(state, sheet):
    """Ask for the sheet to show what happens here, until it does: "Processing" for channels started here,
    "Processed" for channels all proposed and all reviewed, "Rejected" for channels that edit their drives."""
    status = {url: s for _, url, s, _ in sheet}
    for url, c in state.items():
        if c['status'] == 'to review' and review_counts(c['name'])[0] == 0:
            c['status'] = 'reviewed'
        if c.get('refresh'):  # new uploads of a channel done before: the sheet stays as it is
            continue
        if c['status'] == 'processing' and status.get(url) == '':
            log(f"SHEET: set row {c['row']} ({url}) to Processing{BY}")
        for done, word in (('to review', 'Processed'), ('reviewed', 'Processed'), ('rejected', 'Rejected')):
            if c['status'] == done and ours(url, status) and status.get(url, '') != word:
                log(f"SHEET: set row {c['row']} ({url}) to {word}{BY}")
            elif c['status'] == done:
                c['status'] = 'marked'


def on_hotspot():
    """Connected through an iPhone's Personal Hotspot (it always hands out 172.20.10.x; macOS hides the Wi-Fi
    name)."""
    if sys.platform != 'darwin':  # a worker machine on the campus network has no hotspot
        return False
    # its full path: cron's PATH has no /sbin (the sync runner failed to start 72 times on 2026-11-10)
    r = subprocess.run(['/sbin/route', '-n', 'get', 'default'], capture_output=True, text=True)
    return 'gateway: 172.20.10.' in r.stdout


# drives within one city first, on every machine (user, 2026-10-13): the others are held back in the plans and
# proposed after everything else (deferred_todo), also after the videos over an hour and the highway drives, whose
# passes hold back such drives too (user, 2026-12-23: "postpone drives between multiple cities till later")
SINGLE_CITY_FIRST = True
# footage from outside the US first (user, 2026-10-16): the sheet's and the refresh queue's channels in other
# countries, then theirs in the US (a US channel started here waits, its videos are not dropped), then the
# held-back drives through several localities
US_LATER = True
US_NAMES = ps.US_NAMES
# refresh queue phases taken before everything else on a machine whose --phases include them (user, 2026-10-23:
# "prioritise" phase 1, the subscriptions): before the sheet, a channel started here and US_LATER
FIRST_PHASES = {1}
# channels of these countries wait, "paused" in the state (user, 2026-10-16: none from Russia for now); taken off
# the set, they go on by themselves
PAUSED_COUNTRIES = {'russia'}


def note_stuck(vid):
    """Counts a batch stopped as stuck on video vid in ps.STUCK_FILE, where propose_segments.py leaves the video out
    once ps.STUCK_SKIP is reached; the new count."""
    stuck = ps.stuck_counts()
    stuck[vid] = int(stuck.get(vid) or 0) + 1
    with open(ps.STUCK_FILE + '.tmp', 'w') as f:
        json.dump(stuck, f, indent=1, sort_keys=True)
    os.replace(ps.STUCK_FILE + '.tmp', ps.STUCK_FILE)
    return stuck[vid]


def run_chunk(url, country, chunk, single_city=False, new_only=False, deferred=False):
    """One batch of the channel with the latest code; its output, streamed. single_city: only drives within one
    city (set "single_city": true for the channel in channels.json)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith('MallocStackLogging')}  # macOS: "can't turn off
    # malloc stack logging because it was not enabled" from every python the app's environment starts
    if os.path.exists('cookies.txt'):
        env.setdefault('YT_DLP_COOKIES', 'cookies.txt')
    cmd = [sys.executable, '-u', 'propose_segments.py', '--channel', url, '--country', country,
           '--limit', str(chunk)] + (['--single-city'] if single_city else []) + (['--new-only'] if new_only else []) \
        + (['--deferred'] + ([deferred] if isinstance(deferred, str) else []) if deferred else [])
    out = []
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as proc:
        fd, pending, last, done, silent = proc.stdout.fileno(), b'', time.time(), False, SILENT_BATCH_S
        video = None  # the video being analysed
        tick = time.time()
        while not done:
            # a read that never returns (a connection dropped mid-request, 2026-10-09) must not hold the routine;
            # raw reads, so no line waits in a buffer select cannot see
            ready, _, _ = select.select([fd], [], [], min(60, silent))
            # time this loop itself stood still is no silence of the batch's: wsl_yield.py pauses the crowd user's
            # jobs while someone uses win5090's desktop (wsl5090b 2026-11-27: paused 10:00-10:41, its batch then
            # stopped as stuck at 10:44, the video's analysis lost; 54 h of such stops on wsl5090 in 4 weeks)
            if time.time() - tick > PAUSED_S:
                last += time.time() - tick
            tick = time.time()
            if not ready:
                if time.time() - last > silent:
                    proc.terminate()
                    n = note_stuck(video) if video else 0
                    log(f'the batch printed nothing for {silent // 60:.0f} min (stuck?): stopped it'
                        + (f' (on {video}, stuck {n} times' if video else '')
                        + ('; left out from now on)' if video and n >= ps.STUCK_SKIP else ')' if video else ''))
                    break
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            last = time.time()
            *lines, pending = (pending + chunk).split(b'\n')
            for line in (raw.decode(errors='replace') + '\n' for raw in lines):
                long = LONG_VIDEO.search(line)
                if (m := ANALYSING.search(line)):
                    video = m[1]
                if long or '] analysing ' in line:  # the next video: its own limit
                    silent = max(SILENT_BATCH_S, int(long[1]) * 60 * SILENT_SHARE) if long else SILENT_BATCH_S
                # stop downloading at once; the batch continues later
                if on_hotspot() or os.path.exists(PAUSE) or os.path.exists(STOP):
                    proc.terminate()
                    out.append('switched to the hotspot or paused\n')
                    done = True
                    break
                if 'Warning' not in line:
                    print(f'{time.strftime("%H:%M")}   ' + line.rstrip()[:200], flush=True)
                    out.append(line)
    return ''.join(out)


CHANNEL_IDS = '_output/subscriptions/channel_ids.json'  # sheet URL -> channel id (refresh_queue.py, sync_workers.py)
NEXT_ARGS = os.path.join(ROOT, 'next_args.json')  # ["--rows", "0/2", ...]: this machine's options from its next batch
TAKEN = os.path.join(ROOT, 'taken.json')  # the channels any machine works or worked on (sync_workers.py)
# column E (Processed by) names whose channels no machine here touches, as Russia's (user, 2026-10-28: Olena adds
# their videos by hand with the add_video form, taking channels from the bottom of the refresh queue)
OTHERS_BY = ('olena',)


def same_url(url):
    return url.split('?')[0].rstrip('/').removesuffix('/videos').lower()


def others_channels():
    """(urls, channel ids, sheet URL -> id) of the sheet's channels someone in OTHERS_BY marked in column E: left
    to them whatever their status, also one a machine here had started (the sheet as last read)."""
    urls = {same_url(u) for u, by in PROCESSED_BY.items() if any(n in by.lower() for n in OTHERS_BY)}
    try:
        with open(CHANNEL_IDS) as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    return urls, {cid for u, cid in known.items() if cid and same_url(u) in urls}, known


def theirs(url, others):
    urls, ids, known = others
    return same_url(url) in urls or known.get(url) in ids


def claim_key(key):
    return hashlib.sha1(key.encode()).hexdigest()


def claim(key, me=None):
    """Whether this worker may start the refresh queue's channel key: it claims it on CLAIMS_HOST first (mkdir there
    is atomic), so the first worker to ask gets it and every other one skips it. True when CLAIMS_HOST cannot be
    reached: TAKEN, sent with each sync, still keeps the workers apart then."""
    me = me or f'{socket.gethostname()}:{os.getcwd()}'
    d = f'{CLAIMS}/{claim_key(key)}'
    cmd = (f'mkdir -p {CLAIMS} && if mkdir {d} 2>/dev/null; then printf %s {shlex.quote(me)} > {d}/by; fi; '
           f'cat {d}/by 2>/dev/null')
    try:
        r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', CLAIMS_HOST, cmd],
                           capture_output=True, text=True, timeout=60)
    except (subprocess.SubprocessError, OSError):
        return True
    if r.returncode not in (0, 1):  # 255: ssh failed (1: cat found no "by" yet, another worker writing it)
        return True
    return r.stdout.strip() == me


def done_before(url, sheet, state):
    """Another sheet row (or link) of the same channel that someone did or is doing, else None: @Drivesights1 (row
    823) is UCjaZ_Lko0XB49cCs-bnlz4A (row 836). Compared: the sheet's rows with any status, the channels in state and
    those all machines are on (TAKEN, from sync_workers.py)."""
    import refresh_queue  # imports this module
    try:
        with open(CHANNEL_IDS) as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    try:
        with open(TAKEN) as f:
            taken = set(json.load(f))
    except (OSError, ValueError):
        taken = set()
    rows = {u: n for n, u, status, _ in sheet if status}
    others = (set(rows) | taken | {c.get('url') or k for k, c in state.items()}) - {url}
    try:
        cid = refresh_queue.channel_id(url, known)
        for u in others:  # each looked up once (one API unit apiece), then kept
            if u not in known and not u.startswith('refresh:'):
                refresh_queue.channel_id(u, known)
    except RuntimeError:  # no API key or quota: start it
        return None
    finally:
        os.makedirs(os.path.dirname(CHANNEL_IDS), exist_ok=True)
        with open(CHANNEL_IDS + '.tmp', 'w') as f:
            json.dump(known, f, indent=1)
        os.replace(CHANNEL_IDS + '.tmp', CHANNEL_IDS)
    same = [u for u in others if cid and known.get(u) == cid]
    return (f'row {rows[same[0]]}' if same[0] in rows else same[0]) if same else None


def queue_key(q):
    """The state key of a refresh queue entry: 'refresh:' + its URL, or its own 'key' for a channel fetched again in
    a later round (refresh_queue.py --subscriptions-again: phase 7, user 2026-11-28), apart from the round done."""
    return q.get('key') or 'refresh:' + q['url']


def refresh_todo(state, args, any_phase=False, only=None):
    """[(None, state key, url, country, new uploads only)] of the channels done before this machine fetches again:
    every m-th of the refresh queue (--rows k/m), one started here first; any_phase: of every phase, not only
    --phases; only: just these phases (of --phases)."""
    try:
        with open(REFRESH_QUEUE) as f:
            queue = json.load(f)
    except (OSError, ValueError):
        return []
    if args.no_queue:
        return []
    todo, share, others = [], args.queue_rows or args.rows, others_channels()
    try:  # started by another machine (sync_workers.py): left to it
        with open(TAKEN) as f:
            taken = set(json.load(f)) - set(state)
    except (OSError, ValueError):
        taken = set()
    for i, q in enumerate(queue):
        key = queue_key(q)
        if key in taken or theirs(q['url'], others):
            continue
        c = state.get(key, {})
        if (c.get('status', 'processing') == 'processing' and not c.get('host')
                and (key in state or share is None or i % share[1] == share[0])
                and (key in state or any_phase or args.phases is None or q.get('phase') in args.phases)
                and (only is None or q.get('phase') in only and (args.phases is None or q.get('phase') in args.phases))
                and (q.get('country') or '').strip().lower() != 'russia'):
            todo.append((key in state, None, key, q['url'], q.get('country') or '', q.get('new_only', True)))
    todo.sort(key=lambda t: not t[0])  # one started here first, else the queue's order (its phases)
    return [t[1:] for t in todo]


def widen_refresh(state):
    """The refresh queue's channels now fetched in full (new_only false: phase 6 since 2026-11-06, user: every video
    not in the mapping, older ones too) that this machine fetched for their new uploads only: in full from now on, and
    those done ("to review", "reviewed") again in progress. Not those of another machine (host: the reviewing one's
    state), nor rejected ones."""
    try:
        with open(REFRESH_QUEUE) as f:
            full = {'refresh:' + q['url'] for q in json.load(f) if not q.get('new_only', True)}
    except (OSError, ValueError):
        return
    for key in full & set(state):
        c = state[key]
        if c.get('new_only') and not c.get('host'):
            c['new_only'] = False
            if c.get('status') in ('to review', 'reviewed'):
                c['status'] = 'processing'
                log(f"{key.removeprefix('refresh:')}: its older videos not in the mapping too: in progress again")


def deferred_todo(state, args, kind='multi_city'):
    """[(None, state key, url, country, False)] of the channels here whose plans hold drives through several
    localities held back by SINGLE_CITY_FIRST: the very last work, after the sheet and the refresh queue; with kind
    'us', those holding videos in the US of a channel elsewhere (US_LATER), done in the US step; 'long', videos
    over an hour; 'highway', likely highway or country drives, the last but those. Not on the
    reviewing machine (--no-new), which has every machine's plans."""
    if args.no_new:
        return []
    todo, seen, others = [], set(), others_channels()
    for key, c in list(state.items()):
        if key.startswith('deferred:') or c.get('host') or c['name'] in seen \
                or theirs(c.get('url') or key.removeprefix('refresh:'), others) \
                or c.get('status') in ('rejected', 'error', 'duplicate'):
            continue
        try:
            with open(os.path.join(ROOT, c['name'], 'plan.json')) as f:
                held = any(p.get('deferred') == kind for p in json.load(f))
        except (OSError, ValueError):
            continue
        url = c.get('url') or key.removeprefix('refresh:')
        dkey = 'deferred:' + ({'us': 'us:', 'long': 'long:', 'highway': 'highway:'}.get(kind, '')) + url
        if held and state.get(dkey, {}).get('status') not in ('rejected', 'error'):
            seen.add(c['name'])
            todo.append((None, dkey, url, c.get('country') or '', False))
    return todo


FINISH_FIRST = 'finish_first'  # a file in a channel's folder: finish this channel before any other (finish_first)


def finish_first(state, args):
    """deferred_todo of the channels whose folder holds FINISH_FIRST and whose own pass is done: their held-back
    drives (US, over an hour, highway) before any other channel, so the channel ends (user, 2026-12-21: "make sure
    analysis of this channel is finished", freejazzvan with 545 held back on lin4080), but for those through several
    localities, which wait for every other channel's (user, 2026-12-23: "including Free Jazz"). A file,
    not a channels.json field: a running worker writes its own copy of an entry back after each batch."""
    urls = {c.get('url') or k.removeprefix('refresh:') for k, c in state.items()
            if not k.startswith('deferred:') and c.get('status') != 'processing' and c.get('name')
            and os.path.exists(os.path.join(ROOT, c['name'], FINISH_FIRST))}
    return [t for kind in ['us', 'long', 'highway'] if urls
            for t in deferred_todo(state, args, kind) if t[2] in urls]


def check_loop(sync_workers):
    """Every 15 min, which worker is idle or stuck (user, 2026-10-12), shown on the review hub. Its own thread: in
    the sync loop it waited for review_lessons.py and the hourly sync, up to an hour each (2026-12-12: the hub
    showed a check 90 min old and left lin5080 out)."""
    while True:
        try:
            sync_workers.check_workers()
        except Exception as e:  # noqa: BLE001 (a check never stops the sync)
            log(f'worker check failed ({type(e).__name__}: {str(e)[:120]})')
        time.sleep(15 * 60)


def push_code_on_change(every_s=60):
    """Forever: when a .py file here changes, send the code to the worker machines (user, 2026-10-10: every update
    reaches them at once, not with the hourly sync), and every hour bring their batches here (sync_workers.py), also
    while a long batch runs here (a night of 25-minute videos kept them away from 22:42 to 07:44), and twice a day
    write review_lessons.md. A thread of the reviewing machine's runner (--sync)."""
    import sync_workers  # the laptop's: it names the workers
    threading.Thread(target=push_code_loop, args=(every_s,), daemon=True).start()
    threading.Thread(target=check_loop, args=(sync_workers,), daemon=True).start()
    synced, lessons = 0, 0
    while True:
        if time.time() - lessons > 12 * 3600:  # what the reviews overrule, twice a day (user, 2026-10-11)
            try:
                subprocess.run([sys.executable, 'review_lessons.py'], timeout=3600, capture_output=True)
                log(f'review lessons written to {os.path.join(ROOT, "review_lessons.md")}')
            except subprocess.TimeoutExpired:
                log('review_lessons.py took over an hour: stopped it, next try in 12 hours')
            lessons = time.time()
        if time.time() - synced > 3600 and not on_hotspot():
            log('syncing the worker machines')
            try:
                # 60 min: eleven workers since 2026-11-28, their video copies up to sync_workers.COPY_S each
                subprocess.run([sys.executable, 'sync_workers.py'], timeout=3600)
            except subprocess.TimeoutExpired:
                log('the worker sync took over 60 min: stopped it, next try in an hour')
            synced = time.time()
        time.sleep(every_s)


def push_code_loop(every_s):
    """Forever: send the code to the worker machines when a .py file here changes, and once at the start (what changed
    while this runner restarted). Its own thread: in push_code_on_change's loop the hourly sync (up to 30 min) and the
    review lessons (up to an hour) held it back, and a restart forgot a change not sent yet (lin5080 ran 18:53's code
    until 19:15 on 2026-10-16)."""
    import sync_workers
    seen = None
    while True:
        now = {f: os.path.getmtime(f) for f in os.listdir('.') if f.endswith('.py')}
        if now != seen:
            for host in sync_workers.WORKERS:
                try:
                    pushed = sync_workers.push_code(host)
                    if pushed:
                        log(f'code sent to {host}: {", ".join(pushed)}')
                except (subprocess.SubprocessError, OSError) as e:
                    log(f'code not sent to {host} ({type(e).__name__}): the hourly sync tries again')
        seen = now
        time.sleep(every_s)


def rows_rule(text):
    """--rows: (k, m) for "k/m", (0, 2) for even, (1, 2) for odd."""
    if text in ('even', 'odd'):
        return (0, 2) if text == 'even' else (1, 2)
    k, m = (int(x) for x in text.split('/'))
    if not 0 <= k < m:
        raise argparse.ArgumentTypeError('k/m with 0 <= k < m')
    return k, m


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--chunk', type=int, default=15, help='new proposals per run of propose_segments.py')
    ap.add_argument('--max-minutes', type=float, help='stop after this long (between chunks)')
    # several machines on one sheet: each takes only its own rows, so two never work on the same channel
    ap.add_argument('--rows', type=rows_rule, help='only new channels on these sheet rows: even, odd, or k/m '
                    '(the row number divided by m leaves k); a channel started here is finished either way')
    ap.add_argument('--queue-rows', type=rows_rule, help='the share of the refresh queue (default: --rows; '
                    'with --refresh-only and neither: any channel no other machine has started)')
    ap.add_argument('--phases', type=lambda t: {int(x) for x in t.split(',')},
                    help='only these phases of the refresh queue, e.g. 2 or 1,3 (1 subscriptions, 2 the sheet\'s '
                         'processed channels, 3 the unfinished ones); a channel started here is finished first')
    ap.add_argument('--no-queue', action='store_true', help='new channels on the sheet only, no refresh queue')
    ap.add_argument('--refresh-only', action='store_true',
                    help='no new sheet channel, straight to the refresh queue (user, 2026-10-10: w5090)')
    ap.add_argument('--sync', action='store_true', help='bring the worker machines\' batches here every hour '
                    '(sync_workers.py): the machine you review on')
    ap.add_argument('--no-new', action='store_true',
                    help='finish the channels started here, start no new one (the worker machines take those)')
    ap.add_argument('--first-phases', type=lambda t: {int(x) for x in t.split(',')}, default=FIRST_PHASES,
                    help='queue phases (of --phases) taken here before everything else, also before the channels '
                         f'started here (default {",".join(map(str, sorted(FIRST_PHASES)))})')
    args = ap.parse_args()
    lock = open(os.path.join(ROOT, 'runner.lock'), 'w')
    try:  # one routine at a time: the hourly task may find the last one still running
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log('another run_channels.py is running; leaving it to that one')
        return
    t0 = time.time()
    state = load_state()
    code = os.path.getmtime(__file__)
    claimed_elsewhere = set()  # refresh queue channels another worker claimed first (claim)
    if args.sync:
        threading.Thread(target=push_code_on_change, daemon=True).start()
    while not args.max_minutes or time.time() - t0 < args.max_minutes * 60:
        if on_hotspot():
            log('on the iPhone hotspot: waiting until another network is used')
            while on_hotspot():
                time.sleep(60)
            log('off the hotspot: continuing')
        if os.path.exists(PAUSE):
            log('paused (travelling): waiting until the pause file is removed')
            while os.path.exists(PAUSE):
                time.sleep(60)
            log('pause removed: continuing')
        if os.path.exists(STOP) or os.path.exists(PAGE_PAUSE):
            log(f"{'stopped' if os.path.exists(STOP) else 'paused'} from the pipeline page: waiting until "
                'Resume there')
            while os.path.exists(STOP) or os.path.exists(PAGE_PAUSE):
                time.sleep(20)
            log('resumed from the pipeline page: continuing')
            continue  # the hotspot and PAUSE again first
        if rest_left := ps.machine_rest_left():  # YouTube refused this machine: all its workers rest
            rest(rest_left)
            continue
        if os.path.exists(NEXT_ARGS):  # new options for this machine, from its next batch on
            with open(NEXT_ARGS) as f:
                argv = [sys.argv[0]] + json.load(f)
            os.remove(NEXT_ARGS)
            log(f'restarting with new options: {" ".join(argv[1:])}')
            os.execv(sys.executable, [sys.executable, '-u'] + argv)
        if os.path.getmtime(__file__) != code:  # updated (on a worker: by sync_workers.py): run the new code
            log('run_channels.py changed: restarting with the new code')
            os.execv(sys.executable, [sys.executable, '-u'] + sys.argv)
        state = load_state()  # with the workers' progress, as synced by sync_workers.py
        for key, c in state.items():  # names as the folders are now called (no ?query: UCjaZ_Lko0XB49cCs-bnlz4A)
            c['name'] = channel_name(c.get('url') or key.removeprefix('refresh:'))
            # "Reject the whole channel" on its review page, also for a channel no machine fetches any more
            if c.get('status') != 'rejected' and os.path.exists(os.path.join(ROOT, c['name'], 'channel_rejected')):
                c['status'], c['comment'] = 'rejected', 'the whole channel was rejected in review'
        widen_refresh(state)
        try:
            sheet = sheet_rows()
        except requests.RequestException as e:
            log(f'could not read the sheet ({e}); trying again in 10 min')
            time.sleep(IDLE_WAIT_S)
            continue
        check_reviews(state, sheet)
        write_sheet_todo(state, sheet)
        save_state(state)
        write_to_review(state)
        # the next channel from the bottom: one started here and still "Processing", else a new one with no
        # status; a channel someone else marked (even "Processing") is theirs
        others = others_channels()
        todo = [(n, url, country) for n, url, status, country in reversed(sheet)
                if (status == '' and url not in state or status in OURS and url in state)
                and state.get(url, {}).get('status', 'processing') == 'processing'
                and not state.get(url, {}).get('host')  # a worker machine's channel
                and (url in state or args.rows is None or n % args.rows[1] == args.rows[0])
                and not (url not in state and country.strip().lower() == 'russia')  # Olena's (user, 2026-10-10)
                and not theirs(url, others) and not from_mapping(url)  # those are queue phase 6
                and not ((args.no_new or args.refresh_only) and url not in state)]
        for c in state.values():  # a country taken off PAUSED_COUNTRIES: its channels go on
            if c.get('status') == 'paused' and (c.get('country') or '').strip().lower() not in PAUSED_COUNTRIES:
                c['status'] = 'processing'
        started = list(state)  # one channel at a time: the earliest started one first, a new one after them
        todo.sort(key=lambda t: started.index(t[1]) if t[1] in state else len(started))
        todo, queue = [(n, url, url, country, False) for n, url, country in todo], refresh_todo(state, args)

        def country_in(t, names):  # by the sheet's or queue's country, else the one found for the channel before
            return (t[3] or state.get(t[1], {}).get('country') or '').strip().lower() in names

        def in_us(t):
            return US_LATER and country_in(t, US_NAMES)

        def going(ts):
            return [t for t in ts if not country_in(t, PAUSED_COUNTRIES) and t[1] not in claimed_elsewhere]
        todo, queue = going(todo), going(queue)
        # this machine's phases done: the queue's other phases next, in its order, before the held-back drives
        # (user, 2026-10-20: "assign next phase in the queue to workers when work is done automatically")
        if not queue and args.phases is not None and not args.no_queue:
            queue = going(refresh_todo(state, args, any_phase=True))
        todo = going(finish_first(state, args)) or going(refresh_todo(state, args, only=args.first_phases)) \
            or [t for t in todo if not in_us(t)] or [t for t in queue if not in_us(t)] \
            or [t for t in todo if in_us(t)] or [t for t in queue if in_us(t)] \
            or (US_LATER and going(deferred_todo(state, args, 'us'))) \
            or going(deferred_todo(state, args, 'long')) \
            or going(deferred_todo(state, args, 'highway')) \
            or going(deferred_todo(state, args))  # through several localities the very last (user, 2026-12-23), after
        # the highway and country drives (2026-11-22) and the videos over an hour (LONG_LATER_S)
        if not todo:
            log('no channel left to process; waiting for reviews and the sheet')
            time.sleep(IDLE_WAIT_S)
            continue
        n, key, url, sheet_country, new_only = todo[0]  # n is None for a channel done before (refresh_todo)
        what = f'row {n} {url}' if n is not None else f"{'new uploads' if new_only else 'videos'} of {url}"
        if key not in state and n is not None and (other := done_before(url, sheet, state)):
            log(f'row {n} {url} is the channel of {other}, done there: skipped (the sheet lists it twice)')
            state[key] = {'row': n, 'name': channel_name(url), 'status': 'duplicate', 'comment': f'same as {other}'}
            save_state(state)
            continue
        if key not in state and key.startswith('refresh:') and not args.sync and not claim(key):
            log(f'{what}: another worker took it (claimed on {CLAIMS_HOST}): skipped')
            claimed_elsewhere.add(key)
            continue
        # ... and one whose country only YouTube gives, before it is taken on
        country = state.get(key, {}).get('country') or country_of(url, sheet_country)
        if (country or '').strip().lower() in PAUSED_COUNTRIES:
            log(f'{what} ({country}): paused (PAUSED_COUNTRIES)')
            state.setdefault(key, {'row': n, 'name': channel_name(url),
                                   **({} if n is not None else {'refresh': True, 'url': url, 'new_only': new_only})}
                             ).update(status='paused', country=country)
            save_state(state)
            continue
        if key not in state and n is not None:
            log(f'SHEET: set row {n} ({url}) to Processing{BY}')
        c = state.setdefault(key, {'row': n, 'name': channel_name(url), 'status': 'processing',
                                   **({} if n is not None else {'refresh': True, 'url': url, 'new_only': new_only}),
                                   **({'deferred': 'us' if key.startswith('deferred:us:') else
                                       'long' if key.startswith('deferred:long:') else
                                       'highway' if key.startswith('deferred:highway:') else True}
                                      if key.startswith('deferred:') else {})})
        if c.get('deferred'):
            c['status'] = 'processing'  # held-back drives again since the last pass
        c['row'] = n
        write_sheet_todo(state, sheet)
        country = c.get('country') or country
        if not country:
            log(f'{what}: no country in the sheet or on YouTube; skipped, fill in column C')
            c['status'] = 'needs country'
            save_state(state)
            continue
        c['country'] = country
        save_state(state)
        log(f'{what} ({country}): next {args.chunk} proposals')
        out = run_chunk(url, country, args.chunk, c.get('single_city', SINGLE_CITY_FIRST) and not c.get('deferred'),
                        c.get('new_only', False), c.get('deferred', False))
        if 'Could not list the channel' not in out:
            c.pop('list_failures', None)
        if 'Traceback (most recent call last)' in out:
            # a bug, not a finished channel: keep it in progress and wait for a fix
            log('propose_segments.py crashed (see above): waiting 15 min, the channel stays in progress')
            time.sleep(BLOCKED_WAIT_S)
        elif 'asks to sign in' in out or ('three videos in a row could not be analysed' in out
                                          and ('not a bot' in out or ps.RATE_LIMIT.search(out))):
            rest(ps.rest_machine('asks to sign in'))
        elif 'three videos in a row could not be analysed' in out:
            log('three videos in a row failed (YouTube blocking or no connection?): waiting 15 min')
            time.sleep(BLOCKED_WAIT_S)
        elif 'exceeded your' in out and 'quota' in out:
            # not the channel's fault: stay on it until the quota resets instead of counting a failure
            log('YouTube Data API quota exceeded: waiting 60 min, the channel stays in progress')
            time.sleep(QUOTA_WAIT_S)
        elif 'so it is rejected' in out:
            c['status'] = 'rejected'
            # why, for the sheet's Comments column ("Ghosts detected: ...")
            c['comment'] = next((ln.strip().removeprefix('Stopped early: ').split(', so it is rejected')[0]
                                 for ln in out.splitlines() if 'so it is rejected' in ln), '')
        elif 'Could not list the channel' in out:
            # usually a block or a dropped connection: wait; give up on the channel only after 3 tries in a row
            c['list_failures'] = c.get('list_failures', 0) + 1
            if c['list_failures'] >= 3:
                c['status'] = 'error'
            else:
                log('could not list the channel (blocked or offline?): waiting 15 min')
                time.sleep(BLOCKED_WAIT_S)
        elif ps.CHANNEL_DONE in out:
            c['status'] = 'to review'
            log(f"{what}: all videos proposed; on to the next channel")
        elif 'still to do' not in out:
            # cut off (hotspot, killed, stopped early) without saying the channel is done: stay on it
            log(f'{what}: the batch ended without finishing the channel; staying on it')
            time.sleep(60)
        save_state(state)
        write_to_review(state)
    log('time limit reached')


if __name__ == '__main__':
    main()
