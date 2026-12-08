"""Propose CROWD segments for a YouTube video from its pixels, for a curator to review.

Signals come from a low resolution copy decoded at a few frames per second:
camera motion (to trim stationary stretches), hard cuts and blank frames
(edited discontinuities), and sky brightness (day/night, split at transitions).
Vehicle type comes from the channel's history in the mapping file.
Nothing here writes to the mapping file.
"""
import argparse
import ast
import contextlib
import datetime
import fcntl
import glob
import difflib
import functools
import itertools
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import webbrowser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial, wraps
from threading import Timer
from urllib.parse import parse_qs, unquote, urlparse

import cv2
import pycountry
import numpy as np
import pandas as pd
import requests
from geopy.exc import (GeocoderAuthenticationFailure, GeocoderInsufficientPrivileges, GeocoderQuotaExceeded,
                       GeocoderRateLimited, GeocoderServiceError, GeopyError)
from geopy.geocoders import Nominatim

import add_video
import common

FPS = 2                 # analysis frames per second
W, H = 160, 90          # analysis frame size

PARAMS = {
    'moving_flow': 0.25,      # median flow (px per analysis frame) above which the camera is moving
    'smooth_s': 5,            # rolling median window for motion
    'edge_stop_s': 0,         # stationary stretch at the start/end longer than this is trimmed: parked before
                              # setting off or after arriving (labelled videos keep none of it)
    'mid_stop_s': 180,        # stationary stretch inside a video longer than this is cut out; shorter ones
                              # are waits at traffic lights and in traffic, and stay
    'edge_burst_s': 15,       # moving for less than this between stops at the start/end is shuffling in the
                              # parking spot or fixing the camera: the parked stretch goes on through it...
    'edge_parked_s': 5,       # ...when the video opens (or closes) standing still at least this long
    'cut_ncc': 0.3,           # a frame this uncorrelated with the previous one is a hard cut...
    'cut_neighbour_ncc': 0.6,  # ...when the frames either side of it are this coherent
    'bridge_dip': 0.5,        # a cut whose sky darkens below this share of its surroundings is a bridge
    'glare_spike': 1.25,       # a cut whose sky flashes this much brighter that briefly is glare
    'short_dip': 0.8, 'short_dip_s': 1.5,  # ... or under this for at most this long (see propose)
    'cut_confirm_ratio': 15,  # a cut stands only with a full-frame-rate jump this strong within a second
    # a map shown before the drive (brittrips: 4mGZZ9BGunA, aERXkCaV9BA, xkOEm0jFTcE) is far more colourful than
    # road footage: a first colour sample above intro_saturation and intro_saturation_ratio times the video's
    # median (maps 182-232 vs 45-100; 592 videos: 95% of first samples under 117) is an intro, which ends at the
    # last edit cut before forward driving starts, within intro_max_s
    'intro_saturation': 150,
    'intro_saturation_ratio': 2,
    'intro_max_s': 60,
    'cut_pan_ncc': None,      # a cut that matches this well once shifted sideways is a corner (not yet calibrated)
    'blank_std': 6.0,         # frame this flat is blank or a title card
    # night: the sky darker than this and the street darker than night_ground. On the 1,850 approved segments of a
    # minute or more (250 night; 2026-10-11) this mislabels 4.4% of the driving time (13 day segments called night,
    # 49 night ones day) against 6.7% for "sky under 100 or street under 65" (50 and 37): bright HDR or hazy daylight
    # under a slightly dim sky is no night (Va9g8hoDg0g, Blue Mountains: sky 86-100, street 77-111)
    'night_sky': 85.0,
    'day_inside_night_s': 1800,  # a bright spell this short between night stretches stays night (lit streets)
    'night_ground': 90.0,
    'yolo_day_sky': 100.0,    # the rural and highway checks (YOLO counts) only where the sky is this bright
    'night_window_s': 60,     # night/day must hold this long to count as a transition
    # dark this long or shorter with daylight before and after is a bridge, tunnel or elevated railway (10 min under
    # the 7 train on Roosevelt Ave): night falls once and does not lift again within a drive
    'night_inside_day_s': 3 * 3600,
    'night_edge_s': 300,
    # dark that CLIP's NIGHT_SCENES read at least this much as night is no bridge: on approved segments, night
    # called day 12378 s without, 7073 s with 0.5, day called night 0 s either way (user, 2026-10-16)
    'bridge_clip_night': 0.5,
    'stitch_jumps': False,    # strong frame jumps count as stitches too (see propose)
    'night_majority': False,  # a mostly dark video: lit streets before bridges (see propose)
    # possibly dusk (a hint in the note, never a label): saturation above this or lit orange lamps above this % of
    # the picture; on 8 bright segments labelled night and 20 day ones (CharruaNYC) it flags 5 and no day one
    'dusk_saturation': 125,
    'dusk_lamps': 0.015,      # dark this long or shorter at the start or end, daylight after or before: a structure
    'min_segment_s': 30,      # drop proposed segments shorter than this
    'driver_window_s': 60,    # a big face in more than driver_share of the frames over this window means the
    'driver_share': 0.1,      # camera faces the driver (found in only 10-40% of its frames: sunglasses, small
                              # picture; road footage the user kept: 0% in the median minute)...
    'driver_min_s': 10,       # ...and such a stretch this long is cut out
    # camera angle: a moving frame whose right and left sides flow apart by less than angle_spread times the
    # overall motion looks sideways (forward cameras: median 1.1-1.5; a side-facing camera: -0.1)
    'angle_spread': 0.3,
    'angle_share': 0.6,
    'angle_relative': None,   # ... and under this times the video's own median (see _sideways)
    'shake_jitter': 1.0,      # spread of the vertical shift over 10 s (normal: 0.02-0.46; shaking: 1.8)
    # rural driving: YOLO sees fewer than this many cars, people, traffic lights, stop signs and hydrants per frame
    # over a minute (labelled towns: 1.0-7 per frame, a rural drive through the Poconos: 0-0.4); day only
    'urban_objects': 0.6,
    # highway driving: fewer than this many people, bikes, traffic lights, stop signs and hydrants per frame over a
    # minute while cars still pass (Kensington, Philadelphia: 0.33-3.5; I-81 through Scranton: 0-0.08); day only
    # ponytail: calibrated on two videos; quiet suburbs with no one about may need it lower
    'street_objects': 0.15,
    # rural and highway stretches are long (I-81: 37 min); a quiet town street goes by in 1-2 (Kutztown, Bellefonte)
    'quiet_min_s': 180,
    'tilt_up': 0.85,          # median height of road users (0 top, 1 bottom) past which the camera looks up
    'tilt_down': 0.3,         # ... and under which it looks down at the dashboard
    'stop_churn': 0.4,        # share of stopped frames changing fast (ncc < 0.9) for the sped-up hint
    'problem_min_s': 60,      # angle and shaking stretches shorter than this are kept (turns, bumps: ~30 s)
}
ONE_PLACE = {**PARAMS, 'quiet_min_s': float('inf')}  # no rural or highway check: a drive within one town
VIDEO_SIDEWAYS_SHARE = 0.5   # sideways in more than this share of all moving frames: the video is excluded


# pytubefix downloads now fail YouTube's PoToken check; a current yt-dlp (with node installed) does not
YT_DLP = os.environ.get('YT_DLP', 'yt-dlp')


STALL_S = 30  # a connection silent this long has stalled (_yt_dlp, _stream_ffmpeg)


class BotCheck(RuntimeError):
    """YouTube wants a signed-in session; further requests will fail until it lifts."""


# YouTube's rate limit on an account: "Video unavailable. This content isn't available, try again later. Your account
# has been rate-limited by YouTube for up to an hour" (yt-dlp's wiki link #this-content-isnt-available-try-again-
# later). A wait like the sign-in check (BotCheck), never a video gone for good: read as "Video unavailable", it left
# 17,449 videos of 51 channels out on the hub by 2026-12-04, the workers racing through channels in seconds a video
RATE_LIMIT = re.compile(r"try again later|isnt-available-try-again|rate-limited", re.I)


def _yt_dlp(*args, timeout=None, helpers=True):
    """yt-dlp's output; RuntimeError (BotCheck when YouTube asks to sign in) when it fails. timeout (s): stopped
    after that, with the ffmpeg it runs: a clip (--download-sections) goes through ffmpeg, which can wait on a
    stalled connection for ever (psNzTW-NFho on wsl5090b, 2026-10-26: run_channels.py stopped the silent batch
    every 45 min, five times, and the stalled downloads stayed behind). helpers: when YouTube asks this machine to
    sign in, the call runs on another (HELPERS) with that machine's own cookies (_yt_dlp_elsewhere)."""
    if helpers and asked_here():  # straight to a helper: asking YouTube again here only prolongs its check
        return _yt_dlp_elsewhere(args, timeout, BotCheck('YouTube asked this machine to sign in'))
    try:
        return _yt_dlp_here(*args, timeout=timeout)
    except BotCheck as e:
        _here_asked[0] = time.time()
        if not helpers:
            raise
        return _yt_dlp_elsewhere(args, timeout, e)


_here_asked = [0.0]  # when YouTube last asked this machine to sign in
HERE_REST_S = 900  # ... after which this machine is tried again (run_channels.py's wait)


def asked_here():
    return _me() in NO_YOUTUBE or time.time() - _here_asked[0] < HERE_REST_S


def _me():
    import socket
    return HELPER_NAMES.get(socket.gethostname())


def _yt_dlp_here(*args, timeout=None):
    # opt-in for when YouTube asks to sign in: YT_DLP_COOKIES=chrome (or firefox, ...) uses that browser's login,
    # or a path to a cookies.txt exported from a logged-in browser
    jar = os.environ.get('YT_DLP_COOKIES')
    cookies = (['--cookies', jar] if os.path.isfile(jar) else ['--cookies-from-browser', jar]) if jar else []
    # yt-dlp solves YouTube's JavaScript challenge only with a JS runtime and uses just deno unless told,
    # so offer node: without it YouTube hands out thumbnails instead of the video
    js = ['--js-runtimes', 'node'] if shutil.which('node') else []
    # a stalled connection fails in STALL_S instead of waiting out the timeout: on lin5080 305 downloads in 4 weeks
    # (2026-10-30 to 11-27) hung until it, 95 h; a clip's (--download-sections) through the ffmpeg yt-dlp runs
    stall = ['--socket-timeout', str(STALL_S)]
    if '--download-sections' in args:
        stall += ['--downloader-args', f'ffmpeg_i:-rw_timeout {STALL_S * 10 ** 6}']
    with subprocess.Popen([YT_DLP, '--no-warnings', *js, *cookies, *stall, *args], stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, start_new_session=True) as proc:
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)  # its own session: yt-dlp and its ffmpeg
            proc.communicate()
            msg = f'yt-dlp stopped after {timeout / 60:.0f} min without finishing'
            print(f'  {msg}', flush=True)  # a line for run_channels.py too, which stops a batch silent for 45 min
            raise RuntimeError(msg) from None
    if proc.returncode:
        msg = (err.strip().splitlines() or [f'yt-dlp exited with {proc.returncode}'])[-1]
        raise (BotCheck if 'not a bot' in err or RATE_LIMIT.search(err) else RuntimeError)(msg)
    return out


# when YouTube asks a machine to sign in (its cookies signed out: wsl5090's lasted under a day three times,
# 2026-11-24 to 11-27), its yt-dlp calls run on the first of these that YouTube does not ask, each with its own
# account's cookies, which never leave their machine (user, 2026-11-28); the files come back by scp. Never the
# machine itself (HELPER_NAMES: its host name). Each call tries them in a random order. lin4080 helped for a day
# (2026-12-06, mini's Wi-Fi being slow for nine workers) but its downloader, on the same account and address, fell
# from 30 videos an hour to 10 and YouTube began asking lin4080 to sign in: taken out (user, 2026-12-06)
HELPERS = ('mini', 'wsl5090', 'lin5080')
# machines that never ask YouTube themselves, only through a helper, and help none: YouTube signed out wsl5090's
# cookies within hours on two accounts (oleg five times, bazilinskyy in 3 h on 2026-11-28), so its address is
# flagged; its calls are spread over the other helpers at random (user, 2026-11-28)
NO_YOUTUBE = ('wsl5090',)
HELPER_NAMES = {'TUE018178': 'mini', 'TUE055687': 'wsl5090', 'tue20234844-X870-AORUS-ELITE-WIFI7': 'lin5080',
                'TUE036034': 'lin4080'}
HELPER_DIR = '/tmp/crowd-helper'  # on the helper: one folder per call, deleted after its files are copied
HELPED_PREFIX = 'crowd_helped_'  # the caller's folder of a whole copy fetched through one (_stream_file)
HELPER_REST_S = 1800  # a helper YouTube asked to sign in too is skipped this long
_helper_asked = {}  # helper: when YouTube last asked it to sign in
HELPER_RUN = ('cd crowd-routine && export PATH="$HOME/crowd-routine/.venv/bin:$HOME/micromamba/envs/crowd/bin:$PATH" '
              "&& nice -n 10 python -c 'import propose_segments as ps; ps.yt_dlp_for_peer()'")


def _yt_dlp_elsewhere(args, timeout, why):
    """_yt_dlp's call on a helper (HELPERS): its output, its -o files copied here; `why` (the BotCheck here)
    raised again when none can."""
    import uuid
    args = list(args)
    local_dir = None
    if '-o' in args:
        i = args.index('-o') + 1
        local_dir, name = os.path.split(args[i])
        far = f'{HELPER_DIR}/{uuid.uuid4().hex}'
        args[i] = f'{far}/{name}'
    me = _me()
    hosts = [h for h in HELPERS if h != me and h not in NO_YOUTUBE]
    random.shuffle(hosts)  # spread the calls: not all on one helper's account and network
    for host in hosts:
        if time.time() - _helper_asked.get(host, 0) < HELPER_REST_S:
            continue
        ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host]
        try:
            r = subprocess.run(ssh + [HELPER_RUN], input=json.dumps(dict(args=args, timeout=timeout)),
                               capture_output=True, text=True, timeout=(timeout or 3600) + 300, check=False)
            lines = r.stdout.strip().splitlines()
            got = json.loads(lines[-1]) if lines and lines[-1].startswith('{') else {}
            if 'bot' in got:
                _helper_asked[host] = time.time()
                print(f'    {host} is asked to sign in too', flush=True)
                continue
            if 'error' in got:
                raise RuntimeError(f"{got['error']} (on {host})")
            if 'out' not in got:
                print(f'    {host} could not help: {(r.stderr.strip() or r.stdout.strip())[-150:]}', flush=True)
                continue
            if local_dir is not None:
                subprocess.run(['scp', '-q', '-o', 'BatchMode=yes', f'{host}:{far}/*', local_dir or '.'],
                               check=True, capture_output=True, timeout=3600)
            why_here = ('this machine asks YouTube nothing' if me in NO_YOUTUBE
                        else 'YouTube asks this machine to sign in')
            print(f'    fetched through {host} ({why_here})', flush=True)
            return got['out']
        except (subprocess.SubprocessError, OSError, ValueError) as e:
            print(f'    {host} could not help: {str(e)[:150]}', flush=True)
        finally:
            if local_dir is not None:
                subprocess.run(ssh + [f'rm -rf {far}'], capture_output=True, check=False, timeout=60)
    raise why


# Copies a killed or stopped batch never deleted (its finally, the caller's rm over ssh): /tmp/crowd-helper on a
# helper and the callers' /tmp/crowd_helped_* filled mini's disk to 3 GB free (2026-12-06 01:20) and held 110 GB on
# wsl5090, 54 GB on lin5080 the same day (user: "delete some of the old files when they become not needed"). Swept
# when untouched this long: a helper's call ends within ~2 h (download, then a copy of at most an hour), a video's
# analysis reads its copy well within 8 h (a 323-min video took 6 min)
SWEEP = ((HELPER_DIR, '', 4 * 3600), (tempfile.gettempdir(), HELPED_PREFIX, 8 * 3600))
_swept = [0.0]


def sweep_tmp():
    """Delete this user's SWEEP folders untouched (no file in them changed) for their time; at most every 10 min."""
    if time.time() - _swept[0] < 600:
        return
    _swept[0] = time.time()
    for top, prefix, age in SWEEP:
        try:
            names = [n for n in os.listdir(top) if n.startswith(prefix)]
        except OSError:
            continue
        for n in names:
            d = os.path.join(top, n)
            try:
                if not os.path.isdir(d) or os.lstat(d).st_uid != os.getuid():
                    continue
                newest = max([os.path.getmtime(d)] + [os.path.getmtime(os.path.join(r, f))
                                                      for r, _, fs in os.walk(d) for f in fs])
            except OSError:
                continue
            if time.time() - newest > age:
                shutil.rmtree(d, ignore_errors=True)


def yt_dlp_for_peer():
    """A helper's side of _yt_dlp_elsewhere: {args, timeout} as JSON on stdin, one JSON line out: {out}, {bot} when
    YouTube asks this machine to sign in too, or {error}."""
    sweep_tmp()
    req = json.load(sys.stdin)
    if not os.environ.get('YT_DLP_COOKIES') and os.path.exists('cookies.txt'):  # as run_channels.py
        os.environ['YT_DLP_COOKIES'] = 'cookies.txt'
    args = req['args']
    if '-o' in args:
        os.makedirs(os.path.dirname(args[args.index('-o') + 1]), exist_ok=True)
    try:
        got = dict(out=_yt_dlp(*args, timeout=req.get('timeout'), helpers=False))
    except BotCheck as e:
        got = dict(bot=str(e))
    except RuntimeError as e:
        got = dict(error=str(e))
    print(json.dumps(got), flush=True)


# Number plates name their district: most cars in a city drive are registered there ("HRO" for Rostock in
# SLSCl_BDz4o; user, 2026-11-09). The code read PLATE_READS times or more, PLATE_SHARE of all plates read, in the
# road signs and opening the analysis read, in the countries of plate_codes.py: on reviewed German videos 4 so,
# all the reviewer's locality (Rostock 3, Ravensburg); Romanian and Bulgarian ones below (plate_locality's check)
PLATE_READS, PLATE_SHARE = 3, 0.6


@functools.cache
def _plates():
    try:
        from plate_codes import PLATE_CODES, PLATE_FORMS
    except ImportError:
        return {}, {}
    return PLATE_CODES, {c: re.compile(f) for c, f in PLATE_FORMS.items()}


def plate_locality(sig_path, df, home=None, country='Germany'):
    """(locality, phrase) of the district most number plates read in a video of that country are from, else None."""
    codes_of, forms = _plates()
    if country not in codes_of:
        return None
    try:
        with np.load(sig_path) as z:
            texts = [x for k in ('signs', 'head_signs', 'screen_text') if k in z.files
                     for xs in json.loads(str(z[k])).values() for x in xs]
    except (OSError, ValueError):
        return None
    codes = Counter(m.group(1) for x in texts if (m := forms[country].match(x.strip().upper())))
    if not codes:
        return None
    code, n = codes.most_common(1)[0]
    if n < PLATE_READS or n < PLATE_SHARE * sum(codes.values()) or code not in codes_of[country]:
        return None
    found = place_locality([codes_of[country][code]], df[df['country'] == country], home)
    return (found[0], f'{code} number plates ({n})') if found else None


# a location naming an administrative area, with the name it carries: "Metropolitan city of Catania", "Provincia di
# Lecce", "Orange County", "Kyiv Oblast"
_AREA_WORDS = (r"metropolitan (?:city|area|region)|città metropolitana|provincia|province|regional unit|county"
               r"|district|department|prefecture|governorate|oblast|voivodeship")
AREA_NAME = re.compile(rf"(?i:(?:{_AREA_WORDS}) (?:of|di|de|del|della|du) )(.+)|(.+?)(?i: (?:{_AREA_WORDS}))")
AREA_KM = 80  # the town an area is named after lies this close to the area's middle
REGION_CITY_POP = 100000  # see youtube_location


AREA_FEATURES = ('peninsula', 'island', 'archipelago', 'region', 'state')  # OpenStreetMap kinds of area, no town


def _area_feature(name, point):
    """Whether OpenStreetMap's best match for name within AREA_KM of point is an area that is no settlement (a
    peninsula, an island, a mountain area, a region): no town of its own to label a location tag with."""
    deg = AREA_KM / 111
    found = _nominatim('geocode', name, exactly_one=False, limit=3, language='en', timeout=15, bounded=True,
                       viewbox=[(max(point[0] - deg, -90), max(point[1] - deg, -180)),
                                (min(point[0] + deg, 90), min(point[1] + deg, 180))]) or []
    return bool(found) and _osm_type(found[0].raw) in AREA_FEATURES


def _region_key(name):
    """_name_key of the country or region a location tag names alone, or of the country it names with its continent
    ("Europe, Greece"; not "Kotor, Montenegro", a town named like its municipality), else None."""
    keys = [_name_key(x.strip(' .')) for x in re.split(r'[,/|]', name or '') if x.strip(' .')]
    places = [k for k in keys if k not in CONTINENTS]
    if len(keys) == 1:
        return keys[0] if keys[0] in _region_and_country_keys() else None
    return places[-1] if places and all(k in _country_keys() for k in places) else None


def youtube_location(meta, df, home=None):
    """(locality, phrase) of the location an uploader set on YouTube, shown above the comments ("Росток" at 54.09,
    12.10 for SLSCl_BDz4o; user, 2026-11-09: "makes it possible to link it to that locality"): the town at its point
    (Data API recordingDetails), else its name looked up, else None; none in another country than the title names
    (an uploader's default location under a trip abroad)."""
    name, point, found = meta.get('location'), meta.get('location_point'), None
    # (not a country or region alone: "Sweden", "França" put at its middle, a village there; of 2,468 reviewed videos
    # with a location 80% name the reviewer's locality, and most of the wrong ones a country)
    # ... nor such names with a continent: "Europe, Greece" at Greece's middle was Paralia (Z9BUjHw-kGg; user,
    # 2026-12-05: "it is a country"), the last of them the one to go by
    if name and (key := _region_key(english(name) or name)) is not None:
        # ... but a province named after its city is that city: "Almería" (_JQI9ua08BY, "the road to Malaga,
        # driving into Almeria"; user, 2026-11-29), "Sofia", "Porto": the mapping's city of REGION_CITY_POP+ people of
        # that name (nearest the point, else in the country the title names, else the biggest)
        pop = pd.to_numeric(df['population_locality'], errors='coerce').fillna(0)
        rows = df[(pop >= REGION_CITY_POP) & df['locality'].map(lambda x: _name_key(str(x)) == key)]
        named = title_countries(meta.get('title') or '')
        if point and len(rows):
            rows = rows.assign(km=[_km(point[0], point[1], float(a), float(b))
                                   for a, b in zip(rows['lat'], rows['lon'])])
            rows = rows[rows['km'] <= AREA_KM].sort_values('km')
        elif named and len(rows):
            rows = rows[rows['country'].isin(named)]
        if not len(rows):
            return None
        r = rows.iloc[0] if point else rows.loc[pop[rows.index].idxmax()]
        return [r['locality'], r['state'] if isinstance(r['state'], str) else None, r['country']], name
    # a province, county or district: its point is the area's middle, a village there ("Metropolitan city of
    # Catania" on the slopes of Etna was Ragalna, fQzXFBTvAEg; user, 2026-11-29): the town it is named after, near
    # that point, else none
    # (the mapping's town of that name first, as written or in English: "Faro District" has a Faro of its own, which
    # OpenStreetMap's lookup takes for the district; "Delvinë District" is "Delvin District" in English)
    if name and (area := AREA_NAME.fullmatch((english(name) or name).strip(' .'))):
        cores = [g for m in (area, AREA_NAME.fullmatch(name.strip(' .'))) if m for g in m.groups() if g]
        lat = np.radians(pd.to_numeric(df['lat'], errors='coerce'))
        lon = np.radians(pd.to_numeric(df['lon'], errors='coerce'))
        km = None if not point else 6371 * 2 * np.arcsin(np.sqrt(
            np.sin((lat - np.radians(point[0])) / 2) ** 2 + np.cos(lat) * np.cos(np.radians(point[0]))
            * np.sin((lon - np.radians(point[1])) / 2) ** 2))
        near = df if km is None else df[km <= AREA_KM]
        keys = {_name_key(c) for c in cores}
        own = near[[bool(keys & {_name_key(x) for x in [r] + (a[1:-1].split(',') if isinstance(a, str) else [])})
                    for r, a in zip(near['locality'], near['locality_aka'])]]
        if len(own):
            r = own.loc[km[own.index].idxmin()] if km is not None else own.iloc[0]
            found = ([r['locality'], r['state'] if isinstance(r['state'], str) else None, r['country']], name)
        else:
            found = (town := place_locality(cores[:1], near, None if point else home)) and (town[0], name)
    # ... nor another area OpenStreetMap knows by that name near the point, no settlement: a peninsula, an island, a
    # regional unit ("Halkidiki" at its middle was Simantra for "Halkidiki, Kasandra, hotel Palini - Kalithea -
    # Kassandria", MLjI93gF_z4; user, 2026-12-04: "Halkidiki is name of peninsulas")
    # (OpenStreetMap's best match for the name around the point: "Praga" there is Prague, "Novo mesto" the town,
    # "Cite Sellier" a quarter of Algiers, so they keep their towns; and an island that is its own town keeps it:
    # "Rottnest Island", "Lady Elliot Island")
    else:
        if point and (h := _osm_reverse(round(point[0], 4), round(point[1], 4))):
            countries = {common.get_iso2_country_code(common.correct_country(c)): c
                         for c in df['country'].dropna().unique()}
            countries.pop(None, None)
            if (loc := _hit_locality(h, df, countries, (point[0], point[1]))):
                found = (loc, name or loc[0])
        if found and name and _name_key(found[0][0]) != _name_key(name) and _area_feature(name, point) \
                and not (df['locality'].map(lambda x: _name_key(str(x))) == _name_key(name)).any():
            return None
        found = found or (place_locality([name], df, home) if name else None)
    named = title_countries(meta.get('title') or '')
    return found if found and (not named or found[0][2] in named) else None


def _url(video_id):
    return f'https://www.youtube.com/watch?v={video_id}'


def fetch_metadata(video_id):
    m = json.loads(_yt_dlp('-J', _url(video_id)))
    d = m.get('upload_date')  # YYYYMMDD, in UTC
    if m.get('timestamp'):
        d = add_video.youtube_day(m['timestamp']).strftime('%Y%m%d')
    return {
        'id': video_id,
        'title': m.get('title'),
        'duration': m.get('duration'),
        'upload_date': f'{d[6:8]}{d[4:6]}{d[:4]}' if d else None,
        'channel_id': m.get('channel_id'),
        'live_status': m.get('live_status'),
        'width': m.get('width'),
        'height': m.get('height'),
        'description': m.get('description') or '',
        'chapters': [(c.get('title'), c.get('start_time')) for c in (m.get('chapters') or [])],
        'location': m.get('location'),  # as YouTube shows it above the comments (youtube_location)
        'tags': m.get('tags') or [],
    }


WHOLE_DOWNLOAD_S = 1800  # a whole video's download (240p; 720p twice that) still going after this has hung


def download_low_res(video_id, out_dir):
    template = os.path.join(out_dir, f'{video_id}_low.%(ext)s')
    # H.264 first: OpenCV (YOLO, CLIP frames) cannot decode AV1 ("Missing Sequence Header", AbaoAmbience)
    # (a time limit: a download that hangs kept the batch silent until run_channels.py stopped it, its analysis lost)
    _yt_dlp('-q', '-f', 'bv*[height<=240][vcodec^=avc1]/bv*[height<=360][vcodec^=avc1]/bv*[height<=240][ext=mp4]'
            '/bv*[height<=360]/wv*', '-o', template, _url(video_id), timeout=WHOLE_DOWNLOAD_S)
    for name in os.listdir(out_dir):
        if name.startswith(f'{video_id}_low.'):
            return os.path.join(out_dir, name)
    raise RuntimeError(f'download produced no file for {video_id}')


# one 720p copy an analysis' steps share (user, 2026-11-27: "make the processing of videos faster"; 35 % of 40
# analyses on lin5080 was yt-dlp, mostly 720p pieces of the same video fetched apart): the first minutes head_signs
# reads, or the whole video read_signs reads, fetched once by the first step needing any of it; walk_cadence's
# windows, the opening's frames (opening_texts) and the rear camera's captions are then taken from that file
HD = {}  # video id: {'upto': seconds fetched from the start (None: all), 'dir', 'path', 'tried'}
HD_MARGIN_S = 2  # a section download ends at a key frame near its end: a piece is taken from it only this far within


def hd_plan(video_id, upto):
    """Share a 720p download of video_id's first `upto` seconds (None: the whole video) between the steps of
    its analysis; hd_done ends it."""
    sweep_tmp()
    hd_done(video_id)
    HD[video_id] = {'upto': upto, 'dir': None, 'path': None, 'tried': False, 'lock': threading.Lock()}


def hd_done(video_id):
    if (d := _STREAM_FILES.pop(video_id, None)):  # a helper's copy read as the stream (_stream_file)
        _STREAMS.pop(video_id, None)
        shutil.rmtree(d, ignore_errors=True)
    x = HD.pop(video_id, None)
    if x:
        with x['lock']:  # (a background fetch still going is waited for, then its file deleted)
            if x['dir']:
                shutil.rmtree(x['dir'], ignore_errors=True)


def hd_file(video_id, upto=0):
    """The shared 720p file of video_id (hd_plan) when it holds its first `upto` seconds (None: all of it), fetched
    on the first call; None when not planned so, or not fetched."""
    x = HD.get(video_id)
    if not x or x['upto'] is not None and (upto is None or upto > x['upto']):
        return None
    with x['lock']:  # a step asking while the background fetch runs waits for it (hd_fetch_quietly)
        if not x['tried']:
            _hd_fetch(video_id, x)
    return x['path']


def _hd_fetch(video_id, x):
    """hd_file's download of x's part of the video (x['path'] stays None when it fails)."""
    x['tried'], x['dir'] = True, tempfile.mkdtemp(prefix='crowd_hd_')
    part = ['--download-sections', f"*0-{x['upto']:.0f}"] if x['upto'] is not None else []
    try:
        _yt_dlp('-q', '-f', 'bv*[height<=720][ext=mp4]/bv*[height<=720]', *part, '-o',
                os.path.join(x['dir'], 'v.%(ext)s'), _url(video_id),
                timeout=2 * (CLIP_TIMEOUT_S if part else WHOLE_DOWNLOAD_S))
        x['path'] = next(os.path.join(x['dir'], n) for n in os.listdir(x['dir']) if n.startswith('v.'))
    except BotCheck:
        raise
    except (RuntimeError, StopIteration) as e:
        print(f'  720p copy not fetched: {e}', flush=True)


def hd_stream(video_id, upto=0):
    """(file, '') of the analysis' 720p copy when it holds the first `upto` seconds (None: all), else YouTube's
    stream (url, headers) as _stream: frames read from it by _stream_ffmpeg either way."""
    return (path, '') if (path := hd_file(video_id, upto)) else _stream(video_id)


# a video YouTube's embedded player will not play (L6UOZXjIxw0: "This video is unavailable" in the review page, fine
# on YouTube, its embedding allowed; user, 2026-11-01) plays on the review page from a copy fetched on the player's
# first error, kept in the batch's folder until its review is done (review_hub.drop_local_videos). Fetched, not kept
# from the analysis: the workers download about 600 GB a week even at 240p
LOCAL_VIDEOS = 'local_videos'
# 360p H.264 in mp4, which every browser plays (no sound: the page plays muted)
LOCAL_FORMAT = ('bv*[height<=360][vcodec^=avc1][ext=mp4]/bv*[height<=480][vcodec^=avc1]/b[height<=480][ext=mp4]'
                '/bv*[height<=480]')
# where a copy is fetched, in turn (None: this machine), each with its own account's cookies: a workstation first,
# so the review machine's account, which its worker's downloads already use, is asked least
LOCAL_HOSTS = ('lin5080', None)
# ... but the analysis copy of a proposed video (240p) is kept as <id>.low.mp4 in its batch's LOCAL_VIDEOS, moved to
# the review machine with the batch (sync_workers.sync) and played at once when YouTube refuses it: a fetch takes
# minutes and the reviewer is faster (user, 2026-11-04). Written as .tmp during the batch (not synced), then kept or
# deleted once the batch knows which videos it proposes (sort_kept_copies); deleted with the batch's other copies
LOCAL_KEPT = '.low.mp4'


def fetch_local_video(video_id, out_dir, hosts=LOCAL_HOSTS):
    """Download a 360p copy of the video to out_dir/<id>.mp4, on the first of hosts that can (copied here). Returns
    '' when it is there, else why not."""
    os.makedirs(out_dir, exist_ok=True)
    target = os.path.join(out_dir, f'{video_id}.mp4')
    if os.path.exists(target):
        return ''
    if not os.environ.get('YT_DLP_COOKIES') and os.path.exists('cookies.txt'):  # as run_channels.py
        os.environ['YT_DLP_COOKIES'] = 'cookies.txt'
    why = []
    for host in hosts:
        if host is None:
            try:
                _yt_dlp('-q', '-f', LOCAL_FORMAT, '--remux-video', 'mp4',
                        '-o', os.path.join(out_dir, f'{video_id}.dl.%(ext)s'), _url(video_id), timeout=900)
                os.replace(os.path.join(out_dir, f'{video_id}.dl.mp4'), target)
                return ''
            except (RuntimeError, OSError) as e:
                why.append(f'here: {str(e)[:150]}')
            continue
        far = f'/tmp/crowd-local/{video_id}.mp4'
        fetch = (f"cd crowd-routine && PATH=$HOME/crowd-routine/.venv/bin:$PATH .venv/bin/python -c 'import "
                 f"propose_segments as ps; print(ps.fetch_local_video(\"{video_id}\", \"/tmp/crowd-local\", "
                 f"(None,)))'")
        try:
            r = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, fetch],
                               capture_output=True, text=True, timeout=960, check=False)
            if r.returncode or r.stdout.strip():
                why.append(f'{host}: {(r.stdout.strip() or r.stderr.strip())[-150:]}')
                continue
            subprocess.run(['scp', '-q', '-o', 'BatchMode=yes', f'{host}:{far}', target + '.part'], check=True,
                           capture_output=True, timeout=600)
            os.replace(target + '.part', target)
            return ''
        except (subprocess.SubprocessError, OSError) as e:
            why.append(f'{host}: {str(e)[:150]}')
        finally:
            subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, f'rm -f {far}'],
                           capture_output=True, check=False)
    return '; '.join(why)


def letterbox(path, samples=30, black=12):
    """(top, bottom) shares of the picture height that are black bars (a letterboxed video: XqNV7dDs5hs), else
    (0, 0). Bars are rows black in every sampled frame, about as high at the top as at the bottom: a dark night
    sky is only at the top, so it is never taken for one."""
    cmd = ['ffmpeg', '-v', 'error', '-i', path, '-vf', 'thumbnail=300,scale=160:90,format=gray',
           '-frames:v', str(samples), '-f', 'rawvideo', '-']
    g = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.uint8)
    if g.size < 160 * 90:
        return 0.0, 0.0
    rows = g[:g.size // (160 * 90) * 160 * 90].reshape(-1, 90, 160).mean(axis=2).max(axis=0)  # brightest per row
    dark = rows < black
    top = int(np.argmin(dark)) if not dark.all() else 0
    bottom = int(np.argmin(dark[::-1])) if not dark.all() else 0
    if min(top, bottom) < 2 or abs(top - bottom) > 3:
        return 0.0, 0.0
    return top / 90, bottom / 90


def frames(path, bars=(0.0, 0.0)):
    """Yield grey analysis frames at FPS, without letterbox bars (bars: top and bottom shares, see letterbox)."""
    top, bottom = bars
    crop = f'crop=iw:ih*{1 - top - bottom:.4f}:0:ih*{top:.4f},' if top or bottom else ''
    cmd = ['ffmpeg', '-v', 'error', '-i', path, '-vf', f'{crop}fps={FPS},scale={W}:{H},format=gray',
           '-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(H, W)
    finally:
        proc.stdout.close()
        proc.wait()


def _normalised_thumb(f):
    t = cv2.resize(f, (40, 22), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (t - t.mean()) / (t.std() + 1e-6)


def _best_shifted_ncc(a, b, max_shift=8):
    """Best correlation of two thumbnails over horizontal shifts: a turn shifts the view, a cut replaces it."""
    best = -1.0
    for s in range(-max_shift, max_shift + 1, 2):
        x, y = (a[:, s:], b[:, :b.shape[1] - s]) if s >= 0 else (a[:, :s], b[:, -s:])
        x = (x - x.mean()) / (x.std() + 1e-6)
        y = (y - y.mean()) / (y.std() + 1e-6)
        best = max(best, float((x * y).mean()))
    return best


FACES = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml'))
PROFILES = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, 'haarcascade_profileface.xml'))
DRIVER_SHEET_FRAMES = 4  # a big face in this many of a contact sheet's 12 frames: the camera faces the driver


def _big_face(f):
    """Share of the frame covered by the largest face (frontal, or in profile either way) at least a fifth of
    the frame high, else 0. A forward dashcam only sees small faces of pedestrians; a camera turned to the
    driver sees a big one, often in profile while he watches the road."""
    side = int(H * 0.2)
    found = list(FACES.detectMultiScale(f, scaleFactor=1.15, minNeighbors=5, minSize=(side, side)))
    if not found:
        for img in (f, cv2.flip(f, 1)):  # the profile cascade finds faces turned one way; mirror for the other
            found += list(PROFILES.detectMultiScale(img, scaleFactor=1.15, minNeighbors=5, minSize=(side, side)))
    return max((w * h for _, _, w, h in found), default=0) / (W * H)


WALK_SCENES = (['a photo taken while walking on a sidewalk', 'a photo of a pedestrian path in a park',
                'a photo taken inside a shop or building', 'a photo of a hiking trail',
                'a photo of a road taken through the windshield of a car', 'a dashcam photo of a street',
                'a dashcam photo of a highway'], 4)
WALK_SHEET_FRAMES = 5  # this many of a contact sheet's 12 frames on foot: a walk (approved drives: 3 at most)


def sheet_scores(sheet_path, scenes, prefix='', bottom=False):
    """CLIP's score for scenes' first ones on each frame of a contact sheet (bottom: its lower half only), [] without
    CLIP."""
    sheet = cv2.imread(sheet_path)
    if sheet is None or not os.path.exists(YOLO_PYTHON):
        return []
    work_dir = tempfile.mkdtemp(prefix='crowd_sheet_')
    try:
        tiles = []
        for r in range(0, sheet.shape[0], 180):
            for c in range(0, sheet.shape[1], 320):
                tiles.append(os.path.join(work_dir, f'tile{len(tiles)}.jpg'))
                cv2.imwrite(tiles[-1], sheet[r + (90 if bottom else 0):r + 180, c:c + 320])
        scores = _clip_run({'scenes': scenes[0], 'k': scenes[1], 'prefix': prefix}, tiles)
        if scores is None:
            print('  CLIP failed, no contact sheet check', flush=True)
            return []
        return scores
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# step_bob: left out as a walk (not offered for review: user, 2026-10-16; of 649 reviewed videos, 0.65+ in 16
# rejected and no approved one, whose highest is 0.62) / a note to check
STEP_BOB_WALK, STEP_BOB_HINT = 0.65, 0.6
# ... and from STEP_BOB_NO_STOP with no stop of NO_STOP_S in a video over 5 min: a walker never waits like a car
# (z6ISi3CrjsY at 0.63; user, 2026-10-19): 19 of 54 reported walks, no approved car drive
STEP_BOB_NO_STOP, NO_STOP_S = 0.6, 20  # 20 s as clean as 10 on reviewed videos (aegJGfYgRJY stood 15 s once)


# from the pavement: people close by and seldom a vehicle ahead in the lane (Y5lUFqcTw20; user, 2026-10-19: "maybe
# yolo can help with the location of car/bus etc objects relative to the camera"): of 40 reported walks 24, of 299
# approved car drives none, a big person (over 35% of the picture's height) in WALK_PERSON_SHARE of frames and a
# vehicle ahead (centre 38-62% across, bottom below 55%) in under WALK_AHEAD_SHARE
WALK_PERSON_SHARE, WALK_AHEAD_SHARE = 0.03, 0.3
# a batch whose long videos are mostly left out as walks (capturedexperiences: 34 of 41, its 7 others walks too that
# no rule caught; user, 2026-10-19): the rest get a note. Not left out, as such channels also hold approved drives
# (OaxacaTravel 66 of 72 walks, 4 approved drives with walk-like bob): at least WALK_BATCH_N walks, WALK_BATCH_SHARE
WALK_BATCH_N, WALK_BATCH_SHARE = 8, 0.6
# ... and then the ones proposed before it said so (a batch is done newest first: V-JMAalV_1w, a park walk, was
# chomogomez's first long video; user, 2026-10-30) at WALK_BATCH_BOB+ step_bob with WALK_BATCH_HI+ of their bob_track
# readings at BOB_WALK+: of the 60 reviewed videos such batches proposed, 9 rejected and no approved one (approved:
# 0.57 at most, then 14%; the batch rule alone would leave out 24 approved)
WALK_BATCH_BOB, WALK_BATCH_HI = 0.55, 0.2
# ... or from WALK_BATCH_BOB_NEAR step_bob when walk_hints cover WALK_BATCH_HINT of its proposed footage and a big
# person is close by in WALK_PERSON_SHARE of its frames (eyeandi's Kathmandu walks K7jFn5uSlq8 and QyPGjXO_29Y at
# 0.49 and 0.50, 84% and 38% of frames with a person close by and traffic ahead in the crowded streets; user,
# 2026-11-05): of the reviewed videos of walk batches so judged, 15 rejected (272 min) and no approved one
# (approved: 0.43 at most, but for a traffic jam in Mykolaiv at 0.57 with nobody close by)
WALK_BATCH_BOB_NEAR, WALK_BATCH_HINT = 0.47, 0.5
# ... and in any batch with a big person close by in WALK_NEAR_ALONE of the frames, the title naming no drive (a
# market walk among motorbikes, so with traffic ahead: LfMGsG0GyyY of ppccityview at 38%; user, 2026-11-08): of the
# reviewed videos so judged 3 rejected and no approved one (approved: 12% at most; 2 approved drives at 15%+ say
# "Drive" in their titles)
WALK_NEAR_ALONE = 0.15
# ... or, at WALK_NEVER_BOB+ step_bob, never standing a second in a video of WALK_NEVER_MIN minutes or more, as a
# walker in a crowd never stands while a car waits at lights (ZFJlelufPRA of wanderer_youtube; user, 2026-11-09):
# of the reviewed videos so judged 55 rejected and no approved one (one 5-min approved clip never stood)
WALK_NEVER_BOB, WALK_NEVER_MIN = 0.5, 8
# ... and in any batch, never standing a second, people close by in WALK_NEVER_PERSON of the frames is enough (a walk
# through a housing estate in Simferopol, lkswp3dfQFI of solne4niykrim at 2.3%, a vehicle ahead in 22%; user,
# 2026-11-20: "walking"): of the reviewed videos so judged, from 1% close by, 1 rejected walk and no approved one
WALK_NEVER_PERSON = 0.015
# ... and, batch or not, from WALK_SHEET_FEW frames on foot with that bob (user, 2026-10-30): of 408 reviewed videos
# at step_bob 0.5-0.65, 14 walks or rejected and no approved one (2 frames alone: 6 approved)
WALK_SHEET_FEW = 2
# a shot between hard cuts of WALK_SHOT_MIN_S+ that is WALK_SHOT_SHARE+ cut as walking or a handheld camera is cut
# whole: the drive ended at the cut and the stretches between the walking ones are the same walk (0F9fSS7z3Wc of
# solne4niykrim from 5:25, 57%; user, 2026-11-22: "walking for the rest of the video"): of reviewed videos it cuts 8
# min the reviewers rejected (4 videos) and 4 min approved that is a walk too (KVzVmCm7Jow 13:40-17:23 at 64%, since
# taken out); a car with the camera held at its window comes close (LV5hBFSLweg 6:56-9:58 at 54%, approved)
WALK_SHOT_MIN_S, WALK_SHOT_SHARE = 60, 0.55


def bob_share(sig):
    """Share of a video's bob_track readings at BOB_WALK or more, None under 6 readings."""
    bt = np.asarray(sig.get('bob_track', np.zeros((0, 2)))).reshape(-1, 2)
    return float((bt[:, 1] >= BOB_WALK).mean()) if len(bt) >= 6 else None


def dead_channel(plan):
    """The number of fully analysed videos of a channel when it has DEAD_CHANNEL_MIN or more and none was proposed,
    else 0. An exclusion counts when the plan says the video was analysed or, in older plans, when its reason is
    not one decided before the analysis (NOT_ANALYSED)."""
    if any(p.get('entries') for p in plan.values()):
        return 0
    n = sum(1 for p in plan.values() if p.get('analysed') or (p.get('exclude') and p.get('analysed') is None
                                                              and not NOT_ANALYSED.search(p['exclude'])))
    return n if n >= DEAD_CHANNEL_MIN else 0


def walk_share(plan, approved=True):
    """(walks, long videos) of a batch when at least WALK_BATCH_N and WALK_BATCH_SHARE of its long videos were left
    out as walks, else None. approved=False: the videos with an approved segment do not count, so the share stays as
    the reviewer approves the batch's drives (tvfjm: 19 walks of 31 videos once 16 drives were approved, not of 47;
    user, 2026-11-15). For the rule that also needs a walker's bob (WALK_BATCH_BOB) only: in the 28 batches it
    then holds for, of their reviewed videos so bobbing 4 rejected (43 min) and no approved one; the rule on the title
    alone would hit 238 approved videos there."""
    ex = [str(q.get('exclude') or '') for q in plan.values()]
    walks = sum(bool(re.search(r'walk', e, re.I)) and 'min minimum' not in e for e in ex)
    long_ = walks + sum('entries' in q and (approved or not any(
        g.get('decision') == 'approve' for e in q['entries'] for g in e.get('segments', []))) for q in plan.values())
    return (walks, long_) if walks >= WALK_BATCH_N and walks / long_ >= WALK_BATCH_SHARE else None


def walk_batch(plan):
    """'N of M long videos of this batch were left out as walks' when most were, else None."""
    if (share := walk_share(plan)):
        return f'{share[0]} of {share[1]} long videos of this batch were left out as walks: a walk too? check'
    return None


# a title naming a vehicle or a drive, in the languages the batches come in
_MOVING = re.compile(r'driv|dash ?cam|road ?trip|\bcar\b(?![- ]boot)|cruis|\bpov\b|\btaxi|\buber|\bbus\b|cycl|scooter'
                     r'|bik(?:e|ing)|motor|highway|freeway|route|commute|ride|manej|conduc|recorrido|carretera'
                     r'|fahrt|autobahn|jazda'
                     r'|przejazd|guida|strada|estrada|dirigindo|운전|드라이브|가는길|🚗|🚙|🚕|🚌|🏍|🚲', re.I)
# ... not a car boot sale (a market), nor the test drive of a camera or gimbal: "What is a car boot sale?" and
# "Quick Test Drive DJI Osmo Mobile 5, Capitol Business Park" were walks (XIl2mLANNjE, Xt3-KgZ3K5Y; user, 2026-12-07:
# "walking"), the walk checks skipped for their "car" and "Drive"
CAMERA_GEAR = re.compile(r'\b(?:dji|osmo|gimbal|gopro|insta ?360|camera|lens)\b', re.IGNORECASE)
GEAR_TEST = re.compile(r'\btest[- ]?driv\w*', re.IGNORECASE)


class _MovingTitle:
    """MOVING_TITLE.search(text): whether a title names a drive or a vehicle (_MOVING), a gear test aside."""

    @staticmethod
    def search(text):
        text = text or ''
        return _MOVING.search(GEAR_TEST.sub(' ', text) if CAMERA_GEAR.search(text) else text)


MOVING_TITLE = _MovingTitle()


# a walk on a gimbal (no step bob, nobody close by, a description saying nothing: tvfjm's Zuoz 44z964nYsls, the
# Sonoma State campus eZqEvZHXzho; user, 2026-11-15: "walking", "leave them out"): a vehicle ahead in under
# EMPTY_AHEAD of the YOLO frames and under EMPTY_USERS road users a frame, WALK_SHEET_FEW+ contact sheet frames on
# foot, a title naming no vehicle or drive. Of reviewed videos that left out 5 rejected walks and 2 approved videos
# (MyNiceCityTehran's snowy fcLkASjcbgo, roadsandthings' Entracque 8er5sbxjb-g: 644 s), the user's trade
EMPTY_AHEAD, EMPTY_USERS = 0.1, 1.0


def empty_road(sig):
    """A nearly empty road (see EMPTY_AHEAD): (share of frames with a vehicle ahead, road users a frame), else None."""
    wv = np.asarray(sig.get('walk_view', np.zeros((0, 2)))).reshape(-1, 2)
    urban = np.asarray(sig.get('urban', []), float)
    if len(wv) < 20 or not len(urban):
        return None
    ahead, users = float(wv[:, 1].mean()), float(urban.mean())
    return (ahead, users) if ahead < EMPTY_AHEAD and users < EMPTY_USERS else None


def walk_view(sig):
    """(share of frames with a big person close by, with a vehicle ahead) when it says a walk, else None."""
    wv = np.asarray(sig.get('walk_view', np.zeros((0, 2)))).reshape(-1, 2)
    if len(wv) < 20:
        return None
    person, ahead = float(wv[:, 0].mean()), float(wv[:, 1].mean())
    return (person, ahead) if person >= WALK_PERSON_SHARE and ahead < WALK_AHEAD_SHARE else None


def walk_near(p, sig, person=WALK_PERSON_SHARE):
    """Whether a proposed video bobs like a walk with people close by in person of its frames (WALK_BATCH_BOB_NEAR)."""
    if float(sig.get('step_bob', 0)) < WALK_BATCH_BOB_NEAR:
        return False
    segs = [g for e in p.get('entries', []) for g in e['segments']]
    total = sum(g['end'] - g['start'] for g in segs)
    hinted = sum(b - a for a, b in walk_hints(segs, np.asarray(sig.get('bob_track', np.zeros((0, 2)))).reshape(-1, 2)
                                              .tolist()))
    wv = np.asarray(sig.get('walk_view', np.zeros((0, 2)))).reshape(-1, 2)
    return bool(total) and hinted / total >= WALK_BATCH_HINT and (not len(wv) or wv[:, 0].mean() >= person)


# ... or, at any bob, a quiet walk: walker's bob (walk_hints) in WALK_QUIET_HINT+ of the proposed footage, a vehicle
# ahead in under WALK_QUIET_AHEAD of the frames, people close by in WALK_QUIET_PERSON+, and a contact sheet frame on
# foot (solne4niykrim's walks along Simferopol's streets, 0rpWRVCkRbw and LN1Nuipo9NA at step bob 0.48 and 0.43;
# user, 2026-11-20: "walking"): of all reviewed videos so judged 3 rejected walks and no approved one
WALK_QUIET_HINT, WALK_QUIET_AHEAD, WALK_QUIET_PERSON = 0.5, 0.2, 0.015


def walk_quiet(p, sig, sheet):
    """(share of the footage bobbing, vehicle ahead share, person close share, sheet frames on foot) of a proposed
    video that looks like a quiet walk (WALK_QUIET_HINT), else None."""
    wv = np.asarray(sig.get('walk_view', np.zeros((0, 2)))).reshape(-1, 2)
    if len(wv) < 20 or wv[:, 1].mean() >= WALK_QUIET_AHEAD or wv[:, 0].mean() < WALK_QUIET_PERSON:
        return None
    segs = [g for e in p.get('entries', []) for g in e['segments']]
    total = sum(g['end'] - g['start'] for g in segs)
    hinted = sum(b - a for a, b in walk_hints(segs, np.asarray(sig.get('bob_track', np.zeros((0, 2)))).reshape(-1, 2)
                                              .tolist()))
    if not total or hinted / total < WALK_QUIET_HINT or not (n := walking_frames(sheet)):
        return None
    return hinted / total, float(wv[:, 1].mean()), float(wv[:, 0].mean()), n


def walk_no_stop(sig, p=None):
    """Whether a video bobs like a walk (STEP_BOB_NO_STOP or more) and never stands NO_STOP_S s on end."""
    p = p or PARAMS
    if float(sig.get('step_bob', 0)) < STEP_BOB_NO_STOP or len(sig.get('motion', [])) < 300 * FPS:
        return False
    sm = _rolling_median(sig['motion'], p['smooth_s'] * FPS)
    stops = [(b - a) / FPS for a, b in _runs(sm <= p['moving_flow']) if a > 0 and b < len(sm)]
    return max(stops, default=0) < NO_STOP_S


def never_stands(sig, p=None):
    """Whether a video bobs at WALK_NEVER_BOB+ and, WALK_NEVER_MIN minutes or longer, never stands a second."""
    p = p or PARAMS
    if float(sig.get('step_bob', 0)) < WALK_NEVER_BOB or len(sig.get('motion', [])) < WALK_NEVER_MIN * 60 * FPS:
        return False
    sm = _rolling_median(sig['motion'], p['smooth_s'] * FPS)
    return not any(b - a >= FPS for a, b in _runs(sm <= p['moving_flow']) if a > 0 and b < len(sm))


BOB_EVERY_S = 45  # step_bob_track: one 15-s reading this often through the video
# a camera on a bicycle's handlebar rolls side to side as the rider pedals and steers, a car's does not, however bumpy
# the road (VzU9Sf-Y-Ac, -CNqMp219OE: robertlogger's bicycle rides, proposed as cars from the channel's history;
# user, 2026-11-03: "camera is shaking a lot which can be a hint that it's bicycle"); the median _roll of the readings
# while moving, in 572 reviewed videos: 0.6 degrees or more in 11 of 62 bicycles and 3 of 51 motorbikes, against 3 of
# 399 cars (1 of 249 picked at random, 2 of the 150 that shake most sideways) and none of 60 buses and trucks; up
# and down shaking alone tells little (bicycles 0.35 median, cars 0.32)
BIKE_ROLL = 0.6
# a path no car takes, named in a title that says no drive: with the roll of a bicycle the ride is one ("Dipolog City
# Boulevard Boardwalk in 4K", EnDO-PK_rew, from a car channel; user, 2026-11-23). Of 33 reviewed videos rolling
# 0.6-0.8 degrees 14 approved ones stayed cars, so the roll alone does not say; of the reviewed titles naming such a
# path the three drives say so ("Drive", "Dash Cam", "Driving") and do not roll
WALKWAY_TITLE = re.compile(r'(?i)\b(?:boardwalk|promenade|esplanade|baywalk|seawall|bike (?:path|lane|trail)s?'
                           r'|cycle ?(?:path|way|track)s?)\b')


def video_roll(sig):
    """The median roll_track reading (degrees) while moving, 0 under 3 such readings."""
    rt = np.asarray(sig.get('roll_track', np.zeros((0, 2)))).reshape(-1, 2)
    motion = np.asarray(sig.get('motion', []))
    moving = [r for t, r in rt if len(motion) > t * FPS
              and np.median(motion[int(t * FPS):int((t + 15) * FPS)]) > PARAMS['moving_flow']]
    return float(np.median(moving)) if len(moving) >= 3 else 0.0


# BOB_WALK_RUN step-bob readings in a row at BOB_WALK or more are a walk, cut (6swqoWE057Y from 42:32: 0.78-0.91, the
# drive before under 0.65; user, 2026-10-17). In 753 reviewed videos such runs cover 4830 s, none of it approved (3 in
# a row: 8715 s, none either)
BOB_WALK, BOB_WALK_RUN = 0.75, 4


# ... and a video with BOB_SHARE_WALK of its bob_track readings at BOB_WALK or more (not in a row) and their middle
# BOB_MIDDLE_WALK or more is a walk (GRPz-zPS5ys: 29% and 0.58, a walk through Qudsaya; user, 2026-11-29). Of 41
# such reviewed videos the reviewer rejected 755 min and approved 57 (8 videos), the user's trade
BOB_SHARE_WALK, BOB_MIDDLE_WALK, BOB_SHARE_MIN = 0.25, 0.55, 6


def bob_walk_share(sig):
    """(share of bob_track readings at BOB_WALK or more, their median) when a walk (see BOB_SHARE_WALK), else None."""
    bt = np.asarray(sig.get('bob_track', np.zeros((0, 2)))).reshape(-1, 2)
    if len(bt) < BOB_SHARE_MIN:
        return None
    share, middle = float((bt[:, 1] >= BOB_WALK).mean()), float(np.median(bt[:, 1]))
    return (share, middle) if share >= BOB_SHARE_WALK and middle >= BOB_MIDDLE_WALK else None


def bob_walks(sig):
    """[(start s, end s)] of BOB_WALK_RUN or more bob_track readings in a row at BOB_WALK or more."""
    bt = np.asarray(sig.get('bob_track', np.zeros((0, 2)))).reshape(-1, 2)
    out, i = [], 0
    while i < len(bt):
        j = i
        while j < len(bt) and bt[j, 1] >= BOB_WALK and (j == i or bt[j, 0] - bt[j - 1, 0] <= 1.5 * BOB_EVERY_S):
            j += 1
        if j - i >= BOB_WALK_RUN:
            out.append((float(bt[i, 0]), float(bt[j - 1, 0]) + 15))
        i = max(j, i + 1)
    return out


# a town's streets by sight (user, 2026-10-13: y0VgKTLKsp4's quiet Washington neighbourhood cut as highway): on 44
# stretches the highway and rural checks cut, CLIP's middle score on 3 frames was 0.95 or more for 10 of the 21 the
# reviewer approved anyway and 2 of the 23 they left cut
TOWN_SCENES = (['a residential street with houses', 'a quiet suburban street lined with houses and trees',
                'a street in a town with shops and buildings', 'a highway with several lanes', 'a freeway',
                'a country road through fields', 'a road through a forest', 'a mountain road',
                'a road through the desert'], 3)
TOWN_EVERY_S, TOWN_SCORE = 30, 0.95


def town_scene_track(path, duration, work_dir):
    """[(second, CLIP score of TOWN_SCENES)] every TOWN_EVERY_S through the video ([] without CLIP)."""
    times = [float(t) for t in np.arange(TOWN_EVERY_S / 2, duration or 0, TOWN_EVERY_S)]
    scores = _clip_scores(path, times, work_dir, TOWN_SCENES) if times else {}
    return sorted(scores.items())


# night by sight (user, 2026-10-13: eq-5HRmOiN4's first 14 min under the El by day, as dark as night): on frames of
# the dark approved segments (4 each), CLIP's middle score for the first three was 0.12 or more on all 56 the
# reviewer marked night and 0.01 or less on 13 of the 16 they marked day; the orange-lamp measure was 0 on 100 of
# 232 night ones, no help
NIGHT_SCENES = (['a city street at night with the street lights on', 'a dark road at night lit by headlights',
                 'a road at night', 'a street in daylight under an elevated railway', 'a city street on a sunny day',
                 'a road on an overcast day', 'a road at dusk', 'a road tunnel', 'the inside of a parking garage'], 3)
NIGHT_EVERY_S, NIGHT_SCENE_DAY = 30, 0.1
# drone and aerial footage (tam7IqTDBTU, EoWg9w8DpsM; user, 2026-10-15): CLIP on AERIAL_FRAMES frames spread over the
# video; a video is drone footage when AERIAL_SHARE of them or more look aerial. On 69 drone-titled videos and 152
# approved drives (8 frames each): 64 drone videos caught (the misses: drone product reviews), no approved drive
# with even 2 of 8 frames aerial
AERIAL_SCENES = (['an aerial view from a drone', "a bird's-eye view of a city", 'a drone shot of the coast',
                  'a road seen through a car windshield', 'a city street seen from a driving car',
                  'a highway seen from a car', 'a residential street seen from a car',
                  'a person walking on a sidewalk',
                  'the inside of a car', 'a person talking to the camera', 'a parking lot'], 3, 'a photo of ')
AERIAL_FRAMES, AERIAL_SHARE = 8, 0.5
# ... and drone stretches inside a drive (uu8KYvG9-qA 3:45-11:25, udRDUzRn4xU, JqWsGfeYQQg; user, 2026-10-18: "a lot
# of drone footage offered as driving"): a reading every AERIAL_EVERY_S, AERIAL_RUN or more in a row at AERIAL_SURE
# or more are drone footage. Those three videos' drone stretches read 0.9+ throughout; of 46,418 frames of approved
# segments (250 videos) 24 did, in a row only in mdfLX6NEvXA, a still view of a bay from a balcony
AERIAL_EVERY_S, AERIAL_SURE, AERIAL_RUN = 10, 0.9, 2
# ... and a shot between hard cuts judged whole: one of SHOT_MIN_S+ with AERIAL_SHOT_N readings or more, AERIAL_SHOT
# of them at 0.5 or more (-oef9WBKqzE 5:21-7:15 over a car park, 6 of 11, which CLIP calls "a parking lot" as often
# as "aerial"; user, 2026-11-04: "drone footage")
AERIAL_SHOT_N, AERIAL_SHOT = 4, 0.5


def aerial_track(path, duration, work_dir):
    """[(second, CLIP score of AERIAL_SCENES)] every AERIAL_EVERY_S s of the video."""
    if not duration:
        return []
    times = [float(t) for t in np.arange(AERIAL_EVERY_S / 2, duration, AERIAL_EVERY_S)]
    return sorted(_clip_scores(path, times, work_dir, AERIAL_SCENES).items())


def aerial_runs(sig):
    """[(start s, end s)] of AERIAL_RUN or more aerial readings in a row at AERIAL_SURE or more: drone footage.
    Signals saved before readings came every AERIAL_EVERY_S have them minutes apart: never a run."""
    a = np.asarray(sig.get('aerial', np.zeros((0, 2)))).reshape(-1, 2)
    out, run = [], []
    for t, score in a:
        if score >= AERIAL_SURE and (not run or t - run[-1] <= 1.5 * AERIAL_EVERY_S):
            run.append(t)
            continue
        if len(run) >= AERIAL_RUN:
            out.append(run)
        run = [t] if score >= AERIAL_SURE else []
    if len(run) >= AERIAL_RUN:
        out.append(run)
    half = AERIAL_EVERY_S / 2
    return [(max(0.0, r[0] - half), r[-1] + half) for r in out]


def drone_shots(sig, run, cut):
    """run (start s, end s) of aerial_runs widened over the shots no reading saw, to the cut (cut: a bool per frame;
    or a strong skip) nearest the next reading that is no drone footage, and the one before: "drone footage 0-50s" of
    LUzR4Z-eCOw ran on to the cut at 0:53.8 between its readings at 0:45 (aerial) and 0:55 (the drive; user,
    2026-11-29). Of 98 drone stretches of reviewed videos this widens, 18 s more rejected footage is cut and 5.6 s
    approved (a second or two at the cut of 7 videos), the user's trade."""
    a, b = run
    t = np.asarray(sig.get('aerial', np.zeros((0, 2)))).reshape(-1, 2)[:, 0]
    # (an edit cut's strong jump too: 0:53.8 matched the frames before it too little to count as a hard cut)
    ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
    cuts = np.sort(np.concatenate([np.flatnonzero(cut) / FPS,
                                   ev[(ev[:, 2] >= SKIP_RATIO) & (ev[:, 1] >= SKIP_SCORE), 0]]))
    if (after := t[t > b]).size and (c := cuts[(cuts > b) & (cuts <= after[0])]).size:
        b = float(c[-1])
    if (before := t[t < a]).size and (c := cuts[(cuts >= before[-1]) & (cuts < a)]).size:
        a = float(c[0])
    return a, b


def aerial_shots(sig, cut):
    """[(start s, end s)] of the shots between hard cuts (cut: a bool per frame) that AERIAL_SHOT judges drone
    footage; none from signals with readings minutes apart (udRDUzRn4xU: 3 of 8 aerial, 6:10-11:20 of a 14-min shot
    a drive the reviewer approved)."""
    a = np.asarray(sig.get('aerial', np.zeros((0, 2)))).reshape(-1, 2)
    if len(a) < 2 or np.median(np.diff(a[:, 0])) > 1.5 * AERIAL_EVERY_S:
        return []
    edges, out = [0, *np.flatnonzero(cut), len(cut)], []
    for k in range(len(edges) - 1):
        x, y = edges[k], edges[k + 1]
        w = a[(a[:, 0] >= x / FPS) & (a[:, 0] < y / FPS), 1]
        if (y - x) / FPS >= SHOT_MIN_S and len(w) >= AERIAL_SHOT_N and (w >= 0.5).mean() >= AERIAL_SHOT:
            out.append((x / FPS, y / FPS))
    return out


# ... and a map or satellite view put into a drive, a shot between hard cuts or fades too short for those rules
# (lHIGyXyJeno: a Google Maps route at 1:18-1:28 between two fades; RbNuhAic0hY: a Google Earth flight at
# 0:11-0:20 between hard cuts; user, 2026-11-14: "map shows around here. should be cut"): a shot of INSERT_MAX_S or
# less with a cut or fade at both ends and an aerial reading at AERIAL_SURE or more. On 21k signals 4.7k such shots
# in 1k videos, nearly all already cut; 11 s of approved footage (JszmgYHlqug's lake view in its opening montage, the
# edge of a cut a reviewer made at jk996WVUZ3M 74:20). Not the video's first or last shot: XgpRECgq4AE opens at an
# airport kerb that CLIP reads as aerial under the terminal's roof
INSERT_MAX_S = 30
INSERT_CUT = re.compile(r'a map or aerial view (\d+)-(\d+)s')


def insert_shots(sig, cut):
    """[(start s, end s)] of the maps and aerial views put into a drive (see INSERT_MAX_S): from the cut or the start
    of the fade before such a shot to the cut or the end of the fade after it."""
    a = np.asarray(sig.get('aerial', np.zeros((0, 2)))).reshape(-1, 2)
    if len(a) < 2 or np.median(np.diff(a[:, 0])) > 1.5 * AERIAL_EVERY_S:
        return []
    fades = np.asarray(sig.get('fades', np.zeros((0, 4)))).reshape(-1, 4)
    marks = sorted([(i / FPS, i / FPS) for i in np.flatnonzero(cut)] + [(float(f[0]), float(f[1])) for f in fades])
    out = []
    for k in range(len(marks) - 1):
        (s0, e0), (s1, e1) = marks[k], marks[k + 1]
        if 0 < s1 - e0 <= INSERT_MAX_S and ((a[:, 0] >= e0) & (a[:, 0] < s1) & (a[:, 1] >= AERIAL_SURE)).any():
            out.append((s0, e1))
    return out


# a camera facing the driver, seen by CLIP (user, 2026-10-16: jykQR2dKANc, AlCduyvTAxI, 1MDz3XJ82Oc; the Haar face
# detector misses a face turned away or in sunglasses): a frame every DRIVER_CLIP_EVERY_S within DRIVER_NEAR_S of a
# frame with a face. On those three videos 200 of 210 frames of the driver scored 0.9+, 4 of 524 of the road, never
# two in a row: DRIVER_CLIP_RUN readings in a row at DRIVER_CLIP_SURE or more are the driver
DRIVER_SCENES = (['a person driving a car, filmed from the dashboard', 'a selfie of a driver inside a car',
                  'the face of a man sitting in a car', 'a person talking to the camera inside a car',
                  'a road seen through a car windshield', 'a city street seen from a driving car',
                  'a highway seen from a car', 'a residential street seen from a car', 'traffic ahead on a road',
                  'a parking lot'], 4, 'a photo of ')
DRIVER_CLIP_EVERY_S, DRIVER_NEAR_S, DRIVER_CLIP_SURE, DRIVER_CLIP_RUN = 10, 300, 0.9, 2
# ... and through the whole video, a face found or not (_bp3qFNOUIg, T5wPNrMtuzI, MCithgIlV9M, i18ZB8XLplk: the
# camera on the people in the car, no face found; user, 2026-10-20): far from a face DRIVER_FAR_RUN readings in a
# row at DRIVER_FAR_SURE or more. Those four read so throughout their bad stretches; the first 15 min of 149 approved
# videos (256x144) in 2 places, 1.7 min
DRIVER_FAR_SURE, DRIVER_FAR_RUN = 0.95, 4
# ... but at night only with a face in DRIVER_NIGHT_FACES of its frames: in the dark CLIP sees the driver in the road
# ahead with a lit map inset or dashcam text (londonblackcabtours: DWaW4v26I-o 9:22, sCEV01MEgkw 14:40, _EMlPgYXDrI
# 5:47, 0.9-0.99; user, 2026-11-06: "this happens often"). Reviewers approved 25 min of such night cuts and rejected
# none; of 12 sampled night cuts left as they were, 8 showed the road ahead, and the one person facing the camera had
# 5 face frames (the others 0, a tunnel 2)
DRIVER_NIGHT_FACES = 3


def driver_clip_track(path, face, work_dir):
    """[(second, CLIP score of DRIVER_SCENES)] every DRIVER_CLIP_EVERY_S through the video."""
    times = [float(t) for t in np.arange(DRIVER_CLIP_EVERY_S / 2, len(face) / FPS, DRIVER_CLIP_EVERY_S)]
    return sorted(_clip_scores(path, times, work_dir, DRIVER_SCENES).items()) if times else []


def driver_clip_runs(sig):
    """[(first frame, end frame, far)] of driver_clip readings in a row that are sure: DRIVER_CLIP_RUN at
    DRIVER_CLIP_SURE within DRIVER_NEAR_S of a face, DRIVER_FAR_RUN at DRIVER_FAR_SURE anywhere (far: only so)."""
    dc = np.asarray(sig.get('driver_clip', np.zeros((0, 2)))).reshape(-1, 2)
    seen = np.flatnonzero(np.asarray(sig.get('face', np.zeros(0))) > 0) / FPS
    near = [bool(len(seen)) and float(np.abs(seen - t).min()) <= DRIVER_NEAR_S for t, _ in dc]

    def runs(counts, sure, need):
        out, run = [], []
        for (t, score), k in zip(dc, counts):
            if k and score >= sure and (not run or t - run[-1] <= 1.5 * DRIVER_CLIP_EVERY_S):
                run.append(t)
                continue
            if len(run) >= need:
                out.append(run)
            run = [t] if k and score >= sure else []
        if len(run) >= need:
            out.append(run)
        return out
    half, merged = DRIVER_CLIP_EVERY_S / 2, []
    for r, far in sorted([(r, False) for r in runs(near, DRIVER_CLIP_SURE, DRIVER_CLIP_RUN)]
                         + [(r, True) for r in runs([True] * len(dc), DRIVER_FAR_SURE, DRIVER_FAR_RUN)]):
        a, b = int(max(0, r[0] - half) * FPS), int((r[-1] + half) * FPS)
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b), merged[-1][2] and far)
        else:
            merged.append((a, b, far))
    return merged


# night both ways, over the whole video: dusk with the street lights on counts as night, as the reviews label it
# (lmALZy7EF-g 27:47-37:47; user, 2026-10-16). On 374 approved segments (104 the brightness rules got wrong, 270
# right) taking CLIP's label where it is sure (0.2/0.8) fixed 54 and broke 3; CLIP alone was right on 334
NIGHT_CLIP = (['a city street at night with the street lights on', 'a dark road at night lit by headlights',
               'a road at night', 'a road at dusk with the street lights on',
               'a street in daylight under an elevated railway', 'a city street on a sunny day',
               'a road on an overcast day', 'a road tunnel', 'the inside of a parking garage',
               'a road at sunset in daylight'], 4)
NIGHT_CLIP_SURE = 0.2  # a piece's middle reading this or less is day, 1 minus it or more night


def night_clip_track(path, duration, work_dir):
    """[(second, CLIP night score of NIGHT_CLIP)] every NIGHT_EVERY_S over the whole video."""
    if not duration:
        return []
    times = [float(t) for t in np.arange(NIGHT_EVERY_S / 2, duration, NIGHT_EVERY_S)]
    return sorted(_clip_scores(path, times, work_dir, NIGHT_CLIP).items())


# lit lamps as small bright spots on a darker surround (sFaIgPDlHa4; user, 2026-10-16): per frame (320 px wide) the
# connected bright pixels (value 230+, the 15 px around at most 110) of 2-150 px. Alone noisy (glints by day), but
# where CLIP is unsure SPOTS_NIGHT or more mean night: on the night test 49 of 81 wrong segments fixed with CLIP and
# them, 43 with CLIP alone, 3 of 197 right ones broken either way
SPOTS_NIGHT = 6
# ... or LAMPS_NIGHT or more lit orange lamps (light_spots), also at dusk: on the same test 54 fixed, 3 broken
LAMPS_NIGHT = 4


def light_spots(png):
    """(small bright spots on a dark surround, small lit orange lamps anywhere) in a frame (PNG bytes). The lamps:
    pixels of hue 8-32 (OpenCV), saturation 140+, value 220+, as at dusk when the sky is still light (user,
    2026-10-16)."""
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    img = cv2.resize(img, (320, 180))
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, sat, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    out = []
    for mask in ((g >= 230) & (cv2.blur(g, (15, 15)) <= 110), (h >= 8) & (h <= 32) & (sat >= 140) & (v >= 220)):
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        out.append(int(((stats[1:, cv2.CC_STAT_AREA] >= 2) & (stats[1:, cv2.CC_STAT_AREA] <= 150)).sum()))
    return tuple(out)


def light_spots_track(path, duration):
    """[(second, spots, lamps)] of light_spots every NIGHT_EVERY_S over the whole video, as night_clip_track."""
    out = []
    for t in np.arange(NIGHT_EVERY_S / 2, duration or 0, NIGHT_EVERY_S):
        png = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.1f}', '-i', path, '-frames:v', '1', '-f',
                              'image2pipe', '-vcodec', 'png', '-'], capture_output=True, timeout=120).stdout
        if png and (n := light_spots(png)) is not None:
            out.append((float(t), *n))
    return out


def night_scene_track(path, sig, work_dir):
    """[(second, CLIP score of NIGHT_SCENES)] every NIGHT_EVERY_S where the picture is as dark as night."""
    dark = sig['sky'] < PARAMS['night_sky']
    if 'ground' in sig:
        dark = dark & (sig['ground'][:len(dark)] < PARAMS['night_ground'])
    times = [float(t) for t in np.arange(NIGHT_EVERY_S / 2, len(dark) / FPS, NIGHT_EVERY_S) if dark[int(t * FPS)]]
    return sorted(_clip_scores(path, times, work_dir, NIGHT_SCENES).items()) if times else []


def _roll(frames):
    """How much the camera rolls side to side, in degrees: the spread of its angle (from corners tracked from frame to
    frame) around its 3-s mean; None when too few frames can be followed."""
    angles = []
    for i in range(1, len(frames)):
        a, b = frames[i - 1], frames[i]
        pts, m = cv2.goodFeaturesToTrack(a, 150, 0.01, 5), None
        if pts is not None and len(pts) >= 20:
            nxt, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, pts, None)
            ok = ok.ravel() == 1
            if ok.sum() >= 10:
                m, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC, ransacReprojThreshold=1)
        angles.append(np.nan if m is None else np.degrees(np.arctan2(m[1, 0], m[0, 0])))
    angles = np.array(angles)
    if len(angles) < 50 or np.isnan(angles).mean() > 0.3:
        return None
    roll = np.cumsum(np.nan_to_num(angles))
    return float(np.std((roll - np.convolve(roll, np.ones(31) / 31, 'same'))[15:-15]))


def step_bob_track(path, duration, every=BOB_EVERY_S, length=15, fps=10, rolls=None):
    """[(start s, share)] of step_bob's measure on a 15-s reading every `every` seconds: a walk inside a drive
    (jhXgQ-mMrnw 9:01-9:52, the one segment its highway drive kept: 0.56-0.81 against 0.33 driving at 5:00; user,
    2026-10-13). A reading of 15 s is noisy, so a hint for the segments, not a cut. rolls: a list to which the
    camera's _roll in each reading is added as (start s, degrees)."""
    w, h = 160, 90
    out = []
    for t in np.arange(0, max(0, (duration or 0) - length), every):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.1f}', '-t', str(length), '-i', path, '-an', '-vf',
                              f'fps={fps},scale={w}:{h},format=gray', '-f', 'rawvideo', '-'],
                             capture_output=True, timeout=300).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
        if len(frames) < 50:
            continue
        if rolls is not None and (r := _roll(frames)) is not None:
            rolls.append((float(t), r))
        frames = frames.astype(np.float32)
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        dy = np.array([cv2.phaseCorrelate(a, b, win)[0][1] for a, b in zip(frames, frames[1:])])
        dy = dy - np.convolve(dy, np.ones(9) / 9, 'same')
        power = np.abs(np.fft.rfft(dy * np.hanning(len(dy)))) ** 2
        hz = np.fft.rfftfreq(len(dy), 1 / fps)
        total = power[(hz >= 0.3) & (hz <= 4.5)].sum()
        if total:
            out.append((float(t), float(power[(hz >= 1.3) & (hz <= 2.6)].sum() / total)))
    return out


def walk_hints(segments, track):
    """[(start s, end s)] of the segments whose step_bob_track readings look like walking: one of
    STEP_BOB_WALK or more, or their middle STEP_BOB_HINT or more."""
    out = []
    for seg in segments:
        inside = [x for t, x in track if seg['start'] <= t + 7.5 <= seg['end']]
        if inside and (max(inside) >= STEP_BOB_WALK or np.median(inside) >= STEP_BOB_HINT):
            out.append((seg['start'], seg['end']))
    return out


def step_bob(path, duration, windows=6, length=15, fps=10):
    """Share of the camera's vertical shake at a walker's step rate (1.3-2.6 Hz), the median over `windows`
    stretches of `length` s read at `fps` (the analysis frames, 2 a second, cannot show steps): 15 walks the
    reviewer named scored 0.54-0.92 (median 0.83), 13 approved drives 0.28-0.59 (user, 2026-10-13: "such videos have
    shaking camera from steps", 9F8zSPj77zI). 0 when too little is read."""
    w, h = 160, 90
    shares = []
    for t in np.linspace(0.15, 0.85, windows) * (duration or 0):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.1f}', '-t', str(length), '-i', path, '-an', '-vf',
                              f'fps={fps},scale={w}:{h},format=gray', '-f', 'rawvideo', '-'],
                             capture_output=True, timeout=300).stdout
        frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
        if len(frames) < 50:
            continue
        win = cv2.createHanningWindow((w, h), cv2.CV_32F)
        dy = np.array([cv2.phaseCorrelate(a, b, win)[0][1] for a, b in zip(frames, frames[1:])])
        dy = dy - np.convolve(dy, np.ones(9) / 9, 'same')  # no slow drift (turns, hills)
        power = np.abs(np.fft.rfft(dy * np.hanning(len(dy)))) ** 2
        hz = np.fft.rfftfreq(len(dy), 1 / fps)
        total = power[(hz >= 0.3) & (hz <= 4.5)].sum()
        if total:
            shares.append(power[(hz >= 1.3) & (hz <= 2.6)].sum() / total)
    return float(np.median(shares)) if len(shares) >= 3 else 0.0


def walking_frames(sheet_path):
    """How many of a contact sheet's frames CLIP sees as taken on foot (a sidewalk, a park path, a shop, a trail)
    rather than from a car; 0 without CLIP. Of 2,380 approved videos one had 5 or more (ifgeBqX6HXI, mostly a
    walk); of 416 rejected, 14 (8ScuEwMmCno, 8xybXtQ0LgA: walks, malls, airports, theme parks)."""
    return sum(x > 0.5 for x in sheet_scores(sheet_path, WALK_SCENES))


DASH_SCENES = (['a photo of a car dashboard and steering wheel', 'a photo of a road', 'a photo of a street',
                'a photo of a highway'], 1)
DASH_BOTTOM_SCENES = (['a car dashboard with a steering wheel', 'a road', 'a car hood', 'a street', 'a highway'], 1)
DASH_SHEET, DASH_BOTTOM = 0.25, 0.35  # mean scores over a sheet's frames, whole and lower halves


def dashboard_view(sheet_path):
    """Whether the camera films from inside the car with the dashboard in view, not the road through the windshield
    (qtODPui4408: dashboard, wheel and a phone fill the lower half): CLIP's mean score on a contact sheet's frames
    of DASH_SHEET or more, or on their lower halves of DASH_BOTTOM or more. Of 600 approved videos none, of 521
    rejected 11 (qtODPui4408 0.38 on lower halves; heyKevTV's interior views 0.29-0.75 on whole frames); the
    highest approved scored 0.20 and 0.32."""
    whole = sheet_scores(sheet_path, DASH_SCENES)
    if whole and np.mean(whole) >= DASH_SHEET:
        return True
    low = sheet_scores(sheet_path, DASH_BOTTOM_SCENES, 'a photo of ', bottom=True)
    return bool(low) and np.mean(low) >= DASH_BOTTOM


# a 360° video (user, 2026-10-22: xfRb0vRvJ2U, "skip all 360 deg videos"): 2:1 (equirectangular) and CLIP's
# median on its contact sheet's frames PANO_SURE or more. Of the 36 2:1 videos with sheets, the 20 in 360° scored
# 0.91-1.00, the others (MotoringMayhem's dash cams and car shows, a drive to Los Angeles) 0.29 or less
PANO_SCENES = (['a 360 degree equirectangular panorama', 'a stretched 360 degree photo with a curved horizon',
                'a spherical panorama of the inside of a car and the road around it',
                'a road seen through a car windshield', 'a street seen from a driving car', 'cars on a race track',
                'cars at a car show', 'a highway seen from a car'], 3)
PANO_SURE = 0.6
# ... or one whose title says so, whatever its frame: KS VAGABOND 360's "360 Boston + VR" comes as 16:9
# (Phpa4yc4AFk, 2mC7da1leAI; user, 2026-10-24); not "360p" or "Route 360". Of the 19 reviewed videos with such a
# title, 12 were left out and 7 rejected
# "360°:" too: no word boundary after "°" before a colon (cDhMwe48JsY, "Lebanon Roads in 360°: Baalbeck"; user,
# 2026-10-25)
PANO_TITLE = re.compile(r"(?i)(?:^|\W)360\s*(?:°|º|˚|degrees?|deg|vr|video|view|cam(?:era)?)(?!\w)|^\W*360\b(?!\s*p\b)"
                        r"|\b360\s*\+\s*vr\b|\bvr\s*360\b|#360\w*")


def pano_view(sheet_path, meta):
    """Whether a video is filmed in 360°: see PANO_SURE and PANO_TITLE."""
    if PANO_TITLE.search(meta.get('title') or ''):
        return True
    w, h = meta.get('width') or 0, meta.get('height') or 0
    if not h or abs(w / h - 2) >= 0.02:
        return False
    scores = sheet_scores(sheet_path, PANO_SCENES, 'a photo of ')
    return bool(scores) and float(np.median(scores)) >= PANO_SURE


WALK_EDGE_S = 300  # how far into a video's start and end to look for a walk to or from the car


def walk_edges(path, duration, work_dir, step=10):
    """(start walk end s, end walk start s) of a walk at the video's start and end, else 0 and duration: CLIP on a
    frame every step s over the first and last WALK_EDGE_S; the walk reaches to the walking frame (WALK_SCENES
    above 0.5) farthest from the edge with at least half the frames up to it, and 5 or more, walking (mYglt3SnDHU
    walks Katoomba's streets between a montage and a sideways stretch: walking frames 0:40-3:30, the drive at 4:25)."""
    if not duration or duration < 2 * WALK_EDGE_S:
        return 0, duration or 0
    first = [t + 0.5 for t in range(0, WALK_EDGE_S, step)]
    last = [duration - WALK_EDGE_S + t + 0.5 for t in range(0, WALK_EDGE_S, step)]
    scores = _clip_scores(path, first + last, work_dir, WALK_SCENES + ('',))

    def reach(times):  # from the edge inwards
        walking = [scores.get(t, 0) > 0.5 for t in times]
        hits = [i for i, w in enumerate(walking) if w and sum(walking[:i + 1]) >= max(5, (i + 1) / 2)]
        return times[hits[-1]] if hits else None
    start, end = reach(first), reach(last[::-1])
    return (int(start + step) if start is not None else 0,
            int(end - step) if end is not None else int(duration))


def driver_frames(frames):
    """How many of the frames show a big face."""
    return sum(_big_face(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)) > 0 for f in frames)


def _longest_run(mask):
    """(length, start, end) of the longest run of True values."""
    best, start = (0, 0, 0), None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start > best[0]:
                best = (i - start, start, i)
            start = None
    return best


# an inset's sides are this share of the frame or more: A3v6lgiYHlU's driver in the top left corner is 13% of the
# width (user, 2026-11-29: "don't add videos with pip driver view camera"); of reviewed videos the smaller sides
# leave out 5 more rejected ones and 8 approved (162 min; maps in a corner among them), the user's trade
INSET_MIN = 0.12


def inset_rectangle(frames):
    """(x0, y0, x1, y1) in a 320x180 frame of a picture-in-picture inset (another camera shown in a corner),
    else None. Over frames spread through a video, scenery edges average away; an inset's inner borders stay
    put and meet in an L, enclosing a corner rectangle whose content keeps changing (unlike a static box)."""
    w, h = 320, 180
    f = np.stack([cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) for x in frames])
    gx = np.abs(np.diff(f, axis=2)).mean(0)  # vertical edges
    gy = np.abs(np.diff(f, axis=1)).mean(0)  # horizontal edges
    gx[:28, :75] = 0  # the time stamps printed on frame sheets
    gy[:28, :75] = 0
    vertical = [(x, *_longest_run(gx[:, x] > 20)) for x in range(int(.05 * w), int(.95 * w))]
    horizontal = [(y, *_longest_run(gy[y, :] > 20)) for y in range(int(.05 * h), int(.95 * h))]
    for x, lv, y0, y1 in vertical:
        if not INSET_MIN * h <= lv <= .7 * h:
            continue
        for y, lh, x0, x1 in horizontal:
            if not INSET_MIN * w <= lh <= .7 * w:
                continue
            top, bottom = abs(y - y1) <= 6 and y0 <= .2 * h, abs(y - y0) <= 6 and y1 >= .8 * h
            left, right = abs(x - x1) <= 6 and x0 <= .2 * w, abs(x - x0) <= 6 and x1 >= .8 * w
            if (top or bottom) and (left or right):
                rx0, rx1 = (0, x) if left else (x, w)
                ry0, ry1 = (0, y) if top else (y, h)
                if f[:, ry0:ry1, rx0:rx1].std(axis=0).mean() > 12:
                    return rx0, ry0, rx1, ry1
    return None


# a batch whose videos mostly show the driver in a corner shows it in its others too, faint where the inset's
# content matches the scenery next to it (hGZmmnwo75o: the light car window beside a light sky; user, 2026-10-31):
# where PIP_BATCH_N of a batch's videos left out as picture-in-picture share an inset, its undecided videos with
# PIP_BORDER of both inner borders there are left out too. Over all batches only livinginguernsey has such an inset
# (20 videos): of its others 7 rejected pass, its 4 approved and 6 other rejected ones not (approved: 0.41 at most)
PIP_BATCH_N, PIP_BORDER = 5, 0.7


def inset_borders(frames, rect):
    """(vertical, horizontal): the share of an inset's inner borders (rect: x0, y0, x1, y1 in a 320x180 frame) where
    the edge, averaged over frames, is twice that 4-8 px either side of it and over 6."""
    f = np.stack([cv2.resize(x, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32) for x in frames])
    gx, gy = np.abs(np.diff(f, axis=2)).mean(0), np.abs(np.diff(f, axis=1)).mean(0)
    x0, y0, x1, y1 = rect
    xs, ys = x1 if x0 == 0 else x0, y1 if y0 == 0 else y0
    rows, cols = slice(y0 + 4, y1 - 4), slice(x0 + 4, x1 - 4)
    on = gx[rows, max(xs - 2, 0):xs + 2].max(1)
    side = np.median(np.concatenate([gx[rows, max(xs - 8, 0):max(xs - 4, 0)], gx[rows, xs + 4:xs + 8]], 1), 1)
    vertical = ((on > 2 * side) & (on > 6)).mean()
    on = gy[max(ys - 2, 0):ys + 2, cols].max(0)
    side = np.median(np.concatenate([gy[max(ys - 8, 0):max(ys - 4, 0), cols], gy[ys + 4:ys + 8, cols]], 0), 0)
    return float(vertical), float(((on > 2 * side) & (on > 6)).mean())


def batch_inset(plan, out_dir):
    """((x0, y0, x1, y1) to 4 px, how many) of the inset PIP_BATCH_N or more of a batch's videos left out as
    picture-in-picture share, else None."""
    rects = Counter()
    for v, p in plan.items():
        if ('picture-in-picture' in (p.get('exclude') or '')
                and (frames := sheet_frames(os.path.join(out_dir, f'{v}.jpg'))) and (r := inset_rectangle(frames))):
            rects[tuple(int(round(x / 4) * 4) for x in r)] += 1
    return rects.most_common(1)[0] if rects and rects.most_common(1)[0][1] >= PIP_BATCH_N else None


def sheet_frames(path):
    """The grey frames of a contact sheet written by contact_sheet (4 columns of 320x180)."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return []
    return [img[r:r + 180, c:c + 320] for r in range(0, img.shape[0], 180) for c in range(0, img.shape[1], 320)]


def thumbnail_face(video_id):
    """True when the video's YouTube thumbnail shows a big face. Thumbnails are often made-up artwork,
    so this only flags a video for checking; it never cuts anything."""
    try:
        data = requests.get(f'https://i.ytimg.com/vi/{video_id}/hqdefault.jpg', timeout=15).content
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    except requests.RequestException:
        return False
    if img is None:
        return False
    img = img[45:315] if img.shape[:2] == (360, 480) else img  # hqdefault pads 16:9 pictures with black bars
    return _big_face(cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)) > 0


def signals(path):
    """Per analysis frame: camera motion, similarity to previous frame (plain and allowing for a turn),
    flatness, sky brightness, how much of the frame a big face covers, and the picture's overall sideways and
    vertical shift (a forward camera's flow spreads out from the middle, so both stay near 0; a sideways camera
    slides one way, a shaking one jumps up and down)."""
    band = slice(int(H * 0.25), int(H * 0.70))   # road and buildings: no sky, no bonnet
    motion, ncc, pan, std, sky, face, shift_x, shift_y, spread = [], [], [], [], [], [], [], [], []
    ground = []  # brightness of the road and buildings: dark streets under a still-light sky are night too
    third = W // 3
    prev = prev_thumb = None
    for f in frames(path, letterbox(path)):  # the sky is the top of the picture, not a black bar above it
        face.append(_big_face(f))
        thumb = _normalised_thumb(f)
        if prev is None:
            motion.append(0.0)
            ncc.append(1.0)
            pan.append(1.0)
            shift_x.append(0.0)
            shift_y.append(0.0)
            spread.append(0.0)
        else:
            pan.append(_best_shifted_ncc(prev_thumb, thumb))
            flow = cv2.calcOpticalFlowFarneback(prev, f, None, 0.5, 2, 9, 2, 5, 1.1, 0)
            mag = np.hypot(flow[band, :, 0], flow[band, :, 1])
            motion.append(float(np.median(mag)))  # median ignores other traffic moving past
            shift_x.append(float(np.median(flow[band, :, 0])))
            shift_y.append(float(np.median(flow[band, :, 1])))
            # driving forward, the right of the picture flows right and the left flows left; aimed sideways,
            # both sides slide the same way
            spread.append(float(np.median(flow[band, -third:, 0]) - np.median(flow[band, :third, 0])))
            # correlation of brightness-normalised frames: lamps and exposure changes keep it high, cuts do not
            ncc.append(float((thumb * prev_thumb).mean()))
        std.append(float(f.std()))
        sky.append(float(f[: H // 3].mean()))
        ground.append(float(f[band].mean()))
        prev, prev_thumb = f, thumb
    return {k: np.array(v) for k, v in
            (('motion', motion), ('ncc', ncc), ('pan', pan), ('std', std), ('sky', sky), ('ground', ground),
             ('face', face),
             ('shift_x', shift_x), ('shift_y', shift_y), ('spread', spread))}


def contact_sheet(path, duration, out_png, n=12, cols=4):
    """Grid of n colour frames spread over the video, each stamped with its time, for review."""
    tiles = []
    for t in np.linspace(duration * 0.02, duration * 0.98, n):
        out = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.1f}', '-i', path, '-frames:v', '1',
                              '-vf', 'scale=320:180', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                             capture_output=True)
        img = (np.frombuffer(out.stdout, np.uint8).reshape(180, 320, 3).copy()
               if len(out.stdout) == 320 * 180 * 3 else np.zeros((180, 320, 3), np.uint8))
        label = f'{int(t) // 60}:{int(t) % 60:02d}'
        cv2.putText(img, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
        cv2.putText(img, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(img)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    if not cv2.imwrite(out_png, np.vstack(rows)):  # silent otherwise: wsl5090's full disk, 2026-11-01
        raise OSError(f'No space left on device? could not write {out_png}')


def _rolling_median(x, n):
    if n <= 1 or len(x) == 0:
        return x
    pad = n // 2
    xp = np.pad(x, pad, mode='edge')
    return np.array([np.median(xp[i:i + n]) for i in range(len(x))])


def _rolling_mean(x, n):
    """Mean over a centred window of n frames; near the ends, over the frames that exist rather than padding
    with zeros, which would make the first and last half-window look emptier than they are."""
    k = np.ones(n)
    return np.convolve(x, k, mode='same') / np.convolve(np.ones(len(x)), k, mode='same')


def _jitter(sig):
    """How much the picture's vertical shift varies over 10 s: a steady camera barely, a shaking one a lot."""
    y = sig['shift_y']
    n = 10 * FPS
    return np.sqrt(np.maximum(_rolling_mean(y * y, n) - _rolling_mean(y, n) ** 2, 0))


def _sideways(sig, p, relative=False):
    """Moving frames, and moving frames whose flow does not spread out from the middle (camera aimed sideways).
    relative: also well under the video's own spread while moving (angle_relative times its median): a forward
    camera that spreads little all along (9coEBrZmkWc, CuseVegas: median 0.61, forward cameras 1.1-1.5) is cut only
    where it turns (user, 2026-10-16)."""
    moving = sig['motion'] > 2 * p['moving_flow']
    ratio = sig['spread'] / (sig['motion'] + 0.05)
    limit = p['angle_spread']
    if relative and p.get('angle_relative') and moving.sum() >= 60 * FPS:
        limit = min(limit, p['angle_relative'] * float(np.median(ratio[moving])))
    return moving, moving & (ratio < limit)


def footage_problem(sig, p=PARAMS):
    """Why a whole video is unusable from its camera, or None (signals saved before these checks: None)."""
    if 'shift_y' in sig and np.median(_jitter(sig)) > p['shake_jitter']:
        return 'the camera shakes too much'
    aerial = np.asarray(sig.get('aerial', np.zeros((0, 2)))).reshape(-1, 2)
    if len(aerial) >= AERIAL_FRAMES // 2 and (up := (aerial[:, 1] >= 0.5).sum()) >= AERIAL_SHARE * len(aerial):
        return f'drone footage (an aerial view in {up} of {len(aerial)} frames)'
    if 'spread' in sig:
        moving, sideways = _sideways(sig, p)
        if moving.sum() >= 60 * FPS and sideways.sum() / moving.sum() > VIDEO_SIDEWAYS_SHARE:
            return f'the camera does not face forward ({sideways.sum() / moving.sum():.0%} of the driving)'
    return None


def _drop_short_runs(mask, n):
    """Give runs shorter than n samples the value of the run before them (the next one at the start)."""
    out = mask.copy()
    edges = [0] + [i for i in range(1, len(mask)) if mask[i] != mask[i - 1]] + [len(mask)]
    for a, b in zip(edges, edges[1:]):
        if b - a < n and len(edges) > 2:
            out[a:b] = out[a - 1] if a > 0 else mask[b]
    return out


def _runs(mask):
    """(start, end) index pairs of consecutive True values, end exclusive."""
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def _label_runs(mask):
    """Each frame's run number (1, 2, ...) within mask, 0 outside it."""
    starts = mask & ~np.r_[False, mask[:-1]]
    return np.where(mask, np.cumsum(starts), 0)


def _stopped(moving, p):
    """Frames the car stands still, a stop at a video's start or end taking in the bursts of creeping around it."""
    stopped = ~moving
    for order in (slice(None), slice(None, None, -1)):  # the start, then the end read backwards
        runs = _runs(stopped[order])
        if runs and runs[0][0] == 0 and (runs[0][1] - runs[0][0]) / FPS >= p['edge_parked_s']:
            i = 0
            while i + 1 < len(runs) and (runs[i + 1][0] - runs[i][1]) / FPS < p['edge_burst_s']:
                i += 1
            stopped[order][:runs[i][1]] = True
    return stopped


def edge_stops(sig, p=PARAMS):
    """[(start s, end s)] of the stops at a video's start or end that propose would cut."""
    n = len(sig['motion'])
    moving = _rolling_median(sig['motion'], p['smooth_s'] * FPS) > p['moving_flow']
    return [(a / FPS, b / FPS) for a, b in _runs(_stopped(moving, p))
            if (a == 0 or b == n) and (b - a) / FPS > max(p['edge_stop_s'], 3)]


def camera_tilt(sig, n, p=PARAMS):
    """(tilted up, tilted down) per analysis frame: the median height of the road users YOLO sees over a minute
    is past tilt_up (only at the bottom edge: the camera looks at the sky) or under tilt_down (only at the top: the
    dashboard). Looking ahead it is 0.62-0.66; KgEL7td3JK0 tilted up from 16:42 to the end: 0.95."""
    y = np.repeat(sig['object_y'], URBAN_EVERY_S * FPS)[:n]
    y = np.pad(y, (0, n - len(y)), mode='edge') if len(y) else np.full(n, np.nan)
    # not while the car stands: the car ahead in a queue sits low in the picture (QItJWr8fsR4 166-255s, stopped in
    # Dublin traffic; user, 2026-10-19)
    if 'motion' in sig:
        y = np.where(_rolling_median(np.asarray(sig['motion'][:n], float), p['smooth_s'] * FPS)[:n]
                     <= p['moving_flow'], np.nan, y[:len(sig['motion'][:n])]) if len(sig['motion']) >= n else y
    half = 30 * FPS
    med = np.array([np.nanmedian(w) if np.isfinite(w := y[max(0, i - half):i + half]).sum() >= 4 else np.nan
                    for i in range(0, n, FPS)])
    med = np.repeat(med, FPS)[:n]
    # ... and higher than the video's own usual by TILT_MARGIN: a camera mounted low sees road users low all along
    # (7hYOYuyq75U, icbwAVkek8Q, AK_tsTz04Vk, YcD4BADV13Y; user, 2026-10-21: "it does not seem to work well"). Of 408
    # reviewed cuts, 61 approved in full had a usual of 0.83, the others 0.67: the margin leaves 36 of the 61 and 260
    # of the 340 kept out (the user's choice). The usual: the median of the video's readings not past tilt_up
    usual = np.nanmedian(y[y <= p['tilt_up']]) if np.isfinite(y).any() and (y <= p['tilt_up']).sum() >= 10 else 0
    with np.errstate(invalid='ignore'):
        return med > max(p['tilt_up'], usual + TILT_MARGIN), med < p['tilt_down']


TILT_MARGIN = 0.03  # see camera_tilt
SKY_SEEN, SKY_Y = 0.3, 0.945  # see sky_camera


def sky_camera(sig, n, p=PARAMS):
    """Whether the camera looks up at the sky all through: road users seen in under SKY_SEEN of the readings while the
    car moves, at a median height past SKY_Y (only at the bottom edge). camera_tilt misses it: its minutes see too
    few to judge (ur0qDEgjrJs, towers of Kuala Lumpur filmed from below for 44 min: 0.11 seen at 0.96; user,
    2026-11-02). Of reviewed videos only it and A_Ck_fVXcuY (0.26, 0.954), both rejected, pass; the nearest
    approved is 7E8ARSyeWZk (0.30, 0.937)."""
    y = np.asarray(sig['object_y'], float)
    moving = _rolling_median(np.asarray(sig['motion'][:n], float), p['smooth_s'] * FPS) > p['moving_flow']
    if not len(y) or not len(moving):
        return False
    m = moving[np.minimum(np.arange(len(y)) * URBAN_EVERY_S * FPS, len(moving) - 1)]
    seen = np.isfinite(y) & m
    return m.sum() >= 24 and seen.sum() < SKY_SEEN * m.sum() and seen.any() and np.median(y[seen]) > SKY_Y


SIDEWAYS_DARK = 0.5  # a sideways stretch this much in the dark is only a hint (see propose)


REPEAT_MIN_S = 300  # a stretch at least this long matching footage earlier in the video is a repeat


def repeated_footage(sig):
    """[(start s, end s, lag s)] of footage that repeats earlier footage of the video (UCLgFDrgDENPf7a59tsj8d_A's
    hour-long videos are often the same 30 min twice: YJAsLoJ_pBM, 30 more; user, 2026-10-16): per second, sky,
    road and motion within 1.5, 1.5 and 0.3 of the same measures `lag` seconds earlier, for REPEAT_MIN_S or more
    while the car moves. The first lag with such a run is taken."""
    n = len(sig['sky']) // FPS
    if n < 2 * REPEAT_MIN_S or 'ground' not in sig:
        return []
    sec = lambda x: np.asarray(x[:n * FPS], float).reshape(n, FPS).mean(1)  # noqa: E731
    sky, gr, mo = sec(sig['sky']), sec(sig['ground'][:len(sig['sky'])]), sec(sig['motion'])
    for lag in range(REPEAT_MIN_S, n - REPEAT_MIN_S + 1):
        same = (np.abs(sky[lag:] - sky[:-lag]) < 1.5) & (np.abs(gr[lag:] - gr[:-lag]) < 1.5) \
            & (np.abs(mo[lag:] - mo[:-lag]) < 0.3)
        if same.sum() < REPEAT_MIN_S:
            continue
        out = [(lag + a, lag + b, lag) for a, b in _runs(same)
               if b - a >= REPEAT_MIN_S and (mo[lag + a:lag + b] > 0.5).mean() > 0.5]
        if out:
            return out
    return []


def rear_camera_from(sig, p=PARAMS):
    """Seconds from which the rest of the video is the rear camera, else None: the moving frames' flow converges
    there to the end (median spread ratio under REAR_SPREAD) after spreading out before it (over FRONT_SPREAD).
    UCLgFDrgDENPf7a59tsj8d_A switches at 5:00 (l-sh484PHAw, mtmfpTVCFWA, n8nPtJAEtmI, lYvXd8eky6E, kMxiZs3hPqw;
    user, 2026-10-16); of 4,328 approved segments of 2 min or more one has a median under 0 (forward: 1.1-1.5)."""
    if 'spread' not in sig:
        return None
    moving = sig['motion'] > 2 * p['moving_flow']
    r = np.where(moving, sig['spread'] / (sig['motion'] + 0.05), np.nan)
    ok = np.isfinite(r)
    if ok.sum() < 120 * FPS:
        return None
    # the switch: the time that best parts frames spreading out before it from frames converging after it, on the
    # spread's 10-s median: a turn's converging moment before the switch pulled it a minute early (dGn9jpFKb2M 4:13,
    # IIKIf6nEJQQ 4:12 for 4:59; user, 2026-10-16)
    half = 5 * FPS
    sm = np.array([np.nanmedian(w) if np.isfinite(w := r[max(0, i - half):i + half]).any() else np.nan
                   for i in range(len(r))])
    okm = np.isfinite(sm)
    ahead = np.cumsum(okm & (sm > 0))                     # forward frames up to each frame
    behind = np.cumsum((okm & (sm < 0))[::-1])[::-1]      # converging frames from each frame on
    score = ahead[:-1] + behind[1:]
    # a wait around the switch (no moving frames: dGn9jpFKb2M stands 4:15-5:00, l-sh484PHAw after 5:00) leaves a
    # stretch of equal bests: the switch is the strongest frame jump in it (the picture changes at once), else
    # its first moment
    best = np.flatnonzero(score == score.max()) + 1
    ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
    near = ev[(ev[:, 0] * FPS >= best[0] - FPS) & (ev[:, 0] * FPS <= best[-1] + FPS)]
    t = int(round(near[np.argmax(near[:, 2]), 0] * FPS)) if len(near) else int(best[0])
    head, tail = r[:t][ok[:t]], r[t:][ok[t:]]
    # four minutes of front camera first, and a rear part of a fifth of the video or more: a converging end of a
    # drive (AaHFLxo7h4A, the last 7 of 65 min at -0.34) is no camera switch, nor one converging stretch among
    # others (0vfUg5xioIE after 34:00: -1.5, then 0.3 and 0.1): 70% of the rest converges
    if t >= 240 * FPS and len(r) - t >= len(r) / 5 and len(tail) >= 60 * FPS and np.median(tail) < REAR_SPREAD \
            and (tail < 0).mean() >= 0.7 and np.median(head) > FRONT_SPREAD:
        return t / FPS
    return None


REAR_SPREAD, FRONT_SPREAD = -0.2, 0.5


SHOT_MIN_S, SIDE_SHOT = 20, 'a side view for a whole shot'  # see propose
# a side view by the flow that CLIP sees as the road ahead is kept (user, 2026-10-22: 1zoB_Rie-KE 9:06-10:24, a car
# turning along a winding road): SIDE_FRAMES frames of each, the middle of their scores for SIDE_SCENES' first 7 at
# SIDE_FORWARD or more. On reviewed videos that keeps 43 of 49 such cuts the reviewers approved anyway (92 of 100
# min); of a sample of 170 they left cut, 89 (166 min) look ahead to CLIP too: tunnels, bridges, highways, dark roads
SIDE_SCENES = (['a road ahead seen through a car windshield', 'a winding road ahead seen from a car',
                'a car turning at an intersection, seen through the windshield',
                'a city street seen from a driving car',
                'a highway seen from a car', 'a residential street seen from a car', 'traffic ahead on a road',
                'a view out of the side window of a moving car', 'houses at the roadside seen from a car side window',
                'parked cars seen from the side window of a car', 'a passenger looking out of a car window'], 7)
SIDE_FRAMES, SIDE_FORWARD = 6, 0.8
SIDE_CUT = re.compile(rf'(?:camera not facing forward|{SIDE_SHOT}|camera turned to the side \([^)]*\)) (\d+)-(\d+)s')


# a scene off the road edited into a drive (3MCWs0IRUiE 0:46-1:24: a photo shoot on the rocks by the sea, faded in and
# out between two frames of the same crossing; user, 2026-11-15): where YOLO sees a big person close by and no vehicle
# ahead (walk_view) for OFF_ROAD_READINGS readings in a row or more, in a drive (a vehicle ahead in OFF_ROAD_AHEAD of
# all its readings), and CLIP sees OFF_SCENES' first ones in OFF_ROAD_FRAMES frames (middle score OFF_ROAD_AT). Of 30
# such approved stretches (3 readings or more) sampled, one scored that high: 15 s of a street with a man beside the
# camera (3DAdCDRzM58), hence 4 readings; the photo shoot scored 1.0
OFF_SCENES = (['people posing for a photo outdoors', 'a person standing on rocks by the sea', 'people on a beach',
               'a person walking toward the camera on a path', 'a person taking a selfie outdoors', 'people in a park',
               'a woman looking at her phone outdoors',
               'a road ahead seen through a car windshield', 'a city street seen from a driving car',
               'traffic ahead on a road', 'a motorcyclist ahead on a road seen from a car',
               'a cyclist ahead on a bike lane', 'pedestrians crossing the street in front of a car',
               'the inside of a car with the driver', 'a road tunnel', 'a street at night seen from a car'], 7,
              'a photo of ')
OFF_ROAD_READINGS, OFF_ROAD_AHEAD, OFF_ROAD_FRAMES, OFF_ROAD_AT, OFF_ROAD_PAD_S = 4, 0.3, 5, 0.9, 5


def off_road_candidates(sig):
    """[(start s, end s)] where a big person is close by and no vehicle ahead OFF_ROAD_READINGS readings in a row or
    more, in a drive (see OFF_SCENES), padded by OFF_ROAD_PAD_S."""
    wv = np.asarray(sig.get('walk_view', np.zeros((0, 2)))).reshape(-1, 2)
    if len(wv) < 20 or wv[:, 1].mean() < OFF_ROAD_AHEAD:
        return []
    end = len(sig.get('motion', [])) / FPS or len(wv) * URBAN_EVERY_S
    return [(max(0, a * URBAN_EVERY_S - OFF_ROAD_PAD_S), min(end, b * URBAN_EVERY_S + OFF_ROAD_PAD_S))
            for a, b in _runs((wv[:, 0] == 1) & (wv[:, 1] == 0)) if b - a >= OFF_ROAD_READINGS]


def off_road_track(path, sig, work_dir):
    """[(start s, end s)] of off_road_candidates CLIP sees as people off the road (see OFF_SCENES)."""
    return _clip_stretches(path, off_road_candidates(sig), work_dir, OFF_SCENES, OFF_ROAD_FRAMES, OFF_ROAD_AT)


def side_forward_track(path, sig, work_dir):
    """[(start s, end s)] of the side views propose cuts that CLIP sees as the road ahead (see SIDE_FORWARD)."""
    stretches = [(int(a), int(b)) for a, b in SIDE_CUT.findall('; '.join(propose(sig)[1]))]
    return _clip_stretches(path, stretches, work_dir, SIDE_SCENES, SIDE_FRAMES, SIDE_FORWARD)


# a stop at the kerb this long is cut, not a hint: reviewers cut 500 of the 724 of 60 s or more, about half of the
# shorter ones (user, 2026-10-22: dqOYZTqmCG8, 9ol5sRj8R54 parked)
KERB_CUT_S = 60


def propose(sig, p=PARAMS):
    """Return proposed segments [{start, end, night}] in seconds, plus the reasons for each cut."""
    n = len(sig['motion'])
    if n == 0:
        return [], []
    moving = _rolling_median(sig['motion'], p['smooth_s'] * FPS) > p['moving_flow']
    blank = sig['std'] < p['blank_std']
    ncc = sig['ncc']
    # a cut is one sharp drop between coherent frames; turns and dark scenes drop over several frames
    cut = np.zeros(n, bool)
    cut[1:-1] = (ncc[1:-1] < p['cut_ncc']) & (ncc[:-2] > p['cut_neighbour_ncc']) & (ncc[2:] > p['cut_neighbour_ncc'])
    cut &= ~blank
    # in a corner the view slides sideways, so it still matches once shifted; a cut matches at no shift.
    # Off (None) until calibrated on labelled corners: missing a real cut is worse than an extra split.
    if p.get('cut_pan_ncc') is not None and 'pan' in sig:
        cut &= sig['pan'] < p['cut_pan_ncc']
    # under a bridge or in a short tunnel the sky goes dark for a moment and comes back; a cut does not
    sky = sig['sky']
    for i in np.flatnonzero(cut):
        before, after = sky[max(0, i - 20):max(0, i - 6)], sky[i + 6:i + 20]
        if not len(before) or not len(after):
            continue
        if sky[max(0, i - 8):i + 9].min() < p['bridge_dip'] * min(before.mean(), after.mean()):
            cut[i] = False
            continue
        ref = np.median(sky[max(0, i - 10 * FPS):max(1, i - FPS)])
        # ... and sun glare: a brief bright spike with the light as before after it (px5Fob6umxw 44:24, _maBKxVgQI4,
        # XZcQC5inyBc; user, 2026-10-16). Of 699 cuts shown in reviewed stretches: 26 false and 7 real are such
        spike = sky[max(0, i - 8):i + 9].max() / max(1e-6, max(before.mean(), after.mean()))
        # ... also a strong one of up to 5 s, 1.4 times the light before it (Eac0h_zX9es 18:24: 1.42 for 5 s, two cuts
        # 2 s apart; user, 2026-10-17): of the reviewed cuts such, 31 false and 9 real (the brief ones: 20 and 4)
        brief = 0 < (sky[max(0, i - 2 * FPS):i + 4 * FPS] > 1.15 * ref).sum() / FPS <= p['short_dip_s']
        around = sky[max(0, i - 4 * FPS):i + 6 * FPS]
        long_glare = around.max() >= 1.4 * ref and 0 < (around > 1.15 * ref).sum() / FPS <= 5
        if (i + 10 * FPS <= len(sky)
                and ((spike >= p['glare_spike'] and brief) or long_glare)
                and abs(np.median(sky[i + 3 * FPS:i + 10 * FPS]) - ref) <= 0.15 * ref):
            cut[i] = False
            continue
        # ... and a shallower dip that lasts no longer than a bridge takes to pass (a second or so; long overpasses
        # and the El are the night rules' business), with the light back after it (user, 2026-10-16). Of 828 cuts
        # shown in reviewed stretches (539 false, 289 real): 176 false and 47 real are such
        low = sky[max(0, i - 8):i + 9].min() < p['short_dip'] * min(before.mean(), after.mean())
        if (i + 10 * FPS <= len(sky) and low
                and 0 < (sky[max(0, i - 2 * FPS):i + 4 * FPS] < 0.8 * ref).sum() / FPS <= p['short_dip_s']
                and np.median(sky[i + 3 * FPS:i + 10 * FPS]) >= 0.8 * ref):
            cut[i] = False
    # half a second apart, frames under an elevated railway, in a corner or past flickering light differ like a
    # cut; at the full frame rate a real cut is a jump between two frames (see skip_events). Videos analysed
    # with it keep only the cuts such a jump confirms within a second.
    if sig.get('skips') is not None:
        jumps = np.asarray(sig['skips']).reshape(-1, 3)
        jumps = jumps[jumps[:, 2] >= p['cut_confirm_ratio'], 0]
        for i in np.flatnonzero(cut):
            if not (np.abs(jumps - i / FPS) <= 1).any():
                cut[i] = False

    stamps = stamp_cuts(sig)
    clocks, unsure_clocks = clock_cuts(sig, p)
    clocks = [(a, b) for a, b in clocks if all(abs(a - x) > 30 for x in stamps)]
    stamps = sorted(stamps + [a + 1 if b > a else a for a, b in clocks])  # the first second past the old clock
    for t in stamps:  # footage of another drive: a cut whatever the picture says
        if 0 < int(t * FPS) < n:
            cut[int(t * FPS)] = True
    keep = ~blank
    for a, b in clocks:  # between the last second at the old time and the first at the new
        keep[int((a + 1) * FPS):int(b * FPS)] = False
    notes = []
    for a, b, lag in repeated_footage(sig):  # the same footage again: once is enough
        keep[a * FPS:b * FPS] = False
        notes.append(f'{a // 60}:{a % 60:02d}-{b // 60}:{b % 60:02d} repeats the footage from '
                     f'{(a - lag) // 60}:{(a - lag) % 60:02d}')
    if (rear := rear_camera_from(sig, p)) is not None:  # the rest of the video is the rear camera
        keep[int(rear * FPS):] = False
        notes.append(f'rear camera from {int(rear) // 60}:{int(rear) % 60:02d}')
    for a, b in unsure_clocks:  # see clock_cuts
        notes.append(f'the time stamp in the picture changes to another time between {int(a) // 60}:{int(a) % 60:02d}'
                     f' and {int(b) // 60}:{int(b) % 60:02d} (footage of another drive): check where')
    if stamps:
        notes.append('the time stamp in the picture jumps at '
                     + ', '.join(f'{int(t) // 60}:{int(t) % 60:02d}' for t in stamps) + ': footage of another drive')
    for a, b in np.asarray(sig.get('garage', np.zeros((0, 2)))).reshape(-1, 2):  # see garage_edges
        keep[int(a * FPS):int(b * FPS)] = False
        notes.append(f'in a garage {int(a) // 60}:{int(a) % 60:02d}-{int(b) // 60}:{int(b) % 60:02d}')
    if float(sig.get('intro_end', 0)) > 0:  # see clip_intro
        end = int(float(sig['intro_end']))
        keep[:end * FPS] = False
        notes.append(f'intro 0-{end}s (a map, title or logo)')
    for a, b in np.asarray(sig.get('lots', np.zeros((0, 2)))).reshape(-1, 2):  # see parking_lots
        keep[int(a * FPS):int(b * FPS)] = False
        notes.append(f'in a parking lot {int(a) // 60}:{int(a) % 60:02d}-{int(b) // 60}:{int(b) % 60:02d}')
    for a, b in np.asarray(sig.get('kerb', np.zeros((0, 2)))).reshape(-1, 2):  # see kerb_stops
        at = f'{int(a) // 60}:{int(a) % 60:02d}-{int(b) // 60}:{int(b) % 60:02d}'
        if b - a >= KERB_CUT_S:  # parked, most likely: see KERB_CUT_S
            keep[int(a * FPS):int(b * FPS)] = False
            notes.append(f'parked at the kerb {at}')
        else:
            notes.append(f'stopped at the kerb? {at}: cut it if parked, keep a wait in traffic')
    for a, b in np.asarray(sig.get('chapter_cuts', np.zeros((0, 2)))).reshape(-1, 2):  # see chapter_cuts
        keep[int(a * FPS):int(b * FPS)] = False
        notes.append(f'not the drive by its chapter {int(a) // 60}:{int(a) % 60:02d}-{int(b) // 60}:{int(b) % 60:02d}'
                     ' (highlights or a preview)')
    if float(sig.get('outro_start', 0)) > 0:  # see clip_outro
        start = outro_cut(sig)
        keep[start * FPS:] = False
        notes.append(f'outro from {start // 60}:{start % 60:02d} (a slideshow, map, title or end screen)')
    if float(sig.get('labelled_montage', 0)) > 0:  # see montage_label
        end = int(float(sig['labelled_montage']))
        keep[:end * FPS] = False
        notes.append(f'montage of highlights 0-{end}s (its caption says so)')
    elif (end := rapid_montage_end(sig)) is not None:
        keep[:end * FPS] = False
        notes.append(f'montage of highlights 0-{end}s (a cut every second or two)')
    elif (end := montage_end(sig)) is not None:  # a hint: in most channels early cuts are something else
        notes.append(f'possible montage of highlights 0-{end}s: check where the drive starts')
    sat = sig.get('saturation')
    if (sat is not None and len(sat) and sig.get('skips') is not None and 'spread' in sig
            and sat[0] > max(p['intro_saturation'], p['intro_saturation_ratio'] * np.median(sat))):
        moving_now = sig['motion'] > 2 * p['moving_flow']
        forward = moving_now & (sig['spread'] / (sig['motion'] + 0.05) >= p['angle_spread'])
        drive = np.flatnonzero(_rolling_mean(forward.astype(float), 5 * FPS) > 0.5)
        start = drive[0] / FPS if len(drive) else p['intro_max_s']
        cuts = [t for t in np.asarray(sig['skips']).reshape(-1, 3)[:, 0] if 0 < t <= min(start + 1, p['intro_max_s'])]
        end = int((max(cuts) if cuts else min(start, p['intro_max_s'])) * FPS)
        keep[:end] = False
        notes.append(f'intro 0-{end / FPS:.0f}s (a map or title before the drive)')
    parked = np.asarray(sig['parked']).reshape(-1, 2) if 'parked' in sig else None  # see parked_edges
    for a, b in _runs(_stopped(moving, p)):
        at_edge = a == 0 or b == n
        limit = p['edge_stop_s'] if at_edge else p['mid_stop_s']
        if (b - a) / FPS <= limit:
            continue
        # a wait in traffic, unless parked; no wait lasts longer than a stop mid-video may (ifgeBqX6HXI: 17 min
        # filming a beach at sunset)
        if (at_edge and parked is not None and 3 < (b - a) / FPS <= p['mid_stop_s']
                and not any(x < b / FPS and a / FPS < y for x, y in parked)):
            notes.append(f'stationary {a / FPS:.0f}-{b / FPS:.0f}s (edge, kept: waiting in traffic?)')
            continue
        keep[a:b] = False
        notes.append(f"stationary {a / FPS:.0f}-{b / FPS:.0f}s{' (edge)' if at_edge else ''}")
    for i in np.flatnonzero(cut):
        notes.append(f'cut at {i / FPS:.0f}s' + (' (the light dims before it and is back within 10 s: an overpass?)'
                                                 if overpass_like(sky, i) else ''))
    if 'face' in sig:  # signals saved before this check have no face trace
        # a camera on the driver keeps seeing him, but turning his head hides the face for a while, so judge
        # the share of frames with a big face over a longer window rather than frame by frame
        share = _rolling_mean((sig['face'] > 0).astype(float), p['driver_window_s'] * FPS)
        runs = [(a, b) for a, b in _runs(share > p['driver_share']) if (b - a) / FPS >= p['driver_min_s']]
        # a few close faces (passers-by) are no camera on the driver: a hint under DRIVER_CUT_SHARE (user,
        # 2026-10-14: 248nL9hGz8s split at 10:52-11:44 for 13%; 8 of the 12 cuts approved across were under 0.2)
        sure = [share[a:b].max() >= DRIVER_CUT_SHARE for a, b in runs]
        # ... and where CLIP sees the driver, face or not (driver_clip_runs)
        near = [True] * len(runs)  # runs a face found, or near one: the gap between two is bridged below
        for a, b, far in driver_clip_runs(sig):
            if np.median(sig['sky'][a:b]) < p['night_sky'] and (sig['face'][a:b] > 0).sum() < DRIVER_NIGHT_FACES:
                notes.append(f'camera on the driver? {a / FPS:.0f}-{b / FPS:.0f}s: CLIP says so, but at night and '
                             'with no face found: check')
                continue
            # ... nor a shortest run (DRIVER_CLIP_RUN readings) with no face in it: AFvSKLhkguo's 3:30-3:50 on a
            # promenade (0.95, 0.97; one face frame in the whole video; user, 2026-11-27: "mislabelled detection, it
            # happens often"). Reviewers took back 15-22% of such cuts whatever the scores; flagged, not cut (user)
            if not far and (b - a) / FPS <= DRIVER_CLIP_RUN * DRIVER_CLIP_EVERY_S and not (sig['face'][a:b] > 0).any():
                notes.append(f'camera on the driver? {a / FPS:.0f}-{b / FPS:.0f}s: CLIP says so twice, no face in '
                             'it: check')
                continue
            k = int(np.searchsorted([x for x, _ in runs], a))
            runs.insert(k, (a, b))
            sure.insert(k, True)
            near.insert(k, not far)
        # ... unless next to a cut one, and then the footage between them is the driver too, the face turned away for
        # a while (1MDz3XJ82Oc 0:57-1:57; user, 2026-10-16): in reviewed videos, of 67 hint runs next to a cut one
        # within DRIVER_GAP_S none was approved, of 92 stretches between two cut ones 3
        # ... but not between two runs CLIP found far from a face (_bp3qFNOUIg: 5:02-12:15 between two, approved)
        pairs = [k for k in range(len(runs) - 1)
                 if (sure[k] or sure[k + 1]) and (near[k] or near[k + 1])
                 and (runs[k + 1][0] - runs[k][1]) / FPS <= DRIVER_GAP_S]
        cut_run = [c or k in pairs or k - 1 in pairs for k, c in enumerate(sure)]
        for k in pairs:
            a, b = runs[k][1], runs[k + 1][0]
            if b > a:
                keep[a:b] = False
                notes.append(f'camera on the driver {a / FPS:.0f}-{b / FPS:.0f}s (between two such stretches)')
        for (a, b), cut_it in zip(runs, cut_run):
            if not cut_it:
                t0, t1 = int(a / FPS), int(b / FPS)
                notes.append(f'faces in {share[a:b].max():.0%} of the frames at {t0 // 60}:{t0 % 60:02d}-'
                             f'{t1 // 60}:{t1 % 60:02d}: camera on the driver? check')
                continue
            keep[a:b] = False
            notes.append(f'camera on the driver {a / FPS:.0f}-{b / FPS:.0f}s')
    problems, side_runs = [], None
    if 'spread' in sig:
        moving, sideways = _sideways(sig, p, relative=True)
        moving_share = _rolling_mean(moving.astype(float), 60 * FPS)
        share = _rolling_mean(sideways.astype(float), 60 * FPS) / np.maximum(moving_share, 1e-6)
        # judged only over minutes with enough driving; a stop says nothing about where the camera points
        # a minute blurs where a side view starts and ends (ZuA0i7CXu6A: cut 14:12-15:26 of a side view 13:50-15:30),
        # so each stretch cut (long enough by itself: winding roads look sideways for a while, 1PpJ31bBDUk) takes
        # in the side views over 10 s that overlap it
        ten_moving = _rolling_mean(moving.astype(float), 10 * FPS)
        ten = (_rolling_mean(sideways.astype(float), 10 * FPS) / np.maximum(ten_moving, 1e-6) > 0.5) \
            & (ten_moving > 0.3)
        for a, b in _runs(~ten):  # a moment looking ahead does not end a side view (ZuA0i7CXu6A at 10:44)
            if 0 < a and b < n and b - a < 3 * FPS:
                ten[a:b] = True
        side_runs = _label_runs(ten)
        problems.append(('camera not facing forward', (share > p['angle_share']) & (moving_share > 0.3)))
        # ... and a shot between hard cuts judged whole (Y4DXEgzZcuQ: 0:01-1:12 to the side in 65% of its moving
        # frames, the minute measure 0.55-0.68, never a minute over angle_share; user, 2026-10-20): on reviewed
        # videos shots of SHOT_MIN_S+ so judged held 56 min the reviewers cut and 2 min they approved
        edges = [0, *np.flatnonzero(cut), n]
        shots = np.zeros(n, bool)
        for a, b in zip(edges, edges[1:]):
            m = moving[a:b]
            if (b - a) / FPS >= SHOT_MIN_S and m.mean() >= 0.3 and sideways[a:b][m].mean() >= p['angle_share']:
                shots[a:b] = True
        problems.append((SIDE_SHOT, shots))
        # a video that switches between a forward and a side camera (5k8awa6rpmA, "Multi Angle"): its side views
        # are 20-60 s, too short for the minute above, so they are judged over 20 s once a video has many of them
        # (15+ an hour, 4+ in all: 2 of 2,335 approved videos, 10 of 434 others)
        short_moving = _rolling_mean(moving.astype(float), 20 * FPS)
        short = (_rolling_mean(sideways.astype(float), 20 * FPS) / np.maximum(short_moving, 1e-6) > 0.6) \
            & (short_moving > 0.3)
        views = [(a, b) for a, b in _runs(short) if (b - a) / FPS >= 25]
        if len(views) >= 4 and len(views) / max(n / FPS / 3600, 0.1) >= 15:
            switching = np.zeros(n, bool)
            for a, b in views:
                switching[a:b] = True
            problems.append(('camera turned to the side (the video switches angles)', switching))
    if 'urban' in sig:
        per_frame = np.repeat(sig['urban'], URBAN_EVERY_S * FPS)[:n]
        per_frame = np.pad(per_frame, (0, n - len(per_frame)), mode='edge')
        day = _rolling_median(sig['sky'], 60 * FPS) >= p['yolo_day_sky']  # YOLO sees little at night anywhere
        problems.append(('rural driving', (_rolling_mean(per_frame, 60 * FPS) < p['urban_objects']) & day))
        if 'street' in sig:  # signals saved before the highway check have no street trace
            street = np.repeat(sig['street'], URBAN_EVERY_S * FPS)[:n]
            street = np.pad(street, (0, n - len(street)), mode='edge')
            # ... at night too when the title names an expressway (TEv8a56vgQg, "Midnight Drive - South China
            # Expressway - Guangzhou 4K", was proposed as Guangzhou all through; user, 2026-10-23): CLIP's
            # town scenes keep the streets of a town in
            night_too = bool(sig.get('highway_title', False))
            problems.append(('highway driving', (_rolling_mean(street, 60 * FPS) < p['street_objects'])
                             & (day | night_too)))
    if 'shift_y' in sig:
        problems.append(('camera shaking', _rolling_median(_jitter(sig), 30 * FPS) > p['shake_jitter']))
    if 'object_y' in sig:
        up, down = camera_tilt(sig, n, p)
        problems += [('camera tilted up', up), ('camera tilted down', down)]
        if 'motion' in sig and sky_camera(sig, n, p):
            problems.append(('camera facing the sky', np.ones(n, bool)))
    if len(town := np.asarray(sig.get('town_scene', np.zeros((0, 2)))).reshape(-1, 2)):
        # where CLIP sees a town's streets (houses, shops), no highway or rural cut (TOWN_SCENES): the middle of three
        # readings in a row, so one odd frame decides nothing
        score = np.array([np.median(town[max(0, i - 1):i + 2, 1]) for i in range(len(town))])
        at = np.clip(np.searchsorted(town[:, 0], np.arange(n) / FPS), 0, len(town) - 1)
        in_town = score[at] >= TOWN_SCORE
        problems = [(label, bad & ~in_town if label in ('highway driving', 'rural driving') else bad)
                    for label, bad in problems]
    walked = np.zeros(n, bool)  # cut as walking or a handheld camera, for WALK_SHOT_SHARE
    for label, bad in problems:
        min_s = p['quiet_min_s'] if label in ('highway driving', 'rural driving') else \
            25 if label.startswith('camera turned to the side') else SHOT_MIN_S if label == SIDE_SHOT else \
            p['problem_min_s']
        for a, b in _runs(bad):
            if (b - a) / FPS < min_s:
                continue
            # a camera tilted up is a hint, not a cut: hills and wide views with much sky read alike (vrXADqIfpLQ:
            # 9 cuts on a Swiss mountain drive, 2:05-4:11 uphill through a town; user, 2026-10-22). Of reviewed such
            # cuts 180 min were approved anyway; the 906 min left cut looked alike in a sample
            if label == 'camera tilted up':
                notes.append(f'camera tilted up? {a / FPS:.0f}-{b / FPS:.0f}s (kept: a hill?): check')
                continue
            if label == 'camera shaking' and a > 0 and b < n:
                # potholes and bumps mid-drive stay (QVdDzY3JaS0, vpaB7ijEuDw: the picture still flows out from
                # the middle, spread/motion 1.3-1.4); a walk with the camera in hand does not (ifgeBqX6HXI: 0.04)
                forward = np.median(sig['spread'][a:b] / (sig['motion'][a:b] + 0.05)) >= p['angle_spread'] \
                    if 'spread' in sig else True
                if forward:
                    notes.append(f'camera shaking {a / FPS:.0f}-{b / FPS:.0f}s (kept: a bumpy road?)')
                    continue
                label = 'walking or a handheld camera'
            if side_runs is not None and label.startswith(('camera not facing', 'camera turned')):  # to its edges
                ids = np.unique(side_runs[a:b][side_runs[a:b] > 0])
                if len(ids):
                    at = np.flatnonzero(np.isin(side_runs, ids))
                    a, b = min(a, at[0]), max(b, at[-1] + 1)
                # in the dark the flow has little to follow but lamps and headlights: a hint, not a cut (night
                # drives on quiet roads taken for a side camera: 8O0zlwHapmM, 8ZhmysYj30c, gqPB9b90p54,
                # j_2KkJuONF4, IHz_IuQb0DE; user, 2026-10-16)
                dark = sig['sky'][a:b] < p['night_sky']
                if 'ground' in sig:
                    dark = dark & (sig['ground'][a:b] < p['night_ground'])
                # ... but not on a bus, whose inside is dark whatever the hour: a camera at its side window
                # (YdIDmVIjOk4, 9Nr4xAUyJKI; user, 2026-10-20: "common for bus videos"). On 22 reviewed bus
                # videos that cut 1.8 min more the reviewer cut, nothing approved
                if dark.mean() >= SIDEWAYS_DARK and not bool(sig.get('on_bus', False)):
                    notes.append(f'{label}? {a / FPS:.0f}-{b / FPS:.0f}s in the dark: check, cut it if so')
                    continue
            if (label.startswith(('camera not facing', 'camera turned')) or label == SIDE_SHOT) and any(
                    min(b / FPS, y) - max(a / FPS, x) >= (b - a) / FPS / 2
                    for x, y in np.asarray(sig.get('side_forward', np.zeros((0, 2)))).reshape(-1, 2)):
                notes.append(f'{label}? {a / FPS:.0f}-{b / FPS:.0f}s: CLIP sees the road ahead, kept (a winding '
                             f'road?): check')
                continue
            keep[a:b] = False
            walked[a:b] |= label == 'walking or a handheld camera'
            notes.append(f'{label} {a / FPS:.0f}-{b / FPS:.0f}s')
    # a shot between hard cuts that is mostly a walk is a walk all through: its stretches between the cut ones too
    edges = np.array([0, *np.flatnonzero(cut), n])
    for a, b in np.stack([edges[:-1], edges[1:]], 1):
        if (b - a) / FPS >= WALK_SHOT_MIN_S and walked[a:b].mean() >= WALK_SHOT_SHARE and keep[a:b].any():
            keep[a:b] = False
            notes.append(f'walking {a / FPS:.0f}-{b / FPS:.0f}s (a shot between cuts, {walked[a:b].mean():.0%} of it '
                         'walking or a handheld camera)')
    for t, x in fast_walkers(sig):  # see walk_cadence
        notes.append(f'people walk at {x:.1f} steps a second at {int(t) // 60}:{int(t) % 60:02d}: sped up? check')
    if float(sig.get('repeat', np.nan)) >= REPEAT_SHARE:  # see repeated_frames (NaN: not read)
        notes.append(f"{float(sig['repeat']):.0%} of the frames repeat the one before while the picture moves: slowed "
                     'down (or filmed at a low frame rate)? check')
    for a, b in np.asarray(sig.get('off_road', np.zeros((0, 2)))).reshape(-1, 2):  # see OFF_SCENES
        keep[int(a * FPS):int(b * FPS)] = False
        notes.append(f'not the drive: people off the road (CLIP) {int(a) // 60}:{int(a) % 60:02d}-'
                     f'{int(b) // 60}:{int(b) % 60:02d}')
    for a, b in np.asarray(sig.get('rear', np.zeros((0, 2)))).reshape(-1, 2):  # see rear_camera
        keep[int(a * FPS):int(b * FPS)] = False
        notes.append(f'rear camera {int(a) // 60}:{int(a) % 60:02d}-{int(b) // 60}:{int(b) % 60:02d}')
    for a, b in [*(drone_shots(sig, r, cut) for r in aerial_runs(sig)), *aerial_shots(sig, cut)]:
        keep[int(a * FPS):int(b * FPS)] = False
        notes.append(f'drone footage {a:.0f}-{b:.0f}s')
    for a, b in insert_shots(sig, cut):
        keep[int(a * FPS):int(np.ceil(b * FPS))] = False
        notes.append(f'a map or aerial view {a:.0f}-{b:.0f}s')  # (INSERT_CUT reads it back)
    for a, b in bob_walks(sig):
        keep[int(a * FPS):int(b * FPS)] = False
        notes.append(f"walking {a:.0f}-{b:.0f}s (the camera bobs at a walker's step rate)")
    for a, b, r in clock_speedups(sig):
        keep[int(a * FPS):int(b * FPS)] = False
        notes.append(f'sped up {a:.0f}-{b:.0f}s: the time stamp in the picture runs {r:.1f}x faster than the video')
    # ... and where the GPS overlay moves faster than a car (user, 2026-10-18: "add the speed and jump checks")
    for a, b, v in gps_speedups(sig):
        keep[int(a * FPS):int(b * FPS)] = False
        notes.append(f'sped up {a:.0f}-{b:.0f}s: the GPS overlay moves at {v:.0f} km/h')
    if str(sig.get('overlay', '')).startswith('failed'):  # see reread_overlay
        notes.append(f"the overlay (GPS, time stamp) could not be read ({str(sig['overlay'])[8:80]}): check the "
                     'places and the cuts by eye')
    for t, d in gps_jumps(sig):
        notes.append(f'the GPS overlay jumps {d:.1f} km at {int(t) // 60}:{int(t) % 60:02d}: footage cut out? check')
    if 'std' in sig:
        for a, b in photo_inserts(sig):
            keep[a:b] = False
            notes.append(f'photos inserted {a / FPS:.0f}-{b / FPS:.0f}s')

    fades = np.asarray(sig.get('fades', np.zeros((0, 4))))
    fades = fades.reshape(len(fades), -1) if fades.size else np.zeros((0, 4))  # 4 or 5 columns: start, end first
    ghosts = [a for a, b, *_ in fades if b - a >= FADE_MIN_S and SKIP_INTRO_S < a < n / FPS - SKIP_OUTRO_S
              and not under_bridge(sig, a, b)]
    if ghosts:  # a hint only: tunnels and slow night traffic look alike (see fade_events)
        notes.append('possible fades between scenes (ghosts: an edited drive?) at '
                     + ', '.join(f'{int(t) // 60}:{int(t) % 60:02d}' for t in ghosts[:5])
                     + (f' and {len(ghosts) - 5} more' if len(ghosts) > 5 else ''))
    # a hint (the reviewer's own check, 2026-10-11): in a city drive the car waits at red lights; when it never
    # stands still for 25 s and hardly at all, the waits were cut out, often with dissolves (ghosts): in the
    # ghost channel UCPv35e3jeQeCL6CWrS3njkw 7 of 13 videos, of 1,406 approved ones 29
    if 'urban' in sig and n / FPS >= 600 and np.median(sig['urban']) >= 3:
        moving_inner = (_rolling_median(sig['motion'], p['smooth_s'] * FPS) > p['moving_flow'])[30 * FPS:-30 * FPS]
        waits = [(b - a) / FPS for a, b in _runs(~moving_inner)]
        if 1 - moving_inner.mean() < 0.05 and max(waits, default=0) < 25:
            notes.append(f'no wait over {max(waits, default=0):.0f}s in this city drive (standing '
                         f'{1 - moving_inner.mean():.0%} of the time): waits at lights cut out (ghosts)? check an '
                         'intersection')
    vanished = [t for t in np.asarray(sig.get('ghost', [])).ravel() if SKIP_INTRO_S < t < n / FPS - SKIP_OUTRO_S]
    if vanished:  # a hint only, see ghost_and_urban
        notes.append('possible ghost (a person or car vanished mid-picture: an edit?) at '
                     + ', '.join(f'{int(t) // 60}:{int(t) % 60:02d}' for t in vanished[:5])
                     + (f' and {len(vanished) - 5} more' if len(vanished) > 5 else ''))
    # a hint: at a stop the picture stands still; changing fast all the same is traffic sped up (ofoaWwzK3_Y from
    # 5:06: similarity 0.83-0.92 against ~1.0), but cross traffic, rain and buses do it too (1.6% of approved
    # videos pass 0.4, 4.4% of rejected ones)
    stopped = _rolling_median(sig['motion'], 6) < 0.6
    if stopped.sum() >= 40 and (churn := float(np.mean(sig['ncc'][stopped] < 0.9))) >= p['stop_churn']:
        at = int(np.argmax(_rolling_mean((stopped & (sig['ncc'] < 0.9)).astype(float), 20 * FPS)) / FPS)  # densest
        notes.append(f'possibly sped up while stopped ({churn:.0%} of the time stopped the picture changes fast, most '
                     f'around {at // 60}:{at % 60:02d}): check, and reject the video if so')
    # a hint: a long drive through a city that hardly ever waits at a light had its waits cut out (user, 2026-10-13:
    # pkek7okGpS0, 78 min of Los Angeles with 2 stops of 20 s or more). Videos of 20+ min reviewed in full: under
    # WAITS_PER_HOUR stops of WAIT_S or more per hour on 64 of 696 approved (9%), 91 of 276 rejected (33%)
    waits = sum((b - a) / FPS >= WAIT_S for a, b in _runs(stopped))
    if n / FPS >= 1200 and waits < WAITS_PER_HOUR * n / FPS / 3600:
        notes.append(f'few waits at lights ({waits} stops of {WAIT_S} s or more in {n / FPS / 60:.0f} min): the waits '
                     'may be cut out of an edited drive, drag through it and check')
    window = p['night_window_s'] * FPS
    dark = sig['sky'] < p['night_sky']
    if 'ground' in sig:  # signals saved before the street brightness have the sky only
        dark = dark & (sig['ground'][:len(dark)] < p['night_ground'])
    night = _rolling_median(dark.astype(float), window) > 0.5
    # brief dark or bright spells (underpasses, a flickering sky near the threshold) must not split a segment
    night = _drop_short_runs(night, window)
    # a switch at an edit cut is footage stitched together (a night drive after a day drive): it stays night; under a
    # bridge or the El the dark comes and goes without one
    edits = np.r_[np.flatnonzero(cut), np.array(skip_times(sig)) * FPS]
    # only a cut where the light jumps: night footage after day changes the sky at the cut; a cut while under a
    # bridge does not (user, 2026-10-14: XDBi8ukETEA 11:56-14:47 night for the cut at 14:20, sky ~80 both sides)

    def jump(e, w=10 * FPS):
        e = min(max(int(e), 1), len(sig['sky']) - 1)
        return abs(np.median(sig['sky'][max(0, e - w):e]) - np.median(sig['sky'][e:e + w]))
    if p.get('stitch_jumps'):  # ... and strong frame jumps, alone or not: vRSvuv5bXV4's night clip ends at 5:00 with
        # a jump 382 times its neighbours, followed by another at 5:02, so skip_times leaves it out (user, 2026-10-16)
        ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
        edits = np.r_[edits, ev[(ev[:, 2] >= SKIP_RATIO) & (ev[:, 1] >= SKIP_SCORE), 0] * FPS]
    edits = [e for e in edits if jump(e) >= STITCH_SKY_JUMP]

    seen = np.asarray(sig.get('night_scene', np.zeros((0, 2)))).reshape(-1, 2)

    def clip_night(a, b):  # CLIP sure the dark a-b (frames) is night
        inside = seen[(seen[:, 0] * FPS >= a) & (seen[:, 0] * FPS < b), 1]
        return p.get('bridge_clip_night') is not None and len(inside) >= 4 \
            and np.median(inside) >= p['bridge_clip_night']

    def bridges():
        for a, b in _runs(night):
            if clip_night(a, b):  # no bridge: an hour of night inside a day drive (GAjYNAIn5hs; user, 2026-10-16)
                continue
            stitched = any(abs(e - x) <= window for e in edits for x in (a, b))
            inside = a > 0 and b < n and (b - a) / FPS <= p['night_inside_day_s']
            # a short dark start or end with daylight on the other side is the El or a bridge too (Marble Hill under
            # the 1 train, Roosevelt Ave under the 7); night falls over many minutes
            edge = (a == 0) != (b == n) and (b - a) / FPS <= p['night_edge_s']
            if (inside or edge) and not stitched:
                night[a:b] = False

    # ... and a short bright spell inside a night drive is lit streets, not day: day does not come and go within
    # minutes (eRaTzkbbC34: Manhattan's brightest blocks at 22:48-28:14, sky 88-102, between night on both sides)
    def lit_streets():
        for a, b in _runs(~night):
            stitched = any(abs(e - x) <= window for e in edits for x in (a, b))
            if a > 0 and b < n and (b - a) / FPS <= p['day_inside_night_s'] and not stitched:
                night[a:b] = True
    # in a mostly dark video the lamps make the bright spells, so lit streets come first: downtown at night
    # alternates between dark and lamp-lit minutes, and the bridges rule turned each dark minute into day
    # (yifqWxs2bIk, Indianapolis at night: 64% of its frames dark, all of it proposed as day; user, 2026-10-15)
    for rule in ((lit_streets, bridges) if p['night_majority'] and dark.mean() > 0.5 else (bridges, lit_streets)):
        rule()
    # ... and dark that CLIP sees as daylight is day, however long (NIGHT_SCENES: under the El, eq-5HRmOiN4)
    if len(seen := np.asarray(sig.get('night_scene', np.zeros((0, 2)))).reshape(-1, 2)):
        for a, b in _runs(night):
            inside = seen[(seen[:, 0] * FPS >= a) & (seen[:, 0] * FPS < b), 1]
            if len(inside) >= 2 and np.median(inside) < NIGHT_SCENE_DAY:
                night[a:b] = False
    # ... and CLIP's label holds against the brightness rules for each piece of footage it is sure of: the pieces
    # lie between the rules' day/night changes and strong frame jumps (an edit cut to other footage), and the
    # middle of a piece's readings (NIGHT_CLIP, every NIGHT_EVERY_S) decides when NIGHT_CLIP_SURE or more sure,
    # as in the test on approved segments (lmALZy7EF-g: 27:47-37:47, dusk with lamps, between two cuts)
    clip = np.asarray(sig.get('night_clip', np.zeros((0, 2)))).reshape(-1, 2)
    if len(clip):
        ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
        jumps = ev[(ev[:, 2] >= SKIP_RATIO) & (ev[:, 1] >= SKIP_SCORE), 0] * FPS
        bounds = sorted({0, n, *np.flatnonzero(np.diff(night.astype(int))) + 1, *jumps.astype(int)})
        spots = np.asarray(sig.get('spots', np.zeros((0, 2)))).reshape(-1, 2)
        orange = lamp_spots(sig)
        pieces = []
        for a, b in zip(bounds, bounds[1:]):
            inside = clip[(clip[:, 0] * FPS >= a) & (clip[:, 0] * FPS < b), 1]
            m = np.median(inside) if len(inside) >= 2 else 0.5
            lit = spots[(spots[:, 0] * FPS >= a) & (spots[:, 0] * FPS < b), 1]
            lamps = len(lit) >= 2 and np.median(lit) >= SPOTS_NIGHT  # unsure CLIP, lit lamps: night
            lit = orange[(orange[:, 0] * FPS >= a) & (orange[:, 0] * FPS < b), 1]
            lamps = lamps or (len(lit) >= 2 and np.median(lit) >= LAMPS_NIGHT)
            pieces.append((a, b, True if m >= 1 - NIGHT_CLIP_SURE else False if m <= NIGHT_CLIP_SURE
                           else True if lamps and len(inside) >= 2 else None))
        # unsure pieces between two sure ones of the same label take it (lmALZy7EF-g 29:50-32:47: dusk CLIP
        # reads 0.2-0.5 between night on both sides)
        known = [k for k, (_, _, x) in enumerate(pieces) if x is not None]
        for k, j in zip(known, known[1:]):  # ... also a run of unsure pieces
            if pieces[k][2] == pieces[j][2]:
                pieces[k + 1:j] = [(a, b, pieces[k][2]) for a, b, _ in pieces[k + 1:j]]
        for a, b, x in pieces:
            if x is not None:
                night[a:b] = x

    segments = []
    for a, b in _runs(keep):
        bounds = [a] + [i for i in range(a + 1, b) if cut[i] or night[i] != night[i - 1]] + [b]
        for s, e in zip(bounds, bounds[1:]):
            if (e - s) / FPS >= p['min_segment_s']:
                segments.append({'start': int(np.ceil(s / FPS)), 'end': int(e // FPS),
                                 'night': int(round(night[s:e].mean()))})
    # dusk with street lights on looks like day to the brightness checks (the camera brightens it): only a hint
    if 'saturation' in sig:
        for seg in segments:
            first = seg['start'] // DUSK_EVERY_S
            span = slice(first, max(seg['end'] // DUSK_EVERY_S, first + 1))
            sat, lamps = sig['saturation'][span], dusk_lamps(sig)[span]
            if not seg['night'] and len(sat) and (np.median(sat) > p['dusk_saturation']
                                                  or np.median(lamps) > p['dusk_lamps']):
                notes.append(f"possibly dusk {seg['start']}-{seg['end']}s: street lights may be on, check night")
    return segments, notes


DUSK_EVERY_S = 10  # one colour frame this often for the dusk hint


def lamp_spots(sig):
    """[(second, lit orange lamps)] of light_spots_track. Saved as 'lamps' from 2026-10-16 16:04 to 23:00, over
    dusk_colours' measure of that name (88 videos): those have 'spots' and a 'lamps' of two columns."""
    if 'lamp_spots' in sig:
        return np.asarray(sig['lamp_spots']).reshape(-1, 2)
    old = np.asarray(sig.get('lamps', np.zeros(0)))
    return old if 'spots' in sig and old.ndim == 2 and old.shape[1] == 2 else np.zeros((0, 2))


def dusk_lamps(sig):
    """dusk_colours' % of lit orange lamp pixels per DUSK_EVERY_S, or zeros where lamp_spots overwrote it."""
    old = np.asarray(sig.get('lamps', np.zeros(0)))
    return old if old.ndim == 1 else np.zeros(len(sig['saturation']))


def dusk_colours(path):
    """(saturation, % of lit orange lamp pixels) of a colour frame every DUSK_EVERY_S seconds."""
    # ffmpeg reads the frames in one pass: OpenCV seeking in an AV1 download can hang (MilesofAmbience, 2026-10-08)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-an', '-vf', f'fps=1/{DUSK_EVERY_S},scale={W}:{H}',
                          '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], capture_output=True, timeout=1800).stdout
    sat, lamps = [], []
    for img in np.frombuffer(raw, np.uint8)[:len(raw) // (W * H * 3) * W * H * 3].reshape(-1, H, W, 3):
        sat.append(float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean()))
        b, g, r = (img[..., k].astype(int) for k in range(3))
        lamps.append(float(((r > 200) & (g > 120) & (b < 110)).mean() * 100))
    return np.array(sat), np.array(lamps)


def channel_vehicle_type(channel_id, df=None):
    """Most common vehicle type among the channel's videos already in the mapping, or None."""
    if not channel_id:
        return None, 0
    df = add_video.load_csv(add_video.FILE_PATH) if df is None else df
    counts = Counter()
    for _, row in df.iterrows():
        channels = add_video._parse_flat_list_cell(row.get('channel', ''))
        types = add_video._parse_flat_list_cell(row.get('vehicle_type', ''))
        for ch, vt in zip(channels, types):
            if add_video._normalize_optional_text(ch) == channel_id:
                try:
                    counts[int(vt)] += 1
                except (TypeError, ValueError):
                    continue
    if not counts:
        return None, 0
    vt, k = counts.most_common(1)[0]
    return vt, k / sum(counts.values())


URBAN_EVERY_S = 5  # one YOLO frame this often
HERE = os.path.dirname(os.path.abspath(__file__))
YOLO_PYTHON = os.path.join(HERE, '.venv', 'bin', 'python')
URBAN_COUNT = """
def urban_line(model, img, device):
    boxes = model(img, imgsz=448, conf=0.25, device=device, verbose=False)[0].boxes
    cls = boxes.cls.tolist()
    # where road users sit in the picture (per mille of its height, -1 for none): a camera tilted up sees them
    # only at the bottom edge (KgEL7td3JK0 from 16:42: 950 against 620-660 looking ahead)
    road = [(y1 + y2) / 2 for c, (_, y1, _, y2) in zip(cls, boxes.xyxy.tolist()) if c in (0, 1, 2, 3, 5, 7)]
    height = int(1000 * sorted(road)[len(road) // 2] / img.shape[0]) if road else -1
    # a big person close by and a vehicle ahead in the middle (walk_view)
    H, W = img.shape[:2]
    xyxy = boxes.xyxy.tolist()
    person = int(any(c == 0 and (y2 - y1) / H > 0.35 for c, (_, y1, _, y2) in zip(cls, xyxy)))
    ahead = int(any(c in (2, 3, 5, 7) and 0.38 <= (x1 + x2) / 2 / W <= 0.62 and y2 / H > 0.55
                    for c, (x1, _, x2, y2) in zip(cls, xyxy)))
    return (f'{sum(c in (0, 1, 2, 3, 5, 9, 10, 11) for c in cls)} {sum(c in (0, 1, 9, 10, 11) for c in cls)} {height} '
            f'{person} {ahead}')
"""
URBAN_CODE = """
import sys, cv2, torch
from ultralytics import YOLO
""" + URBAN_COUNT + """
model, cap = YOLO('yolo11x.pt'), cv2.VideoCapture(sys.argv[1])
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'  # (mps: the
# Mac's GPU, 3x faster, far less battery)
step = max(1, round(cap.get(cv2.CAP_PROP_FPS) * float(sys.argv[2])))
for f in range(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), step):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    if not ok:
        break
    print(urban_line(model, img, device), flush=True)
"""


def urban_objects(path):
    """[(all, street)] objects YOLO finds in a frame every URBAN_EVERY_S seconds: all are people, bikes, cars, buses,
    traffic lights, hydrants and stop signs (few for minutes: rural driving), street those without the cars and
    buses (few while cars pass: highway driving). YOLO runs in the project's .venv (torch); None without it."""
    if not os.path.exists(YOLO_PYTHON):
        return None
    r = gpu_run('YOLO', [YOLO_PYTHON, '-c', URBAN_CODE, path, str(URBAN_EVERY_S)], cwd=HERE)
    counts = [[int(x) for x in line.split()] for line in r.stdout.splitlines() if line.strip()]
    if r.returncode or not counts:
        print(f'  YOLO failed, no rural or highway check: {r.stderr.strip()[-300:]}', flush=True)
        return None
    return np.array(counts, float)


CROSS_MIN_STOP_S = 15     # waits at least this long are checked for sped-up cross traffic
CROSS_MAX_S = 30          # at most this much of each wait
CROSS_BUDGET_S = {'gpu': 90, 'cpu': 15}  # seconds of waits tracked per video (yolo11x at 15 frames a second of video)
CROSS_CODE = """
import sys, cv2, numpy as np, torch
from ultralytics import YOLO
model, cap = YOLO('yolo11x.pt'), cv2.VideoCapture(sys.argv[1])
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
budget = float(sys.argv[2 if device != 'cpu' else 3])
fps = cap.get(cv2.CAP_PROP_FPS) or 30
step = max(1, round(fps / 15))  # 15 frames a second: at 10 ByteTrack loses cars crossing at 150 km/h
for w in sys.argv[4].split(','):
    a, b = (float(x) for x in w.split('-'))
    b = min(b, a + budget)
    budget -= b - a
    if b <= a:
        break
    if model.predictor is not None and getattr(model.predictor, 'trackers', None):
        model.predictor.trackers[0].reset()  # a new wait: no track carries over
    tracks, f = {}, round(a * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    while f < b * fps:
        ok, img = cap.read()
        if not ok:
            break
        if f % step == 0:
            r = model.track(img, persist=True, imgsz=640, conf=0.3, classes=[0, 2], device=device, verbose=False,
                            tracker='bytetrack.yaml')[0]
            if r.boxes.id is not None:
                for (x1, y1, x2, y2), c, i in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.id.tolist()):
                    tracks.setdefault(int(i), []).append((f / fps, (x1 + x2) / 2, x2 - x1, y2 - y1, int(c)))
        f += 1
    for tr in tracks.values():
        tr = np.array(tr)
        if tr[-1, 0] - tr[0, 0] < 0.7:
            continue
        # across the picture in its own sizes a second: a car's length (4.5 m) side on, a person's height (1.7 m)
        size = np.median(tr[:, 2] if tr[0, 4] == 2 else tr[:, 3])
        per_s = abs(np.polyfit(tr[:, 0], tr[:, 1], 1)[0]) / size
        if per_s >= 0.2:
            print(round(tr[0, 0], 1), round(per_s * (4.5 if tr[0, 4] == 2 else 1.7) * 3.6), int(tr[0, 4]), flush=True)
"""


def cross_traffic(path, sig, p=PARAMS):
    """[(time s, km/h, YOLO class)] of the cars and people that move across the picture while the car waits (the
    longest waits first, CROSS_BUDGET_S in all). A waiting camera stands still, so their speed in their own sizes
    a second needs no calibration: 6-54 km/h for cars and 4-7 km/h for people at normal waits, 107-178 km/h for
    cars in YJH7sq2bCNc's wait at 6:12, sped up. Empty without the .venv or a wait."""
    moving = _rolling_median(sig['motion'], p['smooth_s'] * FPS) > p['moving_flow']
    waits = sorted([(a / FPS, min(b / FPS, a / FPS + CROSS_MAX_S)) for a, b in _runs(~moving)
                    if (b - a) / FPS >= CROSS_MIN_STOP_S], key=lambda w: w[0] - w[1])
    if not waits or not os.path.exists(YOLO_PYTHON):
        return np.zeros((0, 3))
    spans = ','.join(f'{a:.1f}-{b:.1f}' for a, b in waits)
    r = gpu_run('YOLO tracking', [YOLO_PYTHON, '-c', CROSS_CODE, path, str(CROSS_BUDGET_S['gpu']),
                                  str(CROSS_BUDGET_S['cpu']), spans], cwd=HERE)
    if r.returncode:
        print(f'  YOLO tracking failed, no cross traffic check: {r.stderr.strip()[-300:]}', flush=True)
    rows = [[float(x) for x in line.split()] for line in r.stdout.splitlines() if line.strip()]
    return np.array(rows, float).reshape(-1, 3)


# people's steps a second, by YOLO pose: walkers step 1.4-2.2 times a second whatever the camera does, so a
# sped-up picture shows them stepping 3-8 times (user, 2026-10-21: "abnormally fast moving limb of pedestrians";
# 2dotsMmvaqg's sped-up opening 7.9, bQj0CgOB-2c 4.2-4.3; of 59 windows of approved drives one walker read 4.5,
# none other over 2.2). Few walkers are in view long enough, so it is a note: CADENCE_FAST or more for two walkers
# of a window, or CADENCE_SURE for one. Read in the first CADENCE_OPEN_S and the CADENCE_STOPS longest stops (up to
# CADENCE_WINDOW_S each) of the 720p video, on a CUDA GPU only
CADENCE_FAST, CADENCE_SURE = 3.0, 5.0
# a video slowed down shows each frame twice or more: chriskrzentzpresents' WPBRYePf-rE and UVHK08MX7BA every other
# frame, 0CLvSHvoeaE three of four (user, 2026-11-25: "such videos are slowed down"; rejected), its 2019 and 2023
# drives none (approved). A source of a low frame rate shown at 30 frames a second looks the same: a hint to check
REPEAT_AT, REPEAT_PIECE_S, REPEAT_SHARE = (0.25, 0.5, 0.75), 20, 0.3


def repeated_frames(path, duration):
    """The share of frames that repeat the one before (under 0.15 of a typical change) in the seconds the picture
    moves, from REPEAT_PIECE_S pieces of the copy at REPEAT_AT of its length; NaN when none is read."""
    shares = []
    for frac in REPEAT_AT:
        try:
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{(duration or 0) * frac:.0f}', '-t',
                                  str(REPEAT_PIECE_S), '-i', path, '-vf', 'scale=96:54,format=gray', '-f', 'rawvideo',
                                  '-'], capture_output=True, timeout=300, check=False).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        frames = np.frombuffer(raw, np.uint8)
        frames = frames[:len(frames) // (96 * 54) * 96 * 54].reshape(-1, 54, 96).astype(float)
        if len(frames) < 61:
            continue
        d = np.abs(np.diff(frames, axis=0)).mean(axis=(1, 2))
        typical = float(np.median(d[d >= np.percentile(d, 50)]))
        if typical <= 0:
            continue
        # seconds (30 frames) the picture moves in: a stop's still frames repeat whatever the speed
        shares += [float(np.mean(w < 0.15 * typical)) for i in range(0, len(d) - 29, 30)
                   if np.percentile(w := d[i:i + 30], 90) > 0.5 * typical]
    return float(np.mean(shares)) if shares else np.nan


CADENCE_OPEN_S, CADENCE_STOPS, CADENCE_WINDOW_S = 60, 3, 20
CLIP_TIMEOUT_S = 600  # a clip of a minute downloads in seconds: one still going after 10 min has stalled (_yt_dlp)
POSE_CODE = """
import sys, cv2, numpy as np, torch
from ultralytics import YOLO
if not torch.cuda.is_available():
    sys.exit(0)
model = YOLO('yolo11x-pose.pt')
for arg in sys.argv[1:]:  # a piece of the video and the second it starts at
    path, t0 = arg.rsplit('@', 1)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    tracks, k = {}, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        r = model.track(img, persist=True, conf=0.3, classes=[0], device='cuda', verbose=False,
                        tracker='bytetrack.yaml')[0]
        if r.boxes.id is not None and r.keypoints is not None:
            kp, kc = r.keypoints.xy.cpu().numpy(), r.keypoints.conf.cpu().numpy()
            for i, box, p, c in zip(r.boxes.id.tolist(), r.boxes.xyxy.tolist(), kp, kc):
                h = box[3] - box[1]
                if c[15] > 0.3 and c[16] > 0.3 and h >= 40:  # both ankles
                    tracks.setdefault(int(i), []).append((k / fps, (p[15][0] - p[16][0]) / h,
                                                          (p[15][1] - p[16][1]) / h))
        k += 1
    if getattr(model, 'predictor', None) and model.predictor.trackers:
        model.predictor.trackers[0].reset()
    for tr in tracks.values():
        tr = np.array(tr)
        if len(tr) < 15 or tr[-1, 0] - tr[0, 0] < 1.0 or len(tr) < 0.7 * (tr[-1, 0] - tr[0, 0]) * fps:
            continue
        sig = tr[:, 1] if tr[:, 1].std() >= tr[:, 2].std() else tr[:, 2]  # the ankles' gap, across or along
        grid = np.arange(tr[0, 0], tr[-1, 0], 1 / fps)
        x = np.interp(grid, tr[:, 0], sig)
        x = x - np.polyval(np.polyfit(grid, x, 1), grid)
        if x.std() < 0.05:
            continue  # standing, or legs too small to tell
        n = 8 * len(x)
        spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
        freq = np.fft.rfftfreq(n, 1 / fps)
        band = (freq >= 0.4) & (freq <= 6)
        print(round(float(t0) + float(tr[0, 0]), 1), round(2 * float(freq[band][np.argmax(spec[band])]), 2))
"""


def walk_cadence(video_id, sig, p=PARAMS):
    """[(second, steps a second)] of the walkers YOLO pose follows in the opening and the longest stops (POSE_CODE),
    [] without a CUDA GPU or the video."""
    if not os.path.exists(YOLO_PYTHON) or subprocess.run(
            [YOLO_PYTHON, '-c', 'import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)'],
            capture_output=True).returncode:
        return []
    moving = _rolling_median(sig['motion'], p['smooth_s'] * FPS) > p['moving_flow']
    stops = sorted(((b - a, a / FPS) for a, b in _runs(~moving) if (b - a) / FPS >= 8 and a / FPS > CADENCE_OPEN_S),
                   reverse=True)[:CADENCE_STOPS]
    windows = [(0, CADENCE_OPEN_S)] + [(t, t + min(n / FPS, CADENCE_WINDOW_S)) for n, t in stops]
    w = tempfile.mkdtemp(prefix='crowd_pose_')
    try:
        pieces = []
        for k, (a, b) in enumerate(windows):
            cut = []
            if src := hd_file(video_id, b + HD_MARGIN_S):  # the window from the analysis' 720p copy (see HD)
                cut = ['-ss', f'{a:.1f}', '-to', f'{b:.1f}']
            else:
                try:
                    _yt_dlp('-q', '-f', 'bv*[height<=720][ext=mp4]/bv*[height<=720]', '--download-sections',
                            f'*{a:.0f}-{b:.0f}', '-o', os.path.join(w, f'p{k}.%(ext)s'), _url(video_id),
                            timeout=CLIP_TIMEOUT_S)
                except BotCheck:
                    raise
                except RuntimeError:
                    continue
                src = next((os.path.join(w, n) for n in os.listdir(w) if n.startswith(f'p{k}.')), None)
            h264 = os.path.join(w, f'h{k}.mp4')  # OpenCV cannot decode AV1
            if src and subprocess.run(['ffmpeg', '-v', 'error', '-y', *cut, '-i', src, '-an', '-c:v', 'libx264',
                                       '-preset', 'ultrafast', '-crf', '20', h264], capture_output=True,
                                      timeout=900).returncode == 0:
                pieces.append(f'{h264}@{a:.1f}')
        if not pieces:
            return []
        r = gpu_run('YOLO pose', [YOLO_PYTHON, '-c', POSE_CODE, *pieces], cwd=HERE, timeout=3600)
        return [[float(x) for x in line.split()] for line in r.stdout.splitlines() if len(line.split()) == 2]
    except BotCheck:
        raise
    except (OSError, subprocess.TimeoutExpired, ValueError) as e:
        print(f'  walking pace not read: {e}', flush=True)
        return []
    finally:
        shutil.rmtree(w, ignore_errors=True)


def fast_walkers(sig):
    """[(second, steps a second)] of the windows whose walkers step too fast for a picture at normal speed: two at
    CADENCE_FAST or more within half a minute, or one at CADENCE_SURE or more (see walk_cadence)."""
    c = sorted(map(tuple, np.asarray(sig.get('cadence', np.zeros((0, 2)))).reshape(-1, 2).tolist()))
    out = []
    for t, x in c:
        near = [y for u, y in c if abs(u - t) <= 30 and y >= CADENCE_FAST]
        if (x >= CADENCE_SURE or x >= CADENCE_FAST and len(near) >= 2) and not (out and t - out[-1][0] <= 30):
            out.append((t, max(near + [x])))
    return out


# the ghosts' tracking and the counts every URBAN_EVERY_S (urban_objects' own settings, a model of their own) in
# one pass over the decoded frames, lines "G second" and "U counts" (user, 2026-10-18: "run multiple tools over
# those frames in a pipeline fashion"); after the ghosts' first 45 min, on to the counts' frames by seeking
GHOST_CODE = """
import sys, time, cv2, numpy as np, torch
from ultralytics import YOLO
if not torch.cuda.is_available():  # 15 frames a second of a whole video: only a CUDA GPU does it in minutes
    sys.exit(0)
""" + URBAN_COUNT + """
model, cap, counter = YOLO('yolo11x.pt'), cv2.VideoCapture(sys.argv[1]), YOLO('yolo11x.pt')
fps = cap.get(cv2.CAP_PROP_FPS) or 30
W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
step = max(1, round(fps / 15))  # at 5 a second ByteTrack loses people between frames: misses and false alarms
ustep, frames = max(1, round(fps * float(sys.argv[2]))), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
tracks, f, end, shown = {}, 0, 0, time.time()
while True:
    if f >= fps * 2700:  # the first 45 min: a whole 3-hour road trip would print nothing for half an hour
        f = -(-f // ustep) * ustep
        if f >= frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, img = cap.read()
    if not ok:
        break
    if time.time() - shown > 600:  # the batch is going: run_channels.py stops one silent for 45 min
        print('P', f, frames, flush=True)
        shown = time.time()
    if f % ustep == 0 and f < frames:
        print('U', urban_line(counter, img, 'cuda'), flush=True)
    if f < fps * 2700 and f % step == 0:
        # in half precision: a third faster, the same vanishes (205 of 206 on 5 videos; user, 2026-10-18: optimise)
        r = model.track(img, persist=True, imgsz=640, conf=0.3, classes=[0, 1, 2, 3, 5, 7], device='cuda',
                        half=True, verbose=False, tracker='bytetrack.yaml')[0]
        if r.boxes.id is not None:
            for (x1, y1, x2, y2), i, c in zip(r.boxes.xyxy.tolist(), r.boxes.id.tolist(), r.boxes.conf.tolist()):
                tracks.setdefault(int(i), []).append((f / fps, x1 / W, y1 / H, x2 / W, y2 / H, c))
        end = f / fps
    f += 1
starts = [(tr[0][0], (tr[0][1] + tr[0][3]) / 2, (tr[0][2] + tr[0][4]) / 2, i) for i, tr in tracks.items()]
by_time = sorted((b[0], b, i) for i, tr in tracks.items() for b in tr)
times = [x[0] for x in by_time]
for i, tr in tracks.items():
    t, x1, y1, x2, y2, _ = b = tr[-1]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    if (tr[-1][0] - tr[0][0] < 0.5 or np.median([x[5] for x in tr]) < 0.5  # a sure detection for a while
            or y2 - y1 < 0.08 or x1 <= 0.05 or x2 >= 0.95 or y2 >= 0.97 or t > end - 0.5):  # big, well inside
        continue
    lo, hi = np.searchsorted(times, t), np.searchsorted(times, t + 0.4, 'right')
    if any(j != i and o[1] <= cx <= o[3] and o[2] <= cy <= o[4] for _, o, j in by_time[lo:hi]):
        continue  # something passed in front: hidden, not gone
    if any(j != i and t < s <= t + 1 and abs(sx - cx) < 0.1 and abs(sy - cy) < 0.1 for s, sx, sy, j in starts):
        continue  # picked up again nearby under a new id
    print('G', round(t, 1), flush=True)
"""


def ghost_and_urban(path, stop=None, why=None, retry=True):
    """(ghost times, urban_objects' counts) of one pass over the video. Ghosts: times (s) a road user vanished
    mid-picture: a sure detection, big and well inside the frame, nothing passing in front of it and not found
    again nearby. A dissolve between two scenes fades people out where they stand (Q8iFS6Szcfc at 8:08: a woman on
    a crossing); one false alarm in 6 minutes of approved drives and far ones missed (5ki0IEvsSQI), so a hint only
    (user, 2026-10-11). On a CUDA GPU only (wsl5090, lin5080): elsewhere no ghosts, and urban_objects counts.
    stop: an Event that ends the pass (nothing found); why: a list given the error of a failed pass. Out of GPU
    memory it is tried once more (gpu_wait), unless it runs beside the others (stop given: analyse_video then
    runs it again after them)."""
    if not os.path.exists(YOLO_PYTHON):
        return np.zeros(0), None
    # its progress shown as it goes: two workers sharing wsl5090's GPU took over 45 min for a 40-min video, and
    # run_channels.py stopped the silent batch on the same video again and again (24 times on 2026-10-21)
    lines = []
    with tempfile.TemporaryFile('w+') as err:
        proc = subprocess.Popen([YOLO_PYTHON, '-c', GHOST_CODE, path, str(URBAN_EVERY_S)], stdout=subprocess.PIPE,
                                stderr=err, text=True, cwd=HERE)
        for line in proc.stdout:
            if stop is not None and stop.is_set():
                proc.kill()
                proc.wait()
                return np.zeros(0), None
            if line.startswith('P '):
                print(f'  YOLO pass: frame {line.split()[1]} of {line.split()[2]}', flush=True)
            else:
                lines.append(line.split())
        failed = proc.wait()
        err.seek(0)
        text = err.read().strip()[-300:] if failed else ''
    if failed and retry and stop is None and GPU_OOM.search(text) and gpu_wait('YOLO tracking'):
        return ghost_and_urban(path, why=why, retry=False)
    if failed:
        if why is not None:
            why.append(text)
        print(f'  YOLO tracking failed, no ghost check: {text}', flush=True)
    counts = [[int(v) for v in x[1:]] for x in lines if x[:1] == ['U']]
    return (np.array([float(x[1]) for x in lines if x[:1] == ['G']], float),
            np.array(counts, float) if counts and not failed else urban_objects(path))


def skip_events(path):
    """(time s, scene score, ratio to the local median) of each frame that changes far more from the frame before
    than the frames around it do: an edit cut. At the full frame rate consecutive frames of a drive are nearly
    alike, so even a cut that only skips a wait at the same intersection stands out (cars jump, the light turns
    green between two frames), which half-second analysis frames cannot show. Candidates only: ratio >= 8."""
    cmd = ['ffmpeg', '-v', 'error', '-i', path, '-an', '-vf',
           "scale=160:-2,select='gte(scene,0)',metadata=print:file=-", '-f', 'null', '-']
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    t = np.array([float(x) for x in re.findall(r'pts_time:([\d.]+)', out)])
    score = np.array([float(x) for x in re.findall(r'lavfi\.scene_score=([\d.]+)', out)])
    n = min(len(t), len(score))
    if n < 3:
        return np.zeros((0, 3))
    t, score = t[:n], score[:n]
    # median over a second either side, from a sorted sliding window
    k = 15
    padded = np.pad(score, k, mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * k + 1)
    ratio = score / np.maximum(np.median(windows, axis=1), 0.002)
    keep = (ratio >= 8) & (score >= 0.02)
    return np.column_stack([t[keep], score[keep], ratio[keep]])


def fade_events(path, k=3, ratio=0.42, change=0.5):
    """[(start s, end s, lowest blend ratio, largest change)] of stretches where the picture may fade from one scene
    into another ("ghosts": both scenes show at once). Frames at 10 a second, brightness and contrast evened out
    (tunnels, headlights); a frame in a fade is close to the average of the frames k before and after it, which
    differ by at least change. A cut detector misses fades: no two frames differ much. Only a hint: slow, smooth
    stretches look alike (brittrips: 1-6 in 5-7 min; normal drives 0-3 in 11-23 min; a tunnel drive: 28 in 10)."""
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-an', '-vf', 'fps=10,scale=96:54,format=gray',
                          '-f', 'rawvideo', '-'], capture_output=True).stdout
    g = np.frombuffer(raw, np.uint8).reshape(-1, 54, 96).astype(np.float32)
    if len(g) <= 2 * k:
        return np.zeros((0, 4))
    g = (g - g.mean(axis=(1, 2), keepdims=True)) / (g.std(axis=(1, 2), keepdims=True) + 1)
    out = []
    # and frames 0.2 s apart too: a half-second dissolve averages out over 0.3 s (user, 2026-10-14: lKtZ5xqatFo at
    # 6:40, 0.44 against 0.35); on 40 approved videos (15.9 h) that adds 13 fades to the 98 found, 0.8 an hour
    for kk in sorted({k, 2}):
        before, mid, after = g[:-2 * kk], g[kk:-kk], g[2 * kk:]
        d = np.abs(before - after).mean(axis=(1, 2))
        r = np.abs(mid - (before + after) / 2).mean(axis=(1, 2)) / np.maximum(d, 1e-3)
        out += [((a + kk) / 10, (b + kk) / 10, r[a:b].min(), d[a:b].max())
                for a, b in _runs((r < ratio) & (d > change)) if b - a >= FADE_MIN_S * 10]
    merged = []  # one fade found at both spacings is one fade
    for x in sorted(out):
        if merged and x[0] <= merged[-1][1] + 0.5:
            m = merged[-1]
            merged[-1] = (m[0], max(m[1], x[1]), min(m[2], x[2]), max(m[3], x[3]))
        else:
            merged.append(x)
    return np.array(merged, float).reshape(-1, 4)


# an edit cut that skips footage: a frame changing SKIP_RATIO times more than the frames around it and by at
# least SKIP_SCORE, alone (livestream stutter and intro montages jump many times in a row), and not in the first
# SKIP_INTRO_S (title cards) or last SKIP_OUTRO_S (end screens). Checked on whole approved videos: these keep
# the waits cut out at red lights and the cuts to other streets, and none of the stutter or fades.
SKIP_RATIO, SKIP_SCORE, SKIP_ALONE_S, SKIP_INTRO_S, SKIP_OUTRO_S = 25, 0.06, 10, 30, 10
SKIP_STREAK = 10       # this many analysed videos of a channel in a row with skips: the channel edits its drives
FADE_MIN_S = 0.4       # a fade between scenes lasts at least this; shorter dips are flicker


# a jump that brightness and contrast evened out take away is the camera adjusting to the light, not a cut (user,
# 2026-10-13: XEtj22qw_sU out of an underpass at 35:22, BXizY_nii94 at 4:53 at night): the frame change at the
# jump against the median of the 2 s around it, each frame normalised, was 3.7-4.1 there and 1.2-3.3 on 4 of 17
# random cuts of approved videos (3 under bridges, the dashcam clock running on), 11.8-68 on the other 13 (8U8iqg_C27M
# 16:53: the cars at the light vanish) and 19-80 on R3hofhG0UYI's
SKIP_NORM_RATIO = 8
SKIP_STOP_S, SKIP_STOP_MOTION, SKIP_SAME_NCC = 2, 0.2, 0.9  # a car pulling away is no cut (pulls_away)
# sky change across an edit cut that makes it a splice of night and day: on the approved segments 5 gives +363 s
# right and none worse (XDBi8ukETEA, -TY9uuHDcP8, 7oAdCb9eINM); 30 lost 9eI2niyrIwo, -2,718 s
STITCH_SKY_JUMP = 5
HIGHWAY_GAP_S = 600  # a piece up to this long between rural/highway stretches of a highway title's video: no town
# ... also a title naming a road by its number, "A4", "A35", "E531" (bB9u_pZb2bw, "Strasbourg - A4 onto A35 City
# Centre": 9:44-10:41 between highway stretches; user, 2026-11-26: just highway driving): of 18 such reviewed pieces
# all were rejected
ROAD_NUMBER = re.compile(r'(?<![\w-])[AE]-?\d{1,3}(?![\w-])')
DRIVER_GAP_S = 600  # footage between two camera-on-the-driver stretches up to this long is the driver too
DRIVER_CUT_SHARE = 0.2  # face frames in a minute from which a camera on the driver is cut, not only noted
WAIT_S, WAITS_PER_HOUR = 20, 3  # few waits at lights: see propose


def skip_norm(path, sig):
    """[(time s, normalised change ratio)] of the strong skip candidates (see SKIP_NORM_RATIO)."""
    out = []
    for t, score, ratio in np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3):
        if ratio < SKIP_RATIO or score < SKIP_SCORE:
            continue
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{max(0, t - 1):.3f}', '-i', path, '-t', '2', '-an',
                              '-vf', 'scale=160:90,format=gray', '-f', 'rawvideo', '-'],
                             capture_output=True, timeout=120).stdout
        g = np.frombuffer(raw, np.uint8)[:len(raw) // 14400 * 14400].reshape(-1, 90, 160).astype(np.float32)
        if len(g) < 5:
            continue
        g = (g - g.mean(axis=(1, 2), keepdims=True)) / (g.std(axis=(1, 2), keepdims=True) + 1)
        d = np.abs(np.diff(g, axis=0)).mean(axis=(1, 2))
        out.append((float(t), float(d.max() / max(np.median(d), 1e-3))))
    return out


def photo_inserts(sig, max_s=15, share=0.5):
    """[(start, end)] analysis frames of photos shown between pieces of the drive (user, 2026-10-13:
    fxdZiHoT8ns's statue at 47:47, WQyCLXKVF4U's shop at 12:18): between two hard jumps at most max_s apart,
    mostly frozen frames, of two or more different stills, unlike the street before. A wait with cars passing in
    front (_e8uM-XAhH4) or between edit cuts (6iepzXRnnI4) shows one picture, that street. In approved footage
    40 s in 5 segments (WQyCLXKVF4U's real photos among them), in rejected 66 s in 12."""
    ncc, motion, sky, std = (np.asarray(sig[k]) for k in ('ncc', 'motion', 'sky', 'std'))
    frozen = (ncc >= 0.999) & (motion <= 0.02)
    jumps = np.flatnonzero(ncc < 0.6)
    out = []
    for i, a in enumerate(jumps):
        for b in jumps[i + 1:]:
            if (b - a) / FPS > max_s:
                break
            if b - a < 4 or frozen[a + 1:b].mean() < share:
                continue
            inside, before = np.flatnonzero(frozen[a + 1:b]) + a + 1, slice(max(0, a - 4), a)
            looks = [(np.median(sky[a + 1 + x:a + 1 + y]), np.median(std[a + 1 + x:a + 1 + y]))
                     for x, y in _runs(frozen[a + 1:b])]
            pictures = 1 + sum(abs(p[0] - q[0]) > 8 or abs(p[1] - q[1]) > 5 for p, q in zip(looks, looks[1:]))
            if pictures >= 2 and (abs(np.median(sky[inside]) - np.median(sky[before])) > 15
                                  or abs(np.median(std[inside]) - np.median(std[before])) > 5):
                out.append((int(a), int(b) + 1))
    merged = []
    for a, b in sorted(out):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


def pulls_away(sig, t):
    """Whether a skip candidate at t is the car pulling away from a standstill: still before it (motion under
    SKIP_STOP_MOTION over SKIP_STOP_S) and the same scene across it (frame correlation SKIP_SAME_NCC or more).
    Against stillness the first moving frames jump like a cut (QnPFc7WrsQk 1:45; user, 2026-10-15). Of 439 cuts in
    reviewed stretches, 55 are such: 54 inside an approved segment (false), 1 where the reviewer cut."""
    i = int(t * FPS)
    if i < 1 or i + 2 > min(len(sig['motion']), len(sig['ncc'])):
        return False
    return (np.median(sig['motion'][max(0, i - SKIP_STOP_S * FPS):i]) < SKIP_STOP_MOTION
            and np.min(sig['ncc'][i - 1:i + 2]) >= SKIP_SAME_NCC)


def under_bridge(sig, a, b):
    """Whether the light around a-b (s) is a pass under a bridge: the sky nearly black within it (under BRIDGE_DARK of
    the 10 s before) and back within BRIDGE_BACK_S (BRIDGE_LIGHT of it or more; the camera's exposure often
    overshoots). A fade between scenes does not drop to black and come back in seconds (trvKU3hzes8 4:27, 9:34,
    10:57, 14:04; CokQn5byUS8 4:05-4:06: sky 167, 3, 234; user, 2026-10-16)."""
    sky = sig['sky']
    i, j = int(a * FPS), int(b * FPS)
    before = sky[max(0, i - 10 * FPS):max(0, i - FPS)]
    if not len(before) or j + BRIDGE_BACK_S * FPS > len(sky):
        return False
    ref = np.median(before)
    low = sky[max(0, i - FPS):j + FPS].min()
    back = np.median(sky[j + FPS:j + BRIDGE_BACK_S * FPS]) if BRIDGE_BACK_S > 1 else sky[j + FPS]
    return bool(low < BRIDGE_DARK * ref and back >= BRIDGE_LIGHT * ref)


BRIDGE_DARK, BRIDGE_LIGHT, BRIDGE_BACK_S = 0.3, 0.8, 5


def overpass_like(sky, i):
    """Whether the light at a picture cut (frame i) looks like a long overpass: dimming already in the 3 s before
    (under 0.8 of the 7 s before that) and back to 0.85 of it within 10 s, holding for 3 s (ch47LHcVB8U 14:40: sky
    155, 119 just before, about 100 for 9 s, 145; user, 2026-10-16). A hint, not a reason to drop the cut: of the
    326 picture cuts shown in reviewed stretches, 9 false and 12 real ones are such."""
    ref = np.median(sky[max(0, i - 10 * FPS):max(1, i - 3 * FPS)])
    if not ref or sky[max(0, i - 3 * FPS):max(1, i - 1)].min() >= 0.8 * ref:
        return False
    return any(sky[k] >= 0.85 * ref and np.median(sky[k:k + 3 * FPS]) >= 0.85 * ref
               for k in range(i + 2 * FPS, min(len(sky) - 3 * FPS, i + 10 * FPS + 1)))


def skip_times(sig):
    """Seconds at which the video skips footage (edit cuts), from the skip candidates that are strong and alone."""
    ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
    light = [t for t, r in np.asarray(sig.get('skip_norm', np.zeros((0, 2)))).reshape(-1, 2) if r < SKIP_NORM_RATIO]
    out = []
    for t, score, ratio in ev:
        if ratio < SKIP_RATIO or score < SKIP_SCORE or any(abs(t - x) < 0.01 for x in light) or pulls_away(sig, t):
            continue
        gap = np.abs(ev[:, 0] - t)
        if not ((gap > 0.5) & (gap <= SKIP_ALONE_S)).any():  # frames right at a cut can both jump
            out.append(float(t))
    return out


GARAGE_NIGHT_SKY = 60  # a video's median sky under this: at night (approved night videos: 20-50)
GARAGE_PAD_S = 6  # seconds of ramp around a garage cut with it (stretches end a few seconds inside the garage)


def dark_edges(sig, max_s=240, min_s=8):
    """[(start s, end s, 'start'|'end'|'middle')] garage candidates at a video's start or end: within max_s of the
    edge, the sharpest rise in sky brightness (10 s before vs after, at least 30: driving out), with the stretch
    before it 35 darker than the rest of the video, the minute after it 30 brighter than the stretch (a street
    shaded by buildings may lead to it: tf1JPTcdgA0), and its sky no brighter than its road (a ceiling). Against
    the rest, not the whole video: half of g9AWq8zuUvU is in a garage. Tunnels, the El and dusk pass this too,
    hence garage_edges."""
    sky = _rolling_median(sig['sky'][::FPS], 5)  # per second
    ground = sig['ground'][:len(sig['sky'])][::FPS]
    out = []
    # at night a lit garage is brighter than the street (tdMOjN3D9vQ: 100 under its lamps until 0:17, then 20): the
    # same test on the sky turned upside down
    signs = (1, -1) if np.median(sky) < GARAGE_NIGHT_SKY else (1,)
    for edge, x, y in (('start', sky, ground), ('end', sky[::-1], ground[::-1])):
        last = min(max_s, len(x) - 60)  # leave a minute of drive after the stretch
        if last <= min_s:
            continue
        for z in (sign * x for sign in signs):
            jump = [np.median(z[t:t + 10]) - np.median(z[max(0, t - 10):t]) for t in range(min_s, last)]
            t = min_s + int(np.argmax(jump))
            rest = np.median(z[t:])
            if (max(jump) >= 30 and np.median(z[:t]) <= rest - 35 and np.median(z[t:t + 60]) >= np.median(z[:t]) + 30
                    and np.median(x[:t] - y[:t]) < 20):
                t = min(t + GARAGE_PAD_S, len(x))
                out.append((0, t, edge) if edge == 'start' else (len(x) - t, len(x), edge))
                break
    # in the middle: parked in a garage and out again (wt1UHqNXQ1E 5:19-6:43): 20 s to 15 min 50 darker than the
    # video under a ceiling, dropping into it by 30 within 20 s and out of it by 30 within half a minute (a dusk
    # does neither); G4lf48BMAXw's 9 minutes in a garage (11:11-20:43) have a lit stretch of 23 s and a slow ramp out
    dark = (sky <= np.median(sky) - 50) & (sky - ground[:len(sky)] < 20)
    runs = []
    for a, b in _runs(dark):  # bridge a lamp or a car's lights for a few seconds
        if runs and a - runs[-1][1] <= 30:
            runs[-1] = (runs[-1][0], b)
        else:
            runs.append((a, b))
    for a, b in runs:
        if (20 <= b - a <= 900 and a >= 60 and b <= len(sky) - 60 and not any(x < b and a < y for x, y, _ in out)
                and np.median(sky[a - 20:a]) - np.median(sky[a:a + 20]) >= 30
                and np.median(sky[b + 10:b + 30]) - np.median(sky[b - 20:b]) >= 30):
            out.append((max(0, a - GARAGE_PAD_S), min(len(sky), b + GARAGE_PAD_S), 'middle'))
    return out


# CLIP in a process of its own that stays: it loaded its model anew for each of a video's 7 checks (a quarter of
# a minute each time on a CPU) and read one frame at a time; now it reads JSON lines {ask, paths}, answers each
# with a line of scores, keeps each ask's prompts and scores frames in batches, on the GPU where there is one
# (user, 2026-10-18: "run multiple tools over those frames in a pipeline fashion")
SCENE_SERVER = """
import json, sys, open_clip, torch
from PIL import Image
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
model, _, prep = open_clip.create_model_and_transforms('ViT-B-32', pretrained='laion2b_s34b_b79k', device=dev)
model.eval()
tok = open_clip.get_tokenizer('ViT-B-32')
texts = {}
for line in sys.stdin:
    q = json.loads(line)
    ask, key = q['ask'], json.dumps(q['ask'], sort_keys=True)
    with torch.no_grad():
        if key not in texts:
            t = model.encode_text(tok([ask.get('prefix', 'a dashcam photo of ') + s for s in ask['scenes']]).to(dev))
            texts[key] = t / t.norm(dim=-1, keepdim=True)
        out = []
        for i in range(0, len(q['paths']), 64):
            img = model.encode_image(torch.stack([prep(Image.open(p)) for p in q['paths'][i:i + 64]]).to(dev))
            img = img / img.norm(dim=-1, keepdim=True)
            out += (100 * img @ texts[key].T).softmax(-1)[:, :ask['k']].sum(-1).tolist()
    print(json.dumps(out), flush=True)
"""
_CLIP = {'lock': threading.Lock()}


def _clip_stop():
    """End the SCENE_SERVER process (started again on its next use), its GPU memory freed for another model."""
    with _CLIP['lock']:
        if (proc := _CLIP.get('proc')) is not None and proc.poll() is None:
            proc.kill()
            proc.wait()


def _server_oom(log, since):
    """Whether a server's log (CLIP_LOG, OCR_LOG) says it ran out of GPU memory after byte since."""
    try:
        with open(log, errors='replace') as f:
            f.seek(since)
            return bool(GPU_OOM.search(f.read()))
    except OSError:
        return False


def _log_size(log):
    try:
        return os.path.getsize(log)
    except OSError:
        return 0


CLIP_LOG = os.path.join(tempfile.gettempdir(), 'crowd_clip.log')


def _clip_run(ask, paths):
    """CLIP's score of each image file for an ask ({'scenes', 'k' first ones that count, 'prefix'}) from the
    SCENE_SERVER process, started on first use; None when CLIP is missing or fails. Out of GPU memory: tried once
    more (gpu_wait)."""
    if not paths or not os.path.exists(YOLO_PYTHON):
        return None
    since = _log_size(CLIP_LOG)
    out = _clip_ask(ask, paths)
    if out is None and _server_oom(CLIP_LOG, since) and gpu_wait('CLIP'):
        out = _clip_ask(ask, paths)
    return out


def _clip_ask(ask, paths):
    with _CLIP['lock']:
        proc = _CLIP.get('proc')
        if proc is None or proc.poll() is not None:
            log = open(CLIP_LOG, 'a')
            proc = _CLIP['proc'] = subprocess.Popen([YOLO_PYTHON, '-c', SCENE_SERVER], stdin=subprocess.PIPE,
                                                    stdout=subprocess.PIPE, stderr=log, text=True, cwd=HERE)
        try:
            proc.stdin.write(json.dumps({'ask': ask, 'paths': list(paths)}) + '\n')
            proc.stdin.flush()
            out = json.loads(proc.stdout.readline() or 'null')
        except (OSError, ValueError):
            out = None
        if not isinstance(out, list) or len(out) != len(paths):
            proc.kill()  # started afresh next time
            return None
        return [float(x) for x in out]


# (scenes CLIP chooses between, how many of the first ones count as a yes)
GARAGE_SCENES = (['the inside of a parking garage', 'a road tunnel', 'a street under an elevated railway',
                  'a road at dusk', 'a road at night', 'a city street', 'a road through a forest', 'a highway'], 1)
PARKED_SCENES = (['a parking lot', 'the inside of a parking garage',
                  'a car parked at the side of a residential street', 'a car waiting at a traffic light',
                  'a car stopped in traffic behind another car', 'a busy city intersection', 'a road'], 3)


def garage_edges(path, sig, work_dir):
    """The dark_edges that CLIP (ViT-B-32, in the project's .venv) sees as the inside of a parking garage: the
    middle of its scores on five frames at least 0.9. On the 63 dark edges of 818 reviewed videos it found all 18
    garages (Cur__d1g6j4, UkO_wSNa-zY, ...) and none of the tunnels, El, dusk drives, a street beside a car park,
    a stop facing a shopfront (0.72 and 0.83 there)."""
    edges = dark_edges(sig) if 'ground' in sig else []
    if not edges or not os.path.exists(YOLO_PYTHON):
        return []
    return _clip_stretches(path, edges, work_dir, GARAGE_SCENES, 5)


# ... and a lit garage at an end of the video, which dark_edges does not see (Vvb1btuAFPQ drives out of a car park
# until 4:40; user, 2026-10-20): GARAGE_SCENES every GARAGE_EVERY_S of the first and last GARAGE_EDGE_S, the
# middle of three readings at GARAGE_SURE or more for GARAGE_RUN readings from the very start or to the very end.
# On the 256x144 copy that video read so for 0:00-4:10; of the edges of 200 approved videos one did (47 s approved)
GARAGE_EVERY_S, GARAGE_EDGE_S, GARAGE_RUN, GARAGE_SURE = 10, 300, 6, 0.85


def lit_garages(path, duration, work_dir):
    """[(start s, end s)] of a parking garage CLIP sees at the start or the end of a video, lit or dark."""
    out = []
    for lo, hi in sorted({(0, min(GARAGE_EDGE_S, (duration or 0) / 2)),
                          (max((duration or 0) / 2, (duration or 0) - GARAGE_EDGE_S), duration or 0)}):
        times = [float(t) for t in np.arange(lo + GARAGE_EVERY_S / 2, hi, GARAGE_EVERY_S)]
        scores = _clip_scores(path, times, work_dir, GARAGE_SCENES) if len(times) >= GARAGE_RUN else {}
        ts = sorted(scores)
        mid = [float(np.median([scores[x] for x in ts[max(0, i - 1):i + 2]])) for i in range(len(ts))]
        sure = [m >= GARAGE_SURE for m in mid]
        if lo == 0 and len(sure) >= GARAGE_RUN and all(sure[:GARAGE_RUN]):
            n = next((i for i, x in enumerate(sure) if not x), len(sure))
            out.append((0.0, ts[n - 1] + GARAGE_EVERY_S / 2))
        elif lo > 0 and len(sure) >= GARAGE_RUN and all(sure[-GARAGE_RUN:]):
            n = next((i for i in range(len(sure) - 1, -1, -1) if not sure[i]), -1)
            out.append((ts[n + 1] - GARAGE_EVERY_S / 2, float(duration)))
    return out


# a video about a car park drives in, tours it and drives out (johnnystravel9681's "Trenchard Street Car Park,
# Bristol": inside 2:02-6:33, half the video and lit, so neither a dark stretch nor an edge; user, 2026-10-24): with
# such a title GARAGE_SCENES every GARAGE_EVERY_S of the whole video, runs of CAR_PARK_RUN middles of three readings
# at GARAGE_SURE or more cut. CLIP read b2pQQrn9TfM's car park 2:05-6:15 (the reviewer cut 2:02-6:33) and
# 8CMtjFvaUmo's 1:25-4:45 (cut 0:50-4:51), 0.00-0.40 on the drive in and out
CAR_PARK_TITLE = re.compile(r"(?i)\b(?:car ?park|parking (?:garage|structure|deck|house)|parkade|multi[- ]?stor(?:e)?y"
                            r" (?:car )?park|parkhaus|parkeergarage)\b")
CAR_PARK_RUN = 3


def car_park_stretches(path, duration, work_dir):
    """[(start s, end s)] inside a car park, for a video whose title names one: see CAR_PARK_TITLE."""
    times = [float(t) for t in np.arange(GARAGE_EVERY_S / 2, duration or 0, GARAGE_EVERY_S)]
    scores = _clip_scores(path, times, work_dir, GARAGE_SCENES) if len(times) >= CAR_PARK_RUN else {}
    ts = sorted(scores)
    sure = [float(np.median([scores[x] for x in ts[max(0, i - 1):i + 2]])) >= GARAGE_SURE for i in range(len(ts))]
    out = []
    for a, b in _runs(np.array(sure)):
        if b - a >= CAR_PARK_RUN:
            out.append((max(0.0, ts[a] - GARAGE_EVERY_S / 2), min(float(duration), ts[b - 1] + GARAGE_EVERY_S / 2)))
    return out


INTRO_SCENES = (['a map', 'a map with a route drawn on it', 'a title card with text', 'a logo on a plain background',
                 'a dashcam view of a road', 'a view of a street from inside a car'], 4)


def clip_intro(path, duration, work_dir, max_s=60, start=0):
    """Seconds where an opening map, title card or logo ends (CLIP, one frame a second over max_s from start), else
    None: ofoaWwzK3_Y shows a map with the route until 0:10 (1.00 a second, then 0.00), 4mGZZ9BGunA until 0:09;
    videos that open on the road score 0.00. Its colours are no help: that map is no brighter than the drive.
    start: after a captioned montage, where the card may come up to 5 s after the caption's end (2026-10-22, CLIP
    0.9 or more: vdERwc_KaQQ's "NIGHT DRIVE" 185-192 s, oPf8btBqKUw's "THIKA ROAD" 185-189 s, i2NS-u3bqqM's title
    225-228 s, w5PtDLlHrVA's Google Earth 68-87 s right away)."""
    n = int(min(max_s, duration - start if duration else max_s))
    scores = _clip_scores(path, [start + t + 0.5 for t in range(n)], work_dir, INTRO_SCENES)
    times = sorted(scores)
    first = next((i for i in range(min(6 if start else 1, len(times) - 2))
                  if scores[times[i]] >= 0.9 and scores[times[i + 1]] >= 0.9), None)
    if first is None:
        return None
    end = next((t for t in times[first:] if scores[t] < 0.5), None)
    return None if end is None else int(end - 0.5)


# (scenes, how many first ones count as a yes, no "a dashcam photo of" before them)
OUTRO_SCENES = (['a still photograph framed with black borders', 'a slideshow of photos', 'a map',
                 'a title card with text', 'a logo on a plain background', 'an end screen with video thumbnails',
                 'a dashcam view of a road', 'a view of a street from inside a car',
                 'the back of the car in front seen from a car', 'a car parked in a parking lot or garage',
                 'a building seen from a car window'], 6, '')


def outro_cut(sig):
    """Whole seconds where the outro starts: CLIP's start (a frame every 2 s), or the fade into it just before (up to
    3 s): Rb_irkVYq5s's end screen fades in at 28:59.8, CLIP saw it at 29:01, and 12 of the channel's 17 reviewed
    videos ended in such a fade (user, 2026-10-25)."""
    start = float(sig['outro_start'])
    fades = [a for a, *_ in np.asarray(sig.get('fades', np.zeros((0, 4)))).reshape(-1, 4) if start - 3 <= a <= start]
    return int(max(fades) if fades else start)


def clip_outro(path, duration, work_dir, max_s=120):
    """Seconds where a closing slideshow, map, title or end screen starts (CLIP, a frame every 2 s over the last
    max_s), else None: the earliest frame of 0.5 or more from which 80% of the frames to the end are, at least 10 s
    of them. PSh0r4-U6qw's photos of sculptures from 34:36 score 0.37-1.00 (most over 0.9), the drive before 0.00;
    of 7,200 contact-sheet frames of 600 approved drives 11 pass 0.5."""
    if not duration:
        return None
    times = [t + 0.5 for t in range(max(0, int(duration) - max_s), int(duration) - 1, 2)]
    scores = _clip_scores(path, times, work_dir, OUTRO_SCENES)
    s = [scores[t] for t in sorted(scores)]
    start = next((i for i in range(len(s)) if s[i] >= 0.5 and np.mean(np.array(s[i:]) >= 0.5) >= 0.8), None)
    return None if start is None or len(s) - start < 5 else int(sorted(scores)[start])


def parking_lots(path, sig, work_dir, p=PARAMS):
    """[(start s, end s)] of the stretches of 30 s or more where the car moves less than 40% of the time (over a
    minute) and CLIP sees a parking lot, a garage or a parked car, not a wait in traffic (PARKED_SCENES, 3 frames).
    Waits at intersections are what the dataset wants, so standing still alone cuts nothing: of 32 mostly
    standing segments the reviewer approved CLIP put 1 in a lot, of 75 rejected 20 (MKQqzpQbZQ8 at 86:39)."""
    moving = _rolling_median(sig['motion'], p['smooth_s'] * FPS) > p['moving_flow']
    slow = _rolling_mean(moving.astype(float), 60 * FPS) < 0.4
    runs = [(a / FPS, b / FPS) for a, b in _runs(slow) if (b - a) / FPS >= 30]
    return _clip_stretches(path, runs, work_dir, PARKED_SCENES, 3) if runs else []


KERB_SCENES = (['a car pulled over at the side of the road', 'a car parked by the curb next to a sidewalk',
                'a car stopped on the shoulder of the road', 'a car waiting at a red traffic light at an intersection',
                'a car waiting in traffic behind another car', 'a car driving on a road'], 3)


def kerb_stops(path, sig, work_dir, p=PARAMS, min_s=20):
    """[(start s, end s)] of the stops of min_s or more inside a video that CLIP sees as pulled over at the kerb
    (KERB_SCENES, 3 frames, middle score 0.6): a note only. SayBzo1EeJ0's two kerb stops (2:30, 11:40) score
    0.61-0.84 and its red light 0.16-0.21, but its queue behind a car 0.50-0.61, and waits are what the dataset
    wants."""
    moving = _rolling_median(sig['motion'], p['smooth_s'] * FPS) > p['moving_flow']
    n = len(moving)
    runs = [(a / FPS, b / FPS) for a, b in _runs(~moving) if (b - a) / FPS >= min_s and a > 0 and b < n]
    return _clip_stretches(path, runs, work_dir, KERB_SCENES, 3, at=0.6) if runs else []


def parked_edges(path, sig, work_dir):
    """The edge_stops where CLIP sees a parked car (a parking lot, a garage, the kerb of a residential street): the
    middle of its scores on three frames at least 0.9. Most stops at a video's start or end are waits in traffic
    (GPCqhS6hQ40: a dashcam's files start wherever the last one ended): on the contact sheets of 156 such stops it
    gave 97 under 0.1, all queues and lights, and those of 0.9 and more were parking lots, garages and kerbs."""
    stops = edge_stops(sig)
    return _clip_stretches(path, stops, work_dir, PARKED_SCENES, 3) if stops else []


def _clip_scores(path, times, work_dir, scenes):
    """{time: CLIP score} of the frames at times (s) for scenes (list, how many first ones count as a yes); a frame
    ffmpeg could not take is left out; {} when CLIP is missing or fails."""
    if not times or not os.path.exists(YOLO_PYTHON):
        return {}

    def grab(it):
        i, t = it
        shot = os.path.join(work_dir, f'clip{i}.jpg')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.1f}', '-i', path, '-frames:v', '1', shot],
                       capture_output=True, timeout=120)
        return (t, shot) if os.path.exists(shot) else None
    with ThreadPoolExecutor(8) as pool:  # the frames side by side: one ffmpeg each, a seek apiece
        shots = [x for x in pool.map(grab, enumerate(times)) if x]
    if not shots:
        return {}
    scores = _clip_run({'scenes': scenes[0], 'k': scenes[1],
                        'prefix': scenes[2] if len(scenes) > 2 else 'a dashcam photo of '}, [f for _, f in shots])
    for _, shot in shots:
        os.remove(shot)
    if scores is None:
        print('  CLIP failed, no scene check', flush=True)
        return {}
    return {t: score for (t, _), score in zip(shots, scores)}


def _clip_stretches(path, stretches, work_dir, scenes, frames, at=0.9):
    """The stretches (start s, end s, ...) whose frames CLIP sees as one of scenes' first ones: the middle of the
    scores of at least half the frames (a frame ffmpeg could not take is left out) is `at` or more."""
    if not stretches:
        return []
    times = [(k, a + (b - a) * q) for k, (a, b, *_) in enumerate(stretches)
             for q in np.arange(1, frames + 1) / (frames + 1)]
    got = _clip_scores(path, [t for _, t in times], work_dir, scenes)
    shots, scores = [(k, t) for k, t in times if t in got], [got[t] for k, t in times if t in got]
    by = {}
    for (k, _), score in zip(shots, scores):
        by.setdefault(k, []).append(score)
    return [x for k, x in enumerate(stretches)
            if len(by.get(k, [])) >= (frames + 1) // 2 and np.median(by[k]) >= at]


def montage_end(sig, within=45, gap=20, tail=15):
    """Seconds where a montage of highlights at the start of a video ends and the drive begins, else None:
    at least two strong cuts (scene score 0.1, 50 times the frames around) in the first `within` seconds, at most
    `gap` apart; it ends at the last cut (15 times) up to `tail` after the last strong one. On five MilesofAmbience
    videos it puts the start within 0-5 s of the reviewer's (0:17, 0:35, 0:42 for 0:46, 0:19 for 0:15, 0:22 for
    0:27); other channels cut early for other reasons, hence montage_channel."""
    ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
    strong = sorted({round(float(t), 1) for t, score, ratio in ev if t <= within and score >= 0.1 and ratio >= 50})
    run = []
    for t in strong:
        if run and t - run[-1] > gap:
            break
        run.append(t)
    if len(run) < 2:
        return None
    later = [float(t) for t, _, ratio in ev if run[-1] < t <= run[-1] + tail and ratio >= 15]
    return round(max(later or [run[-1]]) + 1)


def rapid_montage_end(sig, n=5, gap=3, score=0.3, ratio=8, first=4):
    """Seconds where an opening run of quick cuts ends, else None: at least `n` cuts (scene score `score`, `ratio`
    times the frames around), the first within `first` seconds, each at most `gap` after the one before. A drive
    never cuts every second or two; a montage of highlights does (Z0ZMl-Y7Ewk: a cut every 1.5 s to 0:12, too weak
    for montage_end; user, 2026-10-27). On 6,444 reviewed videos it starts 4 later as the reviewer did (within 3 s)
    and cuts no approved footage."""
    ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
    run = []
    for t in sorted(float(t) for t, s, r in ev if s >= score and r >= ratio and t > 0.5):
        if (run and t - run[-1] > gap) or (not run and t > first):
            break
        run.append(t)
    return round(run[-1] + 1) if len(run) >= n else None


def montage_channel(plan, out_dir):
    """Whether this channel opens its videos with highlight montages: in the videos reviewed so far that have one
    by montage_end, the reviewer started the drive after it at least 3 times and 3 times as often as not."""
    after = before = 0
    for p in plan.values():
        approved = [s for e in p.get('entries', []) for s in e['segments']
                    if s.get('decision') == 'approve' or s.get('applied')]
        path = os.path.join(out_dir, f"{p['video']}_signals.npz")
        if not approved or not os.path.exists(path):
            continue
        end = montage_end(dict(np.load(path)))
        if end is not None:
            if min(s['start'] for s in approved) >= end - 5:
                after += 1
            else:
                before += 1
    return after >= 3 and after >= 3 * before


MONTAGE_MARK = 'opens_with_montage'  # a file in a channel's folder: its reviews say it opens with highlights


def trim_montage(p, sig):
    """Start a just-proposed video after its opening montage of highlights."""
    end = montage_end(sig)
    if end is None:
        return
    for e in p.get('entries', []):
        e['segments'] = [dict(s, start=max(s['start'], end)) for s in e['segments'] if s['end'] > end + 30]
    p['entries'] = [e for e in p['entries'] if e['segments']]
    p['note'] = (f"{p.get('note', '')}; intro 0-{end}s: a montage of highlights (this channel opens with one)"
                 .lstrip('; '))


def _ymd(ddmmyyyy):
    """'03052021' (the mapping's upload dates) -> '20210503'; '' for none."""
    d = str(ddmmyyyy or '')
    return d[4:] + d[2:4] + d[:2] if len(d) == 8 else ''


_newest_upload = {}


def newest_upload(df):
    """{channel id: YYYYMMDD of its newest video in the mapping}."""
    key = id(df), len(df)
    if key not in _newest_upload:
        newest = {}
        for chans, dates in zip(df['channel'], df['upload_date']):
            for c, d in zip(str(chans).strip('[]').split(','), str(dates).strip('[]').split(',')):
                c, d = c.strip(), _ymd(d.strip())
                if c.startswith('UC') and d > newest.get(c, ''):
                    newest[c] = d
        _newest_upload.clear()
        _newest_upload[key] = newest
    return _newest_upload[key]


_lead_ins = {}


def channel_lead_in(channel_id, df, min_videos=10):
    """Seconds this channel's drives never start before, from the mapping: 90% of its videos (at least min_videos)
    begin their first segment this late or later (an intro, highlights, a title: Wanderizm, AroundSydney), else
    None. It applies to new uploads of a channel done before."""
    if not channel_id:
        return None
    if channel_id not in _lead_ins:
        starts = []
        for chans, cell in zip(df['channel'], df['start_time']):
            if channel_id not in str(chans):
                continue
            try:
                firsts = ast.literal_eval(cell)
            except (ValueError, SyntaxError):
                continue
            starts += [min(f) for c, f in zip(str(chans).strip('[]').split(','), firsts)
                       if c.strip() == channel_id and f]
        lead = float(np.percentile(starts, 10)) if len(starts) >= min_videos else 0
        _lead_ins[channel_id] = int(lead) if lead >= 5 else None
    return _lead_ins[channel_id]


def batch_lead_in(plan, min_videos=8):
    """Seconds this batch's reviewed drives start at or later (the 10th percentile of their first approved starts,
    at least min_videos), else 0: a channel's new uploads open with longer highlights than its mapped videos
    (venezuelaenrutas: reviewed from 1:23-3:18, the mapping's 54 s; user, 2026-10-21)."""
    approved = [[g['start'] for e in p.get('entries', []) for g in e['segments'] if g.get('decision') == 'approve']
                for p in plan.values()]
    starts = [min(a) for a in approved if a]
    lead = float(np.percentile(starts, 10)) if len(starts) >= min_videos else 0
    return int(lead) if lead >= 5 else 0


def trim_lead_in(p, lead):
    """Start a just-proposed video no earlier than its channel's drives start (channel_lead_in)."""
    if not any(s['start'] < lead for e in p.get('entries', []) for s in e['segments']):
        return
    for e in p['entries']:
        e['segments'] = [dict(s, start=max(s['start'], lead)) for s in e['segments'] if s['end'] > lead + 30]
    p['entries'] = [e for e in p['entries'] if e['segments']]
    if not p['entries']:
        del p['entries']
        p['exclude'] = f'nothing left after the first {lead}s, where this channel\'s drives start'
    p['note'] = (f"{p.get('note', '')}; intro 0-{lead}s: this channel's drives start at {lead}s or later "
                 '(90% of its videos in the mapping)').lstrip('; ')


# the opening trim_montage or trim_lead_in left out, as the note says: the full locality step proposes a video
# again from its signals (propose(..., ONE_PLACE)), which brought it back (VI_BelZyrAE: "intro 0-43s" in the note,
# proposed from 0:01, the reviewer started it at 0:44; of 87 reviewed videos whose trim was undone so, the reviewer
# started 62 after it and 25 up to 20 s before it, 256 s in all; user, 2026-10-23)
INTRO_TRIMMED = re.compile(r"intro 0-(\d+)s: (?:this channel's drives start|a montage of highlights)")


def keep_trim(p):
    """Start a just-proposed video again no earlier than the opening its note says was trimmed off."""
    if not (m := INTRO_TRIMMED.search(p.get('note') or '')) or not p.get('entries'):
        return
    lead = int(m.group(1))
    for e in p['entries']:
        e['segments'] = [dict(s, start=max(s['start'], lead)) for s in e['segments'] if s['end'] > lead + 30]
    p['entries'] = [e for e in p['entries'] if e['segments']]
    if not p['entries']:
        del p['entries']
        p['exclude'] = f'nothing left after the first {lead}s, its intro'


# the note's items that may mean rejecting the whole video, shown red on the review page (user, 2026-10-16)
REJECT_HINT = re.compile(r'reject|sped up|slowed|few waits|the title mentions|camera on the driver\?|edited drive|'
                         r'vanished mid-picture|skips footage|time stamp in the picture jumps|walking or a handheld|'
                         r'drone|set the locality|in the dark: check', re.I)


def note_html(note):
    """The proposal's note as HTML, its REJECT_HINT items in red."""
    from markupsafe import Markup, escape
    return Markup('; ').join(Markup('<span class="warn">%s</span>') % x if warns(x) else escape(x)
                             for x in (note or '').split('; '))


def warns(item):
    """Whether a note item is a REJECT_HINT: fades only from FADES_RED of them (reviewed videos with 1-2 fades: 24%
    rejected, 6 or more: 39%, none: 15%; 2026-10-16)."""
    if item.startswith('possible fades'):
        more = re.search(r'and (\d+) more', item)
        return len(re.findall(r'\d+:\d\d', item)) + (int(more.group(1)) if more else 0) >= FADES_RED
    return bool(REJECT_HINT.search(item))


FADES_RED = 6


def gap_reason(note, a, b, night_change=False):
    """Why two segments of a video are apart, in a few words, from the proposal's note (user, 2026-10-14): the cuts
    whose stretch meets the gap a-b (s), a cut in the picture or an edit cut at it, a switch between day and night."""
    out = []
    for item in (note or '').split('; '):
        if ((item.startswith('possibly') and not item.startswith('possibly dusk'))
                or '(kept' in item or 'kept:' in item):
            continue  # a hint that left the footage in; dusk stays: a split at it outlives a changed day/night
            # (3ivZS04LX78: the reason was gone once both sides were set to night; user, 2026-10-16)
        if (m := re.match(r'(.+?) (\d+)-(\d+)s\b', item)) and int(m.group(2)) <= b + 2 and int(m.group(3)) >= a - 2:
            # without its explanation in brackets: a long reason widened the column and squeezed the buttons
            # (rgnCR9pb1aM: "camera turned to the side (the video switches angles)"; user, 2026-10-15)
            out.append(re.sub(r' \([^)]*\)$', '', m.group(1)))
        elif (m := re.match(r'cut at (\d+)s', item)) and a - 3 <= int(m.group(1)) <= b + 3:
            out.append('a cut in the picture, or an overpass?' if 'an overpass?' in item else 'a cut in the picture')
        elif item.startswith('the video skips footage at') and any(
                a - 3 <= int(x) * 60 + int(y) <= b + 3 for x, y in re.findall(r'(\d+):(\d\d)', item.split(' (')[0])):
            out.append('an edit cut')
    if night_change:
        out.append('day / night')
    return ', '.join(dict.fromkeys(out))


def footage_skip(sig):
    """Where the video skips footage (edit cuts), as "m:ss, m:ss and m:ss", else None: every cut, not only the
    first (R3hofhG0UYI: 10:53, 13:28, 14:25 and 19:32; user, 2026-10-12), so each can be checked for a missing
    wait at a light."""
    end = len(sig['motion']) / FPS
    ts = [f'{int(t) // 60}:{int(t) % 60:02d}' for t in skip_times(sig) if SKIP_INTRO_S < t < end - SKIP_OUTRO_S]
    ts = list(dict.fromkeys(ts))  # frames of one cut fall in the same second (xhW4Hz6Uazo: 7:52 three times)
    return None if not ts else ts[0] if len(ts) == 1 else ', '.join(ts[:-1]) + ' and ' + ts[-1]


# where the first frames are read for a GPS overlay; without one there, none is read (stream frames misread
# often: 6 tries)
GPS_PROBE_S = (10, 45, 90, 150, 210, 270)
GPS_EVERY_S = 30            # then one frame this often
# "N40.12345 W75.12345", "40.12345N 75.12345W", "40.123456, -75.123456" as dashcams print them
GPS_HEMI = re.compile(r'([NS])\s*(\d{1,2}[.,]\d{3,})\D{0,4}?([EW])\s*(\d{1,3}[.,]\d{3,})'
                      r'|(\d{1,2}[.,]\d{3,})\s*°?\s*([NS])\W{0,4}(\d{1,3}[.,]\d{3,})\s*°?\s*([EW])')
# ... and in degrees, minutes and seconds (Car_fx9kn's MiVue: "N 24°22'25.2" E 120°35'20.4"", OCR losing the
# minutes mark at times: "N 24°2240.2""; user, 2026-10-20)
GPS_DMS = re.compile(r"([NS])\s*(\d{1,2})\s*[°*º˚]\s*(\d{2})\s*['’′`]?\s*(\d{1,2}(?:[.,]\d+)?)\W{0,4}?"
                     r"([EW])\s*(\d{1,3})\s*[°*º˚]\s*(\d{2})\s*['’′`]?\s*(\d{1,2}(?:[.,]\d+)?)")
# ... and in degrees and decimal minutes, the hemisphere after each, in either order: "26°3.897'E,44°18.968'N"
# (soferamator's dashcam, jMmmQqX66_c; user, 2026-11-04: "gps overlay is present"), OCR putting a space after the
# point at times ("44°18. 882'N")
_DM = r"(\d{1,3})\s*[°*º˚]\s*(\d{1,2}[.,] ?\d{2,})\s*['’′`]?\s*([NSEW])"
GPS_DM = re.compile(rf"(?<![\d.]){_DM}\W{{0,4}}?{_DM}")
# ... and labelled: "lat: 23.18409 lon: 120.48879" (Car_fx9kn's other dashcam, the two a line apart in OCR)
# (OCR reads the l as I, 1 or |: "Iat: 24.30392", "Ion: 120.59553", aEIGIgrxOgM)
GPS_LABELLED = re.compile(r'(?i)(?<![a-z])[li1|]at(?:itude)?\b\W{0,3}(-?\d{1,2}[.,]\d{3,})[\s\S]{0,40}?'
                          r'(?<![a-z])(?:[li1|]on|[li1|]ng|[li1|]ong|[li1|]ongitude)\b\W{0,3}(-?\d{1,3}[.,]\d{3,})')
# ... and longitude first: "2025-11-07 18:09:50 / W71.6076,N10.64399" (0LGFvfuUhjw, Maracaibo; user, 2026-10-23)
GPS_LON_FIRST = re.compile(r'(?<![A-Za-z])([EW])\s*(\d{1,3}[.,]\d{3,})\s*[,;/]?\s*([NS])\s*(\d{1,2}[.,]\d{3,})')
# on one line: OCR's lines are read apart (a corner strip's "1.6482" after the frame's "10.6686" made 342 of
# Maracaibo's segments Ghana's, 2026-10-23)
GPS_SIGNED = re.compile(r'(?<![\d.])(-?\d{1,2}\.\d{4,})(?:[ \t]*[,;]?[ \t]+|[ \t]*(?=-))'
                        r'(-?\d{1,3}\.\d{4,})(?!\d|\.\d)')


# OCR's letters for digits and a space after the point, by a hemisphere's letter: "N03. 085395 ElOI. 490958" is
# N03.085395 E101.490958 (ps81sxXVvkA's AZDOME dashcam; user, 2026-10-23); read so only when nothing else is
GPS_OCR = re.compile(r'(?<![A-Za-z])([NSEW])\s*([\dOoIlg]{1,3})([.,])\s?([\dOoIl]{4,7})(?![\w.])')
# ... and a 9 as "g" (EasyOCR's "N47.354720 Eg. 640152" on k8RLv-8fo98's overlay: E9.640152)
OCR_DIGITS = str.maketrans('OoIlg', '00119')
# ... and the degrees parted from the decimals by a comma, colon or dash and a space ("N47, 353654", "N47: 353166",
# "N47- 353166" on k8RLv-8fo98)
GPS_SLIP = re.compile(r'(?<![A-Za-z])([NSEW]\s*\d{1,3})\s*[,:-]\s+(?=\d{4,7}(?![\d.]))')


# a colon after the hemisphere's letter and OCR's slips in the number after it: "N:51.8796 W:2.2013" read as
# "N:51,.8796 W:2. 1963" (g4shf's dashcam, kpGeawJLR3o; user, 2026-11-17: "this video has GPS overlay")
GPS_COLON = re.compile(r'(?<![A-Za-z])([NSEW])\s*:\s*(\d{1,3})(?:[.,]{1,2} ?|[.,]?\s(?=\d{4}))(\d{3,})')


def parse_gps(text):
    """(lat, lon) of the first coordinates in a frame's text, else None (see GPS_OCR)."""
    text = GPS_COLON.sub(r'\1\2.\3', text or '')
    text = GPS_SLIP.sub(r'\1.', text)
    return _parse_gps(text) or (_parse_gps(GPS_OCR.sub(
        lambda m: m[1] + m[2].translate(OCR_DIGITS) + m[3] + m[4].translate(OCR_DIGITS), text))
        if GPS_OCR.search(text or '') else None)


def _parse_gps(text):
    if (m := GPS_DMS.search(text or '')) and all(int(m.group(k)) < 60 for k in (3, 7)) \
            and all(float(m.group(k).replace(',', '.')) < 60 for k in (4, 8)):
        ns, d1, m1, s1, ew, d2, m2, s2 = m.groups()
        lat = int(d1) + int(m1) / 60 + float(s1.replace(',', '.')) / 3600
        lon = int(d2) + int(m2) / 60 + float(s2.replace(',', '.')) / 3600
        lat, lon = -lat if ns == 'S' else lat, -lon if ew == 'W' else lon
        if abs(lat) <= 90 and abs(lon) <= 180:
            return lat, lon
    if (m := GPS_DM.search(text or '')) and {m[3], m[6]} in ({'N', 'E'}, {'N', 'W'}, {'S', 'E'}, {'S', 'W'}):
        (d1, m1, h1), (d2, m2, h2) = m.groups()[:3], m.groups()[3:]
        x, y = (int(d) + float(n.replace(',', '.').replace(' ', '')) / 60 for d, n in ((d1, m1), (d2, m2)))
        (lat, ns), (lon, ew) = ((x, h1), (y, h2)) if h1 in 'NS' else ((y, h2), (x, h1))
        lat, lon = -lat if ns == 'S' else lat, -lon if ew == 'W' else lon
        if max(float(m1.replace(',', '.').replace(' ', '')), float(m2.replace(',', '.').replace(' ', ''))) < 60 \
                and abs(lat) <= 90 and abs(lon) <= 180:
            return lat, lon
    if m := GPS_LABELLED.search(text or ''):
        lat, lon = float(m.group(1).replace(',', '.')), float(m.group(2).replace(',', '.'))
        if abs(lat) <= 90 and abs(lon) <= 180 and (lat, lon) != (0, 0):
            return lat, lon
    text = re.sub(r"(\d)['’`/](\d)", r'\1.\2', text or '').replace("'", ' ')  # 49'29065'-123.13081
    text = re.sub(r'(?<![\d.])(-?\d{1,3}) (\d{5,6})(?![\d.])', r'\1.\2', text)  # 360p: 49 25780 -123.17192
    if m := GPS_HEMI.search(text):
        g = m.groups()
        ns, la, ew, lo = g[:4] if g[0] else (g[5], g[4], g[7], g[6])
        lat, lon = float(la.replace(',', '.')), float(lo.replace(',', '.'))
        lat, lon = -lat if ns == 'S' else lat, -lon if ew == 'W' else lon
    elif m := GPS_LON_FIRST.search(text):
        ew, lo, ns, la = m.groups()
        lat, lon = float(la.replace(',', '.')), float(lo.replace(',', '.'))
        lat, lon = -lat if ns == 'S' else lat, -lon if ew == 'W' else lon
    elif m := GPS_SIGNED.search(text):
        lat, lon = float(m.group(1)), float(m.group(2))
    else:
        return None
    return (lat, lon) if abs(lat) <= 90 and abs(lon) <= 180 and (lat, lon) != (0, 0) else None


def _stream_ffmpeg(cmd):
    """ffmpeg reading frames of YouTube's stream, once more when it times out: YouTube is slow for a while at times
    (lin5080, 2026-10-17: the opening, its caption and the GPS overlay lost on several videos; user: retry once)."""
    if '-i' in cmd and os.path.isfile(cmd[cmd.index('-i') + 1]):  # the analysis' 720p copy (hd_stream)
        k = cmd.index('-headers') if '-headers' in cmd else -2
        return subprocess.run([x for j, x in enumerate(cmd) if j not in (k, k + 1)], capture_output=True,
                              timeout=120, check=False)
    cmd = [cmd[0], '-rw_timeout', str(STALL_S * 10 ** 6), *cmd[1:]]  # a stalled read fails, not waits (STALL_S)
    try:
        return subprocess.run(cmd, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        return subprocess.run(cmd, capture_output=True, timeout=120)


def _frame_text(stream, t):
    """What tesseract reads in the frame at t seconds of a stream (url, HTTP headers) ('' when nothing)."""
    url, headers = stream
    png = _stream_ffmpeg(['ffmpeg', '-v', 'error', '-headers', headers, '-ss', str(t), '-i', url, '-frames:v', '1',
                          '-vf', 'format=gray', '-f', 'image2pipe', '-vcodec', 'png', '-']).stdout
    return _png_text(png)


def _png_text(png):
    """What tesseract reads in a frame (PNG bytes): the whole frame, and its edges' strips enlarged."""
    if not png:
        return ''
    text = subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '11'], input=png, capture_output=True,
                          timeout=120).stdout.decode(errors='ignore')
    # dashcams print a line along the bottom or top edge ("GARMIN 29-05-2021 12:05:10 49.29065 -123.13081"), too
    # small for a read of the whole frame: those strips, enlarged, read as one line each
    # (white text on the picture: enlarged 3 times and turned black on white, 3p9Q_K6pkjo at 720p); some sit
    # higher, above the bonnet (4FkZW-vMSE8's "ROAV 01/22/2017 02:28:24": the bottom tenth)
    for crop in ('iw:ih*0.045:0:ih*0.955', 'iw:ih*0.045:0:0', 'iw:ih*0.1:0:ih*0.9'):
        strip = subprocess.run(['ffmpeg', '-v', 'error', '-i', '-', '-vf',
                                f"crop={crop},scale=-2:100,format=gray,lut=y='if(gt(val\\,190)\\,0\\,255)'",
                                '-f', 'image2pipe', '-vcodec', 'png', '-'], input=png, capture_output=True,
                               timeout=60).stdout
        if strip:
            line = subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '7', '-c',
                                   'tessedit_char_whitelist=0123456789.,-:/NSEW '], input=strip,
                                  capture_output=True, timeout=120).stdout.decode(errors='ignore')
            text += '\n' + line
    # yellow text in the bottom right corner (Car_fx9kn's MiVue: time, speed and position in two lines; the grey
    # threshold above loses it on a bright sky): yellow kept, enlarged 4 times
    strip = subprocess.run(['ffmpeg', '-v', 'error', '-i', '-', '-vf',
                            "crop=iw*0.22:ih*0.09:iw*0.78:ih*0.91,scale=iw*4:-2,colorchannelmixer=rr=1:gg=1:bb=-1,"
                            "format=gray,lut=y='if(gt(val\\,150)\\,0\\,255)'", '-f', 'image2pipe', '-vcodec', 'png',
                            '-'], input=png, capture_output=True, timeout=60).stdout
    if strip:
        read = subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '6'], input=strip, capture_output=True,
                              timeout=120)
        text += '\n' + read.stdout.decode(errors='ignore')
    # a phone app's time and date in a corner, two lines in letters and digits ("12:58 PM" over "Feb 6, 2025" at
    # the bottom left of CuseVegas's drives, REnfw4fpZ5A): read without the digit whitelist
    # ... and coordinates with degree and minute marks in the bottom right corner, which the whitelist drops
    # ("26°3.897'E,44°18.968'N", jMmmQqX66_c; see GPS_DM)
    for crop in ('iw*0.35:ih*0.17:0:ih*0.82', 'iw*0.35:ih*0.06:iw*0.65:ih*0.94'):
        strip = subprocess.run(['ffmpeg', '-v', 'error', '-i', '-', '-vf',
                                f"crop={crop},scale=-2:200,format=gray,lut=y='if(gt(val\\,190)\\,0\\,255)'",
                                '-f', 'image2pipe', '-vcodec', 'png', '-'], input=png, capture_output=True,
                               timeout=60).stdout
        if strip:
            read = subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '6'], input=strip, capture_output=True,
                                  timeout=120)
            text += '\n' + read.stdout.decode(errors='ignore')
    return text


CLOCK = re.compile(r'(?<!\d)([01]?\d|2[0-3])[:.]([0-5]\d)[:.]([0-5]\d)(?!\d)')  # 12:05:10 in a dashcam stamp


def parse_clock(text):
    """Seconds since midnight of the first clock time in a frame's text, else None."""
    m = CLOCK.search(text or '')
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else None


STAMP_TIME = re.compile(r'(?<!\d)(1[0-2]|0?[1-9])[:.]([0-5]\d)\s*([AP])\.?\s*M\b', re.I)
STAMP_DATE = re.compile(r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+(\d{1,2}),?\s+(20\d\d)\b',
                        re.I)
MONTHS = ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec']


def parse_stamp(text):
    """Seconds since 2000 of a time and date stamp to the minute in a frame's text ("12:58 PM" and "Feb 6, 2025"),
    else None."""
    tm, dm = STAMP_TIME.search(text or ''), STAMP_DATE.search(text or '')
    if not tm or not dm:
        return None
    hour = int(tm.group(1)) % 12 + (12 if tm.group(3).upper() == 'P' else 0)
    try:
        day = datetime.date(int(dm.group(3)), MONTHS.index(dm.group(1).lower()[:3]) + 1, int(dm.group(2)))
    except ValueError:  # a misread day (Feb 31)
        return None
    return (day - datetime.date(2000, 1, 1)).days * 86400 + hour * 3600 + int(tm.group(2)) * 60


STAMP_JUMP_S = 150  # a time and date stamp (to the minute) off the video's own time by this much more: a cut


def stamp_cuts(sig):
    """Seconds of the video where its time and date stamp jumps (the footage of another drive follows): its offset
    from the video's time changes by STAMP_JUMP_S or more and the next reading keeps the new offset (a misread
    does not). The cut is the strongest frame jump between the two readings, else their middle (REnfw4fpZ5A, a
    "MEGACUT" of CuseVegas's drives; user, 2026-10-16)."""
    st = np.asarray(sig.get('stamp', np.zeros((0, 2)))).reshape(-1, 2)
    off = st[:, 1] - st[:, 0]
    ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
    cuts = []
    for i in range(len(st) - 2):
        steady = i == 0 or abs(off[i] - off[i - 1]) < STAMP_JUMP_S  # not the way back from a misread
        if steady and abs(off[i + 1] - off[i]) >= STAMP_JUMP_S and abs(off[i + 2] - off[i + 1]) < STAMP_JUMP_S:
            t0, t1 = st[i, 0], st[i + 1, 0]
            inside = ev[(ev[:, 0] > t0) & (ev[:, 0] < t1)]
            cuts.append(float(inside[np.argmax(inside[:, 2]), 0]) if len(inside) else float((t0 + t1) / 2))
    return cuts


CLOCK_TOL_S, CLOCK_CUT_S = 10, 60  # see clock_changes
CLOCK_FRAMES_S = 120  # see refine_clock_cuts
CLOCK_SURE_S = 60  # see clock_cuts


def _one_digit(a, b):
    """Whether times of day a and b (seconds) differ in one digit of HH:MM:SS, the seconds by up to 3 s besides, or
    by 12 hours: a misread, not a cut (FloYMHI0QuU's 11:22 read as 01:22, 07:22 and 02:22)."""
    def hms(x):
        return f'{x // 3600:02d}{x // 60 % 60:02d}{x % 60:02d}'
    return any(sum(u != v for u, v in zip(hms(int(a + d) % 86400), hms(int(b) % 86400))) <= 1
               or (b - a - d) % 43200 == 0 for d in range(-3, 4))


def _ahead(a, b):
    """How far clock offset b is ahead of a, in seconds (-12 to +12 hours: past midnight)."""
    return (b - a + 43200) % 86400 - 43200


def clock_changes(sig, p=PARAMS):
    """[(last reading s, first reading s, old offset, new offset)] where the time stamp in the picture moves to
    another time for good: footage of another recording follows, the clock fallen back or ahead (CfgJIk2ftWA: 13:31
    on 11 May, then 13:09 on 25 April at 2:58 and 20:31 at 4:52; its date is in figures, so parse_stamp does not
    read it; user, 2026-11-03: "for videos that have timestamps, it should be possible to have very accurate
    detection of splits"). Within one recording the clock keeps its offset from the video's time (drifting up to
    CLOCK_TOL_S a reading). A reading one digit off the clock so far is a misread (_one_digit), as is a new offset
    the next reading does not keep or that the old one comes back to within four readings (6MSOuv6_JVE: 3 hours
    off for 4 readings, then back). Under CLOCK_CUT_S the change needs a frame jump between the two readings too,
    else the new offset is taken without a cut (a clock set right, a wobble that stays). Of 754 reviewed videos
    with a clock, 16 have such a change inside a reviewed segment."""
    clock = np.asarray(sig.get('clock', np.zeros((0, 2)))).reshape(-1, 2)
    ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
    off = [(float(t), (c - t) % 86400, c % 86400) for t, c in clock]
    if len(off) < 3:
        return []
    first = [o for _, o, _ in off[:5]]  # the offset most of the first readings agree on (one may be misread)
    ref = max(first, key=lambda o: sum(abs(_ahead(o, x)) <= CLOCK_TOL_S for x in first))
    last, out = off[0][0], []
    for i, (t, o, c) in enumerate(off):
        if abs(_ahead(ref, o)) <= CLOCK_TOL_S:
            ref, last = o, t
            continue
        if _one_digit((t + ref) % 86400, c):
            continue
        later = [x for x in off[i + 1:] if not _one_digit((x[0] + o) % 86400, x[2])
                 or abs(_ahead(o, x[1])) <= CLOCK_TOL_S]
        if not later or abs(_ahead(o, later[0][1])) > CLOCK_TOL_S \
                or any(abs(_ahead(ref, x[1])) <= CLOCK_TOL_S for x in off[i + 1:i + 5]):
            continue
        if abs(_ahead(ref, o)) >= CLOCK_CUT_S \
                or ((ev[:, 0] > last) & (ev[:, 0] < t) & (ev[:, 2] >= p['cut_confirm_ratio'])).any():
            out.append((last, t, ref, o))
        ref, last = o, t
    return out


def _shows_clock(text, clock):
    """Whether a frame's text shows the time of day clock (seconds, give or take 2), one character of it misread,
    missing or extra: OCR reads CfgJIk2ftWA's "13:31:35" as "13231:35", a colon as a 2, which parse_clock does not
    take."""
    def edits(a, b):  # Levenshtein distance
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            row, prev = [i], row
            for j, y in enumerate(b, 1):
                row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (x != y)))
        return row[-1]
    runs = [re.sub(r'\D', '', line) for line in (text or '').splitlines()]
    for d in range(-2, 3):
        x = int(clock + d) % 86400
        want = f'{x // 3600:02d}{x // 60 % 60:02d}{x % 60:02d}'
        if any(edits(want, r[k:k + n]) <= 1 for r in runs for n in (5, 6, 7) for k in range(max(1, len(r) - n + 1))):
            return True
    return False


def refine_clock_cuts(video_id, sig, p=PARAMS):
    """[(start s, end s)] of each clock_changes change, read from the stamp to the second: the last second at the
    old offset and the first at the new one, found by halving the time between its two readings. Frames are read
    from the stream until CLOCK_FRAMES_S are left, then all of those at once to local files (a frame from the stream
    takes 8-25 s, one read locally 6 s; tesseract reads about half of them). A frame not read gives way to the next
    seconds; a reading of neither offset (a crossfade: 17E1tcf79Ew's 09:37:21 sped up to 10:55:31 over 4:32-4:35, read
    as 10:50:31 in between) counts as the new side for the first and the old for the second, so the cut takes in
    the whole change; with nothing read, the change is all between the readings."""
    changes = clock_changes(sig, p)
    if not changes:
        return []
    stream, cache, out = _stream(video_id), {}, []
    with tempfile.TemporaryDirectory() as tmp:
        frames = {}

        def text(t):
            if t not in cache:
                if t in frames:
                    with open(frames[t], 'rb') as f:
                        cache[t] = _png_text(f.read())
                else:
                    cache[t] = _frame_text(stream, t)
            return cache[t]

        def same(t, ref):  # the frame at t shows the clock at offset ref, misread or not
            c = parse_clock(text(t))
            return _shows_clock(text(t), t + ref) or c is not None and (
                abs(_ahead(ref, (c - t) % 86400)) <= CLOCK_TOL_S or _one_digit((t + ref) % 86400, c))

        def read(lo, hi, mid, refs):  # the first second of mid, mid + 1, mid - 1, … within (lo, hi) that shows a
            # clock: one of refs, else (None) one it reads (its offset)
            for x in [x for k in range(6) for x in (mid + k, mid - k) if lo < x < hi][1:]:
                if hit := next((r for r in refs if same(x, r)), None):
                    return x, hit
                if (c := parse_clock(text(x))) is not None:
                    return x, (c - x) % 86400
            return None, None

        def search(lo, hi, refs, is_left, until=1):  # the last second of (lo, hi) whose offset is_left, the first
            # one after it
            while hi - lo > until:
                at, o = read(lo, hi, (lo + hi) // 2, refs)
                if at is None:
                    break
                lo, hi = (at, hi) if is_left(o) else (lo, at)
            return lo, hi

        def change(lo, hi, old, new, depth=0):  # [(start, end)] of the change from old to new in (lo, hi)
            lo, _ = search(lo, hi, (old, new), lambda o: o == old)
            _, hi = search(lo, hi, (new, old), lambda o: o != new)
            # a third offset that holds between them is a recording of its own (uockmB2v4Mg: 34188 s, then 44871
            # for a while, then sped up to 44891 at 10:34-10:37): a change into it and one out of it
            at, o = read(lo, hi, (lo + hi) // 2, (old, new)) if hi - lo > 4 and depth < 3 else (None, None)
            if at is not None and o not in (old, new):
                _, o2 = read(at, hi, at + 2, (o,))
                if o2 == o:
                    return change(lo, at, old, o, depth + 1) + change(at, hi, o, new, depth + 1)
            return [(float(lo), float(hi))]

        for t0, t1, old, new in changes:
            lo, hi = search(int(t0), int(np.ceil(t1)), (old, new), lambda o, old=old: o == old, until=CLOCK_FRAMES_S)
            if hi - lo <= CLOCK_FRAMES_S:  # then each second of what is left, from local files
                _stream_ffmpeg(['ffmpeg', '-v', 'error', '-headers', stream[1], '-ss', str(lo), '-i', stream[0],
                                '-t', str(hi - lo + 1), '-vf', 'fps=1', '-start_number', str(lo),
                                os.path.join(tmp, f'{video_id}_%d.png')])
                frames = {t: x for t in range(lo, hi + 1)
                          if os.path.exists(x := os.path.join(tmp, f'{video_id}_{t}.png'))}
            out += change(lo, hi, old, new)
    return out


def clock_cuts(sig, p=PARAMS):
    """([(start s, end s)] to cut, [(start s, end s)] to note) where the time stamp changes (see clock_changes): what
    refine_clock_cuts read at analysis, else the time between the two readings. Of 20 reviewed videos refined, 16
    changes came to 1-3 s, 8 more to 9-61 s, and 4 found no frame to read (AeL2wYmPRvY: nothing read in 930-3120 s).
    A change not read to the second is cut at the one frame jump in it that stands out (four times
    cut_confirm_ratio, twice any other: CfgJIk2ftWA 230 at 2:58; not 17E1tcf79Ew's 35 at 4:47, 15 s after its
    crossfade), else left out whole when read to within CLOCK_SURE_S, else noted, not cut: an hour of footage is not
    left out on a guess, nor the 30 s between two readings (20 min of the approved footage of 106 reviewed videos;
    as it is, 11 s)."""
    read = 'clock_cuts' in sig
    if read:
        found = [tuple(x) for x in np.asarray(sig['clock_cuts'], float).reshape(-1, 2)]
    else:
        found = [(t0, t1) for t0, t1, _, _ in clock_changes(sig, p)]
    ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
    cuts, unsure = [], []
    for t0, t1 in found:
        r = ev[(ev[:, 0] > t0) & (ev[:, 0] < t1)]
        r = r[np.argsort(-r[:, 2])]
        if t1 - t0 > 3 and len(r) and r[0, 2] >= 4 * p['cut_confirm_ratio'] \
                and (len(r) == 1 or r[0, 2] >= 2 * r[1, 2]):
            cuts.append((float(r[0, 0]), float(r[0, 0])))
        elif read and t1 - t0 <= CLOCK_SURE_S:
            cuts.append((t0, t1))
        else:
            unsure.append((t0, t1))
    return cuts, unsure


def gps_track(video_id, duration, opening=None):
    """([(t, lat, lon)] read from a GPS overlay in the picture or None, [(t, clock seconds)] read from a time stamp
    in it, [(t, seconds since 2000)] from a time and date stamp to the minute: parse_stamp), all empty when the
    first frames show none, and why the stream could not be read (else None). Frames come from the 720p stream (the
    240p copy is too small to read), so only a few are fetched."""
    if not shutil.which('tesseract') or not duration:
        return None, [], [], None
    # ... or the opening's frames, read by EasyOCR (opening_texts), show coordinates the probes missed
    # (aEIGIgrxOgM; user, 2026-10-20: "this should be done for all videos where coordinates are available")
    seen = any(parse_gps(' '.join(x)) for x in (opening or {}).values())
    try:
        # asked again after a while when the opening shows coordinates: YouTube's "Sign in to confirm you're not a
        # bot" for the stream lost the track of 96 of 226 such videos of g4shf's refresh on wsl5090b, which then
        # went by its description (dg7ejD2tVGM: Cairnryan for a drive into Stranraer; user, 2026-11-23)
        for wait in GPS_STREAM_WAITS if seen else ():
            try:
                stream = hd_stream(video_id, None)
                break
            except (RuntimeError, KeyError, ValueError) as e:
                print(f'  GPS overlay: no stream ({str(e)[:80]}), asking again in {wait} s', flush=True)
                time.sleep(wait)
        else:
            stream = hd_stream(video_id, None)
        # (the probes gps_probe read at the triage, when it did)
        texts = _PROBED.pop(video_id, None) or [(t, _overlay_text(stream, t)) for t in GPS_PROBE_S if t < duration]
        if not seen and not any(parse_gps(x) or parse_clock(x) or parse_stamp(x) for _, x in texts):
            return None, [], [], None
        # at most ~200 frames: a 3-hour road trip read every 30 s printed nothing for 45 min and was stopped as
        # stuck (1D9hw6ob380); a line every 50 frames shows it is going
        every = max(GPS_EVERY_S, int(duration / 200))
        times = [t for t in range(GPS_EVERY_S * 4, int(duration), every) if t not in GPS_PROBE_S]
        for k, t in enumerate(times, 1):
            texts.append((t, _overlay_text(stream, t)))
            if k % 50 == 0:
                print(f'  reading the overlay: {k} of {len(times)} frames', flush=True)
    # (BotCheck too: the signals are kept, and reread_overlay asks again before the video is proposed)
    except (RuntimeError, subprocess.TimeoutExpired, KeyError, ValueError) as e:
        print(f'  GPS overlay not read: {e}', flush=True)
        return None, [], [], str(e)[-160:] or type(e).__name__
    texts.sort()
    clock = [(t, c) for t, x in texts if (c := parse_clock(x)) is not None]
    stamp = [(t, c) for t, x in texts if (c := parse_stamp(x)) is not None]
    track = [(t, *xy) for t, x in texts if (xy := parse_gps(x))]
    # a misread digit puts a point far off: keep every stretch of the drive, misread copies left out (not only the
    # points a car could have driven to from the one most others agree with: that dropped the later drives of a
    # video joined from several, xowRRb32D2k's Pugachyov part; JyHYb3g7wxs began with 29.26695 for 49.26695)
    kept = gps_stretches(track, clean=False)
    return (kept if len(kept) >= 2 else None), clock, stamp, None


GPS_STREAM_WAITS = (60, 300)  # see gps_track


def overlay_signals(video_id, sig, duration, opening=None):
    """sig's 'gps', 'clock', 'clock_cuts' and 'stamp' from the overlay in the picture (gps_track), when it has one,
    and 'overlay': whether it was read ('read', 'none' or 'failed: why'; see reread_overlay)."""
    gps, clock, stamp, failed = gps_track(video_id, duration, opening)
    sig['overlay'] = np.array(f'failed: {failed}' if failed else 'read' if gps or clock or stamp else 'none')
    if gps or (gps := ocr_gps(sig)):
        sig['gps'] = np.array(gps, float)
        print(f'  GPS overlay: {len(gps)} positions', flush=True)
    if clock:
        sig['clock'] = np.array(clock, float)
        if cuts := refine_clock_cuts(video_id, sig):  # see clock_cuts
            sig['clock_cuts'] = np.array(cuts, float)
    if stamp:
        sig['stamp'] = np.array(stamp, float)


# ... only from readings that mark a hemisphere or a latitude (a road sign's or a shop's numbers parse as coordinates
# too: "01/704504 01/704524", phone numbers on streetslebanon's shops), and at least this many positions
GPS_MARKED = re.compile(r'(?<![A-Za-z])[NSEW]\s*[:.]?\s*\d|(?i:\blat)')
OCR_GPS_MIN = 5


def ocr_gps(sig):
    """[(t, lat, lon)] of a GPS overlay as EasyOCR read it with the road signs, the head of the video or its opening
    (signs, head_signs, screen_text), else None: tesseract, which gps_track reads it with, makes nothing of some
    overlays' small text (k8RLv-8fo98, "N47.354720 E9.640152" read by EasyOCR all through: proposed as Götzis by its
    road signs; user, 2026-11-25)."""
    track = set()
    for key in ('signs', 'head_signs', 'screen_text'):
        if key in sig:
            track |= {(float(t), *xy) for t, x in json.loads(str(sig[key])).items()
                      if GPS_MARKED.search(' '.join(x)) and (xy := parse_gps(' '.join(x)))}
    kept = gps_stretches(sorted(track), clean=False)
    return kept if len(kept) >= OCR_GPS_MIN else None


def _overlay_text(stream, t):
    """_frame_text, '' for a frame that times out twice: one slow frame loses only itself, not the whole track."""
    try:
        return _frame_text(stream, t)
    except subprocess.TimeoutExpired:
        return ''


_STREAMS = {}  # video id -> (time, (url, headers)): one request for the steps reading its 720p stream
STREAM_REUSE_S = 3600  # YouTube's stream addresses last about 6 h


def _stream(video_id):
    """(url, HTTP headers) of the video's 720p stream: YouTube refuses it (403) without the headers yt-dlp asked
    for it with. Asked once per STREAM_REUSE_S: the opening, the GPS overlay, maps, captions and the rear camera
    each asked YouTube again (more requests, more "Sign in to confirm you're not a bot")."""
    if (got := _STREAMS.get(video_id)) and time.time() - got[0] < STREAM_REUSE_S:
        return got[1]
    try:
        if asked_here():
            raise BotCheck('YouTube asked this machine to sign in')
        got = _stream_ask(video_id)
    except BotCheck:  # the 720p copy through a helper, read as a file
        got = (_stream_file(video_id), '')
    _STREAMS[video_id] = (time.time(), got)
    return _STREAMS[video_id][1]


_STREAM_FILES = {}  # video id: folder of _stream_file's copy, deleted by hd_done


def _stream_file(video_id):
    """The whole 720p video fetched through a helper (_yt_dlp_elsewhere), for the steps that read the stream when
    YouTube asks this machine to sign in: a helper's stream address works only from the helper (its IP address is in
    it). BotCheck when no helper can."""
    if (path := hd_file(video_id, None)):
        return path
    if video_id not in _STREAM_FILES:  # (setdefault made a new empty folder on every call)
        _STREAM_FILES[video_id] = tempfile.mkdtemp(prefix=HELPED_PREFIX)
    d = _STREAM_FILES[video_id]
    _yt_dlp('-q', '-f', 'bv*[height<=720][ext=mp4]/bv*[height<=720]', '-o', os.path.join(d, 'v.%(ext)s'),
            _url(video_id), timeout=2 * WHOLE_DOWNLOAD_S)
    return next(os.path.join(d, n) for n in os.listdir(d) if n.startswith('v.'))


def _stream_ask(video_id):
    # an https stream first: ffmpeg seeks an HLS playlist slowly, past its timeout (lin5080 got only format 609 for
    # Ejsknub-vjQ on 2026-11-13, an hour after mini and the workers got https ones); here only (helpers=False): a
    # stream address from a helper works only from the helper
    m = json.loads(_yt_dlp('-j', '-f', 'bv*[height<=720][ext=mp4][protocol=https]/bv*[height<=720][protocol=https]/'
                                       'bv*[height<=720][ext=mp4]/bv*[height<=720]', _url(video_id), helpers=False))
    return m['url'], ''.join(f'{k}: {v}\r\n' for k, v in (m.get('http_headers') or {}).items())


# a caption on an opening montage that says what it is (hv7ZXPUOeZ0: "Video Highlights" over 0-22 s; OCR reads it
# rough, "Higheg ht", so a part of the word does)
# ... or "Scenes from the Drive" over MilesofAmbience's openings (TzRtc0j1sz8 until 0:30)
# Read text box by text box (at most 6 words, letters and digits only): a word on a sign or in a sentence is no
# caption ("Highland Av", "trailers", "...which highlights how traffic"). On the openings of all 79,176 mapping videos
# (EasyOCR, 2026-10-22) a search of the whole frame's text flagged 1,874, this 1,686 with ~60 fewer false ones and
# OCR's misreads kept ("higheight scenes", "inthis", "coming upnext", "In this" and "video.." as two boxes)
MONTAGE_CAPTION = re.compile(r'^(?:\w+ ){0,2}(?:highl(?!and)\w*|high\w{0,2}ght\w*)|^(?:see |e)?in ?th[i1]s(?: \w+)?$|'
                             r'^this video$|^coming ?up|'
                             # ... or "Up Next" in a corner (VI_BelZyrAE's channel, Thailand008, until its drive
                             # starts; EasyOCR reads "UpIext", "Up Iext", "UeIlext"): in the openings read so far, only
                             # that channel's (user, 2026-10-23)
                             r'^up ?next\b|^u[pe] ?[il1]{0,2}[nl]?ext$|'
                             r'^(?:\w+ ){0,2}previews?$|^scenes? from the drive|'
                             r'^sneak peek|^(?:official )?trailer$|^teaser$|^recap$|^best moments$|'
                             # "In Today's Journey:" over ScenicIrelandDrives' openings (3md85O_bJxc to 0:30; user,
                             # 2026-10-26), OCR's "Today'$" too
                             r'^in today ?s? (?:journey|drive|trip|ride|video|episode)')


def caption_hit(texts):
    """Whether one of the texts read in a frame (EasyOCR's boxes, or tesseract's lines) is a montage's caption."""
    return any(len(c.split()) <= 6 and MONTAGE_CAPTION.search(c)
               for c in (re.sub(r'[^a-z0-9 ]+', '', x.lower()).strip() for x in texts))


def montage_label(video_id, end, frames=4):
    """Whether OCR reads a highlights caption in the montage that montage_end puts before `end` seconds."""
    try:
        stream = hd_stream(video_id, end)
        return any(caption_hit(_frame_text(stream, float(t)).splitlines())
                   for t in np.linspace(1.5, max(end - 1.5, 2), frames))
    except (RuntimeError, subprocess.TimeoutExpired, KeyError, ValueError) as e:
        print(f'  montage caption not read: {e}', flush=True)
        return False


# the opening read every this many seconds, at most this far in ("Coming Up Next" over 3:41 of i2NS-u3bqqM, 2026-10-22)
CAPTION_STEP_S, CAPTION_MAX_S = 5, 360
CAPTION_FIRST_S = 30  # no caption read by then: none (PF094oAMKvU's misses its first frames, read at 0:33)
# the corners where a caption sits, small (_DpauJdKxV0: "In this video..." in italics at the bottom left, which a
# read of the whole frame misses over a busy street): each read alone, enlarged, its white letters black on white
CAPTION_CORNERS = ('iw*0.25:ih*0.12:0:ih*0.86', 'iw*0.25:ih*0.12:iw*0.75:ih*0.86', 'iw*0.25:ih*0.12:0:ih*0.02',
                   'iw*0.25:ih*0.12:iw*0.75:ih*0.02')


def _caption_text(stream, t):
    """_frame_text of the frame at t plus what tesseract reads in each of CAPTION_CORNERS."""
    url, headers = stream
    png = _stream_ffmpeg(['ffmpeg', '-v', 'error', '-headers', headers, '-ss', str(t), '-i', url, '-frames:v', '1',
                          '-f', 'image2pipe', '-vcodec', 'png', '-']).stdout
    if not png:
        return ''
    text = subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '11'], input=png, capture_output=True,
                          timeout=120).stdout.decode(errors='ignore')
    for crop in CAPTION_CORNERS:
        img = subprocess.run(['ffmpeg', '-v', 'error', '-i', '-', '-vf',
                              f"crop={crop},scale=iw*4:-2,format=gray,lut=y='if(gt(val\\,200)\\,0\\,255)'",
                              '-f', 'image2pipe', '-vcodec', 'png', '-'], input=png, capture_output=True,
                             timeout=60).stdout
        if img:
            text += '\n' + subprocess.run(['tesseract', 'stdin', 'stdout', '--psm', '7'], input=img,
                                          capture_output=True, timeout=60).stdout.decode(errors='ignore')
    return text


# EasyOCR, in an environment of its own (its packages clash with this one's): text over video, which tesseract
# reads badly ("CAPITAL OF CALIFORNIA / Sacramento" in QcYf2VZqS-Y: tesseract nothing, EasyOCR both at 0:26)
OCR_PYTHON = next((x for x in (os.path.expanduser('~/ocr-venv/bin/python'),
                               os.path.expanduser('~/micromamba/envs/ocr/bin/python')) if os.path.exists(x)), None)
# ... in a process of its own that stays, like CLIP's (SCENE_SERVER): a JSON line of image paths in, a line of
# their texts out; the opening, more of it for a caption and a drive's road signs share its model
OCR_SERVER = """
import json, sys, easyocr, torch
reader = easyocr.Reader(['en'], gpu=torch.cuda.is_available(), verbose=False)
for line in sys.stdin:
    q = json.loads(line)
    if isinstance(q, dict):  # with where each text is in the picture: [x, y, text, confidence]
        print(json.dumps([[[float(sum(c[0] for c in b) / 4), float(sum(c[1] for c in b) / 4), t, float(conf)]
                           for b, t, conf in reader.readtext(p)] for p in q['boxes']]), flush=True)
    else:
        print(json.dumps([[text for _, text, conf in reader.readtext(p) if conf >= 0.4] for p in q]), flush=True)
"""
_OCR = {'lock': threading.Lock()}


OCR_LOG = os.path.join(tempfile.gettempdir(), 'crowd_ocr.log')


def _ocr_stop():
    """End the OCR_SERVER process (started again on its next use), its GPU memory freed for another model."""
    with _OCR['lock']:
        if (proc := _OCR.get('proc')) is not None and proc.poll() is None:
            proc.kill()
            proc.wait()


def _ocr_run(paths, boxes=False):
    """[[texts]] EasyOCR reads in each image file (OCR_SERVER, started on first use), None when it fails; boxes:
    [[x, y, text, confidence]] each, with the middle of each text in the picture. Out of GPU memory: tried once
    more (gpu_wait)."""
    if not paths or not OCR_PYTHON:
        return None
    since = _log_size(OCR_LOG)
    out = _ocr_ask(paths, boxes)
    if out is None and _server_oom(OCR_LOG, since) and gpu_wait('EasyOCR'):
        out = _ocr_ask(paths, boxes)
    return out


def _ocr_ask(paths, boxes):
    with _OCR['lock']:
        proc = _OCR.get('proc')
        if proc is None or proc.poll() is not None:
            log = open(OCR_LOG, 'a')
            proc = _OCR['proc'] = subprocess.Popen([OCR_PYTHON, '-c', OCR_SERVER], stdin=subprocess.PIPE,
                                                   stdout=subprocess.PIPE, stderr=log, text=True)
        try:
            proc.stdin.write(json.dumps({'boxes': list(paths)} if boxes else list(paths)) + '\n')
            proc.stdin.flush()
            out = json.loads(proc.stdout.readline() or 'null')
        except (OSError, ValueError):
            out = None
        if not isinstance(out, list) or len(out) != len(paths):
            proc.kill()  # started afresh next time
            return None
        return out


# a dashcam switching to its rear camera for a few seconds, its caption saying so at the bottom left (drivetuber's
# DDPAI Z50: "DDPAI Z50 Rear" for "DDPAI Z50 4K"; user, 2026-10-22: l7fnWSPOLfg 17:00-17:09, 22% of that video): read
# every REAR_STEP_S on the 720p video when the opening's text names such a camera, or the batch had rear views before
REAR_HINT = re.compile(r'\bDDPAI\b|\b[Rr]ear\b')
REAR_WORD = re.compile(r'\b[rR][eE][aA][rRtT]\b')
REAR_MARK, REAR_STEP_S = 'rear_camera.mark', 2


def rear_camera(video_id):
    """[[start s, end s]] where the caption at the bottom left says "Rear" (the first line: x 0-32%, y 90.5-95.5%
    of the picture, white text read black on white), None when not read."""
    if not shutil.which('tesseract'):
        return None
    w = tempfile.mkdtemp(prefix='crowd_rear_')
    try:
        if not (path := hd_file(video_id, None)):  # the analysis' 720p copy (see HD), else fetched here
            _yt_dlp('-q', '-f', 'bv*[height<=720][ext=mp4]/bv*[height<=720]', '-o', os.path.join(w, 'v.%(ext)s'),
                    _url(video_id), timeout=2 * WHOLE_DOWNLOAD_S)
            path = next(os.path.join(w, n) for n in os.listdir(w) if n.startswith('v.'))
        subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf',
                        f"fps=1/{REAR_STEP_S},crop=iw*0.32:ih*0.05:0:ih*0.905,scale=-2:120,format=gray,"
                        "lut=y='if(gt(val\\,170)\\,0\\,255)'", os.path.join(w, 'c%06d.png')],
                       capture_output=True, timeout=4 * 3600)
        if path.startswith(w):
            os.remove(path)
        shots = sorted(n for n in os.listdir(w) if n.startswith('c'))

        def read(n):
            return bool(REAR_WORD.search(subprocess.run(['tesseract', os.path.join(w, n), 'stdout', '--psm', '7'],
                                                        capture_output=True, text=True, timeout=60).stdout))
        with ThreadPoolExecutor(8) as pool:
            rear = list(pool.map(read, shots))
        runs, start = [], None
        for k, r in enumerate(rear + [False]):
            if r and start is None:
                start = k * REAR_STEP_S
            elif not r and start is not None:
                runs.append([max(0.0, start - REAR_STEP_S / 2 - 1), k * REAR_STEP_S - REAR_STEP_S / 2 + 1])
                start = None
        print(f'  rear camera: {len(runs)} stretches', flush=True)
        return runs
    except BotCheck:
        raise
    except (RuntimeError, StopIteration, OSError, subprocess.TimeoutExpired) as e:
        print(f'  rear camera not read: {e}', flush=True)
        return None
    finally:
        shutil.rmtree(w, ignore_errors=True)


def reread_opening(video_id, sig_path, out_dir):
    """Read a video's opening again when the analysis could not (its stream refused: an empty screen_text; 3,288 of
    20,806 analyses by 2026-11-12), and keep it in the signals: a town's label at 0:10 was missed so (UwG1QMxwIIs,
    zgHc0ElFQvs; user, 2026-11-09). Signals of before screen_text are left as they are."""
    with np.load(sig_path) as z:
        if 'screen_text' not in z.files or json.loads(str(z['screen_text'])):
            return
        sig = {k: z[k] for k in z.files}
    texts = opening_texts(video_id, keep_dir=os.path.join(out_dir, f'{video_id}_open.tmp'))
    if texts:
        sig['screen_text'] = np.array(json.dumps({f'{t:.0f}': x for t, x in texts.items()}))
        np.savez_compressed(sig_path, **sig)


def reread_overlay(video_id, sig_path, meta, light=False):
    """Read a video's overlay (GPS, time stamp: overlay_signals) again before it is proposed when the analysis could
    not (its stream refused) or, on a light channel (LIGHT_CHANNELS), when the signals were saved before its overlay
    was read (2026-12-05): passeios_no_rio_com_uber's dashcam prints its position and clock, but 232 of its videos
    were proposed without them and 34 more lost them to "YouTube asked this machine to sign in" (iTdJ0szG_MQ;
    user, 2026-12-08: "gps was not used for localities ... timestamps were not used to detect jumps"). BotCheck when
    YouTube still asks to sign in: the run stops, and the next one asks again."""
    with np.load(sig_path) as z:
        done = str(z['overlay']) if 'overlay' in z.files else ''
        if done in ('read', 'none') or (not done and not (light and 'gps' not in z.files and 'clock' not in z.files)):
            return
        sig = {k: z[k] for k in z.files}
    for k in ('gps', 'clock', 'clock_cuts', 'stamp'):
        sig.pop(k, None)
    overlay_signals(video_id, sig, (meta or {}).get('duration') or len(sig['motion']) / FPS)
    np.savez_compressed(sig_path + '.tmp.npz', **sig)
    os.replace(sig_path + '.tmp.npz', sig_path)
    if 'sign in' in str(sig['overlay']):
        raise BotCheck('YouTube asked this machine to sign in (the GPS overlay)')


def opening_texts(video_id, start=1, upto=61, step=None, keep_dir=None):
    """{second: [texts]} EasyOCR reads in the frames of the video's 720p stream every `step` (CAPTION_STEP_S)
    seconds from `start` to `upto`; None without the OCR environment or the stream. keep_dir: the frames with text
    kept there as SECOND.png (for screen_locality's sign check)."""
    if not OCR_PYTHON:
        return None
    step = step or CAPTION_STEP_S
    work_dir = tempfile.mkdtemp(prefix='crowd_ocr_')
    try:
        url, headers = hd_stream(video_id, upto + 1)

        def grab(t):
            shot = os.path.join(work_dir, f'{t:.0f}.png')
            _stream_ffmpeg(['ffmpeg', '-v', 'error', '-y', '-headers', headers, '-ss', f'{t:.1f}', '-i', url,
                            '-frames:v', '1', shot])
            return (float(t), shot) if os.path.exists(shot) else None
        with ThreadPoolExecutor(3) as pool:  # the frames side by side from the stream (3: YouTube is slow at times)
            shots = [x for x in pool.map(grab, np.arange(start, upto, step)) if x]
        if not shots and start < 2:
            # no frame from the stream: the opening downloaded, its frames taken from the file (the openings of
            # Ejsknub-vjQ and RYIUjdOlMXw, j_drives, were lost so, and with them the maps of their routes; user,
            # 2026-11-13: "map on this frame shows route")
            print('  opening: no frame from the stream, downloading it', flush=True)
            _yt_dlp('-q', '-f', 'bv*[height<=720][ext=mp4]/bv*[height<=720]', '--download-sections',
                    f'*0-{upto + 1:.0f}', '-o', os.path.join(work_dir, 'open.%(ext)s'), _url(video_id), timeout=600)
            clip = next(os.path.join(work_dir, n) for n in os.listdir(work_dir) if n.startswith('open.'))
            for t in np.arange(start, upto, step):
                shot = os.path.join(work_dir, f'{t:.0f}.png')
                subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{t:.1f}', '-i', clip, '-frames:v', '1', shot],
                               capture_output=True, timeout=120, check=False)
                if os.path.exists(shot):
                    shots.append((float(t), shot))
        if not shots:
            print('  opening not read: no frame', flush=True)
            return None
        lines = _ocr_run([x for _, x in shots])
        if lines is None:
            print('  EasyOCR failed', flush=True)
            return None
        if keep_dir:
            os.makedirs(keep_dir, exist_ok=True)
            for (t, shot), texts in zip(shots, lines):
                if texts:
                    shutil.move(shot, os.path.join(keep_dir, f'{t:.0f}.png'))
        return {t: texts for (t, _), texts in zip(shots, lines)}
    except (RuntimeError, subprocess.TimeoutExpired, KeyError, ValueError, StopIteration) as e:
        print(f'  opening not read: {e or type(e).__name__}', flush=True)
        return None
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# road signs read every this many seconds of a drive between towns (every SIGN_STEP_LONG_S over 2 hours): a town's
# sign is readable for half a second at town speed ("Trer" at 12:59.5 in iTzKa42lapA, nothing at 12:59.0 or 13:00.0;
# user, 2026-10-19: city border signs are easy to read in rich countries)
SIGN_STEP_S, SIGN_STEP_LONG_S = 0.5, 1.0
SIGN_OVERLAY_S = 3  # a town's name read this long in a row is text over the video
SIGN_FUZZY = 0.85  # a word read this alike a town's one-word name (and starting the same) is it: "Trer" is Trier
# a speed limit read with no other text: a town sign may stand under it, read in no frame of the SIGN_STEP_S grid, so
# the frames SIGN_DENSE_S around it are read every SIGN_DENSE_STEP_S (TP4rTpAxhRw: "60" at 3:54.5 and 3:55.0, the
# "Bad Ragaz" under it readable only 3:54.9-3:55.4; user, 2026-12-01: "sign of entering city"); ~8 a video
SIGN_DENSE_S, SIGN_DENSE_STEP_S = 0.4, 0.1


@lru_cache(maxsize=None)
def ocr_gpu():
    """Whether the OCR environment has a GPU: a CPU takes ~2 s a frame, hours for a drive read every 3 s."""
    return bool(OCR_PYTHON) and subprocess.run(
        [OCR_PYTHON, '-c', 'import torch; print(torch.cuda.is_available())'], capture_output=True, text=True,
        timeout=300).stdout.strip() == 'True'


def read_signs(video_id, step=None, duration=None):
    """{second: [texts]} EasyOCR reads on the 720p video every `step` seconds, for the road signs of a drive
    between towns ("Yale University" at 95:06 and "Welcome to the City of New Haven" at 97:15 in OkEXG95VyKk, where
    the reviewer's New Haven starts; user, 2026-10-18: "reading traffic signs ... could have helped"). None without
    the OCR environment on a GPU, or when the video is not read."""
    if not ocr_gpu():
        return None
    step = step or (SIGN_STEP_S if (duration or 0) <= 7200 else SIGN_STEP_LONG_S)
    work_dir = tempfile.mkdtemp(prefix='crowd_signs_')
    try:
        if not (path := hd_file(video_id, None)):  # the analysis' 720p copy (see HD), else fetched here
            _yt_dlp('-q', '-f', 'bv*[height<=720][ext=mp4]/bv*[height<=720]', '-o',
                    os.path.join(work_dir, 'v.%(ext)s'), _url(video_id), timeout=2 * WHOLE_DOWNLOAD_S)
            path = next(os.path.join(work_dir, n) for n in os.listdir(work_dir) if n.startswith('v.'))
        subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-vf', f'fps=1/{step}', '-q:v', '3',
                        os.path.join(work_dir, 's%05d.jpg')], capture_output=True, timeout=4 * 3600)
        shots = sorted(n for n in os.listdir(work_dir) if n.startswith('s'))
        lines = _ocr_run([os.path.join(work_dir, n) for n in shots])
        if lines is None:
            print('  signs not read: EasyOCR failed', flush=True)
            return None
        read = {k * step: texts for k, texts in enumerate(lines) if texts}
        n = round(SIGN_DENSE_S / SIGN_DENSE_STEP_S)
        dense = sorted({round(t + d * SIGN_DENSE_STEP_S, 1) for t, texts in read.items()
                        if all(SIGN_SPEED.match(x) for x in texts) for d in range(-n, n + 1)}
                       - {round(t, 1) for t in read})
        dense = [t for t in dense if t >= 0]
        for t in dense:
            subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{t:.1f}', '-i', path, '-frames:v', '1', '-q:v', '3',
                            os.path.join(work_dir, f'd{t:09.1f}.jpg')], capture_output=True, timeout=120)
        dense = [t for t in dense if os.path.exists(os.path.join(work_dir, f'd{t:09.1f}.jpg'))]
        if dense and (more := _ocr_run([os.path.join(work_dir, f'd{t:09.1f}.jpg') for t in dense])):
            read.update({t: texts for t, texts in zip(dense, more) if texts})
        print(f'  signs read in {len(shots)} frames (+{len(dense)} around speed limits)', flush=True)
        return dict(sorted(read.items()))
    except BotCheck:
        raise
    except (RuntimeError, StopIteration, OSError, subprocess.TimeoutExpired, ValueError) as e:
        print(f'  signs not read: {e}', flush=True)
        return None
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


# the first minutes of a drive in one town read for its own sign (REvZ1XO105E: off the motorway into Briedel, its
# sign at 5:05, the reviewer's start 4:50; user, 2026-10-20: "show the town sign hint ... with a button to start
# segment of locality there"): on 151 reviewed drives in towns of up to SIGN_HEAD_POP a sign naming the town after a
# start YOLO sees as rural or highway was nearer the reviewer's start 10 times, farther 6 (the name on a shop or a
# direction sign in town), so a hint with the sign's frame and a button, no cut. The first SIGN_HEAD_S (at most half)
SIGN_HEAD_S, SIGN_HEAD_POP = 600, 50000
# a sign giving the town's distance: further than this, the town is still ahead (njJZB0I801I: "Konjic 55 km" at 3:53
# of a drive from Sarajevo); nearer, it starts about that far on at SIGN_KMH (KC1ZKnUY5PU: "St Hippolyte du Fort 2"
# at 1:08, approved from 2:46; user, 2026-10-22). Of 12 such signs on reviewed videos the speed to the approved
# start was 31-105 km/h, median 67
SIGN_AHEAD_KM, SIGN_KMH = 5, 60
SIGN_DISTANCE = re.compile(r'\s*(\d{1,3}(?:[.,]\d)?)\s*(km|m)?\s*', re.I)


def head_signs(video_id, duration, keep_dir):
    """{second: [texts]} EasyOCR reads every SIGN_STEP_S of the first SIGN_HEAD_S (at most half the video) of the
    720p video, its frames with text kept in keep_dir as SECOND.jpg (for town_sign_hint). None without the OCR
    environment on a GPU, or when not read."""
    if not duration or not ocr_gpu():
        return None
    upto = min(SIGN_HEAD_S, duration / 2)
    os.makedirs(keep_dir, exist_ok=True)
    try:
        if not (path := hd_file(video_id, upto)):  # the analysis' 720p copy (see HD), else fetched here
            _yt_dlp('-q', '-f', 'bv*[height<=720][ext=mp4]/bv*[height<=720]', '--download-sections',
                    f'*0-{upto:.0f}', '-o', os.path.join(keep_dir, 'v.%(ext)s'), _url(video_id),
                    timeout=2 * CLIP_TIMEOUT_S)
            path = next(os.path.join(keep_dir, n) for n in os.listdir(keep_dir) if n.startswith('v.'))
        subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-t', f'{upto:.0f}', '-vf', f'fps=1/{SIGN_STEP_S}',
                        '-q:v', '3', os.path.join(keep_dir, 's%05d.jpg')], capture_output=True, timeout=3600)
        if path.startswith(keep_dir):
            os.remove(path)
        shots = sorted(n for n in os.listdir(keep_dir) if n.startswith('s'))
        lines = _ocr_run([os.path.join(keep_dir, n) for n in shots])
        if lines is None:
            print('  first minutes not read: EasyOCR failed', flush=True)
            return None
        read = {}
        for k, (n, texts) in enumerate(zip(shots, lines)):
            if texts:
                read[k * SIGN_STEP_S] = texts
                os.replace(os.path.join(keep_dir, n), os.path.join(keep_dir, f'{k * SIGN_STEP_S:.1f}.jpg'))
            else:
                os.remove(os.path.join(keep_dir, n))
        return read
    except BotCheck:
        raise
    except (RuntimeError, StopIteration, OSError, subprocess.TimeoutExpired, ValueError) as e:
        print(f'  first minutes not read: {e}', flush=True)
        return None


# a map of the drive in the opening (OkEXG95VyKk at 0:06: Google My Maps, Newport to New York along I-95; user,
# 2026-10-19: "map at Time: 0:06 helps to also understand the exact route that was taken"): the opening frame with
# MAP_LABELS or more texts, its texts with their places in the picture and the route, the longest line of one strong
# colour, in order along it. Where those texts are on the map (map_route) makes the line the drive's route
MAP_LABELS = 15
MAP_FIT_LABELS, MAP_FIT_PX = 6, 12  # a map's fit: this many labels within this many pixels of their place
ROUTE_GAP_PX = 48  # see route_line


def route_line(img):
    """[(x, y)] the longest line of one strong colour in a picture, end to end along it (every 6th pixel), else [].
    Its pieces count as one line across gaps of up to ROUTE_GAP_PX: a route the map's stop markers or its time label
    break (d0euWDDFVUY's Google Maps route at its end, 40:16; user, 2026-11-04)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    best = None
    join = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ROUTE_GAP_PX, ROUTE_GAP_PX))
    for h0 in range(0, 180, 6):
        mask = ((((hsv[:, :, 0].astype(int) - h0) % 180) < 8) & (hsv[:, :, 1] > 140) & (hsv[:, :, 2] > 90))
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), join), 8)
        for i in range(1, n):
            span = float(np.hypot(st[i, 2], st[i, 3])) - ROUTE_GAP_PX
            if span > (best[0] if best else 0) and (part := (lab == i) & mask).sum() > 500:
                best = (span, part)
    if best is None or best[0] < 0.25 * float(np.hypot(*img.shape[:2])):
        return []
    ys, xs = np.nonzero(best[1])
    cells = np.unique(np.c_[xs // 6, ys // 6], axis=0)
    idx = {tuple(c): k for k, c in enumerate(cells)}

    def far(k0):  # steps along the line from cell k0 to every cell, over a gap to the nearest piece not reached yet
        d = np.full(len(cells), -1)
        d[k0], todo = 0, [k0]
        while True:
            for k in todo:
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        j = idx.get((cells[k][0] + dx, cells[k][1] + dy))
                        if j is not None and d[j] < 0:
                            d[j] = d[k] + 1
                            todo.append(j)
            seen, rest = np.flatnonzero(d >= 0), np.flatnonzero(d < 0)
            if not len(rest):
                return d
            gap = np.hypot(*(cells[seen][:, None, :] - cells[rest][None, :, :]).transpose(2, 0, 1))
            k, j = np.unravel_index(np.argmin(gap), gap.shape)
            if gap[k, j] * 6 > ROUTE_GAP_PX:
                return d
            d[rest[j]], todo = d[seen[k]] + int(np.ceil(gap[k, j])), [rest[j]]
    d = far(int(np.argmax(far(0))))
    return [(int(x) * 6 + 3, int(y) * 6 + 3) for x, y in cells[np.argsort(d)][d[np.argsort(d)] >= 0]]


def map_frame(video_id, texts, keep_dir=None):
    """(labels [[x, y, text, confidence]], route line [[x, y]]) of a map in the opening (texts: opening_texts), else
    None. keep_dir: where opening_texts kept the frames with text (the map's is taken from there, not the stream)."""
    if not texts:
        return None
    t, most = max(texts.items(), key=lambda kv: len(kv[1]))
    if len(most) < MAP_LABELS:
        return None
    work_dir = tempfile.mkdtemp(prefix='crowd_map_')
    try:
        shot = os.path.join(work_dir, 'map.png')
        if keep_dir and os.path.exists(kept := os.path.join(keep_dir, f'{t:.0f}.png')):
            shutil.copy(kept, shot)
        else:
            url, headers = _stream(video_id)
            _stream_ffmpeg(['ffmpeg', '-v', 'error', '-y', '-headers', headers, '-ss', f'{t:.1f}', '-i', url,
                            '-frames:v', '1', shot])
        img = cv2.imread(shot)
        line = route_line(img) if img is not None else []
        labels = (_ocr_run([shot], boxes=True) or [None])[0] if line else None
        if not labels:
            return None
        print(f'  a map at {t:.0f}s: {len(labels)} labels, a route of {len(line)} points', flush=True)
        return labels, line
    except (RuntimeError, subprocess.TimeoutExpired, KeyError, ValueError) as e:
        print(f'  map not read: {e}', flush=True)
        return None
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def map_route(sig, df):
    """[(lat, lon)] along the route of the map in a video's signals (map_frame): its labels placed at the mapping's
    localities or OpenStreetMap's places of their names in df's countries, a north-up Mercator map fitted to the
    places most labels agree with (two fix it: namesakes far off drop out); None without a map or a fit."""
    if 'map_labels' not in sig or 'map_line' not in sig:
        return None
    labels = [x for x in json.loads(str(sig['map_labels'])) if x[3] >= 0.5 and len(x[2]) >= 4
              and not x[2][:1].isdigit()][:40]
    line = np.asarray(sig['map_line'], float).reshape(-1, 2)
    codes = tuple(sorted({c for c in (common.get_iso2_country_code(common.correct_country(x))
                                      for x in df['country'].dropna().unique()) if c}))
    by_name = {}
    for r in df.itertuples():
        by_name.setdefault(_name_key(r.locality), []).append((float(r.lat), float(r.lon)))
    cand = []
    for x, y, t, _ in labels:
        opts = list(by_name.get(_name_key(t), []))
        if (h := _osm_place(t, codes)) and h[7] in ('city', 'town', 'village', 'suburb', 'hamlet'):
            opts.append((h[4], h[5]))
        cand += [(x, y, la, lo, t) for la, lo in opts]
    if len({c[4] for c in cand}) < MAP_FIT_LABELS or len(line) < 2:
        return None
    c = np.array([x[:4] for x in cand], float)
    px, py, mx = c[:, 0], c[:, 1], np.radians(c[:, 3])
    my = np.log(np.tan(np.pi / 4 + np.radians(c[:, 2]) / 2))
    rng, best = np.random.default_rng(0), (0, None)
    for _ in range(4000):
        i, j = rng.choice(len(c), 2, replace=False)
        if cand[i][4] == cand[j][4] or mx[i] == mx[j] or (sx := (px[i] - px[j]) / (mx[i] - mx[j])) <= 0:
            continue
        fit = (sx, px[i] - sx * mx[i], py[i] + sx * my[i])
        near = np.hypot(fit[0] * mx + fit[1] - px, -fit[0] * my + fit[2] - py) < MAP_FIT_PX
        if (n := len({cand[k][4] for k in np.flatnonzero(near)})) > best[0]:
            best = (n, near)
    if best[0] < MAP_FIT_LABELS:
        return None
    k = best[1]
    sx, bx, by = np.linalg.lstsq(np.c_[np.r_[mx[k], -my[k]], np.r_[np.ones(k.sum()), np.zeros(k.sum())],
                                       np.r_[np.zeros(k.sum()), np.ones(k.sum())]], np.r_[px[k], py[k]],
                                 rcond=None)[0]
    lon = np.degrees((line[:, 0] - bx) / sx)
    lat = np.degrees(2 * np.arctan(np.exp(-(line[:, 1] - by) / sx)) - np.pi / 2)
    return [(float(a), float(b)) for a, b in zip(lat, lon)]


# a label read in the opening names the place when it is on a road sign or a caption over the video, not on a shop,
# a building or a truck (user, 2026-10-20: "only consider traffic signs": l5I4XT7LgKU and nMAlTuNhrhQ's "MISSION
# LEAD" was Lead, SD; XwuXL8uRw_I's Wells Fargo bank Fargo): CLIP on 320x180 around the name. The labels reviewers
# kept (captions "Winnipeg@Channel presents", "Biograd na Moru", Knoxville's interstate sign) scored 0.51-1.0, "MISSION
# LEAD" 0.08. A direction sign still names where a road goes (-R0HpEnqAOQ: Helsingborg on the E4 at Södertälje)
LABEL_SCENES = (['a road sign', 'a highway direction sign', 'a town name sign by the road', 'a caption over a video',
                 'a title text over a video', 'a shop sign', 'a store front', 'a sign on a building',
                 'lettering on a truck', 'a billboard advertisement', 'a bank logo'], 5, 'a photo of ')
LABEL_SIGN = 0.4


def label_on_sign(frame, name):
    """Whether the name is read on a road sign or a caption in the frame (LABEL_SCENES), by CLIP around it; True
    when CLIP or OCR cannot tell."""
    img = cv2.imread(frame)
    boxes = (_ocr_run([frame], boxes=True) or [[]])[0]
    key = _name_key(name)
    at = [b for b in boxes if key and key[:5] in _name_key(str(b[2]))]
    if img is None or not at:
        return True
    h, w = img.shape[:2]
    x0 = int(min(max(at[0][0] - 160, 0), max(w - 320, 0)))
    y0 = int(min(max(at[0][1] - 90, 0), max(h - 180, 0)))
    crop = frame + '.crop.jpg'
    cv2.imwrite(crop, img[y0:y0 + 180, x0:x0 + 320])
    score = _clip_run({'scenes': LABEL_SCENES[0], 'k': LABEL_SCENES[1], 'prefix': LABEL_SCENES[2]}, [crop])
    os.remove(crop)
    return score is None or score[0] >= LABEL_SIGN


# a direction on the screen names where the road leads, not where the car is (wfzJ3YoZFeM: a navigation app's
# "Richtung Magdeburg" on Tempelhofer Damm in Berlin; user, 2026-10-22)
DIRECTION = re.compile(r'\b(?:richtung|richting|direction|towards?|vers|direcci[oó]n|direzione|kierunek|sm[eě]r)\b.*',
                       re.I)


def screen_locality(texts, df, frames_dir=None):
    """([locality, state, country], second) of the mapping locality a label in the opening names most often
    (QcYf2VZqS-Y: "Sacramento" at 0:26; _DpauJdKxV0: "LOS ANGELES 4K"), else None. With the frames (frames_dir:
    SECOND.png, opening_texts' keep_dir) only labels on a road sign or a caption count (label_on_sign)."""
    seen = {}
    for t in sorted(texts or {}):
        # a name of two letters is a scrap of OCR, no label: "5 W Ed e" at 0:01 was no Ed, Sweden in a drive in
        # Agona Swedru, Ghana (o5SABYKYWjs; user, 2026-10-29); one of 76 screen labels in the plans was this short
        if (loc := _title_locality(' '.join(DIRECTION.sub('', x) for x in texts[t]), df)) and len(loc[0]) > 2:
            seen.setdefault(tuple(loc), []).append(t)
    for loc, times in sorted(seen.items(), key=lambda kv: -len(kv[1])):
        frames = [p for t in times if frames_dir and os.path.exists(p := os.path.join(frames_dir, f'{t:.0f}.png'))]
        if not frames or any(label_on_sign(p, loc[0]) for p in frames[:3]):
            return list(loc), times[0]
    return None


# a caption saying where the drive starts: "Clips first. Uncut Drive around 4min." at 0:21 of OregonTropics'
# 0hLvg8RhrH0, the drive at 4:00 (user, 2026-10-24); in no other of 6,708 videos' opening texts
# (OCR reads it as "Clips first: ipgut Drive is 4min." too: after "Clips first" any short words go before the time)
STATED_START = re.compile(r"(?i)(?:\bclips?\s*first\b.{0,40}?\bdrive\b\D{0,12}?"
                          r"|\bdrive\s+(?:starts?|begins?)\s+(?:around|at|from|after|in)\s*)"
                          r"(?:(\d{1,2})\s*(?:min|mins|minutes?)\b|(\d{1,2}):(\d{2}))")


def stated_start(lines):
    """Seconds a caption says the drive starts at (STATED_START), else None."""
    if not (m := STATED_START.search(' '.join(lines or []))):
        return None
    return int(m[1]) * 60 if m[1] else int(m[2]) * 60 + int(m[3])


def caption_end(video_id, sig, texts=None):
    """Seconds where an opening montage captioned as one ("In this video", "Highlights", "Scenes from the Drive":
    caption_hit) ends, else 0: OCR on a frame every CAPTION_STEP_S from 3 s while the caption shows, then the
    first strong jump (scene score 0.1) after its last frame (_caption_text; three misses in a row end it).
    PF094oAMKvU joins its highlights with dissolves, so
    montage_end finds no cuts, but "In this video" shows until the drive starts at 1:30.5 (user, 2026-10-13). No
    caption in the first CAPTION_FIRST_S: no montage (six reads per video)."""
    if texts:  # EasyOCR's reads (opening_texts), read on while the caption still shows at their end
        if (said := next((x for t in sorted(texts) if (x := stated_start(texts[t]))), None)):
            return said
        hits = [t for t in sorted(texts) if caption_hit(texts[t])]
        if hits and hits[0] > CAPTION_FIRST_S:
            return 0
    # ... none: the corners are read too, as below, for a small caption the whole frame's read misses (bivZFxGyuYA,
    # V-KY_DOJVys: "PREVIEW" in a corner over 0:00-0:59, which EasyOCR never read; user, 2026-10-26)
    if texts and hits:
        last = hits[0]
        for t in hits[1:]:
            if t - last > 3 * CAPTION_STEP_S:
                break
            last = t
        if last >= max(texts) - CAPTION_STEP_S and (more := opening_texts(video_id, max(texts) + CAPTION_STEP_S,
                                                                          CAPTION_MAX_S)):
            for t in sorted(more):
                if caption_hit(more[t]):
                    last = t
                elif t - last > 3 * CAPTION_STEP_S:
                    break
        ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
        jumps = [t for t, score, _ in ev if last < t <= last + CAPTION_STEP_S + 5 and score >= 0.1]
        return int(np.ceil(jumps[0])) if jumps else int(last + CAPTION_STEP_S / 2)
    try:
        stream = hd_stream(video_id, CAPTION_MAX_S + 1)
        # OCR reads the caption on some frames only (PF094oAMKvU: "In tis wu ye" at 0:03, nothing at 0:13,
        # "In this video..." at 0:33 and 1:25): it may miss two frames in a row
        last, misses = None, 0
        for t in np.arange(1, CAPTION_MAX_S, CAPTION_STEP_S):
            lines = _caption_text(stream, float(t)).splitlines()
            if (said := stated_start(lines)):
                return said
            if caption_hit(lines):
                last, misses = float(t), 0
                continue
            misses += 1
            if (last is None and t >= CAPTION_FIRST_S) or (last is not None and misses >= 3):
                break
    except (RuntimeError, subprocess.TimeoutExpired, KeyError, ValueError) as e:
        print(f'  opening caption not read: {e}', flush=True)
        return 0
    if last is None:
        return 0
    ev = np.asarray(sig.get('skips', np.zeros((0, 3)))).reshape(-1, 3)
    jumps = [t for t, score, _ in ev if last < t <= last + CAPTION_STEP_S + 5 and score >= 0.1]
    return int(np.ceil(jumps[0])) if jumps else int(last + CAPTION_STEP_S / 2)


CLOCK_JUMP_S = 6  # the camera's clock jumping this far ahead of the video for good: footage was cut out


def opening_clock(sig):
    """[(t, clock seconds)] of the time stamps the opening's texts show (screen_text, read by opening_texts)."""
    try:
        texts = json.loads(str(sig['screen_text'])) if 'screen_text' in sig else {}
    except ValueError:
        return []
    return sorted((float(t), c) for t, x in texts.items() if (c := parse_clock(' '.join(x))) is not None)


def overlay_speedup(sig):
    """Why the overlay says the video is sped up, else None: its time stamp runs faster than the video (at least 3
    readings 20 s or more apart at a plausible 0.5-10x, the middle rate 1.4 or more and 70% of them over 1.3), or
    its GPS positions imply over 140 km/h in the middle. A misread clock or a cut gives wild pairs (1,437x, then 1.0
    again), never a steady rate; of 558 videos with a clock all run at 1.0, of 656 with GPS the fastest is a highway
    at 128."""
    clock = np.asarray(sig.get('clock', np.zeros((0, 2)))).reshape(-1, 2)
    rates = [((c2 - c1) % 86400) / (t2 - t1) for (t1, c1), (t2, c2) in zip(clock, clock[1:]) if t2 - t1 >= 20]
    few = 3
    # ... else the clock the opening's texts show (every 5 s of the first minute), read 15 s apart: the overlay
    # reader may find none (ilRMjtP4mM4's "14:36:59", 14:37:14 5 s later: 3x; user, 2026-12-03: "there is time
    # overlay which is also sped up. detect such cases and do not offer"). Of 298 analysed videos with such
    # readings it calls 3 sped up, all rejected or left out (R0jImLnQ94k 4x, a time-lapse), no approved one
    if len(clock) < 4 and (shown := opening_clock(sig)):
        chain = shown[:1]
        for t, c in shown[1:]:
            if t - chain[-1][0] >= 15:
                chain.append((t, c))
        rates, few = [((c2 - c1) % 86400) / (t2 - t1) for (t1, c1), (t2, c2) in zip(chain, chain[1:])], 2
    sane = [r for r in rates if 0.5 <= r <= 10]  # 245x or 0.01x is a misread digit, not a speed-up
    if (len(sane) >= few and len(sane) >= len(rates) / 2 and np.median(sane) >= 1.4
            and np.mean(np.array(sane) > 1.3) >= 0.7):
        return f'sped up: the time stamp in the picture runs {np.median(sane):.1f}x as fast as the video'
    gps = np.asarray(sig.get('gps', np.zeros((0, 3)))).reshape(-1, 3)
    kmh = [_km(a[1], a[2], b[1], b[2]) / ((b[0] - a[0]) / 3600) for a, b in zip(gps, gps[1:]) if b[0] - a[0] >= 20]
    if len(kmh) >= 3 and np.median(kmh) > 140:
        return f'sped up: the GPS overlay implies {np.median(kmh):.0f} km/h'
    return None


CROSS_WAIT_KMH = 50  # ... and the wait's cars at a median this fast (approved waits: 19-73)
CROSS_FAST_KMH = 90  # a car crossing in front of a waiting car this fast: the wait is sped up (normal: 54 at most)


REPEAT_FAST_STEPS = 2.2  # a walker's fastest natural steps a second (see CADENCE_FAST)


def repeat_speedup(sig):
    """Why repeated frames mean a sped-up video, else None: REPEAT_SHARE or more of the frames repeat the one before (a
    source of a low frame rate, or slowed down) while a walker steps over REPEAT_FAST_STEPS times a second, which
    nobody walks: sped up, not slowed (uwH3-BTQtsk: 41% repeat, a walker at 2.9; user, 2026-12-05: "sped up"). Of
    reviewed videos with both read, that one alone; the 3 approved with frames repeating had walkers at 2.1 at most."""
    rep = float(sig.get('repeat', np.nan))
    cad = np.asarray(sig.get('cadence', np.zeros((0, 2)))).reshape(-1, 2)
    if not rep >= REPEAT_SHARE or not len(cad) or cad[:, 1].max() <= REPEAT_FAST_STEPS:
        return None
    t, x = cad[cad[:, 1].argmax()]
    return (f'sped up: {rep:.0%} of the frames repeat the one before and a walker steps {x:.1f} times a second at '
            f'{int(t) // 60}:{int(t) % 60:02d} (people walk at {REPEAT_FAST_STEPS} at most)')


def cross_speedup(sig):
    """Why the cross traffic at a wait says the video is sped up, else None: two cars or more within half a minute
    crossing at CROSS_FAST_KMH or faster (one could be a tracking slip), in a wait whose cars cross at a median of
    CROSS_WAIT_KMH or more: a car seen at an angle looks short and so fast (1C9l-GTFse0: 103 and 90 km/h among
    cars at a median of 25, a cyclist at a natural pace; of 8 videos the first rule left out, 4 were like that,
    the others crossed at medians of 72-85)."""
    cross = np.asarray(sig.get('cross', np.zeros((0, 3)))).reshape(-1, 3)
    fast = np.sort(cross[(cross[:, 2] == 2) & (cross[:, 1] >= CROSS_FAST_KMH), 0])
    for i in range(len(fast) - 1):
        wait = cross[(cross[:, 0] >= fast[i] - 30) & (cross[:, 0] <= fast[i + 1] + 30) & (cross[:, 2] == 2), 1]
        if fast[i + 1] - fast[i] <= 30 and np.median(wait) >= CROSS_WAIT_KMH:
            kmh = cross[(cross[:, 0] >= fast[i]) & (cross[:, 0] <= fast[i + 1]) & (cross[:, 2] == 2), 1].max()
            at = int(fast[i])
            return (f'sped up: cars cross in front at up to {kmh:.0f} km/h while the car waits at '
                    f'{at // 60}:{at % 60:02d}'
                    f' (normal waits: 54 km/h at most)')
    return None


def clock_jump(sig):
    """Where the time stamp in the picture jumps (edits that cut footage out), as "m:ss-m:ss, … and m:ss-m:ss",
    else None: the clock runs ahead of the clock so far by more than CLOCK_JUMP_S, the next two readings agree
    and it never falls back. A cut only ever moves the clock forward for good (4FkZW-vMSE8: 16 s at 1:33, 8 s at
    5:15); a misread digit comes back (vancouverdrive: -10 s, then +10 s, in 24 approved videos), and some
    cameras' readings wobble by up to 6 s. A single reading further from both neighbours than they are from each
    other is a misread and left out first (user, 2026-10-13: B0XUv86Y2Uc's crossfade at 2:42 skips a minute, and
    one reading 4 min behind at 13:00 hid that jump and two more), and every jump is given, not only the first.
    On 413 approved videos with a clock: 8 with a jump (5 before), on 31 rejected 19 (17)."""
    clock = np.asarray(sig.get('clock', np.zeros((0, 2)))).reshape(-1, 2)
    off = [(t, (c - t) % 86400) for t, c in clock]
    ahead = lambda a, b: (b - a + 43200) % 86400 - 43200  # noqa: E731 (past midnight)
    gap = lambda i, j: abs(ahead(off[i][1], off[j][1]))  # noqa: E731
    misread = {k for k in range(1, len(off) - 1) if min(gap(k, k - 1), gap(k, k + 1)) > 3
               and gap(k - 1, k + 1) < min(gap(k, k - 1), gap(k, k + 1))}
    if len(off) > 1 and ahead(off[-2][1], off[-1][1]) < -3:  # the last reading behind: the clock never falls back
        misread.add(len(off) - 1)
    off = [x for k, x in enumerate(off) if k not in misread]
    jumps, start = [], 0
    for i in range(len(off) - 2):  # the next two readings agree (one more near the end: lRagw9VbrO0 at 138:02)
        (t0, _), (t1, b), (_, c) = off[i:i + 3]
        a = off[start][1] + np.median([ahead(off[start][1], x) for _, x in off[start:i + 1]])  # the clock so far
        if (ahead(a, b) > CLOCK_JUMP_S and abs(ahead(b, c)) <= 3
                and all(ahead(a, x) > 3 for _, x in off[i + 1:])):
            jumps.append(f'{int(t0) // 60}:{int(t0) % 60:02d}-{int(t1) // 60}:{int(t1) % 60:02d}')
            start = i + 1
    return ', '.join(jumps[:-1]) + ' and ' + jumps[-1] if len(jumps) > 1 else jumps[0] if jumps else None


def clock_speedups(sig, rate=1.3, steps=3):
    """[(start s, end s, rate)] where the time stamp in the picture runs `rate` to 20 times faster than the video
    for `steps` readings in a row: sped-up footage (user, 2026-10-13: the clock as a source, LoxLj1kTIXo). Each step
    by itself: a jump (a cut) is one step, not several (kddS8sGShKA: +174 s at 107:03, at video speed around it).
    In 356 reviewed approved segments with a clock none, in 110 rejected 2 (-PfvI-MAr1c 1.4x, V24DyViW-bs 3.8x)."""
    c = np.asarray(sig.get('clock', np.zeros((0, 2)))).reshape(-1, 2)
    if len(c) < steps + 1:
        return []
    dt = np.maximum(np.diff(c[:, 0]), 1e-6)
    dc = (np.diff(c[:, 1]) + 43200) % 86400 - 43200
    fast = (dc / dt >= rate) & (dc / dt <= 20)
    return [(float(c[a, 0]), float(c[b, 0]), float(np.median(dc[a:b] / dt[a:b])))
            for a, b in _runs(fast) if b - a >= steps]


GPS_REACH_KM = 300  # a track this far from every locality the batch may be in has its signs misread


def gps_fit(track, df):
    """The track with its signs as they must be: OCR drops a minus sign or a hemisphere letter (passeios_no_rio_com
    _uber's Rio read 22.87, 43.25 for -22.87, -43.25: no town on the way, the drives left out; user, 2026-10-20).
    Read as printed when that is within GPS_REACH_KM of a locality of df, else the first sign flip that is; None
    when none is."""
    if not track or not len(df):
        return track or None
    lat0, lon0 = float(np.median([x[1] for x in track])), float(np.median([x[2] for x in track]))
    lats, lons = df['lat'].astype(float).values, df['lon'].astype(float).values
    for a, b in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        km = 6371 * np.hypot(np.radians(lats - a * lat0),
                             np.radians(lons - b * lon0) * np.cos(np.radians(a * lat0)))
        if np.nanmin(km) <= GPS_REACH_KM:
            return [(t, a * la, b * lo) for t, la, lo in track]
    return None


def split_gps(p, df, out_dir, reach=None):
    """Split an untouched one-group proposal into the localities its GPS overlay passes through. Returns whether
    it was split. reach: the localities the video may be in (title_reach), which the track's signs are checked
    against first (gps_fit), then all of df."""
    path = os.path.join(out_dir, f"{p['video']}_signals.npz")
    if len(p.get('entries', [])) != 1 or not os.path.exists(path):
        return False
    e, sig = p['entries'][0], np.load(path)
    if 'gps' not in sig or not e['segments'] or (e.get('locality') and not e.get('guessed')) \
            or any(s.get('decision') or s.get('applied') for s in e['segments']):
        return False
    countries = {common.get_iso2_country_code(common.correct_country(c)): c for c in df['country'].dropna().unique()}
    countries.pop(None, None)
    # signs checked by the places the video may be in first: against the whole mapping, Rio read as 22.9, 43.2 lies
    # 169 km from Afif, Saudi Arabia, within GPS_REACH_KM (passeios_no_rio_com_uber's k9pZ7vezxuo, proposed again with
    # its overlay as Afif; user, 2026-12-05: "reoffer those videos"); Brazil's nearest is 7 km with both signs flipped
    track = gps_stretches(sig['gps'].tolist())
    track = (reach is not None and len(reach) and gps_fit(track, reach)) or gps_fit(track, df)
    if not track:
        return False
    lats, lons = np.radians(df['lat'].astype(float).values), np.radians(df['lon'].astype(float).values)
    stretches, town, locs = [], None, []
    for t, lat, lon in track:
        h = _osm_reverse(round(lat, 3), round(lon, 3))
        town = _hit_locality(h, df, countries, (lat, lon)) if h else None
        # in a town by GeoNames' places, or inside the town's boundary on OpenStreetMap (user, 2026-10-18: "fetch
        # geofences of localities ... and limit segments based on that"): a town too small for GeoNames' list. Not
        # only inside it: Saanich and Oak Bay count for Victoria (BecCeTiyTxY), whose own boundary leaves them out
        fence = geofence(town, df) if town and not _urban(lat, lon) else []
        loc = town if _urban(lat, lon) or in_fence(fence, lat, lon) else None
        if loc is None and _urban(lat, lon) and len(df):
            # a town's edge whose address names no town is the mapping locality nearest it, within 15 km
            # (sLlVKNBtgYY: Katherine's outskirts at 4:00-6:00 were rural; user, 2026-10-18)
            km = 6371 * np.hypot(lats - np.radians(lat), (lons - np.radians(lon)) * np.cos(np.radians(lat)))
            if km.min() <= 15:
                r = df.iloc[int(km.argmin())]
                loc = [r['locality'], None if pd.isna(r['state']) else r['state'], r['country']]
        locs.append(loc)
    # a city's suburbs count as the city (user, 2026-10-24), and a little rural driving at a town's edge as the town
    # (user, 2026-10-18): a reading in no mapping locality, or in a town the mapping lacks that is no city of its
    # own, counts for the mapping locality it is within metro_km of (a Sydney drive through Silverdale or
    # Luddenham). A town of the mapping stays itself, as does a city of its own (Joondalup is not Perth)
    fences = {}
    for i, (t, lat, lon) in enumerate(track):
        loc = locs[i]
        if loc is None or (add_video.get_existing_locality_row(df, *loc)[1] is None
                           and not _own_city(loc[0], (lat, lon), loc[2])):
            locs[i] = metro_locality(lat, lon, df, fences) or loc
    # one town by two spellings is one locality, the first one's: OpenStreetMap named Ross-on-Wye "Ross on Wye" at
    # some readings (xnT1A-PIywU, D2G3UkS5EjU; 2026-11-19)
    # (not two towns of a name in two states)
    seen = []
    for i, loc in enumerate(locs):
        same = loc and next((x for x in seen if (_name_key(x[0]), x[2]) == (_name_key(loc[0]), loc[2])
                             and (x[1] == loc[1] or not x[1] or not loc[1])), None)
        if loc and not same:
            seen.append(loc)
        locs[i] = same or loc
    for i, ((t, lat, lon), loc) in enumerate(zip(track, locs)):
        a = 0 if i == 0 else (track[i - 1][0] + t) / 2  # a border half way between two readings
        if stretches and stretches[-1][2] == loc:
            continue
        if stretches:
            stretches[-1] = (stretches[-1][0], a, stretches[-1][2])
        stretches.append((a, float('inf'), loc))
    # after the last reading (the overlay not read to the end) the drive is in the town that reading is in, small
    # or not (sLlVKNBtgYY: read until 80:30 by Mataranka, 890 people, which the reviewer has at 85:09-86:48)
    end_note = ''
    anchor = _locality_anchor(town, df)
    if (track and stretches and stretches[-1][2] is None and town
            and (not anchor or _km(track[-1][1], track[-1][2], anchor[3], anchor[4]) <= 10)):
        last = track[-1][0]
        stretches[-1] = (stretches[-1][0], last, None)
        stretches.append((last, float('inf'), town))
        end_note = f' (after the last reading, at {int(last) // 60}:{int(last) % 60:02d}: check)'
    if all(loc is None for _, _, loc in stretches):  # 1ei5X-4UvIo: country roads by Port Townsend, WA
        p.pop('entries')
        p['exclude'] = 'rural driving: the GPS overlay passes no town'
        return True
    entries = split_by_stretches(e['segments'], stretches)
    if not entries:
        return False
    for x in entries:  # ground truth: no later guess may move it (vgAi62wCO6w: Richmond, BC is no namesake)
        x['gps'] = True
    p['entries'] = entries
    p['note'] = (f"{p.get('note') or ''}; localities from the GPS overlay: "
                 + ', '.join(f"{loc[0] if loc else 'rural (left out)'} from {int(a) // 60}:{int(a) % 60:02d}"
                             for a, _, loc in stretches) + end_note).lstrip('; ')
    return True


GPS_EDGE_KM = 2  # rural driving this close to a town's boundary still counts for the town
GPS_METRO_MAX_KM = 60  # a city's suburbs reach at most this far past its boundary


def metro_km(population):
    """How far past its boundary a locality's suburbs reach (user, 2026-10-24: suburbs count as the city):
    sqrt(population) / 30 km, from GPS_EDGE_KM to GPS_METRO_MAX_KM (Sydney, 5 M: 60; Auckland, 1.7 M: 43;
    100,000: 10; 10,000: 3). Takes arrays too."""
    return np.clip(np.sqrt(np.maximum(np.nan_to_num(population), 0)) / 30, GPS_EDGE_KM, GPS_METRO_MAX_KM)


def metro_locality(lat, lon, df, fences):
    """[locality, state, country] of the mapping locality whose boundary (lat, lon) lies inside or within metro_km
    of, the nearest boundary first, else None. A locality without a boundary on OpenStreetMap reaches _town_km
    from its middle. fences: boundaries looked up so far (geofence's key -> rings), added to here."""
    # floats: the mapping's Int64 column gives an IntegerArray, which np.sqrt cannot take (b_3399's run, 2026-10-25)
    pop = pd.to_numeric(df['population_locality'], errors='coerce').astype(float).fillna(0).to_numpy()
    km = 6371 * np.hypot(np.radians(df['lat'].astype(float).values - lat),
                         np.radians(df['lon'].astype(float).values - lon) * np.cos(np.radians(lat)))
    reach = metro_km(pop)
    # outside the US only a city of the reading's own first-level region (_region_at): New Taipei's districts are
    # neither Taipei nor Taoyuan, whose boundary lies nearer (b_3399, 2026-10-25), as Stockerau is no Vienna
    here = _region_at(lat, lon) if len(df) and df['country'].iloc[0] != 'United States' else None
    best = None
    # ponytail: boundaries only of localities whose middle is within their reach plus twice their _town_km disc; a
    # municipality far wider than its town (farmland around it) can be missed
    for i in np.flatnonzero(km <= reach + 2 * _town_km(pop)):
        r = df.iloc[i]
        loc = [r['locality'], None if pd.isna(r['state']) else r['state'], r['country']]
        if here and (there := _region_at(float(r['lat']), float(r['lon']))) and there != here:
            continue
        key = json.dumps(loc)
        if key not in fences:
            fences[key] = geofence(loc, df)
        f = fences[key]
        past = (0 if in_fence(f, lat, lon) else fence_km(f, lat, lon)) if f else max(0, km[i] - _town_km(pop[i]))
        if past <= reach[i] and (best is None or past < best[0]):
            best = (past, loc)
    return best[1] if best else None


GEOFENCES = os.path.join('_output', 'proposals', 'geofences.json')  # locality -> its boundary, kept per machine
GEOFENCE_MAX_KM = 80  # a boundary wider than this is a district or a county, not a town's


def geofence(loc, df):
    """[[(lat, lon), ...] rings] of a locality's boundary on OpenStreetMap, [] when it has none (a town mapped as a
    point, or only an area far wider than a town). The one around the mapping's coordinates of it, when the
    mapping has it (not a namesake's). Kept in GEOFENCES."""
    key = json.dumps(list(loc))
    with contextlib.suppress(OSError, ValueError), open(GEOFENCES) as f:
        known = json.load(f)
        if key in known:
            return known[key]
    anchor = _locality_anchor(loc, df)
    try:
        hits = _nominatim('geocode', ', '.join(x for x in loc if x), exactly_one=False, limit=5, geometry='geojson',
                          language='en', timeout=30) or []
    except Exception as e:  # noqa: BLE001  network errors and the like: no boundary this time, asked again later
        print(f'  no boundary for {loc[0]}: {e}', flush=True)
        return []
    rings = []
    for h in hits:
        g = h.raw.get('geojson') or {}
        if g.get('type') not in ('Polygon', 'MultiPolygon'):
            continue
        polys = [g['coordinates']] if g['type'] == 'Polygon' else g['coordinates']
        rings = [[(lat, lon) for lon, lat in ring[::max(1, len(ring) // 500)]] for poly in polys for ring in poly]
        pts = np.array([x for r in rings for x in r])
        wide = _km(pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()) > GEOFENCE_MAX_KM
        if not wide and (not anchor or in_fence(rings, *anchor[3:5]) or fence_km(rings, *anchor[3:5]) <= 5):
            break
        rings = []
    with plan_lock(GEOFENCES):
        try:
            with open(GEOFENCES) as f:
                known = json.load(f)
        except (OSError, ValueError):
            known = {}
        known[key] = rings
        with open(GEOFENCES + '.tmp', 'w') as f:
            json.dump(known, f)
        os.replace(GEOFENCES + '.tmp', GEOFENCES)
    return rings


def in_fence(rings, lat, lon):
    """Whether a point lies inside a boundary's rings (even-odd: a hole's ring takes it out again)."""
    inside = False
    for ring in rings:
        r = np.asarray(ring, float)
        if len(r) < 3:
            continue
        y1, x1, y2, x2 = r[:, 0], r[:, 1], np.roll(r[:, 0], -1), np.roll(r[:, 1], -1)
        cross = (y1 > lat) != (y2 > lat)
        xs = x1 + (lat - y1) * (x2 - x1) / np.where(y2 == y1, 1e-12, y2 - y1)
        inside ^= bool(np.sum(cross & (lon < xs)) % 2)
    return inside


def fence_km(rings, lat, lon):
    """km from a point to the nearest corner of a boundary (its rings are dense enough for a town's edge)."""
    pts = np.radians(np.array([x for r in rings for x in r], float).reshape(-1, 2))
    if not len(pts):
        return float('inf')
    return float(6371 * np.hypot(pts[:, 0] - np.radians(lat),
                                 (pts[:, 1] - np.radians(lon)) * np.cos(np.radians(lat))).min())


GPS_FAST_KMH, GPS_MISREAD_KMH = 180, 1500  # positions moving this fast: sped up; faster: a misread digit


def gps_speedups(sig, steps=3):
    """[(start s, end s, km/h)] where the GPS overlay's positions move GPS_FAST_KMH or faster for `steps` readings
    in a row, along a road (the way there at most twice as long as straight there): sped-up footage. A misread
    digit sends a position far off and back (sLlVKNBtgYY: 133.2-133.4 at 54:30-56:00 between readings by 133.0),
    so the way out and back is long; a single fast step is a jump (gps_jumps). Readings a car could reach from
    neither neighbour even at GPS_MISREAD_KMH are misreads and left out first."""
    g = gps_clean(np.asarray(sig.get('gps', np.zeros((0, 3)))).reshape(-1, 3).tolist(), GPS_MISREAD_KMH)
    if len(g) < steps + 1:
        return []
    km = [_km(a[1], a[2], b[1], b[2]) for a, b in zip(g, g[1:])]
    kmh = np.array([d / max((b[0] - a[0]) / 3600, 1e-6) for d, a, b in zip(km, g, g[1:])])
    out = []
    for a, b in _runs((kmh >= GPS_FAST_KMH) & (kmh < GPS_MISREAD_KMH)):
        if b - a < steps:
            continue
        nxt = min(b + 1, len(g) - 1)
        way, straight = sum(km[a:nxt]), _km(g[a][1], g[a][2], g[nxt][1], g[nxt][2])
        if way <= 2 * straight + 1:
            out.append((float(g[a][0]), float(g[b][0]), float(np.median(kmh[a:b]))))
    return out


def gps_jumps(sig, km=2):
    """[(second, km)] where the GPS overlay's position jumps `km` or more in one step at GPS_FAST_KMH or faster,
    the steps before and after at a car's speed: footage cut out (or a short sped-up stretch)."""
    g = gps_stretches(np.asarray(sig.get('gps', np.zeros((0, 3)))).reshape(-1, 3).tolist())
    out = []
    for i in range(1, len(g) - 2):
        steps = [(_km(a[1], a[2], b[1], b[2]), max(b[0] - a[0], 1e-6) / 3600)
                 for a, b in zip(g[i - 1:i + 2], g[i:i + 3])]
        (d0, h0), (d1, h1), (d2, h2) = steps
        if d1 >= km and d1 / h1 >= GPS_FAST_KMH and d0 / h0 <= MAX_KMH and d2 / h2 <= MAX_KMH:
            out.append((float(g[i][0]), d1))
    return out


def gps_clean(track, kmh=None):
    """The GPS track without misread positions: one farther from the median of the seven readings around it than a
    car gets in half their time (b_3399's E7BimiPegZQ: two readings in a row at 121.68 for 121.18, a digit misread
    twice, made jumps of 50 km; user, 2026-10-25), then one a car could reach from neither of its neighbours
    (sLlVKNBtgYY: 132.0812 for 132.4xxx at 13:00, 133.2-133.4 at 54:30-56:00 between readings by 133.0). On the
    781 saved tracks the median drops 29 more readings of 12,893 and the jumps left go from 90 to 55."""
    if len(track) >= 5:
        keep = []
        for i, x in enumerate(track):
            w = track[max(0, i - 3):i + 4]
            lat, lon = float(np.median([y[1] for y in w])), float(np.median([y[2] for y in w]))
            if _km(x[1], x[2], lat, lon) <= 1 + (w[-1][0] - w[0][0]) / 2 / 3600 * (kmh or MAX_KMH * 1.5):
                keep.append(x)
        track = keep

    def reach(a, b):
        return _km(a[1], a[2], b[1], b[2]) <= 1 + abs(b[0] - a[0]) / 3600 * (kmh or MAX_KMH * 1.5)
    return [x for i, x in enumerate(track)
            if len(track) < 3 or (i and reach(track[i - 1], x)) or (i + 1 < len(track) and reach(x, track[i + 1]))]


GPS_MIN_STRETCH = 3   # positions: a shorter stretch can be a misread no digit explains
GPS_AHEAD = 5, 300    # a position is linked to the next 5 and those within 300 s a car could drive to
GPS_FLIP_S = 1800     # s: a misread digit, sign or swap of lat and lon is tested this far
GPS_APART_KM = 1000   # a stretch farther from the largest is a misread (Maracaibo's 71.6, 110.7 for 10.6, -71.6)
GPS_NEAR_S = 150      # s: _gps_same_drive's window
# one digit wrong (a degree digit; a tenth, ten or one minute, ten seconds), or a degree digit and a tenth or ten
# minutes (CCHGZNRqBK4: 124°41' for 121°11'), either way; with the smallest digit's unit: a shape is tested only when
# a car's way off is under a quarter of it (no grid to fit)
_GPS_DEG = [(k * u, u) for k in range(1, 10) for u in (100, 10, 1)]
_GPS_TENTH = [(k * u, u) for k in range(1, 10) for u in (0.1, 10 / 60)]
_GPS_SHAPES = sorted({(s * x, u) for s in (1, -1) for x, u in _GPS_DEG + _GPS_TENTH
                      + [(k * u, u) for k in range(1, 10) for u in (1 / 60, 10 / 3600)]}
                     | {(s * (d + f), v) for s in (1, -1) for d, _ in _GPS_DEG for f, v in _GPS_TENTH})
_GPS_DIGITS, _GPS_UNITS = (np.array(x) for x in zip(*_GPS_SHAPES))


def _gps_tol_km(dt):
    return 1 + abs(dt) / 3600 * MAX_KMH * 1.5


def _gps_parts(track):
    """[[(t, lat, lon)], ...]: the positions linked where a car could have driven from one to one of the next
    GPS_AHEAD (misreads between them skipped: 73owIHq-9hM's 124.44 for 121.44 four times in 150 s), the groups so
    linked."""
    track = sorted(track)
    up = list(range(len(track)))

    def root(i):
        while up[i] != i:
            up[i] = up[up[i]]
            i = up[i]
        return i
    for i, p in enumerate(track):
        for j in range(i + 1, len(track)):
            if j > i + GPS_AHEAD[0] and track[j][0] - p[0] > GPS_AHEAD[1]:
                break
            if _km(p[1], p[2], track[j][1], track[j][2]) <= _gps_tol_km(track[j][0] - p[0]):
                up[root(j)] = root(i)
    groups = {}
    for i, p in enumerate(track):
        groups.setdefault(root(i), []).append(p)
    return list(groups.values())


def _gps_misread(p, a):
    """Whether position p is position a's reading with a digit (or two) wrong, a car's way off at most, and clearly
    far from a (jJJdOhZal90 drove 8 km in 132 s, 0.12 degrees of longitude); None when that cannot be told: not
    clearly far, or only a digit too small for that distance in time would explain it."""
    tol = _gps_tol_km(p[0] - a[0])
    if abs(p[0] - a[0]) > GPS_FLIP_S or _km(p[1], p[2], a[1], a[2]) < 3 * tol:
        return None  # too far in time, or a car nearly gets there: cannot tell
    lat_deg, lon_deg = tol / 111.2, tol / max(111.2 * abs(np.cos(np.radians(a[1]))), 1)

    def off(x, y, deg):  # x a misread of y: True, None (only by a digit too small to tell) or False
        fit = np.zeros(len(_GPS_DIGITS), bool)
        for z in (x, -x):
            fit |= np.abs(z - y - _GPS_DIGITS) <= deg
        return True if (fit & (_GPS_UNITS >= 4 * deg)).any() else None if fit.any() else False
    out = [off(p[2], a[2], lon_deg) if abs(p[1] - a[1]) <= lat_deg else False,
           off(p[1], a[1], lat_deg) if abs(p[2] - a[2]) <= lon_deg else False]
    return True if True in out else None if None in out else False


def _gps_flipped(p, a):
    """Whether position p is position a's with a sign wrong or lat and lon swapped (sLlVKNBtgYY's 14.91 for -14.91;
    Maracaibo's 71.6, 10.7 for 10.7, -71.6), a car's way off at most."""
    tol = _gps_tol_km(p[0] - a[0])
    return abs(p[0] - a[0]) <= GPS_FLIP_S and any(
        _km(x, y, a[1], a[2]) <= tol for u, w in ((p[1], p[2]), (p[2], p[1])) for x in (u, -u) for y in (w, -w)
        if (x, y) != (p[1], p[2]) and abs(x) <= 90)


def _gps_votes(stretch, other, test, near):
    """Whether most positions of a stretch near another's in time pass a test (None: not counted)."""
    votes = []
    for p in stretch:
        a = min(other, key=lambda a: abs(a[0] - p[0]))
        if abs(a[0] - p[0]) <= near and (v := test(p, a)) is not None:
            votes.append(v)
    return bool(votes) and sum(votes) * 2 >= len(votes)


def _gps_copy(stretch, other):
    """Whether most of a stretch's positions near another's in time are misread copies of its positions."""
    return _gps_votes(stretch, other, _gps_misread, GPS_FLIP_S) or _gps_votes(stretch, other, _gps_flipped, GPS_FLIP_S)


def _gps_same_drive(stretch, other):
    """Whether most of a stretch's positions near another's in time are where a car gets from its positions: one
    drive split by a misread a car could reach (its next positions went on from the misread one)."""
    return _gps_votes(stretch, other, lambda p, a: _km(p[1], p[2], a[1], a[2]) <= _gps_tol_km(p[0] - a[0]),
                      GPS_NEAR_S)


def _gps_km_to(stretch, main):
    p, q = stretch[len(stretch) // 2], main[len(main) // 2]
    return _km(p[1], p[2], q[1], q[2])


def gps_stretches(track, clean=True):
    """The GPS track without misreads, every stretch of the drive kept, in time order (Pavlo, 2026-11-03). The
    positions are split into stretches a car could drive (_gps_parts); the largest is the drive, another of
    GPS_MIN_STRETCH or more positions a part of it too (a video joined from several drives: xowRRb32D2k's Pugachyov
    part) unless it is GPS_APART_KM or more away, has a kept position between its first and last (a car is not in
    two places: ZjjP299A6oY's -73.287 between -73.86 and -73.889; 3kPjPCgNYVA's -118.96 for -118.56, a 5 read as 9)
    or is a misread copy (_gps_copy) of the largest: 85clOz-PtQY's 121.749 for 121.249 (121°44' for 121°14', its
    overlay's 1 read as 4) four frames in a row. Of two stretches that
    are copies of each other the one nearer the largest is kept (xowRRb32D2k: 11 frames read -2.028, 8 52.028).
    clean: each kept stretch then goes through gps_clean on its own (its median would cut a stretch's first positions
    at a join). On the 1,692 tracks of the mapping's overlays (2026-11-02) 4 segment flags of the GPS locality check
    went away (misreads: both Taoyuan) and the later drives of about 10 joined videos were kept."""
    parts = sorted(_gps_parts([tuple(x) for x in track]), key=len, reverse=True)
    if not parts:
        return []
    merged = True
    while merged:  # the pieces of one drive joined again, largest first
        merged = False
        for i, j in ((i, j) for i in range(len(parts)) for j in range(len(parts)) if i != j):
            if len(parts[i]) >= len(parts[j]) and _gps_same_drive(parts[j], parts[i]):
                parts[i] = sorted(parts[i] + parts.pop(j))
                parts.sort(key=len, reverse=True)
                merged = True
                break
    main, rest = parts[0], [s for s in parts[1:] if len(s) >= GPS_MIN_STRETCH]
    keep = [main]
    for s in rest:
        if _gps_km_to(s, main) > GPS_APART_KM or any(s[0][0] < a[0] < s[-1][0] for k in keep for a in k) \
                or _gps_copy(s, main):
            continue
        if any(_gps_copy(s, t) and not (_gps_copy(t, s) and _gps_km_to(s, main) < _gps_km_to(t, main))
               for t in rest if t is not s):
            continue
        keep.append(s)
    return sorted(x for s in keep for x in (gps_clean(s) if clean else s))


GPS_DRIVE_KMH = 20  # a GPS overlay moving this fast (median) is a vehicle's: no walk


def gps_drive(sig):
    """Whether the GPS overlay in the picture moves at a vehicle's pace: Car_fx9kn's dashcam drives were left out as
    walks (people close by in 5-6% of the frames, a step-like bob; user, 2026-10-20), their positions at 70-100
    km/h."""
    track = gps_stretches(np.asarray(sig.get('gps', np.zeros((0, 3)))).reshape(-1, 3).tolist())
    kmh = [_km(a[1], a[2], b[1], b[2]) / (b[0] - a[0]) * 3600 for a, b in zip(track, track[1:]) if b[0] > a[0]]
    return len(kmh) >= 5 and float(np.median(kmh)) >= GPS_DRIVE_KMH


def night_from_title(segments, notes, sig, title):
    """(segments, notes) all at night when the title says night, unless the picture is plainly daylight: a camera's
    exposure brightens a lit city at night (I5I9fOnHrPg, "Night Time Driving In The Bronx": sky 110); 71 of 73 such
    reviewed videos were night throughout. Also for videos proposed again from their saved signals, which skipped
    it (4nHdCtFmTuM, "Nashville After Dark": its lit streets day; user, 2026-10-16)."""
    if NIGHT_TITLE.search(title_text(title)) and not DAY_TO_NIGHT_TITLE.search(title_text(title)) \
            and np.median(sig['sky']) < NIGHT_TITLE_MAX_SKY and any(not x['night'] for x in segments):
        return [dict(x, night=1) for x in segments], notes + ['night from the title']
    # ... and a brighter stretch of such a video that CLIP's night scenes read as night is night: a lit street
    # (CTPtvyT4O8M, "Mashhad at night": its last minute day at sky 101, CLIP 0.95; user, 2026-10-25). Of reviewed
    # night-titled videos' day stretches at NIGHT_TITLE_CLIP or more, 5 the reviewer set to night, none kept as day
    if NIGHT_TITLE.search(title_text(title)) and not DAY_TO_NIGHT_TITLE.search(title_text(title)):
        clip = np.asarray(sig.get('night_clip', np.zeros((0, 2)))).reshape(-1, 2)
        lit = [x for x in segments if not x['night'] and (vals := [v for t, v in clip if x['start'] <= t <= x['end']])
               and float(np.median(vals)) >= NIGHT_TITLE_CLIP]
        if lit:
            return ([dict(x, night=1) if x in lit else x for x in segments],
                    notes + [f'night from the title and the picture at {x["start"]}-{x["end"]}s' for x in lit])
    return segments, notes


NIGHT_TITLE_CLIP = 0.9  # see night_from_title (not NIGHT_CLIP_SURE: that one is the day/night rule's)


# a video left out for its camera or as a walk is so before its costly steps (user, 2026-11-27: a third of the
# analysed videos were left out, mostly as walks, after their 720p reads, OCR and the ghosts' YOLO pass): its
# signals so far and contact sheet give video_reason the same reasons, those needing the YOLO pass's counts aside
# (they come after the analysis as before); a GPS overlay that might show driving (its first frames, as gps_track
# reads them) lets it go on to the end
def triage_video(video_id, out_dir, sig, meta, triage):
    """video_reason of the video from its signals so far (written to a scratch file), None when its overlay may show
    a drive or GPS."""
    if gps_probe(video_id, meta.get('duration') or len(sig['motion']) / FPS):
        return None
    scratch = os.path.join(out_dir, f'{video_id}_triage.npz')
    try:
        np.savez_compressed(scratch, **sig)
        return video_reason(video_id, out_dir, scratch, *triage)
    finally:
        if os.path.exists(scratch):
            os.remove(scratch)


GHOST_BESIDE_MB = 6000  # see analyse_video


def _smi():
    """nvidia-smi's path, None without an NVIDIA GPU."""
    return shutil.which('nvidia-smi') or next((x for x in ('/usr/lib/wsl/lib/nvidia-smi',) if os.path.exists(x)), None)


def gpu_free_mb():
    """Free memory of the GPU (the least free of several) in MB, 0 when nvidia-smi does not say."""
    smi = _smi()
    try:
        out = subprocess.run([smi, '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True,
                             text=True, timeout=30, check=False).stdout if smi else ''
        return min(int(x) for x in out.split()) if out.split() else 0
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


# a GPU step out of memory beside the other workers' (lin5080: four workers on 16 GB, peaks meeting at night; 39
# videos analysed without a YOLO, CLIP or EasyOCR check on 2026-12-04/05): tried once more when GPU_RETRY_MB are
# free (user, 2026-12-05: "wait and retry"), after at most GPU_WAIT_S (under run_channels.py's 45 silent minutes)
GPU_OOM = re.compile(r'out of memory|ALLOC_FAILED', re.I)
GPU_RETRY_MB, GPU_WAIT_S = 4000, 900


def gpu_wait(what):
    """Waits for GPU_RETRY_MB free on the GPU (at most GPU_WAIT_S) before what is tried again; False without an
    NVIDIA GPU (no retry then). This worker's own CLIP and EasyOCR servers are stopped first (started again on
    their next use), their memory freed."""
    if not _smi():
        return False
    print(f'  {what} ran out of GPU memory: tried again with {GPU_RETRY_MB} MB free', flush=True)
    _clip_stop()
    _ocr_stop()
    end = time.time() + GPU_WAIT_S
    time.sleep(random.uniform(5, 60))  # workers that failed together do not try again together
    while gpu_free_mb() < GPU_RETRY_MB and time.time() < end:
        time.sleep(random.uniform(15, 30))
    return True


def gpu_run(what, cmd, **kw):
    """subprocess.run(cmd, capture_output=True, text=True, **kw), run once more (gpu_wait) when it ran out of GPU
    memory."""
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode and GPU_OOM.search(r.stderr or '') and gpu_wait(what):
        r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return r


_PROBED = {}  # video id: [(second, text)] gps_probe read, for gps_track


def gps_probe(video_id, duration):
    """Whether a frame of the opening (GPS_PROBE_S, from the stream) shows coordinates, a clock or a date, as
    gps_track's first look; True when the stream is not read."""
    try:
        stream = _stream(video_id)
        texts = _PROBED[video_id] = [(t, _overlay_text(stream, t)) for t in GPS_PROBE_S if t < duration]
        return any(parse_gps(x) or parse_clock(x) or parse_stamp(x) for _, x in texts)
    except BotCheck:
        raise
    except (RuntimeError, subprocess.TimeoutExpired, KeyError, ValueError):
        return True


def hd_fetch_quietly(video_id):
    """hd_file's fetch in the background: a failure is the step's own to meet when it asks."""
    try:
        hd_file(video_id)
    except Exception as e:  # noqa: BLE001 (a thread's error would be lost; the step asking fetches itself)
        print(f'  720p copy not fetched in the background: {str(e)[:120]}', flush=True)


# channels (their @handle) whose videos are drives through and through, so only where the car stands parked and
# where day turns to night or back need finding (user, 2026-11-29: Annaba web TV, "videos there are close to
# perfect. the driver only stops sometimes to be parked"); the others added by the user the same day): analysed
# with light_steps, nothing held back (videos over an hour too), every video not in the mapping, not only new uploads
LIGHT_CHANNELS = ('annabawebtv', 'pakat_travels', 'vinhbtr', 'passeios_no_rio_com_uber', 'roamingnwatching')


def light_channel(url):
    return bool(m := re.search(r'youtube\.com/@([^/?#]+)', url or '')) and m[1].lower() in LIGHT_CHANNELS


def light_steps(path, sig, meta, work_dir, sheet_path):
    """analyse_video's steps for a light channel (LIGHT_CHANNELS), after the motion signals: the contact sheet, the
    parked stops (parked_edges, parking_lots, kerb_stops), an opening or closing title, and day and night
    (night_scene_track, night_clip_track, light_spots_track), and YOLO's count of road users for the rural and highway
    stretches (urban_objects). No ghosts, signs, walking or camera checks (a GPS overlay and time stamp are read
    after it: overlay_signals)."""
    duration = meta.get('duration') or len(sig['motion']) / FPS
    contact_sheet(path, duration, sheet_path)
    sig['parked'] = np.array(parked_edges(path, sig, work_dir), float).reshape(-1, 2)
    sig['lots'] = np.array(parking_lots(path, sig, work_dir), float).reshape(-1, 2)
    sig['kerb'] = np.array(kerb_stops(path, sig, work_dir), float).reshape(-1, 2)
    sig['intro_end'] = np.array(clip_intro(path, meta.get('duration'), work_dir) or 0, float)
    sig['outro_start'] = np.array(clip_outro(path, meta.get('duration'), work_dir) or 0, float)
    sig['chapter_cuts'] = np.array(chapter_cuts(meta), float).reshape(-1, 2)
    sig['night_scene'] = np.array(night_scene_track(path, sig, work_dir), float).reshape(-1, 2)
    sig['night_clip'] = np.array(night_clip_track(path, meta.get('duration'), work_dir), float).reshape(-1, 2)
    lit = np.array(light_spots_track(path, meta.get('duration')), float).reshape(-1, 3)
    sig['spots'], sig['lamp_spots'] = lit[:, :2], lit[:, [0, 2]]
    sig['on_bus'] = np.array(title_vehicle(title_text(meta.get('title') or '')) == 1)
    # (a drive between towns has highway between them: yUVgstSYROU, "Annaba elkala", was 101 min of Annaba with a
    # highway in the middle; user, 2026-12-07: "highway stretch in the middle and urban areas at the start and end")
    if (urban := urban_objects(path)) is not None:
        sig['urban'], sig['street'] = urban[:, 0], urban[:, 1]
    sig['light'] = np.array(True)


SHORT_COPY = 0.9  # of the video's length (its metadata) the analysis' copy holds at least, see analyse_video


def analyse_video(video_id, out_dir, meta=None, signs=False, keep=False, triage=None, light=False):
    """Download a low resolution copy, propose segments, write a contact sheet; the copy is deleted, or with keep
    left for the review page (LOCAL_KEPT). signs: also read the road signs (read_signs), for a drive between towns.
    triage: video_reason's arguments after the signals' path, (meta, plan), to leave a video out before its costly
    steps (TRIAGE). light: a channel of LIGHT_CHANNELS, only the stops and day and night (light_steps)."""
    STEP_TIMES['own'].clear()
    started = time.time()
    meta = meta or fetch_metadata(video_id)
    work_dir = tempfile.mkdtemp(prefix='crowd_')
    path = download_low_res(video_id, work_dir)
    stop_ghost, ghost_why = threading.Event(), []
    try:
        sig = signals(path)
        # a copy cut short (QckcmvWGQIk: 3 of its 20 min, the download ended early; its proposal and contact sheet
        # had only those, the sheet's other frames black; user, 2026-12-06) is fetched once more, else not analysed
        for again in (True, False):
            if (got := len(sig['motion']) / FPS) >= SHORT_COPY * (meta.get('duration') or 0):
                break
            if not again:
                raise RuntimeError(f'the low resolution copy holds {got:.0f} s of the video\'s '
                                   f'{meta["duration"]:.0f} s, twice')
            print(f'  the copy holds {got:.0f} s of {meta["duration"]:.0f} s: fetched again', flush=True)
            os.remove(path)
            path = download_low_res(video_id, work_dir)
            sig = signals(path)
        sig['skips'] = skip_events(path)
        sig['skip_norm'] = np.array(skip_norm(path, sig), float).reshape(-1, 2)
        sig['fades'] = fade_events(path)
        sig['saturation'], sig['lamps'] = dusk_colours(path)
        if light:
            light_steps(path, sig, meta, work_dir, os.path.join(out_dir, f'{video_id}.jpg'))
            # ... and a GPS overlay and time stamp, which say where the drive is and where footage was cut out
            # (user, 2026-12-05: passeios_no_rio_com_uber's dashcam prints both; "was it used?"): a few frames of the
            # stream when the first show neither
            overlay_signals(video_id, sig, meta.get('duration'))
            segments, notes = night_from_title(*propose(sig), sig, meta.get('title'))
            np.savez_compressed(os.path.join(out_dir, f'{video_id}_signals.npz'), **sig)
            print(step_times_line(time.time() - started), flush=True)
            return {'meta': meta, 'segments': segments, 'notes': notes}
        # the ghosts' YOLO pass on the GPU while the steps below run (user, 2026-11-27: "make the processing of
        # videos faster"; it was 34 % of 40 analyses on lin5080, the main process waiting): only
        # side_forward_track and off_road_track read what it finds. With GHOST_BESIDE_MB free on the GPU only:
        # beside CLIP and EasyOCR on a full one, CLIP failed (lin5080 beside crowd-city, 2026-11-27); else after
        # the triage, CLIP's server stopped for it (with it, the pass ran out of memory twice on lin5080)
        ghost_job = ThreadPoolExecutor(1)
        ghost_run = (ghost_job.submit(ghost_and_urban, path, stop_ghost, ghost_why)
                     if gpu_free_mb() >= GHOST_BESIDE_MB else None)
        duration = meta.get('duration') or len(sig['motion']) / FPS
        # the camera, walk and drone checks before the costly steps (TRIAGE): the same reasons as after them
        rolls = []
        track = step_bob_track(path, meta.get('duration'), rolls=rolls)  # the whole video's measure is its middle
        sig['roll_track'] = np.array(rolls, float).reshape(-1, 2)
        sig['bob_track'] = np.array(track, float).reshape(-1, 2)
        sig['step_bob'] = np.array(np.median([x for _, x in track]) if len(track) >= 3 else 0, float)
        sig['aerial'] = np.array(aerial_track(path, meta.get('duration'), work_dir), float).reshape(-1, 2)
        contact_sheet(path, duration, os.path.join(out_dir, f'{video_id}.jpg'))
        if triage and (why := triage_video(video_id, out_dir, sig, meta, triage)):
            stop_ghost.set()
            print(f'  left out before its costly steps: {why}', flush=True)
            np.savez_compressed(os.path.join(out_dir, f'{video_id}_signals.npz'), **sig, early=np.array(why))
            print(step_times_line(time.time() - started), flush=True)
            return {'meta': meta, 'segments': [], 'notes': [why]}
        if not ghost_run:
            _clip_stop()
            ghost_now = ghost_and_urban(path)
        # the 720p the sign steps read, fetched once for them and the others (see HD), in the background from now
        if meta.get('duration') and ocr_gpu():
            hd_plan(video_id, None if signs else min(SIGN_HEAD_S, meta['duration'] / 2))
            threading.Thread(target=hd_fetch_quietly, args=(video_id,), daemon=True).start()
        sig['garage'] = np.array([(a, b) for a, b, _ in garage_edges(path, sig, work_dir)]
                                 + lit_garages(path, meta.get('duration'), work_dir)
                                 + (car_park_stretches(path, meta.get('duration'), work_dir)
                                    if CAR_PARK_TITLE.search(meta.get('title') or '') else []), float).reshape(-1, 2)
        sig['parked'] = np.array(parked_edges(path, sig, work_dir), float).reshape(-1, 2)
        sig['lots'] = np.array(parking_lots(path, sig, work_dir), float).reshape(-1, 2)
        sig['kerb'] = np.array(kerb_stops(path, sig, work_dir), float).reshape(-1, 2)
        sig['cross'] = cross_traffic(path, sig)
        sig['cadence'] = np.array(walk_cadence(video_id, sig), float).reshape(-1, 2)
        sig['repeat'] = np.array(repeated_frames(path, meta.get('duration')), float)
        sig['intro_end'] = np.array(clip_intro(path, meta.get('duration'), work_dir) or 0, float)
        sig['outro_start'] = np.array(clip_outro(path, meta.get('duration'), work_dir) or 0, float)
        sig['chapter_cuts'] = np.array(chapter_cuts(meta), float).reshape(-1, 2)
        sig['town_scene'] = np.array(town_scene_track(path, meta.get('duration'), work_dir), float).reshape(-1, 2)
        sig['night_scene'] = np.array(night_scene_track(path, sig, work_dir), float).reshape(-1, 2)
        sig['night_clip'] = np.array(night_clip_track(path, meta.get('duration'), work_dir), float).reshape(-1, 2)
        lit = np.array(light_spots_track(path, meta.get('duration')), float).reshape(-1, 3)
        sig['spots'], sig['lamp_spots'] = lit[:, :2], lit[:, [0, 2]]
        driver = driver_clip_track(path, sig.get('face', np.zeros(0)), work_dir)
        sig['driver_clip'] = np.array(driver, float).reshape(-1, 2)
        end = montage_end(sig)
        # read once: highlight captions and town labels (their frames kept for screen_locality)
        opened = os.path.join(out_dir, f'{video_id}_open.tmp')
        texts = opening_texts(video_id, keep_dir=opened)
        sig['screen_text'] = np.array(json.dumps({f'{t:.0f}': x for t, x in (texts or {}).items()}))
        # a dashcam that shows its rear camera now and then, captioned so (see rear_camera)
        mark = os.path.join(out_dir, REAR_MARK)
        if REAR_HINT.search(' '.join(' '.join(x) for x in (texts or {}).values())) or os.path.exists(mark):
            rear = rear_camera(video_id)
            sig['rear'] = np.array(rear or [], float).reshape(-1, 2)
            if rear:
                open(mark, 'w').close()
        sig['labelled_montage'] = np.array(caption_end(video_id, sig, texts) or (
            end if end is not None and montage_label(video_id, end) else 0), float)
        # a title card, channel promo or map often follows the montage (4 of 8 long "Coming Up Next" openings,
        # 2026-10-22: "THIKA ROAD", "SUBSCRIBE", Google Earth for 5-25 s): the drive starts after it
        cap = int(sig['labelled_montage'])
        if cap and (after := clip_intro(path, meta.get('duration'), work_dir, max_s=30, start=cap)):
            sig['labelled_montage'] = np.array(after, float)
        # a map of the drive in the opening, else in the outro: d0euWDDFVUY's Google Maps route at 40:16 (user,
        # 2026-11-04: "such maps can be used to derive accurate route")
        outro = float(sig['outro_start'])
        # (an opening's map whatever the title: RYIUjdOlMXw's "Driving to Aix en Provence" opens on "Marseille to
        # Aix-en-Provence" and a map of that route; user, 2026-11-13: "map on this frame shows route")
        if (m := map_frame(video_id, texts, opened)) or (signs and (
                outro and (m := map_frame(video_id, opening_texts(video_id, outro + 1, min(
                    outro + 61, float(meta.get('duration') or outro + 61))))))):
            sig['map_labels'], sig['map_line'] = np.array(json.dumps(m[0])), np.array(m[1], float)
        # ... else a map put into the drive, which propose cuts (insert_shots): lHIGyXyJeno's Google Maps route at
        # 1:18 (user, 2026-11-14: "such maps can be used to get the route")
        for a, b in ([] if 'map_labels' in sig else INSERT_CUT.findall('; '.join(propose(sig)[1]))[:2]):
            if (m := map_frame(video_id, opening_texts(video_id, int(a) + 2, max(int(b) - 1, int(a) + 3), step=3))):
                sig['map_labels'], sig['map_line'] = np.array(json.dumps(m[0])), np.array(m[1], float)
                break
        if signs and (read := read_signs(video_id, duration=meta.get('duration'))):
            sig['signs'] = np.array(json.dumps({str(t): x for t, x in read.items()}))
        elif not signs and (read := head_signs(video_id, meta.get('duration'),
                                               os.path.join(out_dir, f'{video_id}_head.tmp'))):
            sig['head_signs'] = np.array(json.dumps({str(t): x for t, x in read.items()}))
        overlay_signals(video_id, sig, meta['duration'], texts)
        sig['on_bus'] = np.array(title_vehicle(title_text(meta.get('title') or '')) == 1)
        ghost, urban = ghost_run.result() if ghost_run else ghost_now
        if ghost_run and ghost_why and 'out of memory' in ghost_why[0]:  # the GPU was full beside the others
            ghost, urban = ghost_and_urban(path)
        sig['ghost'] = ghost
        if urban is not None:
            sig['urban'], sig['street'] = urban[:, 0], urban[:, 1]
            if urban.shape[1] > 2:  # where road users sit (0 top, 1 bottom; NaN with none): see camera_tilt
                sig['object_y'] = np.where(urban[:, 2] >= 0, urban[:, 2] / 1000, np.nan)
            if urban.shape[1] > 4:  # a big person close by, a vehicle ahead (see walk_view)
                sig['walk_view'] = urban[:, 3:5]
        sig['side_forward'] = np.array(side_forward_track(path, sig, work_dir), float).reshape(-1, 2)
        sig['off_road'] = np.array(off_road_track(path, sig, work_dir), float).reshape(-1, 2)
    finally:
        stop_ghost.set()  # (left early, or failed: the YOLO pass ends too)
        _PROBED.pop(video_id, None)
        if 'ghost_job' in locals():
            ghost_job.shutdown(wait=True)
        hd_done(video_id)
        if keep and path.endswith('.mp4'):
            os.makedirs(os.path.join(out_dir, LOCAL_VIDEOS), exist_ok=True)
            shutil.move(path, os.path.join(out_dir, LOCAL_VIDEOS, f'{video_id}{LOCAL_KEPT}.tmp'))
        else:
            os.remove(path)
        os.rmdir(work_dir)
    sig['on_bus'] = np.array(title_vehicle(title_text(meta.get('title') or '')) == 1)
    segments, notes = night_from_title(*propose(sig), sig, meta.get('title'))
    np.savez_compressed(os.path.join(out_dir, f'{video_id}_signals.npz'), **sig)
    print(step_times_line(time.time() - started), flush=True)
    return {'meta': meta, 'segments': segments, 'notes': notes}


def video_reason(vid, out_dir, sig_path, meta, plan):
    """Why an analysed video is left out for its camera or as a walk, from its signals and contact sheet, else None:
    after its analysis, and before its costly steps by analyse_video's triage (see TRIAGE), which gives the same
    reasons from the signals it has then."""
    sheet, sig = os.path.join(out_dir, f'{vid}.jpg'), dict(np.load(sig_path))
    reason = None
    frames = sheet_frames(sheet)
    if inset_rectangle(frames):
        reason = 'another camera is shown in a corner of the picture (picture-in-picture)'
    elif (n_driver := driver_frames(frames)) >= DRIVER_SHEET_FRAMES:
        reason = f'the camera faces the driver (a big face in {n_driver} of {len(frames)} sampled frames)'
    elif not (driving := gps_drive(sig)) and (n_walk := walking_frames(
            sheet)) >= WALK_SHEET_FRAMES:
        reason = f'a walk, not a drive ({n_walk} of {len(frames)} sampled frames look taken on foot)'
    elif not driving and float(sig.get('step_bob', 0)) >= STEP_BOB_WALK:
        reason = (f"a walk, not a drive: the camera bobs at a walker's step rate "
                  f"({float(sig['step_bob']):.0%} of its shake)")
    elif not driving and (walked := bob_walk_share(sig)):
        reason = (f"a walk, not a drive: {walked[0]:.0%} of the camera's shake readings bob at a walker's step rate "
                  f"(their middle {walked[1]:.0%})")
    # (not a ride the title says is on a scooter or bicycle, in a bike lane or a park among people: 14
    # electric scooter rides of wanderer_youtube were so left out, the 3 reviewed ones approved)
    elif not driving and title_vehicle(title_text(meta['title'])) not in NON_MOTOR \
            and (seen := walk_view(sig)):
        reason = (f'a walk, not a drive: people close by in {seen[0]:.0%} of the frames, a vehicle ahead in '
                  f'only {seen[1]:.0%}')
    elif (not driving and n_walk >= WALK_SHEET_FEW
          and float(sig.get('step_bob', 0)) >= WALK_BATCH_BOB
          and (bob_share(sig) or 0) >= WALK_BATCH_HI):
        reason = (f"a walk, not a drive: {n_walk} of {len(frames)} sampled frames look taken on foot and the "
                  f"camera bobs at a walker's step rate ({float(sig['step_bob']):.0%} of its "
                  f"shake, {bob_share(sig):.0%} of the video at a walk's)")
    elif not driving and walk_no_stop(sig):
        reason = (f"a walk, not a drive: the camera bobs at a walker's step rate "
                  f"({float(sig['step_bob']):.0%} of its shake) and never stands {NO_STOP_S} s")
    # ... or never stands a second (never_stands) with WALK_SHEET_FEW+ contact sheet frames on foot, nobody
    # close by needed (hq1cQCEdCjg: courtyards of Simferopol; user, 2026-11-19: "walking"): of the reviewed
    # videos so judged 24 rejected walks and no approved one (without the frames: 2 approved test drives)
    elif (not driving and n_walk >= WALK_SHEET_FEW and not MOVING_TITLE.search(title_text(meta['title'] or ''))
          and never_stands(sig)):
        reason = (f"a walk, not a drive: {n_walk} of {len(frames)} sampled frames look taken on foot, and the "
                  f"camera bobs at a walker's step rate ({float(sig['step_bob']):.0%} of its "
                  "shake) and never stands still a second")
    # ... and in a batch mostly of walks, a title naming no vehicle or drive (AsQAgDtCWbw's showground walk
    # read as a drive by every check; user, 2026-10-21): of such reviewed videos 32 rejected, 2 approved
    elif (not driving and n_walk >= WALK_SHEET_FEW and not MOVING_TITLE.search(meta['title'] or '')
          and title_vehicle(title_text(meta['title'])) is None
          and (empty := empty_road(sig))):
        reason = (f'a walk, not a drive: {n_walk} of {len(frames)} sampled frames look taken on foot, a '
                  f'vehicle ahead in only {empty[0]:.0%} of the frames and {empty[1]:.1f} road users a frame, '
                  'and the title names no vehicle or drive')
    elif not driving and (share := walk_share(plan)) and not MOVING_TITLE.search(meta['title'] or ''):
        reason = (f'probably a walk: {share[0]} of {share[1]} long videos of this batch were walks and the '
                  'title names no vehicle or drive')
    elif dashboard_view(sheet):
        reason = 'filmed from inside the car: the dashboard fills the picture, not a dashcam view'
    elif pano_view(sheet, meta):
        reason = 'a 360° video: no forward view to cut'
    elif fast := overlay_speedup(sig) or repeat_speedup(sig):  # the cross traffic is a note: see below
        reason = fast
    else:
        reason = footage_problem(sig)
    return reason


def early_stale(vid, out_dir, sig_path, meta, plan):
    """Whether the video was left out at its analysis' triage (signals with 'early') for a reason that no longer
    holds: then it is analysed in full."""
    try:
        with np.load(sig_path) as z:
            if 'early' not in z.files:
                return False
    except (OSError, ValueError):
        return False
    return not video_reason(vid, out_dir, sig_path, meta, plan)


# a channel whose first WALK_CHANNEL_FIRST analysed videos were mostly walks (WALK_CHANNEL_FIRST_N of them: left out
# as walks, or proposed with the walk hint) has its other videos analysed only when the title names a drive or a
# vehicle (user, 2026-11-27: "make the processing faster"; of 50 such channels, 2,786 later analyses gave 259
# approved videos, 205 of them so titled: about 12 % of all analyses saved, 54 approved videos missed)
WALK_CHANNEL_FIRST, WALK_CHANNEL_FIRST_N = 20, 14


def walk_channel(plan):
    """How many of the channel's first WALK_CHANNEL_FIRST analysed videos were walks, when WALK_CHANNEL_FIRST_N or
    more, else 0."""
    first = [p for p in plan.values() if p.get('analysed')][:WALK_CHANNEL_FIRST]
    n = sum('walk' in (p.get('exclude') or '') or WALK_HINT in (p.get('note') or '') for p in first)
    return n if len(first) >= WALK_CHANNEL_FIRST and n >= WALK_CHANNEL_FIRST_N else 0


def drive_title_words(title):
    """Whether a title names a drive or a vehicle (MOVING_TITLE, title_vehicle)."""
    t = title or ''
    return bool(MOVING_TITLE.search(title_text(t).lower()) or MOVING_TITLE.search(t.lower())
                or title_vehicle(title_text(t)) is not None)


def sort_kept_copies(out_dir, plan):
    """The analysis copies left by analyse_video(keep=True) in out_dir (also by a batch that crashed): a video
    the plan {video: entry} proposes keeps its copy for the review page (LOCAL_KEPT), the others' are deleted."""
    folder = os.path.join(out_dir, LOCAL_VIDEOS)
    for name in os.listdir(folder) if os.path.isdir(folder) else []:
        if name.endswith(LOCAL_KEPT + '.tmp'):
            p = plan.get(name[:-len(LOCAL_KEPT + '.tmp')], {})
            path = os.path.join(folder, name)
            if 'entries' in p and not p.get('exclude'):
                os.replace(path, path[:-len('.tmp')])
            else:
                os.remove(path)


LONG_LATER_S = 3600  # videos longer than this wait for the very end (see process_channel)
# a video whose batch run_channels.py stopped as stuck (silent too long) STUCK_SKIP times is left out; the count is
# in STUCK_FILE, which run_channels.py writes (ETuz222qwKM, a 1.8 h livestream: its text reading outlasted the 45 min
# silence 83 times in a row on wsl5090, 2026-11-20/22; user, 2026-11-22: "skip after 2 timeouts")
STUCK_FILE, STUCK_SKIP = os.path.join('_output/proposals', 'stuck_videos.json'), 2


def stuck_counts():
    """{video id: how many times run_channels.py stopped its batch as stuck} from STUCK_FILE."""
    try:
        with open(STUCK_FILE) as f:
            counts = json.load(f)
        return counts if isinstance(counts, dict) else {}
    except (OSError, ValueError):
        return {}


MIN_UPLOAD_S = 300  # the paper requires source uploads of at least five minutes
# time-lapse in other languages too: "Voiture Conduite laps de temps (Driving in France) - Paris" (R0jImLnQ94k; user,
# 2026-12-02: "timelapse in title"), "Timelaps", "Zeitraffer", "en cámara rápida"; none is in a mapped video's title
PLANE_MOVE = r'(?:landing|taking[- ]off|take[- ]?off|taxi(?:i)?ng|taxing)'
EXCLUDE_TITLE = re.compile(r'walking tour|walk tour|city walk|time[- ]?laps(?:e|\b)|hyper-?laps(?:e|\b)|compilation'
                           r'|laps de temps|en accéléré|zeitraffer|cámara rápida|przyspieszon|ускоренн|таймлапс'
                           r'|タイムラプス|타임랩스|延时摄影|縮時'
                           r'|sped[- ]?up|speed(?:ed)?[- ]?up|fast[- ]?forward|\b\d(?:\.\d)?x speed\b|\bx\d speed\b'
                           r'|\bcrash|\baccident|multi[- ]?angle'  # multi-angle: 5k8awa6rpmA
                           # a plane's take-off or landing (SkbikiIbThU "Landing and Taxing Pudong Airport", user
                           # 2026-12-02: "view from plane"; 330 such titles, none approved)
                           rf'|\b{PLANE_MOVE}\b.{{0,40}}\b(?:airport|runway|airlines?)\b'
                           rf'|\b(?:airport|runway)\b.{{0,40}}\b{PLANE_MOVE}\b'
                           r'|\b(?:air|aero)plane\b|\bin[- ]?flight\b|\bwindow seat\b|\bplane (?:view|window|ride)\b'
                           r'|\bflight (?:from|to)\b|🛫|🛬', re.I)
# a computer game's drive: its name in the title, or the description plays "in" or "of" it or has a "Game:" line
# (vYpRsSmKY70: "the stunning roads of The Crew Motorfest"; user, 2026-11-02). Not a hashtag or keyword list ("#GTA6",
# "border crossing cyberpunk 2077" on real drives), nor a real drive before one ("Driving Real Tokyo Before Forza
# Horizon 6"). Of 79 reviewed or ruled-out videos it names, none was approved
GAMES = (r"(?:Forza(?: Horizon| Motorsport)|The Crew(?: Motorfest| 2)|(?:Euro|American) Truck Simulator|BeamNG"
         r"|Assetto Corsa|Gran Turismo \d|Test Drive Unlimited|Need for Speed|Grand Theft Auto|GTA ?(?:V|IV|VI|5|6)"
         r"|Cyberpunk 2077|Microsoft Flight Simulator|SnowRunner|My Summer Car|World of (?:Tanks|Warships)"
         r"|War Thunder)\b")
# ... and "ATS 1.61", "ATS Hauls #31", "ETS2 Mods" in the title, or "in The Crew" with its capitals (b4Aan_4h9Bg,
# r0ctADVtAVY; "the crew" is also people), or a sim rig listed ("GPU: ...", "Steering Wheel: Thrustmaster T300":
# DRfsc19XqFI and 2 more unwindingrides clips naming no game; user, 2026-11-03). None of these matches a mapped video
# (82,663 of them, 2026-11-03)
GAME_TITLE = re.compile(rf"(?<![#\w]){GAMES}|(?-i:\b(?:ATS|ETS ?2)\b)\s*(?:v?\d\.\d{{2}}|Hauls?|Mods?|Promods)\b",
                        re.IGNORECASE)
GAME_TEXT = re.compile(rf"(?<![#\w])(?<!real )game ?play\b|^\W*Game:|\b(?:in|of|playing|play)\s+(?:{GAMES}"
                       r"|(?-i:The Crew)\b)", re.IGNORECASE | re.MULTILINE)
# ... and a game's replay site linked in the description: vladukd's "master 430у", a World of Tanks battle in tank
# Object 430U, its description a link to wotreplays (RLpJXRoJZl8; user, 2026-12-01: "gaming video")
GAME_LINK = re.compile(r"\b(?:wotreplays\.\w+|replays\.wargaming\.net|tanks\.gg|wowsreplays\.com"
                       r"|thunderskill\.com)\b", re.IGNORECASE)
GAME_RIG = re.compile(r"^\W*(?:GPU|Graphics card|Steering wheel|Shifter|Pedals)\s*:"
                      r"|\b(?:Thrustmaster|Fanatec|Logitech G(?:29|92[03])|Moza R\d+|Simagic|Sim Master)\b",
                      re.IGNORECASE | re.MULTILINE)
# highway driving and road trips ("highways 160/191" too: nor-caldashcams); "via I-5" only passes along it on
# an otherwise urban drive
# ... "Interstate" alone too: "Open Tennessee Interstate With Natural Road Noise" (JvkVpSHG5Bg and the series; user,
# 2026-10-19: highway driving without any urban built-up areas, never to be offered)
HIGHWAY_TITLE = re.compile(r'(?i:road ?trip|\bhighways?\b|\bfreeways?\b|\bhwy\b|\bmotorways?\b|\bautobahn\b'
                           r'|(?<!via )\binterstates?\b)'
                           r'|(?<![Vv]ia )(?:\b[Ii]nterstate[- ]?|\bI[- ]?|\bi[- ])\d{1,3}\b'
                           r'|\bU\.?S\.?(?:\s?Route|\s?Rte\.?)?[- ]?\d{1,3}\b')  # US Route 9 (KD6ylENdMzA), US-101
# ... and a motorway by its number, British style ("M62 - Across The Pennines", heP1o2HEadk: a map's "Manchester"
# label at 0:06 made it Manchester all through; user, 2026-10-24: highway driving with no towns), A1(M) too; no car's
# model ("BMW M3", "Freightliner M2"). Of 63 reviewed such titles none naming no town was approved
MOTORWAY_TITLE = re.compile(r'(?<![\w-])M\d{1,3}(?:\s?\(M\))?(?![\w-])|\bA\d{1,4}\(M\)')
CAR_MODEL = re.compile(r'(?i)\b(?:bmw|e\d{2}|coupe|citro[eë]n|freightliner|mercury|mercedes|tolaccea|shorts)\b')


def motorway_title(title):
    """Whether a title names a motorway by its number (MOTORWAY_TITLE), not a car."""
    return bool(MOTORWAY_TITLE.search(title or '')) and not CAR_MODEL.search(title or '')


def highway_title(title):
    """Whether a title names a highway or motorway (HIGHWAY_TITLE, motorway_title)."""
    return bool(HIGHWAY_TITLE.search(title_text(title or '')) or motorway_title(title))


# held back for the very end, more widely than HIGHWAY_TITLE: whatever is likely highway or country driving
# (user, 2026-11-22: "be aggressive with leaving videos that are likely highway driving to later ... process as many
# videos with city driving as possible"): expressways in other languages, motorway junctions ("M5 J21 Weston to
# J25 Yeovil"), toll roads, rural and scenic roads
LATER_TITLE = re.compile(r'(?i:\bexpressways?\b|\bexpwy\b|\btollway\b|\btoll ?roads?\b|\bturnpike\b|\bparkways?\b'
                         r'|\bautoroutes?\b|\bautopistas?\b|\bautov[ií]as?\b|\bautostrad[ae]\b|\bautobahn(?:en)?\b'
                         r'|\bautocesta\b|\bd[aá]lnice\b|\bsnelweg\b|\bmotorv(?:ei|eg|äg|ej)\b|\bmoottoritie\b'
                         r'|\botoyol\b|\bautoestrada\b|\brodovia\b|\bcarretera\b|\bruta \d|\broute \d'
                         r'|шосе|шоссе|трас[аc]|автобан|автомагістраль|автомагистраль|autostrady|\bdroga ekspresowa\b'
                         r'|\brural\b|\bcountry ?(?:side|roads?|lanes?)\b|\bback ?roads?\b|\bmountain (?:roads?|pass)'
                         r'|\bscenic (?:drive|route|road|byway)s?\b|\bcross[- ]country\b|\blong[- ]distance\b)'
                         r'|高速|\bJ\d{1,2}[A-Z]?\b')


def later_title(title):
    """What in a title marks likely highway or country driving, held back for later (highway_title, LATER_TITLE),
    or None."""
    t = title_text(title or '')
    hit = HIGHWAY_TITLE.search(t) or (motorway_title(title) and MOTORWAY_TITLE.search(title)) or LATER_TITLE.search(t)
    return hit.group(0) if hit else None


# ... and the expressways of a title (not a ring road, a city's own: user, 2026-10-23), for the highway check at night
EXPRESSWAY_TITLE = re.compile(r'(?i:\bexpressways?\b|\bexpwy\b|\bexpy\b|\btollway\b|\bautoroutes?\b|\bautopistas?\b'
                              r'|\bautostrad[ae]\b|\bautobahn(?:en)?\b)|高速')
# walks and rides on boats are no vehicle type the dataset takes; a title that also says drive keeps the video.
# "Inside" is a walk through a building (8xybXtQ0LgA, "Inside Planet Hollywood Shop": none of 23 such titles kept)
# and "Waking Tour", "Waling Tour" are typos of a walk (1pNtxLv45JI, AW7T4eSiVRk)
NOT_DRIVING_TITLE = re.compile(r'\b(?:walk(?:s|ing|around|about)?|wa(?:king|ling) tour|walk-?through|inside'
                               r'|stroll(?:ing)?|hik(?:e|ing)|on foot'
                               # "Nightwalk", "#streetwalk" (rYay9j3Qz6g) and rides ("Water Coaster at AquaShow
                               # Waterpark", 10Ksl7aVmJo; user, 2026-10-19): no approved title has any of them
                               r'|(?:night|city|evening|morning|sunset|sunrise|rain|street|town|day|virtual)walks?'
                               r'|(?:roller|water)[- ]?coasters?|coasters?|water[- ]?slides?|water[- ]?parks?'
                               r'|aqua[- ]?parks?|theme park rides?'
                               r'|(?:boat|ferry) ride'
                               # "Walkaround" (n_fmYiLgcaI; user, 2026-10-17: none of 96 walk-around titles approved)
                               # boats (mcaow4mKo54: "Cruising on a Yatch in Dubai"; user, 2026-10-16); not ferries
                               # (Little Ferry, Dobbs Ferry are towns, and a drive onto a BC ferry was approved) nor a
                               # bare "boat" ("Studley boat park")
                               r'|yachts?|yatch|sail(?:ing|boat)|catamaran|speedboat|kayak\w*|canoe\w*|gondolas?'
                               r'|water taxi|cruise ship|(?:on|from) (?:a|the) boat|boat (?:trip|tour)'
                               # ... and from the water (XWN7bkaz4Zs: "Exploring Venice from the Water"; user,
                               # 2026-10-17); not a bare "canal" (Canal Street) or "ship" (Ship Bottom, NJ)
                               r'|(?:from|on) the water|vaporetto|water ?bus|(?:on|from) a ship|by (?:boat|ship)'
                               r'|canal (?:tour|cruise|ride)'
                               # a passenger on a bus, high up and often sideways
                               # (qEhvYWiNsX0: "Sight Seeing In Toronto
                               # ... On A Bus"; of 9 such titles reviewed or left out, none approved; user, 2026-10-13)
                               r'|sight ?-?seeing|tour bus|double[ -]?decker|hop[ -]on|open[ -]top'
                               r'|on (?:a|the) (?:city )?bus'
                               r'|bus (?:tour|ride)'
                               # trains and the like (VL7X5yOpuk0: "Riding Philadelphia's Market-Frankford Line";
                               # 2ZujrrW_EzY: "The Slow Train Through Rural Japan"; no approved title says train);
                               # "Metro" alone is mostly a metro area ("Omaha Metro Tour")
                               r'|subway|underground train|tram|streetcar|trolley|light rail|monorail|cable car'
                               # ... and a tram or bus line by its number in Dutch, German, French or Spanish ("Lijn 20
                               # Dam - Paulus Potterstraat", W_zlhKfzEAg and HjwGZqz7YlM: Amsterdam's tram 20; user,
                               # 2026-11-03: none of the 5 reviewed such titles approved), or a tram in those languages
                               r'|(?:lijn|linie|ligne|l[ií]nea)\s+\d+[a-z]?|tramway|stra(?:ß|ss)enbahn|tranv[ií]a'
                               r'|tramvaj|трамва\w*'
                               r'|funicular|(?:train|cab|railway|rail) (?:ride|view|journey)|trains?|railways?'
                               # ... London's DLR, Overground and Elizabeth Line by name, a driverless train ("NO
                               # DRIVER! Front Seat 4K Cinematic HDR DLR: Lewisham to Heron Quays", zaePFwXtR5Q,
                               # BPxVOrI2VJQ; user, 2026-12-03: "view from train"): no approved title has them; not the
                               # train emoji (approved Ploiești drives mark stations with them)
                               r'|DLR|overground|light railway|driverless (?:trains?|metros?|trams?)|elizabeth line'
                               r'|metro (?:ride|journey|line|train|exp)'
                               r'|(?:on|from|by) (?:the |\w+ )?metro(?! area)|riding\b[^|]*\bline)\b', re.I)
# drones and flights (tam7IqTDBTU: "Downtown Long Beach from above"; of 71 such titles none approved; user,
# 2026-10-15), even when the title says it is a drive: "Ajmer Jaipur highway driving in a van: View from the air ...
# seen aerially"
# (CHxfYbsJjDs; user, 2026-10-28; none approved of the 4 reviewed drone titles that say "driving", nor of the 48
# reviewed titles the words added then take)
AERIAL_TITLE = re.compile(r"\b(?:drones?|aerials?|aerially|from above|bird'?s?[- ]eye|birds?'? ?view"
                          r"|fly(?:ing)? over|fpv|(?:from|through) the (?:air|sky|skies)"
                          # "Flying in the Night Sky | LONDON 4K", "NIGHT LONDON SKY 4K" (Uyz-Ozl-zk4, BQ_A5nEFitA,
                          # oGoX29CaodE; user, 2026-11-09): none of the reviewed such titles approved
                          r"|flying (?:in|over|above|around|through|across|high|low|from|to|into|down|past)"
                          r"|night (?:\w+ ){0,2}sky"
                          r"|from (?:a|the) (?:plane|helicopter)|helicopter (?:ride|tour|flight|view))\b",
                          re.IGNORECASE)
# a comparison of dash cams shows their two pictures together: "Сравнение видеорегистраторов: Garmin Dash Cam Mini 2
# и VIOFO A119 MINI 2", one above the other (nggxUWeSdgk; user, 2026-11-09: "2 videos on top of each other. such
# videos should not be added")
CAMERA_COMPARE = re.compile(r'\b(?:comparison|compared?|сравнение|порівняння|vergleich|comparaison'
                            r'|confronto|comparaci[oó]n|porównanie|karşılaştırma)\b', re.IGNORECASE)
DASHCAM_WORD = re.compile(r'dash ?cams?|видеорегистратор\w*|відеореєстратор\w*|\b(?:viofo|garmin|70mai|blackvue'
                          r'|thinkware|nextbase|vantrue|redtiger|azdome|rexing|ddpai)\b', re.IGNORECASE)
# national parks and forests have no urban driving (yHEDro64z0Y, Zion; none of 28 such titles was approved)
NATURE_TITLE = re.compile(r'\b(?:national|state|provincial|regional) (?:park|forest|monument|seashore|recreation area'
                          r'|preserve)s?\b|\bnational parks?\b|\bwilderness\b|\bscenic byway\b', re.I)
DRIVING_TITLE = re.compile(r'\bdriv(?:e|es|ing)\b|\bdashcam\b', re.I)
# ... but a street's name is no drive: "Walking in Heavy Rain at Marine Drive, Mumbai", "Rodeo Drive" (aegJGfYgRJY;
# user, 2026-10-19), unless the word before says how one drives ("Highway Drive", "Night Drive")
STREET_DRIVE = re.compile(r"\b([A-Z][\w'’]+) (?:Drive|Dr)\b\.?")


def says_drive(title):
    """Whether a title says it is a drive (DRIVING_TITLE), a street named "... Drive" aside."""
    return bool(DRIVING_TITLE.search(STREET_DRIVE.sub(
        lambda m: m.group(0) if m.group(1).lower() in NOT_PLACE | {'highway', 'freeway', 'motorway', 'nigh', 'country',
                                                                   'coastal', 'scenic', 'city', 'day', 'test', 'long'}
        else ' ', title or '')))


def unlocated(plan):
    """The videos of a plan with segments to decide whose localities the run has not looked up yet (no "located",
    no locality, nothing decided)."""
    return {p['video'] for p in plan if 'entries' in p and not p.get('located')
            and not any(e.get('locality') for e in p['entries'])
            and not any(s.get('decision') or s.get('applied') for e in p['entries'] for s in e['segments'])}


def batch_processing(plan_dir):
    """Whether the channel run of this batch folder is still going (channels.json beside it says "processing")."""
    try:
        with open(os.path.join(os.path.dirname(plan_dir), 'channels.json')) as f:
            state = json.load(f)
    except (OSError, ValueError):
        return False
    return any(c.get('name') == os.path.basename(plan_dir) and c.get('status') == 'processing'
               for c in state.values())


def usual_locality(plan, share=0.5, min_videos=5):
    """[locality, state, country] of more than half the channel's reviewed videos (at least min_videos of them),
    else None: CuseVegas drives mostly in Las Vegas, so a drive to "T-Mobile Arena" is there (gkGtNPzzeJ8)."""
    counts = Counter()
    for p in plan.values():
        locs = {tuple(e['locality']) for e in p.get('entries', []) if e.get('locality')
                and any(s.get('applied') or s.get('decision') == 'approve' for s in e['segments'])}
        counts.update(locs)
    total = sum(counts.values())
    if total < min_videos or not counts:
        return None
    loc, n = counts.most_common(1)[0]
    return loc if n > share * total else None


_NAMED_TOWNS = {}


def channel_named_town(out_dir, df, country, min_videos=5, share=0.25):
    """(locality, videos naming it, the channel's videos) of the mapping's town in country that the channel's own
    titles and descriptions (its *_meta.json in out_dir) name most, when at least min_videos and share of them do and
    twice as many as the next town; else None. Only a hint for a video naming no place: livenewzealand's
    Rv5C2sBw9wY ("17 January 2025") names nothing, 22 of its 75 videos say #hamilton (user, 2026-12-03). Taken as the
    locality it was right for 81% of reviewed such videos, and 4 of 15 of channels with few reviews (travelling
    channels name home), so it goes in the note only (user, 2026-12-03: "note only")."""
    if not country:
        return None
    key = (out_dir, country, len(df))
    if key not in _NAMED_TOWNS:
        names = {}
        for _, r in df[df['country'] == country].iterrows():
            for n in [r['locality'], *add_video._parse_flat_list_cell(r.get('locality_aka', ''))]:
                if len(k := _name_key(n)) >= 4:
                    names.setdefault(k, r['locality'])
        rx = re.compile(r'(?<!\w)(' + '|'.join(sorted(map(re.escape, names), key=len, reverse=True)) + r')(?!\w)') \
            if names else None
        counts, total = Counter(), 0
        for path in glob.glob(os.path.join(out_dir, '*_meta.json')):
            try:
                with open(path) as f:
                    meta = json.load(f)
            except (OSError, ValueError):
                continue
            total += 1
            text = _name_key(f"{meta.get('title') or ''} {meta.get('description') or ''}")
            counts.update({names[m] for m in rx.findall(text)} if rx else set())
        _NAMED_TOWNS[key] = (counts, total)
    counts, total = _NAMED_TOWNS[key]
    (top, n), *rest = counts.most_common(2) or [(None, 0)]
    if top and n >= min_videos and n >= share * total and n >= 2 * (rest[0][1] if rest else 0):
        return top, n, total
    return None


def channel_towns(channel_id, df):
    """[[locality, state, country]] of the channel's videos in the mapping."""
    out = set()
    for _, row in df.iterrows():
        if any(add_video._normalize_optional_text(c) == channel_id
               for c in add_video._parse_flat_list_cell(row.get('channel', ''))):
            out.add((row['locality'], row['state'] if isinstance(row['state'], str) else None, row['country']))
    return [list(x) for x in sorted(out, key=str)]


# where a drive comes from: "approach from Montpellier", "Arrival from Lancaster", "Entering Sharjah from Dubai"
CAME_FROM = (r"\b(?:approach(?:ing|es)?|arriv(?:al|ing|es)|entrance|entering|descent|coming|returning)\s+"
             r"(?:[\w'-]+\s+)?from\s+(?:the\s+)?")


def came_from(title, name):
    """Whether a title names a place only as where its drive comes from: not in a route "from A to B" (FROM_TO) or
    "A to B" ("Calais to Croatia by Car ... descent from Brenner" is no Calais: 0Hmo2zfQtOc)."""
    return bool(name and re.search(CAME_FROM + re.escape(name) + r'\b', title or '', re.IGNORECASE)
                and not re.search(r"\b\w+\s+to\s+[A-Z]", title or '')
                and not any(r.search(title or '') for r in FROM_TO))


def own_town(towns, title):
    """The one town of towns (channel_towns) a title names as a word, None when none or several names."""
    named = [t for t in towns if isinstance(t[0], str) and len(t[0]) > 2
             and re.search(rf'(?<![\w-]){re.escape(t[0])}(?![\w-])', title or '', re.IGNORECASE)]
    return named[0] if len(named) == 1 else None


MAPPED_USUAL_SHARE = 0.9  # see mapped_usual


def mapped_usual(channel_id, df, share=MAPPED_USUAL_SHARE, min_videos=5):
    """[locality, state, country] of more than share of the channel's videos in the mapping (at least min_videos of
    them), else None: a new batch of a channel has no reviews for usual_locality yet (lost394, 38 of its 39 mapped
    videos in Chengdu: SzoUziKlB8Y, "Why Do Chinese Like to Make Money?", had no locality; user, 2026-10-28). Of
    1,639 reviewed videos of channels over 90% in one locality (the video left out) 1,593 are there; most others
    name their place."""
    counts = Counter()
    for _, row in df.iterrows():
        n = sum(add_video._normalize_optional_text(c) == channel_id
                for c in add_video._parse_flat_list_cell(row.get('channel', '')))
        if n:
            counts[(row['locality'], row['state'] if isinstance(row['state'], str) else None, row['country'])] += n
    total = sum(counts.values())
    if not channel_id or total < min_videos:
        return None
    loc, n = counts.most_common(1)[0]
    return list(loc) if n > share * total else None


def channel_folder(url):
    """The channel's folder name under _output/proposals: its handle or id, without the path or a query
    (UCjaZ_Lko0XB49cCs-bnlz4A?source_ve_path=... from a link copied off an embed). A channel that already has a
    folder under another name keeps it, whichever way the link names it (user, 2026-10-13: ChillDrive09, done by
    its handle on 2026-10-03, came back from the subscriptions as /channel/UCWoo_I-Q2X9HmTwmkMTtGOg and was
    proposed again from scratch)."""
    name = re.sub(r'^.*youtube\.com/(?:channel/|c/|user/)?@?', '', url.strip())
    name = re.sub(r'\W+', '_', re.split(r'[/?#]', name)[0])
    if os.path.isdir(os.path.join(HERE, '_output', 'proposals', name)):
        return name
    cid = re.search(r'/channel/(UC[\w-]+)', url)
    cid = cid.group(1) if cid else _known_channel_id(url)
    return _channel_folders().get(cid, name) if cid else name


def _known_channel_id(url):
    """The channel id refresh_queue.py found for a sheet URL (_output/subscriptions/channel_ids.json), or None."""
    try:
        with open(os.path.join(HERE, '_output', 'subscriptions', 'channel_ids.json')) as f:
            return json.load(f).get(url.strip())
    except (OSError, ValueError):
        return None


@functools.cache
def read_meta(path):
    """A video's saved metadata, or None when it is missing or unreadable (an empty file left by a full disk:
    wsl5090 2026-11-24 03:07, both workers crashed on it every 15 min until it was removed)."""
    try:
        with open(path) as f:
            meta = json.load(f)
    except (OSError, ValueError):
        return None
    return meta if isinstance(meta, dict) else None


def write_meta(path, meta):
    """Saves a video's metadata whole or not at all (through a .tmp file), so a full disk leaves no empty file."""
    with open(path + '.tmp', 'w') as f:
        json.dump(meta, f)
    os.replace(path + '.tmp', path)


def _channel_folders():
    """{channel id: folder name} of the channel folders, from a metadata file of each."""
    root, out = os.path.join(HERE, '_output', 'proposals'), {}
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        for meta in sorted(glob.glob(os.path.join(root, name, '*_meta.json')))[:3]:
            try:
                with open(meta) as f:
                    cid = json.load(f).get('channel_id')
            except (OSError, ValueError):
                continue
            if cid:
                out.setdefault(cid, name)
                break
    return out


def list_channel(url):
    """Video ids of a channel URL as written in the channels sheet (bare channel, /videos or /search?query=)."""
    bare = re.match(r'(https?://(?:www\.)?youtube\.com/(?:@[^/?]+|channel/[^/?]+))/?(?:\?.*)?$', url.strip())
    if bare:
        url = bare.group(1) + '/videos'
    entries = json.loads(_yt_dlp('--flat-playlist', '-J', url.strip())).get('entries') or []
    return [e['id'] for e in entries if e and len(e.get('id') or '') == 11]


YT_API = 'https://www.googleapis.com/youtube/v3/'
NIGHT_TITLE = re.compile(r'\bnight\b|\bnocturn|\bat dusk\b|\bafter dark\b', re.I)
# ... not a drive from day into night (GfIK2UBw51A: "Sunset Time Drive … Golden Hour to Night"; 2026-10-16)
DAY_TO_NIGHT_TITLE = re.compile(r'\bsunset\b|\bgolden hour\b|\binto (?:the )?night\b|\bto night\b'
                                r'|\bday (?:in)?to night\b', re.I)
NIGHT_TITLE_MAX_SKY = 140  # median sky brightness of a video plainly in daylight (night titles reviewed: 7-73)


def _api_key():
    try:
        return common.get_secrets('youtube_api_key')
    except (KeyError, OSError):
        return ''


def _api(endpoint, **params):
    """GET one YouTube Data API endpoint; errors never include the request URL, which carries the key."""
    key = _api_key()
    if not key:
        raise RuntimeError('no YouTube Data API key: add it to the secret file as "youtube_api_key"')
    try:
        r = requests.get(YT_API + endpoint, params={**params, 'key': key}, timeout=30)
    except requests.RequestException as e:
        raise RuntimeError(f'YouTube Data API {endpoint}: {type(e).__name__}') from None
    if r.status_code != 200:
        raise RuntimeError(f"YouTube Data API {endpoint}: {r.json().get('error', {}).get('message', r.status_code)}")
    return r.json()


def _api_pages(endpoint, items_key, **params):
    out, token = [], None
    while True:
        d = _api(endpoint, **params, **({'pageToken': token} if token else {}))
        out += d.get(items_key, [])
        token = d.get('nextPageToken')
        if not token:
            return out


def list_channel_api(url):
    """Video ids of a channel URL from the YouTube Data API: its uploads, or its search results for ?query=."""
    m = re.search(r'/channel/(UC[\w-]{22})', url)
    if m:
        channel = m.group(1)
    else:
        handle = re.search(r'/@([^/?]+)', url)
        items = _api('channels', part='id', forHandle='@' + unquote(handle.group(1))).get('items') if handle else None
        # a handle the channel gave up: its id from before (justdrivenwalk, a handle no more; user, 2026-10-24)
        channel = items[0]['id'] if items else _known_channel_id(url)
        if not channel:
            raise RuntimeError(f'no channel found for {url}')
    query = parse_qs(urlparse(url).query).get('query', [None])[0]
    if query:  # search costs 100 quota units per page of 50 (10,000 a day are free)
        found = _api_pages('search', 'items', part='id', channelId=channel, q=query, type='video', maxResults=50)
        ids = [i['id']['videoId'] for i in found]
    else:
        found = _api_pages('playlistItems', 'items', part='contentDetails', playlistId='UU' + channel[2:],
                           maxResults=50)
        ids = [i['contentDetails']['videoId'] for i in found]
    return list(dict.fromkeys(ids))


def _iso_seconds(duration):
    """'PT1H2M3S' (also with days) -> 3723."""
    parts = re.fullmatch(r'P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?', duration or '')
    if not parts:
        return None
    d, h, m, s = (int(x or 0) for x in parts.groups())
    return ((d * 24 + h) * 60 + m) * 60 + s


def fetch_metadata_api(video_ids):
    """Metadata for many videos, 50 per request (1 quota unit each), in the same shape as fetch_metadata."""
    out = {}
    for i in range(0, len(video_ids), 50):
        # the player part's embed size follows the video's own proportions, which reveals portrait videos
        for v in _api('videos', part='snippet,contentDetails,player,recordingDetails',
                      id=','.join(video_ids[i:i + 50]), maxWidth=1000).get('items', []):
            sn, pl, rd = v['snippet'], v.get('player', {}), v.get('recordingDetails') or {}
            at = rd.get('location') or {}
            day = add_video.youtube_day(sn['publishedAt']).strftime('%Y-%m-%d') if sn.get('publishedAt') else ''
            out[v['id']] = {
                'id': v['id'], 'title': sn.get('title'), 'duration': _iso_seconds(v['contentDetails'].get('duration')),
                'upload_date': f'{day[8:10]}{day[5:7]}{day[:4]}' if day else None, 'channel_id': sn.get('channelId'),
                'live_status': {'live': 'is_live', 'upcoming': 'is_upcoming'}.get(sn.get('liveBroadcastContent')),
                'description': sn.get('description') or '', 'chapters': [],
                'width': int(pl['embedWidth']) if pl.get('embedWidth') else None,
                'height': int(pl['embedHeight']) if pl.get('embedHeight') else None,
                'location': rd.get('locationDescription'), 'tags': sn.get('tags') or [],
                **({'location_point': [at['latitude'], at['longitude']]}
                   if at.get('latitude') is not None and at.get('longitude') is not None else {}),
            }
    return out


TRANSLATIONS = os.path.join('_output', 'proposals', 'translations.json')  # text -> English, kept per machine
ENGLISH_HINT = re.compile(r'\b(?:the|in|to|of|and|from|with|at|drive|driving|walk|walking|night|tour|city|road)\b',
                          re.I)


# for the review page: text -> [English, its language], '' where English already
SHOWN_TRANSLATIONS = os.path.join('_output', 'proposals', 'translations_shown2.json')
_SHOWN_LOCK = threading.Lock()
_SHOWN_PAUSE = [0.0]  # Google refused (429, too many asks): none asked until then
SHOWN_PAUSE_S = 600


def _shown(out, text):
    """'' when a "translation" is the text itself, near enough: Google calls a title of road numbers English and
    translates it all the same (wBWyY5C32uo's Chinese), and gives an English title back with a space less
    (QtUPn385Kw8; user, 2026-10-20)."""
    def norm(x):
        return ' '.join(x.lower().split())
    return '' if difflib.SequenceMatcher(None, norm(out), norm(text)).ratio() >= 0.9 else out


def _language(code):
    """The English name of a language code from Google Translate ("ko", "zh-TW", "tl"), '' for none or English."""
    if not code or code == 'en':
        return ''
    lang = pycountry.languages.get(alpha_2=code.split('-')[0].lower())
    return getattr(lang, 'name', None) or code


def shown_english(text, keep=()):
    """(text in English, the name of its language) for the review page, ('', '') when Google Translate finds it
    English already, ('', None) when it does not answer (the page asks again a minute later: a-2n5VOa_so's Arabic
    title stayed untranslated while Google refused; user, 2026-10-27; none asked for SHOWN_PAUSE_S after a
    refusal). The names in
    keep (the video's localities) stay as written: Google made Ätran "Eating" (xm3AthgwvB0; user, 2026-10-22). Kept
    in SHOWN_TRANSLATIONS."""
    text = (text or '').strip()
    if not text:
        return '', ''
    keep = sorted({k for k in keep if k and k in text}, key=len, reverse=True)
    key = text + ('\x00' + '|'.join(keep) if keep else '')
    with _SHOWN_LOCK, contextlib.suppress(OSError, ValueError), open(SHOWN_TRANSLATIONS) as f:
        known = json.load(f)
        if key in known:
            out, lang = known[key]
            return _shown(out, text), lang
    asked = text
    for i, k in enumerate(keep):  # placeholders Google leaves alone
        asked = asked.replace(k, f'§{i}§')
    if time.time() < _SHOWN_PAUSE[0]:
        return '', None
    try:
        # Google's two free endpoints: the second answers while the first refuses (429; user, 2026-10-20:
        # wBWyY5C32uo's title stayed untranslated)
        r = requests.post('https://translate.googleapis.com/translate_a/single', timeout=20, data={'q': asked[:5000]},
                          params={'client': 'gtx', 'sl': 'auto', 'tl': 'en', 'dt': 't'})
        if r.ok:
            data = r.json()
            out, code = ''.join(part[0] for part in data[0] if part and part[0]), data[2]
        else:
            r = requests.post('https://translate.googleapis.com/translate_a/t', timeout=20, data={'q': asked[:5000]},
                              params={'client': 'gtx', 'sl': 'auto', 'tl': 'en'})
            if r.status_code == 429:
                _SHOWN_PAUSE[0] = time.time() + SHOWN_PAUSE_S
            if not r.ok:
                return '', None
            first = r.json()[0]  # [English, language], or English alone
            out, code = (first[0], first[1]) if isinstance(first, list) else (first, None)
        for i, k in enumerate(keep):
            out = out.replace(f'§{i}§', k)
        out = _shown(out, text)
        lang = _language(code) if out else ''
    except (requests.RequestException, ValueError, IndexError, TypeError):
        return '', None
    with _SHOWN_LOCK:
        try:
            with open(SHOWN_TRANSLATIONS) as f:
                known = json.load(f)
        except (OSError, ValueError):
            known = {}
        known[key] = [out, lang]
        with contextlib.suppress(OSError):
            with open(SHOWN_TRANSLATIONS + '.tmp', 'w') as f:
                json.dump(known, f, ensure_ascii=False)
            os.replace(SHOWN_TRANSLATIONS + '.tmp', SHOWN_TRANSLATIONS)
    return out, lang


@functools.lru_cache(maxsize=None)
def english(text):
    """text in English (Google Translate's free endpoint, no key; user 2026-10-11: BonBonB Phương's Vietnamese
    titles), '' when it already reads as English or the endpoint does not answer. Kept in TRANSLATIONS."""
    text = (text or '').strip()
    # a few English words in a title mostly in another script do not make it English: "대전🚗 학하동에서 대전IC까지 |
    # ... | 4K KOREA ROAD DRIVE ASMR" names Daejeon in Korean only (-skIv2BqaHY; user, 2026-10-22)
    letters = re.findall(r'[^\W\d_]', text)
    latin = sum(c.isascii() or '\u00c0' <= c <= '\u024f' for c in letters) / max(len(letters), 1)
    if not text or ENGLISH_HINT.search(text) and latin >= 0.7:
        return ''
    try:
        with open(TRANSLATIONS) as f:
            known = json.load(f)
    except (OSError, ValueError):
        known = {}
    if text in known:
        return known[text]
    try:
        r = requests.get('https://translate.googleapis.com/translate_a/single', timeout=15,
                         params={'client': 'gtx', 'sl': 'auto', 'tl': 'en', 'dt': 't', 'q': text[:1000]})
        if r.ok:
            out = ''.join(part[0] for part in r.json()[0] if part and part[0])
        else:  # refused (429: too many asks): Google's other endpoint, else asked again next time
            r = requests.post('https://translate.googleapis.com/translate_a/t', timeout=15, data={'q': text[:1000]},
                              params={'client': 'gtx', 'sl': 'auto', 'tl': 'en'})
            if not r.ok:
                return ''
            first = r.json()[0]
            out = first[0] if isinstance(first, list) else first
    except (requests.RequestException, ValueError, IndexError, TypeError):
        return ''
    known[text] = out = '' if out.strip().lower() == text.lower() else out
    with contextlib.suppress(OSError):
        with open(TRANSLATIONS + '.tmp', 'w') as f:
            json.dump(known, f, ensure_ascii=False)
        os.replace(TRANSLATIONS + '.tmp', TRANSLATIONS)
    return out


def title_text(title):
    """A title for the title checks: as written plus its English translation when it is in another language."""
    title = title or ''
    return f'{title} | {translated}' if (translated := english(title)) else title


# a description opening on a walk, under a title naming no vehicle or drive: "Walk through Jenins, a fairytale
# wine-growing village" (jXfTGRPt3TY; user, 2026-11-15: "walking"), not "walking/driving in Tehran". Of reviewed such
# videos one rejected (that one) and none approved, besides 625 left out anyway
WALK_DESC = re.compile(r"^\W*(?:an? |our |my |this )?(?:walk(?:ing)?(?: tour)?|stroll(?:ing)?|spaziergang|rundgang"
                       r"|promenade|paseo|passeggiata)\b(?!\s*/\s*driv|\s+(?:and|or|&)\s+driv)", re.IGNORECASE)
# ... and a description calling it drone footage: "Here's a drone video we shot from the back seat of a Tesla"
# (55LKg7LM-N4; user, 2026-11-15: "drone footage"), a drone named. Of reviewed such videos 2 rejected and none
# approved, besides 100 left out anyway
AERIAL_DESC = re.compile(r"\b(?:(?:a|our|my|this) drone (?:video|footage|shot|flight)"
                         r"|drone (?:video|footage) (?:of|we|i)"
                         r"|(?:shot|filmed|recorded|captured) (?:with|by|from|using) (?:a |my |our |the )?(?:dji )?"
                         r"drone|DJI (?:Mavic|Mini \d|Air \d|Avata|FPV|Phantom|Inspire)|FPV drone)", re.IGNORECASE)


def walk_description(title, description):
    """The opening of a description saying the video is a walk (WALK_DESC), its first two lines but the title's."""
    lines = [x.strip() for x in (description or '').split('\n') if x.strip()]
    lines = [x for x in lines if x.lower() != (title or '').strip().lower()][:2]
    return next((hit.group(0).strip(' -|:') for x in lines if (hit := WALK_DESC.search(x))), None)


def exclusion_reason(meta):
    """Why the protocol rules a video out from its metadata alone, or None."""
    if (meta.get('duration') or 0) < MIN_UPLOAD_S:
        return f"{(meta.get('duration') or 0) / 60:.1f} min, under the 5 min minimum"
    if meta.get('live_status') in ('is_live', 'is_upcoming'):
        return 'live or upcoming stream'
    if meta.get('width') and meta.get('height') and meta['height'] > meta['width']:
        return 'portrait (phone) video'
    title = title_text(meta.get('title'))
    hit = EXCLUDE_TITLE.search(title)
    if hit:
        return f"title mentions '{hit.group(0)}'"
    hit = AERIAL_TITLE.search(title)
    if hit:
        return f"drone or flight footage (title mentions '{hit.group(0)}')"
    if (hit := AERIAL_DESC.search(meta.get('description') or '')):
        return f"drone footage (the description says '{hit.group(0)}')"
    if not MOVING_TITLE.search(title) and title_vehicle(title) is None \
            and (walk := walk_description(meta.get('title'), meta.get('description'))):
        return f"a walk, not a drive (the description opens with '{walk}')"
    if CAMERA_COMPARE.search(title) and DASHCAM_WORD.search(title):
        return 'a comparison of cameras (two pictures shown together, side by side or one above the other)'
    hit = (GAME_TITLE.search(title) or GAME_TEXT.search(f"{title}\n{meta.get('description') or ''}")
           or GAME_RIG.search(meta.get('description') or '') or GAME_LINK.search(meta.get('description') or ''))
    if hit and not re.search(r'\breal\b', title, re.IGNORECASE):
        return f"a computer game (mentions '{hit.group(0).strip()}')"
    hit = NOT_DRIVING_TITLE.search(title)
    if hit and not says_drive(title):
        return f"not a drive (title mentions '{hit.group(0)}')"
    hit = NATURE_TITLE.search(title)
    if hit:
        return f"a drive through a park or nature area, no urban driving (title mentions '{hit.group(0)}')"
    return None


US_NAMES = {'united states', 'united states of america', 'usa', 'us'}


def us_title(title):
    """A title naming a place in the US: the country, a state (not Georgia, also a country: "Tbilisi, Georgia") or
    a state's code after a comma ("Miami, FL"). Such videos of channels elsewhere wait for the US step (user,
    2026-10-16)."""
    t = english_states(title or '')
    states = '|'.join(re.escape(x) for x in add_video.US_STATE_CODES if x != 'georgia')
    codes = '|'.join(sorted(set(add_video.US_STATE_CODES.values())))
    return bool('United States' in title_countries(title) or re.search(r'\bU\.?S\.?A\b', t)
                or re.search(rf'\b(?:{states})\b', t, flags=re.I) or re.search(rf',\s*(?:{codes})\b', t))


# everyday names of countries the mapping writes otherwise (not Holland: the Holland Tunnel), and the nations of the
# United Kingdom, not after "New" ("New England", "New South Wales": ALIAS_NAMED_BEFORE): "Slow TV - 4k - England by
# Road - Glous" was looked up as a place near the channel's home and found in Riccione (kpGeawJLR3o; user,
# 2026-11-17)
COUNTRY_ALIASES = {'England': 'United Kingdom', 'Scotland': 'United Kingdom', 'Wales': 'United Kingdom',
                   'Northern Ireland': 'United Kingdom', 'Turkey': 'Türkiye', 'Czech Republic': 'Czechia',
                   'Ivory Coast': "Côte d'Ivoire",
                   'Swaziland': 'Eswatini', 'Burma': 'Myanmar', 'East Timor': 'Timor-Leste',
                   'Cape Verde': 'Cabo Verde', 'UAE': 'United Arab Emirates',
                   # the two Congos by their everyday names, French ones too ("République démocratique du Congo
                   # Goma Centre ville", JX_e7moqgkE: its "République" was Paris; user, 2026-12-05: "city in
                   # title"); "Congo" alone may be either
                   # (not "RDC", "DRC": "RDC raj nagar market | Ghaziabad" is Raj Nagar District Centre, 8jxAwWWfnJ0)
                   'DR Congo': 'Congo (Democratic Republic)', 'RD Congo': 'Congo (Democratic Republic)',
                   'Democratic Republic of the Congo': 'Congo (Democratic Republic)',
                   'Democratic Republic of Congo': 'Congo (Democratic Republic)',
                   'République démocratique du Congo': 'Congo (Democratic Republic)',
                   'République Démocratique du Congo': 'Congo (Democratic Republic)',
                   'Congo-Kinshasa': 'Congo (Democratic Republic)', 'Congo Kinshasa': 'Congo (Democratic Republic)',
                   # (not "Republic of the Congo": the end of "Democratic Republic of the Congo")
                   'République du Congo': 'Congo (Congo-Brazzaville)',
                   'Congo-Brazzaville': 'Congo (Congo-Brazzaville)', 'Congo Brazzaville': 'Congo (Congo-Brazzaville)',
                   # German and Swedish names (FEMFiA4SJF4: "Bratislava Slovakien"; user, 2026-10-17)
                   'Deutschland': 'Germany', 'Tyskland': 'Germany', 'Österreich': 'Austria', 'Österrike': 'Austria',
                   'Schweiz': 'Switzerland', 'Italien': 'Italy', 'Frankreich': 'France', 'Frankrike': 'France',
                   'Spanien': 'Spain', 'Kroatien': 'Croatia', 'Ungarn': 'Hungary', 'Ungern': 'Hungary',
                   'Tschechien': 'Czechia', 'Tjeckien': 'Czechia', 'Polen': 'Poland', 'Slowakei': 'Slovakia',
                   'Slovakien': 'Slovakia', 'Slowenien': 'Slovenia', 'Slovenien': 'Slovenia', 'Serbien': 'Serbia',
                   'Rumänien': 'Romania', 'Bulgarien': 'Bulgaria', 'Griechenland': 'Greece', 'Grekland': 'Greece',
                   'Türkei': 'Türkiye', 'Turkiet': 'Türkiye', 'Niederlande': 'Netherlands',
                   'Nederländerna': 'Netherlands', 'Belgien': 'Belgium', 'Dänemark': 'Denmark', 'Danmark': 'Denmark',
                   'Schweden': 'Sweden', 'Sverige': 'Sweden', 'Norwegen': 'Norway', 'Norge': 'Norway',
                   'Finnland': 'Finland', 'Russland': 'Russia', 'Ryssland': 'Russia', 'Litauen': 'Lithuania',
                   'Lettland': 'Latvia', 'Estland': 'Estonia', 'Bosnien': 'Bosnia and Herzegovina',
                   # the countries' own, Romance and other everyday names (sFkpN_MHn34: "… by Car • Italia 2022" was
                   # looked up as a place and found in Brazil, the channel's home; user, 2026-10-23)
                   'Italia': 'Italy', 'Italie': 'Italy', 'Itália': 'Italy', 'España': 'Spain', 'Espanha': 'Spain',
                   'Espagne': 'Spain', 'Spagna': 'Spain', 'Alemania': 'Germany', 'Alemanha': 'Germany',
                   'Allemagne': 'Germany', 'Germania': 'Germany', 'Francia': 'France', 'França': 'France',
                   'Brasil': 'Brazil', 'Brésil': 'Brazil', 'México': 'Mexico', 'Messico': 'Mexico', 'Polska': 'Poland',
                   'Polonia': 'Poland', 'Pologne': 'Poland', 'Česko': 'Czechia', 'Česká republika': 'Czechia',
                   'Chequia': 'Czechia', 'Nederland': 'Netherlands', 'Países Bajos': 'Netherlands', 'Suomi': 'Finland',
                   'Finlandia': 'Finland', 'Hrvatska': 'Croatia', 'Croacia': 'Croatia', 'Srbija': 'Serbia',
                   'România': 'Romania', 'Rumania': 'Romania', 'Rumunia': 'Romania', 'Magyarország': 'Hungary',
                   'Hungría': 'Hungary', 'Belgique': 'Belgium', 'België': 'Belgium', 'Bélgica': 'Belgium',
                   'Suisse': 'Switzerland', 'Svizzera': 'Switzerland', 'Suiza': 'Switzerland', 'Suíça': 'Switzerland',
                   'Grecia': 'Greece', 'Grèce': 'Greece', 'Grécia': 'Greece', 'Ελλάδα': 'Greece', 'Eesti': 'Estonia',
                   'Latvija': 'Latvia', 'Lietuva': 'Lithuania', 'Slovensko': 'Slovakia', 'Slovenija': 'Slovenia',
                   'Shqipëria': 'Albania', 'Ísland': 'Iceland', 'Japón': 'Japan', 'Japão': 'Japan',
                   'Giappone': 'Japan', 'Japon': 'Japan', 'Estados Unidos': 'United States',
                   # ... and by its letters: "Driving Through Vienna, Georgia | USA" was Vienna, Austria, the big
                   # city of a title naming no country (g4BQ-NsuYEE; user, 2026-10-31)
                   'USA': 'United States',
                   'Reino Unido': 'United Kingdom', 'Royaume-Uni': 'United Kingdom', 'Marruecos': 'Morocco',
                   'Maroc': 'Morocco', 'Perú': 'Peru', 'Panamá': 'Panama', 'Turquía': 'Türkiye', 'Turquia': 'Türkiye',
                   'Turquie': 'Türkiye', 'Россия': 'Russia', 'Україна': 'Ukraine', 'Ukraina': 'Ukraine',
                   # Montenegro in its own language, as its grammar ends it: "Budva - Sveti Stefan, Crna Gora" and
                   # "Putovanje kroz Crnu Goru" was Góra, Poland, then near Sarajevo (njhaZYFqPPQ, yIxjay8WbXM; user,
                   # 2026-12-03); Bosnia and North Macedonia likewise
                   'Crna Gora': 'Montenegro', 'Crne Gore': 'Montenegro', 'Crnoj Gori': 'Montenegro',
                   'Crnu Goru': 'Montenegro', 'Црна Гора': 'Montenegro',
                   'Bosna i Hercegovina': 'Bosnia and Herzegovina', 'BiH': 'Bosnia and Herzegovina',
                   'Makedonija': 'North Macedonia', 'Severna Makedonija': 'North Macedonia',
                   # Spain in Spanish: "Viva Espana, drive, the road to Malaga, exiting Cartagena" was München from
                   # "Malaga" (qjNTZDtbHWY; user, 2026-12-04: "in this batch localities of most cities were wrongly
                   # offered")
                   'Espana': 'Spain', 'Espanya': 'Spain',
                   # Serbian and Croatian names, as their grammar ends them: "Pefkohori - Hanioti, ..., Kassandra,
                   # Halkidiki, Grcka" was Belgrade from the description's hashtags (nS_jDSkeVZw; user, 2026-12-05)
                   'Grčka': 'Greece', 'Grcka': 'Greece', 'Grčkoj': 'Greece', 'Grckoj': 'Greece', 'Grčku': 'Greece',
                   'Grcku': 'Greece', 'Bugarska': 'Bulgaria', 'Bugarskoj': 'Bulgaria', 'Turska': 'Türkiye',
                   'Turskoj': 'Türkiye', 'Italija': 'Italy', 'Italiji': 'Italy', 'Austrija': 'Austria',
                   'Austriji': 'Austria', 'Nemačka': 'Germany', 'Nemacka': 'Germany', 'Njemačka': 'Germany',
                   'Mađarska': 'Hungary', 'Madjarska': 'Hungary', 'Rumunija': 'Romania', 'Albanija': 'Albania',
                   'Albaniji': 'Albania', 'Španija': 'Spain', 'Spanija': 'Spain',
                   'Švajcarska': 'Switzerland', 'Švicarska': 'Switzerland', 'Hrvatskoj': 'Croatia',
                   'Srbiji': 'Serbia', 'Sloveniji': 'Slovenia'}
# (not "Francuska": a street in Belgrade's centre, "Svetogorska, Makedonska, Francuska", MNcOf_c4AIE)


# words that make a country's everyday name part of a place's or a thing's: "Turkey Run", "Turkey Creek", "Turkey Lake
# Road" (US places), "España Blvd." (Manila), "Turkey Sandwich", "Jardim Japão" (São Paulo), "Avenida Brasil"
ALIAS_NAMED_AFTER = re.compile(r"\s+(?:Run|Creek|Lake|Hills?|Point|Island|Ridge|Hollow|Bay|Neck|Swamp|Knob|Mountains?|"
                               r"Valley|Springs?|Branch|Fork|Pond|Cove|Avenue|Ave|Blvd|Boulevard|Street|St|Sandwich|"
                               r"Club|Farms?|Trot)\b")
# (and "palata Albanija": a palace in Belgrade, uICl9B7C9wc)
ALIAS_NAMED_BEFORE = re.compile(r"\b(?:Jardim|Av|Avenida|Rua|Calle|Plaza|Praça|Parque|Vila|Villa|Colonia|Barrio|"
                                r"New(?:\s+South)?|palata)\.?\s+$", re.IGNORECASE)


def tag_country(meta):
    """The country a video's YouTube location tag is, when the tag is only a country's name: "Grčka" for a title of
    places alone ("Sirtaki time, Xenia plaza, Porto Valitsa, Paliouri, ..., Kassandra, Halkidiki" was Porto, a city
    the title named, in Portugal: TQX_5X656uQ; user, 2026-12-05)."""
    # (with its continent: "Europe, Greece", Z9BUjHw-kGg)
    name = ', '.join(x.strip() for x in re.split(r'[,/|]', (meta or {}).get('location') or '')
                     if x.strip() and _name_key(x.strip(' .')) not in CONTINENTS)
    found = title_countries(name) if name else []
    keys = {_name_key(c) for c in found} | {_name_key(a) for a, c in COUNTRY_ALIASES.items() if c in found}
    return found[0] if len(found) == 1 and _name_key(name) in keys else None


def title_countries(title):
    """The countries of the mapping a title names, not inside a US state's name: "New Jersey" is not Jersey,
    "Atlanta, Georgia" not the country."""
    title = english_states(title)  # "Nueva Jersey" is no Jersey
    states = '|'.join(re.escape(s) for s in add_video.US_STATE_CODES)
    # "Rio Piedra, San Juan, P.R.", "Ponce, PR": Puerto Rico by its postal abbreviation
    pr = ['Puerto Rico'] if re.search(r'\bP\.\s?R\.|,\s*PR\b', title or '') else []
    # a country's name before a US state is a town of that name: "Lebanon, Pennsylvania", "Peru, Indiana"
    title = re.sub(rf"\b[A-Z][\w'’ ]*?\s*,\s*(?:{states}|[A-Z]{{2}})\b", ' ', title or '', flags=re.I)
    # ... and without the comma before a state's code: "Panama City Beach FL" (9F47RLjPHdM; user, 2026-10-13)
    codes = '|'.join(sorted(set(add_video.US_STATE_CODES.values())))
    title = re.sub(rf"\b(?:[A-Z][\w'’.]*\s+){{1,4}}(?:{codes})\b", ' ', title)
    title = re.sub(rf'\b(?:{states})\b', ' ', title, flags=re.I)
    # ... also in capitals ("DRIVING in MOSCOW: South-Eastern Okrug, RUSSIA", t0H4dB4tsVA; user, 2026-10-17), not in
    # lower case: a turkey, china, a jordan
    # (not Ireland in "Northern Ireland": an alias of the United Kingdom)
    found = [c for c in COUNTRIES if re.search(rf"{'(?<!Northern )(?<!NORTHERN )' if c == 'Ireland' else ''}"
                                               rf'\b(?:{re.escape(c)}|{re.escape(c.upper())})\b', title)]
    # ... and by the everyday name where the mapping writes another (Io1qs4lQmS4: "GIRESUN, Turkey" is in Türkiye;
    # user, 2026-10-17); not in a place's or a thing's name ("Turkey Run", "Turkey Creek" are US places), but before
    # any other word ("Turkey Drive: Serik to Antalya" looked for Serik near Tehran and found Sevan, Armenia:
    # UuMi2CWMUtI; user, 2026-10-29)
    found += [c for alias, c in COUNTRY_ALIASES.items() if c not in found
              and any(not ALIAS_NAMED_BEFORE.search(title[:m.start()]) and not ALIAS_NAMED_AFTER.match(title[m.end():])
                      for m in re.finditer(rf"\b(?:{re.escape(alias)}|{re.escape(alias.upper())})\b", title))]
    # a flag emoji names its country (OoOwyF8-T24: "Warsaw's Most Beautiful Bike Route 4K 🇵🇱" is no Warsaw, NY)
    flags = [chr(ord(a) - 0x1F1E6 + 65) + chr(ord(b) - 0x1F1E6 + 65)
             for a, b in re.findall('([\U0001F1E6-\U0001F1FF])([\U0001F1E6-\U0001F1FF])', title)]
    found += [c for c in COUNTRIES if c not in found and _iso2(c) in flags]
    # ... or a hashtag does: "Derry Raod Mississauga #canada #automobile #ontario" (zyu3kdvagkQ; user, 2026-10-29)
    found += [c for c in COUNTRIES if c not in found
              and re.search(rf"#{re.escape(c.replace(' ', ''))}\b", title, re.IGNORECASE)]
    # ... else a region of a country of the mapping after a comma names it (see title_region)
    if not found and not pr and (c := title_region(title)):
        found = [c]
    return list(dict.fromkeys(found + pr))  # (once each: "Kinshasa - DR Congo" 🇨🇩 names it twice)


# a country's own region after a comma, at the end of the place's name, names that country: "Miramar Beach to Panaji
# City, Goa 2022" is in India, not in Nepal where the channel lives (uF-35z8_7s8; user, 2026-11-17); "Winnipeg,
# Manitoba Riding Shotgun", "Edinburgh, Scotland Driving Tour" likewise. Only the first level of regions, none of the
# US (its states go by title_states), none named in two countries of the mapping ("Punjab") or after a locality of
# the mapping in another country ("Santiago": a region of the Dominican Republic), and no compass word alone
# ("North", "West", "Central" are regions of Cameroon and Ghana: "West Sussex", "North Carolina")
REGION_AFTER = (r'(?=\s*(?:$|[^\w\s]|\d|(?:drive|driving|drives|tour|road ?trip|trip|ride|dash ?cam|pov|4k|hd|uhd|'
                r'night|morning|evening|sunset|travel|vlog|scenic|exploring|walk|walking|riding)\b))')
REGION_COMPASS = re.compile(r'(?:(?:north|south|east|west|central|northern|southern|eastern|western|middle|upper|'
                            r'lower|far)\W*)+(?:region|province)?', re.IGNORECASE)


def _fold(text):
    return unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode()


@lru_cache(maxsize=4)
def _regions(_mtime_ns):
    """(regex of the regions after a comma, {region's name key: its country}) for title_region."""
    where = _localities_by_name(_mtime_ns)
    mapped = {c for places in where.values() for c, _, _ in places}
    countries = {}
    for c in mapped:
        if (code := _iso2(c)) and code != 'US':
            for sub in _subdivisions(code):
                if sub.parent_code is None:
                    # "Wales [Cymru GB-CYM]": the name before its brackets
                    name = re.sub(r'\s*\[.*', '', _fold(sub.name)).strip()
                    countries.setdefault(_name_key(name), {})[c] = name
    names = {}
    for key, cs in countries.items():
        (c, name), = cs.items() if len(cs) == 1 else ((None, None),)
        if c and len(key) > 2 and not REGION_COMPASS.fullmatch(name) \
                and key not in {_name_key(x) for x in mapped} \
                and all(lc == c for lc, _, _ in where.get(key, ())):
            names[key] = (name, c)
    alts = '|'.join(re.escape(n) for n, _ in sorted(names.values(), key=lambda x: -len(x[0])))
    return re.compile(rf',\s*({alts}){REGION_AFTER}', re.IGNORECASE), {k: c for k, (_, c) in names.items()}


def title_region(title):
    """The country of the mapping whose region a title names after a comma, else None (see REGION_AFTER)."""
    where = _localities_by_name(add_video._mtime_ns(add_video.FILE_PATH))
    rx, country = _regions(add_video._mtime_ns(add_video.FILE_PATH))
    title = _fold(title or '')
    for m in rx.finditer(title):
        c = country.get(_name_key(m.group(1)))
        # not after a town the mapping has only in other countries: "Belmont, Long Island" is in New York, not in
        # the Bahamas' Long Island
        words = re.findall(r"[\w'.-]+", title[:m.start()])[-4:]
        before = [where[k] for i in range(len(words)) if (k := _name_key(' '.join(words[i:]))) in where]
        if c and not (before and all(lc != c for lc, _, _ in before[0])):
            return c
    return None


@functools.lru_cache(maxsize=None)
def _iso2(country):
    return common.get_iso2_country_code(common.correct_country(country))


# a title saying how the camera travels beats the channel's usual vehicle (OoOwyF8-T24: "Bike Route" from a channel
# that mostly drives); "motorbike" is no bike
# ("biking around": 1xYd7Sb7kmY; user, 2026-10-20)
# ... a motorcycle's emoji first: "على الدراجة 🏍️" translates as "on a bike 🏍️" (bUGs71Le3Ag, streetslebanon; user,
# 2026-11-08: "should be two-wheeler")
VEHICLE_TITLE = [(3, re.compile('🏍')),
                 # "Exploring the City on My Electric Scooter" (zgHc0ElFQvs; user, 2026-11-09: "by e-scooter, title
                 # says it"): 3 of 3 reviewed such titles approved as electric scooters
                 (6, re.compile(r'\b(?:e-?scooter|electric (?:kick )?scooter)s?\b', re.IGNORECASE)),
                 (4, re.compile(r'\b(?:bike (?:route|ride|tour|path|lane)s?|cycling|biking|cycle (?:ride|tour)|bicycle'
                                r'|by bike|on (?:a|my) bike|e-?bike)\b', re.I)),
                 (3, re.compile(r'\b(?:motorcycle|motorbike|motor bike|moped)s?\b', re.I)),
                 # "bus 22 ride", "bus Z13 ride", "by bus", "bus route" (YdIDmVIjOk4, 9Nr4xAUyJKI were cars from
                 # the channel's history; user, 2026-10-20): 22 of 24 reviewed such titles were set to bus
                 (1, re.compile(r'\b(?:bus(?:es)?\s+(?:[A-Z]{0,2}\d+[A-Z]?\s+)?(?:ride|route|tour|trip|journey)s?'
                                r'|(?:by|on (?:a|the)) bus|bus (?:no\.?|number|line)\s*[A-Z]{0,2}\d+'
                                r'|bus [A-Z]{0,2}\d+[A-Z]?'
                                # ... "Shuttle Bus 🚌 ... Upper Deck View" (zF8FDqyDUAM; user, 2026-10-21): 12 of 12
                                r'|shuttle bus|double[- ]?decker(?: bus)?|bus(?:es)? view|upper deck'
                                # ... "Dubai Bus Window Views" (HHkx9oMo0v4; user, 2026-10-26)
                                r'|bus(?:es)? (?:window|seat)s?'
                                # ... a route's number before it, a bus service, this bus, bus driving ("Stagecoach
                                # Gold X17 Bus", "SBS Transit Bus Service 145", "104 BUS | LINKA | PRAHA": 7px6JBRslpM,
                                # 4Bynhpidqmg; user, 2026-12-07: "bus in title"): 12 reviewed buses so written, no
                                # bus station or terminal
                                r'|[A-Z]{0,2}\d+[A-Z]?\s+bus(?!\s+(?:station|terminal|stop|stand|depot|lane)s?\b)'
                                r'|bus service|on this bus|bus driv(?:e|es|ing|er))\b|🚌', re.I)),
                 # ... and a car, after all the others ("Car Driving POV Pakistan" of movehush, a channel of cars and
                 # motorbikes: YV7e6NFspqg; user, 2026-11-15: "car, based on title too"): 544 of 546 reviewed such
                 # titles were cars, the other 2 cars too by their frames (88j2NkX_HyY, gQ__HASYgtc)
                 (0, re.compile(r'\b(?:car (?:driv(?:e|es|ing)|rides?|pov|tours?|trips?|journey)|by car'
                                r'|in (?:a|my|the|our) car|driving (?:a|my|the|our) car|car dash ?cam)\b'
                                r'|🚗|🚙|🚘', re.IGNORECASE))]


# ... or a description saying the ride is by bicycle, the title naming no vehicle: "Nu een keertje met de fiets"
# ("this time by bike") under robertlogger's "Amsterdam Lekstraat - Haarlemmermeerstation" (1hUm-hP2sHo; user,
# 2026-11-04: "bicycle video"); these phrases in other languages than English, as English ones in descriptions
# name bike lanes and cyclists seen from a car (17 of 24 reviewed such videos were cars; these: 2 of 2 bicycles, and
# all 10 others they name are bike rides); a cyclist seen is no ride ("Fahrradfahrerin in Wien")
BIKE_DESC = re.compile(r"\b(?:met de fiets|op de fiets|fietst\w*|mit dem (?:fahr)?rad|(?:fahr)?radtour\w*|à vélo"
                       r"|en vélo|en bici(?:cleta)?|in bici(?:cletta)?|na rowerze|på cykel|med cykel|på sykkel"
                       r"|de bicicleta|na kole|на велосипеде)\b", re.IGNORECASE)


# ... or an electric scooter in another language: "На самокате по Москве" ("by scooter around Moscow") under
# photoplaneta's "Рогожская Слобода, Таганка, Дворы" (GOTdtGG1wug, proposed as a car from the channel's history; user,
# 2026-12-01: "scooter in description"); English "scooter" in descriptions is mostly someone else's (Darwin dash cams
# listing an "Electric Scooter" were cars: 7 of 7), as with BIKE_DESC
SCOOTER_DESC = re.compile(r"(?:на|по) (?:электро)?самокат\w*|электросамокат\w*|\b(?:mit dem |auf dem )?e-?roller\b"
                          r"|\belektroroller\w*|\ben trottinette\b|\ben patinete\b|\bin monopattino\b"
                          r"|\bna hulajnodze\b|\bna koloběžce\b|\bpå elsparkcykel\b|\bsähköpotkulaudalla\b",
                          re.IGNORECASE)


# ... or a description naming a double-decker or a sightseeing bus, the title naming no vehicle and no drive:
# jasonsstamp8753's "上海都市旅游一号线" ("Shanghai city tour line 1": "上海双层都市观光", a double-decker sightseeing
# bus; oDtxZq6M6Lc, proposed as a car from the channel's history; user, 2026-11-15). Of 17 reviewed such videos 16 were
# buses (the other: a "tour bus" mentioned in passing, hence no plain "tour bus"); under a drive title 2 of 2 were cars
BUS_DESC = re.compile(r'double[- ]?deck(?:er)?|双层|雙層|观光(?:巴士|车)|觀光(?:巴士|車)|旅游巴士|sightseeing bus'
                      r'|hop[- ]on[,/ ]*hop[- ]off|open[- ]top(?:ped)? bus|doppeldecker|autobus turistico'
                      r'|bus touristique|bus turístico', re.IGNORECASE)


# a drive in the title of a channel that mostly cycles is in a car (yeTRE5gTkJs "Morning Drive Through Amsterdam"
# and 3 reviewed "Netherlands Drive" videos of Eleonoraswalks proposed as bicycles; user, 2026-10-27); a channel of
# motorbikes or trucks "drives" too (17 and 21 reviewed such titles kept their channel's vehicle)
DRIVE_TITLE = re.compile(r'\b(?:driv(?:e|es|ing)|road ?trips?|car rides?|dash ?cam|by car)\b', re.IGNORECASE)
# a plain "bike" in the title of a channel that mostly rides two-wheelers is its motorbike ("Kathmandu 4K Bike Ride"
# of eyeandi: 11 proposed as bicycles; user, 2026-11-16: "bike ride mean two-wheeler and not bicycle"); "cycling",
# "bicycle" or "e-bike" still say a bicycle
BIKE_ONLY_TITLE = re.compile(r'\b(?:bike (?:route|ride|tour|path|lane)s?|by bike|on (?:a|my) bike)\b', re.IGNORECASE)
BICYCLE_TITLE = re.compile(r'\b(?:cycling|biking|cycle (?:ride|tour)|bicycle|e-?bike)\b|🚲', re.IGNORECASE)
NON_MOTOR = {4, 6, 7, 12}  # bicycle, electric scooter, monowheel, scooter (VEHICLE_TYPES)


# ... or a ride on a plain "scooter": djordjepetric5841's "Belgrade, riding scooter through the sunny streets of
# Belgrade" (_uGo5VGiM7k, proposed as a car from the channel's history; user, 2026-12-03: "scooter in title"). Of
# 16 reviewed such titles 13 were electric scooters (wanderer_youtube's London tours, Belgrade), but "Scooter Ride in
# Bali" a two-wheeler: where scooters are motor scooters (Southeast Asia and around), when it is "driven"
# (globalvirtualdrive's "Ho Chi Minh 4K Scooter Driving") it is one (not by 🛵: wanderer_youtube's e-scooter
# "London Scooter Adventure ... 🛵🎉"). Only a ride: "Scooter rider almost hit by tram" is a scooter seen, and 🛴 or 🛵
# only with "ride"/"riding" ("Helsinki scooter 🛴 driver is waiting", "delivery Vietnam style! 🛵" are not)
SCOOTER_RIDE = re.compile(r"\b(?:riding (?:an? |my |the )?scooters?"
                          r"|scooter (?:rid(?:e|es|ing)|tours?|trips?|adventures?|driv(?:e|es|ing)|pov|commute)"
                          r"|(?:by|from (?:an?|my|the)|on (?:an?|my|the)|in|en) scooter"
                          r"|driv(?:e|es|ing) (?:an? |my |the )?scooter)\b", re.IGNORECASE)
MOTOR_SCOOTER = re.compile(r"\bmotor ?scooter|\bdriv(?:e|es|ing) (?:an? |my |the )?scooter|\bscooter driv"
                           r"|\b(?:indonesia|bali|jakarta|yogyakarta|lombok|vietnam|viet nam|saigon|ho chi minh"
                           r"|ha ?noi|hu[eế]|sapa|da ?nang|h[oộ]i an|thailand|bangkok|phuket|chiang mai|koh \w+"
                           r"|pattaya"
                           r"|cambodia|phnom penh|siem reap|laos|vientiane|luang prabang|taiwan|taipei|kaohsiung"
                           r"|philippines|manila|cebu|malaysia|kuala lumpur|penang|myanmar|india|goa|sri lanka"
                           r"|nepal|maldives|mal[eé])\b", re.IGNORECASE)

RIDE_WORD = re.compile(r'\brid(?:e|es|ing)\b', re.IGNORECASE)


def title_vehicle(title):
    """The VEHICLE_TYPES code a title names (a bicycle, a motorcycle, a bus, a car, a scooter), else None."""
    if (vt := next((vt for vt, r in VEHICLE_TITLE if r.search(title or '')), None)) is not None:
        return vt
    if SCOOTER_RIDE.search(title or '') or re.search('🛴|🛵', title or '') and RIDE_WORD.search(title):
        return 3 if MOTOR_SCOOTER.search(title) else 6
    return None


def load_signals(sig_path, title):
    """A video's saved signals, with on_bus set from its title (see propose's side views)."""
    sig = dict(np.load(sig_path))
    sig['on_bus'] = np.array(title_vehicle(title_text(title or '')) == 1)
    # an expressway in the title: the highway check at night too (see propose)
    sig['highway_title'] = np.array(bool(EXPRESSWAY_TITLE.search(title_text(title or ''))))
    return sig


WORD_STATE_CODES = {'IN', 'OR', 'ME', 'OK', 'HI', 'DE', 'CO', 'MA', 'AL', 'ID', 'OH', 'LA'}  # LA: Los Angeles


# a street word after a state's name: a street named after the state
STATE_STREET = r"(?i:ave|avenue|st|street|blvd|boulevard|rd|pkwy|parkway|ln|lane|ct|court|pl|place|ter|terrace)\.?"


def title_states(title):
    """The US states (postal codes) a title names, by name or by code: "Bay Lake FL", "Ponce, PR"; codes that are
    also words or names (IN, OR, ME, PA, ...) only after a comma, and none in an all-capitals title."""
    title = english_states(title or '')
    codes = set(add_video.US_STATE_CODES.values())
    # "Kansas City", "Oklahoma City" name a city, not the state; "Washington DC" is not Washington State
    # "New York" alone is the city (a drive "from Newark to New York" is no Newark, NY): the state only as
    # "New York State" or by its code
    found = {code for name, code in add_video.US_STATE_CODES.items()
             # nor a street named after it ("Wyoming Ave: Dearborn to Oak Park", DzxUDU4D1fg: no Dearborn in Wyoming;
             # user, 2026-11-04); not "Drive" or "Road", which may be a drive there ("Hawaii Drive", "Utah Road Trip")
             if re.search(rf'\b{re.escape(name)}\b(?! City)(?!,? ?D\.? ?C\b)(?!\s+{STATE_STREET}\b)'
                          + (r'(?= State)' if name == 'new york' else ''), title, re.I)}
    # (in Vietnamese only after a comma: "TX Phú Thọ" is thị xã, the town of Phú Thọ, not Texas; 4DOcMqYMRXM)
    vietnamese = bool(re.search('[\u1ea0-\u1ef9đĐơƠưƯ]', title))
    if sum(c.isupper() for c in title) <= 0.6 * sum(c.isalpha() for c in title):
        found |= {m.group(2) for m in re.finditer(r'(,\s*)?\b([A-Z]{2})\b', title)
                  if m.group(2) in codes and (m.group(1) or m.group(2) not in WORD_STATE_CODES and not vietnamese)}
    return found


# a place called a town in a title: "Phu Tho town", "TX Phú Thọ" (thị xã), "TP Lào Cai" (thành phố); see
# place_localities
SEAT_WORD = re.compile(r"(?-i:\b(?:TX|TP|Tx|Tp)\b)|\b(?:thị xã|thành phố|thị trấn|town|city)\b", re.IGNORECASE)


def title_places(title, df, home):
    """place_localities of a title's places, within the US states it names and without the pull of the channel's
    home (hnldNuzdEUU: "Kissimmee … Bay Lake FL" from a New York channel is no Kissimmee near New York); with one
    state named, each place is looked up in it (FDuwYqiyOHc: "Ashland to Waterloo … Nebraska" is no Waterloo, IA)."""
    phrases, states = place_phrases(title), title_states(title)
    # a title naming another country is there, however far from home, as in drive_ends (Eo3Zx_sPua8: "The Romanian
    # ... 🇷🇴 | Rural Drive Macedonia - Cebza" of a channel at home in Germany was a Macedonia in Italy; user,
    # 2026-10-22)
    if home and any(c != home[2] for c in title_countries(title)):
        home = None
    if not states:
        told = told_countries(title)
        found = place_localities(phrases, df, home, seat=bool(SEAT_WORD.search(title or '')), lead=bool(told))
        return _not_near(list(found) or (told and misspelt_told(phrases, df, told)) or [], title, df)
    names = {code: name.title() for name, code in add_video.US_STATE_CODES.items() if len(name) > 2}
    if len(states) == 1:
        state = names.get(next(iter(states)))
        phrases = [ph if not state or state.lower() in ph.lower() else f'{ph}, {state}' for ph in phrases
                   if ph.lower() not in add_video.US_STATE_CODES]  # "Nebraska" itself is no town
    else:  # each place in the state written after it (1c1bqA68254: "Glenwood, Iowa to Gretna, Nebraska", no
        # Glenwood, IL)
        state_of = lambda ph: names.get(add_video.US_STATE_CODES.get(ph.lower()))  # noqa: E731
        phrases = [f'{ph}, {state_of(nxt)}' if state_of(nxt) else ph
                   for ph, nxt in zip(phrases, phrases[1:] + ['']) if not state_of(ph)]
    found = place_localities(phrases, df[(df['country'] != 'United States') | df['state'].isin(states)], None)
    return _not_near(list(found) or misspelt_places(phrases, df, states), title, df)


def _not_near(found, title, df):
    """found without the towns the title says the place is near, when it names another: "Kuševac 4K | … Kod
    Đakova" ("near Đakovo") is Kuševac (JWh5SinCW_s; user, 2026-11-02). Not a city of NEAR_CITY_POP: its suburbs are
    the city ("Driving Through Randallstown & Pikesville MD | … Near Baltimore" was Baltimore, CEJK7if58NE and 3 more
    reviewed)."""
    found = list(found)
    read = english(title) or title or ''
    pop = {(r[0], r[1] if isinstance(r[1], str) else None, r[2]): r[3]
           for r in df[['locality', 'state', 'country', 'population_locality']].itertuples(index=False)}
    near = [x for x in found if not pop.get(tuple(x[0]), 0) >= NEAR_CITY_POP  # (none known: NaN)
            and re.search(rf"\bnear\s+(?:the\s+)?{re.escape(x[1].split(',')[0])}\b", read, re.IGNORECASE)]
    return [x for x in found if x not in near] or found


NEAR_CITY_POP = 250_000  # see _not_near


def misspelt_places(phrases, df, states):
    """[(locality, phrase)] of the phrases that name no place as written but are a misspelling of one mapping
    locality of the one US state the title names: same first letter, spelled at least MISSPELT_RATIO alike
    (IPgD51yxkWM: "Driving thru Bethlahem,Pennsylvania" is Bethlehem, PA; user, 2026-10-15)."""
    if len(states) != 1:
        return []
    rows = df[(df['country'] == 'United States') & df['state'].isin(states)]
    names = list(dict.fromkeys(rows['locality']))
    out = []
    for ph in phrases:
        town = ph.split(',')[0].strip()
        if not town or town.lower() in add_video.US_STATE_CODES:
            continue
        close = [n for n in difflib.get_close_matches(town, names, n=2, cutoff=MISSPELT_RATIO)
                 if n[:1].lower() == town[:1].lower()]
        if len(close) == 1 or (close and difflib.SequenceMatcher(None, town, close[0]).ratio() == 1.0):
            r = rows[rows['locality'] == close[0]].iloc[0]
            out.append(([r['locality'], r['state'], r['country']], ph))
    return out


MISSPELT_RATIO = 0.85


def hashtag_locality(title, df):
    """[locality, state, country] of df whose name (or alias) a hashtag of the title spells, without spaces,
    accents or punctuation, when exactly one: "#barradatijuca" (-DQubgdlVY8; user, 2026-10-21: its title's other
    places were a condominium and a hospital, put in Itabuna). 2 of 2 reviewed such titles right. Not when the rest
    of the title names a bigger locality of df: "Brisbane CBD to Griffith university … Brisbane 2023 #griffith" is
    Brisbane, not Griffith, NSW (-wd7AeHc2io; user, 2026-11-23), while "Bowen Hills to Brighton … #brisbane" stays
    Brisbane. Of 209 reviewed titles with a hashtag locality this changes 3, all to the reviewer's."""
    tags = {k for t in re.findall(r'#(\w+)', title or '') if len(k := re.sub(r'\W', '', _name_key(t))) >= 4
            and not ordinary(t)}
    if not tags:
        return None
    hits = set()
    for r in df.itertuples():
        names = [r.locality] + ([a.strip() for a in r.locality_aka[1:-1].split(',')]
                                if isinstance(r.locality_aka, str) else [])
        if any(isinstance(n, str) and re.sub(r'\W', '', _name_key(n)) in tags for n in names):
            hits.add((r.locality, None if pd.isna(r.state) else r.state, r.country))
    if len(hits) != 1:
        return None
    hit = list(hits.pop())
    rest = re.sub(rf'(?i)\b{re.escape(hit[0])}\b', ' ', re.sub(r'#\w+', ' ', title))
    other = _title_locality(rest, df)

    def people(loc):
        row = add_video.get_existing_locality_row(df, *loc)[1]
        return float(pd.to_numeric(row.get('population_locality'), errors='coerce') or 0) if row is not None else 0
    return None if other and other != hit and people(other) > people(hit) else hit


def home_state_name(loc, title, country):
    """Whether loc (abroad) is named like a state or province of country and the title names neither its state nor
    its country: the title then means the state (Ontario, OR for "ERIN Ontario" from a channel in Canada)."""
    subs = pycountry.subdivisions.get(country_code=common.get_iso2_country_code(common.correct_country(country)) or '')
    if loc[2] == country or _name_key(loc[0]) not in {_name_key(s.name) for s in subs or []}:
        return False
    return loc[2] not in title_countries(title) and not (loc[2] == 'United States' and loc[1] in title_states(title))


def guess_locality(title, country, df):
    """[locality, state, country] when the title names exactly one mapping locality of that country, else None.
    A drive "from A to B in C" with C a locality is in C: neighbourhoods of a big city ("from Hollywood to Venice
    in Los Angeles") are often namesakes of other localities."""
    df = df[df['country'] == country]
    if (tagged := hashtag_locality(title, df)):
        return tagged
    area = DRIVE_AREA.search(title or '')
    if area and (loc := _title_locality(area.group(1), df)):
        return loc
    # a big city heading the title is where the drive is, its route a way through its neighbourhoods (EHZ3z7SvP3I:
    # "Chicago Dashcam Drive: Marquette Park to Midway, ..." is no Midway, Ohio)
    head = re.split(r'\s*(?::|\||\s[-–—]\s)\s*', title or '', maxsplit=1)
    # not a drive from one town to another at the head ("Lilongwe to Mponela - M1 …"): its route says where
    if len(head) == 2 and not any(r.search(head[0]) for r in FROM_TO) and (loc := _title_locality(head[0], df)) \
            and (at := add_video.get_existing_locality_row(
            df, *loc)[1]) is not None and float(pd.to_numeric(at.get('population_locality'), errors='coerce')
                                                or 0) >= TITLE_CITY_POP:
        return loc
    # "by Red Hook in Brooklyn, New York": only what comes after "in" says where (the Red Hook in the mapping is
    # upstate); a place there that is no mapping locality (Brooklyn) is looked up later
    inside = IN_PLACE.search(title or '')
    # ... unless that is only a state or a country: "Downtown Lincoln After Dark | ... in Nebraska" is Lincoln, NE
    # (NJfeoNreNIM; user, 2026-10-17)
    if inside and (inside.group(1).lower() in add_video.US_STATE_CODES or inside.group(1) in COUNTRIES):
        inside = None
    loc = _title_locality(title[inside.start(1):] if inside else title, df)
    # ... in a state the whole title names: "Broadway Virginia Scenic Drive | Hidden Gem in the Shenandoah Valley" is
    # no Shenandoah, PA (30bJBAaRl8M)
    if inside and loc and loc[2] == 'United States' and (states := title_states(title)) and loc[1] not in states:
        return None
    # ... or its English, written in another script (YfpHOO4dj2g: "Киев в снежных заторах" is Kyiv; user, 2026-10-22),
    # unless that is a drive between places, which goes by its route: of 19 reviewed titles so located 17 right
    letters = re.findall(r'[^\W\d_]', title or '')
    latin = sum(c.isascii() or '\u00c0' <= c <= '\u024f' for c in letters) / max(len(letters), 1)
    if loc is None and latin < 0.5 and (en := english(title)) and not any(r.search(en) for r in FROM_TO):
        loc = guess_locality(en, country, df)
    return loc


# a city named before a way of getting about is where the ride is: "Kingston to Chessington by London Bus 71!" of a
# channel listed in South Africa was Somerset West, from a Kingston near Cape Town (sQDLSp-AOfg; user, 2026-10-31).
# Of 13 reviewed titles so naming a mapping locality 12 are in it; not one after "/" or "&" ("Omaha/Council Bluffs
# Metro Drive" is Omaha)
TRANSIT_CITY = re.compile(r"(?<![/&])(?<![/&]\s)\b((?:[A-Z][\w'’.-]*\s+){1,3})(?:Bus(?:es)?|Trams?|Metro|Subway|"
                          r"Underground|Overground|Trains?|Ferry|Taxis?|Cabs?|Tube|Monorail|MRT|LRT|Light Rail|"
                          r"Streetcars?|Trolley(?:bus)?)\b")


def transit_city(title, df):
    """[locality, state, country] of the mapping locality named before a way of getting about (TRANSIT_CITY), anywhere,
    else None."""
    m = TRANSIT_CITY.search(title or '')
    return _title_locality(m.group(1), df) if m else None


BIG_CITY_POP = 500_000  # a city this big named in a title is meant even outside the channel's country


def big_city_locality(title, df):
    """[locality, state, country] of the one big city (BIG_CITY_POP) a title names in any country, else None: a
    channel listed in the United States drives in Seoul too (wPKj2rSUcic, "Seoul Gangnam Skyline Sunset")."""
    big = df[pd.to_numeric(df['population_locality'], errors='coerce') >= BIG_CITY_POP]
    return _title_locality(title, big)


def title_city(title, loc, df):
    """loc, or the big city the title names when loc is none or a far smaller namesake in another state than the
    title names: a channel listed in the United States drives abroad too ("Seoul 7AM Skyline Sunrise" is no Sunrise,
    FL: ElXqMWS9_DQ; "Paris Rainy Morning Drive" no Paris, TX), "Moscow Idaho" stays Moscow, ID."""
    big = big_city_locality(title, df)
    # only a city the title starts with: inside a title it is mostly a neighbourhood or a namesake ("Van Nest in the
    # Bronx" is no Van, Türkiye; "Driving from Moscow to Moosic, Pennsylvania" no Moscow, Russia)
    if not big or big == loc or not re.match(rf'\W*{re.escape(big[0])}\b', title or '', re.I):
        return loc
    # ... not one called a town or a village there: "Kota Town Gamagori City Morning Drive" is Kota, Aichi, not the
    # city of a million in India (MduQxONanLA; user, 2026-12-07: "Kota in India was offered"; the only reviewed
    # title so written)
    if re.match(rf'\W*{re.escape(big[0])}\s+(?:town|village)\b', title, re.IGNORECASE):
        return loc
    if loc is None:
        return big
    if loc[2] == 'United States' and loc[1] in title_states(title):
        return loc
    # a longer name that starts with the city's ("Trujillo Alto,Puerto Rico") or the namesake with its state after a
    # comma ("Birmingham, Al.") is the local place
    with_state = re.search(rf'{re.escape(big[0])}\s*,\s*[A-Za-z]{{2}}\b', title, re.I)
    if _name_key(loc[0]).startswith(_name_key(big[0])) and (_name_key(loc[0]) != _name_key(big[0]) or with_state):
        return loc

    def pop(place):
        row = add_video.get_existing_locality_row(df, *place)[1]
        return float(pd.to_numeric(row['population_locality'], errors='coerce') or 0) if row is not None else 0
    return big if pop(big) >= NAMESAKE_RATIO * pop(loc) else loc


def _common_words():
    """Lower-case English words, for place names that are also ordinary words: common_words.txt next to this file
    (the same on every machine: wsl5090 had no system word list, so "Experience" in a description was a place in
    Amsterdam, ZDkIlYLtPhA; user, 2026-10-19), else the system's."""
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, 'common_words.txt'), '/usr/share/dict/words'):
        try:
            with open(path) as f:
                return {w.strip() for w in f if w[:1].islower()}
        except OSError:
            continue
    return set()


COMMON_WORDS = _common_words()


@lru_cache(maxsize=None)
def _mapping_names():
    """The one-word names of the mapping's localities of 20,000 people or more, lower case: a town known by a word
    (Reading, Bath, Mobile), not an alias ("st", "china")."""
    df = add_video.load_csv(add_video.FILE_PATH)
    big = pd.to_numeric(df['population_locality'], errors='coerce').fillna(0) >= 20000
    return {str(x).lower() for x in df.loc[big, 'locality'].dropna() if len(str(x)) >= 4 and ' ' not in str(x)}


# a car's make or a holiday is no place on its own: "following behind a Porsche panamera" was Singapore, "first day
# of Ramadan" the village Desa Ramadan (XDPQhHPKmbI, ohGRDRKmRvs; user, 2026-10-31), the only reviewed videos
# located from such a word; a town of the mapping so named stays (Toyota, Lincoln)
NOT_PLACE_ALONE = {'porsche', 'ferrari', 'lamborghini', 'nissan', 'mazda', 'subaru', 'mitsubishi', 'hyundai', 'kia',
                   'volkswagen', 'vw', 'audi', 'bmw', 'tesla', 'chevrolet', 'chevy', 'volvo', 'peugeot', 'renault',
                   'citroen', 'citroën', 'skoda', 'škoda', 'suzuki', 'lexus', 'maserati', 'bentley', 'mclaren',
                   'bugatti', 'jeep', 'fiat', 'benz', 'mercedes', 'cadillac', 'dodge', 'chrysler', 'buick', 'gmc',
                   'opel', 'cupra', 'dacia', 'infiniti', 'acura', 'polestar', 'byd', 'geely', 'proton', 'perodua',
                   'lada', 'mahindra', 'toyota', 'honda', 'lincoln', 'ford'}
HOLIDAYS = {'ramadan', 'ramzan', 'eid', 'lebaran', 'idul', 'fitri', 'adha', 'christmas', 'xmas', 'easter', 'halloween',
            'thanksgiving', 'diwali', 'deepavali', 'hanukkah', 'songkran', 'nyepi', 'chuseok', 'holi', 'navratri',
            'nowruz'}
NOT_PLACE_ALONE |= HOLIDAYS
# ... nor with what is seen then after it: "Dyker Heights Christmas Lights" is Dyker Heights, and "Christmas Lights"
# alone was Bainbridge, where OpenStreetMap knows a feature of that name (owXNXUxD1O0; user, 2026-12-05: "generic
# phrase that should not have been linked to a specific town")
HOLIDAY_THINGS = {'lights', 'light', 'market', 'markets', 'parade', 'parades', 'decorations', 'display', 'displays',
                  'tree', 'trees', 'festival', 'fair', 'eve', 'day', 'celebration', 'celebrations', 'show', 'spirit'}


@functools.cache
def _all_mapping_names():
    """The names of all the mapping's localities, lower case."""
    return frozenset(str(x).lower() for x in add_video.load_csv(add_video.FILE_PATH)['locality'].dropna())


GENERIC_RUN = {'big', 'small', 'busy', 'city', 'town', 'street', 'streets', 'road', 'roads', 'traffic', 'noise',
               'sleep', 'sleeping', 'minute', 'hour', 'for', 'the', 'local', 'open', 'back', 'rush',
               # "Driving on a Small Island" of a channel in Guernsey was Test Valley, Hampshire (hGZmmnwo75o; user,
               # 2026-10-31), the only reviewed videos located from such words
               'island', 'islands', 'little', 'tiny'}


# subdivisions that are towns, no states (Fk-gRH664hc: "Haapsalu, Estonia" is the town, an urban municipality in
# pycountry; user, 2026-10-22)
TOWN_SUBDIVISION = re.compile(r'municipal|city|town|commune|borough|council|quarter', re.I)


def town_subdivision(sub):
    """Whether a pycountry subdivision is a town (TOWN_SUBDIVISION), or a prefecture within a region, named after
    its seat: "Fes, Morocco" is Fez, not the prefecture of Fès (zCDw5nE7qP0; user, 2026-11-05); Japan's prefectures
    are regions of their own. So is a district within a region: Czechia's okresy, Bangladesh's and Uganda's districts
    ("Nová Ves - Mělník - Roudnice nad Labem - Litoměřice" lost Mělník and Litoměřice as regions, aQexfOymIkw; user,
    2026-11-14)."""
    return bool(TOWN_SUBDIVISION.search(sub.type) or sub.type in ('Prefecture', 'District') and sub.parent_code)


@lru_cache(maxsize=None)
def provinces(country):
    """The name keys of a country's subdivisions that are no towns (see TOWN_SUBDIVISION)."""
    code = common.get_iso2_country_code(common.correct_country(country))
    return frozenset(_name_key(sub.name) for sub in (code and _subdivisions(code)) or []
                     if not town_subdivision(sub))


def province_key(state, country):
    """The name key of the province a mapping state is (written as its name or its code: "QUE" is Quezon), None
    when it is none the country's subdivisions know."""
    if _name_key(state) in provinces(country):
        return _name_key(state)
    code = common.get_iso2_country_code(common.correct_country(country))
    return next((_name_key(sub.name) for sub in (code and _subdivisions(code)) or []
                 if sub.code.split('-')[1] == state and _name_key(sub.name) in provinces(country)), None)


def ordinary(word):
    """Whether a word is an ordinary English one and no locality of the mapping: "reading" is Reading, UK (user,
    2026-10-19: be careful with common English words), "welcome" is none."""
    w = word.lower()
    return w in COMMON_WORDS and w not in _mapping_names()


FLAG = re.compile('[\U0001F1E6-\U0001F1FF]')


def names_nothing(text):
    """Whether a title or description names no place: no flag, no country, no capitalised word but the first and
    no word of four letters or more that is not ordinary (hashtags and links aside)."""
    text = re.sub(r'#\w+|https?://\S+', ' ', text or '')
    if FLAG.search(text) or title_countries(text):
        return False
    words = re.findall(r"[^\W\d_][\w'’-]*", text)
    return not any((k and w[:1].isupper()) or (len(w) > 3 and not ordinary(w)) for k, w in enumerate(words))


CHANNEL_CITY_SHARE = 0.7  # a channel with this share of its mapped videos in one locality films there


def channel_city(channel_id, df):
    """([locality, state, country], share) of the locality most of a channel's mapped videos are in, else None."""
    counts = Counter()
    for r in df.itertuples():
        n = sum(str(c).strip() == channel_id for c in add_video._parse_flat_list_cell(r.channel))
        if n:
            counts[(r.locality, None if pd.isna(r.state) else r.state, r.country)] += n
    if not counts:
        return None
    loc, n = counts.most_common(1)[0]
    return list(loc), n / sum(counts.values())


ADDRESS_LINE = re.compile(r',\s*[A-Z]{2}\s+\d{5}\b|https?://|www\.|\b(?:P\.?\s?O\.? Box|Ste\.?|Suite)\b', re.I)


def channel_boilerplate(descriptions):
    """Lines a channel repeats under many of its videos (sign-offs, links, a mailing address): they say nothing
    about where one video was filmed."""
    counts = Counter(line for d in descriptions for line in {x.strip() for x in (d or '').splitlines() if x.strip()})
    return {line for line, n in counts.items() if n >= max(3, 0.2 * len(descriptions))}


TOWN_STATE = re.compile(r"\b([A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*){0,3}),\s*([A-Z][a-z]+(?: [A-Z][a-z]+)?)\b")


@lru_cache(maxsize=None)
def _state_and_country_keys():
    return frozenset(add_video.US_STATE_CODES) | frozenset(c.lower() for c in COUNTRIES)


def description_locality(description, df, boilerplate):
    """[locality, state, country] when a video description, without the channel's boilerplate, links and
    addresses, names exactly one locality of df, else None. A place name that is also an ordinary word
    ("Beach", "Canon" the camera, "Phoenix") only counts written with its state, as in "Phoenix, AZ"."""
    text = '\n'.join(line for line in (description or '').splitlines()
                     if line.strip() not in boilerplate and not ADDRESS_LINE.search(line))
    found = _title_locality(text, df, exact_case=True, word_needs_state=True)
    # ... or its English, written in another script (miNXAZAqqds's Arabic "... مدينة الرياض": Riyadh; user,
    # 2026-10-22). Not in Latin script: translated Vietnamese read "Vĩnh ..." as Vinh (9 of Ben Tre's videos); of the
    # reviewed descriptions mostly in another script 5 named the reviewer's town so, 1 another
    letters = re.findall(r'[^\W\d_]', text)
    latin = sum(c.isascii() or '\u00c0' <= c <= '\u024f' for c in letters) / max(len(letters), 1)
    if found is None and latin < 0.5 and (en := english(text)):
        found = _title_locality(en, df, exact_case=True, word_needs_state=True)
    return found


CHAPTER_START = re.compile(r'^\W*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?!\d)\W*(.+)$')
CHAPTER_END = re.compile(r'^\W*(.+?)\W*(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\W*$')


# chapters that are no part of the drive by their name (JVvw7XtJzf0: "Highlights (15 Min Preview)" 0:39-15:36, then
# "Drive Begins"); none of the approved footage lies in one, 897 rejected seconds do. "Intro" and "Outro" chapters
# are often driving (MqE-w-gEbM8: a 14-minute "Intro"), so they stay
NOT_DRIVE_CHAPTER = re.compile(r'\b(?:highlights?|preview|teaser|trailer|recap|best of)\b', re.I)
# an opening chapter of scenes from the drive ahead (MilesofAmbience's "Scenes from the Drive": 10 of 11 at 0:00 last
# 13-43 s with 12 approved seconds inside; UCWoo's "Sneak Peek" 0-152 s, none approved); a longer one runs on into
# the drive (TzRtc0j1sz8: 0-13:57, the scenes only until 0:30), so only one of PREVIEW_CHAPTER_S or less is cut.
# UCWoo's "In This Video" / "In Today's Video" / "Coming Up" (user, 2026-10-13: XJeW6Nna3bA): 42 openings of
# 101-418 s, the caption on every frame of IiP1qRK5-4Y's until the drive starts after it (3:10)
PREVIEW_CHAPTER = re.compile(r"\b(?:scenes? from the (?:drive|ride|trip)|sneak peek|in (?:today'?s|this) "
                             r"(?:video|drive|episode)|coming up)\b", re.I)
PREVIEW_CHAPTER_S = 420
# a walk in a chapter's name: "Walk Begins" walks on until a chapter says drive again (5-9vyLU_tDo, AbaoAmbience's
# night walks: 12 videos, none approved); "Walking through the Farmers Market" is that chapter (s_iGsy8C4O8)
WALK_CHAPTER = re.compile(r'\bwalk(?:ing)?\b(?! of fame)', re.I)
WALK_START = re.compile(r'\b(?:walk (?:begins|starts|start)|main walk|start(?:ing)? (?:the |our )?walk)\b', re.I)


def chapter_cuts(meta):
    """[(start s, end s)] of the chapters NOT_DRIVE_CHAPTER names, a short opening PREVIEW_CHAPTER, and of walks by
    WALK_CHAPTER."""
    chapters = video_chapters(meta)
    ends = [t for t, _ in chapters[1:]] + [meta.get('duration') or 0]
    cuts = [(t, end) for (t, name), end in zip(chapters, ends) if NOT_DRIVE_CHAPTER.search(name) and end > t]
    cuts += [(t, end) for (t, name), end in zip(chapters, ends)
             if t == 0 and PREVIEW_CHAPTER.search(name) and 0 < end <= PREVIEW_CHAPTER_S]
    for i, ((t, name), end) in enumerate(zip(chapters, ends)):
        if WALK_START.search(name):  # until a chapter says drive
            end = next((u for u, n in chapters[i + 1:] if DRIVING_TITLE.search(n)), meta.get('duration') or end)
        if WALK_CHAPTER.search(name) and end > t:
            cuts.append((t, end))
    return cuts


def video_chapters(meta):
    """[(start in s, name)] of a video's chapters: YouTube's own, else the description's timestamped lines
    ("12:30 Santa Monica" or "Santa Monica - 12:30"), when at least two run in increasing order; a line out of
    order is a typo and left out (XJeW6Nna3bA: "01:07 Zuma Beach" between 51:53 and 1:21:53)."""
    chapters = [(int(start or 0), name) for name, start in meta.get('chapters') or [] if name]
    if not chapters:
        for line in (meta.get('description') or '').splitlines():
            if m := CHAPTER_START.match(line):
                h, mins, secs, name = m.groups()
            elif m := CHAPTER_END.match(line):
                name, h, mins, secs = m.groups()
            else:
                continue
            t = int(h or 0) * 3600 + int(mins) * 60 + int(secs)
            if not chapters or t > chapters[-1][0]:
                chapters.append((t, name.strip()))
    starts = [t for t, _ in chapters]
    return chapters if len(chapters) >= 2 and starts == sorted(set(starts)) else []


# a chapter named after a road ("Venice Blvd", "Rodeo Drive") is not in the place the road is named after
ROAD = re.compile(r'\b(?:blvd|boulevard|st|street|ave|avenue|rd|road|dr|drive|fwy|freeway|hwy|highway|expy|'
                  r'expressway|pkwy|parkway|ln|lane|way|terrace|strip|bridge|tunnel|pier|walk of fame|pl|place|'
                  # a city's Broadway is a street: "38:58 Broadway" in Downtown Los Angeles is no Broadway, VA
                  # (UCWoo_I_Q2X9HmTwmkMTtGOg: 12 one-city drives held back as multi-city; 2026-10-16)
                  r'broadway|'
                  # and the like of Japanese expressway chapters (zvCKHw9rKPg: "Tsukamoto Exit" is no Kaizuka)
                  r'junction|exit|interchange|ramp|route|loop|line|'
                  # Japanese for avenue and road: "Wakamiya Oji" is no town of Oji (-VqR0H2f-JY)
                  r'oji|ōji|dori|dōri|kaido|kaidō)\b', re.I)
CHAPTER_PREFIX = re.compile(r'^(?:start(?:ing)? (?:in|at|from)|finish(?:ing)? (?:in|at)|end(?:ing)? (?:in|at)|'
                            r'entering|arriv(?:e|ing|al) (?:in|at)|welcome to|'
                            r'(?:driving|heading|going|cruising) (?:to|into|through|in|around)|'
                            r'leaving|into|in|to|from|downtown)\s+', re.I)


# a place written with its kind after it, "OMODOS VILLAGE", "PAPHOS CITY", "PAPHOS OLD TOWN", is that place when
# no place has the longer name (Mexico City, Quezon City keep theirs): neither the mapping nor OpenStreetMap knows
# the longer one (Ae500pT174s, nysE6ldTxtc of explorecyprus; user, 2026-11-07: "2 locality names in chapters")
PLACE_KIND_TAIL = re.compile(r"(?<=\w)\s+(?i:village|town|city|old town|town cent(?:er|re)|city cent(?:er|re))$")


def plain_place(name):
    """A chapter's place without the kind after it and, written in capitals, as a name is written: "OMODOS
    VILLAGE" -> "Omodos"; short words in capitals ("NYC") stay; name itself when nothing changes."""
    name = PLACE_KIND_TAIL.sub('', name.strip())
    if name.isupper():
        name = ' '.join(w if len(w) <= 3 else w.capitalize() for w in name.split())
    return name


CHAPTER_ASIDE = re.compile(r'\b(?:proximity|close|near(?:by)?|distance|day[- ]trips?|far|away|minutes?|hours?|km)'
                           r'\b|\bmiles\b', re.I)


# on a drive between towns a chapter naming a numbered road or a county is the open road between them, no town:
# "Downtown Kerrville", "TX 16" 1:41, "Bandera County" 21:23, "Medina, Texas" 32:00 (ODe2OYlGuP4, DeceleratedTravel:
# Kerrville until 21:23; user, 2026-10-24: drive between towns and chapter names list localities)
OPEN_ROAD_CHAPTER = re.compile(r"(?i)^(?:(?:US|SR|FM|CR|TX|I|[A-Z]{1,2}|hwy|highway|route|rte|interstate"
                               r"|state (?:road|route|highway)|county (?:road|route))[- ]?\d{1,4}\b"
                               r"|.*\bcounty(?: line)?\b)")


LEG_CHAPTER = re.compile(r"^(.+?)\s+(?:-|–|—|to|→|->)\s+(.+?)$")
# a title ending in a drive "A - B" between two places, after anything: "Norway & Sweden 2023/24 Part 10 Stavanger -
# Preikestolen"
TITLE_LEG = re.compile(r"(?<![\w'’.-])([A-ZÀ-ÞĀ-Ž][\w'’.-]+(?: [A-ZÀ-ÞĀ-Ž][\w'’.-]+){0,2})\s[-–—]\s"
                       r"([A-ZÀ-ÞĀ-Ž][\w'’.-]+(?: [A-ZÀ-ÞĀ-Ž][\w'’.-]+){0,2})\s*$")
FERRY_WORD = re.compile(r'(?i)\b(?:ferry|ferries|fähre|ferje|færge|färja|traghetto|ferryboat)\b')


def chapter_localities(chapters, df, near_home=None, near=None, km=150, first=None, open_road=False, leg=None):
    """[(start, end, locality)] stretches of a video by the localities its chapters name, or [] when none does.
    A chapter naming none (a road, a sight) is still in the locality before it; leading ones in the first named.
    near_home(name) gives a locality not in the mapping yet for a chapter that is just a place name. near=(lat,
    lon): only localities within km of it (Nqej7zmNUzI, a Yokohama drive: its "Kanazawa" is a ward of Yokohama,
    not Kanazawa, Ishikawa). first: the locality of the chapters before the first named one (the title's).
    open_road: a drive between towns, whose OPEN_ROAD_CHAPTER stretches have no locality. leg: (A, B) of a title
    ending in "A - B" (TITLE_LEG)."""
    locs = []
    for start, name in chapters:
        if open_road and OPEN_ROAD_CHAPTER.match(CHAPTER_PREFIX.sub('', name.strip(' .!-'))):
            locs.append('open road')
            continue
        if ROAD.search(name):
            locs.append(None)
            continue
        if isinstance(near_home, ChapterTowns):  # (it looks each up near the one before, by the time between)
            near_home.when = start
        loc = _title_locality(name, df, exact_case=True, word_needs_state=True)
        if not loc and (plain := plain_place(CHAPTER_PREFIX.sub('', name.strip(' .!-')))) != name:
            loc = _title_locality(plain, df, exact_case=True, word_needs_state=True)
            name = plain if loc else name
        if loc and near and (at := _locality_anchor(loc, df)) and _km(near[0], near[1], at[3], at[4]) > km:
            loc = None
        if loc and part_of_name(name, loc, df):
            loc = None
        # a town the chapter only measures from: "Proximity to Barcelona" in a Lloret de Mar video (L_YHO-voiLY; user,
        # 2026-10-19), "near X", "a day trip to X", "X is 20 minutes away"
        if loc and CHAPTER_ASIDE.search(name):
            loc = None
        place = CHAPTER_PREFIX.sub('', name.strip(' .!-'))
        # the place written another way: "Driving to Mountaintop" is Mountain Top, PA (user, 2026-10-14: MNpSJ-gIduQ)
        squash = lambda x: re.sub(r'[\W_]+', '', _name_key(str(x)))  # noqa: E731 (spaces and hyphens aside)
        if not loc and len(key := squash(place)) > 3 and \
                len(same := df[[squash(x) == key for x in df['locality']]]) == 1:
            r = same.iloc[0]
            loc = [r['locality'], r['state'] if isinstance(r['state'], str) else None, r['country']]
            if near and (at := _locality_anchor(loc, df)) and _km(near[0], near[1], at[3], at[4]) > km:
                loc = None
        if loc and isinstance(near_home, ChapterTowns) and not near_home.passes(loc):  # Sale, England on the way
            loc = None  # from Sydney to Melbourne (it then looks the name up near the drive)
        # ... also with its state or country after a comma ("Medina, Texas": ODe2OYlGuP4; user, 2026-10-24)
        place = _one_script(re.sub(r",\s*[A-Z][\w'.-]*(?: [A-Z][\w'.-]*){0,2}$", '', place))
        # ... and of two towns side by side the first, else the second: "Gampel / Steg", "Leuk/Susten" (Bs8KDqeeSEE;
        # OpenStreetMap finds no town Leuk near Sion)
        two = re.fullmatch(r"(.+?)\s*/\s*([A-ZÀ-Þ][\w'.-]*(?: [A-ZÀ-Þ][\w'.-]*){0,2})", place)
        # (as a name is written: "MANDRIA VILLAGE" is Mandria)
        for one in (two.groups() if two else (place,)):
            if not loc and near_home and re.fullmatch(r"(?:[A-ZÀ-Þ][\w'.-]*\s?){1,4}", one):
                plain = plain_place(one) if one.isupper() else one.strip()
                loc = near_home(plain) or (plain != one.strip() and near_home(one.strip())) or None
        locs.append(loc)
    named = [loc for loc in locs if loc and loc != 'open road']
    if not named:
        return []
    # a leading chapter that is a leg to other places is the road there, not the first named locality: "Sandvikvåg -
    # Halhjem Ferry" before "Bergen" (z9to2vtH18k was Bergen from 0:15; user, 2026-12-02: "chapters were not used")
    lead = next(i for i, loc in enumerate(locs) if loc and loc != 'open road')
    for i in range(lead):
        name = chapters[i][1]
        hop = LEG_CHAPTER.match(CHAPTER_PREFIX.sub('', name.strip(' .!')))
        if hop and (FERRY_WORD.search(name) or any(
                (o := _title_locality(x, df, exact_case=True, word_needs_state=True))
                and o[0] != (first or named[0])[0] for x in hop.groups())):
            locs[i] = 'open road'
    # a drive titled "A - B" (serpenz71's "Part 10 Stavanger - Preikestolen"): a chapter naming an end that is no
    # locality is out of town (Stavanger was offered to the end, past the "Preikestolen" chapter at 22:12), and when
    # the first locality found is B the chapters before it are the road from A ("Preikestolen - Haugesund": its
    # "Karmøy Tunnel" before "Haugesund"; user, 2026-12-02: "recheck videos ... based on chapters")
    if leg:
        ends = {_name_key(x) for x in leg}
        for i, (_, name) in enumerate(chapters):
            if not locs[i] and _name_key(CHAPTER_PREFIX.sub('', name.strip(' .!-'))) in ends:
                locs[i] = 'open road'
        if _name_key(named[0][0]) == _name_key(leg[1]) and _name_key(leg[0]) != _name_key(leg[1]):
            for i in range(lead):
                locs[i] = 'open road'
    out, current = [], first or named[0]
    for (start, _), loc, nxt in zip(chapters, locs, [t for t, _ in chapters[1:]] + [float('inf')]):
        current = None if loc == 'open road' else loc or current
        if out and out[-1][2] == current:
            out[-1] = (out[-1][0], nxt, current)
        else:
            out.append((start, nxt, current))
    return out


NAME_LEAD = {'downtown', 'uptown', 'midtown', 'central', 'greater', 'old', 'historic', 'city', 'north', 'south',
             'east', 'west', 'welcome', 'entering', 'leaving', 'driving', 'drive', 'arriving', 'back'}


def part_of_name(name, loc, df):
    """Whether the locality named in a chapter follows another capitalised word, so that it is part of a longer
    name, a street or a neighbourhood (PvQnDdF145Q's batch: "Paseo Del Mar" and "Vista Del Mar" in Los Angeles and
    "Corona Del Mar" in Newport Beach are no Del Mar); "Downtown Pasadena" or "City of Malibu" are the place."""
    row = add_video.get_existing_locality_row(df, *loc)[1]
    names = [loc[0]] + (add_video._parse_flat_list_cell(row['locality_aka']) if row is not None else [])
    for n in names:
        if (m := re.search(rf'(?<!\w){re.escape(str(n))}(?!\w)', name, re.I)):
            before = re.findall(r'[\w\'.-]+', name[:m.start()])
            return bool(before) and before[-1][:1].isupper() and before[-1].lower() not in NAME_LEAD
    return False


# a title driving to a place ("Road Trip on SC 11 to Landrum, SC") or leaving it is there only at its end or start
# (user, 2026-10-13: 7Zx1IvuHiPY was offered as Landrum all through its 58 min, mostly highway)
TOWARDS = re.compile(r"\b(?:to|into|towards?|arriv\w* (?:in|at)|heading (?:to|for))\s+(?:downtown\s+)?$", re.I)
LEAVING = re.compile(r"\b(?:leaving|departing)\s+(?:downtown\s+)?$", re.I)
ROLE_GAP_S = 120  # footage left out between two stretches this long: a drive between towns


def title_role(title, loc):
    """'end' when the title drives to the locality, 'start' when it leaves it, else None."""
    m = re.search(rf'(?<!\w){re.escape(loc[0])}(?!\w)', title or '', re.I)
    if not m:
        return None
    before = title[:m.start()]
    return 'end' if TOWARDS.search(before) else 'start' if LEAVING.search(before) else None


def by_role(segments, loc, role):
    """Locality groups: loc for the segments after the last gap of ROLE_GAP_S (role 'end') or before the first
    ('start'), the rest in a group whose locality the reviewer sets."""
    segs = sorted(segments, key=lambda s: s['start'])
    gaps = [i for i in range(1, len(segs)) if segs[i]['start'] - segs[i - 1]['end'] >= ROLE_GAP_S]
    cut = (gaps[-1] if gaps else 0) if role == 'end' else (gaps[0] if gaps else len(segs))
    there, rest = (segs[cut:], segs[:cut]) if role == 'end' else (segs[:cut], segs[cut:])
    return [{'locality': list(loc), 'guessed': True, 'segments': there}] + \
        ([{'locality': None, 'guessed': False, 'segments': rest}] if rest else [])


NAMESAKE_RATIO = 4  # a city this many times bigger than every namesake a title could mean is the one meant


# towns named after a landform: right after a capitalised name they are the end of that name ("Red Rock Canyon"
# is no Canyon, TX: KlILKnTeVag; "Myrtle Beach", "Great Plains"; user, 2026-10-16), unless that word only leads in
# to the place ("Driving Through Summit, NJ")
LANDFORM_TOWNS = {'canyon', 'beach', 'plains', 'summit', 'mesa', 'gap', 'bay'}
LEAD_WORDS = {'in', 'into', 'to', 'from', 'through', 'thru', 'around', 'across', 'near', 'via', 'of', 'and', 'the',
              'downtown', 'drive', 'driving', 'drives', 'visit', 'visiting', 'exploring', 'explore', 'tour', 'night',
              'morning', 'evening', 'sunset', 'sunrise', 'rainy', 'snowy', 'winter', 'summer', 'spring', 'fall',
              'autumn', 'at', 'on', 'by', 'for', 'with'}


def _ends_a_name(title, at):
    """Whether the word before position `at` of the title is a capitalised name word, not a lead-in."""
    m = re.search(r"([A-Za-z][\w'’.]*)\s+$", title[:at])
    return bool(m and m.group(1)[0].isupper() and m.group(1).lower() not in LEAD_WORDS)


# after a town and a street word, these make the street word part of a description, not a street name
# (not "drive": "Cornwall Street Drive" is a street of Vancouver)
AMBIENCE_WORDS = 'ambiences?|ambiances?|sounds?|noise|asmr|tours?|driving|trips?|walks?'


STATE_NAMES = {code: name for name, code in add_video.US_STATE_CODES.items()}
# a place a distance away is no place of the video: "Bronkhorstspruit The Town 50km East of Pretoria" is in
# Bronkhorstspruit (bNxmGqJgMWk; user, 2026-10-20), "The Township 10km from Town" in no Town
DISTANCE_FROM = re.compile(r"(?i:\b\d+(?:[.,]\d+)?\s*(?:km|kms|kilomet(?:er|re)s?|mi|miles?)\s+(?:(?:north|south|east|"
                           r"west)(?:[- ]?(?:east|west))?\s+)?(?:of|from)\s+)[A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*)*")


VEHICLE_WORDS = {'van', 'bus', 'car', 'cab', 'taxi', 'tram', 'truck', 'camper', 'jeep', 'rv', 'suv'}


def _title_locality(title, df, exact_case=False, word_needs_state=False):
    # letters as the mapping writes them: "A" + a combining ring is "Å" (Tjcd2Tk5voc's "ÅRE"; user, 2026-11-30)
    title = DISTANCE_FROM.sub(' ', unicodedata.normalize('NFC', english_states(title) or ''))
    # a small town named by an ordinary word (White, GA; Lead, SD; Happy, TX: ordinary) counts only with its state
    # or its country named too: "White Background Street Noise" (D-96O5mS1m4), "Where Does This Nashville Street
    # Lead?" (user, 2026-10-20). Of 40 reviewed title guesses of such towns the reviewer changed or rejected 36;
    # the 4 kept named the country or the state (Bled, Slovenia; Angered, Sweden; Aspen, Colorado)
    named, low = set(title_countries(title or '')), (title or '').lower()
    found = set()
    for _, row in df.iterrows():
        names = [row['locality']]
        aka = row.get('locality_aka')
        if isinstance(aka, str) and aka.startswith('['):
            names += [a.strip() for a in aka[1:-1].split(',') if a.strip()]
        for name in names:
            if not isinstance(name, str) or not name:
                continue
            state = row['state'] if isinstance(row['state'], str) else ''
            # (a short alias, "LA", counts in capitals only: below)
            # ... and so does one named by a vehicle, whatever its length: "Camper Van Rental Trouble" is no Van,
            # Türkiye (NLGGlzU0B9o; user, 2026-10-28: "Van is a type of car")
            if not word_needs_state and (len(name) > 3 and ordinary(name) or name.lower() in VEHICLE_WORDS) \
                    and row['country'] not in named and not (
                    state and (
                        re.search(rf'\b{re.escape(state)}\b', title or '')
                        or re.search(rf"\b{re.escape(STATE_NAMES.get(state, state).lower())}\b", low))):
                continue
            # short aliases such as "LA" only count in capitals, so "la" in a Spanish title does not match
            flags = 0 if exact_case or len(name) <= 3 else re.I
            written = re.escape(name)
            # ... or all in capitals when the title names its country too: "DRIVE TOUR SWEDEN - ÅRE SKI AREA" is Åre
            # (Tjcd2Tk5voc; user, 2026-11-30)
            if len(name) <= 3 and name != name.upper() and row['country'] in named:
                written = f'(?:{written}|{re.escape(name.upper())})'
            # "New Ringgold" is not Ringgold: a "New" before a name makes it another place
            # and "Jerome Ave" is a street, not Jerome
            # likewise "Mt. Lebanon" is not Lebanon, nor "Fort Lee" Lee or "Port Jefferson" Jefferson
            # and "Hampton Inn" a hotel, not Hampton (4FkZW-vMSE8), "Morris Park" a park or a neighbourhood, not
            # Morris (i5kaJ7ePcpQ), and "Upstate New York" the state (VhIUTVhXa2U)
            # nor part of a name with an apostrophe in it: "Rural roads in Lin’an" is no Lin, Albania (s4w6a0_vGfQ;
            # user, 2026-10-30), but "Boston's streets" is Boston and "Tunnel d'Aragnouet" Aragnouet
            pattern = (rf'(?<!\w)(?<![Nn]ew\s)(?<!Mt\.\s)(?<!Mt\s)(?<!Mount\s)(?<!Ft\.\s)(?<!Fort\s)'
                       rf'(?<!St\.\s)(?<!Saint\s)(?<!Port\s)(?<![Uu]pstate\s){written}(?!\w)'
                       rf'(?![\'’](?!s\b)\w)'
                       rf'(?!\.?\s+(?:{STREETS}|St|Inn|Park)\b(?!\s+(?:{AMBIENCE_WORDS})\b))'
                       # ... nor "White Noise" White, GA (rL6jIS8yhMI, 0SYdMalf8Yo, c3m1ExoLevo: "Nashville Road
                       # Ambience | White Noise ASMR" is Nashville; user, 2026-10-17)
                       rf'(?!\s+noise\b)')
            if (word_needs_state and name.lower() in COMMON_WORDS) or name.lower() in DEMONYMS:
                if not isinstance(row['state'], str):
                    continue
                # (the state's code or its name: "Apex, North Carolina", EJE5JcJQVUQ; user, 2026-11-30)
                written_state = re.escape(row['state'])
                if row['country'] == 'United States' and row['state'] in STATE_NAMES:
                    written_state += f'|(?i:{re.escape(STATE_NAMES[row["state"]])})'
                pattern += rf',\s*(?:{written_state})\b'
            state = row['state'] if isinstance(row['state'], str) else ''
            # (a word written in lower case where the title capitalises names is the word: "What is a car boot
            # sale?" is no Sale, UK, XIl2mLANNjE; user, 2026-12-07)
            spans = [m.span() for m in re.finditer(pattern, title or '', flags)
                     if not (flags and name.lower() in COMMON_WORDS and m.group(0)[:1].islower()
                             and any(c.isupper() for c in title or ''))
                     and not (word_needs_state
                              and (other := re.match(r',\s*([A-Z]{2})\b', (title or '')[m.end():]))
                              and other.group(1) != state)
                     and not (name.lower() in LANDFORM_TOWNS and _ends_a_name(title or '', m.start()))]
            if spans:
                state = row['state'] if isinstance(row['state'], str) else None
                found.update(((row['locality'], state, row['country']), s) for s in spans)
    # a name inside a longer matched name is no place of its own: "York" in "New York" is not York, PA
    # and the state after a town's name is its state, no place of its own: "New Rochelle, New York" is not New York
    title = title or ''
    # a town written with a province it is not in is a namesake there, and the title's town not in the mapping yet:
    # "Candelaria Quezon" is no Candelaria, Zambales, and "San Antonio, Quezon | Padre Garcia to Tiaong" no Padre
    # Garcia (mywhqHkbAiU, 4WAzx3TxEJ8; user, 2026-10-23)
    # (of namesakes in several provinces the one in the province named; a name inside a longer one aside: the
    # Burgos in "Padre Burgos, Quezon", UAaMSusWUoE)
    wrong = set()
    for loc, (a, b) in found:
        if loc[2] != 'United States' and isinstance(loc[1], str) \
                and not any(x <= a and b <= y and (x, y) != (a, b) for _, (x, y) in found) \
                and (m := re.match(r"\s*,?\s*([^\W\d_][\w'-]*)(\s+[^\W\d_][\w'-]*)?", title[b:])) \
                and (named := next((_name_key(p) for p in (m.group(1) + (m.group(2) or ''), m.group(1))
                                    if _name_key(p) in provinces(loc[2])), None)) \
                and (own := province_key(loc[1], loc[2])) and own != named:
            if not any(o[0] == loc[0] and isinstance(o[1], str) and province_key(o[1], o[2]) == named
                       for o, _ in found):
                return None
            wrong.add(loc)
    found = {(loc, span) for loc, span in found if loc not in wrong}
    # a name inside a state's or a country's longer name is no place: "Carolina" in "Cary, North Carolina" is no
    # Carolina, Puerto Rico (relaxingwalks: 13 drives in Cary, Raleigh, Apex, ... found no locality in their
    # descriptions; user, 2026-11-30)
    regions = [m.span() for region in (*add_video.US_STATE_CODES, *COUNTRIES) if ' ' in region
               for m in re.finditer(rf'(?<!\w){re.escape(region)}(?!\w)', title, re.I)]
    found = {(loc, (a, b)) for loc, (a, b) in found
             if not any(x <= a and b <= y and (x, y) != (a, b) for x, y in regions)}
    spanned = found
    found = {loc for loc, (a, b) in found
             if not any(x <= a and b <= y and (x, y) != (a, b) for other, (x, y) in found if other != loc)
             and not any(other != loc and re.fullmatch(r',\s*', title[y:a])
                         and add_video.US_STATE_CODES.get(title[a:b].lower()) == other[1]
                         for other, (x, y) in found)
             # a state's name or code after a comma is the state, also when the town before it is new: "Johnson City,
             # New York" and "Scarsdale, Westchester, NY" are not New York City
             and not ((title[a:b].lower() in add_video.US_STATE_CODES
                       or title[a:b] in add_video.US_STATE_CODES.values()) and re.search(r'\w\s*,\s*$', title[:a]))
             # ... and a province's name after a town's, with a comma or without, the province: "Lucban, Quezon",
             # "Candelaria Quezon Driving Tour" are no Quezon, Nueva Ecija (TheStrollGuys; user, 2026-10-22)
             and not (loc[2] != 'United States' and _name_key(title[a:b]) in provinces(loc[2])
                      and re.search(r'[^\W\d_]\s*,?\s*$', title[:a])
                      # ... when the locality is a small town in another province, not the province's city
                      # (Kermanshah, Ben Tre, Berlin, Buenos Aires)
                      and isinstance(loc[1], str) and _name_key(loc[1]) != _name_key(title[a:b])
                      and float(pd.to_numeric(df.loc[(df['locality'] == loc[0]) & (df['country'] == loc[2]),
                                                     'population_locality'], errors='coerce').max() or 0)
                      < TITLE_CITY_POP)}
    # a title naming a US state is in it: Davenport, FL is a namesake of the one in "Davenport, Iowa", and
    # Philadelphia, MS of the one in "Philadelphia, Pennsylvania" ("Washington DC" is no Washington State:
    # WTgD6zV2Vzs; user, 2026-10-22)
    states = {code for name, code in add_video.US_STATE_CODES.items()
              if re.search(rf'\b{re.escape(name)}\b(?!,? ?D\.? ?C\b)', title, re.I)
              or re.search(rf',\s*{code}\b', title)}
    if states:
        found = {loc for loc in found if loc[2] != 'United States' or not loc[1] or loc[1] in states}
        # ... and a place found in the state named beats one abroad: "the Preston golf neighborhood in Cary, North
        # Carolina" is no Preston, England (A_cPQJt-id4; user, 2026-11-30)
        if any(loc[2] == 'United States' and loc[1] in states for loc in found):
            found = {loc for loc in found if loc[2] == 'United States'}
    # in a description (word_needs_state) naming several towns, the one written with its state is where it was
    # filmed: "Kitts Creek in Morrisville, North Carolina, ... a short drive from Raleigh, Durham, Cary" is Morrisville
    # (U_Z2pOR58RU; user, 2026-11-30). Not "between Cary and Pittsboro, North Carolina" (cVeh-WT-UCU: New Hill)
    if word_needs_state and len(found) > 1 and not re.search(r'\bbetween\b', title, re.I):
        with_state = {loc for loc, (a, b) in spanned if loc in found and loc[2] == 'United States'
                      and loc[1] in STATE_NAMES
                      and re.match(rf',\s*(?:{loc[1]}|(?i:{re.escape(STATE_NAMES[loc[1]])}))\b', title[b:])}
        if len(with_state) == 1:
            found = with_state
    if len(found) > 1 and len({loc[0] for loc in found}) == 1:  # namesakes: a big city beats small towns
        pop = {loc: float(pd.to_numeric(df.loc[(df['locality'] == loc[0]) & (df['country'] == loc[2])
                                               & ((df['state'] == loc[1]) if loc[1] else df['state'].isna()),
                                               'population_locality'], errors='coerce').max() or 0)
               for loc in found}
        big = max(pop, key=pop.get)
        # "Never Expected Cleveland Downtown…" is Cleveland, OH (FbIYNiwpBaw), not Cleveland, TN
        if pop[big] >= TITLE_CITY_POP and all(pop[big] >= NAMESAKE_RATIO * v for k, v in pop.items() if k != big):
            return list(big)
    return list(found.pop()) if len(found) == 1 else None


# nationality words are towns only written with their state: "USA and Canadian Border" is no Canadian, TX
# (uG7ZUl7t48M)
DEMONYMS = {'american', 'canadian', 'mexican', 'russian', 'german', 'french', 'italian', 'chinese', 'japanese',
            'korean', 'indian', 'irish', 'english', 'dutch', 'polish', 'spanish', 'cuban', 'brazilian'}
# words of titles that are no place ("Beautiful Evening Drive", "4K ASMR"); runs of capitalised words without
# them are looked up as places ("Al Khan Beach", "Jebel Jais Mountain")
# a continent ("Is Warsaw the Greenest Capital in Europe?" found a Europe in Bydgoszcz: kP-SF8QIlEQ)
CONTINENTS = {'europe', 'asia', 'africa', 'oceania',
              # ... and their adjectives: "An Adventure in a European Village" was Mariupol (JdfGVt6Vzls; user,
              # 2026-12-04)
              'european', 'asian', 'african', 'scandinavian'}
NOT_PLACE = {'around', 'across', 'through', 'along', 'near', 'inside',
             'drive', 'drives', 'driving', 'beautiful', 'relax', 'relaxing', 'chilled', 'morning', 'afternoon',
             'evening', 'night', 'midnight', 'sunrise', 'sun', 'rise', 'sunset', 'unedited', 'sounds', 'sound',
             'asmr', 'vlog', 'travel', 'video', 'episode', 'part', 'visit', 'visiting', 'tour', 'tours', 'trip',
             'uhd', 'hd', 'fps', 'live', 'stream', 'subscribe', 'thanks', 'watching', 'enjoy', 'please', 'new',
             'route', 'journey', 'heavy', 'windy', 'cloudy', 'rainy', 'foggy', 'nice', 'view', 'best', 'my', 'i',
             'friday', 'saturday', 'sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'january', 'february',
             'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december',
             # travel-vlog titles: "Exploring Worthington, Ohio | Historic Village, Beautiful Downtown"
             'exploring', 'explore', 'discover', 'discovering', 'welcome', 'touring', 'cruising', 'inside',
             'historic', 'charming', 'scenic', 'downtown', 'village', 'communities', 'community', 'one', 'pov',
             # the weather and the like: "Driving In The Rain" is no Washington, DC (3VrSWe479-g)
             'rain', 'raining', 'storm', 'thunderstorm', 'snow', 'snowfall', 'hail', 'flood', 'flooding', 'flash',
             'warning', 'issued', 'fireworks', 'never', 'expected', 'changed', 'border',
             # "Let's" in a description is no San Diego (CGwuQYmG0JY)
             'let', 'lets', "let's", 'let’s', 'join', 'watch', 'enjoy', 'come',
             # "| No Music" ends every title of some channels: "Music, California" was San Diego (0iaHhzw0VhQ)
             'music', 'commentary', 'narration', 'talking'} | DEMONYMS | CONTINENTS
# Italian ones too ("Madonna della Corona", sFkpN_MHn34; not "di": Indonesian for "in", "Berkendara di Kota Malang")
PLACE_JOINERS = {'al', 'el', 'de', 'del', 'la', 'le', 'of', 'the', 'bin', 'bu', 'van', 'von', 'da', 'do', 'dos',
                 'della', 'delle', 'dello', 'degli', 'dei',
                 # "Weston super Mare" is Weston-super-Mare, not a Weston (dvdR6jSq4FY; user, 2026-11-02)
                 'super', 'upon'}
# Vietnamese syllables of two letters that start or end a town's name in a title without accents: "Ho Chi Minh 4K
# Scooter Driving" was "Chi Minh" (qGwQoICAft4; user, 2026-12-01), and so "Ha Noi", "Sa Pa", "Tam Ky", "Phu Ly";
# not "Ca" (California: "Orosi,Ca Cutler,Ca")
VN_SHORT = {'ho', 'ha', 'sa', 'pa', 'ba', 'xa', 'ky', 'ly', 'lu', 'na'}


def _vn_syllables(tokens):
    """place_phrases' tokens, with a "|" that ends a run before a VN_SHORT syllable starting a name after longer
    words ("Vietnam | Ho Chi Minh City", "Rolls-Royce Motor Cars | Ho Chi Minh City"), and the indexes of the VN_SHORT
    syllables that belong to a name: before a syllable ("Ho Chi", "Sa Pa") or after syllables only ("Tam Ky", "Sa Pa";
    not "Allentown Pa", "Mountain Top Pa": Pennsylvania), written "Ho" ("HO" too, no state's code; not "KY", "PA") and
    not said twice ("Ho Ho Ho Christmas", "Ha Ha")."""
    def syllable(t):
        return t[:1].isupper() and t.isalpha() and len(t) <= 5

    out, keep = [], set()
    for i, t in enumerate(tokens):
        w, prev, nxt = t.lower(), tokens[i - 1] if i else '', tokens[i + 1] if i + 1 < len(tokens) else ''
        if w in VN_SHORT and (t[1:].islower() or w in ('ho', 'ha')) and w not in (prev.lower(), nxt.lower()):
            back = list(itertools.takewhile(lambda x: x[:1].isupper() and x.replace('-', '').isalpha(),
                                            reversed(tokens[:i])))
            if syllable(nxt):
                if back and not all(syllable(x) for x in back):
                    out.append('|')
                keep.add(len(out))
            elif back and all(syllable(x) for x in back):
                keep.add(len(out))
        out.append(t)
    return out, keep


# "...from A to B in the Bronx, New York (2026)": the place after the last "in" holds the whole drive, when no
# other name follows it but its state or country
# and in Spanish: "Desde Hato Rey hasta Rio Piedras en San Juan, Puerto Rico" (area_city checks the start is in it)
# the town after a route's comma: "Muxton To Wellington Market, Telford in 4K" (see locate_now)
ROUTE_AREA = re.compile(r"\b(?:to|To|TO)\b[^,|]+,\s*([A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*){0,2})\s*(?:\bin\b.*|[|(].*)?$")
DRIVE_AREA = re.compile(r"(?:\bfrom\b.+\bto\b|\b(?:[Dd]esde|de)\b.+\b(?:hasta|hacia|a|al)\b"
                        r"|^.+\b(?:hasta|hacia|al?)\b).+"
                        r"\b(?:in|en) (?:the )?([A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*){0,3})"
                        r"(?:,\s*([A-Z][\w .'-]*))?\s*(?:\bin \d{4}\b.*|[|(].*)?$")


# US states as Spanish titles write them ("Allentow, Pensilvania"), read as the English name
SPANISH_STATES = {'Pensilvania': 'Pennsylvania', 'Nueva York': 'New York', 'Nueva Jersey': 'New Jersey',
                  'Carolina del Norte': 'North Carolina', 'Carolina del Sur': 'South Carolina',
                  'Dakota del Norte': 'North Dakota', 'Dakota del Sur': 'South Dakota', 'Nuevo México': 'New Mexico',
                  'Nuevo Mexico': 'New Mexico', 'Virginia Occidental': 'West Virginia', 'Luisiana': 'Louisiana',
                  'Misisipi': 'Mississippi', 'Misuri': 'Missouri', 'Míchigan': 'Michigan', 'Oregón': 'Oregon',
                  'Hawái': 'Hawaii', 'Tennesse': 'Tennessee'}
_SPANISH_STATE = re.compile(r'\b(' + '|'.join(map(re.escape, SPANISH_STATES)) + r')\b')


def english_states(title):
    return _SPANISH_STATE.sub(lambda m: SPANISH_STATES[m.group(1)], title or '')


STREET_WORDS = {'ave', 'avenue', 'blvd', 'boulevard', 'rd', 'road', 'street', 'hwy', 'highway', 'pkwy', 'parkway',
                'expy', 'expressway',
                # a motorway in any language is no place: OpenStreetMap put "AUTOBAHN" in Kufstein (jIFOFX9h4aE,
                # "GERMAN AUTOBAHN AT SUNSET"; user, 2026-10-26)
                'autobahn', 'autoroute', 'autopista', 'autostrada', 'motorway', 'freeway', 'tollway', 'autocesta',
                'autostrasse', 'autoput', 'snelweg'}


STREETS = '|'.join(w.capitalize() for w in STREET_WORDS)


@lru_cache(maxsize=None)
def _country_keys():
    return frozenset(_name_key(c) for c in COUNTRIES)


# what a sight's name ends with
LANDMARKS = ('Museum|Castle|Monastery|Abbey|Cathedral|Church|Palace|Fortress|Citadel|Zoo|Airport|Stadium|'
             'University|Temple|Shrine|Mosque|Lighthouse|Waterfalls?|Falls|Dam|Reservoir|Gardens?|Market|Station')
# ... and the words that end a place's name but may be inside a sight's: "Village Museum", "Night Market", not
# "Walk Around Kandal Market" or "Amazing Drive Airport"
SIGHT_INNER = {'village', 'night', 'historic', 'community', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday',
               'saturday', 'sunday'}


SEA_NAME = re.compile(r"(?:the\s+)?(?:Mediterranean|Atlantic|Pacific|Caribbean|Adriatic|Aegean|Baltic|Arctic|Ionian|"
                      r"Tyrrhenian|Caspian|(?:Black|Red|North|Dead|Marmara) Sea|Indian Ocean)"
                      r"(?:\s+(?:Sea|Ocean|Coast|Coastline|Riviera))?", re.IGNORECASE)


def word_alone(word):
    """Whether a word is a car's make or a holiday and no town of the mapping (NOT_PLACE_ALONE)."""
    return word.lower() in NOT_PLACE_ALONE and word.lower() not in _all_mapping_names()


def place_phrases(text, limit=4):
    """Runs of capitalised words in a title or description that may name a place, longest first: "Al Khan
    Beach" from "Beautiful Sun Rise at Al Khan Beach, unedited sounds". Hashtags and links are skipped."""
    # in English when written in another language: every capitalised Vietnamese word is no town ("THÁNG", the
    # month, was Thắng: dFeQ32cS3WM; "Chung Cư", apartments, was Chung), and "Hà Nội" reads as Hanoi
    # ponytail: english() translates the first 1000 characters only; enough for titles and a description's top lines
    # a hashtag repeating a word of the text is a place of its own, a region's one not written in it says where to
    # look ("Derry Raod Mississauga #canada #automobile #ontario #mississauga": Mississauga, Ontario, the typo "Raod"
    # no street word; zyu3kdvagkQ; user, 2026-10-29); a country or region written out is in its run already
    # ("Brampton Ontario Canada #canada #ontario #brampton", reviewed Brampton)
    bare = re.sub(r'#\w+', ' ', text or '')
    regions = {r.lower() for r in _region_names()}
    tagged = [m.group(0) for tag in dict.fromkeys(x.lower() for x in re.findall(r'#([^\W\d_]{4,})', text or ''))
              if tag not in NOT_PLACE and not ordinary(tag) and tag not in regions
              and _name_key(tag) not in _country_keys()
              and (m := re.search(rf'\b{re.escape(tag)}\b', bare, re.IGNORECASE)) and m.group(0)[:1].isupper()]
    tagged += [tag.title() for tag in dict.fromkeys(x.lower() for x in re.findall(r'#([^\W\d_]{4,})', text or ''))
               if tag in regions and _name_key(tag) not in _country_keys()
               and not re.search(rf'\b{re.escape(tag)}\b', bare, re.IGNORECASE)]
    written, translated = text, english(text)
    text = translated or text
    text = DISTANCE_FROM.sub(' ', english_states(text) or '')
    text = re.sub(r'#\w+|https?://\S+|www\.\S+', ' ', text or '')
    text = re.sub(r'\b(New York|Washington) State\b', r'\1', text)  # no "York State" (Albany, New York State)

    # "Mt. Lebanon" is one name (Mount Lebanon), not Lebanon; "Main St. Hackensack" keeps its street
    def saint(m):
        street = m.group(1) == 'St' and re.search(r"\b[A-Z][\w'’]*\s*$", text[:m.start()])  # "Main St."
        return m.group(0) if street else {'Mt': 'Mount ', 'Ft': 'Fort ', 'St': 'Saint '}[m.group(1)]
    text = re.sub(r"\b(Mt|Ft|St)\.?\s+(?=[A-Z])", saint, text)
    phrases, run, before = [], [], ''
    # Vietnamese names are of syllables, many of two letters: "Xã An Thủy" ("An Thuy Commune") was looked up as "Thuy
    # Commune", found as Vĩnh Thủy 760 km away, and "Ba Tri" as "Tri" (qG9Q7HKoKAE; user, 2026-12-01)
    syllables = bool(re.search('[\u1ea0-\u1ef9đĐơƠưƯ]', written or ''))
    # a hyphen inside a word only ("Wilkes-Barre"): "Brooklyn Downtown- 15 mins" names Brooklyn (pj_63OC2rSM)
    tokens, vn_short = _vn_syllables(re.findall(r"[^\W\d_](?:[\w'’]|-(?=\w))*|[^\w\s]+|\d\w*", text) + ['.'])
    for i, token in enumerate(tokens):
        word = token.lower()
        if not run:
            start_after = before  # the word before a run: "Downtown Buffalo"
        before = word
        # a street is no place: "3 Ave Bronx" names the Bronx, "Jerome Ave" no town Jerome ("St" only after a
        # name: "St. Clair" is Saint Clair)
        if word in STREET_WORDS or word == 'st' and run:
            run = []
            continue
        # "Macalelon Border to Town Proper & Catanauan Border": the towns next door, not where the drive is
        # (l-Z3srzA9DY is General Luna; user, 2026-10-22)
        if word in ('border', 'boundary') and run:
            run = []
            continue
        # a two-letter word that joins nothing ends a name: "Orosi,Ca Cutler,Ca" names Orosi and Cutler
        # ... but within a country's name: "Pretoria South Africa" is Pretoria (BdBy8VdJzjM)
        country = run and word in CONTINENTS and _name_key(f'{run[-1]} {token}') in _country_keys()
        if (token[:1].isupper() and (word not in NOT_PLACE or country)
                and (len(token) > 2 or word in PLACE_JOINERS or syllables and len(token) == 2 or i in vn_short)
                or run and word in PLACE_JOINERS):
            run.append(token)
            continue
        while run and run[-1].lower() in PLACE_JOINERS:
            run.pop()
        if any(w.lower() in HOLIDAYS for w in run):  # "Dyker Heights Christmas Lights" (HOLIDAY_THINGS)
            k = len(run)
            while k and run[k - 1].lower() in HOLIDAY_THINGS:
                k -= 1
            if k and run[k - 1].lower() in HOLIDAYS:
                while k and run[k - 1].lower() in HOLIDAYS:
                    k -= 1
                run = run[:k]
        # a word that is also a common one names a place next to "downtown" ("Buffalo Downtown", PhIhzm_NmlQ)
        near_downtown = bool({word, start_after} & {'downtown', 'uptown', 'midtown'})
        # (a town of a word, Reading, is no ordinary word: ordinary)
        # nor a run of generic words only ("Big City" was Big Sandy, TN, where OpenStreetMap knows a "Big City":
        # hRsq3ZIlutc, F3v0VUnd_LI; "For Sleep", "Minute White Noise", "Busy Streets"; user, 2026-10-20), nor an
        # ordinary word ("Let's" was San Diego); names of ordinary words stay (Forest Hills, Park Slope, White City)
        words = [w.lower() for t in run for w in re.split(r"['’]", t) if w]  # "Let's"; "I-80" stays one
        plain = not near_downtown and bool(words) and (
            all(ordinary(w) for w in words) if len(run) == 1 else all(w in GENERIC_RUN for w in words))
        # nor the end of a region's name whose first word is no place word: "York" of "New York" was York, PA
        # (NrJkGqKNQfU: "Around Olean, Cattaraugus County, New York, USA"; user, 2026-10-28), "Mexico" of "New Mexico"
        tail = bool(run) and f"{start_after} {' '.join(run)}".lower() in regions
        thing = len(run) == 1 and word_alone(run[0])  # NOT_PLACE_ALONE
        if run and not plain and not tail and not thing and (len(run) > 1 or len(run[0]) > 3):
            phrases.append(' '.join(run))
        run = []
    # a name written with its state ("Cutler,Ca", "Dorado,Puerto Rico") is a place even when it is also a word,
    # and goes first
    word = r"[A-ZÀ-Þ](?:[^\W\d_]|['’-])+"  # accents too: San Sebastián, Peñuelas
    with_state = re.findall(rf"\b({word}(?: {word}){{0,3}}),\s*[A-Z][A-Za-z]\b", text)
    # or with a US state's code and no comma: "Buffalo NY", "Atlanta GA"
    codes = '|'.join(sorted(set(add_video.US_STATE_CODES.values())))
    with_state += [x for x in re.findall(rf"\b({word}(?: {word}){{0,3}}) (?:{codes})\b", text)
                   if not set(x.lower().split()) & NOT_PLACE]
    # the state or country named that way comes along: it says where to look for the name ("New York" itself
    # is no run of the words above, "New" being no place word)
    # "Coram in Suffolk, New York": the town before " in " is named that way too, ahead of the county after it
    with_state += [x for x, y in re.findall(rf"\b({word}(?: {word}){{0,3}}) in ({word}(?: {word}){{0,3}})\s*,\s*"
                                            rf"[A-Z][\w'’]*(?: [A-Z][\w'’]*){{0,2}}", text)
                   if not set(x.lower().split()) & NOT_PLACE]  # not "Driving" in "Driving in Brooklyn, New York"
    # the region may run on into the title ("Independence, Missouri Driving Tour"): its longest start that is one
    for x, y in re.findall(rf"\b({word}(?: {word}){{0,3}})\s*,\s*([A-Z][\w'’]*(?: [A-Z][\w'’]*){{0,2}})", text):
        region = next((r for k in range(len(y.split()), 0, -1)
                       if (r := ' '.join(y.split()[:k])) in _region_names()), None)
        # ... not a region of compass words that only starts a longer name: "Hamnavoe, West Burra" names no region
        # "West" (one of Cameroon's), whose lookup gave Groningen (8zE_cRem2OY, Shetland; user, 2026-10-25)
        if region and region != y and set(region.lower().split()) <= COMPASS_WORDS:
            region = None
        # (and no name of words that are no place's: "Sirtaki time, D1, Europe, Greece" was Paralia, found for
        # "Europe, Greece"; Z9BUjHw-kGg; user, 2026-12-05: "it is a country")
        if region:
            with_state += [x, region] if not all(w in NOT_PLACE for w in x.lower().split()) else [region]
    # a sight's name with a word inside that ends a place's name is the sight: "the Maramures Village Museum"
    # is in Sighetu Marmației, "Maramures" alone a county (7E8ARSyeWZk; user, 2026-10-29)
    with_state += [x for x in re.findall(rf"\b((?:{word} ){{1,3}}(?:{LANDMARKS}))\b", text)
                   if set(x.lower().split()[1:-1]) & NOT_PLACE and x.split()[0].lower() not in NOT_PLACE
                   and set(x.lower().split()[1:-1]) & NOT_PLACE <= SIGHT_INNER]
    # (a sea's name is no place: "Beautiful Spring Drive Along the Mediterranean" was the Mediterranean
    # Civilizations Museum in Antalya: At7MojYCb0I)
    # ... and the word the translation puts after a Vietnamese name for its unit ("Thị Trấn Ba Tri" is "Ba Tri Town",
    # which OpenStreetMap does not know: Ba Tri; qG9Q7HKoKAE)
    # ... and the abbreviation before it: "TX Phú Thọ" is thị xã (the town of) Phú Thọ (4DOcMqYMRXM; user, 2026-12-01)
    if syllables:
        phrases = [re.sub(r'^(?:TX|TP|TT|Tx|Tp|Tt)\.?\s+(?=\S)', '',
                          re.sub(r'(?<=\w) (?:Town|Commune|Ward|Township)$', '', p)) for p in phrases]
    unique = list(dict.fromkeys(p for p in phrases if len(p.split()) <= 5 and not SEA_NAME.fullmatch(p)))
    out = list(dict.fromkeys(with_state + sorted(unique, key=lambda p: -len(p.split())) + tagged))[:limit]
    # ... but a town's one-word name the translation renamed is looked for as written: the town of Lipsko in
    # "[CABVIEW] Sandomierz - Lipsko dk 79" became Leipzig, Polish for it (mqNSUmRnHog; user, 2026-10-18), and
    # OpenStreetMap knows a city by its names in other languages too
    if translated:
        w, t = written.split(), translated.split()
        for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, w, t).get_opcodes():
            name, renamed = (' '.join(x).strip(',.:;!?()[]') for x in (w[i1:i2], t[j1:j2]))
            if op == 'replace' and i2 - i1 == j2 - j1 == 1 and renamed in out and name[:1].isupper():
                out[out.index(renamed)] = name
        # ... and so is the name heading a title, which the translation turned into words: "Marinci 4K | Vožnja …"
        # was "Marines 4K", "Granice" "Borders", "Satnica" "Hourly rate", "Ivanovci Đakovački" "Ivanovci Đakovo"
        # (_X0khQFSIJY; user, 2026-11-02)
        cap = rf"[{CAPITALS}](?:[^\W\d_]|['’-])+"  # Đ too
        head, renamed = (re.match(rf"\s*({cap}(?: {cap}){{0,2}})\s*(?:\d+[Kk]\b|[|:–—]|\s-\s)", x)
                         for x in (written, translated))
        if head and not head.group(1).isupper() and (not renamed or renamed.group(1) != head.group(1)):
            out = [head.group(1)] + [x for x in out if not renamed or x != renamed.group(1)]
    # "IN THE WORLD" names no place: "THE MOST POLLUTED CITY IN THE WORLD" was a "The World" in Gurugram
    # (U-FxxqGEnXo; user, 2026-11-05); "Walt Disney World" is one
    out = [x for x in out if re.sub(r'^the\s+', '', x.strip().lower()) != 'world']
    # ... nor a town's centre: "England by Road - Leominster - west to south via Town Centre" was "Town Centre,
    # England", an area of Craven Arms (-m6wZpXTvM4, g4shf; user, 2026-11-26: the city is in the title), and
    # "Honiton Town Centre from the east, Devon" is Honiton (vCXzVHx30ew: no locality found)
    out = [y for x in out if (y := TOWN_CENTRE_TAIL.sub('', x.strip())) and not CITY_HEART.fullmatch(y)]
    return list(dict.fromkeys(out))


COMPASS_WORDS = {'north', 'south', 'east', 'west', 'central', 'centre', 'center', 'northern', 'southern', 'eastern',
                 'western', 'north-east', 'north-west', 'south-east', 'south-west', 'upper', 'lower', 'far'}


@lru_cache(maxsize=1)
def _region_names():
    """Names of the countries of the mapping and of every state, province or region (pycountry)."""
    return set(COUNTRIES) | {sub.name for sub in pycountry.subdivisions}


NOMINATIM_SLOT = os.path.join(tempfile.gettempdir(), 'crowd_nominatim.slot')
# True in a review page (review() sets it): LocationIQ's 5,000 lookups a day are kept for the review pages, and a
# refused lookup fails at once there instead of waiting minutes (user, 2026-10-23: the GPS check and channel runs
# used the day's 5,000 up, and Apply then waited minutes on the public Nominatim with the plan locked)
IN_REVIEW_PAGE = [False]


_LocationIQ = add_video.LocationIQ  # also add_video's first choice for a new locality's coordinates


def _locationiq_key():
    try:
        return common.get_secrets('locationiq_api_key')
    except (KeyError, OSError, ValueError):
        return None


def _nominatim(method, *args, **kwargs):
    """A geocode or reverse call: in a review page (IN_REVIEW_PAGE) through LocationIQ when the secret file has
    "locationiq_api_key" (2 a second); else, or when LocationIQ refuses (its daily 5,000 are used up), through the
    public Nominatim at most once a second across every process on this computer (its usage policy; a channel run
    and a review page may ask at the same time). When Nominatim answers "too many requests" a batch job asks again
    after 1, 2 and 4 minutes; a review page gives up at once (GeocoderRateLimited), as it waits with the plan
    locked."""
    if IN_REVIEW_PAGE[0] and (key := _locationiq_key()):
        time.sleep(0.5)
        try:
            return getattr(_LocationIQ(key), method)(*args, **kwargs)
        except (GeocoderRateLimited, GeocoderQuotaExceeded, GeocoderAuthenticationFailure,
                GeocoderInsufficientPrivileges):
            pass
        except GeocoderServiceError as e:  # 404: LocationIQ found nothing, Nominatim may (OJm2GB-6-1E's
            if '404' not in str(e):         # "Henry Hudson Highway, New York" with all the mapping's countries)
                raise
    for wait in (None,) if IN_REVIEW_PAGE[0] else (60, 120, 240, None):
        with open(NOMINATIM_SLOT, 'a+') as slot:
            fcntl.flock(slot, fcntl.LOCK_EX)
            slot.seek(0)
            last = float(slot.read() or 0)
            time.sleep(max(0.0, last + 1.1 - time.time()))
            try:
                return getattr(Nominatim(user_agent='crowd-dataset-propose-segments'), method)(*args, **kwargs)
            except GeocoderRateLimited as e:
                if wait is None:
                    raise GeocoderRateLimited('OpenStreetMap refuses lookups for now (too many requests): try again '
                                              'in a few minutes') from e
            finally:
                slot.seek(0)
                slot.truncate()
                slot.write(str(time.time()))
        time.sleep(wait)


# OpenStreetMap files these US territories under the US ("US-PR"); the mapping has them as countries
US_TERRITORIES = {'PR', 'GU', 'VI', 'AS', 'MP'}


# ... and Hong Kong and Macau under China ("CN-HK" one level up from the states): the mapping has them as countries
# (Hong Kong and Kwai Chung came as Chinese towns of no state; 2026-11-14)
CN_SARS = {'CN-HK': 'HK', 'CN-MO': 'MO'}


def _country_code(address):
    """The ISO country code of an address, a US territory as its own: Adjuntas is in PR, not the US; Hong Kong and
    Macau too."""
    code, region = (address.get('country_code') or '').upper(), _region_code(address)
    if code == 'CN' and (sar := CN_SARS.get(address.get('ISO3166-2-lvl3') or '')):
        return sar
    return region[3:] if code == 'US' and region[3:] in US_TERRITORIES else code


def _region_code(address):
    """The ISO 3166-2 code of an address's state ("US-PA"): Nominatim gives it, LocationIQ only the state's name."""
    if address.get('ISO3166-2-lvl4'):
        return address['ISO3166-2-lvl4']
    try:
        subdivisions = pycountry.subdivisions.get(country_code=(address.get('country_code') or '').upper()) or []
    except (KeyError, LookupError):
        return ''
    state = _name_key(address.get('state') or '')
    return next((d.code for d in subdivisions if _name_key(d.name) == state), '') if state else ''


def _osm_name(raw):
    """A result's own name (LocationIQ may give only the full display name, whose first part it is), one of them
    when OpenStreetMap writes two (_osm_names)."""
    return _osm_names(raw.get('name') or (raw.get('display_name') or '').split(',')[0])[0]


# what OpenStreetMap writes in brackets after a name to tell it from a namesake: the kind of place ("Lajkovac (Town)"
# beside the village "Лајковац (село)": ecGzYawTtbc; user, 2026-12-06: "why add Town"), a part ("Poya (partie nord)",
# a US census "(balance)") or a region's code ("Kandalama (WP)", "Pale Municipality (RS)"); not a name's own bracket
# ("Frankfurt (Oder)", "Halle (Saale)")
NAME_NOTE = re.compile(r'\s*\((?:town|city|village|municipality|borough|balance|partie (?:nord|sud|est|ouest)|'
                       r'(?:north|south|east|west)(?:ern)? part|grad|selo|varo[sš]|naselje|град|село|варош|насеље|'
                       r'[A-Z]{2,3})\)$', re.IGNORECASE)


def _osm_names(name):
    """[the name to use, its other names] of an OpenStreetMap name: "Gùspini/Guspini" and "Arcidanu/San Nicolò
    d'Arcidano" are a town in Sardinian and Italian, offered for review as one name (XaKu6rRJEBw; user, 2026-11-19:
    "choose one and add the other one to locality_aka"). The one the mapping has, else the last: the country's own
    language comes last ("Donostia/San Sebastián", "Alacant/Alicante"). Without a bracket saying which (NAME_NOTE)."""
    name = NAME_NOTE.sub('', name) if name else name
    # (not inside brackets: "Area B (South Fraser Canyon/Sunshine Valley)" is one name)
    parts = [x for x in re.split(r'\s*/\s*', name or '') if x.strip()] if '(' not in (name or '') else []
    if len(parts) < 2:
        return [name]
    exact, known = _known_names(add_video._mtime_ns(add_video.FILE_PATH))
    first = next((x for x in parts if x in exact), None) or next((x for x in parts if _name_key(x) in known),
                                                                 parts[-1])
    return [first] + [x for x in parts if x != first]


@lru_cache(maxsize=4)
def _known_names(_mtime_ns):
    """(the mapping's locality names as written, the name keys of its localities and their other names)."""
    df = add_video.load_csv(add_video.FILE_PATH)
    akas = [a for cell in df['locality_aka'] for a in add_video._parse_flat_list_cell(cell)]
    return set(df['locality'].dropna()), {_name_key(x) for x in list(df['locality'].dropna()) + akas}


def _osm_type(raw):
    return raw.get('addresstype') or raw.get('type')


LOOKUP_FAILURES = [0]  # lookups that failed in this process: a video left without a locality then is tried again


def _remembered(fn):
    """Like lru_cache, but a lookup that failed (no connection, a refusing server) is not remembered as an
    answer: it returns None this time and is asked again next time."""
    cache = {}

    @wraps(fn)
    def wrapper(*args):
        if args not in cache:
            try:
                cache[args] = fn(*args)
            except (GeopyError, requests.RequestException, ValueError, KeyError, IndexError):
                LOOKUP_FAILURES[0] += 1
                return None
        return cache[args]
    return wrapper


@_remembered
def osm_aka(locality, country):
    """The other names OpenStreetMap writes for a town of that name in the country (see _osm_names), [] without."""
    code = _iso2(country)
    if not locality or not code:
        return []
    found = _nominatim('geocode', {'city': locality, 'country': code}, exactly_one=False, limit=10,
                       addressdetails=True, language='en', timeout=15) or []
    for r in found:
        names = _osm_names(r.raw.get('name') or '')
        if len(names) > 1 and _name_key(locality) in {_name_key(x) for x in names}:
            return [x for x in names if x != locality]
    return []


# a district of a city far from its middle is a place of its own: "Hengli Island Tip Nansha Guangzhou" is Nansha,
# 45 km from Guangzhou's point, not Guangzhou (ZZLCKTlvliE; user, 2026-10-23); of 548 reviewed titles with a word
# just before their city, the districts the reviewer kept as the city were all nearer (Queens 15 km, The Bronx 18 km)
DISTRICT_KM = 30
DISTRICT_TYPES = {'district', 'city_district', 'county', 'borough', 'suburb'}


def far_district(title, loc, df):
    """[district, state, country] when the word just before the locality's name in the title is an administrative
    district of it (OpenStreetMap) DISTRICT_KM or more from its mapping point, else None."""
    if not loc:
        return None
    m = re.search(rf"(?<![\w'])([A-Z][^\W\d_]{{3,}})[\s,]+{re.escape(loc[0])}(?!\w)", title or '')
    if not m or m.group(1).lower() in NOT_PLACE or ordinary(m.group(1)):
        return None
    row = add_video.get_existing_locality_row(df, *loc)[1]
    if row is None or not (at := _district(m.group(1), loc[0], loc[2])):
        return None
    return [m.group(1), loc[1], loc[2]] if _km(float(row['lat']), float(row['lon']), *at) >= DISTRICT_KM else None


TOWN_BEFORE_KM = (3, 50)  # see town_before
TOWN_BEFORE_MAX_POP = 50000  # see town_before


def town_before(title, loc, df):
    """[town, state, country] when the title writes a town or village just before the locality's name ("Ipsos Corfu":
    Ipsos, a village on Corfu 14 km from its town; keldHgLY_GQ, user, 2026-12-07: "Ipsos is the name of town"): a
    settlement OpenStreetMap knows by that very name, TOWN_BEFORE_KM from the locality's mapping point (nearer: a
    part of it; farther: a namesake), of a locality under TOWN_BEFORE_MAX_POP people, else None. A big city's
    suburbs and villages are approved under it: of 1,842 reviewed titles so written, without that limit 4 right (also
    Zaostrog, Makarska) and 32 wrong (Bronxville, New York; Hampstead, London; Debeljaci, Banja Luka; the smallest
    Council Bluffs, 63k); with it 3 right, none wrong."""
    if not loc:
        return None
    m = re.search(rf"(?<![\w'])((?:[A-Z][^\W\d_]+\s+)?[A-Z][^\W\d_]{{2,}})[\s,]+{re.escape(loc[0])}(?!\w)",
                  title or '')
    if not m or (row := add_video.get_existing_locality_row(df, *loc)[1]) is None or not (cc := _iso2(loc[2])) \
            or float(pd.to_numeric(row.get('population_locality'), errors='coerce') or 0) >= TOWN_BEFORE_MAX_POP:
        return None
    words = m.group(1).split()
    for phrase in [' '.join(words[i:]) for i in range(len(words))]:
        if phrase.lower() in NOT_PLACE or ordinary(phrase) or _name_key(phrase) == _name_key(loc[0]):
            continue
        at = (float(row['lat']), float(row['lon']))
        h = _osm_place(phrase, (cc,), at, TOWN_BEFORE_KM[1])
        if h and h[-1] in ('city', 'town', 'village') and _name_key(h[0]) == _name_key(phrase) \
                and TOWN_BEFORE_KM[0] <= _km(*at, h[4], h[5]) <= TOWN_BEFORE_KM[1]:
            return [h[0], loc[1], loc[2]]
    return None


@_remembered
def _district(name, city, country):
    """(lat, lon) of the administrative district of that name in the city, from OpenStreetMap, else None."""
    r = _nominatim('geocode', f'{name}, {city}, {country}', addressdetails=True, timeout=15)
    if r is None or r.raw.get('class') != 'boundary' or r.raw.get('addresstype') not in DISTRICT_TYPES:
        return None
    return r.latitude, r.longitude


LANDMARK_TYPES = {'stadium', 'arena', 'casino', 'university', 'college', 'museum', 'theatre', 'cathedral',
                  'conference_centre', 'events_venue', 'zoo', 'theme_park'}


ROAD_KIND = re.compile(r'\b(?:highway|hwy|parkway|pkwy|expressway|expy|freeway|fwy|turnpike|tpke)\b', re.I)

PLACE_AREAS = {'region', 'state', 'province', 'county', 'district', 'state_district', 'archipelago',
               'island'}  # see _osm_place


# what follows a town's name to tell it from its namesakes: "na Moru" (on the sea), "am Main", "-sur-Mer", "upon Tyne"
QUALIFIED = re.compile(r'(?:\s+(?:na|nad|pod|pri|am|an der|an den|im|bei|ob der|upon|on|on Sea|aan|aan de|aan den)\s+'
                       r'|-(?:sur|sous|lès|en|upon|on)-)\S.*$')


# OpenStreetMap names Vietnam's communes, wards and townships (xã, phường, thị trấn) "Vĩnh Thủy Commune": the place
# is Vĩnh Thủy (qG9Q7HKoKAE; user, 2026-12-01: "don't suggest names like that")
VN_UNIT = re.compile(r'(?<=\w) (?:Commune|Ward|Township)$')
# an administrative unit is no locality: OpenStreetMap writes Greece's "Municipal unit of Argalasti" and "Volos
# Municipality" as the city of the villages in them (Agria's address: city "Volos Municipality", town "Agria"), so a
# drive's points in Argalasti and Agria were offered as those units (1CWCiPAoLo8; user, 2026-12-02: "not a locality,
# and such variants should not be offered"); of the 12 reviewed offers so named (Kladovo Municipality, Pale
# Municipality (RS), Municipa Unit of Falanthos, District of Belconnen, ...) none was approved
ADMIN_UNIT = re.compile(r'(?i)^(?:the )?(?:(?:district |regional |urban )?municipal(?:ity|e)?|municipa|community'
                        r'|district|regional unit|commune)\b.*\bof\b|\bmunicipa(?:l)? unit\b'
                        r'|\b(?:urban )?municipality\b|\bcommunity$')


def _osm_town(a):
    """(town, kind) of an OpenStreetMap address: its city, town, village, municipality or hamlet, the first that is
    no administrative unit (ADMIN_UNIT); Cyprus' villages are "Empa Community" (_osm_reverse)."""
    for kind in ('city', 'town', 'village', 'municipality', 'hamlet'):
        town = _osm_names(a.get(kind))[0] if a.get(kind) else None
        if town and _country_code(a) == 'CY':
            town = re.sub(r'(?<=\w) (?:Community|Municipality)$', '', town)
        if town and not ADMIN_UNIT.search(town):
            return town, kind
    return None, None


# OpenStreetMap boundaries of nature, no town's (see _osm_place)
NATURE_BOUNDARIES = {'geomorphological-unit', 'mountain_area', 'protected_area', 'national_park', 'forest', 'natural',
                     'forest_compartment', 'water_protection_area', 'hazard'}


@_remembered
def _osm_place(phrase, country_codes, near=None, reach_km=None, home=None):
    """(town, region, country code, region code, lat, lon) of an OpenStreetMap feature called phrase in those
    countries (a beach, a road, a district or a town): town is the one it lies in, region its state or emirate.
    near=(lat, lon): the nearest of the matches within reach of there, as the place a channel from there means
    ("Longwood in the Bronx" for a New York channel, not Longwood in Boston; Cutler, CA not Cutler, IL).
    home=(lat, lon): the channel's home when looked up anywhere, for a province nearer it (below)."""
    box = {}
    if near:
        deg = (reach_km or ABROAD_KM) / 111
        # (within the globe's edges: a box past 180 degrees east finds nothing, so Toogoolawah, 95 km from a
        # Brisbane channel's home, was not found: 5ctGFTcAT4s; user, 2026-10-31)
        box = {'viewbox': [(max(near[0] - deg, -90), max(near[1] - deg, -180)),
                           (min(near[0] + deg, 90), min(near[1] + deg, 180))], 'bounded': True}
    codes = set(country_codes) | ({'US'} if US_TERRITORIES & set(country_codes) else set()) \
        | ({'CN'} if set(CN_SARS.values()) & set(country_codes) else set())
    found = _nominatim('geocode', phrase, exactly_one=False, limit=10, country_codes=sorted(codes),
                       addressdetails=True, language='en', timeout=15, **box) or []
    wanted = _name_key(phrase)

    def fits(r, aliases=False):
        # a feature of that name that is a place (a town, district, beach, park, mountain) or a main road:
        # shops, offices and side streets named alike are everywhere ("Colombo" jewellers, a "Grand Avenue")
        name = _name_key(_osm_name(r.raw))
        # ... or one of its other names exactly, accents and all, as the phrase writes it before a comma (below;
        # "Fes, Morocco" is Fez: zCDw5nE7qP0; user, 2026-11-05); "Huế" is no "Nguyễn Huệ"; a town only (a road or
        # a quarter so found made one end of Cotabato and Bangkok drives that name no other town)
        if aliases and _osm_type(r.raw) in ('city', 'town', 'village', 'municipality') \
                and unicodedata.normalize('NFC', phrase.split(',')[0].strip()).casefold() in {
                    unicodedata.normalize('NFC', v).casefold() for k, v in (r.raw.get('namedetails') or {}).items()
                    if k.startswith(('name', 'alt_name', 'official_name'))}:
            name = wanted
        cls = r.raw.get('class') or r.raw.get('category')  # Nominatim's jsonv2 says "category"
        main_road = cls == 'highway' and r.raw.get('type') in ('motorway', 'trunk', 'primary')
        # a main road by its name whatever kind of way a title calls it (user, 2026-10-14: OJm2GB-6-1E's "Henry
        # Hudson Highway, New York" is the Henry Hudson Parkway in New York, not York)
        # (LocationIQ gives a road no class: its address names the road, and the title called it a highway)
        is_road = main_road or not cls and r.raw.get('address', {}).get('road') == _osm_name(r.raw) \
            and bool(ROAD_KIND.search(phrase))
        road = is_road and (core := _name_key(ROAD_KIND.sub(' ', _osm_name(r.raw)))) \
            and core in _name_key(ROAD_KIND.sub(' ', phrase))
        return (_osm_type(r.raw) not in ('country', 'state') and name and (name in wanted or wanted in name or road)
                and (cls in ('place', 'boundary', 'tourism', 'natural', 'leisure', 'landuse') or main_road or road
                     # a landmark that names its city: T-Mobile Arena is a "building", a stadium (gkGtNPzzeJ8)
                     or r.raw.get('type') in LANDMARK_TYPES))
    regions = [r for r in found if _osm_type(r.raw) == 'state' and _name_key(_osm_name(r.raw)) == wanted]
    found = [r for r in found if fits(r)]
    # ... else by another of its names, as English names come back: "Den Haag" is The Hague (4R3DQXenPLo,
    # "DenHaag_Alkmaar"; user, 2026-11-04); asked only then, so earlier lookups stay as they were
    if not found:
        found = [r for r in _nominatim('geocode', phrase, exactly_one=False, limit=10, country_codes=sorted(codes),
                                       addressdetails=True, namedetails=True, language='en', timeout=15, **box) or []
                 if fits(r, aliases=True)]
    if not found:
        return None
    # the exact name first ("Plains" is Plains, PA, not White Plains, NY), in a town ("Lancaster" is the city,
    # not Lancaster County), then the nearest

    def in_town(r):
        return any(r.raw.get('address', {}).get(k) for k in ('city', 'town', 'village', 'municipality'))
    # (a town called the phrase and what tells it from its namesakes counts as the exact name: "Petrovac" of a
    # Budva channel is Petrovac na Moru, 12 km away, not an islet Petrovac in Croatia; URWGUZeEc_Q; user, 2026-11-01)

    def exact(r):
        name = _osm_name(r.raw)
        return _name_key(name) == wanted or (_osm_type(r.raw) in ('city', 'town', 'village')
                                             and _name_key(QUALIFIED.sub('', name)) == wanted)
    r = min(found, key=lambda r: (not exact(r), not in_town(r),
                                  _km(near[0], near[1], r.latitude, r.longitude) if near else 0))
    # a province nearer than the place found, in a country with no place of its name, is what the phrase names:
    # "South Holland" of a Rotterdam channel is the Dutch province, not the district in Lincolnshire
    # (Q1YPxIedkNk; user, 2026-11-01); "Utrecht" is still the city of the province of Utrecht
    # (also when looked up anywhere: "a town of exactly the name" found it in Lincolnshire after all)
    at = near or home
    if at and any(_km(*at, s.latitude, s.longitude) < _km(*at, r.latitude, r.longitude)
                  and not any(_country_code(f.raw.get('address', {})) == _country_code(s.raw.get('address', {}))
                              and _name_key(_osm_name(f.raw)) == wanted for f in found) for s in regions):
        return None
    a = r.raw.get('address', {})
    town, kind = _osm_town(a)

    # Croatian, Serbian, Bosnian and Slovenian towns and municipalities are "Grad", "Općina", "Opština", "Občina" in
    # OpenStreetMap: the name is the town's own when the phrase names it ("Općina Vladislavci" is Vladislavci), else
    # the municipality's, no locality ("Grad Našice" for its village Makloševac; slavonskimputevima; user, 2026-11-02)
    def own_unit(town):
        unit = re.match(r'(?:Grad|Općina|Opčina|Opština|Opštine|Občina|Mestna občina)\s+(?=\S)', town or '')
        if not unit:
            return town
        bare = town[unit.end():]
        # ... with what follows its name to tell it from its namesakes: "Grad Biograd na Moru" for "Biograd"
        named = {wanted, _name_key(phrase.split(',')[0])}
        return bare if {_name_key(bare), _name_key(QUALIFIED.sub('', bare))} & named else None
    town = own_unit(town)
    # a village the phrase names is itself, not the town OpenStreetMap files it under (Eo3Zx_sPua8: Cebza and
    # Macedonia, villages of Ciacova; user, 2026-10-22)
    # ... also with its state after a comma ("PORT CARLING, Ontario": Port Carling, not Muskoka Lakes Township;
    # YwLuJ8ElslE; user, 2026-10-30)
    if (r.raw.get('class') == 'place' and _osm_type(r.raw) == 'village' and a.get('village')
            and _name_key(a['village']) == _name_key(_osm_name(r.raw))
            and _name_key(a['village']) in (wanted, _name_key(phrase.split(',')[0]))):
        town, kind = a['village'], 'village'
    # ... and so is a town or city: "Clay Cross, Derbyshire" is Clay Cross, not the district of North East
    # Derbyshire OpenStreetMap gives as its city (R78R_Evurd4; user, 2026-10-24)
    # (a parish's boundary too: "Clay Cross CP", a civil parish of type town)
    # ... and Vietnam's former towns, "historic" boundaries since its districts were abolished in 2025: "Phu Tho" was
    # Gia Áo, a village in it (4DOcMqYMRXM; user, 2026-12-01)
    elif (r.raw.get('class') in ('place', 'boundary')
          and (_osm_type(r.raw) in ('town', 'city') or _country_code(a) == 'VN' and _osm_type(r.raw) == 'historic')
          and _name_key(re.sub(r' CP$', '', _osm_name(r.raw))) in (wanted, _name_key(phrase.split(',')[0]))
          # not a state's name: "Smithtown in Suffolk,New York" names the state, not the city (Lbq-Nq1f61E)
          and phrase.split(',')[0].strip().lower() not in add_video.US_STATE_CODES):
        town, kind = re.sub(r' CP$', '', _osm_name(r.raw)), _osm_type(r.raw)
    # ... but a boundary named as its state is the state (udVi6qOYvNI: "South Africa, Mpumalanga" is the
    # province; user, 2026-10-20: offer no regions or provinces), and an archipelago's or island's is no town
    # either ("Madeira Portugal": cEAPRf_sBNk; user, 2026-10-28: "Madeira is island in Portugal"; of 406 reviewed
    # title places only Maui and Margarita Island change, both changed by the reviewer)
    # ... nor a mountain range's or a park's: "Carpathian Mountains, Romania" was a locality Carpathian Mountains
    # (TSX4c9MV6gA; user, 2026-12-05: "generic name of mountains/region")
    if (not town and r.raw.get('class') == 'boundary' and _osm_name(r.raw) != a.get('state')
            and _osm_type(r.raw) not in PLACE_AREAS | {'country'} and r.raw.get('type') not in NATURE_BOUNDARIES):
        town = _osm_name(r.raw)  # a municipality's own boundary has no town in its address (Little Silver, NJ)
    town = own_unit(town)  # (its own boundary's name, set above)
    # a county or a municipality is no locality ("Suffolk" in "Coram in Suffolk"), and a place OpenStreetMap files
    # under no town, or under its municipality only, is the town itself (v7XHCQBdl4w: the suburb Motetema, its
    # "city" the Elias Motsoaledi Local Municipality; udVi6qOYvNI: Kwaggafontein; user, 2026-10-20)
    # ... nor a province or region ("Province of Småland": B2kJDCoBv6w; user, 2026-10-22; "Karachi Division")
    # ... nor Ontario's "District Municipality of Muskoka" (YwLuJ8ElslE)
    # ... but a municipality of the name the phrase writes is that town: OpenStreetMap's Cypriot cities are "Paphos
    # Municipality", "Limassol Municipality" (nysE6ldTxtc: "PAPHOS CITY"; user, 2026-11-07)
    if town and (bare := re.sub(r'\s+Municipality$', '', town)) != town \
            and _name_key(bare) in (wanted, _name_key(phrase.split(',')[0])):
        town = bare
    # ... and a district is its town of that name, the phrase's or one the mapping has: "Huyện Giồng Trôm" ("Giong
    # Trom District") was offered as a new locality "Giồng Trôm District" beside the mapping's Giồng Trôm
    # (tg7-NDR2hrQ, VinhBTr; user, 2026-11-30)
    if town and (bare := re.sub(r'\s+District$', '', town)) != town \
            and (_name_key(bare) in (wanted, _name_key(phrase.split(',')[0]))
                 or bare.lower() in _all_mapping_names()):
        town = bare
    if town and _country_code(a) == 'CY':  # ... and its villages "Kouklia Community" (as _osm_reverse)
        town = re.sub(r'(?<=\w) (?:Community|Municipality)$', '', town)
    if town and _country_code(a) == 'VN':  # ... and Vietnam's communes, wards and townships (VN_UNIT)
        town = VN_UNIT.sub('', town)
    if town and re.search(r'\b(?:County|Municipality|Municipal Unit|Province|Region|Prefecture|Oblast|Län|Division)$'
                          r'|^(?:Province|Region|County|Prefecture|(?:District |Regional )?Municipality'
                          r'|Municipal Unit) of\b', town):
        town = None
    # (a region is no town: "Allgäu" is a place of type region, Hha1wy7hGto; user, 2026-10-27)
    if not town and r.raw.get('class') == 'place' and _name_key(_osm_name(r.raw)) in (
            wanted, _name_key(phrase.split(',')[0])) and _osm_type(r.raw) not in PLACE_AREAS:
        town = _osm_name(r.raw)  # "Kwaggafontein, Mpumalanga" is Kwaggafontein
    if not town and _country_code(a) in US_TERRITORIES:  # Puerto Rico's municipios (Guayama) are its counties
        town = re.sub(r' Municipio$', '', a.get('county') or '') or None
    if town:  # OpenStreetMap calls some towns "City of Mount Vernon", "Town of Hempstead"
        town = re.sub(r'^(?:City|Town|Village|Borough|Township) of ', '', town)
    return (town, a.get('state'), _country_code(a), _region_code(a),
            r.latitude, r.longitude, float(r.raw.get('importance') or 0), kind)


def abroad_is_nearest(locality, df, home, country):
    """False when a place of that name lies nearer home in the channel's own country: Richmond Hill in a title
    of a Pennsylvania channel is the one in Queens, not Richmond Hill, Ontario."""
    _, row = add_video.get_existing_locality_row(df, *locality)
    if row is None:
        return True
    iso2 = common.get_iso2_country_code(common.correct_country(country))
    hit = _osm_place(locality[0], (iso2,), home[3:5]) if iso2 else None
    return hit is None or (_km(home[3], home[4], hit[4], hit[5])
                           > _km(home[3], home[4], float(row['lat']), float(row['lon'])))


CYRILLIC = dict(zip('абвгдезийклмнопрстуфхцчшщъьюяёжэыієїґђјљњћџ',
                    'a b v g d e z i y k l m n o p r s t u f h ts ch sh sht a y yu ya yo zh e y i ye yi g dj j lj '
                    'nj c dz'.split()))


def _latin(name):
    """A name in Cyrillic written in Latin letters, as the mapping writes Bulgarian and Russian towns: Търговище is
    Targovishte."""
    return ''.join(CYRILLIC.get(c.lower(), c) for c in str(name or ''))


def _same_name(a, b):
    """Whether two names are one written two ways, in another script or transliteration: "Гложене", OpenStreetMap's
    Glojene and the mapping's Glozhene (3JKDClTIWuc; user, 2026-10-25); Sheremetia and Sheremetya. Not a near name:
    Ludesch is not Bludesch, East Haven not West Haven."""
    def key(name):
        # ... "-iya" and "-ia", a "Ye" and an "E" at a word's start: the mapping's Yevpatoria, OpenStreetMap's
        # Yevpatoriya and a title's Evpatoria (zRup7FUijq8; user, 2026-11-22)
        k = re.sub(r'\bye', 'e', re.sub(r'iya\b', 'ia', _name_key(_latin(name))))
        for x, y in (('zh', 'j'), ('kh', 'h'), ('ts', 'c'), ('tz', 'c'), ('ya', 'ia'), ('yu', 'iu'), ('yo', 'io'),
                     ('y', 'i')):
            k = k.replace(x, y)
        return k
    return bool(key(a)) and key(a) == key(b)


def _name_key(name):
    """Name compared without accents, case, punctuation or a trailing "Emirate", "City", "Province"."""
    name = unicodedata.normalize('NFKD', str(name)).encode('ascii', 'ignore').decode().lower()
    name = ' '.join(re.sub(r'\W+', ' ', name).split())
    name = re.sub(r'^(?:city|town|village|borough|township) of ', '', name)  # OpenStreetMap's "City of Newburgh"
    name = re.sub(r'^the ', '', name)  # "The Bronx" is the Bronx
    # "St. Clair" (OpenStreetMap) is "Saint Clair" (GeoNames), "St. Gallen" is "Sankt Gallen" (ISO); Mt. and Ft. alike
    name = re.sub(r'\b(?:st|saint|sankt) ', 'saint ', re.sub(r'\bmt ', 'mount ', re.sub(r'\bft ', 'fort ', name)))
    return re.sub(r' (?:emirate|city|province|prefecture|governorate|municipality|county)$', '', name)


# a description's route: "Route: Fläsch - Maienfeld - Jenins - Malans - Maienfeld - Heidihof" (70ajJy6tPBs)
ROUTE_LINE = re.compile(r'(?im)^\W*(?:route|itinerary|strecke|fahrtroute|reiseroute|percorso|itinéraire|trajet|ruta|'
                        r'rota)\b\s*[:\-–]\s*(.+)$')
ROUTE_SEP = re.compile(r'\s+[-–—>→]+\s+|\s*[→>]\s*')


def route_start(loc, phrase, description, df, home=None):
    """Where drives are split at their town signs, the first town of the description's route, when the title gave
    only a region or a sight (phrase) for loc and the route does not pass it: "Heidiland" was Bad Ragaz, the route
    "Fläsch - Maienfeld - Jenins - Malans" (70ajJy6tPBs; user, 2026-11-14); else None. Not elsewhere: AroundSydney's
    routes start in suburbs the reviewer counts as Sydney, WorldTravelaholic's at airports (of 190 reviewed videos
    with a route, 48 start at the first locality approved)."""
    route = ROUTE_LINE.search(description or '')
    stops = [x.strip() for x in ROUTE_SEP.split(route.group(1)) if x.strip()] if route else []
    if loc[2] not in TOWN_SIGN_COUNTRIES or len(stops) < 2 or _name_key(loc[0]) in _name_key(phrase) \
            or any(_same_name(loc[0], x) for x in stops):
        return None
    hit = place_locality(stops[:1], df[df['country'] == loc[2]], home)
    return list(hit[0]) if hit else None


def place_locality(phrases, df, home=None):
    """([locality, state, country], phrase) for the first phrase OpenStreetMap finds in df's countries (and near
    home when known), None when it finds none; see place_localities."""
    return next(place_localities(phrases, df, home), None)


def _geonames_town(phrase, state):
    """A hit for a US town of exactly that name in the state, from GeoNames, else None: OpenStreetMap names some
    "Village of Johnson City" and finds hamlets called Johnson for "Johnson City, New York"."""
    name = phrase.split(',')[0].strip()
    data = add_video.get_locality_data(name, 'US', state) or {}
    g = next((g for g in data.get('geonames') or [] if _name_key(g.get('name', '')) == _name_key(name)), None)
    if not g:
        # a misspelt title ("Pougkeepsie"): the closest name, if it is spelt nearly the same
        data = add_video.get_locality_data(name, 'US', state, fuzzy=0.8) or {}
        g = next((g for g in data.get('geonames') or []
                  if difflib.SequenceMatcher(None, _name_key(g.get('name', '')), _name_key(name)).ratio() >= 0.85),
                 None)
    if not g:
        return None
    return (g['name'], g.get('adminName1'), 'US', f"US-{g.get('adminCode1')}", float(g['lat']), float(g['lng']), 0.5,
            'town' if int(g.get('population') or 0) >= SMALL_POP else 'village')


@_remembered
def _geonames_named(phrase, countries):
    """A hit for the most populous town of SMALL_POP+ people GeoNames knows by exactly that name, or by it among its
    other names, in the country (not the US) the phrase ends with ("Kulmim Morocco", "Kulmim, Morocco"), else
    None."""
    m = next((m for code, country in countries if code != 'US'
              and (m := re.fullmatch(rf'(.+?)[\s,]+{re.escape(country)}', phrase, re.I))), None)
    if not m:
        return None
    name, code = m.group(1).strip(), next(code for code, c in countries if _name_key(c) == _name_key(
        phrase[m.end(1):].strip(' ,')))
    r = requests.get('http://api.geonames.org/searchJSON', timeout=20, params={
        'q': name, 'country': code, 'maxRows': 10, 'featureClass': 'P', 'style': 'FULL',
        'username': common.get_secrets('geonames_username')}).json()
    towns = [g for g in r.get('geonames') or [] if int(g.get('population') or 0) >= SMALL_POP and _name_key(name)
             in {_name_key(g['name'])} | {_name_key(a['name']) for a in g.get('alternateNames') or []}]
    if not towns:
        return None
    g = max(towns, key=lambda g: int(g['population']))
    return g['name'], g.get('adminName1'), code, None, float(g['lat']), float(g['lng']), 0.5, 'town'


@_remembered
def _osm_settlements(name, code):
    """Hits (as _osm_place's) for each town or village OpenStreetMap calls exactly name in the country (ISO code),
    asked for a settlement: a plain search may find only a province of the name."""
    if not name or not code:
        return []
    found = _nominatim('geocode', {'city': name, 'country': code}, exactly_one=False, limit=10,
                       addressdetails=True, language='en', timeout=15) or []
    return [(_osm_name(r.raw), r.raw.get('address', {}).get('state'), _country_code(r.raw.get('address', {})),
             _region_code(r.raw.get('address', {})), r.latitude, r.longitude, float(r.raw.get('importance') or 0),
             _osm_type(r.raw)) for r in found if r.raw.get('class') == 'place'
            and _osm_type(r.raw) in ('city', 'town', 'village') and _name_key(_osm_name(r.raw)) == _name_key(name)]


@_remembered
def _known_province(name, code):
    """Whether a province of the country (ISO code) known by its name alone is called name."""
    found = _nominatim('geocode', {'state': name, 'country': code}, exactly_one=False, limit=5, addressdetails=True,
                       language='en', timeout=15) or []
    return any(_osm_type(r.raw) == 'state' and _name_key(_osm_name(r.raw)) == _name_key(name)
               and float(r.raw.get('importance') or 0) >= MAJOR_PLACE for r in found)


def _named_settlements(name, code):
    """_osm_settlements of the name, else of its "ai" spelling; none for a province known by its name alone:
    "Guizhou, China" is the province, not the town of Guizhou in Hubei (0IJLf30kzXM), while "Xaysomboun, Laos" is
    the village of Xaisomboun, its province being little known (1cdmZPVMCkE; user, 2026-11-01)."""
    if not name or not code or _known_province(name, code):
        return []
    return _osm_settlements(name, code) or _osm_settlements(ay_as_ai(name), code)


def ay_as_ai(phrase):
    """The phrase with "ay" before a consonant written "ai", as other transliterations of Lao or Thai names do
    (Xaysomboun, Xaisomboun); word ends kept ("Bay", "Hay")."""
    return re.sub(r'(?<=\w)ay(?=[b-df-hj-np-tv-xz])', lambda m: 'AI' if m.group().isupper() else 'ai', phrase,
                  flags=re.IGNORECASE) if phrase else phrase


OWN_NAME_PLACE = 0.4  # ... and of a town found by its name alone at the other end of such a drive
MINOR_PLACE = 0.1  # see place_localities
OWN_TOWN_KM = 15  # see place_localities
MAJOR_PLACE = 0.65  # OpenStreetMap importance of a city known by its name alone: Atlanta 0.75, Brooklyn 0.74


CITY_AFTER = re.compile(r'(?i)\s+city(?=\s*(?:,|$))')  # "Marivan City": the word after a town's name


# what a country's name says besides its name: "Cayman Islands", "Dominican Republic", "Congo (Democratic Republic)"
COUNTRY_KIND = re.compile(r'\b(?:Islands?|Republic)\b|\(.*?\)', re.IGNORECASE)


def _leading_town(phrase, codes, home=None):
    """The town or city OpenStreetMap finds for the first words of a phrase (the longest first; after a country's name
    that opens it, the rest too), when it is called (nearly) so, else None: see place_localities."""
    words = phrase.split(',')[0].split()
    # a country's name opening it is a label: "Haiti Les Cayes Periphery" (uLHQ0j6tbTg)
    label = next((k for k in (3, 2, 1) if k < len(words) and _name_key(' '.join(words[:k])) in _country_keys()), 0)
    words = words[label:]
    for n in range(len(words) - (0 if label else 1), 0, -1):
        q = ' '.join(words[:n])
        # (not the end of a longer mapping name: "New York City" comes as "York City", no York, PA, as below)
        if len(q) < 4 or n == 1 and ordinary(q) or any(m.endswith(' ' + q.lower()) for m in _all_mapping_names()):
            continue
        h = _osm_place(q, codes, (home[3], home[4]) if home else None)
        # (a village too after a country's name: "Belize Hopkins Centre ville", OBweSPgMOAw; OpenStreetMap's "Hopkins
        # Village" is the title's Hopkins)
        if not h or h[-1] not in ('city', 'town', *(('village',) if label else ())) or not h[0]:
            continue
        for name in (h[0], re.sub(r'\s+(?:Village|Town|City)$', '', h[0], flags=re.IGNORECASE)):
            if difflib.SequenceMatcher(None, _name_key(name), _name_key(q)).ratio() >= 0.8:
                return (name, *h[1:])
    return None


def misspelt_told(phrases, df, countries):
    """[(locality, phrase)] of the mapping locality of the countries a title names (told_countries) that a phrase's
    words (one to three in a row) misspell, when exactly one: same first letter, spelled at least MISSPELT_RATIO alike
    ("Equateur Guyaquil Trajet Aéroport" is Guayaquil, zZdk4jk_M1I; "Argentine Périphérie de Buenos Air" is Buenos
    Aires, Dh4BP4Wn9qQ). As misspelt_places, for the countries named instead of a US state; asked only when nothing
    else was found."""
    rows = df[df['country'].isin(countries)]
    # by its other names too: "Tucuman" is the mapping's San Miguel de Tucuman, also known as Tucumán (f8zkLt5o1nM)
    names = {_name_key(a): r.locality for r in rows.itertuples() if isinstance(r.locality, str)
             for a in [r.locality] + ([x.strip() for x in r.locality_aka[1:-1].split(',') if x.strip()]
                                      if isinstance(r.locality_aka, str) else [])}
    out = []
    for ph in phrases:
        words = ph.split(',')[0].split()
        grams = {' '.join(words[i:i + n]) for n in (1, 2, 3) for i in range(len(words) - n + 1)}
        close = {names[m] for g in grams if len(g) >= 5 and not ordinary(g) and _name_key(g) not in _country_keys()
                 for m in difflib.get_close_matches(_name_key(g), list(names), n=2, cutoff=MISSPELT_RATIO)
                 if m[:1] == _name_key(g)[:1]}
        if len(close) == 1:
            r = rows[rows['locality'] == close.pop()].iloc[0]
            out.append(([r['locality'], None if pd.isna(r['state']) else r['state'], r['country']], ph))
    return out


def place_localities(phrases, df, home=None, seat=False, lead=False):
    """([locality, state, country], phrase) for each phrase OpenStreetMap finds in df's countries (and near
    home when known): the mapping locality of the town it lies in ("Al Khan Beach" is in Sharjah), else of its
    region when that is a locality ("Jebel Jais" in the Ras Al Khaimah emirate), else that town as a new
    locality. seat: the text calls a place a town (SEAT_WORD), so a Vietnamese province's name may be its town."""
    countries = {common.get_iso2_country_code(common.correct_country(c)): c for c in df['country'].dropna().unique()}
    countries.pop(None, None)
    codes = tuple(sorted(countries))
    states = {_name_key(sub.name): sub.name for code in codes
              for sub in _subdivisions(code) or []
              if not (code == 'US' and sub.code[3:] in US_TERRITORIES)  # Puerto Rico is a country here
              and not town_subdivision(sub)}
    # a state of the countries searched is the state ("Atlanta, Georgia"), else "GEORGIA" in a title is the country
    country_names = {_name_key(c) for c in COUNTRIES} - set(states)
    # a state and its country after a name only say where it is: "PORT CARLING Ontario Canada" is Port Carling in
    # Ontario, and "Ontario Canada" no place of its own (as the best-known name it made Waterloo be looked for near
    # it: nuq-dJSAitI, "WATERLOO Downtown Driving Tour 4K Ontario Canada"; YwLuJ8ElslE; user, 2026-10-30)
    phrases = [x for p in phrases for x in _state_country_split(p, states, df)]
    named = {states[_name_key(p)] for p in phrases if _name_key(p) in states}
    if named:  # looked up in the countries of the states named only: LocationIQ finds "Henry Hudson Highway, New
        # York" (the parkway, OJm2GB-6-1E) in the US, and nothing when asked in every country of the mapping
        codes = tuple(sorted({code for code in codes for sub in _subdivisions(code) or []
                              if sub.name in named})) or codes

    def usable(hit):
        # the reach of home is for places abroad: Elkhart, Indiana is far from New York but in the same country
        # a US state is no town ("Driving In Florida USA" is no "Florida, FL", izutQEcon0w); New York City is
        return (hit and hit[2] in countries and (not only or hit[2] in only)
                and not (hit[2] == 'US' and hit[0] and hit[0] == hit[1] and hit[0] != 'New York')
                and not (home and countries[hit[2]] != home[2] and _km(home[3], home[4], hit[4], hit[5]) > ABROAD_KM)
                # (a hit whose address has no region cannot be in another: Ireland's towns have none, and "BRAY,
                # Co. WICKLOW" was no Bray, but Wicklow from the description: gPvhOAYdRl8; user, 2026-10-26)
                and (len(named) != 1 or hit[1] in named or hit[1] is None)
                # ... nor the country itself, whatever its type says (C74SOaNgu0k: "Zealand, New Zealand" gave the
                # locality New Zealand; user, 2026-10-17), unless a city-state of the mapping (Singapore, Monaco)
                and not (_name_key(hit[0] or '') == _name_key(countries[hit[2]])
                         and not ((df['locality'] == hit[0]) & (df['country'] == countries[hit[2]])).any()))
    # "from Longwood to West Farms in the Bronx, New York": the best-known place a text names (the Bronx) is the
    # anchor, and each other name is the place of that name nearest it, not the one nearest the channel's home
    if home and {_name_key(p) for p in phrases} & (country_names - {_name_key(home[2])}):
        home = None  # the text names another country ("…en Adjuntas, Puerto Rico"): it is there, however far
    # and only there: "San Lorenzo, Puerto Rico" is not San Lorenzo, California
    only = {code for code, name in countries.items() if _name_key(name) in {_name_key(p) for p in phrases}}
    # a country outside the ones searched: the place is there, not a namesake here ("Java, Indonesia" in the
    # description is no Java in Hong Kong, 9zrNsh4xh9A)
    if not only and {_name_key(p) for p in phrases} & (country_names - {_name_key(c) for c in countries.values()}):
        return []
    if only and not named:
        country = countries[next(iter(only))]
        phrases = [p if _name_key(p) in country_names else f'{p}, {country}' for p in phrases]
    # a country's name with a state is a town ("Lebanon, Pennsylvania"), else the country ("GEORGIA" in a travel title)
    # ... but not with a state of that country ("Ontario Canada")
    phrases = [p for p in phrases if _name_key(p) not in country_names
               or named and common.get_iso2_country_code(common.correct_country(p)) not in codes]
    # ... nor a country's name without its "Islands" or "Republic", in the countries searched: "Cayman" is the Cayman
    # Islands, not North Cayman Palms in Bodden Town (5aQFBLwDwNQ: "the soothing pace of Cayman life"; user,
    # 2026-12-05: "whole country linked to specific place"); a US channel's "Marshall" is still Marshall, Texas
    short = {k for c in countries.values()
             if (k := _name_key(COUNTRY_KIND.sub(' ', c))) != _name_key(c) and len(k) >= 4}
    phrases = [p for p in phrases if _name_key(p) not in short or named]  # ("Norfolk, Virginia" is Norfolk)
    # a state only qualifies the town named with it ("Palmerton, Pennsylvania"): as a place of its own it would
    # be the anchor, or match some "Pennsylvania" road in another town; the town is looked up in it
    regions = [p for p in phrases if _name_key(p) in states]
    phrases = [p for p in phrases if _name_key(p) not in states]  # a state alone is no locality
    written = {}
    if len(named) == 1 and any(_name_key(p) not in states for p in phrases):
        written = {f'{p}, {next(iter(named))}': p for p in phrases}
        phrases = list(written)
    # looked for nearest home, and with a state named anywhere in the country, not only within reach of home
    hits = [(p, _osm_place(p, codes, (home[3], home[4]) if home else None, 5000 if named else None)) for p in phrases]
    # ... and without "City" after the name when the name with it is nothing: "Iran,Kurdistan, Marivan City" was
    # Sanandaj from its description (F6f8ahI8AEw; user, 2026-11-29); "Kansas City" is found as written. Not the end
    # of a longer locality's name: "New York City" comes as "York City" (an ordinary "New" left out), not York, PA.
    # Of 35 reviewed titles this then changes, 31 were approved in the town it gives; the others name it too (the
    # drive's other end, Shinjuku for Tokyo)
    names = _all_mapping_names()
    hits = [(p, h or ((q := CITY_AFTER.sub('', p)) != p or None)
             and not any(n.endswith(' ' + q.split(',')[0].strip().lower()) for n in names)
             and _osm_place(q, codes, (home[3], home[4]) if home else None, 5000 if named else None) or None)
            for p, h in hits]
    # ... and its first words when the whole is nothing, if they are a town or city of (nearly) that name: "Thimphou
    # Buddha point" is Thimphu's Buddha Point (dWnMxLVsGBc), "Haiti Les Cayes Periphery" the edge of Les Cayes
    # (uLHQ0j6tbTg), "Belize Hopkins Centre" the village of Hopkins (OBweSPgMOAw; horsfrontieres' titles; user,
    # 2026-12-05: "city in title"); not a word of every day ("Grand"). lead: only for a title that opens with its
    # country (told_countries), as those do: elsewhere "Baltimore/Washington International Airport" was Washington
    hits = [(p, h or lead and _leading_town(p, codes, home)) for p, h in hits]
    # ... and as written when the name with its state is nothing to OpenStreetMap: "Elmhurst Queens, New York" is
    # not found, "Elmhurst Queens" is New York City (usable keeps such a hit to the state named; NrJkGqKNQfU, user,
    # 2026-10-28: "York" of "New York" had made two states named, so the names were looked up as written)
    # (in the US only: elsewhere a name of a province's, "Pascual Subd" of Cotabato, found as written was a namesake)
    if next(iter(named), '').lower() in add_video.US_STATE_CODES:
        hits = [(p, h or (_osm_place(written[p], codes, (home[3], home[4]) if home else None, 5000)
                          if p in written else None)) for p, h in hits]
    if home:  # a major city of the name beats a namesake near home (J7LDm95K-hM: Atlanta, GA for a Los Angeles
        # channel, not Atlanta, NV); Springfield (0.61) and Waterloo (0.56) are too many places to say
        hits = [(p, big if (big := _osm_place(p, codes, None, None, home[3:5])) and big[6] >= MAJOR_PLACE
                 and (not h or h[6] < big[6] - 0.2) else h) for p, h in hits]
        # ... and with nothing of the text near home, a town or city of exactly the name anywhere in the countries:
        # "Driving Through Lahaina in 2026" from a Los Angeles channel is Lahaina, HI (jZS06VYyHug was Anaheim, from
        # the description's "Maui"; user, 2026-10-24). A minor place near home named so (under MINOR_PLACE, not a
        # town of the name) counts as nothing: "Lancaster by Car - ... towards Morecambe" of g4shf, a channel
        # filming all over Europe whose home the worker took to be Turin, was a "Lancaster" in Turin (dBjf_7dERHY;
        # user, 2026-11-27)
        minor = {p for p, h in hits if h and h[6] < MINOR_PLACE
                 and _name_key(h[0] or '') != _name_key(p.split(',')[0])}
        if not any(h for p, h in hits if p not in minor):
            hits = [(p, big if (big := _osm_place(p, codes, None, None, home[3:5])) and big[0]
                     and big[-1] in ('town', 'city')
                     and _name_key(big[0]) == _name_key(p.split(',')[0]) else h) for p, h in hits]
        # ... and a town or city of exactly the name right by a place named otherwise that was found for it near
        # home: there "Čelinac" was the village of Miloševo, in Čelinac's municipality, which then counted for Banja
        # Luka; the town of Čelinac lies 4 km from it (XdhJJfPa9A0; user, 2026-12-06: "Čelinac is a separate town")
        hits = [(p, big if h and h[0] and _name_key(h[0]) != _name_key(p.split(',')[0])
                 and (big := _osm_place(p, codes, None, None, home[3:5])) and big[0] and big[-1] in ('town', 'city')
                 and _name_key(big[0]) == _name_key(p.split(',')[0]) and _km(h[4], h[5], big[4], big[5]) <= OWN_TOWN_KM
                 else h) for p, h in hits]
    if len(named) == 1 and 'US' in codes:
        # GeoNames only where OpenStreetMap found the name somewhere else (Johnson City: a hamlet 100 km away);
        # a borough's two centres can lie 5-10 km apart (the Bronx, Brooklyn: both in New York City)
        hits = [(p, g if (g := _geonames_town(p, next(iter(named)))) and not (h and _km(h[4], h[5], g[4], g[5]) <= 15)
                 else h) for p, h in hits]
    # outside the US, a phrase OpenStreetMap finds no town for may be a town GeoNames knows by that name among its
    # others: "Kulmim Morocco" is OpenStreetMap's Guelmim-Oued Noun region, GeoNames' Guelmim (FZ_79hemAMk; user,
    # 2026-10-23)
    hits = [(p, h if h and h[0] else _geonames_named(p, tuple(sorted(countries.items()))) or h) for p, h in hits]
    # ... and a settlement of exactly the name, as written or with "ai" for "ay" as other transliterations write it,
    # in the country the text names, nearest home: a name search finds only a province of the name
    # ("Xaysomboun, Laos" is the village Xaisomboun in Luang Namtha, which OpenStreetMap finds only asked for a
    # settlement: 1cdmZPVMCkE; user, 2026-11-01)
    land = next(iter(only), None)
    hits = [(p, h if h and h[0] or not land else min(
        _named_settlements(p.split(',')[0].strip(), land) or [h],
        key=lambda x: _km(home[3], home[4], x[4], x[5]) if home and x else 0)) for p, h in hits]
    # a name nothing finds may be a mapping town written another way ("Evpatoria" for Yevpatoria): that town, when
    # the text names no other ("Дорога на Евпаторию, Саки" stays Saki: XJif0QNAF_Q)
    spelt = [(p, loc) for p, h in hits if not h and (loc := _spelt_otherwise(p, df, countries, home, only))]
    found = False
    towns = [p for p, h in hits if h and h[0]]  # (for the regions below)
    hits = [(p, h) for p, h in hits if usable(h)]
    if len(hits) > 1:
        # a name OpenStreetMap does not know near the anchor (a small neighbourhood) says nothing: a far
        # namesake (Longwood, PA for Longwood in the Bronx) would only look like a second town
        # ... but around a region (no town: a county, a province) a town of the name within REGION_KM of its middle
        # stays (Lt-Qdy5U78E: "Östra Frölunda, Västergötland" lies 85 km from the province's; user, 2026-10-22);
        # "York" in "Port Jefferson in Suffolk, New York" is York upstate, 430 km from Suffolk's
        def around(anchor):
            return [(p, h if p == anchor[0] else _osm_place(p, codes, anchor[1][4:6], 50) or (
                h if h and not anchor[1][0] and _km(anchor[1][4], anchor[1][5], h[4], h[5]) <= REGION_KM else None))
                    for p, h in hits]
        # the best known, unless none of the other names lies around it and some lie around another: the places of
        # one title lie together ("Lancaster ... towards Morecambe" is Lancaster, England beside Morecambe, not the
        # better known Lancaster, PA; dBjf_7dERHY, user, 2026-11-27); not the anchor most names lie around
        # whatever: "Blue Mountains | Olympic Park | Sydney" was Muswellbrook so (an "Olympic Park" is everywhere)
        # ... towns of those very names, a town of its name the anchor: a hit named otherwise (Muswellbrook for
        # "Olympic Park") is some place in that town
        ways = [around(a) for a in sorted(hits, key=lambda ph: -ph[1][6])]
        towns = [sum(bool(h and h[0] and _name_key(h[0]) == _name_key(p.split(',')[0])) for p, h in w) for w in ways]
        alone = sum(bool(h) for _, h in ways[0]) == 1
        hits = ways[towns.index(max(towns))] if alone and max(towns) > 1 else ways[0]
    for phrase, hit in hits:
        # the town the phrase itself names keeps its name ("Hazlet"); a sight in a town counts as usual
        # ... also with its state written after it without a comma ("Philadelphia Tennessee" is Philadelphia, not
        # the Loudon it would count for as a small town: bL6hYeFo5ks)
        bare = re.sub(rf'\s+(?:{"|".join(re.escape(n) for n in add_video.US_STATE_CODES)})$', '',
                      phrase.split(',')[0], flags=re.I)
        itself = hit and hit[0] and _name_key(bare) == _name_key(re.sub(r' Township$', '', hit[0]))
        if home and hit and _km(home[3], home[4], hit[4], hit[5]) > TYPO_FAR_KM and (
                typo := _near_home_typo(bare, df, home)):
            yield typo, phrase
            continue
        # a phrase of ordinary words only, with no state or country after it ("THE WORLD", "Big City", "Experience",
        # "Scenes", "The Rain"), names no place unless the place found is called so, or lies near home: of 1,491
        # reviewed videos located from a phrase, 25 had such a phrase 100+ km from home (or no home), 22 of them wrong
        # (user, 2026-11-13: "Irina", "Raya", "Costco" and the like in town guesses)
        if hit and not itself and ',' not in phrase and plain_words(bare) and (
                not home or _km(home[3], home[4], hit[4], hit[5]) > PLAIN_FAR_KM):
            continue
        if usable(hit) and (loc := _hit_locality(hit, df, countries, named=bool(itself))):
            found = True
            yield loc, phrase
    for phrase, loc in spelt if not found else ():
        yield loc, phrase
    # ... and with nothing else found, a region of the name of its seat is that town, a city or town of exactly the
    # name: "FIER ALBANIA, SHETITJE ..." (ykSui8EUJ8Q; user, 2026-11-27) named only the county of Fier, Elbasan and
    # Tirana were found as mapping towns; "Bran, Brasov" keeps Brasov as Bran's county; only one region, and no phrase
    # that found a town giving no locality: "Driving by Kingston,New York" (CharruaNYC 4qZ4ysfD8Zg; Kingston is also
    # a parish of Jamaica) is no New York City; and only in a country the text names: "ARTA news" is no Arta, Greece
    # ... or in Vietnam for a channel at home there when the text calls it a town (seat): its provinces are named after
    # their towns ("Driving around Phu Tho town (... TX Phú Thọ)" named the province and no town: 4DOcMqYMRXM; user,
    # 2026-12-01), the same name written with and without accents one region; a former town ("historic" since 2025,
    # as _osm_place) counts. Not a province named after a drive's places: "Từ Cầu Mỏ Cày 3 Đến Tân Thành Bình, Vĩnh
    # Long" is in the province of Vĩnh Long, which has taken in Bến Tre and Trà Vinh since 2025 (uGGGSXW--bE)
    seat_land = only or {code for code, c in countries.items() if seat and code == 'VN' and home and c == home[2]}
    for phrase in regions if len({_name_key(r) for r in regions}) == 1 and seat_land and not found and not spelt \
            and not towns else ():
        hit = _osm_place(phrase, codes, (home[3], home[4]) if home else None)
        if (hit and hit[0] and _name_key(hit[0]) == _name_key(phrase) and hit[7] in ('city', 'town', 'historic')
                # (in the province named, which usable takes for another region: "Phú Thọ Province" is not "Phú Thọ")
                and (usable(hit) or hit[2] == 'VN' and _name_key(hit[1] or '').startswith(_name_key(phrase)))
                and hit[2] in seat_land
                and (loc := _hit_locality(hit, df, countries, named=True))):
            yield loc, phrase
            break


REGION_KM = 150  # see place_localities
PLAIN_FAR_KM = 100  # see place_localities


def _spelt_otherwise(phrase, df, countries, home=None, only=()):
    """[locality, state, country] of the mapping locality in the countries (place_localities' {code: country}; only
    those of the codes only when given) that a phrase OpenStreetMap finds nothing for names in another
    transliteration (_same_name): in the country the text names, else in the channel's home country, nearest home;
    None for none, for no country to look in, or for several with no home to choose by. "Evpatoria" of a Crimean
    title is the mapping's Yevpatoria, which OpenStreetMap knows by neither that name nor its other names
    (zRup7FUijq8; user, 2026-11-22). Not abroad: "Brooklyn" of a New York title is no Brooklin, Ontario."""
    name = phrase.split(',')[0].strip()
    where = {countries[c] for c in only} if only else {home[2]} if home else set()
    if not name or not where or plain_words(name):
        return None
    rows = [r for r in df[df['country'].isin(where)].itertuples() if pd.notna(r.lat) and any(
        _same_name(n, name) for n in [r.locality] + add_video._parse_flat_list_cell(r.locality_aka))]
    if home:
        rows.sort(key=lambda r: _km(home[3], home[4], float(r.lat), float(r.lon)))
    elif len(rows) > 1:
        return None
    return [rows[0].locality, rows[0].state if isinstance(rows[0].state, str) else None, rows[0].country] \
        if rows else None


def plain_words(phrase):
    """Whether a phrase is ordinary words only ("The Rain", "Big City"), articles and numbers aside."""
    words = re.findall(r"[^\W\d_]+", phrase or '')
    return bool(words) and all(ordinary(w) or w.lower() in ('the', 'of', 'a', 'an') for w in words)


def _subdivisions(code):
    """pycountry's subdivisions of a country (ISO code), [] for none or no code: pycountry raises LookupError for
    None, which a phrase naming a country with no code made (j_drives GuGwwIEi6Do, 2026-11-13)."""
    try:
        return pycountry.subdivisions.get(country_code=code) or []
    except LookupError:
        return []


def _state_country_split(phrase, states, df):
    """[name, state, country] of a phrase ending in a state and its country ("PORT CARLING Ontario Canada"), or
    [state, country] for those two alone, else [phrase]; states: place_localities' states by _name_key. Not a state
    that is a city of df too: "Berlin Germany", "Dublin Ireland", "Lagos Nigeria" name the city (of 224 titles
    with such a tail, 7 reviewed ones lost their city)."""
    words = phrase.split()
    for i in range(len(words) - 1):
        for j in range(i + 1, len(words)):
            state, country = ' '.join(words[i:j]), ' '.join(words[j:])
            if _name_key(state) not in states or _name_key(country) not in _country_keys():
                continue
            code = common.get_iso2_country_code(common.correct_country(country))
            if not any(sub.name == states[_name_key(state)] for sub in _subdivisions(code)
                       or []):
                continue
            there = [c for c in df['country'].dropna().unique()
                     if common.get_iso2_country_code(common.correct_country(c)) == code]
            if not _title_locality(state, df[df['country'].isin(there)]):  # a city's other names too (Marrakech)
                return [x for x in (' '.join(words[:i]), state, country) if x]
    return [phrase]


TYPO_FAR_KM, TYPO_NEAR_KM = 100, 30  # see _near_home_typo


def _near_home_typo(name, df, home):
    """[locality, state, country] of the mapping locality within TYPO_NEAR_KM of the channel's home that name is
    misspelt from (0.9 alike), else None: "Althausen" in a title of a channel at home in Altshausen was the
    Althausen near Bad Mergentheim, 174 km away (7H8ON5og2lU; user, 2026-10-28). place_localities asks only when the
    place found lies over TYPO_FAR_KM from home: of the reviewed proposals that changes only this one."""
    key, best = _name_key(name), None
    for r in df[df['country'] == home[2]].itertuples():
        k = _name_key(r.locality)
        if k == key or _km(home[3], home[4], float(r.lat), float(r.lon)) > TYPO_NEAR_KM:
            continue
        ratio = difflib.SequenceMatcher(None, key, k).ratio()
        if ratio >= 0.9 and (best is None or ratio > best[0]):
            best = (ratio, [r.locality, r.state if isinstance(r.state, str) else None, r.country])
    return best and best[1]


NEARBY_PLACES = '_output/proposals/nearby_places.json'  # GeoNames answers kept between runs


def _nearby_places(lat, lon):
    """[(name, population, lat, lon)] of the GeoNames places of 1,000+ inhabitants within MAJOR_TOWN_KM of a point
    (and some more); asked per ~5 km square, so a drive costs few of GeoNames' hourly credits, and kept. None when
    GeoNames does not answer."""
    clat, clon = round(lat * 20) / 20, round(lon * 20) / 20
    key = f'c5:{clat:.2f},{clon:.2f}'

    # GeoNames' "Geroskipou Municipality", "Rødovre Municipality" are the towns (MSSn2YAVDEk; user, 2026-11-07)
    def own(places):
        return [[re.sub(r'(?<=\w) Municipality$', '', p[0]), *p[1:]] for p in places]
    with contextlib.suppress(OSError, ValueError), open(NEARBY_PLACES) as f:
        known = json.load(f)
        if key in known:
            return own(known[key])
    try:
        r = requests.get('http://api.geonames.org/findNearbyPlaceNameJSON', timeout=30, params={
            'lat': clat, 'lng': clon, 'radius': MAJOR_TOWN_KM + 4, 'cities': 'cities1000',
            'maxRows': 500, 'username': common.get_secrets('geonames_username')}).json()
    except (requests.RequestException, ValueError):
        return None
    if not isinstance(r.get('geonames'), list):  # an error message (credits used up for the hour)
        return None
    places = [(g['name'], int(g.get('population') or 0), float(g['lat']), float(g['lng'])) for g in r['geonames']]
    with plan_lock(NEARBY_PLACES):
        try:
            with open(NEARBY_PLACES) as f:
                known = json.load(f)
        except (OSError, ValueError):
            known = {}
        known[key] = places
        with open(NEARBY_PLACES + '.tmp', 'w') as f:
            json.dump(known, f)
        os.replace(NEARBY_PLACES + '.tmp', NEARBY_PLACES)
    return own(places)


def _urban(lat, lon):
    """Whether a point is in or next to a town: within 1 km + 0.6 km x sqrt(population in thousands) of a GeoNames
    place of 1,000+ inhabitants (1.6 km for a village, 4 km for Hazleton, 5 km for Wilkes-Barre). True when
    GeoNames does not answer, so nothing is left out for lack of data."""
    places = _nearby_places(lat, lon)
    return places is None or any(_km(lat, lon, la, lo) <= _town_km(pop) for _, pop, la, lo in places)


def _town_at(lat, lon):
    """The name of the most populous GeoNames place a point is in (as _urban: within _town_km of its centre), else
    None."""
    inside = [p for p in _nearby_places(lat, lon) or [] if _km(lat, lon, p[2], p[3]) <= _town_km(p[1])]
    return max(inside, key=lambda p: p[1])[0] if inside else None


def _town_km(population):
    """How far a town reaches from its centre."""
    # ponytail: town size as a disc around its centre; a land-use or population-density map would follow real edges
    return 1 + 0.6 * (population / 1000) ** 0.5


def _major_town(lat, lon, town, kind=None):
    """The bigger place a drive through a small one counts for, else None (the town stays). Small: a township, a
    place of fewer than SMALL_POP inhabitants, or (not in GeoNames) an OpenStreetMap village or hamlet. Its drive
    counts for the nearest place of SMALL_POP or more within MAJOR_TOWN_KM: Jenkins Township is Wyoming, PA,
    Hughestown is Pittston."""
    places = _nearby_places(lat, lon)
    if not places:
        return None
    township = bool(re.search(r'\bTownship$', town))
    # a township is not the town it is named after: Pittston Township counts for Pittston
    own = [p for p in places if not township and _name_key(p[0]) == _name_key(town)]
    own = min(own, key=lambda p: _km(lat, lon, p[2], p[3])) if own else None
    small = township or (own[1] < SMALL_POP if own else kind in ('village', 'municipality', 'hamlet'))
    bigger = [p for p in places if p[1] >= SMALL_POP and p is not own
              and _km(lat, lon, p[2], p[3]) <= MAJOR_TOWN_KM]  # places come from a wider radius
    if own:  # a town of its own counts for a bigger one only when they touch (Hughestown and Pittston, 1.4 km),
        # not across fields (Coopersburg and Hellertown, 8.6 km)
        bigger = [p for p in bigger if _km(own[2], own[3], p[2], p[3]) <= _town_km(own[1]) + _town_km(p[1])]
    elif not township:  # a village GeoNames does not list touches too, as a town of no size: Schaghticoke is not
        # Mechanicville, 8.2 km off (H2vhezkUmFE; user, 2026-10-15). On 1,032 reviewed drive titles 11 ends change,
        # each to the town the title names (New Ringgold, not Orwigsburg; Franktown, not The Pinery)
        bigger = [p for p in bigger if _km(lat, lon, p[2], p[3]) <= _town_km(0) + _town_km(p[1])]
    if township and not bigger:  # a township around a small borough counts for it: Bridgewater Township is Montrose
        bigger = [p for p in places if _km(lat, lon, p[2], p[3]) <= MAJOR_TOWN_KM]
    if not small or not bigger:
        return None
    return min(bigger, key=lambda p: _km(lat, lon, p[2], p[3]))[0]


# areas OpenStreetMap names as if towns that are none: a BC regional district's electoral areas and the University
# Endowment Lands around UBC (TAmnollWXHg, 3_862G2nsDo)
UNINCORPORATED = re.compile(r'^(?:Electoral Area\b|University Endowment Lands$)')


def _electoral_area_town(at):
    """The town a point in a BC regional district's electoral area (which OpenStreetMap files as a municipality:
    TAmnollWXHg, Electoral Area A is UBC) counts for: the city OpenStreetMap puts the nearest place of SMALL_POP or
    more within MAJOR_TOWN_KM outside the area is in (Vancouver, not its neighbourhood West Point Grey), else None:
    countryside."""
    places = [p for p in (_nearby_places(*at) or []) if p[1] >= SMALL_POP and _km(*at, p[2], p[3]) <= MAJOR_TOWN_KM] \
        if at else []
    for _, _, lat, lon in sorted(places, key=lambda p: _km(*at, p[2], p[3]))[:5]:  # UBC is in the area itself
        h = _osm_reverse(round(lat, 3), round(lon, 3))
        if h and h[0] and not UNINCORPORATED.match(h[0]):
            return h[0]
    return None


def _hit_locality(hit, df, countries, at=None, named=False):
    """[locality, state, country] of an OpenStreetMap hit: the mapping locality of the town it lies in, else of its
    region when that is a locality (a mountain park in an emirate), else that town as a new locality. A small
    place counts for the bigger one nearest the hit (or at=(lat, lon)), in the mapping or new (_major_town).
    Neighbourhoods come as their city already (Brooklyn is New York). named: a title names the town itself, so it
    stays (Hazlet, not the Union Beach a "Hazlet Township" would count for)."""
    town, region, code, region_code = hit[:4]
    kind = hit[-1] if len(hit) in (5, 8) else None
    at = hit[4:6] if len(hit) > 5 else at
    if town and UNINCORPORATED.match(town):
        town = _electoral_area_town(at)
    if town:  # OpenStreetMap's "Sugar Notch Borough" is the mapping's Sugar Notch (no locality ends in Borough)
        town = re.sub(r' Borough$', '', town)
    if town and named:
        town = re.sub(r' Township$', '', town)
    elif town and at:
        major = _major_town(at[0], at[1], town, kind)
        # ... in its own state: Heidiland's point is in Graubünden, its Bad Ragaz in St. Gallen (70ajJy6tPBs, tvfjm;
        # user, 2026-11-14)
        p = major and next((p for p in _nearby_places(at[0], at[1]) or [] if p[0] == major), None)
        if p and (there := _country_region_at(p[2], p[3])) and there[0] == code and (there[1] or there[2]):
            region_code, region = there[1], there[2]
        town = major or town
    if code not in countries:
        return None
    rows = df[df['country'] == countries[code]]
    # where the country's localities in the mapping carry a state (US-NY -> NY), the town must be in it:
    # Mount Vernon, NY is not the Mount Vernon, WA of the mapping
    with_state = rows['state'].notna().mean() > 0.5
    state = None
    if with_state and region_code:  # as the mapping writes it: by the state's name, else where its towns are
        state = _mapping_state(region, rows, countries[code])
        if state not in set(rows['state']):
            state = _mapping_region(region_code, rows, at)
    if state:
        # ... and a town of the mapping filed under another state is still that town when it lies right there
        # (a state it was given by hand, or none: Maturín, Venezuela)
        named = rows[rows['locality'].map(_name_key) == _name_key(town or '')]
        # (not one filed under another real region of the country: Pfäffikon, ZH is no Pfäffikon SZ, 18 km off;
        # RJkHgoGnZbc, user, 2026-11-09)
        real = {d.code.split('-')[-1] for d in _subdivisions(code) or []} - {state}
        if town and at and not (named['state'] == state).any() and (
                same := [r for r in named.itertuples() if pd.notna(r.lat) and r.state not in real
                         and _km(at[0], at[1], float(r.lat), float(r.lon)) <= METRO_KM]):
            r = same[0]
            return [r.locality, r.state if isinstance(r.state, str) else None, r.country]
        rows = rows[rows['state'] == state]
    # a US census place (unincorporated, no city of its own) next to a big city is that city: Paradise and Spring
    # Valley, NV are Las Vegas (LXKg43TMXek); a census place that is a big city itself (Honolulu) stays
    if town and at and state and countries[code] == 'United States' and _census_place(town, region) \
            and (city := _city_around(at, rows, town)):
        return city
    known = {_name_key(n): r for n, r in zip(rows['locality'], rows.itertuples())}
    # alternative names too: a place merged into a locality (West Pittston into Pittston) counts for it
    known.update({_name_key(a): r for aka, r in zip(rows['locality_aka'], rows.itertuples()) if isinstance(aka, str)
                  for a in aka.strip('[]').split(',') if a.strip() and _name_key(a) not in known})
    # a region is the locality only where localities have no state (an emirate): New York State is not New York City
    # ... "Greater London" is London (HWvlP4BKxJ0: OpenStreetMap's area for Holborn and Edgware; user, 2026-10-22)
    for name in ((town,) if town else () if with_state else (region,)):
        # ... and "Taoyuan City" is the mapping's Taoyuan (b_3399's GPS split gave both; user, 2026-10-25)
        for n in (name, re.sub(r'(?i)^greater\s+', '', name or ''), re.sub(r'(?i)\s+city$', '', name or '')):
            if n and _name_key(n) in known:
                r = known[_name_key(n)]
                return [r.locality, r.state if isinstance(r.state, str) else None, r.country]
    # ... or written another way right there: OpenStreetMap's Glojene is the mapping's Glozhene (3JKDClTIWuc)
    if town and at and (alike := [r for r in rows.itertuples() if pd.notna(r.lat) and _same_name(r.locality, town)
                                  and _km(at[0], at[1], float(r.lat), float(r.lon)) <= 5]):
        r = alike[0]
        return [r.locality, r.state if isinstance(r.state, str) else None, r.country]
    if town and at and (metro := _metro_city(town, at, rows, state)):
        return metro
    # a new locality is spelled one way whichever source named it, as most of the mapping does: St. Clair
    return [re.sub(r'^Saint ', 'St. ', town), state, countries[code]] if town else None


def _mapping_region(region_code, rows, at=None):
    """The mapping's state for an OpenStreetMap region ("VE-V"; rows: one country's localities): its ISO code's last
    part ("V"), unless the country's localities mostly carry the mapping's own codes or names: then the state of
    the nearest of them OpenStreetMap places in that region. GPS readings in Maracaibo gave Maracaibo, V next to
    the mapping's Maracaibo, ZU (cwZByInCdXE; user, 2026-10-25), towns in Quezon "QUE" next to "Quezon"."""
    country, code = region_code.split('-')[0], region_code.split('-')[-1]
    labelled = rows[rows['state'].notna() & rows['lat'].notna() & rows['lon'].notna()]
    try:
        iso = {d.code.split('-')[-1] for d in _subdivisions(country) or []}
    except (KeyError, LookupError):
        return code
    own = labelled[~labelled['state'].isin(iso)]
    if at is None or len(own) * 2 <= len(labelled):
        return code
    seen = set()
    for r in sorted(own.itertuples(), key=lambda r: _km(at[0], at[1], float(r.lat), float(r.lon))):
        if r.state in seen:
            continue
        seen.add(r.state)
        if len(seen) > 4:  # a few states around only: each is one lookup
            break
        if _region_at(float(r.lat), float(r.lon)) == region_code:
            return r.state
    return code


@_remembered
def _census_place(town, region):
    """Whether OpenStreetMap has the town as a US census place (boundary=census: unincorporated)."""
    r = _nominatim('geocode', f'{town}, {region}, USA', timeout=15)
    return bool(r and r.raw.get('class') == 'boundary' and r.raw.get('type') == 'census')


def _city_around(at, rows, town):
    """[locality, state, country] of the mapping city of TITLE_CITY_POP or more within METRO_KM of at (rows: one
    state's), nearest first, unless the town is such a city itself; else None."""
    pop = pd.to_numeric(rows['population_locality'], errors='coerce')
    if (pop[rows['locality'].map(_name_key) == _name_key(town)] >= TITLE_CITY_POP).any():
        return None
    near = [(_km(at[0], at[1], float(r.lat), float(r.lon)), r) for r in rows[pop >= TITLE_CITY_POP].itertuples()
            if pd.notna(r.lat) and pd.notna(r.lon)]
    near = [(d, r) for d, r in near if d <= METRO_KM]
    if not near:
        return None
    r = min(near, key=lambda dr: dr[0])[1]
    return [r.locality, r.state if isinstance(r.state, str) else None, r.country]


METRO_POP = 1_000_000  # a city this big has a metropolitan area: towns around it count as the city
METRO_KM = 30          # within this many km of its centre (Yonkers 25 km from Manhattan, Bellflower 20 km from LA)
METRO_TOWN_POP = 250_000  # a town this big stays a city of its own (Newark, Jersey City)
# ... except where a big city's council covers its whole province and the towns around it are its districts, none a
# city of its own however big: Muratpaşa, 450,000 inhabitants, is Antalya's centre (At7MojYCb0I, UuMi2CWMUtI; user,
# 2026-10-29: "Muratpaşa should then be Antalya"), Konak İzmir's, Çankaya Ankara's, Üsküdar Istanbul's. Another
# province's town is still its own (Gebze, Kocaeli). Not elsewhere: reviewers keep New Cairo and Sha Tin apart
METRO_PROVINCE = {'Türkiye'}


TITLE_CITY_POP = 200_000  # a city a title names with towns around it is the drive's locality (Las Vegas: 650,000)


def metro_of_all(locs, df):
    """The city among a title's localities when all the others are towns around it (within METRO_KM, same state, at
    most half its population) and it has TITLE_CITY_POP or more, else None: "Driving in Las Vegas | North Town ➡️
    Henderson" is Las Vegas (H_8m8pKoG2c), as chapters through its towns are; "Ashland to Waterloo" stays open."""
    rows = {}
    for loc in set(map(tuple, locs)):
        r = df[(df['locality'] == loc[0]) & (df['country'] == loc[2])
               & ((df['state'] == loc[1]) if loc[1] else df['state'].isna())]
        if len(r):
            rows[loc] = r.iloc[0]
    if len(rows) < 2 or len(rows) != len(set(map(tuple, locs))):
        return None
    pop = {loc: float(pd.to_numeric(r['population_locality'], errors='coerce') or 0) for loc, r in rows.items()}
    city = max(pop, key=pop.get)
    c = rows[city]
    around = all(loc == city or (loc[1] == city[1] and pop[loc] <= pop[city] / 2
                                 and _km(float(r.lat), float(r.lon), float(c.lat), float(c.lon)) <= METRO_KM)
                 for loc, r in rows.items())
    return list(city) if pop[city] >= TITLE_CITY_POP and around else None


@lru_cache(maxsize=None)
def _council(lat, lon):
    """The local government area a point lies in, by OpenStreetMap ("City of Joondalup" -> "Joondalup"), else None."""
    r = _nominatim('reverse', (round(lat, 3), round(lon, 3)), zoom=10, addressdetails=True, language='en',
                   timeout=15)
    a = (r.raw.get('address') or {}) if r else {}
    name = _osm_names(a.get('municipality') or a.get('county') or a.get('city'))[0]
    return re.sub(r'(?i)^(?:city|town|shire|municipality|borough|district) of ', '', name) if name else None


def _metro_city(town, at, rows, state=None):
    """[locality, state, country] of the big city (METRO_POP or more, in rows: the mapping's localities of the
    country) whose metropolitan area a new town at (lat, lon) in that state lies in, else None. Another state is
    another city: Jersey City, NJ is not New York City. Towns already in the mapping keep their own entry; this is
    only for new ones."""
    pop = pd.to_numeric(rows['population_locality'], errors='coerce')
    big = [(_km(at[0], at[1], float(r.lat), float(r.lon)), r) for r in rows[pop >= METRO_POP].itertuples()
           if pd.notna(r.lat) and pd.notna(r.lon) and not (state and isinstance(r.state, str) and r.state != state)]
    big = [(d, r) for d, r in big if d <= METRO_KM and _name_key(r.locality) != _name_key(town)]
    if not big:
        return None
    r = min(big, key=lambda dr: dr[0])[1]
    if r.country not in METRO_PROVINCE and _own_city(town, at, r.country):
        return None
    # outside the US a town in another first-level region than the city is a town of its own: Stockerau (Lower
    # Austria) 25 km from Vienna, a state of its own (4jR-ICbmbCU; user, 2026-10-25); as Brandenburg's towns around
    # Berlin or Central Bohemia's around Prague
    if (r.country != 'United States' and (here := _region_at(*at))
            and (there := _region_at(float(r.lat), float(r.lon))) and here != there):
        return None
    return [r.locality, r.state if isinstance(r.state, str) else None, r.country]


@lru_cache(maxsize=None)
def _region_at(lat, lon):
    """The first-level region (state, province, land) a point lies in, by OpenStreetMap: its ISO code ("AT-9" for
    Vienna, a city that is a state of its own and has no "state" in its address), else its name, else None."""
    r = _nominatim('reverse', (round(lat, 2), round(lon, 2)), zoom=5, addressdetails=True, language='en', timeout=15)
    a = (r.raw.get('address') or {}) if r else {}
    if not (a.get('ISO3166-2-lvl4') or a.get('state')) and a.get('country_code') == 'ie':
        # Ireland has provinces (Leinster) over its counties, no states: the county, so Kilcock and Johnstown, Naas
        # (IE-KE) and Bray (IE-WW) are towns of their own, Tallaght, Swords and Dún Laoghaire (IE-D) Dublin's
        # (2k7ZlvIZJoA: Johnstown was Dublin; user, 2026-10-26: Kilcock, Bray kept as themselves)
        r = _nominatim('reverse', (round(lat, 2), round(lon, 2)), zoom=10, addressdetails=True, language='en',
                       timeout=15)
        a = (r.raw.get('address') or {}) if r else {}
        return a.get('ISO3166-2-lvl6') or a.get('ISO3166-2-lvl5') or None
    return a.get('ISO3166-2-lvl4') or a.get('state') or None


REGIONS_AT = os.path.join('_output', 'proposals', 'regions_at.json')  # _country_region_at's answers, kept
_REGIONS_AT = {}


def _country_region_at(lat, lon):
    """(ISO country code, first-level region's ISO code, its name) of the place at a point, by OpenStreetMap, kept in
    REGIONS_AT (workers and re-proposals ask the same towns again, and OpenStreetMap refuses mini when it is asked
    too often: 2026-11-14); None when it does not answer."""
    key = f'{round(lat, 3)},{round(lon, 3)}'
    if not _REGIONS_AT:
        with contextlib.suppress(OSError, ValueError), open(REGIONS_AT) as f:
            _REGIONS_AT.update(json.load(f))
    if key in _REGIONS_AT:
        return tuple(_REGIONS_AT[key])
    try:
        r = _nominatim('reverse', (round(lat, 3), round(lon, 3)), zoom=10, addressdetails=True, language='en',
                       timeout=15)
    except (GeopyError, requests.RequestException, ValueError):
        LOOKUP_FAILURES[0] += 1
        return None
    a = (r.raw.get('address') or {}) if r else {}
    _REGIONS_AT[key] = [_country_code(a) or None, a.get('ISO3166-2-lvl4'), a.get('state')]
    with plan_lock(REGIONS_AT):
        known = {}
        with contextlib.suppress(OSError, ValueError), open(REGIONS_AT) as f:
            known = json.load(f)
        known[key] = _REGIONS_AT[key]
        with open(REGIONS_AT + '.tmp', 'w') as f:
            json.dump(known, f)
        os.replace(REGIONS_AT + '.tmp', REGIONS_AT)
    return tuple(_REGIONS_AT[key])


# a parish of a municipality (Venezuela, Ecuador, Portugal): a part of a town, never one of its own (user, 2026-10-25:
# "Parroquia Idelfonso Vasquez is a suburb of Maracaibo", cwZByInCdXE)
PARISH = re.compile(r'(?i)(?:parroquia|freguesia|parish)\b')


def _own_city(town, at, country):
    """Whether a town at (lat, lon) is a city of its own, not a suburb of the big city next to it: METRO_TOWN_POP
    or more inhabitants, or outside the US its own city council: Joondalup ("City of Joondalup"), Fremantle,
    Rockingham are not Perth, Craigie and Balcatta are (user, 2026-10-21: "separate cities only"). In the US the
    reviewer counts such cities in the big one (Long Beach, Yonkers, Bellflower)."""
    if PARISH.match(town):
        return False
    own = [p[1] for p in _nearby_places(at[0], at[1]) or [] if _name_key(p[0]) == _name_key(town)]
    if own and max(own) >= METRO_TOWN_POP:
        return True
    return country != 'United States' and _name_key(_council(*at) or '') == _name_key(town)


# "Driving from Hazle Township to White Haven, Pennsylvania": where a drive starts and where it ends
# "Desde Sabana Grande a Ponce", "Ponce a Juana Diaz,Puerto Rico", "de San Juan hacia Carolina": in Spanish too,
# tried in this order
# ... "Richmond to Vancouver for the First Time" ends at "for" (UEPl-VrHpr0; user, 2026-10-21)
_END = r"\s*(?:,|\||\(|\s-\s|\s–\s|\bin\b|\ben\b|\bvia\b|\bpor\b|\bfor\b|$)"
# the capital letters a place's name may start with, for a character class: Latin with accents, Czech and Polish
# ones too ("🚗 Říčany → Praha Flora", "Český Brod → Hradešín": TaxipoPraze, QH5F5bcroMU; user, 2026-10-23)
CAPITALS = 'A-Z' + ''.join(c for c in map(chr, range(0xC0, 0x250)) if c.isupper())
# the two ends of an arrow ("Kostelec nad Černými lesy → Doubek", "Trhový Štěpánov → Zruč nad Sázavou")
_ARROW_TO = rf"[{CAPITALS}][\w'’.-]*(?: (?:nad|pod)(?: [\w'’.-]+){{1,2}}| [{CAPITALS}][\w'’.-]*){{0,3}}"
_ARROW_FROM = rf"[{CAPITALS}][\w'’.-]*(?: [\w'’.-]+){{0,3}}"
# the states of the countries whose titles write one after a drive's towns (see FROM_TO)
_STATE_NAMES = '|'.join(sorted((re.escape(x.name) for c in ('US', 'CA', 'AU')
                                for x in _subdivisions(c)), key=len, reverse=True))
# a town in a cab-view title, with a note in brackets maybe ("Sokołów Małopolski(podkarpackie)")
_DASH_TOWN = rf"([{CAPITALS}][\w'’.-]*(?: [{CAPITALS}][\w'’.-]*){{0,3}})(?:\s*\([^)]*\))?"
# ("from Gamagori City toward Toyokawa City", ER7UFbJuaq0; user, 2026-10-21)
# the lower-case words inside a place's name, before its next capitalised word: "Playa del Carmen" (ybUMABHMwzU, user,
# 2026-11-13: "title shows drive between 2 localities"), "Aix en Provence", "Stratford upon Avon"
_JOIN = r"(?:de|del|della|di|da|do|dos|das|du|des|la|le|les|el|en|sur|upon|am|an|im|y)"
_NAME = r"[A-Z][\w'’.-]*(?: (?:" + _JOIN + r" )?[A-Z][\w'’.-]*){0,3}"  # a place's name in a drive's title
# a title that says in Bosnian, Croatian or Serbian that it is driven ("vožnja autom", "regionalni put R420"), or opens
# with the road or the drive ("Put Kaluđerica - Petrovo", "Vožnja Banja Vrućica - Teslić")
_DRIVEN_SH = (r"(?:^(?i:put|vo[žz]nja)\s+|\b(?i:vo[žz]nj[aeiu]|autom(?:obilom)?|auto-?put|autocest[aei]|"
              r"(?:magistraln|regionaln|državn|drzavn|lokaln)i\s+put)\b|вожњ)")
# the towns a title opens with, a stop between them maybe, before a comma: "Cvetke (Kraljevo) - Mrčajevci - Čačak, ..."
_OPEN_PAIR = (r"(?:(?i:put|vo[žz]nja)\s+)?" + _DASH_TOWN + r"(?:\s+[-–—]\s+" + _DASH_TOWN.replace('(', '(?:', 1)
              + r")*?\s+[-–—]\s+" + _DASH_TOWN + r"(?=\s*,)")
FROM_TO = (re.compile(r"\bfrom\s+(.+?)\s+to(?:wards?)?\s+(.+?)" + _END, re.I),
           # without "from": "Driving Lincoln to Hickman, Nebraska" (yQbYiSKgB-I), "Ashland to Waterloo Drive Tour"
           # ... also "4K POV Drive: Fremont to Downtown Omaha, Nebraska" (iSMg2dH2uuA: a colon after the word)
           # ... and by bike ("Cycling Richmond to Vancouver", UEPl-VrHpr0)
           # ... "in real time" between ("A Drive in real time Craigie to Carine Western Australia", Scaryscooby;
           # user, 2026-10-21)
           re.compile(r"\b(?:driv(?:e|ing)|cruis(?:e|ing)|road ?trip|cycl(?:e|ing)|bik(?:e|ing))"
                      r"(?:\s+in\s+real\s*-?\s*time)?\s*[:|–-]?\s+"
                      r"(?!(?:to|back|home|down|up|through|thru|"
                      r"around|in|into|along|across|past|by|over|tour|on|at|the|my|our|a|out|with|all|"
                      r"welcome|return|dusk|dawn|day|night|sunset|sunrise|morning|evening)\b)"
                      # ... with a note on the start in brackets: "Kansas City (Legends Outlets) to Lawrence, KS"
                      r"(" + _NAME + r")(?:\s*\([^)]*\))?\s+to\s+(.+?)" + _END, re.I),
           re.compile(r"^(?!(?:Welcome|Dusk|Dawn|Day|Night|Sunset|Sunrise|Morning|Evening|Sea)\b)"
                      r"(" + _NAME + r")\s+[Tt]o\s+(" + _NAME + r")"
                      r"\s+(?i:drive|driving|road ?trip|cruise)\b"),
           # or a title made of the drive and what follows: "Lilongwe to Mponela - M1 Upgrade Status" (iWbS0H_Prdc)
           # ... "To" too: "Lake George To New York City ( Full Video)" (6cAuDtDOx3Q; user, 2026-10-16)
           re.compile(r"^(?!(?:Welcome|Back|Return|Road|Guide|Dusk|Dawn|Day|Night|"
                      r"Sunset|Sunrise|Morning|Evening|Sea)\b)"
                      r"(" + _NAME + r")\s+[Tt]o\s+(" + _NAME + r")"
                      # ... with its state before a bar: "Markleeville to Coleville, California | …" (KtklybdiN50;
                      # user, 2026-11-02); a state's name only ("Sylhet Juri To Dhakshinbhag, Ratuli Bazar |" was
                      # Ratuli, "Halfway House to Gutcher, Yell -" Gutcher)
                      rf"(?:,\s*(?:{_STATE_NAMES})(?=\s*(?:\s[-–—|]\s|\||:|\()))?"
                      r"(?:\s+via\s+[^|–—:(]+?)?\s*(?:\s[-–—|]\s|\||:|\(|$"
                      # ... or before a comma and words in lower case on how it goes: "Luso to Casqueira, using the
                      # old road (N235 & unpaved roads)" (iwZUbnvT7Fc; user, 2026-10-30; a comma before a capital is
                      # often no drive: "Ultimate Guide to Cityscape, Island Hopping", "Arriving to Dubai, The Tunnel")
                      r"|,\s+(?=[a-z])"
                      # ... or before the numbered road it takes: "Markham to Brooklin Ontario Highway 7 Tour Thru
                      # My Dash Cam" (hykezh8ls8k; user, 2026-10-23)
                      r"|\s(?=(?:[Hh]ighway|HIGHWAY|[Hh]wy|[Rr]oute|I|US|SR)[- ]?\d{1,3}\b))"),
           # ... or such a piece after a dash, bar or colon: "Driving Germany 4K - Werder to Berlin" (XfTNDV_nagE),
           # also with the road it takes: "| Boulder City to Las Vegas via I-11, 215 & I-15 |" (zMU7Qt6yijA)
           # ... a town may have its state ("| Council Bluffs, Iowa to Omaha, Nebraska |", BPgWe0tYG0g) and the pair
           # may follow a comma ("Highway 111, Palm Springs To Indio California, USA |", 8AbWRytSJ_U; user, 2026-10-17)
           # ... a dash right after a word too, and a date at the end ("Dash Cam Cruising Sunrise- Palmerston to
           # Darwin City, Australia 09/10/2026", sQ_M5uC-LX4; user, 2026-10-20)
           # ... (a town's county and state may both follow it, its state in two letters too: "| Salisbury, Wicomico
           # County, Maryland to Cambridge", "- Reno, NV to Susanville, CA" was ", NV to Susanville")
           re.compile(r"(?:\s?[-–—|]\s|[|｜]\s*|:\s+|,\s+)(?!(?:Welcome|Back|Return|Road|Guide|Dusk|Dawn|Day|Night|"
                      r"Sunset|Sunrise|Morning|Evening|Sea)\b)"
                      r"(" + _NAME + r")(?:,\s*(?:[A-Z][a-z]+(?: [A-Z][a-z]+)?|[A-Z]{2}))*\s+[Tt]o\s+"
                      r"(" + _NAME + r")(?:,\s*[A-Z][\w.]*(?: [A-Z][a-z]+)?)*"
                      r"(?:\s+via\s+[^|–—:(]+?)?\s*(?:\s[-–—|]\s|\||:|\(|\s\d{1,4}[/.-]\d{1,2}(?:[/.-]\d{2,4})?$|$|"
                      # ... or before a flag: "Best Drive in Mexico - Playa del Carmen to Tulum 🇲🇽 Yucatan Mexico"
                      r"[\U0001F1E6-\U0001F1FF])"),
           # an arrow between two places ("Ingleburn → Surry Hills | Sydney POV", AroundSydney), or a dash right after
           # a drive word ("Drive Wąchock – Starachowice", 3Xg0vN2LqKo; user, 2026-10-16); a dash elsewhere
           # separates a title's parts ("TeslaXDrive — What This Channel Is")
           # (a start may go on in lower case, "Praha Václavské náměstí"; an end after "nad", "pod" only)
           re.compile(rf"(?:^|\|\s*|:\s+)({_ARROW_FROM})\s*(?:→|->|⇒)\s*({_ARROW_TO})"),
           re.compile(rf"\b(?:[Dd]rive|[Dd]riving|[Rr]oute)\s+([{CAPITALS}][\w'’.-]*(?: [{CAPITALS}][\w'’.-]*){{0,3}})"
                      rf"\s+[–—]\s+([{CAPITALS}][\w'’.-]*(?: [{CAPITALS}][\w'’.-]*){{0,3}})"),
           # ... or two names an unspaced en dash joins in a drive's title ("Scenic Drive 2026 Brufut–Tanji Rain
           # Drive", Oj5IgOJmYk0; user, 2026-10-22); a hyphen joins one name (Wilkes-Barre)
           re.compile(r"^(?=.*\b(?:[Dd]riv(?:e|ing)|DRIV(?:E|ING)|[Rr]oad ?[Tt]rip)\b).*?(?<![\w'’.-])"
                      rf"([{CAPITALS}][\w'’.]+)–([{CAPITALS}][\w'’.]+)(?![\w'’.-])"
                      # ... not a road's name ("G3 Beijing–Taipei Expressway")
                      r"(?!\s+(?:Express(?:way)?|Highway|Freeway|Motorway|Road|Hwy)\b)"),
           # a dash between two towns in a cab-view title or before the road's number: "[CABVIEW] Sandomierz - Lipsko
           # dk 79" (pawel314; user, 2026-10-18)
           re.compile(r"^\[CABVIEW\]\s*" + _DASH_TOWN + r"\s+[-–—]\s+" + _DASH_TOWN + r"(?:\s|$)"),
           re.compile(_DASH_TOWN + r"\s+[-–—]\s+" + _DASH_TOWN + r"\s+(?:dk|dw|DK|DW)\s*\d"),
           # ... or after a drive word and a colon, with "!" at the end: "Drive Georgia: Richmond Hill to Savannah!"
           # (EewSTf-hgz8, DeceleratedTravel; user, 2026-10-23)
           re.compile(rf"\b(?:[Dd]rive|[Dd]riving|DRIVE|DRIVING)\b[^:|]{{0,30}}:\s+({_ARROW_TO})\s+[Tt]o\s+"
                      rf"({_ARROW_TO})[!?]+\s*$"),
           # ... or a drive "between A & B", in that order (eBSIeJBDivI: Timonium, then Hampton; zaxIUU9kpBg; user,
           # 2026-10-23); not a round trip, nor "the Real Local Life Between Matunga & Central"
           re.compile(rf"^(?!.*\b(?i:round[- ]?trip)\b).*?\b(?i:driv(?:e|ing)|road|highway|route)\b[^|]{{0,40}}?"
                      rf"\b(?i:between)\s+({_ARROW_TO})\s+(?:&|and)\s+({_ARROW_TO})"),
           # ... or in Turkish, by the endings after the names: "Alanya’dan Antalya’ya Sürüş" (from Alanya to
           # Antalya; At7MojYCb0I; user, 2026-10-29: the drive starts in Alanya)
           re.compile(rf"(?<![\w'’])([{CAPITALS}][^\W\d_]+)['’](?i:n?[dt][ae]n)\s+([{CAPITALS}][^\W\d_]+)['’]"
                      r"(?i:[yn]?[ae])(?![\w'’])"),
           re.compile(r"\b(?:[Dd]esde|de)\s+(?:el |la )?(.+?)\s+(?:hasta|hacia|a|al)\s+(?:el |la )?(.+?)" + _END),
           re.compile(r"^(?:el |la )?(.+?)\s+(?:hasta|hacia|a|al)\s+(?:el |la )?(.+?)" + _END))
MAJOR_TOWN_KM = 10    # a small place counts for the nearest bigger one this close
SMALL_POP = 3000      # places of fewer inhabitants (and townships) count for a bigger one nearby
MAX_KMH = 120         # no drive in a video covers more than this many km an hour as the crow flies
OWN_END_KM = 1.5  # such an end's own locality reaches this far along the route from its point
LINK_END_KM = 30  # an end the title names this far from the linked route's end is a namesake: the route's end is it
ONE_TOWN_KM = 10  # a drive between two points of one locality this far apart is routed: its countryside is left out
ROUTE_SAMPLES = 20     # points along a route whose town is looked up (one OpenStreetMap request a second each)


@_remembered
def _osm_reverse(lat, lon):
    """(town, region, country code, region code) at a point; town is the city, town, village or township."""
    r = _nominatim('reverse', (lat, lon), zoom=14, addressdetails=True, language='en', timeout=15)
    a = (r.raw.get('address') or {}) if r else {}
    town, kind = _osm_town(a)
    if a.get('state') == 'Puerto Rico' and a.get('county'):  # its localities are the municipios (Río Piedras is in
        town, kind = re.sub(r'\s+Municipio$', '', a['county']), 'city'  # San Juan), which OSM keeps as counties
    if town:
        # (and Greece's "Municipal Unit of Zagora", from a GPS overlay's points: 6wreNRh_YQk; user, 2026-11-09)
        town = re.sub(r'^(?:City|Town|Village|Borough|Township|Municipal Unit|Municipal Community|Municipality'
                      r'|Community) of ', '', town)
        # Cyprus' villages and towns are "Empa Community", "Geroskipou Municipality" in OpenStreetMap (nysE6ldTxtc;
        # user, 2026-11-07): the place is Empa
        if _country_code(a) == 'CY':
            town = re.sub(r'(?<=\w) (?:Community|Municipality)$', '', town)
        if _country_code(a) == 'VN':  # ... and Vietnam's "Vĩnh Thủy Commune": Vĩnh Thủy (VN_UNIT)
            town = VN_UNIT.sub('', town)
    return (town, a.get('state'), _country_code(a), _region_code(a), kind) if a else None


# a road the title drives: "Highway 85 Road Trip ... from Denver to Greeley" (uFHmUl5XReM went by I-76 and Hudson,
# the fastest way; user, 2026-10-19: follow the named highway), "I-76", "US-30", "Route 66", "SR 85"
ROAD_NUMBER = re.compile(r"\b(?:highway|hwy|route|rte|interstate|state route|I|US|SR)[- ]?(\d{1,3})\b(?![-.,]\d)",
                         re.I)


def named_road(title):
    """The number of the one road a title names (ROAD_NUMBER, or "via M62" as drive_title writes it), else None."""
    found = {m.group(1) for m in ROAD_NUMBER.finditer(title or '')} | \
        {m.group(1) for m in re.finditer(r'\bvia [A-Z]{1,2}-?(\d{1,4})\b', title or '')}
    return found.pop() if len(found) == 1 else None


@_remembered
def _road_via(number, start, end):
    """(lat, lon) of the point of a numbered main road (OpenStreetMap ref "85", "US 85", "CO 85", ...) nearest
    the middle of a drive from start to end, within a third of the drive's length of it; None when there is none."""
    (la1, lo1), (la2, lo2) = start, end
    mid, km = ((la1 + la2) / 2, (lo1 + lo2) / 2), _km(la1, lo1, la2, lo2)
    pad = max(0.05, km / 3 / 111)
    box = f'{min(la1, la2) - pad},{min(lo1, lo2) - pad},{max(la1, la2) + pad},{max(lo1, lo2) + pad}'
    q = (f'[out:json][timeout:60];way[highway~"^(motorway|trunk|primary|secondary)$"]'
         f'[ref~"(^|;)([A-Z]+[ -]?)?{number}($|;)"]({box});out geom;')
    r = requests.post('https://overpass-api.de/api/interpreter', data={'data': q}, timeout=90,
                      headers={'User-Agent': 'crowd-dataset-propose-segments'})
    r.raise_for_status()
    pts = [(g['lat'], g['lon']) for w in r.json().get('elements', []) for g in w.get('geometry', [])]
    if not pts:
        return None
    best = min(pts, key=lambda x: _km(mid[0], mid[1], *x))
    return best if _km(mid[0], mid[1], *best) <= km / 3 else None


@_remembered
def _route(start, end, via=None):
    """([(lat, lon) every 1/ROUTE_SAMPLES of the driving time], the route's path thinned to at most 300 points)
    of the OSRM car route between two points, by via=(lat, lon) or a tuple of such points, in order, when given."""
    vias = list(via) if via and isinstance(via[0], (tuple, list)) else [via] if via else []
    stops = ';'.join(f'{x[1]},{x[0]}' for x in [start, *vias, end])
    r = requests.get(f'https://router.project-osrm.org/route/v1/driving/{stops}',
                     params={'overview': 'full', 'geometries': 'geojson', 'annotations': 'duration'}, timeout=30)
    r.raise_for_status()
    route = r.json()['routes'][0]
    coords = route['geometry']['coordinates']
    durations = np.array([d for leg in route['legs'] for d in leg['annotation']['duration']])
    if len(coords) < 2 or durations.sum() <= 0:
        return None
    done = np.r_[0, np.cumsum(durations)] / durations.sum()
    samples = [tuple(reversed(coords[min(int(np.searchsorted(done, f)), len(coords) - 1)]))
               for f in np.linspace(0, 1, ROUTE_SAMPLES + 1)]
    step = max(1, len(coords) // 300)
    path = [[round(lat, 5), round(lon, 5)] for lon, lat in coords[::step] + [coords[-1]]]
    return samples, path


GENERIC_ENDS = {'downtown', 'uptown', 'midtown', 'airport', 'theairport', 'home', 'thebeach', 'beach', 'citycenter',
                'citycentre', 'thecity', 'city', 'center', 'centre', 'town', 'work', 'school', 'hotel', 'thehotel'}
# ... and the middle of the city: "Richmond to the Heart of the City" in Sydney is no Heart of the City, Minneapolis
# (NRsY5BxApNM; 7_n5PC-Lx_Q's report, 2026-11-05)
TOWN_CENTRE_TAIL = re.compile(r'(?i)(?:^|\s+)(?:(?:old|historic)\s+)?(?:town|city)\s+(?:centre|center|centrum)$')
CITY_HEART = re.compile(r"(?i:(?:the\s+)?(?:heart|centre|center|middle)\s+of\s+(?:the\s+)?(?:city|town)"
                        r"|(?:the\s+)?(?:city|town)\s+(?:centre|center|centrum))")
# the time of day before a drive's start: "Early Morning Dublin to Wicklow Drive Ireland" (8WTeMx-AZ0w; user,
# 2026-11-04)
TIME_LEAD = re.compile(r"^(?i:(?:early|late)\s+)?(?i:morning|afternoon|evening|night|nighttime|daytime|midday|"
                       r"midnight|dawn|dusk|sunrise|sunset)\s+(?=[A-ZÀ-Þ])")


def _without_longer(text, name, states):
    """text without the US states whose names hold name as a word: the York of "New York City" is no region of
    York (ikS5Ru3CV8s: "Toronto, York" was looked up)."""
    for longer in states:
        if longer != name and re.search(rf'\b{re.escape(name)}\b', longer):
            text = re.sub(rf'\b{re.escape(longer)}\b', ' ', text)
    return text


def drive_ends(title, df, home=None, new_ok=False):
    """(OpenStreetMap hit, locality) of where a drive "from A to B" starts and of where it ends (either may be
    None when not found), or None when the title names no such drive. new_ok: an end OpenStreetMap names in another
    script only may be a new locality (_written_new)."""
    title = english_states(title)
    m = next((m for r in FROM_TO if (m := r.search(title or ''))), None)
    if not m:
        return None
    if home and any(c != home[2] for c in title_countries(title) + [c for c in [pair_country(title)] if c]):
        home = None  # the title names another country ("Ponce a Juana Diaz,Puerto Rico"): it is there, however far
    # ... or a big city abroad that title_reach looks in ("From Greenford to Harrow - Greater London" from Barcelona)
    elif home and any(c != home[2] for c in big_city_countries(title) if c in set(df['country'])):
        home = None
    countries = {common.get_iso2_country_code(common.correct_country(c)): c for c in df['country'].dropna().unique()}
    countries.pop(None, None)
    codes = tuple(sorted(countries))
    first, last = m.group(1).strip(), m.group(2).strip()
    # "from Chinatown in Manhattan to …": the start is in that borough or town, which is found where the
    # neighbourhood is not
    first = re.sub(r"^.+?\s+(?:in|en)\s+(?:the\s+)?(?=[A-Z])", '', first)
    # "el Puerto de San Juan", "Centro de Adjuntas": a sight or part of a town is looked for as that town
    first, last = (re.sub(r"^(?:el |la )?\S.*?\s+(?:de|del)\s+(?=[A-ZÀ-Þ])", '', x) for x in (first, last))
    # a note in brackets is no part of the name ("Kansas City (Legends Outlets)": wAseuJ91-S4), nor "!" ("To Toronto!")
    # kept to look for when the name is not found ("Shintabisokobashi (Yaotsu)", a bridge in Yaotsu: UtxD2cN4iTo)
    notes = [(n.group(1) if (n := re.search(r'\(([^)]*)\)', x) or re.match(r'\s*\(([^)]*)\)', title[m.end(k):]))
              else None) for k, x in ((1, first), (2, last))]
    first, last = (re.sub(r'\s*\([^)]*\)', '', x).strip().rstrip('!?. ') for x in (first, last))
    # nor an emoji or other symbol after it: "Glen Burnie MD 🚗" (xICbOYbkAEc) is Glen Burnie, MD
    first, last = (re.sub(r'[^\w.)]+$', '', x) for x in (first, last))
    # nor the picture's quality: "Hollywood to Ventura 4K" ends in Ventura (lKtZ5xqatFo)
    first, last = (re.sub(r'(?:\s+(?:[2-8]K|HDR|UHD|\d+\s?fps|\d{3,4}p))+$', '', x, flags=re.I) for x in (first, last))
    # a US state's code after a town, without a comma, is its state: "Mobile AL to Panama City Beach FL" (9F47RLjPHdM);
    # not "LA", which is Los Angeles ("Downtown LA to Koreatown")
    names = {sub.code[3:]: sub.name for sub in _subdivisions('US') or []}
    own = [names[c.group(1)] if (c := re.search(r'\s+([A-Z]{2})$', x)) and c.group(1) in names and c.group(1) != 'LA'
           else None for x in (first, last)]
    first, last = (re.sub(r'\s+[A-Z]{2}$', f', {o}', x) if o else x for x, o in zip((first, last), own))
    # "from the town of Argos to the town of Nafplion" is from Argos to Nafplion (R9UefVw_3S0; user, 2026-11-02)
    first, last = (re.sub(r'^(?i:the\s+)?(?i:town|city|village)\s+of\s+(?=[A-ZÀ-Þ])', '', x)
                   for x in (first, last))
    # "to Downtown Omaha" is to Omaha: OpenStreetMap has no place of that name (iSMg2dH2uuA)
    first, last = (re.sub(r'^(?:downtown|uptown|midtown|central|historic|old town)\s+(?=[A-Z])', '', x, flags=re.I)
                   for x in (first, last))
    # ... nor the time of day: "Early Morning Dublin" starts in Dublin (8WTeMx-AZ0w; user, 2026-11-04), which as a
    # county of the same name made the end looked for in it (Wicklow, Dublin: not found); kept when a place is
    # called that ("Sunset Beach", "Morning Sun"), and a word after it is no name ("Spend a Night Here?")
    first, last = (y if (y := TIME_LEAD.sub('', x)) != x and not ordinary(y.split()[0]) and not _osm_place(x, codes)
                   else x for x in (first, last))
    # ... nor an article in lower case: "from Soho to the Upper East Side" ends on the Upper East Side, which as "the
    # Upper East Side" OpenStreetMap found only in Los Angeles (7_n5PC-Lx_Q; user, 2026-11-05); "The Hague" keeps it,
    # and so does a single word after it ("From the Factory to the Consumer", "from the Atlantic to Xinjiang")
    first, last = (re.sub(r'^the\s+(?=[A-ZÀ-Þ][^\s,]*\s+[A-ZÀ-Þ])', '', x) for x in (first, last))
    # ... nor its kind after it when no place has the longer name: "from OMODOS VILLAGE to VASA KOILANIOU VILLAGE"
    # (a town of the shorter name, not one of the longer: "MANDRIA VILLAGE" found Mandria Lemesou, the other
    # Mandria; "711 Time Town" is no "711 Time", which found an industrial park)
    # a country the title names holds both ends: "Carolina a … San Juan, Puerto Rico" is not a Carolina in the US
    only = {code for code, name in countries.items() if name in title_countries(title)}
    # ... but not one a drive before this one goes to: the trip's, not this leg's ("Calais to Croatia by Car -
    # Day 6 Video 5 - A4 - San Stino di Livenza to Latisana", NrG-Gm311yY, g4shf)
    only -= {code for code, name in countries.items()
             if re.search(rf'(?i:\bto)\s+{re.escape(name)}\b', title[:m.start()])}

    # ... only when the longer name finds nothing, or a title in capitals finds a namesake by it: "Middle Village",
    # "Greenwich Village", "Century City" and "Notre Dame Village" are neighbourhoods, no Middle or Century
    def own_name(phrase):  # (in the country the title names: a "Mandria Village" elsewhere is not it)
        return (hit := _osm_place(phrase, tuple(sorted(only)) or codes)) and hit[0] \
            and _name_key(hit[0]) == _name_key(phrase)
    first, last = (y if (y := PLACE_KIND_TAIL.sub('', x)) != x and own_name(y)
                   and (x.isupper() and not own_name(x) or not _osm_place(x, tuple(sorted(only)) or codes)) else x
                   for x in (first, last))
    # "from Newburgh to Brewster, New York": both ends in the states the title names (Maine has both too); with
    # one state named, each end is looked up in it ("Newburgh, New York"); only states of a country the title
    # names ("de San Juan hacia Carolina, Puerto Rico" names no San Juan province of Argentina)
    named = {sub.name for code in (only or codes) for sub in _subdivisions(code) or []
             if sub.name not in COUNTRIES  # Puerto Rico is a US subdivision but a country of the mapping
             and re.search(rf'\b{re.escape(sub.name)}\b', title)
             # as a qualifier of a place: after a comma or in an end's own words, not a road's name elsewhere in
             # the title ("Hollywood to Ventura 4K | Highland & Cahuenga Route" is in no Highland, Scotland)
             and (re.search(rf',\s*{re.escape(sub.name)}\b', title)
                  # after a town's name in an end, not heading it: "New York City To Toronto" names no state, its
                  # Toronto is no Toronto, New York (ikS5Ru3CV8s; user, 2026-10-16); nor do Kansas City, Washington DC
                  or any(re.search(rf'\S\s+{re.escape(sub.name)}\b', _without_longer(x, sub.name, names.values()))
                         for x in (first, last)))
             # a region that is one of the ends names no state: Lilongwe is a city and a district, and
             # "Lilongwe to Mponela" is no Mponela in that district (iWbS0H_Prdc: Mponela is in Dowa)
             and _name_key(sub.name) not in {_name_key(first), _name_key(last)}}
    if 'US' in (only or codes):  # by its code too: "Venice Beach to Malibu Beach, Los Angeles, CA" (k6V_9uIXVm4)
        named |= {sub.name for sub in _subdivisions('US') or []
                  if sub.code.split('-')[1] in title_states(title) and sub.name not in COUNTRIES}
    # an end's own state is its alone: "New York City To Washington DC" is no New York City in DC
    named -= {o for o in own if o}
    # a state heading an end is a city's name ("New York City To Toronto", "from New York to …"), unless the title
    # also writes it after a comma (ikS5Ru3CV8s: Toronto was looked for in New York State)
    named -= {n for n in named if any(re.match(rf'{re.escape(n)}\b', x) for x in (first, last))
              and not re.search(rf',\s*{re.escape(n)}\b', title)}
    if any(own):  # a US drive: no other country's region ("Bay Lake FL" names no Bay region of Somalia)
        named &= set(names.values())
    if len(named) == 1:
        state = next(iter(named))
        first, last = (x if state in x or o else f'{x}, {state}' for x, o in zip((first, last), own))
    # ... with each end's own region named ("from Zug, Zug to Pfäffikon, Schwyz": DESC_DRIVE_REGION), the end's
    # after it (the pattern stops the last end at the comma)
    if len(named) > 1 and (tail := re.match(r',\s*([^,|]+)', title[m.end(2):])) \
            and (region := tail.group(1).strip()) in named and region not in last:
        last = f'{last}, {region}'
    # a named state says where, however far from home: no box around home (San Jose is 48 degrees from New York)
    near = (home[3], home[4]) if home and not named and not any(own) else None
    if len(only) == 1 and not named:  # looked up in it, as with a state ("Carolina, Puerto Rico")
        country = countries[next(iter(only))]
        first, last = (x if country in x else f'{x}, {country}' for x in (first, last))
    elif only and not named:  # ... in the first of several that has it: "... - Italy - Meolo to San Stino di Livenza"
        # naming Croatia too (l3ELAZwTpYs, g4shf) was looked for as "Meolo, Croatia", found nowhere (user, 2026-11-25);
        # the one country picked from the set also changed from run to run
        names = sorted(countries[c] for c in only)
        first, last = (x if any(c in x for c in names) else next(
            (f'{x}, {c}' for c in names if _osm_place(f'{x}, {c}', codes)), f'{x}, {names[0]}') for x in (first, last))

    def place(phrase, near=None, reach=None):
        # an end that names no place ("Airport to Downtown": St George, UT, not a Downtown near the channel)
        if _name_key(re.sub(r',.*', '', phrase)) in GENERIC_ENDS or CITY_HEART.fullmatch(re.sub(r',.*', '', phrase)):
            return None
        hit = _osm_place(phrase, codes, near, reach)
        # ... "Pfäffikon, Schwyz", which OpenStreetMap knows as Pfäffikon only: that name near the other end, in
        # that region (RJkHgoGnZbc: not the Pfäffikon in Zurich)
        # (or "Pfäffikon SZ", as OpenStreetMap names a Swiss town by its canton's code)
        if not hit and ',' in phrase:
            name, region = (x.strip() for x in phrase.split(',', 1))
            hit = h if near and (h := _osm_place(name, codes, near, reach or 60)) and h[1] \
                and _name_key(h[1]) == _name_key(region) else None
            for sub in () if hit else (x for c in codes for x in _subdivisions(c) or []
                                       if _name_key(x.name) == _name_key(region)):
                if (h := _osm_place(f'{name} {sub.code.split("-")[1]}', codes, near, reach)) and h[3] == sub.code:
                    hit = (name, *h[1:])
                    break
        # ... and an end written without its accents as the mapping writes it with them: "SARANDE - KSAMIL - ...
        # DRIVING" is the mapping's Sarandë, which OpenStreetMap knows only so or as Saranda (gOwpUsFQKiw; user,
        # 2026-12-01: "drive between 2 towns in title")
        bare = re.sub(r',.*', '', phrase).strip()
        same = () if hit else sorted({x for x in df['locality'].dropna().unique()
                                      if x != bare and _name_key(x) == _name_key(bare)})
        for name in same:
            if (hit := _osm_place(name + phrase[len(bare):], codes, near, reach)):
                break
        return hit if hit and (not only or hit[2] in only) else None
    a = place(first, near)
    b = place(last, a[4:6] if a else near, 300 if a else None)
    if not b and a and home:  # A was a far namesake (Longwood upstate for the one in the Bronx): B near home
        b = place(last, (home[3], home[4]))
    if not b and a:  # far from home too ("Sunrise- Fort Lauderdale": a Sunrise near New York): B anywhere, A near it
        b = place(last)
    # a drive between two towns is short: each end is also looked for near the other, and the closest pair is
    # meant ("from Plains to Hughestown": Plains Township next to Hughestown, not a Plains in New Jersey)
    pairs = [(x, y) for x in (a, b and place(first, b[4:6], 60))
             for y in (b, a and place(last, a[4:6], 60)) if x and y]
    # ... of places in towns: near El Kala something called Annaba lies in no town, 18 km from the city, and the drive
    # "from Annaba to El Kala" was not split (yUVgstSYROU; user, 2026-12-07: "drive between 2 localities")
    pairs = [(x, y) for x, y in pairs if x[0] and y[0]] or pairs

    def in_state(hit, o):  # in the end's own state, else in one the title names; a hit whose address has no state
        # was looked for in it already (Japan's prefectures: "Minokamo to Yaotsu,Gifu,Japan", qBRUPhoFeTQ; user,
        # 2026-10-19)
        return hit[1] == o if o else not named or hit[1] in named or hit[1] is None
    if named or any(own):
        pairs = [(x, y) for x, y in pairs if in_state(x, own[0]) and in_state(y, own[1])]
    if not b and a and notes[1]:  # the end not found: the place its note in brackets names, near the start
        b = place(notes[1], a[4:6], 60)
        pairs = pairs or ([(a, b)] if b else [])
    if not a and b and notes[0]:
        a = place(notes[0], b[4:6], 60)
        pairs = pairs or ([(a, b)] if a else [])
    # "from Barclay Baltimore to Glen Burnie MD": a neighbourhood before its city's name; the city, as the title
    # writes it, near the other end (xICbOYbkAEc; user, 2026-10-25)
    for i, phrase in enumerate((first, last)) if not pairs else ():
        name, qualifier = re.match(r'([^,]*)(.*)', phrase).groups()
        other = (b, a)[i]
        # (not a state's name: "From New Jersey To New York City" starts in no Jersey City)
        for k in range(1, len(name.split())) if other and not (a, b)[i] and name not in _region_names() else ():
            tail = ' '.join(name.split()[k:])
            if (hit := place(tail + qualifier, other[4:6], 60)) and hit[0] and _name_key(hit[0]) == _name_key(tail):
                a, b = (hit, b) if i == 0 else (a, hit)
                pairs = [(a, b)]
                break
    if pairs:
        a, b = min(pairs, key=lambda xy: _km(xy[0][4], xy[0][5], xy[1][4], xy[1][5]))
    elif named or any(own):  # one end only: it must be in the state named
        a, b = (x if x and in_state(x, o) else None for x, o in zip((a, b), own))
    # neither end near home: two towns of exactly those names anywhere, in one country and within PAIR_KM of each
    # other (a Los Angeles travel channel's "Concarneau to Pont-Aven Drive in 4K", G9laDcUDDTU; user, 2026-10-24)
    if not a and not b and home and not named and not any(own):
        x, y = place(first), place(last)
        if (x and y and x[2] == y[2] and _km(x[4], x[5], y[4], y[5]) <= PAIR_KM
                and all(h[0] and h[-1] in ('town', 'city', 'village') and _name_key(h[0]) == _name_key(re.sub(
                    r',.*', '', p)) for h, p in ((x, first), (y, last)))):
            a, b = x, y
    # a major place by its name alone anchors the drive (x_M1WdCQ__8: "Mulholland to Hollywood" is no drive from a
    # Mulholland by Dublin to a Hollywood by Tracy: Hollywood is Los Angeles, and Mulholland Drive a road there that
    # OpenStreetMap gives no town for); the other end is looked for near it, else the drive is not split; not for a
    # famous namesake far from the channel (Paris, France for a Texas channel's Paris)
    # both ends major places by their names alone: a drive between those two cities, not one end's namesake road
    # by the other ("The Drive From Louisville to Nashville", HYrIf1J_fKc: Louisville Hwy in Millersville, TN, 60 km
    # from Nashville, made it Millersville; user, 2026-10-18)
    bigs = [place(first), place(last)] if not named else [None, None]
    # (cities and towns only: "Bondi Beach to Kings Cross" in Sydney is no drive to Singleton, ZamKWTw78ck)
    both = (all(x and x[6] >= MAJOR_PLACE and x[7] in ('city', 'town') for x in bigs)
            and _km(bigs[0][4], bigs[0][5], bigs[1][4], bigs[1][5]) > 30
            and not (home and min(_km(home[3], home[4], x[4], x[5]) for x in bigs) > ABROAD_KM))
    if both:
        a, b = bigs
    for i, phrase in enumerate((first, last)) if not named and not both else ():
        chosen, big, partner = (a, b)[i], bigs[i], (b, a)[i]
        # ... not when the end found is a place of the name written within PAIR_KM of the other end, a town of its
        # own by its name, and the major namesake is farther: "Alkmaar_Bergen" ends in Bergen, NH by Alkmaar, not
        # Bergen, Norway (vWeITDWfXNA; user, 2026-11-04)
        if chosen and partner and big and chosen[0] and partner[6] >= OWN_NAME_PLACE \
                and _name_key(chosen[0]) == _name_key(re.sub(r',.*', '', phrase)) \
                and _km(chosen[4], chosen[5], partner[4], partner[5]) <= PAIR_KM \
                and _km(big[4], big[5], partner[4], partner[5]) > PAIR_KM:
            continue
        if (big and big[6] >= MAJOR_PLACE and (not chosen or _km(chosen[4], chosen[5], big[4], big[5]) > 30)
                and not (home and _km(home[3], home[4], big[4], big[5]) > ABROAD_KM)):
            other = place((last, first)[i], big[4:6], 60)
            # the other end a famous city by its own name too: a long drive between the two ("New York City To
            # Toronto", ikS5Ru3CV8s and 61x8XVlObEo; user, 2026-10-16)
            # ... or a town of its own by its name alone ("Lake George To New York City", 6cAuDtDOx3Q: importance
            # 0.44; a street or hamlet of a far namesake is far less)
            if not other and (alone := place((last, first)[i])) and alone[6] >= OWN_NAME_PLACE:
                other = alone
            a, b = (big, other) if i == 0 else (other, big)
            break
    # ends in two countries the title does not name, over ABROAD_KM apart: the one far from the channel's home is a
    # namesake, looked for near the other end ("Vancouver to Richmond" was Richmond, Virginia, 3,800 km off;
    # "Driving to LAX" Lax in Valais, from Los Angeles; user, 2026-11-13), and with both far from home neither is
    # known ("Drive in Prague": Saint-Apollinaire to Ulvik). Of 324 reviewed drives "from A to B", 4 had such ends,
    # all wrong
    if a and b and home and a[2] != b[2] and not only and _km(a[4], a[5], b[4], b[5]) > ABROAD_KM:
        off = [_km(home[3], home[4], x[4], x[5]) for x in (a, b)]
        if min(off) > ABROAD_KM:
            a = b = None
        else:
            far = 0 if off[0] > off[1] else 1
            again = place((first, last)[far], (b, a)[far][4:6], 300)
            a, b = (again, b) if far == 0 else (a, again)
    # an end the title names as it is is that place, not the bigger town nearby a village counts for (fw3zM-XDdkM:
    # "TĂLMACIU to CISNĂDIOARA" ends in Cisnădioara, 434 people, not in Cisnădie 3 km off; user, 2026-10-23)
    as_named = [bool(x and x[0] and (_name_key(x[0]) == _name_key(p) or _same_name(x[0], re.sub(r',.*', '', p))))
                for x, p in ((a, first), (b, last))]
    end = b and _hit_locality(b, df, countries, named=as_named[1])
    # "…to West Farms in the Bronx", "…hasta el Barrio Portugues en Adjuntas": the drive ends in that place, and a
    # namesake of the end elsewhere (another Barrio Portugués) is not it
    # ... not the weather or the time of day: "Brooklyn NYC to Jamaica Queens in the Rain" ends in no Rain, Bavaria
    # (dsNhjy5PZqI; user, 2026-11-03)
    if (area := re.match(r"\s*(?:in|en)\s+(?:the\s+)?([A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*){0,3})", title[m.end(2):])) \
            and not all(w.lower() in NOT_PLACE for w in area.group(1).split()):
        # near the drive: "in Nassau" is the county by Queens, not the village of Nassau near Albany
        q = area.group(1) + (f', {next(iter(named))}' if len(named) == 1 else '')
        c = _osm_place(q, codes, a[4:6] if a else b[4:6] if b else (home[3], home[4]) if home else None, 60)
        # not near the ends but a major place by its name: the ends were namesakes elsewhere ("Sugar Hill to
        # Washington Heights in Manhattan, New York" found both upstate, by Crown Point and Middletown, 2026-10-16)
        if not c and (far := _osm_place(q, codes)) and far[6] >= MAJOR_PLACE:
            c = far
            if a and _km(a[4], a[5], c[4], c[5]) > 60:
                a = None
        if c and (in_c := _hit_locality(c, df, countries)) and end != in_c:
            b, end = c, in_c
    start = a and _hit_locality(a, df, countries, named=as_named[0])
    # ... and a mapping locality of the name the title writes, near the place found, is it (hykezh8ls8k: "to Brooklin
    # Ontario" is the mapping's Brooklin, which OpenStreetMap files under Whitby; user, 2026-10-23)
    start, end = (_written_locality(x, hit, df) or loc for x, hit, loc in ((first, a, start), (last, b, end)))
    # ... and in a title listing the villages passed, one OpenStreetMap names in another script only (Κρυοπηγή: no
    # name in the hit) is new, as the title writes it, in a country the mapping writes no states for ("Kriopigi -
    # Polihrono - Hanioti - Pefkohori" in Halkidiki, kY0vVuN0Jmk; user, 2026-11-29). Not in any drive "from A to
    # B": of 12 reviewed such ends all were parts of a city or sights (Zvezdara, Kalenic in Belgrade; Possidi Beach)
    if new_ok:
        start, end = (loc or _written_new(x, hit, df, countries)
                      for x, hit, loc in ((first, a, start), (last, b, end)))
    return (a, start), (b, end)


def _written_new(name, hit, df, countries):
    """[name, None, country] for an OpenStreetMap hit with no Latin name and a point in a mapped country whose
    localities mostly have no states (Greece names two, for namesakes), else None."""
    if not hit or hit[0] or hit[4] is None or not (country := countries.get(hit[2])) \
            or df.loc[df['country'] == country, 'state'].notna().mean() > 0.5 \
            or not re.fullmatch(r"[^\W\d_][\w' .-]*", name):
        return None
    return [name.strip(), None, country]


def _written_locality(phrase, hit, df, km=15):
    """[locality, state, country] of the one mapping locality within km of a hit whose name the phrase is or begins
    with ("Brooklin Ontario"), else None."""
    if not (hit and phrase):
        return None
    key = _name_key(phrase)
    # .loc: an empty list of rows is no rows (df[[]] would be no columns: KeyError 'lat' with no mapping places in
    # reach, a batch with no country; 2026-11-28)
    rows = df.loc[[bool(n) and (key == n or key.startswith(n + ' ') or _same_name(loc, re.sub(r',.*', '', phrase)))
                   for n, loc in zip(df['locality'].map(_name_key), df['locality'])]]
    rows = rows.loc[[_km(hit[4], hit[5], float(la), float(lo)) <= km for la, lo in zip(rows['lat'], rows['lon'])]]
    if len(rows) != 1:
        return None
    r = rows.iloc[0]
    return [r['locality'], r['state'] if isinstance(r['state'], str) else None, r['country']]


def area_city(title, df, home=None, near=None):
    """[locality, state, country] of the city C of a drive "from A to B in C" when C is a city ("in the Bronx" is
    New York), else None (no such title, or C a county: "in Nassau")."""
    area = DRIVE_AREA.search(title or '')
    if not area or all(w.lower() in NOT_PLACE for w in area.group(1).split()):  # "in the Rain" (dsNhjy5PZqI)
        return None
    countries = {common.get_iso2_country_code(common.correct_country(c)): c for c in df['country'].dropna().unique()}
    countries.pop(None, None)
    codes = tuple(sorted(countries))
    state = [n.title() for n in add_video.US_STATE_CODES if re.search(rf'\b{re.escape(n)}\b', title, re.I)]
    # with the region the title writes after it when no US state: "en Carolina,Puerto Rico" looked up alone, with
    # neither end found to search near, was a Carolina in Italy (kzMBsiZY_cQ; 2026-10-15)
    region = (area.group(2) or '').strip()
    q = area.group(1) + (f', {state[0]}' if len(state) == 1 else f', {region}' if region else '')
    near = near or ((home[3], home[4]) if home else None)
    hit = _osm_place(q, codes, near, 60) or _osm_place('the ' + q, codes, near, 60)
    if not hit and near and (far := _osm_place(q, codes)) and far[6] >= MAJOR_PLACE:
        hit = far  # the ends were namesakes far from it (see drive_ends: "… in Manhattan, New York")
    if hit and hit[0] and not re.search(r'\bCounty$', hit[0]):
        city = _hit_locality(hit, df, countries)
        # a start of that name inside C is part of it: "from Jamaica to Kew Gardens in Queens, New York" starts in
        # Queens' Jamaica, not the Jamaica Avenue of Wantagh (user, 2026-10-14: KJvEOnBJUHs had no locality)
        m = next((m for r in FROM_TO if (m := r.search(english_states(title)))), None)
        if m and (inside := _osm_place(m.group(1).strip(), codes, hit[4:6], 20)) \
                and _hit_locality(inside, df, countries) == city:
            return city
        # the start is a town of its own next to C ("from Alexandria to the Pentagon in Arlington"): not all in C;
        # a far start is a namesake of a place in C (Longwood upstate for the one in the Bronx)
        a, start = (drive_ends(title, df, home) or ((None, None),))[0]
        if a and start and start != city and _km(a[4], a[5], hit[4], hit[5]) <= METRO_KM:
            return None
        return city
    return None


def _generic_end(name):
    """Whether a drive's end names no town: "Downtown", a street ("Eastern Ave to Rainbow Blvd"), a county or an
    airport, or no end at all ("Scenic Drive to Pine Mountain Club", "Visit to Khor Fakkan"; user, 2026-10-17)."""
    name = re.sub(r',.*', '', name.strip())
    return (_name_key(name) in GENERIC_ENDS or bool(CITY_HEART.fullmatch(name))
            or bool(re.search(r'\b(?:ave(?:nue)?|blvd|boulevard|st|street|rd|road|drive|dr|lane|way|county'
                              r'|airport)\.?$', name, re.I))
            or bool(re.match(r'(?:downtown|scenic|visit|flying|sunny|sunset|night|morning)\b', name, re.I)))


# a title listing the drive's stops: "Czech Roads (167.) Veleslavín - Dejvice - Holešovice - Líbeznice - Kostelec nad
# Labem" (duen969; user, 2026-10-19: Lm_iKofJeZg, mbmIaHfiARc "Kostelec na Labem - ... - Libeň" was Vimy, France):
# three or more places joined by dashes, a town's name with its "nad", "am", "de" and the like
_LIST_WORD = r"[A-ZÀ-ÞŁŚŻŹĆŃČŘŠŽĚŮ][\w'’.]*"
_LIST_PLACE = (rf"{_LIST_WORD}(?:\s+(?:nad|na|pod|u|am|an|der|de|del|la|le|sur|sous|en|im|bei|ob)\s+{_LIST_WORD}"
               rf"|\s+{_LIST_WORD}){{0,3}}")
PLACE_LIST = re.compile(rf"{_LIST_PLACE}(?:\s+[-–—]\s+{_LIST_PLACE}){{2,}}")
# ... or by commas right after a drive word: "DRIVE TOUR - Struga, Ohrid, Resen (Macedonia 2026)" (jWOoMKaKimM;
# user, 2026-11-06)
COMMA_LIST = re.compile(rf"(?i:\b(?:drive|driving|road ?trip|drive tour|driving tour)\b)\s*[-–—:|]?\s*"
                        rf"({_LIST_PLACE}(?:\s*,\s*{_LIST_PLACE}){{2,}})")


def place_list(title):
    """[places] a title lists as a drive's stops (PLACE_LIST), else None: no season, word or country among them."""
    if m := PLACE_LIST.search(title or ''):
        items = [x.strip() for x in re.split(r'\s+[-–—]\s+', m.group(0))]
    elif m := COMMA_LIST.search(title or ''):
        items = [x.strip() for x in m.group(1).split(',')]
    else:
        return None
    # a region or country is no stop ("Omaha - Nebraska - USA"), a code no place ("Tijuana - Oaxaca - VOI3140")
    items = [x for x in items if _name_key(x) not in _region_and_country_keys()]
    # (nor a street or a state's code: "Ft. Crook RD, Bellevue, NE, 13 St" in Omaha)
    if len(items) < 3 or any(re.search(r'\d', x) or ordinary(x.split()[0]) or x in add_video.US_STATE_CODES.values()
                             or {w.lower().rstrip('.') for w in x.split()} & STREET_WORDS for x in items):
        return None
    return items


@lru_cache(maxsize=None)
def _region_and_country_keys():
    """_name_key of every country (and its everyday names) and every country's subdivisions, but those that are
    towns (town_subdivision: North Macedonia's municipalities Struga, Ohrid, Resen; jWOoMKaKimM, 2026-11-06)."""
    return ({_name_key(c) for c in COUNTRIES} | {_name_key(c) for c in COUNTRY_ALIASES} | {'usa', 'uae', 'uk'}
            | {_name_key(sub.name) for sub in pycountry.subdivisions if not town_subdivision(sub)})


_DASH_WORD = r"[A-ZÀ-ÞŁŚŻŹĆŃČŘŠŽĚŮ][a-zà-ÿąćęłńóśźżčďěňřšťůž'’-]+"
# (the picture's size between: "Bucuresti - Mihailesti 4K Drive Via Noua Autostrada A0", G6DHLdr6Ssk; user,
# 2026-11-05)
DASH_DRIVE = re.compile(rf"\s*({_DASH_WORD}(?: {_DASH_WORD}){{0,2}})\s+[-–—]\s+({_DASH_WORD}(?: {_DASH_WORD}){{0,2}})"
                        r"\s+(?i:(?:[48]K|U?HD|HDR|\d{3,4}p|\d{2,3} ?fps)\s+){0,3}"
                        r"(?i:(?:virtual\s+|real[- ]time\s+)?(?:drive|driving|road ?trip|cruise))\b")
DASH_NOT_PLACE = NOT_PLACE | STREET_WORDS | {'day', 'time', 'lapse', 'sunny', 'world', 'county', 'highway', 'freeway',
                                             'motorway', 'raw', 'uncut', 'pov', 'boulevard', 'city', 'town', 'into',
                                             'to', 'from', 'via'}
_PAIR_NAME = rf"{_DASH_WORD}(?: (?:(?:aan|op|den|de) )*{_DASH_WORD})*"
BARE_PAIR = re.compile(rf"\s*({_PAIR_NAME})(?:\s+[-–—]\s*|\s*[-–—]\s+|[-–—](?=[^_]*_\d))({_PAIR_NAME})"
                       r"(?:\s*\([^)]*\))?(?:\s*$|\.(?:\s|$)|[_ ]\d{6,8}(?:_\d+)?(?:\.\w+)?$|\s+\d{4}$|\s+(?=[a-z])"
                       # ... or a day's date with dots: "Pernik - Sofia 9.12.2025" (see drive_title)
                       r"|\s*\d{1,2}\.\d{1,2}\.\d{2,4}\.?\s*$)")
DOTTED_DATE = re.compile(r'\b\d{1,2}\.\d{1,2}\.\d{2,4}\b')  # "9.12.2025" (see drive_title)
# ... with the country and a note after commas: "Tivat - Budva, Crna Gora, magistralni put, avgust 2025." (yIxjay8WbXM)
PAIR_COUNTRY = re.compile(rf"\s*({_PAIR_NAME})\s+[-–—]\s+({_PAIR_NAME}),\s*([^,.|]+?)\s*(?:[,.|]|$)")
UNDERSCORE_PAIR = re.compile(r"([A-ZÀ-Þ][a-zà-ÿ][^\W_]*)_([A-ZÀ-Þ][a-zà-ÿ][^\W_]*)")
PART_OF_TOWN = {'north', 'south', 'east', 'west', 'noord', 'zuid', 'oost', 'nord', 'süd', 'sud', 'ost', 'centrum',
                'centre', 'center', 'zentrum', 'centro', 'downtown', 'uptown', 'midtown'}
MONTH_WORD = re.compile(r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\b", re.IGNORECASE)
ROAD_PAIR = re.compile(rf"({_DASH_WORD}(?: {_DASH_WORD}){{0,2}})\s*[-–—]\s*([A-Z]{{1,2}}-?\d{{1,4}})\s*[-–—]\s*"
                       rf"({_DASH_WORD}(?: {_DASH_WORD}){{0,2}})\b")
DRIVE_LINES = 10  # a description's first lines that may name the drive
# ... in a line of its own that is only that: "Location: Minokamo to Yaotsu,Gifu,Japan" (a sentence like "Take a ride
# down International Drive to ..." or "Make a one time donation" is none)
_DESC_PLACE = rf"[{CAPITALS}][\w'’.-]*(?: [{CAPITALS}][\w'’.-]*){{0,3}}"
DESC_DRIVE = re.compile(rf"(?:📍\s*)?(?i:(?:location|route|drive|driving|road ?trip)\s*:?\s*)?(?i:from\s+)?"
                        rf"({_DESC_PLACE})(\s*\([^)]*\))?\s+(?:(?i:to)|→|->|➡\ufe0f?)\s+"
                        rf"({_DESC_PLACE})(\s*\([^)]*\))?\s*(,.*)?$")
# ... and a sentence of a drive that goes on about the day (6uh2TzBh3f0: "Driving from Aurora to Boulder Colorado on
# New Year day"; user, 2026-10-28): only after a drive word, not "Steph Curry to LeBron James with ..."
DESC_DRIVE_ON = re.compile(rf"(?i:(?:drive|driving|road ?trip)\s+from)\s+({_DESC_PLACE})(\s*\([^)]*\))?\s+"
                           rf"(?i:to)\s+"
                           rf"({_DESC_PLACE})(\s*\([^)]*\))?\s*(,[^,]*?)?"
                           r"\s+(?i:on|during|at|for|with|after|before)\s.*$")


def _no_emoji(text):
    """text with its emoji, flags and pictographs (with the joiners and variation selectors between them) as the
    bars that part a title's pieces: "🚗 TĂLMACIU to CISNĂDIOARA 🇷🇴 | Rural" is "TĂLMACIU to CISNĂDIOARA | Rural"."""
    kinds = [unicodedata.category(c) for c in text]
    out = ''.join(' | ' if k in ('So', 'Sk', 'Cs', 'Co') else '' if k == 'Cf' or 0xFE00 <= ord(c) <= 0xFE0F else c
                  for c, k in zip(text, kinds))
    out = re.sub(r'\s*\|(?:\s*\|)+', ' |', re.sub(r'\s+', ' ', out))
    return out.strip(' |')


# the places a drive passes, after "via" anywhere in its title: "| Rural Transylvania via Sadu & Cisnădie (POV)"
# (fw3zM-XDdkM; user, 2026-10-23: Cisnădie, the bigger town near the end, was left to the reviewer); roads ("via
# I-11, 215 & I-15") are none
_VIA_PLACE = r"[A-ZÀ-ÞŁŚŻŹĆŃČŘŠŽĚŮ][\w'’.-]*(?: [A-ZÀ-ÞŁŚŻŹĆŃČŘŠŽĚŮ][\w'’.-]*){0,2}"
TITLE_VIA = re.compile(rf"\bvia\s+({_VIA_PLACE}(?:\s*(?:,|&|\band\b)\s*{_VIA_PLACE})*)")


def title_via(title):
    """[places] a drive's title names after "via", in order, else []: no road, number, region or ordinary word."""
    names = [x.strip() for m in TITLE_VIA.finditer(_no_emoji(title or ''))
             for x in re.split(r'\s*(?:,|&|\band\b)\s*', m.group(1)) if x.strip()]
    if any(re.search(r'\d', x) or ROAD.search(x) or ordinary(x.split()[0]) or _name_key(x) in
           _region_and_country_keys() for x in names):
        return []
    return names


# a series' title that ends in its drive's two towns after a drive word and the country's name: "01186 Bulgaria Road
# Trip България Гложене - Алтимир", "… България Разград   Струйно", "… България Пробуда Разград" (3JKDClTIWuc; user,
# 2026-10-25: a drive between two localities; the reviewer set both towns in 14 of the channel's videos)
TAIL_PAIR = re.compile(r"(?i:road ?trip|drive|driving)\s+(.+?)\s*$")
VILLAGE_MARK = re.compile(r"(?<!\S)(?:с|гр|село|град)\.?\s+(?=\w)")  # "с  Сопот": the village of Sopot


JOINING_WORDS = {'to', 'from', 'and', 'via', 'the', 'in', 'of', 'nach', 'von', 'und', 'до', 'от', 'и'}


def _mapping_keys():
    """The mapping's locality names as _name_key gives them, read again when the mapping changes."""
    return _mapping_keys_at(os.path.getmtime(add_video.FILE_PATH) if os.path.exists(add_video.FILE_PATH) else 0)


@lru_cache(maxsize=2)
def _mapping_keys_at(_mtime):
    return frozenset(_name_key(x) for x in add_video.load_csv(add_video.FILE_PATH)['locality'].dropna())


# a title opening with two localities of the mapping: "SARANDE - KSAMIL 🇦🇱 Driving Real-Time" (rRi4osOo4JA,
# albertvideomaker: proposed as Sarandë all through; user, 2026-11-30: "drive between 2 towns in title"). Of 76
# reviewed titles opening "A - B" only 7 were reviewed in both (the rest streets, districts, "Poland - Driving"); of
# the 9 whose A and B are localities of the mapping more than HEAD_PAIR_KM apart all were drives between towns (5
# approved in both, 4 in one or along the way)
HEAD_PAIR = re.compile(r"^([A-ZÀ-ÞĀ-Ž][\w'’.-]*(?: [A-ZÀ-ÞĀ-Ž][\w'’.-]*){0,2})\s[-–—]\s"
                       r"([A-ZÀ-ÞĀ-Ž][\w'’.-]*(?: [A-ZÀ-ÞĀ-Ž][\w'’.-]*){0,2})"
                       r"\s*(?:[\U0001F1E6-\U0001F1FF]|\||$|[-–—]\s)")
HEAD_PAIR_KM = 3


def head_pair(title):
    """(A, B) of a title opening "A - B" (HEAD_PAIR) when both are localities of the mapping more than HEAD_PAIR_KM
    apart, else None."""
    if not (m := HEAD_PAIR.search(title or '')) or not os.path.exists(add_video.FILE_PATH):
        return None
    names = _localities_by_name(os.stat(add_video.FILE_PATH).st_mtime_ns)
    a, b = (names.get(_name_key(x)) or [] for x in m.groups())
    if any(_km(float(x[1]), float(x[2]), float(y[1]), float(y[2])) > HEAD_PAIR_KM for x in a for y in b):
        return m.groups()
    return None


def tail_pair(title):
    """(A, B) of a title ending in a drive word, the country's name and two towns, parted by a dash or several
    spaces, or two one-word names; else None."""
    m = TAIL_PAIR.search(title or '')
    if not m:
        return None
    words = VILLAGE_MARK.sub('', m[1]).split(' ')
    country = 0  # the country's name first, in English or in the title's language ("България")
    while country < len(words) and words[country] and (
            _name_key(words[country]) in _country_keys()
            or not words[country].isascii() and _name_key(english(words[country])) in _country_keys()):
        country += 1
    if not country:
        return None
    parts = [p.strip() for p in re.split(r'\s+[-–—]\s+|\s{2,}', ' '.join(words[country:]).strip())]
    if len(parts) == 1 and len(parts[0].split()) == 2:
        parts = parts[0].split()
    elif (len(parts) == 1 and 2 < len(parts[0].split()) <= 5
          and not {x.lower() for x in parts[0].split()} & JOINING_WORDS):
        # "Сопот Велико Търново": split where a half is a mapping locality
        w = parts[0].split()
        known = _mapping_keys()
        score = {k: sum(_name_key(_latin(' '.join(x))) in known for x in (w[:k], w[k:])) for k in range(1, len(w))}
        best = max(score.values(), default=0)
        if best and list(score.values()).count(best) == 1:
            k = max(score, key=score.get)
            parts = [' '.join(w[:k]), ' '.join(w[k:])]
    if len(parts) != 2 or not all(p[:1].isupper() and not ordinary(p.split()[0].lower()) for p in parts):
        return None
    return tuple(parts)


# a Google Maps route linked in a description: "📍 Route: https://maps.app.goo.gl/khBhsZZeLgrcGwtq8" goes to
# .../maps/dir/Johnstown Garden Centre, Johnstown, Naas, Co. Kildare/Donadea Forest Park, Donadea, .../@...
# (2k7ZlvIZJoA, ScenicIrelandDrives: "many videos in this batch are drives between towns"; user, 2026-10-26)
MAPS_LINK = re.compile(r'https?://(?:maps\.app\.goo\.gl/[\w-]+|goo\.gl/maps/[\w-]+'
                       r'|(?:www\.)?google\.[a-z.]+/maps/dir/\S+)')
MAPS_LINKS = os.path.join('_output', 'proposals', 'maps_links.json')  # short link -> where it goes, kept
MAPS_POI = re.compile(r'(?i)\b(?:centre|center|park|forest|station|garden|mall|hotel|airport|church|school|castle|'
                      r'beach|harbou?r|port|bridge|street|road|lane|avenue|car park|parking|shop|store|services|'
                      r'café|cafe|pub|restaurant|museum|stadium|university|college|hospital|market|plaza|square)\b')


def _maps_url(description):
    """Where the Google Maps link of a description goes (a short link followed once and kept), else None."""
    m = MAPS_LINK.search(description or '')
    if not m:
        return None
    url = m.group(0)
    if '/maps/dir/' not in url:
        try:
            with open(MAPS_LINKS) as f:
                known = json.load(f)
        except (OSError, ValueError):
            known = {}
        if url not in known:
            try:
                known[url] = requests.head(url, allow_redirects=False, timeout=15).headers.get('location', '')
            except requests.RequestException:
                return None
            with contextlib.suppress(OSError):
                with open(MAPS_LINKS + '.tmp', 'w') as f:
                    json.dump(known, f)
                os.replace(MAPS_LINKS + '.tmp', MAPS_LINKS)
        url = known[url]
    return url


def maps_stops(description):
    """The towns of the stops of a Google Maps route linked in a description, first to last ("Johnstown, Co.
    Kildare"): each stop's first part that names no business or sight, with its county; [] without such a link."""
    route = re.search(r'/maps/dir/(.+?)/@', _maps_url(description) or '')
    out = []
    for stop in (unquote(x.replace('+', ' ')) for x in (route.group(1).split('/') if route else []) if x):
        parts = [x.strip() for x in stop.split(',') if x.strip() and not re.search(r'\d', x)]
        county = next((x for x in parts if re.match(r'(?i)(?:co\.?|county) ', x)), None)
        towns = [x for x in parts if x != county and not MAPS_POI.search(x)]
        if towns:
            out.append(', '.join([towns[0]] + ([county] if county else [])))
    return out


def maps_points(description):
    """[(lat, lon)] of the stops of a Google Maps route linked in a description, first to last, when the link gives
    each one's point: written as "lat,lon", or in its data (!1d lon !2d lat, in the order of the stops given by name:
    ui_HRUu8IY0's "市営第二駐車場、〒390-1514 長野県松本市安曇", the car park at Sawando); [] otherwise."""
    url = _maps_url(description) or ''
    route = re.search(r'/maps/dir/(.+?)/@', url)
    if not route:
        return []
    data = [(float(la), float(lo)) for lo, la in re.findall(r'!1d(-?\d+\.\d+)!2d(-?\d+\.\d+)', url)]
    out = []
    for stop in (unquote(x.replace('+', ' ')) for x in route.group(1).split('/') if x):
        if m := re.fullmatch(r'\s*(-?\d{1,2}\.\d+)\s*,\s*(-?\d{1,3}\.\d+)\s*', stop):
            out.append((float(m.group(1)), float(m.group(2))))
        elif data:
            out.append(data.pop(0))
        else:
            return []
    return out if len(out) >= 2 and not data else []


# a description's drive with each end's region: "Driving in Switzerland, from Zug in the canton of Zug to Pfäffikon
# in the canton of Schwyz." (RJkHgoGnZbc of tvfjm; user, 2026-11-09: "route in description"): Pfäffikon, Schwyz is
# not the Pfäffikon in Zurich
_REGION_OF = r"\s+in the (?i:canton|county|province|region|state|district|department|prefecture) of\s+"
DESC_DRIVE_REGION = re.compile(rf"(?i:(?:drive|driving|road ?trip)\s+(?:in|through)\s+[^,]{{2,40}},\s*)?(?i:from)\s+"
                               rf"({_DESC_PLACE})(?:{_REGION_OF}({_DESC_PLACE}))?\s+(?i:to)\s+"
                               rf"({_DESC_PLACE})(?:{_REGION_OF}({_DESC_PLACE}))?[\s.!]*$")


HYPHEN_DRIVE = re.compile(rf"\s*({_DASH_WORD})-({_DASH_WORD})\s+(?i:(?:highway|motorway|autobahn|freeway|road|scenic|"
                          r"night|morning|evening|[48]K|U?HD)\s+){0,3}(?i:drive|driving|road ?trip|trip|cruise)\b")
BRACKET_PAIR = re.compile(rf"\(\s*({_DESC_PLACE})\s+(?:to|→|->)\s+({_DESC_PLACE})\s*\)")
# ... or after a series' numbered label: "Czech Republic (37.) - Chrudim - Hradec Králové" (oC7N3sD-fNY, IxiJmvgqMgM,
# duen969; user, 2026-11-24: proposed as Chrudim all through); a list of three or more is place_list's
SERIES_PAIR = re.compile(rf"^[^|–—]*?\(\s*\d+\s*\.?\s*\)\s*[-–—]\s*({_LIST_PLACE})\s+[-–—]\s+({_LIST_PLACE})\s*$")


TITLE_PARTS = re.compile(r'\s+[-–—|]\s+|,\s+|\s*\|\s*')  # a title's parts: between dashes, bars and commas


def drive_title(title, description):
    """What names a drive "from A to B": the title, else the first of the description's first DRIVE_LINES lines that
    does ("Location: Minokamo to Yaotsu,Gifu,Japan" under "Drive in Japan | Rain Sounds Therapy", qBRUPhoFeTQ;
    "Driving from Kani to Shintabisokobashi (Yaotsu),Gifu,Japan", UtxD2cN4iTo; user, 2026-10-19)."""
    title = title or ''
    if any(r.search(english_states(title)) for r in FROM_TO):
        return title
    # ... with its emoji and flags taken out: "🚗 TĂLMACIU to CISNĂDIOARA 🇷🇴 | Rural Transylvania" (fw3zM-XDdkM; user,
    # 2026-10-23: a drive between two towns, proposed as Tălmaciu all through)
    # ... whose ends are names, not words the bars now part ("Most Difficult Cities To Drive 🚗 In America")
    bare = _no_emoji(title)
    if bare != title and (m := next((m for r in FROM_TO if (m := r.search(english_states(bare)))), None)) \
            and not any(ordinary((m.group(i).split() or ['the'])[0]) for i in (1, 2)):
        return bare
    # ... or its English (njJZB0I801I: "od Sarajeva do Konjica - do Bradine autoputem"; user, 2026-10-22)
    # whose ends are still in the title as written ('Sara' in "Sarajeva"): a translated sentence fits the pattern too
    # ("Saying no is also a way to move forward")
    if (en := english(title)) and (m := next((m for r in FROM_TO if (m := r.search(english_states(en)))), None)) \
            and all((_name_key(m.group(i)).split() or [''])[0][:4] in _name_key(title) for i in (1, 2)):
        return en
    # ... or of a part of it, when English words elsewhere make the whole read as English: "UDHETIM NE VOSKOPOJEN
    # TURISTIKE - DRIVING REAL-TIME, Udhetimi ne kohe reale nga Korca ne Voskopoje" (2XkHEC9zqPI; user, 2026-11-29)
    for part in [] if en else [x for x in TITLE_PARTS.split(title) if len(x.split()) >= 3]:
        en_part = english(part)
        m = next((m for r in FROM_TO if (m := r.search(english_states(en_part)))), None) if en_part else None
        if m and all((_name_key(m.group(i)).split() or [''])[0][:4] in _name_key(part) for i in (1, 2)):
            return en_part
    # ... or in brackets after a drive word: "Driving in Switzerland (Tiefencastel to Bivio) 4K" (9L0jYB-s5sw; user,
    # 2026-11-12), "German Alps Road Trip (Eibsee to Munich)"; not a dash ("(Aruarian Dance - Nujabes)": a song)
    if (m := BRACKET_PAIR.search(title)) and DRIVE_TITLE.search(title) \
            and not any(ordinary(x.split()[0].lower()) for x in m.groups()):
        return f'from {m[1]} to {m[2]}'
    if stops := place_list(title):  # the first stop to the last (drive_via: the ones between)
        return f'from {stops[0]} to {stops[-1]}'
    if (m := SERIES_PAIR.search(title)) and not any(ordinary(x.split()[0]) for x in (m[1], m[2])):
        return f'from {m[1]} to {m[2]}'
    # "Grevenmacher  - Trier VIRTUAL DRIVE 4K" (iTzKa42lapA; user, 2026-10-19): two places, no common word in either
    # ("Sunny Day - Time Lapse Driving" is none), then a drive word
    if (m := DASH_DRIVE.match(title)) and not {w.lower() for w in f'{m[1]} {m[2]}'.split()} & DASH_NOT_PLACE:
        return f'from {m[1]} to {m[2]}'
    # ... also joined by a bare hyphen when both are towns of the mapping and the two together are none: "Berlin-
    # Dortmund Highway Drive" (fQ_a9o9YYe0; user, 2026-11-12: proposed as Berlin all through), not "Konongo-Odumase"
    if (m := HYPHEN_DRIVE.match(title)) and m[1].lower() in _all_mapping_names() \
            and m[2].lower() in _all_mapping_names() and f'{m[1]}-{m[2]}'.lower() not in _all_mapping_names():
        return f'from {m[1]} to {m[2]}'
    # ... or a title of just the two places, maybe with a note in brackets, a date or a sentence in lower case after:
    # "Uithoorn -  Amstelveen (lente)", "Ouderkerk - Amstelveen 20250818_201622" (JbFj1hxCmHk, robertlogger; user,
    # 2026-11-03: of 14 such reviewed titles naming two towns, all were set to both)
    # ... also one part of a title split at bars: "Перник - София (Интер Експо Център) 9.12.2025 | Pernik - Sofia
    # 9.12.2025" (D99O0Ax-1pM, thedrivingzone_v4i; user, 2026-12-07: "drive between 2 towns, with highway stretch in
    # the middle", proposed as Sofia all through)
    for part in [title] + (re.split(r'\s*\|\s*', title) if '|' in title else []):
        m = BARE_PAIR.match(part)
        # (a part needs a day's date after it, not in brackets: "Omaha - Nebraska | USA" and streets of a city,
        # "Prelungirea Ghencea - Bulevardul Ghencea | Bucuresti", have none; nor countries, "Bulgaria - Greece")
        if m and part != title and (any(title_countries(x) for x in (m[1], m[2]))
                                    or not DOTTED_DATE.search(re.sub(r'\([^)]*\)', ' ', part[m.end(2):]))):
            continue
        if m and not {w.lower() for w in f'{m[1]} {m[2]}'.split()} & DASH_NOT_PLACE \
                and not MONTH_WORD.search(f'{m[1]} {m[2]}') and not any(ordinary(x.split()[0]) for x in (m[1], m[2])) \
                and not {m[1].lower(), m[2].lower()} & PART_OF_TOWN:  # "Amstelveen Westwijk - Zuid": no Amsterdam-Zuid
            return f'from {m[1]} to {m[2]}'
    # ... or followed by the country it is in, then words of the drive: "Budva - Sveti Stefan, Crna Gora, vožnja
    # automobilom, avgust 2025." (njhaZYFqPPQ, yIxjay8WbXM; user, 2026-12-03: "drive between 2 localities in title",
    # proposed as one). Of 8 reviewed such titles, both towns were approved in 5, one of them in 2
    if (m := PAIR_COUNTRY.match(title)) and len(m[3].split()) <= 3 and title_countries(m[3]) \
            and not {w.lower() for w in f'{m[1]} {m[2]}'.split()} & DASH_NOT_PLACE \
            and not MONTH_WORD.search(f'{m[1]} {m[2]}') and not any(ordinary(x.split()[0]) for x in (m[1], m[2])) \
            and not {m[1].lower(), m[2].lower()} & PART_OF_TOWN:
        return f'from {m[1]} to {m[2]}, {m[3]}'
    # ... or as a file's name: "Alkmaar_Bergen" (vWeITDWfXNA; user, 2026-11-04: Bergen, NH, not Norway),
    # "DenHaag_Alkmaar" (reviewed as both)
    if m := UNDERSCORE_PAIR.fullmatch(title):
        return 'from {} to {}'.format(*(re.sub(r'(?<=[a-zà-ÿ])(?=[A-ZÀ-Þ])', ' ', x) for x in m.groups()))
    # "Manchester-M62-Leeds" (J7_Pm8ec-28; user, 2026-10-19): two places with the road between them
    if (m := ROAD_PAIR.search(title)) and not {w.lower() for w in f'{m[1]} {m[3]}'.split()} & DASH_NOT_PLACE:
        return f'from {m[1]} to {m[3]} via {m[2]}'
    if pair := tail_pair(title) or head_pair(title):
        return f'from {pair[0]} to {pair[1]}'
    if len(stops := maps_stops(description)) >= 2:  # a route on Google Maps linked in the description
        return f'from {stops[0]} to {stops[-1]}'
    for line in (description or '').splitlines()[:DRIVE_LINES]:
        if len(line) <= 150 and (m := DESC_DRIVE_REGION.match(line.strip())) and (m.group(2) or m.group(4)) \
                and not ordinary(m.group(1).split()[0]) and not ordinary(m.group(3).split()[0]):
            return 'from {} to {}'.format(*(f'{p}, {r}'.rstrip('.') if r else p.rstrip('.')
                                            for p, r in ((m[1], m[2]), (m[3], m[4]))))
        if (len(line) <= 150 and (m := DESC_DRIVE.match(line.strip()) or DESC_DRIVE_ON.match(line.strip()))
                and not ordinary(m.group(1).split()[0]) and not ordinary(m.group(3).split()[0])):  # "Welcome to"
            return f'from {m.group(1)}{m.group(2) or ""} to {m.group(3)}{m.group(4) or ""}{m.group(5) or ""}'
    return title


def screen_drive(sig_path):
    """'from A to B' of a drive a label in the video's opening names, else None: "BULGARIA | DRIVING FROM | SLIVEN TO
    STARA ZAGORA | 27.08.2022" under "Scenic Drive - Stara Zagora 4K - Bulgaria" (qfGt5NKKF5M; user, 2026-11-09:
    "description of drive between 2 towns as label at start"); a date after it is no part of its end."""
    try:
        with np.load(sig_path) as z:
            texts = json.loads(str(z['screen_text'])) if 'screen_text' in z.files else {}
    except (OSError, ValueError):
        return None
    for t in sorted(texts, key=float):
        line = english_states(' '.join(texts[t]))
        if (m := next((m for r in FROM_TO if (m := r.search(line))), None)):
            a, b = (re.sub(r'(?:\s+[\d.:/-]+)+$', '', x.strip()) for x in m.groups()[:2])
            # (names of up to 4 words, as OCR reads a clean label: not a sentence or garbled text)
            if all(re.fullmatch(r"[A-ZÀ-Þ][^\W\d_]+(?:[ '’.-]+[A-ZÀ-Þ][^\W\d_]+){0,3}", x)
                   and not ordinary(x.split()[0].lower()) for x in (a, b)):
                return f'from {a} to {b}'
    return None


def multi_city(meta, df, home=None):
    """Why a video, by its title or chapters, drives through more than one locality, else None: a drive from one
    town to another, to or away from a town, or chapters naming two or more localities (user, 2026-10-13: single
    cities first, these after everything else)."""
    title = drive_title(meta.get('title'), meta.get('description'))
    if between_towns(title, df, home):
        return 'a drive from one town to another'
    # ... also with one end not found: held back is only later, not left out (wfq-d9YMXgI "Mzuzu to Nkhatabay",
    # LQzb0YUdzJs "Karonga to Chiweta"; user, 2026-10-16); not when the missing end names no place ("to Downtown")
    ends = drive_ends(title, df, home)
    m = next((m for r in FROM_TO if (m := r.search(english_states(title)))), None)
    # ... or two places of their own a small one of which counts for its neighbour in the mapping ("Drive Wąchock
    # – Starachowice", 3Xg0vN2LqKo: both Starachowice; user, 2026-10-16)
    (a, _), (b, _) = ends if ends else ((None, None), (None, None))
    if a and b and a[0] and b[0] and _name_key(a[0]) != _name_key(b[0]) and _km(a[4], a[5], b[4], b[5]) > 3 \
            and not area_city(title, df, home):
        return 'a drive from one town to another'
    if ends and m and sum(bool(loc) for _, loc in ends) == 1 and not area_city(title, df, home) \
            and not any(_generic_end(x) for x in m.groups()):
        return 'a drive from one town to another (one end not found)'
    if (loc := _title_locality(title, df)) and (role := title_role(title, loc)):
        return f"a drive {'to' if role == 'end' else 'away from'} {loc[0]}"
    # with the title's: "Pacific Coast in Los Angeles" whose chapters reach Malibu (5Du7Q0t-8Ns)
    named = {tuple(x) for _, _, x in chapter_localities(video_chapters(meta), df)}
    named |= {tuple(loc)} if loc else set()
    if len(named) >= 2:
        return f'its chapters name {len(named)} localities ({", ".join(sorted(n[0] for n in named))})'
    # ... or, the title naming no town at all, its description's first line two near each other: "rijden tijdens
    # winterse omstandigheden, Geldrop en Rotterdam A16" under "Rijden in winterse omstandigheden" (YYips8VL7Vg;
    # user, 2026-11-04); a title naming one is there ("Shoham • ... near Ben Gurion Airport" whose description names
    # Tel Aviv and Jerusalem: 3 of 6 reviewed such videos were set to the title's town alone)
    if not loc and not names_any_locality(meta.get('title'), df) \
            and (two := description_pair((meta.get('description') or '').strip().split('\n')[0], df)) \
            and not names_town(meta.get('title'), _iso2(two[0][2])):
        return f'its description names {two[0][0]} and {two[1][0]}'
    return None


def names_town(title, code):
    """Whether a run of capitalised words of a title is a town, city or village of that name in OpenStreetMap, in
    the country of that ISO code."""
    runs = re.findall(r"[A-ZÀ-Þ][\w'’-]*(?: [A-ZÀ-Þ][\w'’-]*){0,2}", title or '')
    return any((hit := _osm_place(run, (code,))) and hit[7] in ('city', 'town', 'village') and hit[0]
               and _name_key(hit[0]) == _name_key(run) for run in runs if not ordinary(run.split()[0]))


def names_any_locality(title, df):
    """Whether a title has a mapping locality's name (over 3 letters) as one to three of its words."""
    words = re.findall(r"[^\W\d_][\w'’-]*", (title or '').lower())
    names = set(df['locality'].dropna().astype(str).str.lower())
    return any(len(g) > 3 and g in names for k in (1, 2, 3) for i in range(len(words) - k + 1)
               if (g := ' '.join(words[i:i + k])))


# (a second word of letters only: "Den Haag", not the road of "Rotterdam A16")
_PAIR_TOWN = r"[A-ZÀ-Þ][\w'’.-]+(?: [A-ZÀ-Þ][a-zà-ÿ'’-]+)?"
DESC_PAIR = re.compile(rf"(?<![\w'’.-])({_PAIR_TOWN})\s+(?:and|en|und|et|e|y|i|og|och|&)\s+({_PAIR_TOWN})(?![\w'’-])")


def description_pair(line, df):
    """The two mapping localities a line names as "A and B" (in any of DESC_PAIR's languages), in one country and
    within PAIR_KM of each other, else None."""
    for m in DESC_PAIR.finditer(line or ''):
        locs = []
        for name in m.groups():
            rows = df[df['locality'] == name]
            if len(rows) != 1:  # none, or namesakes: which is meant is not known
                break
            locs.append(rows.iloc[0])
        else:
            a, b = locs
            if a['country'] == b['country'] and _km(a['lat'], a['lon'], b['lat'], b['lon']) <= PAIR_KM:
                return [[r['locality'], r['state'] if isinstance(r['state'], str) else None, r['country']]
                        for r in locs]
    return None


def between_towns(title, df, home=None):
    """Whether a title is a drive from one locality to another: "from A to B" with A and B found in different
    localities. A drive whose end is not found is kept for the reviewer (left out, it would never come back)."""
    ends = drive_ends(title, df, home)
    if not ends:
        return False
    (a, start), (b, end) = ends
    # "from Longwood to West Farms in the Bronx": all in that city, unless it is a county ("in Nassau")
    if area_city(title, df, home, (b or a)[4:6] if (b or a) else None):
        return False
    return bool(start and end and start != end)


def _along(path, n):
    """n + 1 points spread evenly by distance along a path [(lat, lon)]."""
    p = np.asarray(path, float)
    d = np.r_[0, np.cumsum([_km(*a, *b) for a, b in zip(p, p[1:])])]
    return [tuple(p[min(int(np.searchsorted(d, f)), len(p) - 1)]) for f in np.linspace(0, d[-1], n + 1)]


def route_localities(title, df, home=None, max_km=None, map_path=None, via_names=None, stop_names=None,
                     link_points=None):
    """([(share of the drive where it starts, where it ends, locality)], the route for a map) along the car route
    of a drive "from A to B" through two different towns, else ([], None). The towns on the way are looked up on
    OpenStreetMap every 1/ROUTE_SAMPLES of the driving time, so the borders are an estimate that assumes the video
    follows that route at an even pace. max_km: A and B are at most this far apart (as the crow flies); farther
    means one of them is a namesake (Bear Creek near Baltimore for Bear Creek Village, PA). map_path: the route a
    map in the video shows (map_route): followed instead of the fastest one, its ends A and B when the title's are
    not found (OkEXG95VyKk: Newport to Manhattan, from a channel whose home is Cusco). via_names: the stops a title
    lists (place_list), whose first and last stand in for A and B when those are not found; stop_names: places the
    route only passes (title_via). link_points: [(lat, lon)] of the stops of the Google Maps route the description
    links (maps_points): its first and last are A and B where those are not found or far from them."""
    ends = drive_ends(title, df, home, new_ok=bool(via_names))
    if not ends and not map_path and not link_points:
        return [], None
    m_ends = next((m for r in FROM_TO if (m := r.search(english_states(title or '')))), None)
    # (as a name is written: "MANDRIA VILLAGE" is Mandria)
    named_ends = ([re.sub(r'\s*\([^)]*\)', '', x).strip(' !?.') for x in m_ends.groups()[:2]] if m_ends
                  else [None, None])
    named_ends = [plain_place(x) if x and x.isupper() else x for x in named_ends]
    own_ends = [None, None]  # (lat, lon) of an end that is a locality of its own at the linked route's point
    (a, start), (b, end) = ends or ((None, None), (None, None))
    countries = {common.get_iso2_country_code(common.correct_country(c)): c for c in df['country'].dropna().unique()}
    countries.pop(None, None)
    if map_path:
        if a and b and _km(*map_path[0], *a[4:6]) > _km(*map_path[0], *b[4:6]):
            map_path = map_path[::-1]  # drawn from B to A
        for i, (lat, lon) in ((0, map_path[0]), (1, map_path[-1])):
            if not (start, end)[i] and (h := _osm_reverse(round(lat, 4), round(lon, 4))):
                hit = (*h[:4], lat, lon, 0.0, h[4])
                loc = _hit_locality(h, df, countries, (lat, lon))
                a, start = (hit, loc) if i == 0 else (a, start)
                b, end = (hit, loc) if i == 1 else (b, end)
        max_km = None  # the map's own route: no namesake far off
    # the route the description links: its ends are where the drive starts and ends, whatever the title's names are
    # to OpenStreetMap (ui_HRUu8IY0, "from Matsumoto to Sawando" by a channel from Norway: Matsumoto was looked for
    # near Norway, and Sawando, a car park and a hot spring in Matsumoto, is no place there; user, 2026-10-28); a town
    # the title names found near such an end keeps its name
    elif link_points:
        for i, (lat, lon) in ((0, link_points[0]), (1, link_points[-1])):
            hit = (a, b)[i]
            if hit and _km(lat, lon, hit[4], hit[5]) <= LINK_END_KM:  # the town found, from the route's own point
                a, b = ((*hit[:4], lat, lon, *hit[6:]), b) if i == 0 else (a, (*hit[:4], lat, lon, *hit[6:]))
            elif h := _osm_reverse(round(lat, 4), round(lon, 4)):
                hit, loc = (*h[:4], lat, lon, 0.0, h[4]), _hit_locality(h, df, countries, (lat, lon))
                # ... and the end the title names there is a place of its own where OpenStreetMap has only things
                # named after it (Sawando: its bus terminal, bridge and hot spring in Matsumoto; user, 2026-10-28:
                # "Sawando can be locality"), placed at the route's point
                name = named_ends[i]
                pad = OWN_END_KM / 111
                if (loc and name and re.fullmatch(r"[A-Z][\w'’-]*(?: [A-Z][\w'’-]*){0,2}", name)
                        and not MAPS_POI.search(name) and not NOT_LOCALITY_END.search(name) and not _town_at(lat, lon)
                        and _name_key(name) != _name_key(loc[0])
                        and _feature_near(name, (round(lat - pad, 3), round(lon - 1.5 * pad, 3), round(lat + pad, 3),
                                                 round(lon + 1.5 * pad, 3)))):
                    hit, loc = (name, *hit[1:]), [name, loc[1], loc[2]]
                    own_ends[i] = (lat, lon)
                a, start = (hit, loc) if i == 0 else (a, start)
                b, end = (hit, loc) if i == 1 else (b, end)
            # ... and an end inside a town (GeoNames, as _urban) is that town, whatever the title or OpenStreetMap
            # call the spot: Strandhill, not its parish Killaspugbrone (ko9x6g6WNXo); Dublin, not its suburb Kylemore
            # (9sW-0N4km08), as reviewed; Sawando, out of Matsumoto's streets, stays a place of its own
            loc, hit = (start, end)[i], (a, b)[i]
            where = loc[2] if loc else countries.get(hit[2]) if hit else None
            if (where and not own_ends[i] and (town := _town_at(lat, lon))
                    and _name_key(town) != _name_key((loc or hit)[0])):
                rows = df[(df['country'] == where) & (df['locality'].map(_name_key) == _name_key(town))]
                # ... a new one with its state, as the route's other points get theirs: Arambol from the point OSM
                # has no town at came without its state, next to the Arambol, GA of the points after it
                # (cU9tr6GwbTI; user, 2026-11-16)
                loc = ([rows.iloc[0]['locality'], rows.iloc[0]['state'] if isinstance(rows.iloc[0]['state'], str)
                        else None, where] if len(rows) else
                       [re.sub(r' City$', '', town), loc[1] if loc else _new_state(hit, df, where, (lat, lon)), where])
                hit = (loc[0], *hit[1:])
                a, start = (hit, loc) if i == 0 else (a, start)
                b, end = (hit, loc) if i == 1 else (b, end)
        max_km = None
    if city := area_city(title, df, home, (b or a)[4:6] if (b or a) else None):
        return [(0.0, 1.0, city)], None  # "… in the Bronx": all in New York, no route (upstate has a Longwood too)
    # a listed stop OpenStreetMap does not find ("Kostelec na Labem", mbmIaHfiARc): the drive from the next one
    vias = list(via_names or [])
    while vias and not (a and start):
        if h := _osm_place(vias.pop(0), tuple(sorted(countries))):
            a, start = h, _hit_locality(h, df, countries)
    while vias and not (b and end):
        if h := _osm_place(vias.pop(), tuple(sorted(countries))):
            b, end = h, _hit_locality(h, df, countries)
    via_names = vias + list(stop_names or [])
    # ... unless both are localities of the mapping in one country, near each other: no namesake, the video is cut
    # or sped up (At7MojYCb0I: 115 km from Alanya to Antalya in 46 min with two cuts; user, 2026-10-29: the drive
    # starts in Alanya)
    pair = (start and end and start[2] == end[2] and _km(a[4], a[5], b[4], b[5]) <= PAIR_KM
            and all(add_video.get_existing_locality_row(df, *x)[1] is not None for x in (start, end)))
    if not (start and end) or max_km and _km(a[4], a[5], b[4], b[5]) > max_km and not pair:
        return [], None
    # a drive within one locality (between its neighbourhoods): one stretch, no route needed; but not from its town
    # far out into its countryside (ui_HRUu8IY0: Matsumoto's city reaches 25 km into the Alps, its streets end at
    # Shin-Shimashima)
    if start == end and (_km(a[4], a[5], b[4], b[5]) <= ONE_TOWN_KM or pd.to_numeric(df.loc[
            (df['locality'] == start[0]) & (df['country'] == start[2]), 'population_locality'],
            errors='coerce').max() >= METRO_POP):  # (a metropolis' districts are no localities: Tokyo's wards)
        return [(0.0, 1.0, start)], None
    if map_path:
        points = _along(map_path, ROUTE_SAMPLES)
        path = [[round(x, 5), round(y, 5)] for x, y in map_path[::max(1, len(map_path) // 300)]]
    else:
        via = _road_via(road, tuple(a[4:6]), tuple(b[4:6])) if (road := named_road(title)) else None
        # the stops a title lists between its ends (place_list), each found within 100 km of the start, in order
        codes = tuple(sorted(countries))
        stops = tuple(h[4:6] for name in via_names or () if (h := _osm_place(name, codes, tuple(a[4:6]), 100)))
        stops += tuple(tuple(x) for x in (link_points or [])[1:-1])  # the linked route's own stops between
        points, path = _route(a[4:6], b[4:6], ((via,) if via else ()) + stops or None) or ([], None)
    locs = [start] + [_hit_locality(h, df, countries, (lat, lon))
                      if (h := _osm_reverse(round(lat, 4), round(lon, 4))) else None
                      for lat, lon in points[1:-1]] + [end]
    points = [a[4:6]] + list(points[1:-1]) + [b[4:6]]
    # near an end that is a place of its own in the town OpenStreetMap files it under, that town is the end
    # (hykezh8ls8k: the drive into Brooklin was Whitby from 46:11; user, 2026-10-23)
    for hit, loc in ((a, start), (b, end)):
        if hit and loc and hit[0] and _name_key(hit[0]) != _name_key(loc[0]):
            locs = [loc if x and _name_key(x[0]) == _name_key(hit[0]) and _km(*pt, *hit[4:6]) <= 15 else x
                    for x, pt in zip(locs, points)]
    out, stops, town = [], [], start
    owns = [(own, loc) for own, loc in zip(own_ends, (start, end)) if own]
    for i, loc in enumerate(locs):
        town = loc or town  # a point in no town is still in the one before
        point = points[min(i, len(points) - 1)]
        here = next((x for own, x in owns if _km(*point, *own) <= OWN_END_KM), None) or (
            town if _urban(*point) else None)  # None: rural driving between towns, left out
        if out and out[-1][2] == here:
            out[-1] = (out[-1][0], (i + 1) / len(locs), here)
        else:
            out.append((i / len(locs), (i + 1) / len(locs), here))
            stops.append([round(point[0], 5), round(point[1], 5), here[0] if here else 'rural'])
    if len(out) < 2:  # every point in one locality (or all rural): a continuous drive
        return [(0.0, 1.0, out[0][2])] if out else [], None
    path = path or [p[:2] for p in stops]
    # where along the path each looked-up point lies, by distance: chapter_marks go on the clock by driving time
    return out, {'path': path, 'stops': stops, 'clock': _path_shares(path, points), 'ends': [start, end],
                 **({'at': {x[0]: [round(own[0], 6), round(own[1], 6)] for own, x in owns}} if owns else {})}


def _new_state(hit, df, country, at):
    """The mapping's state for a new locality of country at (lat, lon) in an OpenStreetMap hit's region, as
    _hit_locality gives it; None where the country's localities carry no state."""
    rows = df[df['country'] == country]
    if not hit or not hit[3] or not len(rows) or rows['state'].notna().mean() <= 0.5:
        return None
    state = _mapping_state(hit[1], rows, country)
    return state if state in set(rows['state']) else _mapping_region(hit[3], rows, at)


def _path_shares(path, points):
    """The share of a path's length (0 to 1, never back) at the point of it nearest each of points."""
    p = np.asarray(path, float).reshape(-1, 2)
    if len(p) < 2:
        return []
    d = np.r_[0, np.cumsum([_km(*p[i], *p[i + 1]) for i in range(len(p) - 1)])]
    near = [d[int(np.argmin([_km(*x, *y) for y in p]))] / max(d[-1], 1e-9) for x in points]
    return [round(float(x), 4) for x in np.maximum.accumulate(near)]


# a title ending in two places: "Lepote Srbije, voznja, vinski Srem, kraj Dunava, Susek - Nestin"
PAIR_TITLE = re.compile(r"(?:^|[,|:]\s*)([A-ZÀ-ÞĀ-Ž][\w'’.-]*(?: [A-ZÀ-ÞĀ-Ž][\w'’.-]*){0,2})\s[-–—]\s"
                        r"([A-ZÀ-ÞĀ-Ž][\w'’.-]*(?: [A-ZÀ-ÞĀ-Ž][\w'’.-]*){0,2})\s*$")
PAIR_GAP_S = 120  # a cut at least this long between the footage of A and of B (split_pair)


def channel_pair(title, plan, vid):
    """(A, B) of a title ending in "A - B" when the channel's reviewed titles of that series (the same words before
    the pair) were drives from A to B (both approved) more often than not; "Beograd, voznja, TC Piramida - Gazela" (a
    shopping centre and a bridge, reviewed as Belgrade) is another series. Of 61 reviewed such titles only 5 were
    (others: streets, bus stops, districts, border crossings: "Linia 131 Warszawa, Wilanów - Dw. Centralny"), 2 of
    them of one series, "…, Susek - Nestin" (qfgYDUEjqz8; user, 2026-11-28: a rule for such channels only). None
    otherwise."""
    if not (m := PAIR_TITLE.search(title or '')) or any(r.search(title) for r in FROM_TO):
        return None
    both = other = 0
    for q in plan.values():
        if q.get('video') == vid or not (mq := PAIR_TITLE.search(q.get('title') or '')) \
                or _name_key(q['title'][:mq.start()]) != _name_key(title[:m.start()]):
            continue
        got = {_name_key(e['locality'][0]) for e in q.get('entries') or [] if e.get('locality')
               and any(s.get('decision') == 'approve' for s in e['segments'])}
        if got:
            if all(_name_key(x) in got for x in mq.groups()):
                both += 1
            else:
                other += 1
    return m.groups() if both > other else None


OPEN_PAIR = re.compile('^' + _OPEN_PAIR)
OPEN_PAIR_DRIVEN = re.compile(rf"^(?:{_DRIVEN_SH}|(?=.*{_DRIVEN_SH}))" + _OPEN_PAIR)


def open_pair(title, plan, codes=()):
    """(A, B) of a drive between two towns a title opens with, before a comma, else None: the title says in Bosnian,
    Croatian or Serbian that it is driven, the towns after a road ("Put") maybe, and a stop between them ("Put
    Kaluđerica - Petrovo, Ozren, septembar 2023.", 0yvoSAPd6JM), or says nothing of driving ("Kuzmin - Sremska
    Rača, Srem, Srbija", gTKo0wLb6Ts) while most of the channel's titles opening so say they are driven (558 of
    djurobrzi7824's 744; user, 2026-12-06: "many videos for this channel have such titles"). In English such a title
    is mostly a sight and its town ("Alexander Nevsky Square - Sofia, Bulgaria"). Not when a town or city of those
    countries (codes) follows: two parts of it ("Slavija - Sava Centar, Beograd", "Klašnice - Trn, Banja Luka 4K";
    10 of the channel's 92 reviewed such titles were placed in other towns, among them Vinkovci for Belgrade)."""
    if not (m := OPEN_PAIR.search(title or '')) or any(r.search(title) for r in FROM_TO):
        return None
    if not OPEN_PAIR_DRIVEN.search(title):
        opening = [q.get('title') or '' for q in plan.values() if OPEN_PAIR.search(q.get('title') or '')]
        if sum(bool(OPEN_PAIR_DRIVEN.search(t)) for t in opening) * 2 <= len(opening):
            return None
    named = {_name_key(c) for c in title_countries(title)}
    for part in title[m.end():].split(',')[1:4]:
        part = re.split(r'\s+\d+K\b', part)[0].strip()
        if not part or not part[0].isupper() or _name_key(part) in named:
            continue
        # the town itself, not a feature called so in one ("Krajina" is a shop in Banja Luka, "Dalmacija" a hotel)
        if codes and (h := _osm_place(part, tuple(codes))) and h[-1] in ('town', 'city') \
                and (_name_key(h[0]) == _name_key(part) or h[-2] >= 0.3):
            return None
    return m.groups()


SECOND_TOWN_KM = 50  # see second_town


def second_town(title, locality, codes):
    """A town or city of those countries (codes) the title names right after its locality, before the country, at
    least SECOND_TOWN_KM from it: where a drive from the locality goes ("Annaba elkala Algeria": El Kala, 61 km;
    yUVgstSYROU, user, 2026-12-07: "drive between 2 localities"), else None. One or two words, lower case or run
    together too ("elkala"); nearer ones the reviewer approved as the locality ("Annaba Besbes Algeria", 23 km;
    Zerizer 24, Draa Errich 22, Bouteldja 41: user, 2026-12-07, 50 km+ only)."""
    if not locality or not codes:
        return None
    head = re.split(r'\s+[-–—|]\s+|[,#|(]', title or '')[0].split()
    n = len(locality[0].split())
    if len(head) < n + 2 or _name_key(' '.join(head[:n])) != _name_key(locality[0]) \
            or not title_countries(head[-1]):
        return None
    words = head[n:-1]
    if not 1 <= len(words) <= 2 or (h0 := _osm_place(locality[0], tuple(codes))) is None:
        return None
    phrase = ' '.join(words)
    if title_countries(phrase):  # "Valladolid Mexico 🇲🇽" names no Mexico City
        return None
    joined = re.sub(r'^(e[lnr]|al)(?=\w{3})', r'\1 ', phrase, flags=re.IGNORECASE)  # "elkala": El Kala
    for p in [phrase] + ([joined] if len(words) == 1 and joined != phrase else []):
        # (OpenStreetMap names some in two scripts: "El Kala القالة")
        if (h := _osm_place(p, tuple(codes))) and h[-1] in ('town', 'city') and h[0] \
                and _name_key(p) == _name_key(name := ' '.join(w for w in h[0].split() if not not_latin(w))) \
                and _km(h0[4], h0[5], h[4], h[5]) >= SECOND_TOWN_KM:
            return name
    return None


def split_pair(p, df, home):
    """Split an untouched one-group proposal of a channel's drive "A - B" (drive_pair) at its longest cut: the
    footage before it A, after it B. Its route is not followed: OpenStreetMap names the villages of Serbia in
    Cyrillic, so the route from Susek to Nestin passed no town and was left out (qfgYDUEjqz8, reviewed Susek 0:18-4:23
    and Nestin 8:46-11:17 around the cut 3:15-8:46). Footage in one piece is not split. Returns whether it was."""
    segs = sorted(p['entries'][0]['segments'], key=lambda s: s['start'])
    if len(p['entries']) != 1 or len(segs) < 2 or any(s.get('decision') or s.get('applied') for s in segs):
        return False
    gap, i = max((b['start'] - a['end'], i) for i, (a, b) in enumerate(itertools.pairwise(segs)))
    ends = drive_ends('from {} to {}'.format(*p['drive_pair']), df, home) if gap >= PAIR_GAP_S else None
    if not ends:
        return False
    countries = {common.get_iso2_country_code(common.correct_country(c)): c for c in df['country'].dropna().unique()}
    found = []
    for (hit, loc), name in zip(ends, p['drive_pair']):
        # a village not in the mapping yet, which OpenStreetMap names in Cyrillic only (Сусек): new, as the title
        # writes it, at OpenStreetMap's point, in a country the mapping writes no states for
        if not loc and hit and hit[4] is not None and (country := countries.get(hit[2])) \
                and df.loc[df['country'] == country, 'state'].isna().all():
            loc = [name, None, country]
        found.append((loc, hit))
    (a, a_hit), (b, b_hit) = found
    if not (a and b) or list(a) == list(b):
        return False
    p['entries'] = [{'locality': list(a), 'guessed': True, 'segments': segs[:i + 1]},
                    {'locality': list(b), 'guessed': True, 'segments': segs[i + 1:]}]
    for e, hit in zip(p['entries'], (a_hit, b_hit)):
        if hit and hit[4] is not None and not ((df['locality'] == e['locality'][0])
                                               & (df['country'] == e['locality'][2])).any():
            e['at'] = [hit[4], hit[5]]
    p['note'] = (f"{p.get('note') or ''}; localities {a[0]} and {b[0]}: the channel's titles "
                 f"'A - B' are drives between them, split at the cut {segs[i]['end'] // 60}:{segs[i]['end'] % 60:02d}"
                 f"-{segs[i + 1]['start'] // 60}:{segs[i + 1]['start'] % 60:02d}").lstrip('; ')
    return True


def title_reach(df, in_reach, title):
    """in_reach and the countries a title names: "Cayey a Gurabo, Puerto Rico" from a New York channel; and the one
    a drive between two of its localities is in (pair_country)."""
    # ... also in the title's English: "Kipar, voznja, zapadna obala, kroz grad Pafos" is in Cyprus ("Kipar"), so its
    # Pafos was not looked for in a channel from Serbia (6IGew8lGeTo; user, 2026-11-28)
    named = title_countries(title) or title_countries(english(title) or '')
    # ... and the country of a city of BIG_CITY_ANYWHERE+ people it names: "From Greenford to Harrow - Greater London"
    # from a channel in Barcelona (L6_uEbtQwsU; user, 2026-11-29), when it names no locality in reach ("Kingston,
    # Pennsylvania" is not in Jamaica, "Brisbane ... Hamilton" not in Canada): of 95 reviewed titles naming no country
    # and such a city abroad, 82 were approved in its country
    if not named:
        known = {_name_key(x) for x in df.loc[in_reach, 'locality'].dropna() if len(x) > 3 and not ordinary(x)}
        words = re.findall(r"[^\W\d_][\w'’.-]*", title or '')
        if not any(_name_key(' '.join(words[i:i + n])) in known for n in (1, 2, 3) for i in range(len(words))):
            named = big_city_countries(title)
    return in_reach | df['country'].isin(named + [c for c in [pair_country(title)] if c])


@lru_cache(maxsize=2)
def _big_cities(_mtime_ns):
    """[(name, country)] of the mapping's localities of BIG_CITY_ANYWHERE+ people, no ordinary word ("Nice")."""
    df = add_video.load_csv(add_video.FILE_PATH)
    pop = pd.to_numeric(df['population_locality'], errors='coerce').fillna(0)
    return [(r.locality, r.country) for r in df[pop >= BIG_CITY_ANYWHERE].itertuples()
            if isinstance(r.locality, str) and len(r.locality) > 3 and not ordinary(r.locality)]


def big_city_countries(title):
    """The countries of the BIG_CITY_ANYWHERE cities a title names, as written (a capital first)."""
    return sorted({c for name, c in _big_cities(add_video._mtime_ns(add_video.FILE_PATH))
                   if re.search(rf'(?<!\w){re.escape(name)}(?!\w)', title or '')})


PAIR_KM = 150  # see pair_country


@lru_cache(maxsize=2)
def _localities_by_name(_mtime_ns):
    """{name key: [(country, lat, lon)]} of the mapping's localities, read again when the file changes."""
    out = {}
    for r in add_video.load_csv(add_video.FILE_PATH).itertuples():
        out.setdefault(_name_key(r.locality), []).append((r.country, r.lat, r.lon))
    return out


@lru_cache(maxsize=4096)
def pair_country(title):
    """The country a drive "from A to B" is in when its two ends are localities of the mapping there, within PAIR_KM
    of each other, and in no other country: "Driving from Radom to Szydłowiec" is in Poland, however far the
    channel's home (EXRXAZcUzFU, a channel in Spain; user, 2026-10-23). None otherwise, and when the title names a
    country or a US state."""
    m = next((m for r in FROM_TO if (m := r.search(english_states(title or '')))), None)
    # a country or US state the title names decides ("York to Manchester, Pennsylvania" is no drive in England)
    if not m or title_countries(title) or any(re.search(rf'\b{re.escape(n)}\b', title, re.I)
                                              for n in add_video.US_STATE_CODES):
        return None
    keys = [_name_key(m.group(k).strip(' ,')) for k in (1, 2)]
    where = _localities_by_name(add_video._mtime_ns(add_video.FILE_PATH))
    at = [where.get(k, ()) for k in keys]
    found = {a[0] for a in at[0] for b in at[1] if a[0] == b[0] and _km(a[1], a[2], b[1], b[2]) <= PAIR_KM}
    return next(iter(found)) if len(found) == 1 and keys[0] != keys[1] else None


def split_routes(plan_path):
    """split_route for every proposal in a plan nobody has decided anything in yet; returns how many were split.
    The plan is locked per video, so a review page and a channel run can stay open meanwhile."""
    df = add_video.load_csv(add_video.FILE_PATH)
    with open(plan_path) as f:
        plan = {p['video']: p for p in json.load(f)}
    channels = Counter(p.get('channel_id') for p in plan.values() if p.get('channel_id'))
    home = channel_home(channels.most_common(1)[0][0], df, plan) if channels else None
    country = home[2] if home else None
    in_reach = (df['country'] == country) | (np.array([_km(home[3], home[4], lat, lon) <= ABROAD_KM
                                                       for lat, lon in zip(df['lat'], df['lon'])]) if home else False)
    in_reach |= df['country'].isin(filmed_countries(channels, df))
    done = 0
    for vid in list(plan):
        p = json.loads(json.dumps(plan[vid]))
        if not split_route(p, df[title_reach(df, in_reach, p.get('drive_title') or p.get('title'))], home):
            continue
        with plan_lock(plan_path):  # write only if the video is still untouched in the plan on disk
            with open(plan_path) as f:
                current = json.load(f)
            i = next((i for i, q in enumerate(current) if q['video'] == vid), None)
            if i is None or current[i].get('entries') != plan[vid].get('entries'):
                continue
            current[i] = p
            tmp = plan_path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(current, f, indent=1)
            os.replace(tmp, plan_path)
        done += 1
        print(f"{vid} {p['title'][:60]}: "
              f"{p.get('exclude') or ', '.join(e['locality'][0] for e in p['entries'])}", flush=True)
    return done


def _stretch_label(a, loc):
    """A chapter stretch for a note: its locality, or the open road between towns, and where it starts."""
    return f"{loc[0] if loc else 'the open road (left out)'} from {a // 60}:{a % 60:02d}"


def split_by_stretches(segments, stretches):
    """Locality groups {locality: segments} of segments cut at the (start s, end s, locality) stretches."""
    groups = {}
    for seg in segments:
        for a, b, loc in stretches:
            if loc is None:  # rural driving: not proposed
                continue
            lo, hi = max(seg['start'], a), min(seg['end'], b)
            if hi - lo >= 5:
                groups.setdefault(tuple(loc), []).append({'start': int(lo), 'end': int(hi), 'night': seg['night']})
    return [{'locality': list(loc), 'guessed': True, 'segments': segs} for loc, segs in groups.items()]


START_TOWN_S = (60, 300)  # footage from at most this second to at most this one: the opening of the drive


def start_town(p, df, home, segs, t1, sig_path):
    """Set the town a drive "from A to B" starts in for footage only of its opening, too short to reach B, where the
    video is long enough to drive from A to B (else one of them is a namesake). Returns whether it was set.
    "Sheppey by Car - Eastchurch to Warden" (d9_bKKn-p0k) kept 0:06-1:15 of 5:34 after a highway cut: 75 s reach no
    town 3.4 km away, so the route was not split and the footage had no locality (user, 2026-11-28: Eastchurch).
    Spreading the route over the whole video instead made 5 of 91 reviewed drives cut before their end worse."""
    meta = read_meta(sig_path[:-len('_signals.npz')] + '_meta.json') if sig_path else None
    span = int((meta or {}).get('duration') or 0)
    if not (min(s['start'] for s in segs) <= START_TOWN_S[0] and t1 <= START_TOWN_S[1] < span):
        return False
    ends = drive_ends(p.get('drive_title') or p.get('title'), df, home)
    if not ends or not all(loc for _, loc in ends) or ends[0][1] == ends[1][1]:
        return False
    (a, start), (b, _) = ends
    if _km(a[4], a[5], b[4], b[5]) > span / 3600 * MAX_KMH:
        return False
    e = p['entries'][0]
    if e.get('locality') and not e.get('guessed'):
        return False
    e['locality'], e['guessed'] = start, True
    p['note'] = (f"{p.get('note') or ''}; locality {start[0]}: the footage is the opening of the drive from it, "
                 'too short to reach its end').lstrip('; ')
    return True


def split_route(p, df, home=None, sig_path=None):
    """Split an untouched one-group proposal of a drive "from A to B" into the localities along its route, the
    driving time spread over them as on the route. Returns whether it was split. sig_path: the video's signals; without
    the object counts or town scenes that tell town driving from the highway, only A and B get segments."""
    if len(p.get('entries', [])) != 1:
        return False
    segs = p['entries'][0]['segments']
    if not segs or any(s.get('decision') or s.get('applied') for s in segs):
        return False
    t1 = max(s['end'] for s in segs)
    if (legs := chapter_legs(p.get('drive_chapters'))) and split_legs(p, legs, segs, t1, df, home):
        return True
    sig = np.load(sig_path) if sig_path and os.path.exists(sig_path) else {}
    # a route the description links far from both ends of the town the title gives, in its country, is another
    # drive's (2ebQ8ZKZHIw, "Heading to Kilkenny" linking a route from Kilcock into Dublin; reviewed as Kilkenny); in
    # another country the town is a namesake and the route is right (ui_HRUu8IY0)
    links = p.get('drive_points')
    loc = p['entries'][0].get('locality')
    rows = df[(df['locality'] == loc[0]) & (df['country'] == loc[2])].dropna(subset=['lat', 'lon']) if loc else []
    if links and len(rows) and all(
            _km(*pt, float(rows.iloc[0]['lat']), float(rows.iloc[0]['lon'])) > LINK_END_KM
            and (h := _osm_reverse(round(pt[0], 4), round(pt[1], 4)))
            and h[2] == common.get_iso2_country_code(common.correct_country(loc[2])) for pt in (links[0], links[-1])):
        links = None
    shares, route = route_localities(p.get('drive_title') or p.get('title'), df, home, max_km=t1 / 3600 * MAX_KMH,
                                     map_path=map_route(sig, df), via_names=p.get('drive_via'),
                                     stop_names=p.get('drive_stops'), link_points=links)
    if not shares:
        return start_town(p, df, home, segs, t1, sig_path)
    if all(loc is None for _, _, loc in shares):
        p.pop('entries')
        p['exclude'] = 'rural driving: no town along the route'
        return True
    if len(shares) == 1:  # the whole drive is in one locality: set it unless one is known already
        e = p['entries'][0]
        if e.get('locality') and not e.get('guessed'):  # set in review; a guess gives way (mbmIaHfiARc: Vimy)
            return False
        e['locality'], e['guessed'] = shares[0][2], True
        p['note'] = f"{p.get('note') or ''}; locality {shares[0][2][0]}: the drive starts and ends in it".lstrip('; ')
        return True
    # the video is the drive from A: footage left out at its start (a dark or parked opening) is on the way too;
    # where along the route it is at each second: by the towns road signs name on the way (sign_clock), else evenly
    t0 = 0
    signs = sign_towns(sig_path, [loc for _, _, loc in shares if loc], df, (route or {}).get('path'))
    # marks only from chapters that are the legs of the drive: "Driving through Kingston" starts on the way there,
    # and "Crossing to Wilkes-Barre" is no leg from a place called Crossing (4EOOXig8z8U, reviewed)
    chs = p.get('drive_chapters') if chapter_legs(p.get('drive_chapters')) else None
    marks = chapter_marks(chs, (route or {}).get('path'))
    # a sign naming the province the drive starts in, as its capital is named, times nothing: "welcome to Antalya" at
    # 3:34 of UuMi2CWMUtI is the province's border at Serik, 30 km before the city (user, 2026-10-29: the drive is
    # between Serik and Antalya); the reviewer's note still lists it
    timing = signs
    first = ((route or {}).get('path') or [None])[0]
    if first and (h := _osm_reverse(round(first[0], 4), round(first[1], 4))) and h[3]:
        province = next((x.name for x in _subdivisions(h[2]) or [] if x.code == h[3]), None)
        if province and _name_key(province) != _name_key(h[0] or ''):
            timing = [x for x in signs if _name_key(x[1][0]) != _name_key(province)]
    when = sign_clock(timing, (route or {}).get('path'), df, t0, t1, marks, (route or {}).get('clock'))
    stretches = [(when(a), when(b), loc) for a, b, loc in shares]
    stretches = ends_in_towns(stretches, segs, p.get('drive_title') or p.get('title'), df, home,
                              (route or {}).get('ends'))
    # a road sign welcoming the drive to a town on the way is where that town starts (OkEXG95VyKk: "Welcome to
    # the City of New Haven" at 97:15; user, 2026-10-18); every town a sign names is noted for the reviewer
    welcomed = set()
    for t, loc, _ in [x for x in timing if x[2]]:  # a town's first such sign: later ones are inside it already
        if tuple(loc) not in welcomed:
            welcomed.add(tuple(loc))
            stretches = pin_town(stretches, t, loc)
    p['entries'] = split_by_stretches(segs, stretches)
    # a town on the way is offered only where the picture can show it is town driving: without object counts or
    # town scenes no highway is cut, and its share of the route is highway as often as not (user, 2026-10-14:
    # Ie79UuTDKOw's Mountain Top, 26:21-28:06 on the highway)
    files = np.load(sig_path).files if sig_path and os.path.exists(sig_path) else None
    named = [tuple(loc) for _, _, loc in stretches if loc]
    if files is not None and 'urban' not in files and 'town_scene' not in files and len(named) > 2:
        ends = {named[0], named[-1]}
        left = sorted({e['locality'][0] for e in p['entries'] if tuple(e['locality']) not in ends})
        p['entries'] = [e for e in p['entries'] if tuple(e['locality']) in ends]
        if left:
            p['note'] = (f"{p.get('note') or ''}; towns on the way left out ({', '.join(left)}): no signal tells "
                         'their streets from the highway').lstrip('; ')
    if not p['entries']:
        p.pop('entries')
        p['exclude'] = 'rural driving: the footage is between towns'
        return True
    p['route'] = route
    for e in p['entries']:  # a new locality at the route's own point (route_localities' own ends)
        if pt := (route or {}).get('at', {}).get(e['locality'][0]):
            e['at'] = pt
    note_signs(p, signs)
    # split again (a proposal's early step, then its full one): the last borders only (32 of 461 plans had both)
    p['note'] = re.sub(r'(?:; )?localities along the route, borders estimated from driving time \(check them\): '
                       r'[^;]*', '', p.get('note') or '')
    p['note'] = (f"{p.get('note') or ''}; localities along the route, borders estimated from driving time "
                 "(check them): " + ', '.join(f"{loc[0] if loc else 'rural (left out)'} from "
                                              f'{int(a) // 60}:{int(a) % 60:02d}'
                                              for a, _, loc in stretches)).lstrip('; ')
    return True


# "Welcome to (the City of) X", as OCR reads it ("WELCOHE To | THE City OF | NEW HAVEN": OkEXG95VyKk at 97:15)
WELCOME_SIGN = re.compile(r'\bwel\w{2,4}[\s|]+to\b[\s|]*(?:the[\s|]+)?(?:(?:city|town|village|borough)[\s|]+of[\s|]+)?'
                          r'(.{3,40})', re.I)
SIGN_REACH_KM = 250  # without a route, a sign names a town this close to the video's localities


def sign_towns(sig_path, towns, df, path, key='signs'):
    """[(second, locality, welcome)] of the road signs read in a video (read_signs; key 'head_signs': head_signs)
    that name a town of its route or a mapping locality within 10 km of the route's path; welcome: a "Welcome to
    (the City of) X" sign."""
    if not (sig_path and os.path.exists(sig_path)) or key not in np.load(sig_path).files:
        return []
    read = json.loads(str(np.load(sig_path)[key]))
    # nothing read in the intro: a title card naming the drive's ends is no sign passed by ("Serik ... Antalya" over
    # UuMi2CWMUtI's first 3 s put the bus in Antalya at once; user, 2026-10-29)
    files = np.load(sig_path).files
    intro = float(np.load(sig_path)['intro_end']) if 'intro_end' in files else 0
    read = {t: x for t, x in read.items() if float(t) >= intro}
    # no route: the towns within SIGN_REACH_KM of the video's localities (OkEXG95VyKk read "Mobile" on an ad and a
    # "Cedar" somewhere: Mobile, AL and Cedar City, UT)
    reach = 10 if path else SIGN_REACH_KM
    path = path or [a[3:5] for loc in towns if (a := _locality_anchor(loc, df))]
    pts = np.radians(np.array(path or [], float).reshape(-1, 2))
    near = []
    if len(pts):
        lat, lon = np.radians(df['lat'].astype(float).values), np.radians(df['lon'].astype(float).values)
        d = 6371 * np.hypot((lat[:, None] - pts[None, :, 0]),
                            (lon[:, None] - pts[None, :, 1]) * np.cos(pts[None, :, 0])).min(axis=1)
        near = [[r.locality, None if pd.isna(r.state) else r.state, r.country] for r, km in zip(df.itertuples(), d)
                if km <= reach]
    names = {}
    for loc in list(towns) + near:  # a town on several signs: the longest name read wins ("West Haven" over "Haven")
        if len(_name_key(loc[0])) >= 4:
            names.setdefault(_name_key(loc[0]), list(loc))
    out = []
    for t, texts in sorted(read.items(), key=lambda kv: float(kv[0])):
        text = _name_key(' '.join(texts))
        welcome = WELCOME_SIGN.search(' '.join(texts))
        hits = [k for k in names if re.search(rf'\b{re.escape(k)}\b', text)]
        words = [w for w in text.split() if len(w) >= 3]
        hits += [k for k in names if k not in hits and ' ' not in k and any(  # read a letter wrong: "Trer"
            w[:1] == k[:1] and difflib.SequenceMatcher(None, w, k).ratio() >= SIGN_FUZZY for w in words)]
        hits = [k for k in hits if not any(k != o and k in o for o in hits)]
        if len(hits) >= 4:  # a map or a list of places (OkEXG95VyKk's opening), no sign on the road
            continue
        # a town's own border sign: its name the only text in the picture (Ortstafel, plaats naambord: no "Welcome")
        border = len(hits) == 1 and len([x for x in texts if len(x.strip()) > 2]) == 1
        for k in hits:
            out.append((float(t), names[k], bool(border or welcome and k in _name_key(welcome.group(1)))))
    # a name read on and on is text over the video, not a sign passed by (iTzKa42lapA's title card "GREVENMACHER |
    # TRIER" over 0:00-0:04, a watermark): runs of SIGN_OVERLAY_S or longer go
    keep, by = [], {}
    for x in out:
        by.setdefault(tuple(x[1]), []).append(x)
    for xs in by.values():
        run = [xs[0]]
        for x in xs[1:] + [None]:
            if x and x[0] - run[-1][0] <= 1.5:
                run.append(x)
                continue
            if run[-1][0] - run[0][0] < SIGN_OVERLAY_S:
                keep += run
            run = [x]
    return sorted((int(t), loc, w) for t, loc, w in keep)


def chapter_marks(chapters, path):
    """[(second, lat, lon)] of the places chapters name along a route's path, each where the car is at that second:
    a chapter "A to B" starts at A and ends at B where the next one starts ("Matsumoto to Shin-Shimashima" 0:48,
    "Shin-Shimashima to Nagawado Dam" 13:30, ...: ui_HRUu8IY0; user, 2026-10-28: "chapter names also show
    localities"), a chapter of one name is at it from its start. Found as any OpenStreetMap feature of the name (a
    station, a dam, a bus stop) within MARK_KM of the path."""
    p = np.asarray(path or [], float).reshape(-1, 2)
    if len(p) < 2 or not chapters:
        return []
    pad = MARK_KM / 111
    box = (round(p[:, 0].min() - pad, 3), round(p[:, 1].min() - pad, 3), round(p[:, 0].max() + pad, 3),
           round(p[:, 1].max() + pad, 3))
    out = []
    for i, (t, name) in enumerate(chapters):
        parts = [x.strip(' .!') for x in re.split(r'\s+(?:to|→|->|–|-)\s+', CHAPTER_PREFIX.sub('', str(name).strip()))]
        ends = [(t, parts[0])] + ([(chapters[i + 1][0], parts[-1])] if len(parts) == 2 and i + 1 < len(chapters)
                                  else [])
        for when, place in ends:
            if len(place) >= 3 and (pt := _feature_near(place, box)) and \
                    min(_km(*pt, *x) for x in p) <= MARK_KM and not any(m[0] == when for m in out):
                out.append((float(when), *pt))
    return out


MARK_KM = 3  # a chapter's place this close to the route marks where the drive is at its time


@_remembered
def _feature_near(name, box):
    """(lat, lon) of the OpenStreetMap feature of any kind called name in box (south, west, north, east) whose
    name is it, else None."""
    found = _nominatim('geocode', name, exactly_one=False, limit=10, language='en', timeout=15, bounded=True,
                       viewbox=[(box[0], box[1]), (box[2], box[3])]) or []
    key = _name_key(name)
    mid = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    hits = [r for r in found if key and (key in _name_key(r.address.split(',')[0]) or key in _name_key(
        _osm_name(r.raw)))]
    hit = min(hits, key=lambda r: _km(*mid, r.latitude, r.longitude)) if hits else None
    return (hit.latitude, hit.longitude) if hit else None


LEG_KM = 60  # a chapter leg's place is looked for this close to where the leg before it ended
LEG_KMH, LEG_MIN_KM = 90, 3  # ... and no farther than this fast in the time since (Hotel Wetterhorn in Grindelwald,
# not the one 32 km off in Hasliberg; Sawando by Nagawado Dam, not the station of that name 40 km off in Ina)
# a leg's end that is a sight, a road's junction or a car park is no locality of its own (Nagawado Dam, Norikura JCT,
# Pen-y-Pass, Nant Peris Park & Ride)
NOT_LOCALITY_END = re.compile(r"(?i)\b(?:dam|jct|junction|interchange|exit|pass(?:höhe)?|trail|track|hut|glacier"
                              r"|lake|falls|waterfall|viewpoint|summit|peak|mountain|valley|gorge|ride)\b")
LEG_DASH_KM = 10  # see split_legs
LEG_ROAD = re.compile(r"(?i)\b(?:autobahn|anschluss|ausfahrt|autoroute|motorway|freeway|highway|border|grenze"
                      r"|airport|flughafen|aeroport|aéroport)\b|\bA\d+\b")
LEG_SUFFIX = re.compile(r"(?i)\s+(?:park\s*(?:&|and)\s*ride|car\s*park|parking|station|bus terminal)$")


# a place's name between a chapter's dashes: capitalised words and the small ones that join them ("Oetwil an der
# Limmat", "Erlinsbach AG / SO"), at most five
_DASH_WORD = rf"(?:[{CAPITALS}0-9][\w'’.-]*|an|am|im|der|die|das|bei|ob|sur|sous|en|les|di|/|&)"
DASH_PLACE = re.compile(rf"[{CAPITALS}][\w'’.-]*(?: {_DASH_WORD}){{0,4}}")


def chapter_legs(chapters):
    """[(start s, end s or None, A, B, dashed)] of the chapters naming a leg "A to B", each until the next chapter
    starts; [] unless one follows on from another (its A the other's B): "Saltburn-by-the-Sea to Loftus" 0:38,
    "Loftus to Hinderwell" 14:30, ... (tol0zRsUB9A; user, 2026-10-28: "chapters show when car passed by localities").
    A chapter of several places between spaced dashes is a leg from each to the next, the time between spread evenly
    (see split_legs; dashed): "Romanshorn – Uttwil – Kesswil" 7:50, "Kesswil – Güttingen – Altnau" 11:55
    (swissroadsplaces; user, 2026-11-03: "chapter names indicate localities"); a note in brackets is no part of a
    name ("Baltenswil (Bassersdorf)", "Malbun (FL)")."""
    legs = []
    for i, (t, name) in enumerate(chapters or []):
        name = CHAPTER_PREFIX.sub('', str(name).strip())
        parts = [x.strip(' .!') for x in re.split(r'\s+(?:to|→|->)\s+', name, flags=re.IGNORECASE)]
        dash = len(parts) == 1
        if dash:  # ... or places between dashes, each a name ("Mols (Quarten)"), not a sentence (boringdallas)
            parts = [re.sub(r'\s*\([^)]*\)', '', x).strip(' .!') for x in re.split(r'\s+[–—-]\s+', name)]
            if not all(DASH_PLACE.fullmatch(x) for x in parts):
                continue
        elif len(parts) != 2:
            continue
        end = float(chapters[i + 1][0]) if i + 1 < len(chapters) else None
        if len(parts) >= 2 and all(parts):
            n = len(parts) - 1
            times = [float(t) + k * (end - float(t)) / n for k in range(n)] + [end] if end is not None \
                else [float(t)] + [None] * n
            legs += [(times[k], times[k + 1], parts[k], parts[k + 1], dash) for k in range(n)]
    if not any(_name_key(legs[i][3]) == _name_key(legs[i + 1][2]) for i in range(len(legs) - 1)):
        return []
    return legs


# a chapter naming a road, a bridge, a junction or a part of town names no place a drive passes: chapters of a city
# drive ("Si Phraya Road", "Crossing Pasajul Ciurel Overpass", "Ovacık Area", "Route Map & Intro")
CHAPTER_NOT_STOP = re.compile(r"(?i)\b(?:intro|route|map|road|rd|street|str|st|strada|avenue|ave|blvd|boulevard"
                              r"|bulevardul|dr|drive|ln|lane|way|hwy|highway|expressway|motorway|freeway|ring|bridge"
                              r"|flyover|overpass|u-turn|junction|jct|roundabout|crossing|navigating|traversing"
                              r"|driving|toward|towards|direction|area|district|neighbou?rhood|downtown|centre|center"
                              r"|soi|calea|drumul|prelungirea|ul|kaminda|streets|mall|stadium|gate|mrt|station|hotel"
                              r"|\w*(?:weg|straat|stra(?:ss|ß)e|gasse|ulica|caddesi|sokak))\b|\b[A-Z]{1,3}\s?\d+\b")


def _one_script(name):
    """A name written in two scripts, as its Latin one: "Καλά Νερά/Kala Nera" (1CWCiPAoLo8's villages were not read as
    places, so its drive was offered as two "Municipal unit of Argalasti" and "Volos Municipality"; user, 2026-12-02:
    use each of those small villages from chapter), also after a dash: "Corinth - Κόρινθος", "Loutraki - Λουτράκι"
    (AJaiFvbHziA was all Corinth; user, 2026-12-05: "localities in chapters"); a leg "A - B" in one script stays."""
    for sep in (r'/', r'\s+[-–—]\s+'):  # (the slash first: "Kumanovo/Куманово gas station Lukoil - section A1")
        if len(two := [x.strip() for x in re.split(sep, name)]) == 2 and all(two) and sum(
                latin := [all('LATIN' in unicodedata.name(c, '') for c in x if c.isalpha()) for x in two]) == 1:
            return two[latin.index(True)]
        if len(two) == 2 and two[0] and two[0] == two[1]:  # ... and "Kala Nera/Kala Nera" as the review page shows
            return two[0]
    return name


def chapter_place(name):
    """The place a chapter names, as a town is written ("Stanwell Park", "Kućište"), else None: a chapter of ordinary
    words ("Lunch break", "view to Korčula"), of a road or a bridge ("Sea Cliff Bridge", CHAPTER_NOT_STOP) or of a leg
    ("A to B") names none."""
    name = CHAPTER_PREFIX.sub('', str(name).strip()).strip(' .!')
    name = re.sub(r'\s*\([^)]*\)', '', name).strip()
    name = _one_script(name)
    if DASH_PLACE.fullmatch(name) and len(name) > 3 and not re.search(r'\s+(?:to|→|->|–|—|-)\s+', name) \
            and not CHAPTER_NOT_STOP.search(name) and not LEG_ROAD.search(name) \
            and not all(ordinary(w) for w in re.split(r"[\s'’-]+", name.lower()) if w):
        return name
    return None


def _leg_point(name, codes, near=None, reach_km=LEG_KM):
    """(lat, lon) of a chapter leg's place: the place OpenStreetMap finds by its name (without a car park or station
    after it: "Nant Peris Park & Ride"), within reach_km of near when given, else the feature of the name nearest
    near (a station, a dam, a bus terminal: Shin-Shimashima, Sawando); None if neither."""
    names = list(dict.fromkeys([name, LEG_SUFFIX.sub('', name)]))
    for x in names:
        if (hit := _osm_place(x, codes, near, reach_km if near else None)) and (
                not near or _km(*near, *hit[4:6]) <= reach_km):
            return tuple(hit[4:6])
    if near:
        pad = round(reach_km) / 111
        box = (round(near[0] - pad, 3), round(near[1] - 1.5 * pad, 3), round(near[0] + pad, 3),
               round(near[1] + 1.5 * pad, 3))
        for x in names:
            if pt := _feature_near(x, box):
                return pt
    return None


def split_legs(p, legs, segs, t1, df, home=None):
    """Split a drive by its chapter legs (chapter_legs): their places, chained, are where the car is when each
    chapter starts; each two found in a row are routed (route_localities, the found points as the ends) over the
    time between them. A stretch before the first place found or after the last of a chain is that place's
    locality when it is in a town, else none; chapters that are no legs (an intro, a hike: "PYG Track to Snowdon",
    EwuRM2354fM) none. Returns whether it was split: not when the legs miss most of the footage or name no
    locality."""
    countries = {common.get_iso2_country_code(common.correct_country(c)): c for c in df['country'].dropna().unique()}
    countries.pop(None, None)
    codes = tuple(sorted(countries))
    chains = []  # [[(second, name), ...]] of legs following on from each other
    dashed = set()  # (chain, j) of the legs from its j-th place to the next listed between dashes: see below
    for i, (a_t, b_t, a, b, dash) in enumerate(legs):
        if not (chains and i and _name_key(legs[i - 1][3]) == _name_key(a) and legs[i - 1][1] == a_t):
            chains.append([(a_t, LEG_SUFFIX.sub('', a))])
        if dash:
            dashed.add((len(chains) - 1, len(chains[-1]) - 1))
        chains[-1].append((t1 if b_t is None else b_t, LEG_SUFFIX.sub('', b)))
    keep = [k for k, c in enumerate(chains) if len(c) > 2]
    dashed = {(keep.index(k), j) for k, j in dashed if k in keep}
    # a leg on its own is no part of the drive: a hike after it ("PYG Track to Snowdon", "Trekking to Karasawa")
    chains = [chains[k] for k in keep]
    if not chains:
        return False
    # ... and a chapter after a chain's last leg that names only the place it reached is still there ("Country Club
    # Hills to Harvey", then "Harvey" from 51:00 to the end: dhjX7Yn_r3Q)
    chs = [(float(t), CHAPTER_PREFIX.sub('', str(n)).strip(' .!')) for t, n in p.get('drive_chapters') or []]
    for i, c in enumerate(chains):
        k = next((k for k, (t, n) in enumerate(chs) if t == c[-1][0] and _name_key(n) == _name_key(c[-1][1])), None)
        if k is not None:
            if (i, len(c) - 2) in dashed:  # a stay in a listed place is in it (Kreuzlingen, not Konstanz: listed)
                dashed.add((i, len(c) - 1))
            c.append((chs[k + 1][0] if k + 1 < len(chs) else t1, c[-1][1]))
    starts = {t for t, _ in chs} | {t1}  # a chapter's own time; the places between, spread evenly until found
    for c in chains:
        anchors = [j for j, (t, _) in enumerate(c) if t in starts or j in (0, len(c) - 1)]
        for j0, j1 in zip(anchors, anchors[1:]):  # noqa: RUF007 (pairs of anchors, not neighbours)
            for j in range(j0 + 1, j1):
                c[j] = (c[j0][0] + (j - j0) * (c[j1][0] - c[j0][0]) / (j1 - j0), c[j][1])
    first = min(s['start'] for s in segs)
    covered = sum(max(0, min(c[-1][0], t1) - max(c[0][0], first)) for c in chains)
    if covered < 0.6 * (t1 - first):
        return False
    links = [tuple(x) for x in p.get('drive_points') or []]
    stretches, path, stops, at, last = [], [], [], {}, None
    since = None  # the second the last place found was passed
    if not links:  # where the drive is: the town of the chains' names most of the others are near (the first
        # may be found as none, and a lone name as a namesake: Tannenheim, a street in Frick, for Flumserberg's;
        # Bergheim in Alsace; 4Ocm9RDVsTU)
        near = ((home[3], home[4]), ABROAD_KM) if home else (None, None)
        hits = [(w, h) for w, n in dict.fromkeys(x for c in chains for x in c)
                if (h := _osm_place(n, codes, *near)) and _name_key(h[0] or '') == _name_key(n)]
        if hits:
            w, h = max(hits, key=lambda x: sum(_km(*x[1][4:6], *y[1][4:6]) <= LEG_KM for y in hits))
            last, since = tuple(h[4:6]), w
    resolved = []
    for k, chain in enumerate(chains):
        points = []
        for j, (when, name) in enumerate(chain):
            if links and ((k, j) == (0, 0) or (k, j) == (len(chains) - 1, len(chain) - 1)):
                pt = links[0] if (k, j) == (0, 0) else links[-1]  # the linked route's own ends
            elif last:  # (a place listed between dashes: its time is a guess, see chapter_legs)
                pt = _leg_point(name, codes, last, max(LEG_DASH_KM if (k, max(0, j - 1)) in dashed else LEG_MIN_KM,
                                                       min(LEG_KM, abs(when - since) / 3600 * LEG_KMH)))
            else:  # a town of the name first, however far a drive from home it is (Romanshorn, 65 km from Zürich:
                # a feature of its name in reach of home was a street by Sulgen)
                pt = (_leg_point(name, codes, (home[3], home[4]), ABROAD_KM) if home else None) \
                    or _leg_point(name, codes)
            points.append(pt)
            last, since = (pt, when) if pt else (last, since)
        resolved.append(points)
        # ... then by the way between them: the time a chapter of several places takes, by their distances
        anchors = [j for j, (t, _) in enumerate(chain) if t in starts or j in (0, len(chain) - 1)]
        for j0, j1 in zip(anchors, anchors[1:]):  # noqa: RUF007 (pairs of anchors, not neighbours)
            if j1 - j0 > 1 and all(points[j0:j1 + 1]):
                km = np.cumsum([0] + [_km(*points[j], *points[j + 1]) for j in range(j0, j1)])
                if km[-1] > 0:
                    for j in range(j0 + 1, j1):
                        chain[j] = (chain[j0][0] + km[j - j0] / km[-1] * (chain[j1][0] - chain[j0][0]), chain[j][1])

    def listed(name, pt):  # the locality a chapter lists between dashes: as it names it, or the mapping's town it
        # begins with ("Winterthur-Wülflingen"), not a bigger town near it (Bottighofen is no Konstanz, Tagelswangen
        # no Effretikon) nor the hamlet at the point found (Oberwil for Nürensdorf); a junction, pass or border none
        name = re.sub(r'\s+[A-Z]{2}(?:\s*/\s*[A-Z]{2})*$', '', name)  # its canton: "Erlinsbach AG / SO"
        if NOT_LOCALITY_END.search(name) or LEG_ROAD.search(name) \
                or not (h := _osm_reverse(round(pt[0], 4), round(pt[1], 4))):
            return None
        return _written_locality(name, (name, *h[1:4], *pt), df) \
            or _hit_locality((name, *h[1:]), df, countries, pt, named=True)

    # within one metropolis, its districts are no localities of their own (YNY-RhuzExo, "Shinjuku to Kinshicho": Tokyo)
    found_all = [pt for points in resolved for pt in points if pt]
    pop = pd.to_numeric(df['population_locality'], errors='coerce').fillna(0)
    if any(all(_km(*pt, float(r.lat), float(r.lon)) <= _town_km(float(r.population_locality)) for pt in found_all)
           for r in df[pop >= METRO_POP].itertuples()):
        return False
    for k, (chain, points) in enumerate(zip(chains, resolved)):
        found = [j for j, pt in enumerate(points) if pt]
        for j0, j1 in zip(found, found[1:]):  # noqa: RUF007 (pairs of found places, not neighbours)
            (t0, a), (tb, b) = chain[j0], chain[j1]
            # places listed between dashes are the localities passed (listed), each until halfway to the next: the
            # towns a route between neighbouring villages passes are their bigger neighbours (Uttwil to Kesswil, 3 km
            # by the lake, sampled as Romanshorn, Dozwil and Amriswil)
            if all((k, j) in dashed for j in range(j0, j1)):
                ends = [listed(x, pt) for x, pt in ((a, points[j0]), (b, points[j1]))]
                mid = (t0 + tb) / 2
                stretches += [(t0, mid, ends[0] or ends[1]), (mid, tb, ends[1] or ends[0])]
                continue
            shares, route = route_localities(f'from {a} to {b}', df, link_points=[points[j0], points[j1]])
            stretches += [(t0 + x * (tb - t0), t0 + y * (tb - t0), loc) for x, y, loc in shares]
            if route:
                path += route['path']
                stops += route['stops']
                at.update(route.get('at', {}))
        for j in found[-1:]:  # after the last place found: still in its town, or on the open road
            pt = points[j]
            if (chain[j][0] < chain[-1][0] and (k, j - 1) in dashed
                    and (loc := listed(chain[j][1], pt))):  # (Kreuzlingen, not Konstanz: see listed)
                stretches.append((chain[j][0], chain[-1][0], loc))
            elif chain[j][0] < chain[-1][0] and _urban(*pt) and (h := _osm_reverse(round(pt[0], 4), round(pt[1], 4))):
                stretches.append((chain[j][0], chain[-1][0], _hit_locality(h, df, countries, pt)))
    if not any(loc for _, _, loc in stretches):
        return False
    merged = []  # a town that goes on across a chapter's start is one stretch (Loftus 10:32-17:22, not cut at 14:30)
    for a, b, loc in sorted(stretches, key=lambda x: x[0]):
        if merged and merged[-1][2] == loc and a - merged[-1][1] < 1:
            merged[-1] = (merged[-1][0], b, loc)
        else:
            merged.append((a, b, loc))
    stretches = merged
    p['entries'] = split_by_stretches(segs, stretches)
    if not p['entries']:
        p.pop('entries')
        p['exclude'] = 'rural driving: the footage is between towns'
        return True
    for e in p['entries']:
        if pt := at.get(e['locality'][0]):
            e['at'] = pt
    p['route'] = {'path': path, 'stops': stops, **({'at': at} if at else {})}
    p['note'] = re.sub(r'(?:; )?localities along the (?:route|chapters), borders [^;]*', '', p.get('note') or '')
    p['note'] = (f"{p['note']}; localities along the chapters, borders estimated from driving time between the "
                 "places they name (check them): " + ', '.join(
                     f"{loc[0] if loc else 'rural (left out)'} from {int(a) // 60}:{int(a) % 60:02d}"
                     for a, _, loc in stretches)).lstrip('; ')
    return True


def sign_clock(signs, path, df, t0, t1, marks=(), clock=None):
    """f(share of the route) -> second of the video: through the towns road signs name along the route (within
    5 km of it), each at the second of its first sign naming no town nearer on the way, kept where both the share
    and the second go up; evenly from t0 to t1 between them. A drive keeps no even pace: OkEXG95VyKk takes 3.6 of
    its 6 hours to New York and spends the rest in the city (user, 2026-10-19: the map's route). marks: [(second,
    lat, lon)] where the drive is at a second (chapter_marks), taken alike: placed by driving time, the shares the
    route's towns are in, through clock (the path's share at each of the route's points, _path_shares)."""
    p = np.asarray(path or [], float).reshape(-1, 2)
    xs, ys = [0.0], [float(t0)]
    if len(p) >= 2 and (signs or marks):
        d = np.r_[0, np.cumsum([_km(*a, *b) for a, b in zip(p, p[1:])])]
        share = {}
        for _, loc, _ in signs:
            if tuple(loc) not in share and (a := _locality_anchor(loc, df)):
                km = [_km(a[3], a[4], *x) for x in p]
                share[tuple(loc)] = d[int(np.argmin(km))] / d[-1] if min(km) <= 5 else None
        frames = {}
        for t, loc, _ in signs:
            if share.get(tuple(loc)) is not None:
                frames.setdefault(t, []).append(share[tuple(loc)])
        for t, lat, lon in marks:
            km = [_km(lat, lon, *x) for x in p]
            if min(km) <= MARK_KM:
                at = d[int(np.argmin(km))] / d[-1]
                frames.setdefault(t, []).append(float(np.interp(at, clock, np.linspace(0, 1, len(clock))))
                                                if clock and len(clock) >= 2 else at)
        for t in sorted(frames):  # the town next on the way of each sign
            ahead = [f for f in frames[t] if f > xs[-1]]
            if ahead and t > ys[-1] and min(ahead) < 1:
                xs.append(min(ahead))
                ys.append(float(t))
    xs.append(1.0)
    ys.append(float(max(t1, ys[-1])))
    return lambda f: float(np.interp(f, xs, ys))


def quiet_stretch(sig, a, b):
    """Whether YOLO sees a-b s as rural or highway driving on the whole (the counts the rural and highway checks
    judge by, which ONE_PLACE leaves out for a town's own drive)."""
    if 'urban' not in sig:
        return False
    i = int(a // URBAN_EVERY_S)
    j = max(int(b // URBAN_EVERY_S), i + 1)
    return bool(np.mean(sig['urban'][i:j]) < PARAMS['urban_objects'] or
                'street' in sig and np.mean(sig['street'][i:j]) < PARAMS['street_objects'])


def sign_distance(boxes, name, height):
    """The distance in km a sign's OCR boxes ([x, y, text, confidence]) give on the row of name, to its right,
    else None."""
    key = _name_key(name)
    at = [b for b in boxes if key[:4] in (k := _name_key(str(b[2]))) or difflib.SequenceMatcher(
        None, key, k).ratio() >= 0.8]
    if not at:
        return None
    x, y = at[0][0], at[0][1]
    near = [(abs(b[1] - y), float(m[1].replace(',', '.')) / (1000 if (m[2] or '').lower() == 'm' else 1))
            for b in boxes if b[0] > x and abs(b[1] - y) <= 0.02 * height
            and (m := SIGN_DISTANCE.fullmatch(str(b[2])))]
    return min(near)[1] if near else None


SIGN_STILL = 0.015  # of the frame: a name read a second later this close to where it was is a caption


def town_sign_hint(p, sig_path, out_dir, df):
    """A drive in one town of up to SIGN_HEAD_POP: its first sign naming the town (head_signs) past its first
    segment's start, after a rural or highway stretch: that frame kept as VIDEO_townsign.jpg, p['town_sign'] =
    {'t', 'locality'} for the review page's button, and a note. The kept frames go either way."""
    keep = os.path.join(out_dir, f"{p['video']}_head.tmp")
    try:
        ents = [e for e in p.get('entries', []) if e.get('locality')]
        if len(ents) != 1 or not ents[0]['segments'] or not os.path.exists(sig_path):
            return
        loc, seg = ents[0]['locality'], ents[0]['segments'][0]
        pop = pd.to_numeric(df.loc[(df['locality'] == loc[0]) & (df['country'] == loc[2]), 'population_locality'],
                            errors='coerce')
        if not len(pop) or not pop.max() <= SIGN_HEAD_POP:
            return
        sig = dict(np.load(sig_path))
        for t, at, _ in sign_towns(sig_path, [loc], df, None, key='head_signs'):
            if tuple(at) != tuple(loc) or not seg['start'] + 30 < t < seg['end'] \
                    or not quiet_stretch(sig, seg['start'], t):
                continue
            shots = [n for n in os.listdir(keep) if n.endswith('.jpg')] if os.path.isdir(keep) else []
            ahead = None
            if shots:  # the frame read at t (its second rounded down), 320x180 around the name where OCR read it
                shot = os.path.join(keep, min(shots, key=lambda n: abs(float(n[:-4]) - t - 0.25)))
                img = cv2.imread(shot)
                if img is not None:
                    h, w = img.shape[:2]
                    boxes = (_ocr_run([shot], boxes=True) or [[]])[0]
                    key = _name_key(loc[0])
                    at_name = [b for b in boxes if key[:4] in _name_key(str(b[2]))] or boxes
                    ahead = sign_distance(boxes, loc[0], h)
                    if ahead is not None and ahead > SIGN_AHEAD_KM:  # a direction sign: not here yet
                        continue
                    # a label put on the video stays where it is, a sign comes closer: the name a second later in
                    # the same place is the channel's caption (Vz_rwxoWwd4: "Fraserburgh" on top; user, 2026-10-24)
                    later = os.path.join(keep, min(shots, key=lambda n: abs(float(n[:-4]) - t - 1.25)))
                    if later != shot and at_name and key[:4] in _name_key(str(at_name[0][2])):
                        again = [b for b in (_ocr_run([later], boxes=True) or [[]])[0]
                                 if key[:4] in _name_key(str(b[2]))]
                        if again and abs(again[0][0] - at_name[0][0]) < SIGN_STILL * w \
                                and abs(again[0][1] - at_name[0][1]) < SIGN_STILL * h:
                            continue
                    x, y = (at_name[0][0], at_name[0][1]) if at_name else (w / 2, h / 2)
                    x0, y0 = int(min(max(x - 160, 0), max(w - 320, 0))), int(min(max(y - 90, 0), max(h - 180, 0)))
                    cv2.imwrite(os.path.join(out_dir, f"{p['video']}_townsign.jpg"), img[y0:y0 + 180, x0:x0 + 320])
            p['town_sign'] = {'t': int(t), 'locality': loc[0]}
            at = int(t + ahead / SIGN_KMH * 3600) if ahead else int(t)
            p['note'] = '; '.join(filter(None, [p.get('note'), f'a sign names {loc[0]} at {t // 60}:{t % 60:02d} '
                                                f'after a rural or highway start'
                                                + (f', {ahead:g} km on' if ahead else '')
                                                + f': {loc[0]} starts about {at // 60}:{at % 60:02d}? check']))
            return
    finally:
        shutil.rmtree(keep, ignore_errors=True)


# Towns by their entry and exit signs (Ortstafel), read on the whole video in the countries that put the town's name
# alone on a yellow sign at its edge and cross it out where it ends (user, 2026-10-25: "build country-specific
# recognition of signs of entering and exiting localities"; mistermehmood243's drives through Upper Swabia). On the
# channel's 12 reviewed videos 3,798 of 4,293 approved seconds then fall under the reviewer's locality, not 3,329;
# of 84 reviewed German and Austrian drives' entry signs 10 agree with the reviewer, 2 not (a quarter of Lucerne), 9
# lie in footage the reviewer left out
# ... Switzerland's and Liechtenstein's blue ones too, read alike; also for a channel elsewhere whose title names
# such a country (tvfjm, at home in Liechtenstein, drives in Switzerland; user, 2026-11-09: "very visible traffic signs
# showing when towns start and end")
# ... and Slovenia's, yellow like Austria's (tKtkKy4T9Tg: "Jesenice, Smokuč, Radovljca", Lesce's sign at 21:40, read at
# 21:36 with the description's villages in order; user, 2026-11-29: "All five")
# ... and Sweden's, blue and white like Switzerland's (x8SIArYli7U, brunocontents: Nälden's sign at 46:36, read
# "Nalden" at 46:40 in the 720p video, where the reviewer's Nälden starts; only its opening's signs had been read, so
# the drive was proposed as Krokom; user, 2026-11-30: "sign of entering city")
TOWN_SIGN_COUNTRIES = {'Germany', 'Austria', 'Switzerland', 'Liechtenstein', 'Slovenia', 'Sweden'}


def town_sign_country(title, country):
    """The TOWN_SIGN_COUNTRIES country a video drives in, by its title, else the channel's, else None."""
    return next((c for c in title_countries(title or '') if c in TOWN_SIGN_COUNTRIES), None) or (
        country if country in TOWN_SIGN_COUNTRIES else None)


SETTLEMENTS = os.path.join('_output', 'proposals', 'settlements.json')  # OpenStreetMap's places around a point, kept
SIGN_NOT_TOWN = {'gemeinde', 'stadt', 'landkreis', 'kreis', 'ortsteil', 'stop', 'umleitung', 'ende', 'zone',
                 'polizei', 'achtung', 'baustelle', 'bahnhof', 'zentrum', 'centrum', 'innenstadt', 'kirche', 'schule'}
# the lines under an Ortstafel's name: its district or municipality ("Lkr. Ravensburg", "Große Kreisstadt Ravensburg";
# a Swiss hamlet's in brackets: "Bidems/Fluppi (Bad Ragaz)", TP4rTpAxhRw at 3:09, "Weite (Wartau)", M1A7EV7qc1Q; read
# with both brackets: a "(" alone is often the sign's border, "(Heiligkreuz" at fo5eU7SbFHA's sign; and not a
# direction sign's "Sargans (Zentrum)", TP4rTpAxhRw at 4:07)
SIGN_DISTRICT = re.compile(rf"(?i)^\s*\((?!\s*(?:{'|'.join(SIGN_NOT_TOWN)}))[^()]*\)\W*$"
                           r"|^\W*(?:lkr|landkreis|kreis|gemeinde|gem|gde|goe|stadt|markt|ortsteil|ot|bezirk"
                           r"|bez|kanton"
                           r"|(?:gro(?:ß|ss)e\s+)?kreisstad\w*|gro(?:ß|ss)e)\b")
SIGN_NAME = re.compile(r"^[A-ZÄÖÜ][A-Za-zÄÖÜäöüß.\-' ]{3,}$")
SIGN_SPEED = re.compile(r'^\W*(?:[2-9]0|1[0-2]0)\W*$')  # a speed limit's number, read beside a town sign
# ... or within this many seconds when that other text is another place's name: a direction sign's lines are read one
# at a time ("Sargans", then "Walenstadt", "Berschis" 1.5 s later at a roundabout in Flums: W79ycR7Lp_o,
# 2026-11-16)
SIGN_ALONE_S = 1.5
SIGN_MARK_SHARE = 0.3  # of the frames with text read: a text read in so many is the channel's mark (town_sign_events)
SIGN_TOWN_S = {'city': float('inf'), 'town': 900}  # the longest a town's stretch from its sign runs; a village 300 s
SIGN_LATE_S = 30  # a segment starting this long after a sign is still in its town
SIGN_EMPTY_LATE_S = 120  # ... in a proposal with no locality (35ao15Ju1Nk: 79 s; Gl9YlbRfD4w's 142 s was not)
# signs a drive can't have passed: no faster than SIGN_REACH_KMH from one sign's town to the next (or from the title's
# town at the start), each town SIGN_REACH_SLACK_KM wide: a direction sign's Lugano 6 min after Menaggio's sign
# (g--NY-1xlYw), Kopiec 15 km from the Zwoleń passed 3 min before (FXOaRn0b85I), Cavendish 13 s into "North Rustico To
# Cavendish" (SCQuxeJHCrU)
SIGN_REACH_KMH = 130
SIGN_REACH_SLACK_KM = {'city': 5, 'town': 2, 'village': 1, 'hamlet': 0.5}
# a town's (not a village's: Mastrils is passed in 18 s, 8S_2qLyZ2k8) name and its "out" this close: a signpost read
# twice (Ternat near Aalst, Y-GwQM5DvCs)
SIGN_PASS_S = 30
# a sign of a place within SIGN_SUBURB_KM × √(population / 100,000) of a mapping city of SIGN_SUBURB_POP or more, in
# a drive there: a suburb or district, which counts as the city, or a direction sign (Budaörs 7 km from Budapest,
# r3UFdKdI2yA; Rąbień 11 km from Łódź, sAP8JV0ixZk; Kanena, a district of Halle 5 km out, nNIQJy-traE)
SIGN_SUBURB_KM, SIGN_SUBURB_POP = 5, 100000
# a title of a drive in one city ("Biel / Bienne City Drive", "Winterthur ... City Driving Tour") naming the proposal's
# town and no other place (but its country, or the town by another name): other towns' names are on direction signs
# (Solothurn in Biel, yDQGF5BgVb4; Zürich, Turbenthal and Frauenfeld in Winterthur, ulJAnVL6wOI)
SIGN_CITY_DRIVE = re.compile(r'(?i)\bcity\s+(?:drive|driving|tour|walk)|\b(?:drive|driving|tour)\s+'
                             r'(?:in|through|around)\s+(?:the\s+)?city\b')
SIGN_ALIAS_KM = 3  # a city's sign this close to a mapping row is that row by another name: Genova is Genoa


def settlements(lat, lon, km=30):
    """[[name, kind, lat, lon]] of OpenStreetMap's cities, towns, villages and hamlets within km of a point (asked
    per 0.1 degree, kept in SETTLEMENTS); [] when Overpass does not answer."""
    key = f'{round(lat, 1)},{round(lon, 1)},{km}'
    with contextlib.suppress(OSError, ValueError), open(SETTLEMENTS) as f:
        known = json.load(f)
        if key in known:
            return known[key]
    query = (f'[out:json][timeout:90];node[place~"^(city|town|village|hamlet)$"]'
             f'(around:{km * 1000},{round(lat, 1)},{round(lon, 1)});out;')
    for attempt in range(4):
        try:
            r = requests.post(('https://overpass-api.de/api/interpreter',
                               'https://overpass.private.coffee/api/interpreter')[attempt % 2],
                              data={'data': query}, timeout=150, headers={'User-Agent': 'crowd-dataset (TU/e)'})
            places = [[e['tags']['name'], e['tags'].get('place'), e['lat'], e['lon']] for e in r.json()['elements']
                      if e.get('tags', {}).get('name')]
            break
        except (requests.RequestException, ValueError, KeyError):
            time.sleep(20 * (attempt + 1))
    else:
        return []
    with plan_lock(SETTLEMENTS):
        try:
            with open(SETTLEMENTS) as f:
                known = json.load(f)
        except (OSError, ValueError):
            known = {}
        known[key] = places
        with open(SETTLEMENTS + '.tmp', 'w') as f:
            json.dump(known, f)
        os.replace(SETTLEMENTS + '.tmp', SETTLEMENTS)
    return places


def _sign_key(name):
    return _name_key(str(name).replace('ß', 'ss'))


def town_sign_events(read, places):
    """[(second, 'in' or 'out', place name)] of the town signs among a video's road signs (read_signs): a town's name
    read alone, or with its district line, no number and no other name a moment before or after, is its entry sign
    (read twice, or exactly once, or with the district line: OCR misreads); a name read on for over 4 s is a
    direction sign or a caption. The town's name read again with a distance or another town's is its exit sign."""
    found = {}

    def match(word):  # (place name, kind, likeness): same first letter, 0.8 alike (a letter or two misread)
        w = _sign_key(word)
        if w not in found:
            best = None
            if len(w) >= 4 and w not in SIGN_NOT_TOWN:
                for name, kind, *_ in places:
                    k = _sign_key(name)
                    if k and k[0] == w[0] and abs(len(k) - len(w)) <= 3:
                        r = 1.0 if k == w else difflib.SequenceMatcher(None, w, k).ratio()
                        if r >= 0.8 and (best is None or r > best[2]):
                            best = (name, kind, r)
            found[w] = best
        return found[w]

    def wordy(x):
        return re.search(r'[A-Za-zÄÖÜäöü]{3,}', x)
    times = sorted(read, key=float)
    # a channel's mark read in most frames ("Travel Video FJM", also as "Travel", "FJM", "Traval Video FJM") is no
    # sign, and read with every sign it hid them all: none read alone (8S_2qLyZ2k8's "Wangs" at 1:54; user,
    # 2026-11-14: "videos still miss recognition based on signs")
    seen = Counter(k for u in times for k in {_sign_key(x) for x in read[u]} if len(k) >= 4)
    marks = [k for k, n in seen.items() if n >= SIGN_MARK_SHARE * len(times)]

    def mark(x):
        k = _sign_key(x)
        return bool(k) and any(len(k) >= 3 and k in m or difflib.SequenceMatcher(None, k, m).ratio() >= 0.8
                               for m in marks)
    raw = {u: [x for x in read[u] if not mark(x)] for u in times}

    def words_at(u):  # the texts read but the sign's district line and fragments of a longer word read with them
        texts = [x for x in raw[u] if wordy(x) and not SIGN_DISTRICT.match(x)]
        ws = [x.strip(' |)(]![') for x in texts]
        # a name of two words read as two texts side by side ("Bad", "J Ragaz" on Bad Ragaz's sign, TP4rTpAxhRw):
        # joined when together they name a place of more than one word (not with a name in brackets: "Weite",
        # "(Wartau" is Weite in Wartau)
        for i in range(len(ws) - 1):
            if '(' not in texts[i + 1] and (m := match(f'{ws[i]} {ws[i + 1]}')) and re.search(r'[\s-]', m[0]) \
                    and not any((n := match(x)) and n[0] == m[0] for x in ws[i:i + 2]):
                ws[i:i + 2] = [f'{ws[i]} {ws[i + 1]}']
                break
        return [w for w in ws if not any(o != w and _sign_key(o).startswith(_sign_key(w)[:4]) and len(o) > len(w)
                                         for o in ws)]

    # (but a speed limit's bare number: Switzerland puts "50" beside its town signs, 8S_2qLyZ2k8's Wangs; also the
    # start of one read within half a second, the sign leaving the picture: "6" of the "60" over Bad Ragaz's sign,
    # TP4rTpAxhRw)
    def speed(x, u):
        d = re.sub(r'\W', '', x)
        return SIGN_SPEED.match(x) or d.isdigit() and any(
            re.sub(r'\W', '', y).startswith(d) for v in times if abs(float(v) - float(u)) <= 0.5 for y in raw[v]
            if SIGN_SPEED.match(y))
    read = {u: words_at(u) + [x for x in raw[u] if re.search(r'\d', x) and not speed(x, u)] for u in times}
    # (a frame with nothing but a speed limit or the channel's mark is no other sign)
    quiet = {u for u in times if all(SIGN_SPEED.match(x) for x in raw[u])}
    lone = {u for u in times
            if len([x for x in read[u] if wordy(x)]) == 1 and not any(re.search(r'\d', x) for x in read[u])}

    def district_near(t0):  # the sign's district line read within a second ("Lkr. Sigmaringen")
        return any(SIGN_DISTRICT.match(x) for u in times if abs(float(u) - t0) <= 1 for x in raw[u])
    for u in times:  # "Ostrach" with "Sigmaringen" under it: OCR dropped the "Lkr." of the district line
        ws = [x for x in read[u] if wordy(x)]
        if u not in lone and len(ws) == 2 and not any(re.search(r'\d', x) for x in read[u]) \
                and district_near(float(u)) and (first := next((x for x in ws if match(x)), None)):
            read[u] = [first]
            lone.add(u)
    hits = {}
    for u in times:
        for x in read[u]:
            if (m := match(x)):
                hits.setdefault(m[0], []).append(float(u))

    def span(name, t0):  # how long the name is read around t0, gaps under 1.5 s bridged
        a = b = t0
        for h in reversed(hits.get(name, [])):
            if a - 1.5 <= h < a:
                a = h
        for h in hits.get(name, []):
            if b < h <= b + 1.5:
                b = h
        return b - a

    def same_sign(u, name):  # the name again, with at most one more text and no number: its district's name
        ws = [x for x in read[u] if wordy(x)]
        return (not any(re.search(r'\d', x) for x in read[u]) and len(ws) <= 2
                and any((m := match(x)) and m[0] == name for x in ws))

    def other_place(u, m0):  # another place's name read at u: a direction sign's next line
        return any((m := match(x)) and (not m0 or m[0] != m0[0]) for x in read[u] if wordy(x))

    out, cur = [], None
    for u in times:
        t = float(u)
        if u in lone:
            m0 = next((m for x in read[u] if (m := match(x))), None)
            if any(v not in lone and v not in quiet and not (m0 and same_sign(v, m0[0]))
                   and (abs(float(v) - t) <= 1 or other_place(v, m0))
                   for v in times if 0 < abs(float(v) - t) <= SIGN_ALONE_S):
                continue  # a name among others a moment before or after: a direction sign or a shop
        texts = [x.strip(' |)(]![') for x in read[u] if x.strip()]
        words = [x for x in texts if wordy(x)]
        number = any(re.search(r'\d|\bkm\b', x, re.I) for x in texts)
        names = [(x, m) for x in words if (m := match(x))]
        # (a word starting a longer one read within a second is part of it: "Eich" of "Eichstegen", 1T4v66Ec1cg)
        part = len(words) == 1 and any(_sign_key(x) != _sign_key(words[0]) and _sign_key(x).startswith(_sign_key(
            words[0])) for v in times if abs(float(v) - t) <= 1 for x in raw[v])
        if len(words) == 1 and len(names) == 1 and not number and SIGN_NAME.match(words[0]) and not part:
            name, _, likeness = names[0][1]
            twice = any(v != u and abs(float(v) - t) <= 2 and v in lone and (m := match(read[v][0])) and m[0] == name
                        for v in times)
            if (likeness < 1 and not twice and not district_near(t)) or span(name, t) > 4:
                continue
            if not (out and out[-1][2] == name and t - out[-1][0] < 5):
                out.append((t, 'in', name))
            cur = name
        elif cur and words and out:
            here = [x for x in words if _sign_key(x)[:5] == _sign_key(cur)[:5] or (m := match(x)) and m[0] == cur]
            if here and (number or len(names) >= 2) and t - out[-1][0] > 10:
                out.append((t, 'out', cur))
                cur = None
    return out


def _sign_place(word, places):
    """The place a word read on a sign names exactly (letters only, ß as ss), else None."""
    w = _sign_key(word)
    return next((name for name, *_ in places if _sign_key(name) == w), None) if len(w) >= 3 else None


def _reachable_signs(ev, segs, first, at, kind, pos, df, titled=(), title=''):
    """The town-sign events (town_sign_events) a drive can have passed. Dropped: a town's name read and then again
    with a distance (a signpost, SIGN_PASS_S); in a city drive all but its own town (SIGN_CITY_DRIVE); a suburb of the
    big city driven in (SIGN_SUBURB_KM); one farther from all the towns the title names ([(phrase, (lat, lon), town or
    None)]) than a drive gets since the video's start. Of the rest, the most towns a drive can pass in their order
    (SIGN_REACH_KMH), the title's first place at the start among them when it is the proposal's locality. at:
    (locality, state, country, lat, lon) of the proposal's locality (or the channel's home)."""
    ev = [x for i, x in enumerate(ev)
          if kind.get(x[2]) not in ('town', 'city')
          or not any(y[2] == x[2] and abs(y[0] - x[0]) < SIGN_PASS_S and {y[1], x[1]} == {'in', 'out'}
                     for y in ev[max(0, i - 1):i + 2])]
    here = at[3:5] if at and at[3] is not None else None
    nations = {_name_key(c) for c in df['country'].dropna().unique()}
    if here and first and SIGN_CITY_DRIVE.search(title or '') and _name_key(first[0]) in _name_key(title) \
            and all(_name_key(ph) in nations or _name_key(first[0]) in _name_key(ph)
                    or _km(*q, *here) <= SIGN_REACH_SLACK_KM['city'] for ph, q, _ in titled):
        return [x for x in ev if _same_name(x[2], first[0])]
    if here and first:
        _, row = add_video.get_existing_locality_row(df, *first)
        pop = pd.to_numeric(row.get('population_locality'), errors='coerce') if row is not None else None
        if pop and pop >= SIGN_SUBURB_POP:
            ev = [x for x in ev if _same_name(x[2], first[0]) or kind.get(x[2]) == 'city'
                  or _km(*pos[x[2]], *here) > SIGN_SUBURB_KM * (pop / 100000) ** 0.5]

    def slack(name):
        return SIGN_REACH_SLACK_KM.get(kind.get(name), 2)
    # Pozov, 53 km from Oplany and Poděbrady, 12 min into "Oplany → Poděbrady" (P2Ur0NE0nx0); but a town the title
    # names itself, though not found (MENAGGIO COMO, g--NY-1xlYw); towns only: a region's point is anywhere in it
    # (the "Rhine Valley" of JwZ6oP8eW-c dropped its Gams)
    if (towns := [q for ph, q, town in titled if town and _name_key(ph) not in nations]):
        ev = [x for x in ev if _name_key(x[2]) in _name_key(title) or min(_km(*pos[x[2]], *q) for q in towns)
              <= x[0] / 3600 * SIGN_REACH_KMH + slack(x[2]) + SIGN_REACH_SLACK_KM['city']]
    runs = []  # the drive's unbroken stretches: segments following on within 5 s
    for g in segs:
        if runs and g['start'] <= runs[-1][1] + 5:
            runs[-1][1] = max(runs[-1][1], g['end'])
        else:
            runs.append([g['start'], g['end']])

    def run(t):
        return next((i for i, (a, b) in enumerate(runs) if a - SIGN_LATE_S <= t <= b), None)
    inside = [x for x in ev if run(x[0]) is not None]  # a sign outside the segments makes no stretch: kept as it is
    # (second, place, (lat, lon), kind): the title's first place where the drive starts, then each sign's
    pts = [(segs[0]['start'], first[0], here, 'town')] if here and segs and first and titled \
        and _same_name(titled[0][0], first[0]) else []
    pts += [(t, name, pos[name], kind.get(name)) for t, _, name in inside]

    def reach(a, b):
        if run(a[0]) != run(b[0]) or a[1] == b[1]:  # across a cut anything goes
            return True
        return _km(*a[2], *b[2]) <= (b[0] - a[0]) / 3600 * SIGN_REACH_KMH + slack(a[1]) + slack(b[1])

    def score(c):  # the chain of the most places (ties: the most signs, then the closest to the proposal's locality:
        # Menaggio's sign read twice, not Lugano's direction sign once, g--NY-1xlYw)
        return len({pts[k][1] for k in c}), len(c), -sum(_km(*pts[k][2], *here) for k in c) if here else 0
    best = []
    for i, x in enumerate(pts):
        best.append(max((best[j] for j in range(i) if reach(pts[j], x)), key=score, default=[]) + [i])
    shift = len(pts) - len(inside)
    keep = {id(inside[k - shift]) for k in max(best, key=score, default=[]) if k >= shift}
    return [x for x in ev if run(x[0]) is None or id(x) in keep]


def town_sign_split(p, sig_path, df, home=None):
    """A one-locality proposal in TOWN_SIGN_COUNTRIES split by its town signs (town_sign_events): each town entered
    takes the segment its sign is in (or one starting within 30 s after it, and the segments following on without a
    gap), until its exit sign or the next town's sign, a village at most 300 s, a town 900 (SIGN_TOWN_S); the rest
    stays under the proposal's locality. A hamlet's sign counts only for a hamlet of the mapping (Staig, not every
    Oberweiler passed). Returns whether it split."""
    ents = p.get('entries') or []
    if len(ents) != 1 or p.get('route') or ents[0].get('gps') or ents[0].get('chapters') or not sig_path \
            or not os.path.exists(sig_path) or 'signs' not in np.load(sig_path).files:
        return False
    segs = sorted(ents[0]['segments'], key=lambda g: g['start'])
    if not segs or any(g.get('decision') or g.get('applied') for g in segs):
        return False
    first = ents[0].get('locality')
    country = first[2] if first else town_sign_country(p.get('title'), home[2] if home else None)
    if country not in TOWN_SIGN_COUNTRIES:
        return False
    # around the proposal's locality and the channel's home both: a first guess from a direction sign is off
    # (ZLskCAezdYs: Sigmaringen, 35 km from the Altshausen it drives into)
    at = _locality_anchor(first, df) if first else None
    anchors = [a[3:5] for a in (at, home) if a and a[3] is not None]
    # ... and around the places the title names, regions too: "Allgäu" is 120 km from the channel's home, and
    # its "Oberstdorf" sign matched an Oberdorf near home (Hha1wy7hGto; user, 2026-10-28)
    code = _iso2(country)
    titled = [(phrase, h[4:6], h[0]) for phrase in place_phrases(p.get('title') or '')[:3]
              if code and (h := _osm_place(phrase, (code,))) and h[4] is not None]
    anchors += [x for _, x, _ in titled]
    places = list({x[0] + str(x[2]): x for a in dict.fromkeys(anchors) for x in settlements(*a)}.values())
    if not places:
        return False
    rows = df[df['country'] == country]
    countries = {_iso2(c): c for c in df['country'].dropna().unique()}
    kind, pos = {x[0]: x[1] for x in places}, {x[0]: (x[2], x[3]) for x in places}

    def locality(name):  # the mapping's locality of that name right there (also written another way), else new
        # the proposal's own town by its sign: the same entry, though only the title gave its state (Jenins, GR
        # alternated with a Jenins of no state at each of its 16 signs, jXfTGRPt3TY)
        if first and _same_name(first[0], name) and (not at or at[3] is None or _km(*pos[name], *at[3:5]) <= 5):
            return list(first)
        # in the country it lies in, a town over the border too (Eschen is Liechtenstein's, Bürs Austria's: both came
        # as Swiss towns in tvfjm), with its state: a new town had none (Mels, Wangs, Maienfeld; user, 2026-11-14:
        # "localities in tvfjm miss cantons")
        lat, lon = pos[name]
        box = (df['lat'].astype(float) - lat).abs().lt(0.1) & (df['lon'].astype(float) - lon).abs().lt(0.15)
        for r in df[box].itertuples():
            if _same_name(r.locality, name) and _km(lat, lon, float(r.lat), float(r.lon)) <= 5:
                return [r.locality, r.state if isinstance(r.state, str) else None, r.country]
        # a city's own name for the mapping's English one: Genova is Genoa (xPIVypfrfro)
        near = [(_km(lat, lon, float(r.lat), float(r.lon)), r) for r in df[box].itertuples()]
        if kind.get(name) == 'city' and (r := min(near, key=lambda x: x[0], default=(None, None))[1]) is not None \
                and _km(lat, lon, float(r.lat), float(r.lon)) <= SIGN_ALIAS_KM:
            return [r.locality, r.state if isinstance(r.state, str) else None, r.country]
        code, region_code, region = _country_region_at(lat, lon) or (None, None, None)  # none when OSM refuses
        there = countries.get(code, country) if code else country
        near = df[df['country'] == there]
        state = None
        if (region_code or region) and near['state'].notna().mean() > 0.5:  # where the mapping writes states
            state = _mapping_state(region, near, there)
            if state not in set(near['state']) and region_code:
                state = _mapping_region(region_code, near, pos[name])
        # OpenStreetMap's "Malans GR" is the mapping's Malans of GR
        return [re.sub(rf'\s+{re.escape(state)}$', '', name) if state else name, state, there]
    read = json.loads(str(np.load(sig_path)['signs']))
    ev = []
    for t, what, name in town_sign_events(read, places):
        if kind.get(name) == 'hamlet' and not any(_same_name(n, name) for n in rows['locality']):
            # a hamlet's sign names its Gemeinde under it: the drive is in that ("Kasernen / Gde. Berg",
            # 35ao15Ju1Nk; user, 2026-10-27)
            name = next((n for u in read if abs(float(u) - t) <= 1 for x in read[u]
                         if not SIGN_DISTRICT.match(x.strip(' ()')) and (n := _sign_place(x, places)) and n != name
                         and kind.get(n) in ('village', 'town', 'city')), None)
            if not name:
                continue
        ev.append((t, what, name))
    ev = _reachable_signs(ev, segs, first, at or home, kind, pos, df, titled, p.get('title') or '')
    stretches, signs = [], []
    for i, (t, what, name) in enumerate(ev):
        # with no locality to keep, a segment after a sign is in its town as long as its stretch could run: the
        # drive entered Kasernen (Gemeinde Berg) at 13:42, its segment starts at 15:01 after a rural cut
        # (35ao15Ju1Nk; user, 2026-10-27)
        late = SIGN_LATE_S if first else SIGN_EMPTY_LATE_S
        seg = next((g for g in segs if g['start'] - late <= t < g['end']
                    and not any(t < x[0] < g['start'] for x in ev)), None) if what == 'in' else None
        if not seg:
            continue
        end = seg['end']
        for g in segs:  # segments that follow on without a gap: a stop or a split, still in town
            if end <= g['start'] <= end + 5:
                end = g['end']
        nxt = ev[i + 1][0] if i + 1 < len(ev) else float('inf')
        stretches.append((int(t), int(min(end, nxt, max(t, seg['start']) + SIGN_TOWN_S.get(kind.get(name), 300))),
                          locality(name)))
        # the signs that put the stretch there, shown under its locality on the review page (user, 2026-11-14)
        signs.append([[int(t), 'start']] + ([[int(nxt), 'end']] if nxt <= stretches[-1][1] else []))
    if not stretches or all(loc == list(first or []) for *_, loc in stretches):
        return False  # no sign but its own town's: nothing to split
    towns, rest = split_by_stretches(segs, stretches), []
    for g in segs:
        x = g['start']
        for a, b in sorted((max(a, g['start']), min(b, g['end'])) for a, b, _ in stretches
                           if a < g['end'] and b > g['start']) + [(g['end'], g['end'])]:
            if a - x >= 5:
                rest.append({'start': int(x), 'end': int(a), 'night': g['night']})
            x = max(x, b)
    same = next((e for e in towns if first and e['locality'] == list(first)), None)
    if same:
        joined = []
        for g in sorted(same['segments'] + rest, key=lambda g: g['start']):
            # its stretch and the rest meet within one segment: one piece again (a cut between segments stays)
            if joined and g['start'] == joined[-1]['end'] and g['start'] not in {x['start'] for x in segs} \
                    and g['night'] == joined[-1]['night'] and set(g) == set(joined[-1]) == {'start', 'end', 'night'}:
                joined[-1]['end'] = g['end']
            else:
                joined.append(g)
        same['segments'] = joined
    elif rest:
        towns.insert(0, {**ents[0], 'segments': rest})
    for (_, _, loc), read in zip(stretches, signs):
        if (e := next((e for e in towns if e.get('locality') == loc), None)) is not None:
            e['signs'] = sorted({tuple(x) for x in e.get('signs', []) + read})
    p['signs_from'] = ents  # for the chapters, which name the towns better when they do (JszmgYHlqug)
    p['entries'] = towns
    p['note'] = (f"{p.get('note') or ''}; localities from the town signs (check them): " + ', '.join(
        f'{loc[0]} from {a // 60}:{a % 60:02d}' for a, _, loc in stretches)).lstrip('; ')
    return True


# the street names road signs give (Fuqing Rd., Jianshe Rd. N on a gantry in SzoUziKlB8Y, Chengdu; user, 2026-10-28:
# "is it possible to map videos to cities based on detection of such signs?"): a name read with a street word after
# it ("Bosley Ave", "Woolner Rd") or before it ("Calle 49B", "Jalan Sudirman")
STREET_SUFFIX = {'rd': 'Road', 'road': 'Road', 'st': 'Street', 'street': 'Street', 'ave': 'Avenue', 'av': 'Avenue',
                 'avenue': 'Avenue', 'blvd': 'Boulevard', 'boulevard': 'Boulevard', 'expwy': 'Expressway',
                 'expressway': 'Expressway', 'hwy': 'Highway', 'highway': 'Highway', 'dr': 'Drive', 'drive': 'Drive',
                 'ln': 'Lane', 'lane': 'Lane', 'way': 'Way', 'pkwy': 'Parkway', 'parkway': 'Parkway', 'pl': 'Place',
                 'place': 'Place', 'ct': 'Court', 'court': 'Court', 'cres': 'Crescent', 'crescent': 'Crescent',
                 'tce': 'Terrace', 'terrace': 'Terrace', 'sq': 'Square', 'square': 'Square', 'pike': 'Pike',
                 'str': 'Straße', 'strasse': 'Straße', 'straße': 'Straße', 'weg': 'Weg', 'allee': 'Allee',
                 'platz': 'Platz', 'gasse': 'Gasse', 'damm': 'Damm', 'caddesi': 'Caddesi', 'cad': 'Caddesi',
                 'sokak': 'Sokak', 'bulvari': 'Bulvarı', 'bulvarı': 'Bulvarı', 'dajie': 'Dajie', 'jie': 'Jie',
                 'lu': 'Lu', 'dadao': 'Dadao'}
STREET_PREFIX = {'calle': 'Calle', 'avenida': 'Avenida', 'av': 'Avenida', 'rua': 'Rua', 'rue': 'Rue', 'via': 'Via',
                 'viale': 'Viale', 'corso': 'Corso', 'jalan': 'Jalan', 'jl': 'Jalan', 'duong': 'Đường',
                 'đường': 'Đường', 'ul': 'ulica', 'ulica': 'ulica', 'soi': 'Soi', 'thanon': 'Thanon',
                 'carrera': 'Carrera', 'cra': 'Carrera', 'avenue': 'Avenue', 'boulevard': 'Boulevard'}
STREET_NUMBERED = {'Calle', 'Carrera', 'Avenida'}  # "Calle 49B" is a name; "via 695" is no street
STREET_DIRS = {'n': 'North', 's': 'South', 'e': 'East', 'w': 'West', 'north': 'North', 'south': 'South',
               'east': 'East', 'west': 'West'}
# words of a caption, a shop or a traffic sign, not of a street's name: "Community Drive Tour", "DRIVE THRU"
STREET_NOT_NAME = re.compile(r'(?i)\b(?:tour|thru|through|real|time|scenic|community|views?|suburban|one|the|this|'
                             r'next|exit|only|lane|left|right|keep|stop|slow|speed|limit|ahead|end|no|entry|'
                             r'entrance|toll|parking|drive|road|street|avenue|way|north|south|east|west|via)\b')
_STREET_WORD = r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ'’.-]+"
STREET_AFTER = re.compile(rf"\b({_STREET_WORD}(?:\s+{_STREET_WORD}){{0,2}})\s+({'|'.join(STREET_SUFFIX)})\b\.?"
                          r"(?:\s+(N|S|E|W|North|South|East|West)\b\.?)?", re.IGNORECASE)
STREET_BEFORE = re.compile(rf"(?:^|\W)({'|'.join(STREET_PREFIX)})\.?\s+((?:\d+\s?[A-Za-z]?\b)|"
                           rf"{_STREET_WORD}(?:\s+{_STREET_WORD}){{0,2}})", re.IGNORECASE)
# a vote: the place where the most different street names read have a street (or a station named after one: Chengdu's
# streets are in Chinese, its metro's "Jianshe North Road" in English too) within STREET_NEAR_KM of one point, at least
# STREET_MIN_NAMES of them, within STREET_HOME_KM of the channel's home (else STREET_MIN_NAMES + 1), and no other place
# as many. Of 386 reviewed videos with two names or more read (EasyOCR on GPU workers) it placed 147: 133 within 20 km
# of the reviewer's locality (the rest mostly a suburb: Bray for Dublin, Fairfield for Sydney), 14 wrong
STREET_NEAR_KM, STREET_MIN_NAMES, STREET_HOME_KM, STREET_MAX_NAMES = 5, 2, 150, 12
STREET_CLASSES = {'highway', 'railway', 'public_transport'}


def street_names(read):
    """Counter of the street names in road signs read ({second: [texts]}): in how many frames each is read."""
    out = Counter()
    for texts in read.values():
        seen = set()
        for text in texts:
            text = re.sub(r'[\[\](){}|:;!?=`"_*]+', ' ', text).strip()
            for m in STREET_AFTER.finditer(text):
                name = m.group(1).strip(" .'-")
                if len(re.sub(r'\W', '', name)) < 4 or all(STREET_NOT_NAME.fullmatch(w) for w in name.split()):
                    continue
                name = ' '.join(w if w.isupper() and len(w) <= 3 else w.capitalize() for w in name.split())
                seen.add(f'{name} {STREET_SUFFIX[m.group(2).lower()]}'
                         + (f' {STREET_DIRS[m.group(3).lower()]}' if m.group(3) else ''))
            for m in STREET_BEFORE.finditer(text):
                kind, name = STREET_PREFIX[m.group(1).lower()], m.group(2).strip(" .'-")
                if re.search(r'\d', name):
                    if kind not in STREET_NUMBERED:
                        continue
                elif len(name) < 4 or all(STREET_NOT_NAME.fullmatch(w) for w in name.split()):
                    continue
                seen.add(f'{kind} {name.title()}')
        out.update(seen)
    return out


@_remembered
def _street_points(name, code):
    """((lat, lon), ...) of the streets of that name in the country of ISO code (OpenStreetMap, up to 40), and of
    stations and stops named after it."""
    found = _nominatim('geocode', name, exactly_one=False, limit=40, country_codes=[code.lower()], language='en',
                       timeout=20) or []
    return tuple((r.latitude, r.longitude) for r in found if r.raw.get('class') in STREET_CLASSES)


def street_vote(points, home=None):
    """(lat, lon, names agreeing) of where the street names' points ({name: [(lat, lon)]}) agree (see STREET_NEAR_KM),
    else None."""
    if home:
        points = {n: q for n, p in points.items()
                  if (q := [x for x in p if _km(*x, home[0], home[1]) <= STREET_HOME_KM])}
    need = STREET_MIN_NAMES if home else STREET_MIN_NAMES + 1

    def agree(lat, lon):
        return frozenset(n for n, p in points.items() if any(_km(lat, lon, *x) <= STREET_NEAR_KM for x in p))
    best = max(((lat, lon, agree(lat, lon)) for p in points.values() for lat, lon in p), key=lambda x: len(x[2]),
               default=None)
    if not best or len(best[2]) < need:
        return None
    if any(_km(lat, lon, best[0], best[1]) > 3 * STREET_NEAR_KM and len(agree(lat, lon)) >= len(best[2])
           for p in points.values() for lat, lon in p):
        return None  # as many somewhere else
    mid = [min(points[n], key=lambda x: _km(best[0], best[1], *x)) for n in best[2]]
    return sum(x for x, _ in mid) / len(mid), sum(y for _, y in mid) / len(mid), sorted(best[2])


def street_town(sig_path, df, home=None):
    """([locality, state, country], names agreeing) the street names on a video's road signs (signs, else head_signs
    in its signals) put it in, in the country of the channel's home; None without a home, sign text or a vote."""
    files = np.load(sig_path).files if sig_path and os.path.exists(sig_path) else []
    key = next((k for k in ('signs', 'head_signs') if k in files), None)
    code = home and common.get_iso2_country_code(common.correct_country(home[2]))
    if not key or not code:
        return None
    names = [n for n, _ in street_names(json.loads(str(np.load(sig_path)[key]))).most_common(STREET_MAX_NAMES)]
    if len(names) < STREET_MIN_NAMES:
        return None
    points = {}
    for n in names:
        found = _street_points(n, code)
        base = re.sub(r' (?:North|South|East|West)$', '', n)  # "Jianshe Road North" as "Jianshe Road" too
        if not found and base != n:
            found = _street_points(base, code)
        if found:
            points[n] = found
    vote = street_vote(points, home[3:5])
    if not vote or not (hit := _osm_reverse(round(vote[0], 4), round(vote[1], 4))):
        return None
    loc = _hit_locality((*hit[:4], vote[0], vote[1], 0.0, hit[4]), df, {hit[2]: home[2]}, vote[:2])
    return (loc, vote[2]) if loc else None


def note_signs(p, signs):
    """Add the towns road signs name (sign_towns), each at its first sign, to a proposal's note, once."""
    if not signs or 'road signs:' in (p.get('note') or ''):
        return
    first = {}
    for t, loc, welcome in signs:
        first.setdefault((loc[0], welcome), t)
    p['note'] = (f"{p.get('note') or ''}; road signs: " + ', '.join(
        f"{'welcome to ' if w else ''}{name} {t // 60}:{t % 60:02d}"
        for (name, w), t in sorted(first.items(), key=lambda kv: kv[1])[:15])).lstrip('; ')


def pin_town(stretches, t, loc):
    """The stretches with a town's own moved to start at t, where a sign welcomes the drive to it: until its
    estimated end, or as long as estimated from t when that end is past; the time before is no longer its. A town
    not on the route takes the rest of the town stretch t is in."""
    old = next(((a, b) for a, b, x in stretches if x and tuple(x) == tuple(loc)), None)
    if not old:  # a town the route's points missed (OkEXG95VyKk: New Haven, its points in West Haven): it takes
        # the town stretch the sign is in from there
        old = next(((t, b) for a, b, x in stretches if x and a <= t < b), None)
        if not old:
            return stretches
    end = old[1] if old[1] > t else t + (old[1] - old[0])
    # the town the drive starts in keeps its time before the sign: cU9tr6GwbTI starts at Arambol Beach, its "Welcome
    # to Arambol" at 2:37 (user, 2026-11-16: its 1:52-2:37 approved as Arambol)
    if old[0] <= min(a for a, _, _ in stretches) < t:
        t = old[0]
    out = [(lo, hi, x) for a, b, x in stretches if not (x and tuple(x) == tuple(loc))
           for lo, hi in ((a, min(b, t)), (max(a, end), b)) if hi > lo]
    return sorted(out + [(t, end, loc)], key=lambda s: s[0])


def ends_in_towns(stretches, segs, title, df, home=None, route_ends=None):
    """The stretches with the proposal's first segment in the drive's start town A and its last in the end town B
    where the route has them as rural road (wAseuJ91-S4, "Kansas City (Legends Outlets) to Lawrence, KS": the
    outlets lie beyond the disc _urban gives Kansas City; the first segment, 0:01-6:55 after the rural and highway
    cuts, is the reviewer's Kansas City, the last, 23:02-35:02, their Lawrence; user, 2026-10-13)."""
    # ... A and B as the route found them, where it did (ko9x6g6WNXo: its linked route starts in Strandhill, which
    # the title's "Killaspugbrone, Co. Sligo" is the parish of; reviewed)
    ends = drive_ends(title, df, home)
    if not ends or not segs:
        return stretches
    (_, start), (_, end) = ends
    start, end = ((route_ends[0] or start), (route_ends[1] or end)) if route_ends else (start, end)
    first, last = min(segs, key=lambda x: x['start']), max(segs, key=lambda x: x['end'])

    def loc_at(t):
        return next((loc for a, b, loc in stretches if a <= t < b), stretches[-1][2])
    out = list(stretches)
    if start and loc_at(first['start']) is None:
        cut = first['end']
        out = [(0, cut, start)] + [(max(a, cut), b, loc) for a, b, loc in out if b > cut]
    if end and loc_at(max(last['end'] - 1, 0)) is None and last is not first:
        cut = last['start']
        out = [(a, min(b, cut), loc) for a, b, loc in out if a < cut] + [(cut, float('inf'), end)]
    # ... and so are a short first and last segment (END_PIECE_S) that rural or highway footage left out (a gap of
    # ROLE_GAP_S or more) parts from the rest: the border the driving time estimates fell inside them (fw3zM-XDdkM:
    # 19:16-20:52, after the road into Cisnădioara, was Cisnădie, and Tălmaciu ended at 2:58 of 3:52; user,
    # 2026-10-23). Of 254 reviewed drives split along a route this changes 6: 4 better (+222 s), 2 worse (-57 s); with
    # no limit a long end piece through the next town too (Yonkers to New York City: -318 s)
    order = sorted(segs, key=lambda x: x['start'])

    def end_piece(seg):
        return seg['end'] - seg['start'] <= END_PIECE_S
    if start and len(order) > 1 and order[1]['start'] - order[0]['end'] >= ROLE_GAP_S and end_piece(order[0]):
        cut = order[0]['end']
        out = [(0, cut, start)] + [(max(a, cut), b, loc) for a, b, loc in out if b > cut]
    if end and len(order) > 1 and order[-1]['start'] - order[-2]['end'] >= ROLE_GAP_S and end_piece(order[-1]):
        cut = order[-1]['start']
        out = [(a, min(b, cut), loc) for a, b, loc in out if a < cut] + [(cut, float('inf'), end)]
    return out


END_PIECE_S = 300  # a first or last segment this short, across a gap, is in the drive's start or end town


def _locality_anchor(loc, df):
    """(locality, state, country, lat, lon) of a mapping locality, like a channel's home, else None."""
    if not loc:
        return None
    _, row = add_video.get_existing_locality_row(df, *loc)
    return None if row is None else (loc[0], loc[1], loc[2], float(row['lat']), float(row['lon']))


def _route_end(name, ends):
    """The end of a drive (a locality) that name is, else None."""
    return next((list(e) for e in ends if _name_key(e[0]) == _name_key(name)), None)


def _end_or_town(name, ends, around, df):
    """The end of a drive that name is (_route_end), else the town of that name near around (town_near)."""
    return _route_end(name, ends) or town_near(name, around, df)


CHAPTER_STOP_KM = 150  # ... at least this far: a chapter's time is the video's, of an edited drive (uAwnvc-GHZY:
# Narooma to Eden, 95 km, in 30 min)


class ChapterTowns:
    """For chapter_localities, outside TOWN_SIGN_COUNTRIES: the town a chapter that is just a place name
    (chapter_place) is, looked up near the last one found, from the video's town (or start) on, farther the longer
    the drive since (LEG_KMH, at least CHAPTER_STOP_KM), and only a town of that very name: a sight or a junction
    near one is none (zvCKHw9rKPg's "Awaza Junction"). A chapter ending in a drive's end names it ("Finish at Glen
    Waverley Melbourne"). y_BHQC-sXCg: Lovište, Viganj, Kućište, Orebić; uAwnvc-GHZY: Sydney to Melbourne by
    Stanwell Park, Wollongong, ..., Sale (user, 2026-12-01: "chapter names show localities", "towns on the way are
    chapter names"). when: the start of the chapter asked about, which chapter_localities sets."""

    def __init__(self, ends, around, df):
        self.ends, self.around, self.df = list(ends), tuple(around), df
        self.when = self.since = 0
        # a place within the video's own town is part of it: the barangays of a drive in Cotabato ("Tamontaka to
        # Downtown"; DiRrfFcWyYQ, reviewed as Cotabato), its "Cotabato City"
        row = add_video.get_existing_locality_row(df, *around[:3])[1]
        if row is None:  # ... also by another name of it ("Cotabato City": 5kvZiki1R0A)
            key = _name_key(around[0])
            row = next((r for r in df[df['country'] == around[2]].to_dict('records') if key in {
                _name_key(x) for x in add_video._parse_flat_list_cell(r.get('locality_aka'))}), None)
        pop = pd.to_numeric((row or {}).get('population_locality'), errors='coerce')
        self.home, self.reach = tuple(around), _town_km(float(pop)) if pd.notna(pop) and pop > 0 else 2
        self.regions = {_name_key(x.name) for x in _subdivisions(_iso2(around[2]))} \
            | {_name_key(x) for x in add_video.US_STATE_CODES}

    def _km(self):
        return int(min(LEG_KMH * 3, max(CHAPTER_STOP_KM, (self.when - self.since) / 3600 * LEG_KMH)))

    def passes(self, loc):
        """Whether a mapping locality a chapter names is on the way (an end of the drive always): then the next
        is looked up near it."""
        if (at := _locality_anchor(loc, self.df)) is None or pd.isna(at[3]):
            return True
        if any(_name_key(e[0]) == _name_key(loc[0]) and e[2] == loc[2] for e in self.ends) \
                or _km(self.around[3], self.around[4], at[3], at[4]) <= self._km():
            self.around, self.since = (*self.around[:3], at[3], at[4]), self.when
            return True
        return False

    def __call__(self, name):
        if end := next((list(e) for e in self.ends if re.search(rf'(?<!\w){re.escape(e[0])}$', name.strip(), re.I)),
                       None):
            return end
        if not (place := chapter_place(name)):
            return None
        # a state or a country is no town: "Alabama" on a drive from Biloxi (IZkWt0fWvEA), there is an Alabama, NY
        if _name_key(place) in self.regions or title_countries(place):
            return None
        km = self._km()
        if not (hit := _town_near(place, self.around, km, True)) or _name_key(hit[0]) != _name_key(place):
            return None
        loc = town_near(place, self.around, self.df, km, True)
        self.around, self.since = (*self.around[:3], hit[1], hit[2]), self.when
        # (also the video's town as written another way: "Puchenii Moșneni" is Puchenii-Moșneni, LDdA8b54Zqs)
        squash = lambda x: re.sub(r'[\W_]+', '', _name_key(x))  # noqa: E731 (spaces and hyphens aside)
        same = bool(loc) and squash(loc[0]) == squash(self.home[0])
        return list(self.home[:3]) if same or _km(*self.home[3:5], hit[1], hit[2]) <= self.reach else loc


def town_near(name, home, df=None, km=60, bare=False):
    """[locality, state, country] of the town a place of that name near the channel's home (within km) is: itself,
    or for a neighbourhood the city it is part of (Echo Park is Los Angeles). A small town not in the mapping (df) next
    to a big city counts as that city, as for titles (Beverly Hills is Los Angeles: _metro_city)."""
    hit = _town_near(name, home) if km == 60 and not bare else _town_near(name, home, km, bare)
    if not hit:
        return None
    town, lat, lon, osm_state = (*hit, None)[:4]  # results remembered before the state came as (town, lat, lon)
    rows = df[df['country'] == home[2]] if df is not None else None
    # the town's own state, as the mapping writes it (-VqR0H2f-JY: Zushi is in Kanagawa, not in Tokyo like home)
    state = _mapping_state(osm_state, rows, home[2]) or home[1]
    if rows is not None:
        known = (rows['locality'].map(_name_key).eq(_name_key(town))  # in that state: Pasadena, TX is another
                 & (rows['state'].isna() | rows['state'].eq(state))).any()
        if not known and (metro := _metro_city(town, (lat, lon), rows, state)):
            return metro
    return [town, state, home[2]]


def _mapping_state(osm_state, rows, country):
    """An OpenStreetMap state ("Kanagawa Prefecture", "California") as the mapping writes it ("Kanagawa", "CA"),
    else None."""
    if not osm_state:
        return None
    if country == 'United States':
        return add_video.US_STATE_CODES.get(osm_state.lower())
    bare = re.sub(r'\s+(?:Prefecture|Province|State|Region|Governorate|County)$', '', osm_state)
    states = set(rows['state'].dropna().unique()) if rows is not None else set()
    known = {_name_key(s): s for s in states}
    # (a name in two languages, "Valais/Wallis", is either: Bs8KDqeeSEE's Sion came as a second Sion of no "VS")
    names = [bare] + [x.strip() for x in bare.split('/') if '/' in bare]
    # the mapping may write the code: "New South Wales" is NSW; in a country whose localities mostly carry codes, a
    # code none has yet too, before a name some row carries ("Thurgau" went in for Kreuzlingen, "St. Gallen" was
    # guessed for Ebnat-Kappel among SG rows: _uefMwgb9IM; user, 2026-11-15: "cantons are given with 2-letter codes")
    iso2 = common.get_iso2_country_code(common.correct_country(country))
    subs = list((iso2 and _subdivisions(iso2)) or [])
    keys = {_name_key(x) for x in names}
    code = next((sub.code.split('-')[1] for sub in subs
                 if _name_key(sub.name) in keys or any(_name_key(x) in keys for x in sub.name.split('/'))), None)
    labels = rows['state'].dropna() if rows is not None else []
    if code and len(labels) and labels.isin({sub.code.split('-')[1] for sub in subs}).mean() > 0.5:
        return code
    if (hit := next((known[_name_key(x)] for x in names if _name_key(x) in known), None)):
        return hit
    return code if code in states else bare


@_remembered
def _town_near(name, home, km=60, bare=False):
    """(town, lat, lon) of a place of that name near home (within km): OpenStreetMap tells a town from a
    neighbourhood (and gives the city it is part of); GeoNames calls both a section of a populated place. bare: a
    suburb in no city is a town of its own (country towns in Australia: Stanwell Park, Cann River)."""
    d = max(1, km / 100)  # degrees around home to search in
    r = _nominatim('geocode', f'{name}, {home[2]}', featuretype='settlement', addressdetails=True, language='en',
                   timeout=15, viewbox=[(home[3] - d, home[4] - d), (home[3] + d, home[4] + d)], bounded=True)
    if r is None or _km(home[3], home[4], r.latitude, r.longitude) > km:
        return None
    address = r.raw.get('address', {})
    if _osm_type(r.raw) in ('city', 'town', 'village', 'municipality'):
        town = name
    else:
        town = _osm_names(address.get('city') or address.get('town') or address.get('village'))[0]
        if bare and not town and _osm_type(r.raw) in ('suburb', 'city_district', 'quarter', 'hamlet', 'locality'):
            town = name
    # "Kamakura-shi" is Kamakura: a Japanese city's, ward's or town's suffix is no part of its name
    town = re.sub(r'-(?:shi|ku|cho|chō|machi|mura|gun)$', '', town or '') or None
    return (town, r.latitude, r.longitude, address.get('state') or address.get('province')) if town else None


def _km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return float(6371 * 2 * np.arcsin(np.sqrt(a)))


FAR_KM = 500  # a known place named in a description this far from the channel's home: its namesake near home?
ABROAD_KM = 1000  # a title place in another country counts only this close to the channel's home


def near_context(row, p, e, df, km=60):
    """Whether the place of mapping row is within km of the title's locality or of the video's other entries:
    then it is the one meant, no namesake near the channel's home (user, 2026-10-13: fUlJsPo_04c's La Jolla
    chapter among Del Mar and Encinitas ones of a "San Diego Coast" drive is no La Jolla near Los Angeles)."""
    around = [x['locality'] for x in p.get('entries', []) if x is not e and x.get('locality')]
    if (named := _title_locality(p.get('title') or '', df)):
        around.append(named)
    for loc in around:
        other = add_video.get_existing_locality_row(df, *loc)[1]
        if other is None or other['id'] == row['id']:  # the place itself says nothing about which one it is
            continue
        if _km(float(row['lat']), float(row['lon']), float(other['lat']), float(other['lon'])) <= km:
            return True
    return False


def _place_near(name, iso2, lat, lon, km=60):
    """True when GeoNames knows a populated place called name within km of (lat, lon)."""
    try:
        r = requests.get('http://api.geonames.org/searchJSON', timeout=15, params={
            'name_equals': name, 'country': iso2, 'featureClass': 'P', 'maxRows': 50,
            'username': common.get_secrets('geonames_username')})
        places = r.json().get('geonames', [])
    except (requests.RequestException, ValueError, KeyError):
        return False
    return any(_km(lat, lon, float(p['lat']), float(p['lng'])) <= km for p in places)


def filmed_countries(channels, df):
    """The countries the plan's channel already has localities in, in the mapping: a travel channel's trips."""
    if not channels:
        return set()
    own = df['channel'].astype(str).str.contains(channels.most_common(1)[0][0], regex=False)
    return set(df.loc[own, 'country'].dropna())


def channel_home(channel_id, df, plan, country=None):
    """(locality, state, country, lat, lon) where a channel mostly films: from its videos already in the mapping
    and localities set by hand in the plan, else from title guesses; None if nothing points anywhere. With the
    channel's country, a place in it comes first: vancouverdrive films trips to New York too, but lives in
    Vancouver."""
    counts = Counter()
    for _, row in df.iterrows():
        n = sum(add_video._normalize_optional_text(c) == channel_id
                for c in add_video._parse_flat_list_cell(row.get('channel', '')))
        if n:
            counts[(row['locality'], row['state'] if isinstance(row['state'], str) else None, row['country'])] += n
    for p in plan.values():
        for e in p.get('entries', []):
            if e.get('locality') and not e.get('guessed'):
                counts[tuple(e['locality'])] += 1
    if not counts:
        counts = Counter(tuple(e['locality']) for p in plan.values()
                         for e in p.get('entries', []) if e.get('locality'))
    ranked = sorted(counts.most_common(), key=lambda kv: country is not None and kv[0][2] != country)
    for (locality, state, where), _ in ranked:
        _, row = add_video.get_existing_locality_row(df, locality, state, where)
        if row is not None:
            return locality, state, where, float(row['lat']), float(row['lon'])
    return None


def find_reuploads(sigs, upload_dates):
    """{later video: earlier video} for uploads whose footage is the same (near-identical brightness traces)."""
    def day(vid):
        d = upload_dates.get(vid) or '01011900'
        return d[4:], d[2:4], d[:2]

    ids = sorted(sigs, key=day)
    dupes = {}
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            x, y = sigs[a]['sky'], sigs[b]['sky']
            n = min(len(x), len(y))
            if b not in dupes and abs(len(x) - len(y)) < 20 * FPS and n > 1 and np.corrcoef(x[:n], y[:n])[0, 1] > 0.98:
                dupes[b] = a
    return dupes


@contextlib.contextmanager
def plan_lock(plan_path):
    """Exclusive lock for reading-and-writing a plan; the review page and channel runs both take it."""
    with open(plan_path + '.lock', 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def one_end_city(title, df, home=None):
    """The locality of a drive "from A to B" with both ends in it, or with one end found and the other not, when a
    shorter part of the other ("Queens Village" or "Queens" of "Queens Village Queens") lies in that same locality,
    or with neither found, when B ends in the name of a big city ("to Elmhurst Queens"); else None."""
    ends = drive_ends(title, df, home)
    m = next((m for r in FROM_TO if (m := r.search(title or ''))), None)
    if not ends or not m:
        return None
    found = [loc for _, loc in ends if loc]
    if len(found) == 2 and found[0] == found[1]:  # "from Midtown East Manhattan to Garment District Manhattan"
        return found[0]
    state = [n.title() for n in add_video.US_STATE_CODES if re.search(rf'\b{re.escape(n)}\b', title, re.I)]
    if not found:
        # "from Corona to Elmhurst Queens": neither end found, but the end's last words name a big city the drive is in
        words = m.group(2).split()
        big = {tuple(r) for r in df.loc[df['population_locality'] >= METRO_POP,
                                        ['locality', 'state', 'country']].itertuples(index=False)}
        for part in [' '.join(words[i:]) for i in range(1, len(words))]:
            if part[:1].isupper() and (loc := place_locality([part] + state[:1], df, home)) and tuple(loc[0]) in big:
                return list(loc[0])
        return None
    if len(found) != 1:
        return None
    words = (m.group(1) if not ends[0][1] else m.group(2)).split()
    for part in [' '.join(words[:i]) for i in range(len(words) - 1, 0, -1)] + [' '.join(words[i:])
                                                                               for i in range(1, len(words))]:
        if part[:1].isupper() and (loc := place_locality([part] + state[:1], df, home)) and list(loc[0]) == found[0]:
            return found[0]
    return None


IN_PLACE = re.compile(r"\b(?:in|en) (?:the )?([A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*){0,3})\s*(?:,|$)")


# Cyrillic in the Latin letters of Serbia, Bosnia and North Macedonia, not the English transliteration of CYRILLIC
CYRILLIC_SR = {**CYRILLIC, 'ч': 'č', 'ш': 'š', 'ж': 'ž', 'ђ': 'đ', 'ћ': 'ć', 'џ': 'dž', 'ц': 'c', 'х': 'h', 'ѓ': 'gj',
               'ќ': 'kj', 'ѕ': 'dz'}


def title_spelling(name, title):
    """The title's own spelling in Latin letters of a town OpenStreetMap names in Cyrillic only: "Сремска Рача" is
    the "Sremska Rača" of "Kuzmin - Sremska Rača, Srem, Srbija" (gTKo0wLb6Ts; user, 2026-12-06), else None."""
    if not name or not title:
        return None
    key, n = _name_key(''.join(CYRILLIC_SR.get(c.lower(), c) for c in name)), len(name.split())
    words = re.findall(r"[^\W\d_][\w'’.-]*", title)
    return next((' '.join(words[i:i + n]) for i in range(len(words) - n + 1)
                 if key and _name_key(' '.join(words[i:i + n])) == key), None)


def not_latin(name):
    """Whether a name has letters of another script than Latin (Chinese, Arabic, Cyrillic); a modifier letter such
    as the okina of Faʻaʻā is neither."""
    return isinstance(name, str) and any(unicodedata.category(c) in ('Lu', 'Ll', 'Lt', 'Lo')
                                         and 'LATIN' not in unicodedata.name(c, '') for c in name)


def told_countries(title):
    """The countries a title names, but as part of a longer name ("Jersey City", "Mt. Lebanon", "Jamaica Queens").
    A country opening the title or a part of it ("Andorra Andorra Center, Gopro", "... / Portugal Fatima Center") is
    the video's label, not part of a name, unless a city or a US state follows ("Jersey City", "Lebanon Tennessee"):
    horsfrontieres' towns were looked up in the channel's other countries (Wbc4NCPr7yA: the description's "Déjà" was
    Deja, Romania; user, 2026-12-02). Of 194 reviewed videos it adds a country to, 145 were approved there, 38
    rejected, 5 elsewhere (3 border crossings, and the two exceptions)."""
    title = title or ''
    out = []
    for c in title_countries(title):
        # by its own name or another the title used ("Budva - Sveti Stefan, Crna Gora": njhaZYFqPPQ)
        e = '|'.join(re.escape(n) for n in [c, *(a for a, x in COUNTRY_ALIASES.items() if x == c)])
        if re.search(rf"\b(?:Mt\.?|Mount|New|East|West|North|South)\s+(?:{e})\b", title):
            continue
        for m in re.finditer(rf"\b(?:{e})\b", title):
            nxt = re.match(r"\s+([A-Z][\w.'’-]*(?:\s+[A-Z][\w.'’-]*)?)", title[m.end():])
            if not nxt or (re.search(r"(?:^|[/|•–—:(]\s*)$", title[:m.start()])
                           and not re.match(r"(?:City|Town|County)\b", nxt.group(1))
                           and not any(w.lower() in add_video.US_STATE_CODES
                                       for w in (nxt.group(1), nxt.group(1).split()[0]))):
                out.append(c)
                break
    return out


def locate_now(p, df, home, sig_path=None, meta=None, boilerplate=frozenset()):
    """The locality of a just-proposed video from its title: split along its route for a drive between towns, else the
    one town its title names, else its chapters (split at them when they name several), else its description
    (meta: the video's details); a video then in one place gets no rural or highway cuts (ONE_PLACE)."""
    e = p['entries'][0]
    # coordinates printed in the picture are ground truth: they decide before the title (user, 2026-10-09)
    if sig_path and split_gps(p, df, os.path.dirname(sig_path)):
        if 'entries' not in p:  # left out: the GPS passes no town
            return
    # a drive between two towns goes by its route, also when the title's guess named one of them (iWbS0H_Prdc:
    # "Lilongwe to Mponela - …" was all Lilongwe)
    # ... and a channel's drive "A - B" at its cut (split_pair)
    elif ((e.get('guessed') and any(r.search(p.get('drive_title') or p.get('title') or '') for r in FROM_TO)
           and split_route(p, df, home, sig_path))
          or ((not e.get('locality') or e.get('guessed')) and p.get('drive_pair') and split_pair(p, df, home))):
        pass
    elif not e.get('locality') and not split_route(p, df, home, sig_path):
        title = p.get('title') or ''
        if (same := one_end_city(title, df, home)):  # "… to Queens Village Queens": part of the end names it
            e['locality'], e['guessed'] = same, True
            p['note'] = f"{p['note']}; locality {same[0]}: both ends of the drive are in it".lstrip('; ')
        elif not any(r.search(title) for r in FROM_TO):
            hits = {tuple(loc): phrase for loc, phrase in title_places(title, df, home)}
            # "by Hillcrest in Queens, New York": the place is part of the city named after "in" (the Hillcrest
            # found on its own is a namesake upstate)
            # in a big city only: "Bellmore in Nassau" is in Nassau County, not in the village of Nassau upstate, so
            # Bellmore is looked up without it
            if (inside := IN_PLACE.search(title)) and place_phrases(title[:inside.start()]):
                big = {tuple(r) for r in df.loc[df['population_locality'] >= METRO_POP,
                                                ['locality', 'state', 'country']].itertuples(index=False)}
                hits = ({loc: ph for loc, ph in hits.items() if ph.split(',')[0] == inside.group(1) and loc in big}
                        or {tuple(loc): ph for loc, ph in place_localities(
                            place_phrases(title[:inside.start()] + title[inside.end(1):]), df, home)})
            if len(hits) > 1 and (city := metro_of_all(list(hits), df)):
                hits = {tuple(city): hits[tuple(city)]}
            if len(hits) == 1:
                (loc, phrase), = hits.items()
                if (start := route_start(loc, phrase, (meta or {}).get('description'), df, home)):
                    loc, phrase = start, f"{phrase}' and the description's route starts at '{start[0]}"
                e['locality'], e['guessed'] = list(loc), True
                p['note'] = f"{p['note']}; locality {loc[0]} from where '{phrase}' is".lstrip('; ')
        # a drive whose ends are no towns, in the town named after its route: "Bike Ride Muxton To Wellington
        # Market, Telford in 4K" is Telford, not Wellington, NZ from a label on the screen (mclOq7VOmRA; user,
        # 2026-12-07: "Telford in title")
        elif (area := ROUTE_AREA.search(title)) and not title_states(area.group(1)) \
                and area.group(1).lower() not in add_video.US_STATE_CODES \
                and not title_countries(area.group(1)) and (loc := _title_locality(area.group(1), df)):
            e['locality'], e['guessed'] = list(loc), True
            p['note'] = f"{p['note']}; locality {loc[0]}: the title's route is in it".lstrip('; ')
    es = p.get('entries') or []
    # (not on a motorway's drive: its labels are a map's or the signs' places ahead, heP1o2HEadk)
    if meta and len(es) == 1 and not es[0].get('locality') and not p.get('route') and sig_path \
            and not motorway_title(meta.get('title')) and 'screen_text' in (sig_files := np.load(sig_path)).files:
        # a town's name on the screen in the opening (QcYf2VZqS-Y: "Sacramento" at 0:26; user, 2026-10-13)
        texts = {float(t): x for t, x in json.loads(str(sig_files['screen_text'])).items()}
        # ... an opening not read (its stream refused) in a video whose signs were read: their first minute, which
        # has its labels too (qmtrDOckk_Q: "Salzburg, Population: 157245" at 0:31; user, 2026-11-14)
        if not texts and 'signs' in sig_files.files:
            texts = {float(t): x for t, x in json.loads(str(sig_files['signs'])).items() if float(t) <= 61}
        # within the states and countries the title names: "Hatcher Pass, Alaska" is no Earth, TX from a map's
        # "Earth" at 0:01 (dqgfuV2HLeE; user, 2026-10-16)
        named_states, named_countries = title_states(meta.get('title') or ''), title_countries(meta.get('title') or '')
        where = df if not (named_states or named_countries) else df[
            df['state'].isin(named_states) | df['country'].isin(named_countries)]
        if (screen := screen_locality(texts, where, sig_path[:-len('_signals.npz')] + '_open.tmp')):
            es[0]['locality'], es[0]['guessed'] = screen[0], True
            p['note'] = (f"{p['note']}; locality {screen[0][0]} from a label on the screen at "
                         f"{int(screen[1]) // 60}:{int(screen[1]) % 60:02d}").lstrip('; ')
    # chapters naming other towns CHAPTER_TOWN_KM from the one the title gave split the drive at them: "TIRANE -
    # ELBASAN" with chapters "Tirana", ..., "Bradashesh" (2A5NEjDZJnE; user, 2026-11-26) was all Tirana. Not a city's
    # own districts or namesakes far off (Hollywood, Shibuya; Garden Grove): of 79 reviewed videos with
    # such chapters, the 8 passing put 6,468 s in the reviewer's locality against the guess's 5,453
    if meta and len(es) == 1 and es[0].get('locality') and es[0].get('guessed') and not p.get('route') \
            and not es[0].get('gps'):
        guess = es[0]['locality']
        near_home = (lambda name: town_near(name, home, df)) if home else None
        stretches = chapter_localities(video_chapters(meta), df, near_home)
        others = {tuple(x[2]) for x in stretches} - {tuple(guess)}
        at = _locality_anchor(guess, df)
        if at and others and all((o := _locality_anchor(list(x), df))
                                 and CHAPTER_TOWN_KM[0] <= _km(at[3], at[4], o[3], o[4]) <= CHAPTER_TOWN_KM[1]
                                 for x in others):
            p['entries'] = split_by_stretches(es[0]['segments'], stretches)
            p['note'] = (f"{p['note']}; localities from the chapters: "
                         + ', '.join(_stretch_label(a, loc) for a, _, loc in stretches)).lstrip('; ')
            es = p.get('entries') or []
    if meta and len(es) == 1 and not es[0].get('locality') and not p.get('route'):
        e = es[0]
        near_home = (lambda name: town_near(name, home, df)) if home else None
        stretches = chapter_localities(video_chapters(meta), df, near_home)
        if len(stretches) == 1:
            e['locality'], e['guessed'] = stretches[0][2], True
            p['note'] = f"{p['note']}; locality {stretches[0][2][0]} from the chapters".lstrip('; ')
        elif stretches:
            p['entries'] = split_by_stretches(e['segments'], stretches)
            p['note'] = (f"{p['note']}; localities from the chapters: "
                         + ', '.join(_stretch_label(a, loc) for a, _, loc in stretches)).lstrip('; ')
        # (in a country the title names, when it names one: "NORD OF ALBANIA, VERMOSH, TAMARE, LEPUSHE" was Rome
        # from its description's playlist links, zLxYk_HNFMs; user, 2026-11-29)
        elif (found := description_locality(meta.get('description'), df, boilerplate)) \
                and (not told_countries(meta.get('title')) or found[2] in title_countries(meta.get('title') or '')):
            # far from the channel's home, the place of that name near home is meant (x_M1WdCQ__8: "Hollywood" in a
            # Los Angeles channel's description is no Hollywood, FL)
            # ... a place in the home country, and only when the description does not name the far one's country:
            # "Willemstad" in a Suriname channel's "Curaçao travel vlog" is no Willemstad in Guyana's village No. 8
            # (Yplg8L9hrkk and 5 more of regiliojadi; user, 2026-11-05)
            row = add_video.get_existing_locality_row(df, *found)[1]
            if (home and row is not None and _km(home[3], home[4], float(row['lat']), float(row['lon'])) > FAR_KM
                    and found[2] not in title_countries(meta.get('description') or '')
                    and (near := place_locality([found[0]], df, home)) and near[0] != list(found)
                    and near[0][2] == home[2]):
                found = near[0]
            e['locality'], e['guessed'] = found, True
            p['note'] = f"{p['note']}; locality {found[0]} from the description".lstrip('; ')
        es = p.get('entries') or []
    # not after a GPS split that left one town (kddS8sGShKA: rural until 95:30, then Laughlin): the GPS decides
    if sig_path and len(es) == 1 and es[0].get('locality') and not p.get('route') and not es[0].get('gps') \
            and not es[0].get('chapters'):
        if (why := motorway_only(p, sig_path)):
            p.pop('entries')
            p['exclude'] = why
        else:
            es[0]['segments'] = one_place_segments(p, sig_path)


# a one-town video whose title names a highway or a road trip still has its rural and highway stretches of this
# long cut (user, 2026-11-13): of 9,432 reviewed one-town videos, in those with such a title the reviewer rejected
# 37 h of such stretches of 10+ min and approved 7.5 h (143 videos); in the others the two were about even. Not in a
# city of METRO_POP or more, whose freeways are its own (user, 2026-11-16): there such cuts held 3.4 h approved and
# 5.2 h rejected (31 videos: Los Angeles, New York, Philadelphia, Istanbul), in smaller towns 4.3 h and 42.9 h
CHAPTER_TOWN_KM = (15, 150)  # see locate_now
ONE_PLACE_HIGHWAY = {**PARAMS, 'quiet_min_s': 600}
# ... and a one-town video that by day is all highway, with no town in the picture, keeps every rural and highway
# cut: "Calais to Croatia by Car - ... - Italy - Venice West to Meolo" (1AJ5FIkNWA4, g4shf; user, 2026-11-25: "videos
# like this are just highway driving. detect them and skip"), guessed as Venice, was proposed all through. Of reviewed
# one-town videos whose street signal says highway this share of the time, by day, with CLIP seeing no town and in a
# town under METRO_POP, the reviewer rejected 739 min (33 videos) and approved 32 (5)
ALL_HIGHWAY_SHARE = 0.95


def all_highway(sig):
    """Whether a video by day is highway driving nearly all through (the street signal's minutes, ALL_HIGHWAY_SHARE)
    with no town scene anywhere (TOWN_SCORE)."""
    if 'street' not in sig or 'town_scene' not in sig or 'sky' not in sig:
        return False
    street = np.asarray(sig['street'], float)
    town = np.asarray(sig['town_scene'], float).reshape(-1, 2)
    if not len(street) or not len(town):
        return False
    k = max(1, 60 // URBAN_EVERY_S)
    minute = np.convolve(street, np.ones(k) / k, mode='same')
    return (np.mean(np.asarray(sig['sky']) >= PARAMS['yolo_day_sky']) >= 0.9
            and np.mean(minute < PARAMS['street_objects']) >= ALL_HIGHWAY_SHARE
            and not (town[:, 1] >= TOWN_SCORE).any())


@lru_cache(maxsize=2)
def _populations(_mtime_ns):
    """{(locality, state, country): population} of the mapping, read again when the file changes."""
    return {(r.locality, r.state if isinstance(r.state, str) else None, r.country):
            pd.to_numeric(r.population_locality, errors='coerce')
            for r in add_video.load_csv(add_video.FILE_PATH).itertuples()}


# ... and a one-town video whose title names a road by its number ("Road A1 E57", "D11", "N2"), in a town under
# METRO_POP, with no town in CLIP's view anywhere and MOTORWAY_SHARE of its minutes highway, is left out
# (6_i9iI_8kRU, "Driving in Slovenia. Road to Ljubljana. Road A1 E57": 89%; user, 2026-11-29: "just highway, don't
# offer such videos"). Of 23 such reviewed videos the reviewer rejected 536 min and approved 17 (2 videos: the
# R104 by Rustenburg, the A0 by Jilava), the user's trade
ROAD_TITLE = re.compile(r'(?<![\w-])(?:[ADEMNRS]|SS|BAB)\s?\d{1,3}(?![\w-])')
MOTORWAY_SHARE = 0.85


def motorway_only(p, sig_path):
    """Why a one-town proposal p is left out as motorway driving all through (see MOTORWAY_SHARE), else None."""
    title = p.get('title') or ''
    loc = ((p.get('entries') or [{}])[0].get('locality')) or []
    # (no CAR_MODEL check: its "E46" takes "E57" for a BMW)
    if not ROAD_TITLE.search(title) \
            or _populations(add_video._mtime_ns(add_video.FILE_PATH)).get(tuple(loc), 0) >= METRO_POP:
        return None
    sig = load_signals(sig_path, title)
    if 'street' not in sig or 'town_scene' not in sig:
        return None
    street, town = np.asarray(sig['street'], float), np.asarray(sig['town_scene'], float).reshape(-1, 2)
    if not len(street) or not len(town) or (town[:, 1] >= TOWN_SCORE).any():
        return None
    k = max(1, 60 // URBAN_EVERY_S)
    share = float(np.mean(np.convolve(street, np.ones(k) / k, mode='same') < PARAMS['street_objects']))
    return (f'motorway driving all through ({share:.0%} of its minutes highway, no town seen, a road number in the '
            'title)') if share >= MOTORWAY_SHARE else None


def one_place_segments(p, sig_path):
    """The segments of a proposal p all in one town, proposed again from its signals without the rural and highway
    cuts (ONE_PLACE: a quiet street of the town is no rural driving), but with the long ones of a highway or road
    trip title (ONE_PLACE_HIGHWAY) outside a city of METRO_POP; p's note keeps only those cuts."""
    title = p.get('title') or ''
    loc = ((p.get('entries') or [{}])[0].get('locality')) or []
    big = _populations(add_video._mtime_ns(add_video.FILE_PATH)).get(tuple(loc), 0) >= METRO_POP
    highway = bool(HIGHWAY_TITLE.search(title) or motorway_title(title)) and not big
    sig = load_signals(sig_path, title)
    every = not big and all_highway(sig)
    segments, notes = night_from_title(*propose(sig, PARAMS if every else ONE_PLACE_HIGHWAY if highway else ONE_PLACE),
                                       sig, title)
    p['note'] = re.sub(r'; (?:rural|highway) driving \d+-\d+s(?: \(cut: [^)]*\))?', '', p.get('note') or '')
    if (kept := [n for n in notes if re.fullmatch(r'(?:rural|highway) driving \d+-\d+s', n)]):
        why = 'highway by day nearly all through, no town seen' if every else '10+ min, a highway or road trip title'
        p['note'] = f"{p['note']}; {'; '.join(kept)} (cut: {why})".lstrip('; ')
    return segments


def drive_segments(p, sig_path):
    """The segments of a proposal p that its chapters split among towns, proposed again from its signals with the
    rural and highway cuts (PARAMS; CLIP's town scenes keep a town's streets): the road between two towns is in
    neither (user, 2026-12-02: "when chapter is used to offer locality, end times are often not correct and stretches
    of driving on roads between cities are counted towards the locality drive"; one_place_segments had left them
    out, as for a video in one town). On reviewed chapter splits these ends came near the reviewer's: y_BHQC-sXCg's
    Viganj approved 801-1273 s, cut 886-1409 s; UAEPiT-5g4o's Castellane 3252-3328 s, cut 3289-3328 s."""
    title = p.get('title') or ''
    sig = load_signals(sig_path, title)
    segments, notes = night_from_title(*propose(sig, PARAMS), sig, title)
    p['note'] = re.sub(r'; (?:rural|highway) driving \d+-\d+s(?: \(cut: [^)]*\))?', '', p.get('note') or '')
    if (kept := [n for n in notes if re.fullmatch(r'(?:rural|highway) driving \d+-\d+s', n)]):
        p['note'] = f"{p['note']}; {'; '.join(kept)} (cut: the road between the chapters' towns)".lstrip('; ')
    return segments


# a suggested town the reviewer replaces with a bigger city nearby, as a rule for later suggestions (user, 2026-10-13:
# "Long Beach is considered part of LA"): {"town|state|country": {"to": [locality, state, country], "times": n,
# "videos": [...], "stated": bool}}; a rule once the reviewer said so or made the same change MERGE_TIMES times
# (one change can be the video's own: Kobe for Osaka where the title said Osaka)
MERGES = os.path.join('_output', 'proposals', 'locality_merges.json')
MERGE_TIMES, MERGE_KM = 2, 60


def _merge_key(loc):
    return '|'.join(str(x or '') for x in loc)


def load_merges():
    try:
        with open(MERGES) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def record_merge(old, new, video):
    """Note that the reviewer replaced the suggested locality old with new, when new is a bigger city within
    MERGE_KM of it (both in the mapping)."""
    df = add_video.load_csv(add_video.FILE_PATH)
    a, b = (add_video.get_existing_locality_row(df, *loc)[1] for loc in (old, new))
    if b is None:
        return
    # a suggested town not yet in the mapping (87XLoavxxSI's Long Beach) has nothing to compare: noted as it is
    if a is not None:
        far = _km(float(a['lat']), float(a['lon']), float(b['lat']), float(b['lon'])) > MERGE_KM
        smaller = float(pd.to_numeric(b['population_locality'], errors='coerce') or 0) \
            <= float(pd.to_numeric(a['population_locality'], errors='coerce') or 0)
        if far or smaller:
            return
    merges = load_merges()
    m = merges.setdefault(_merge_key(old), {'to': list(new), 'times': 0, 'videos': [], 'stated': False})
    if m['to'] != list(new):  # another city this time: start over with it
        m.update(to=list(new), times=0, videos=[])
    if video not in m['videos']:
        m['times'] += 1
        m['videos'].append(video)
    with open(MERGES + '.tmp', 'w') as f:
        json.dump(merges, f, indent=1, ensure_ascii=False)
    os.replace(MERGES + '.tmp', MERGES)


# "West/East/North/South X" next to X is one city with it, under the bigger one's name (user, 2026-10-19: West
# Vancouver is Vancouver): within COMPASS_KM of each other, or a locality new to the mapping in X's state
COMPASS = re.compile(r'(?:(?:West|East|North|South)\s+(.+)|(.+?)\s+(?:West|East|North|South))')
COMPASS_KM = 10


def compass_city(loc, df, depth=3):
    """[locality, state, country] of the bigger of a locality and its West/East/North/South twin in df (COMPASS),
    when that is the other one, and on to that one's bigger twin (South Orange, Orange, East Orange); else None."""
    name, state, country = loc
    m = COMPASS.fullmatch(name)
    sides = ('west', 'east', 'north', 'south')
    twins = ({(m.group(1) or m.group(2)).lower()} if m
             else {f'{d} {name}'.lower() for d in sides} | {f'{name} {d}'.lower() for d in sides})
    rows = df[(df['country'] == country) & (df['state'].fillna('') == (state or ''))
              & df['locality'].str.lower().isin(twins)]
    if rows.empty:
        return None
    _, mine = add_video.get_existing_locality_row(df, name, state, country)

    def pop(r):
        return float(pd.to_numeric(r['population_locality'], errors='coerce') or 0)
    for _, r in rows.iterrows():
        if mine is not None and (_km(float(mine['lat']), float(mine['lon']), float(r['lat']), float(r['lon']))
                                 > COMPASS_KM or pop(mine) >= pop(r)):
            continue
        to = [r['locality'], None if pd.isna(r['state']) else r['state'], r['country']]
        return (compass_city(to, df, depth - 1) if depth > 1 else None) or to
    return None


@lru_cache(maxsize=64)
def channel_places(channel_id, _mtime_ns, top=10):
    """{total, top: [(label, [locality, state, country], videos, percent)]} of a channel's videos in the mapping by
    locality, the top ones first, for the review page (user, 2026-10-24: JAMPHILIPPINES143's earlier videos are 99%
    Manila; 2026-11-17: a click on one fills it in for the selected video); None without any. _mtime_ns: the
    mapping's, so a changed mapping is counted again."""
    if not channel_id:
        return None
    df = add_video.load_csv(add_video.FILE_PATH)
    counts = Counter()
    for chans, loc, state, country in zip(df['channel'], df['locality'], df['state'], df['country']):
        n = sum(c == channel_id for c in re.findall(r'[\w-]+', str(chans)))
        if n:
            counts[(str(loc), *(x if isinstance(x, str) else '' for x in (state, country)))] += n
    total = sum(counts.values())
    if not total:
        return None
    top = [(f'{loc}, {state}' if state else loc, [loc, state, country], n, round(100 * n / total, 1))
           for (loc, state, country), n in counts.most_common(top)]
    return {'total': total, 'top': top}


def merged_locality(loc, merges=None):
    """The bigger city the reviewer counts loc in (load_merges), else None."""
    m = (merges if merges is not None else load_merges()).get(_merge_key(loc))
    return m['to'] if m and (m.get('stated') or m['times'] >= MERGE_TIMES) else None


def writes_own_region(title, country):
    """Whether the title writes a place with a state or province of that country after it: "Portland, Oregon"."""
    code = common.get_iso2_country_code(common.correct_country(country)) if country else None
    return bool(code) and any(re.search(rf',\s*{re.escape(sub.name)}\b', title or '')
                              for sub in _subdivisions(code) or [])


def process_channel(url, country, out_dir, pause_s=15, limit=None, download=True, single_city=True, new_only=False,
                    only=None, deferred=False):
    """Propose segments for every new video of a channel and write plan.json for the review page.

    Re-running resumes: videos already in the plan keep their entry and decisions, finished analyses are
    reused, and a run stopped by YouTube's sign-in check continues where it stopped. With limit, a run stops
    after that many new proposals, so the next run is the next batch. Without download, nothing is
    downloaded: each video is proposed whole from its metadata, and a later run with download analyses
    those not decided yet. only: just these video ids (to propose again ones taken out of the plan). single_city:
    a video through several localities (multi_city) is held back in the plan ("deferred"); deferred: propose those
    now, and nothing else ('us': the videos in the US of a channel elsewhere, held back until the US step).
    """
    os.makedirs(out_dir, exist_ok=True)
    plan_path = os.path.join(out_dir, 'plan.json')
    plan = {}  # video -> plan entry, in plan order
    failed = set()  # videos an earlier run could not analyse: tried again, but after the others
    if os.path.exists(plan_path):
        with open(plan_path) as f:
            for p in json.load(f):
                if str(p.get('exclude', '')).startswith('could not analyse'):
                    failed.add(p['video'])
                else:
                    plan[p['video']] = p

    if deferred:  # the drives held back, now that everything else is done
        kind = 'multi_city' if deferred is True else deferred
        # the US step: drives within one city first there too
        only, single_city = {v for v, p in plan.items() if p.get('deferred') == kind}, kind == 'us'
        for v in only:
            plan.pop(v)
    if os.path.exists(os.path.join(out_dir, CHANNEL_REJECTED)):  # "Reject the whole channel" on the review page
        print('Stopped early: the whole channel was rejected in review, so it is rejected; mark it "Rejected" in the '
              'channels sheet')
        return plan_path
    # marked in review ("Sped up", "Ghosts" on the review page): a channel's editing habit, so two such videos
    # reject it
    for key, (what, habit) in REVIEW_MARKS.items():
        marked = [v for v, p in plan.items() if p.get(key)]
        if len(marked) >= MARKED_REJECT:
            print(f'Stopped early: {len(marked)} videos marked {what} in review ({", ".join(marked[:5])}): this '
                  f'channel {habit}, so it is rejected; mark it "Rejected" in the channels sheet')
            return plan_path
    # most of its analysed videos bob at a walker's step rate: the channel films walks (Triple_A, 84 of 96; user,
    # 2026-10-16: 47 of them walks). Of the channels with 5 or more analysed, the next is at 60% of 10
    proposed = [p for p in plan.values() if p.get('entries') and p.get('analysed')]
    walks = [p for p in proposed if WALK_HINT in (p.get('note') or '')]
    if len(proposed) >= WALK_CHANNEL_MIN and len(walks) >= WALK_CHANNEL_SHARE * len(proposed):
        print(f"Stopped early: {len(walks)} of {len(proposed)} analysed videos bob like a walker's steps: this "
              'channel films walks, so it is rejected; mark it "Rejected" in the channels sheet')
        return plan_path
    if not deferred and only is None and (n_dead := dead_channel(plan)):
        print(f'Stopped early: {n_dead} analysed videos and none proposed: this channel films no drives, so it '
              'is rejected; mark it "Rejected" in the channels sheet')
        return plan_path

    def undecided(p):
        return not any(s.get('decision') or s.get('applied') for e in p.get('entries', []) for s in e['segments'])

    def as_proposed(p):
        """A whole-video proposal nobody has touched: one segment over the whole video, day/night from the
        title, no locality set by hand, nothing decided."""
        if p.get('analysed') is not False or len(p.get('entries', [])) != 1 or not undecided(p):
            return False
        e = p['entries'][0]
        meta_path = os.path.join(out_dir, f"{p['video']}_meta.json")
        if (e.get('locality') and not e.get('guessed')) or (meta := read_meta(meta_path)) is None:
            return False
        duration = meta.get('duration')
        night = int(bool(NIGHT_TITLE.search(title_text(p.get('title')))))
        return e['segments'] == [{'start': 0, 'end': int(duration or -1), 'night': night}]

    # whole-video proposals made without downloading get analysed now, unless someone has started on them;
    # they stay in the plan until their analysis succeeds
    reanalyse = {v for v, p in plan.items() if download and as_proposed(p)}
    light = light_channel(url)
    new_only = new_only and not light  # a light channel: every video not in the mapping, not only new uploads
    if light and download:  # nothing held back on a light channel (LIGHT_CHANNELS): what was held back, now
        reanalyse |= {v for v, p in plan.items() if p.get('deferred') and 'entries' not in p}
    committed = {}  # video -> what this run last wrote for it

    def commit(videos):
        """Write these videos into the plan file, merging with what is there now. The review page may be open:
        a video edited there since this run started keeps the edits, and this run's version is dropped."""
        with plan_lock(plan_path):
            disk = {}
            if os.path.exists(plan_path):
                with open(plan_path) as f:
                    disk = {p['video']: p for p in json.load(f)}
            known = add_video.load_csv(add_video.FILE_PATH)
            for v in videos:
                for e in plan[v].get('entries') or []:  # each offered locality as the mapping writes it
                    if e.get('locality') and not any(g.get('decision') or g.get('applied') for g in e['segments']):
                        e['locality'] = mapping_locality(e['locality'], known)
                cur = disk.get(v)
                ours = cur is not None and json.dumps(cur, sort_keys=True) == committed.get(v)
                if cur is None or ours or as_proposed(cur) or str(cur.get('exclude', '')).startswith('could not') \
                        or ((deferred or light) and cur.get('deferred')):
                    disk[v] = plan[v]
                    committed[v] = json.dumps(plan[v], sort_keys=True)
            tmp = plan_path + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(list(disk.values()), f, indent=1)
            os.replace(tmp, plan_path)

    def mapping_videos(df):
        return {v for cell in df['videos'] for v in add_video._parse_videos_cell(cell)}
    df = add_video.load_csv(add_video.FILE_PATH)
    in_mapping = mapping_videos(df)
    mapping_mtime = os.path.getmtime(add_video.FILE_PATH)
    vehicle_cache = {}
    use_api = bool(_api_key())
    if not download and not use_api:
        print('Without downloading, video details come from the YouTube Data API: '
              'add a key to the secret file as "youtube_api_key".')
        return None

    stopped = None
    touched = []  # videos added or re-analysed in this run
    single_home = None  # the channel's home, looked up once for single_city
    early = None  # (home, localities in reach) for the locality of each video as soon as it is proposed
    failures_in_a_row = 0
    skips_in_a_row = 0
    # this channel opens with highlights: start after them (the reviews are on the reviewing machine, which marks
    # such a channel for the workers: sync_workers.py)
    montages = montage_channel(plan, out_dir) or os.path.exists(os.path.join(out_dir, MONTAGE_MARK))
    try:
        # the channel's video list is kept for a day: listing 8,000 videos costs ~170 of the API's 10,000 daily
        # units, and a batch runs every few minutes
        listed = os.path.join(out_dir, 'channel_list.json')
        today = time.strftime('%Y-%m-%d')
        try:
            with open(listed) as f:
                cached = json.load(f)
        except (OSError, ValueError):
            cached = {}
        # chosen videos need no listing: a search URL's results or a channel YouTube will not list may lack them
        # (AbaoAmbience, CaliforniaGoldenState: 32 left out for good, 2026-10-14)
        if only is not None:
            ids = sorted(only)
        elif cached.get('date') == today and cached.get('url') == url:
            ids = cached['ids']
        else:
            try:
                ids = list_channel_api(url) if use_api else list_channel(url)
            except RuntimeError as e:
                if not use_api:
                    raise
                print(f'YouTube Data API refused ({str(e)[:80]}): listing with yt-dlp instead', flush=True)
                ids, use_api = list_channel(url), False  # the quota is used up: details come from yt-dlp too
            with open(listed + '.tmp', 'w') as f:
                json.dump({'date': today, 'url': url, 'ids': ids}, f)
            os.replace(listed + '.tmp', listed)
        todo = [v for v in ids if v not in in_mapping and (v not in plan or v in reanalyse)]
        if only is not None:
            todo = [v for v in todo if v in only]
        if new_only and not parse_qs(urlparse(url).query).get('query'):
            # a channel done before: its uploads (newest first) since its newest video in the mapping
            first = next((i for i, v in enumerate(ids) if v in in_mapping), len(ids))
            todo = [v for v in todo if v in set(ids[:first])]
        scope = set(todo) if new_only else None  # what "still to do" counts (US-4K: 0 new, 25 older unmapped)
        # details only for the videos this batch can reach (one unit per 50); others come with a later batch
        api_meta = fetch_metadata_api(todo[:limit * 10] if limit else todo) if use_api else {}
        saved = [os.path.join(out_dir, f) for f in os.listdir(out_dir) if f.endswith('_meta.json')]
        boilerplate = channel_boilerplate([m.get('description') for m in api_meta.values()]
                                          + [(read_meta(f) or {}).get('description') for f in saved])
    except BotCheck as e:
        print(f'YouTube asks to sign in ({e}); try again later.')
        return None
    except RuntimeError as e:
        print(f'Could not list the channel: {e}')
        return None
    # a video YouTube keeps refusing (503 on its stream while others download) would otherwise stop every run
    for n, vid in sorted(enumerate(ids, 1), key=lambda x: x[1] in failed):
        if vid not in todo:
            continue
        if limit and sum('entries' in plan[v] for v in touched) >= limit:
            break
        if failures_in_a_row >= 3:
            stopped = 'three videos in a row could not be analysed'
            break
        # the mapping changes while this runs (the review page applies segments): skip videos now in it
        if os.path.getmtime(add_video.FILE_PATH) != mapping_mtime:
            mapping_mtime = os.path.getmtime(add_video.FILE_PATH)
            df = add_video.load_csv(add_video.FILE_PATH)
            in_mapping = mapping_videos(df)
        if vid in in_mapping:
            continue
        meta_path = os.path.join(out_dir, f'{vid}_meta.json')
        sig_path = os.path.join(out_dir, f'{vid}_signals.npz')
        try:
            if vid in api_meta:
                meta = api_meta[vid]
            elif (meta := read_meta(meta_path)) is None:  # missing, or unreadable: fetched again
                meta = fetch_metadata(vid)
            write_meta(meta_path, meta)
            if new_only and (newest := newest_upload(df).get(meta.get('channel_id'))) \
                    and _ymd(meta.get('upload_date')) < newest:
                scope.discard(vid)
                continue  # search results come in no date order: older than the channel's newest video in the mapping
            reason = exclusion_reason(meta)
            if not reason and (n_stuck := int(stuck_counts().get(vid) or 0)) >= STUCK_SKIP:
                reason = f'its analysis was stopped as stuck {n_stuck} times (no output for too long)'
            if not reason and (walks := walk_channel(plan)) and not drive_title_words(meta['title']):
                reason = (f'not analysed: {walks} of the first {WALK_CHANNEL_FIRST} analysed videos of this channel '
                          'were walks, and the title names no drive or vehicle')
            # the Data API gives no chapters: YouTube's own, as yt-dlp sees them, once before the video is proposed
            # (JszmgYHlqug: "Lucerne", "Hergiswil", "Stans", ... "Sarnen" were left out, its town signs gave
            # Interlaken; user, 2026-11-13: "chapters show localities"). The review page marks them so too
            if not reason and 'yt_chapters' not in meta and not meta.get('chapters'):
                try:
                    meta['chapters'], meta['yt_chapters'] = fetch_metadata(vid)['chapters'], True
                    write_meta(meta_path, meta)
                except (RuntimeError, ValueError) as e:
                    print(f'  chapters not fetched: {str(e)[:80]}', flush=True)
            # footage from outside the US first (user, 2026-10-16): a channel elsewhere filming in the US waits
            if not reason and not deferred and not light and country.strip().lower() not in US_NAMES \
                    and us_title(meta['title']):
                plan[vid] = {'video': vid, 'title': meta['title'], 'deferred': 'us',
                             'exclude': 'held back for later: the title names a place in the US (footage from '
                                        'outside the US first)'}
                touched.append(vid)
                commit([vid])
                continue
            # a highway-titled video waits too (user, 2026-11-22: wsl5090b analysed g4shf's "UK Motorways - M5 J21
            # Weston to J25 Yeovil" in the middle of its channel): held back, proposed by the 'highway' pass, the
            # very last (after the US, multi-city and long passes; counted under "Refresh 4-5" on the status page)
            if not reason and deferred != 'highway' and not light and (later := later_title(meta['title'])):
                plan[vid] = {'video': vid, 'title': meta['title'], 'deferred': 'highway',
                             'exclude': f"held back for later: the title says '{later}', likely highway or country "
                                        "driving (city drives first)"}
                touched.append(vid)
                commit([vid])
                continue
            # a video over LONG_LATER_S waits for the very end, after every queue phase (user, 2026-10-20: "leave
            # long videos of more than 1h for later"): held back like multi_city, proposed by the 'long' pass
            # (not in the highway pass, which comes after the long one: a long highway drive would go back and forth)
            if not reason and deferred not in ('long', 'highway') and not light \
                    and (meta.get('duration') or 0) > LONG_LATER_S:
                plan[vid] = {'video': vid, 'title': meta['title'], 'deferred': 'long',
                             'exclude': f"held back for later: {int(meta['duration']) // 60} min long (videos of an "
                                        "hour or less first)"}
                touched.append(vid)
                commit([vid])
                continue
            if not reason and single_city and not light:
                if single_home is None:
                    single_home = channel_home(meta.get('channel_id'), df, plan, country) or False
                named = title_countries(meta['title'])
                if (why := multi_city(meta, df[df['country'].isin([country] + named)], single_home or None)):
                    # held back, not left out: proposed once everything else is done (--deferred)
                    plan[vid] = {'video': vid, 'title': meta['title'], 'deferred': 'multi_city',
                                 'exclude': f'held back for later: {why} (drives within one city first)'}
                    touched.append(vid)
                    commit([vid])
                    continue
            if reason:
                plan[vid] = {'video': vid, 'title': meta['title'], 'exclude': reason}
                touched.append(vid)
                commit([vid])
                continue
            if os.path.exists(os.path.join(out_dir, CHANNEL_REJECTED)):  # rejected in review while this batch runs
                stopped = 'the whole channel was rejected in review'
                break
            # a signals file without its sheet (not written on a full disk) is analysed again: wRGpg1CheKg crashed
            # every batch of wsl5090 for 9 h (2026-11-02)
            # ... and one left out at its triage whose reason no longer holds (the rules changed) in full
            if download and (not (os.path.exists(sig_path) and os.path.exists(os.path.join(out_dir, f'{vid}.jpg')))
                             or early_stale(vid, out_dir, sig_path, meta, plan)):
                print(f'[{n}/{len(ids)}] analysing {vid} {meta["title"][:60]}')
                if (meta.get('duration') or 0) > 2 * 3600:  # run_channels.py waits longer for its silence
                    print(f'  long video: {int(meta["duration"]) // 60} min')
                drive = drive_title(meta['title'], meta.get('description'))
                signs = not light and (any(r.search(english_states(drive)) for r in FROM_TO)
                                       or bool(town_sign_country(meta['title'], country)))  # town_sign_split
                analyse_video(vid, out_dir, meta, signs=signs, keep=True, triage=None if light else (meta, plan),
                              light=light)
                time.sleep(pause_s)  # spacing requests keeps YouTube's bot check away for longer
            failures_in_a_row = 0
        except BotCheck as e:
            stopped = f'YouTube asks to sign in ({e})'
            break
        except Exception as e:
            if re.search(r'Video unavailable|Private video|members-only|This video has been removed', str(e)) \
                    and not RATE_LIMIT.search(str(e)):  # a rate limit is no video gone (see RATE_LIMIT)
                # gone for good (removed, private, members only): left out, not retried, no failure
                plan[vid] = {'video': vid, 'title': '', 'exclude': f'unavailable on YouTube: {str(e)[-120:]}'}
                touched.append(vid)
                commit([vid])
                continue
            failures_in_a_row += 1
            # no connection (a dropped network, an unresolved name) or a full disk: not the video's fault, so it is
            # not recorded and a later run tries it again
            offline = re.search(r'Failed to resolve|Unable to download API page|timed out|Connection (?:reset|refused|'
                                r'aborted)|Network is unreachable|nodename nor servname|No space left', str(e))
            if vid not in reanalyse and not offline:  # a whole-video proposal stays as it was
                plan[vid] = {'video': vid, 'title': '', 'exclude': f'could not analyse: {e}'}
                touched.append(vid)
                commit([vid])
            continue
        analysed = os.path.exists(sig_path)
        if analysed:
            reread_opening(vid, sig_path, out_dir)
            try:
                reread_overlay(vid, sig_path, meta, light)
            except BotCheck as e:
                stopped = f'YouTube asks to sign in ({e})'
                break
        reason = skip_note = None
        if analysed:
            reason = video_reason(vid, out_dir, sig_path, meta, plan)
            # an edit cut is offered with a note to check, not left out (user, 2026-10-11: gaX_-_Nna9k's cuts are
            # legit and miss no intersection); ten in a row still say the channel edits its drives
            notes_skip = []
            if at := footage_skip(dict(np.load(sig_path))):
                notes_skip.append(f'the video skips footage at {at} '
                                  f'({"edit cuts" if " and " in at else "an edit cut"}): '
                                  'check that no wait at a light is missing')
            # the camera's clock tells cuts the picture does not (a crossfade: B0XUv86Y2Uc at 2:42), so both
            if at := clock_jump(dict(np.load(sig_path))):
                notes_skip.append(f'the video skips footage at {at} (the time stamp in the picture jumps): check')
            skip_note = '; '.join(notes_skip) or None
            # ... but many cuts with many ghosts are an edited drive, left out (mJ6OELXr9bc: 13 cuts, 69 ghosts an
            # hour; user, 2026-10-19): of reviewed videos with EDITED_CUTS+ cuts and EDITED_GHOSTS_H+ ghosts an hour,
            # 13 rejected and 1 approved
            sig = dict(np.load(sig_path))
            n_cuts = len(re.findall(r'\d+:\d\d', footage_skip(sig) or ''))
            hours = max(len(sig.get('motion', [])) / FPS / 3600, 0.1)
            ghosts_h = len(np.asarray(sig.get('ghost', [])).ravel()) / hours
            if not reason and n_cuts >= EDITED_CUTS and ghosts_h >= EDITED_GHOSTS_H:
                reason = f'an edited drive: {n_cuts} edit cuts and {ghosts_h:.0f} ghosts an hour'
            # ... and a video of many hard cuts is a vlog cut together, not a drive (HCIYmkF5kE4: 46 in 16 min, a
            # typhoon vlog of walks and drives; user, 2026-10-20: "walking"): of 2,572 reviewed videos 2,569 had
            # under 30 an hour; the one with HARD_CUTS_H+ (and HARD_CUTS+) was rejected
            hard = sum(x.startswith('cut at ') for x in propose(sig)[1])
            if not reason and hard >= HARD_CUTS and hard / hours >= HARD_CUTS_H:
                reason = f'an edited video: {hard} hard cuts ({hard / hours:.0f} an hour)'
            if 'skips' in np.load(sig_path):  # only videos analysed for skips count towards the streak
                skips_in_a_row = skips_in_a_row + 1 if skip_note and not reason else 0
            if skips_in_a_row >= SKIP_STREAK and only is None:  # videos proposed again do not judge the channel
                plan[vid] = {'video': vid, 'title': meta['title'], 'exclude': skip_note}
                touched.append(vid)
                commit([vid])
                stopped = (f'{SKIP_STREAK} analysed videos in a row skip footage: this channel edits its drives, '
                           'so it is rejected; mark it "Rejected" in the channels sheet')
                break
        if reason:
            plan[vid] = {'video': vid, 'title': meta['title'], 'exclude': reason,
                         **({'analysed': True} if analysed else {})}
            touched.append(vid)
            commit([vid])
            if analysed and only is None and not deferred and (n_dead := dead_channel(plan)):
                stopped = (f'{n_dead} analysed videos and none proposed: this channel films no drives, so it is '
                           'rejected; mark it "Rejected" in the channels sheet')
                break
            continue
        if analysed:
            segments, notes = night_from_title(*propose(sig := load_signals(sig_path, meta.get('title'))), sig,
                                               meta.get('title'))
            if skip_note:
                notes.insert(0, skip_note)
            if (bob := float(np.load(sig_path).get('step_bob', 0))) >= STEP_BOB_HINT:
                notes.insert(0, f"the camera bobs like a walker's steps ({bob:.0%} of its shake): a walk? check")
            elif (hints := walk_hints(segments, np.load(sig_path).get('bob_track', np.zeros((0, 2))).tolist())):
                notes.insert(0, "the camera bobs like a walker's steps at " + ', '.join(
                    f'{a // 60}:{a % 60:02d}-{b // 60}:{b % 60:02d}' for a, b in hints) + ': a walk? check')
            # fast cross traffic at a wait is a hint, no proof: a wait beside a fast road looks the same (3QeTN5BygQE:
            # 100 km/h at 17:02, not sped up; approved waits cross at medians of up to 73 km/h; user, 2026-10-13)
            if (fast := cross_speedup(dict(np.load(sig_path)))):
                notes.insert(0, f'possibly {fast}: check, it may be a fast road beside the wait')
            # a highway in the title is analysed, not left out: such drives pass through towns on the way, which
            # the rural and highway checks and a GPS overlay find (user, 2026-10-11: uVHGEdTyAXk, Galt to Tulare)
            if hit := (HIGHWAY_TITLE.search(title_text(meta['title']))
                       or (motorway_title(meta['title']) and MOTORWAY_TITLE.search(meta['title']))
                       or ROAD_NUMBER.search(meta['title'])):
                notes.append(f"the title mentions '{hit.group(0)}': check that only driving through towns is left")
                # ... and a short piece between two rural or highway stretches is no town on the way (1Rz63qdJN38
                # 17:21-20:08; user, 2026-10-16): in reviewed videos with a highway title, of 31 such pieces up to
                # HIGHWAY_GAP_S 30 were rejected (of 147 in other videos 44 approved: those stay)
                found = re.findall(r'(?:rural|highway) driving (\d+)-(\d+)s', '; '.join(notes))
                spans = [(int(a), int(b)) for a, b in found]
                gaps = [g for g in segments if g['end'] - g['start'] <= HIGHWAY_GAP_S
                        and any(abs(b - g['start']) <= 3 for _, b in spans)
                        and any(abs(a - g['end']) <= 3 for a, _ in spans)]
                if gaps:
                    segments = [g for g in segments if g not in gaps]
                    notes.append('left out between highway stretches, no town: ' + ', '.join(
                        f"{g['start'] // 60}:{g['start'] % 60:02d}-{g['end'] // 60}:{g['end'] % 60:02d}"
                        for g in gaps))
            if not segments:
                plan[vid] = {'video': vid, 'title': meta['title'],
                             'exclude': 'no usable footage left: ' + ('; '.join(notes) or 'too short')}
                touched.append(vid)
                commit([vid])
                continue
        else:
            night = bool(NIGHT_TITLE.search(title_text(meta['title'])))
            segments = [{'start': 0, 'end': int(meta['duration']), 'night': int(night)}]
            notes = ['not analysed: whole video proposed, check where driving starts and ends'
                     + ('; night from the title' if night else '')]
            if thumbnail_face(vid):
                notes.append('the thumbnail shows a big face: the camera may face the driver, check')
        ch = meta.get('channel_id')
        if ch not in vehicle_cache:
            vehicle_cache[ch] = channel_vehicle_type(ch, df)
        vt, share = vehicle_cache[ch]
        vehicle_note = ('no channel history: vehicle assumed car, check the frames' if vt is None
                        else f'vehicle from channel history ({share:.0%} of its videos)')
        if (title_vt := title_vehicle(title_text(meta['title']))) == 4 and vt == 3 \
                and BIKE_ONLY_TITLE.search(title_text(meta['title'])) \
                and not BICYCLE_TITLE.search(title_text(meta['title'])):
            vehicle_note += '; "bike" in the title: its two-wheeler'
        elif title_vt is not None:
            vt, vehicle_note = title_vt, f'vehicle from the title ({VEHICLE_TYPES[title_vt]})'
        elif vt in NON_MOTOR and DRIVE_TITLE.search(title_text(meta['title'])):
            vt, vehicle_note = 0, f'vehicle from the title (a drive; the channel mostly: {VEHICLE_TYPES[vt]})'
        elif not DRIVE_TITLE.search(title_text(meta['title'])) \
                and (scooter := SCOOTER_DESC.search(meta.get('description') or '')):
            vt, vehicle_note = 6, f'vehicle from the description ({VEHICLE_TYPES[6]}: "{scooter[0]}")'
        elif not DRIVE_TITLE.search(title_text(meta['title'])) \
                and (bike := BIKE_DESC.search(meta.get('description') or '')):
            vt, vehicle_note = 4, f'vehicle from the description ({VEHICLE_TYPES[4]}: "{bike[0]}")'
        elif not DRIVE_TITLE.search(title_text(meta['title'])) \
                and (bus := BUS_DESC.search(meta.get('description') or '')):
            vt, vehicle_note = 1, f'vehicle from the description ({VEHICLE_TYPES[1]}: "{bus[0]}")'
        if vid in reanalyse:  # keep a vehicle type picked in the review page
            vt, vehicle_note = plan[vid].get('vehicle_type', vt), 'vehicle as in the earlier proposal'
        elif (vt is None or vt == 0) and title_vt is None and not DRIVE_TITLE.search(title_text(meta['title'])) \
                and analysed and (roll := video_roll(np.load(sig_path))) >= BIKE_ROLL:
            if (path := WALKWAY_TITLE.search(title_text(meta['title']))):
                vt, vehicle_note = 4, (f'{VEHICLE_TYPES[4]}: the title names a {path[0].lower()} and the camera '
                                       f'rolls side to side as on a bicycle ({roll:.1f} degrees)')
            else:
                vehicle_note += (f'; the camera rolls side to side as on a bicycle ({roll:.1f} degrees): check the '
                                 'vehicle')
        named = title_countries(meta['title'])  # "…hacia Carolina, Puerto Rico": not San Juan, Texas
        named = named or [c for c in [tag_country(meta)] if c]  # ... or the location tag ("Grčka", above)
        # (a title naming countries, none of them the batch's, is not looked up in the batch's: "Norway & Sweden
        # 2023/24 Part 13 Halhjem - Bergen" from a Dutch channel was Bergen, NH, z9to2vtH18k; user, 2026-12-02)
        guess = (transit_city(meta['title'], df)
                 or guess_locality(meta['title'], named[0] if len(named) == 1 else country, df)
                 if len(named) < 2 or country in named else None)
        if not guess and len(named) > 1:  # "Slovenia Metlika 4K | ... | LUNITO Finland" (AKJFTdnsw-I, a channel
            # naming its home): the one named country that has a town of the title (user, 2026-10-17)
            found = {tuple(g) for c in named if (g := guess_locality(meta['title'], c, df))}
            guess = list(next(iter(found))) if len(found) == 1 else None
        # (not when it writes a town with a state of the channel's country: "Driving in the Portland, Oregon and
        # Vancouver, Washington Metro Area" is in the US, not in Vancouver, BC: M8bOY4HL-dg; user, 2026-11-02)
        if not guess and not named and not any(r.search(meta['title']) for r in FROM_TO) \
                and not writes_own_region(meta['title'], country):
            # nothing in the batch's country (talkthewalk's batch is in Sri Lanka: "Cycling around Vancouver
            # Downtown", "... | Winnipeg"; user, 2026-10-20), and a drive between towns goes by its route ("Chicago
            # to Evanston ... Lincoln Square" is no Lincoln, UK): the one other country the channel has filmed in
            # with a town of the title (2 of 2 reviewed right), ...
            found = {tuple(g) for c in sorted(filmed_countries(Counter([ch]), df) - {country}) if ch
                     if (g := guess_locality(meta['title'], c, df))}
            guess = list(next(iter(found))) if len(found) == 1 else None
            # ... else a city of BIG_CITY_ANYWHERE+ people the title names, wherever it is (talkthewalk has only Sri
            # Lanka in the mapping): of 16 reviewed videos with no locality it would have located, 12 right, 3
            # rejected, 1 wrong ("Buffalo area, better than NYC")
            if not guess:
                pop = pd.to_numeric(df['population_locality'], errors='coerce').fillna(0)
                guess = (_title_locality(meta['title'], df[pop >= BIG_CITY_ANYWHERE])
                         or _title_locality(meta['title'], df[pop >= BIG_CITY_NAMED], exact_case=True))
        locality = title_city(meta['title'], guess, df)
        locality = far_district(meta['title'], locality, df) or town_before(meta['title'], locality, df) or locality
        touched.append(vid)
        dt = drive_title(meta['title'], meta.get('description'))
        if not any(r.search(english_states(dt)) for r in FROM_TO) and analysed and (shown := screen_drive(sig_path)):
            dt = shown
        # chapters that are the legs of a drive name its ends: "Road to Whitby" by "Saltburn-by-the-Sea to Loftus"
        # ... "Sandsend to Whitby" (tol0zRsUB9A; user, 2026-10-28)
        if not any(r.search(english_states(dt)) for r in FROM_TO) and (legs := chapter_legs(video_chapters(meta))):
            dt = f'from {legs[0][2]} to {legs[-1][3]}'
        # ... and a drive between two towns a title opens with (open_pair)
        if not any(r.search(english_states(dt)) for r in FROM_TO) and (pair := open_pair(
                meta['title'], plan, {c for c in map(_iso2, [country, *title_countries(meta['title'])]) if c})):
            dt = 'from {} to {}'.format(*pair)
        # ... or from the locality to a far town the title names after it ("Annaba elkala Algeria": second_town)
        if not any(r.search(english_states(dt)) for r in FROM_TO) and locality and (
                far := second_town(meta['title'], locality, {c for c in [_iso2(locality[2])] if c})):
            dt = f'from {locality[0]} to {far}'
        plan[vid] = ({
            'video': vid, 'title': meta['title'], 'analysed': analysed,
            **({'drive_title': dt} if dt != meta['title'] else {}),
            **({'drive_pair': list(pair)} if not any(r.search(english_states(dt)) for r in FROM_TO)
               and (pair := channel_pair(meta['title'], plan, vid)) else {}),
            **({'drive_via': stops[1:-1]} if (stops := place_list(meta['title'])) and len(stops) > 2
               # ... or after "via" in the title of a drive between towns (title_via): stops on the way only, never
               # an end in place of one not found (ILw__0NlXys: "Percetakan Negara to Masjid Istiqlal ... via
               # Paseban" would start in the Special Capital Region of Jakarta)
               else {'drive_stops': via} if (via := title_via(meta['title']))
               and any(r.search(english_states(dt)) for r in FROM_TO) else {}),
            # the stops of the route the description links, and the chapters: where the drive is when (ui_HRUu8IY0)
            **({'drive_points': [list(x) for x in pts]} if (pts := maps_points(meta.get('description')))
               and any(r.search(english_states(dt)) for r in FROM_TO) else {}),
            **({'drive_chapters': [list(x) for x in chs]} if (chs := video_chapters(meta))
               and (any(r.search(english_states(dt)) for r in FROM_TO) or chapter_legs(chs)) else {}),
            'entries': [{'locality': locality, 'guessed': locality is not None, 'segments': segments}],
            'vehicle_type': 0 if vt is None else vt, 'upload_date': meta['upload_date'], 'channel_id': ch,
            'note': '; '.join(filter(None, ['; '.join(notes), walk_batch(plan), vehicle_note])),
        })
        try:  # its locality at once, before it shows in an open review page (the full step follows after the batch)
            if early is None:
                counts = Counter(q.get('channel_id') for q in plan.values() if q.get('channel_id'))
                early_home = channel_home(counts.most_common(1)[0][0], df, plan, country) if counts else None
                reach = (df['country'] == country) | df['country'].isin(filmed_countries(counts, df))
                if early_home:
                    reach |= np.array([_km(early_home[3], early_home[4], la, lo) <= ABROAD_KM
                                       for la, lo in zip(df['lat'], df['lon'])])
                early = early_home, reach
            locate_now(plan[vid], df[title_reach(df, early[1], meta['title'])], early[0],
                       sig_path if analysed else None, meta, boilerplate)
        except Exception as e:  # a lookup gone wrong must not stop the batch; the full step tries again
            print(f'  locality not found yet ({type(e).__name__})', flush=True)
        if montages and analysed:
            trim_montage(plan[vid], dict(np.load(sig_path)))
        if analysed and (lead := max(channel_lead_in(meta.get('channel_id'), df) or 0, batch_lead_in(plan))):
            trim_lead_in(plan[vid], lead)
        try:
            town_sign_split(plan[vid], sig_path, df, early[0] if early else None)
        except Exception as e:  # a lookup gone wrong must not stop the batch
            print(f'  town signs not used ({type(e).__name__})', flush=True)
        town_sign_hint(plan[vid], sig_path, out_dir, df)
        shutil.rmtree(os.path.join(out_dir, f'{vid}_open.tmp'), ignore_errors=True)  # screen_locality's frames
        commit([vid])  # appears in an open review page straight away

    # a run cut off (hotspot, pause) saved its videos but never got to their localities: this run finishes them
    for v, p in plan.items():
        if (v not in touched and 'entries' in p and not p.get('located')
                and not any(e.get('locality') for e in p['entries'])
                and not any(s.get('decision') or s.get('applied') for e in p['entries'] for s in e['segments'])):
            touched.append(v)
            committed[v] = json.dumps(p, sort_keys=True)  # saved below only if nobody changed it meanwhile
    new = [plan[v] for v in touched]
    failures_before = LOOKUP_FAILURES[0]
    # a channel films around one area: a title place whose mapping match is far from the channel's home is a
    # namesake when a place of that name exists near home ("Hollywood" from an LA channel is not Hollywood, FL),
    # and a genuine trip otherwise ("Seattle" has no namesake near LA)
    metas = {}
    for p in new:
        if (meta := read_meta(os.path.join(out_dir, f"{p['video']}_meta.json"))) is not None:
            metas[p['video']] = meta
    channels = Counter(p.get('channel_id') for p in plan.values() if p.get('channel_id'))
    home = channel_home(channels.most_common(1)[0][0], df, plan, country) if channels else None
    mapped = mapped_usual(channels.most_common(1)[0][0], df) if channels else None
    own_towns = channel_towns(channels.most_common(1)[0][0], df) if channels else []
    # places a video may be in: the channel's country, abroad within reach of its home, and the countries it has
    # filmed in before (a travel channel's trips; Puerto Rico for a New York channel), not anywhere: a title's
    # "Campo Alegre" is not the one in Brazil
    in_reach = (df['country'] == country) | df['country'].isin(filmed_countries(channels, df))
    if home:
        in_reach |= np.array([_km(home[3], home[4], lat, lon) <= ABROAD_KM for lat, lon in zip(df['lat'], df['lon'])])
    for p in new:
        for e in p.get('entries', []):
            if e.get('locality'):
                continue
            # a capitalised title name of one locality abroad ("Entering Tijuana" from an LA channel); "New Mexico"
            # or "Little Tokyo" are not trips abroad. Then the description, where "from Los Angeles to Ensenada"
            # names two places and so decides nothing
            # a country the title names is in reach however far ("…en Adjuntas, Puerto Rico" from New York)
            # ... and first: "Kuzmin - Sremska Rača, Srem, Srbija" is in Serbia, its Srem (a region) no Śrem in
            # Poland, where the channel had filmed (gTKo0wLb6Ts; user, 2026-12-06: "Serbia"); elsewhere only when
            # nothing is found there (of 4,413 reviewed titles naming a country, 85 more located right; looking
            # there only lost 8: "Egejska Makedonija" is in Greece, "Jersey City" in New Jersey, "KSA" unread)
            named = title_countries(p['title'])
            reaches = ([df['country'].isin(named)] if named else []) + [in_reach]
            found = next(filter(None, (_title_locality(p['title'], df[r & (df['country'] != country)], exact_case=True)
                                       for r in reaches)), None)
            if found and home and not abroad_is_nearest(found, df, home, country):
                found = None
            # ... nor a town named like a state of the channel's country, its own state or country unnamed: "Village
            # of ERIN Ontario" from Toronto is in Ontario, not Ontario, OR (54UnPX4a8EY; user, 2026-10-30)
            if found and home and home_state_name(found, p['title'], home[2]):
                found = None
            if not found:
                found = description_locality(metas.get(p['video'], {}).get('description'), df[in_reach], boilerplate)
                if found:
                    p['note'] = f"{p['note']}; locality {found[0]} from the description".lstrip('; ')
            if found:
                e['locality'], e['guessed'] = found, True

    # a drive through several localities often names them as chapters: split its segments at those chapters
    def split_chapters(videos):
        for p in videos:
            # (a video its town signs split, as it was before: its chapters say better where it goes, when they name
            # towns; user, 2026-11-13: JszmgYHlqug's "chapters show localities", its signs gave Interlaken)
            signs_from = p.pop('signs_from', None)
            if signs_from and any(g.get('decision') or g.get('applied') for e in p['entries'] for g in e['segments']):
                signs_from = None
            if (len(p.get('entries', [])) != 1 and not signs_from) or p['video'] not in metas:
                continue
            signed = p['entries']
            if signs_from:
                p['entries'] = signs_from
            # a title naming a city puts the video there: its chapters split it only where they name another mapping
            # locality outright ("Kobe City Skyline"), not by sights and junctions looked up near home (zvCKHw9rKPg:
            # "Osaka Bay Sunset Drive" became Tokyo from "Awaza Junction"; JCsEdFxRjtE: Kyoto became Zushi and Nara)
            titled = p['entries'][0].get('locality')
            # chapters before the first that names a place are in the title's (5Du7Q0t-8Ns: Los Angeles until "Malibu"
            # at 16:09; user, 2026-10-13), and those of a drive "from A to B" in A, its chapters naming the towns on
            # the way however far (PvQnDdF145Q: San Francisco to Los Angeles, 11 h by Santa Cruz and Morro Bay)
            # (the drive's part of a title has lost the country the title names: JszmgYHlqug's "LUCERNE to LUNGERN
            # Switzerland" from a Kosovo channel was looked up near Peja, as Duino and Lesachtal; user, 2026-11-14)
            far = home and any(c != home[2] for c in title_countries(p['title']))
            ends = drive_ends(p.get('drive_title') or p['title'], df[title_reach(df, in_reach, p['title'])],
                              None if far else home)
            start = ends[0][1] if ends else None
            reach, at = in_reach, None if ends else _locality_anchor(titled, df)
            # in the states of its ends: no Venice, FL on a drive along the coast of LA
            if ends and start and start[1]:
                reach = in_reach & df['state'].isin({start[1]} | ({ends[1][1][1]} if ends[1][1] else set()))
            near_town = (lambda name: town_near(name, home, df)) if home and not titled else None
            # a drive between towns: a chapter naming one of its ends is that end, also new to the mapping, as the
            # reviewer counts it (Beverly Hills is Los Angeles); its numbered roads and counties are the open road
            # between them (ODe2OYlGuP4: Kerrville, "TX 16", "Bandera County", "Medina, Texas"; user, 2026-10-24). No
            # other town is looked up near them: on 122 reviewed drives that split metro drives into suburbs
            # (qTnWQk7osjQ)
            named_ends = [merged_locality(x[1]) or x[1] for x in ends if x and x[1]] if ends else []
            if named_ends:
                near_town = partial(_route_end, ends=named_ends)
                reach = reach | df['country'].isin({x[2] for x in named_ends})
            # with neither, near the channel's home when the title names it: "Holbrook" (a street) in a Detroit
            # channel's "St Aubin Street: Full Length Through Detroit and Hamtramck" is no Holbrook, AZ (xmR6A9wPlpw;
            # user, 2026-11-04); not otherwise, as a travelling channel is far from home (AbaoAmbience's Tokyo for a
            # drive in Naha)
            if not at and not ends and home and home[0] and re.search(rf'\b{re.escape(home[0])}\b', p['title']):
                at = (None, None, None, home[3], home[4])
            # where drives are split at their town signs, a chapter naming a town near the video's town (or its start)
            # is that town, as its sign would be (JszmgYHlqug, Lucerne: Hergiswil, Stans, Sarnen, Sachseln, Lungern;
            # user, 2026-11-13: "chapters show localities")
            base = named_ends[0] if named_ends else titled
            # ... none: the first town of the chapters in the one country the title names ("Germany & Benelux 2023
            # Part 19 Dreis Tiefenbach - Bad Berleburg", its chapters 11 towns, had no locality: _rIglwjYAg8)
            if not base and len(named := title_countries(p['title'])) == 1 and (code := _iso2(named[0])):
                base = next(([h[0], None, named[0]] for _, n in video_chapters(metas[p['video']])
                             if (pl := chapter_place(n)) and (h := _osm_place(pl, (code,))) and h[0]
                             and h[4] is not None), None)
            # (a town not in the mapping yet where OpenStreetMap has it: Bs8KDqeeSEE's "DRIVE TO SION", its chapters
            # Visp, Raron, Leuk, Sion, Vétroz, Ardon; user, 2026-11-14)
            if base and base[2] in TOWN_SIGN_COUNTRIES and (a0 := _locality_anchor(base, df) or (
                    (h := _osm_place(base[0], (_iso2(base[2]),))) and h[4] is not None and (*base[:3], h[4], h[5]))) \
                    and a0[3] is not None:
                near_town = partial(_end_or_town, ends=named_ends, around=(*base[:3], a0[3], a0[4]), df=df)
            # ... elsewhere, when at least two chapters are just place names, those towns (ChapterTowns; user,
            # 2026-12-01: "it happens quite often that offered video does [not] take into account chapter names")
            elif base and sum(bool(chapter_place(n)) for _, n in video_chapters(metas[p['video']])) >= 2 \
                    and (a0 := _locality_anchor(base, df) or (
                        (h := _osm_place(base[0], (_iso2(base[2]),))) and h[4] is not None
                        and (*base[:3], h[4], h[5]))) and a0[3] is not None:
                near_town = ChapterTowns(named_ends, (*base[:3], a0[3], a0[4]), df)
            leg = TITLE_LEG.search(p.get('drive_title') or p['title'])
            stretches = chapter_localities(video_chapters(metas[p['video']]), df[reach], near_town,
                                           near=at[3:5] if at else None, first=start or titled, open_road=bool(ends),
                                           leg=leg.groups() if leg else None)
            if signs_from and len(stretches) < 2:
                p['entries'] = signed  # no towns in the chapters: the signs' split stays
                continue
            if signs_from:
                p['note'] = re.sub(r'; localities from the town signs \(check them\): [^;]*', '', p['note'] or '')
            if not stretches:
                continue
            e = p['entries'][0]
            if len(stretches) == 1:
                if not e.get('locality'):
                    e['locality'], e['guessed'] = stretches[0][2], True
                    p['note'] = f"{p['note']}; locality {stretches[0][2][0]} from the chapters".lstrip('; ')
                continue
            sig_path = os.path.join(out_dir, f"{p['video']}_signals.npz")
            if os.path.exists(sig_path) and not e.get('gps') \
                    and not any(s.get('decision') or s.get('applied') for s in e['segments']):
                e['segments'] = drive_segments(p, sig_path)
            p['entries'] = [{**x, 'chapters': True} for x in split_by_stretches(e['segments'], stretches)]
            p['note'] = (f"{p['note']}; localities from the chapters: "
                         + ', '.join(_stretch_label(a, loc) for a, _, loc in stretches)).lstrip('; ')
    split_chapters(new)
    unlocated = {p['video'] for p in new if len(p.get('entries') or []) == 1 and not p['entries'][0].get('locality')}
    # a named place ("Sun Rise at Al Khan Beach") is in some town: look it up on OpenStreetMap
    for p in new:
        for e in p.get('entries', []):
            if e.get('locality'):
                continue
            description = '\n'.join(line for line in (metas.get(p['video'], {}).get('description') or '').splitlines()
                                    if line.strip() not in boilerplate and not ADDRESS_LINE.search(line))
            # every place the title names, then the description's first one; two towns in a title (a drive
            # from one to the other) decide nothing
            in_title = {}
            reach = in_reach | df['country'].isin(title_countries(p['title']))
            for loc, phrase in title_places(p['title'], df[reach], home):
                in_title.setdefault(tuple(loc), phrase)
            # a town the channel has filmed before named in the title is that one, not a namesake elsewhere, and
            # it is there when nothing else was found (dBjf_7dERHY: g4shf has 3 videos in Lancaster, England; user,
            # 2026-11-27). Of 4,591 reviewed titles naming exactly one such town, 4,426 were approved there
            if (mine := own_town(own_towns, p['title'])):
                in_title = {tuple(mine): mine[0], **{k: v for k, v in in_title.items()
                                                     if _name_key(k[0]) != _name_key(mine[0])}}
            # a place the drive only comes from is not where it is when the title names another: "La Grande Motte -
            # approach from Montpellier" is La Grande-Motte, not Montpellier, the city around both (d6pGSmjp7Ic; user,
            # 2026-11-28), "Entering Sharjah from Dubai" Sharjah. All 7 such reviewed titles were approved elsewhere
            came = [k for k, ph in in_title.items() if came_from(p['title'], ph) or came_from(p['title'], k[0])]
            if came and len(came) < len(in_title):
                in_title = {k: v for k, v in in_title.items() if k not in came}
                mine = None if mine and tuple(mine) in came else mine
            if len(in_title) > 1 and (city := metro_of_all(list(in_title), df)):
                in_title = {tuple(city): in_title[tuple(city)]}
            # the channel's usual locality named in the title, also as part of a road's name, goes first: "Which
            # Nashville Road Should We Take?" is Nashville, not the "Roads" of a district in Ireland or the "Lead"
            # of Lead, SD (UCLgFDrgDENPf7a59tsj8d_A; user, 2026-10-16)
            if ((usual := usual_locality(plan)) and re.search(rf'\b{re.escape(usual[0])}\b', p['title'] or '', re.I)
                    and not came_from(p['title'], usual[0])):
                in_title = {tuple(usual): usual[0]}
            # ... and a worker's copy of the plan has no reviews to count: then the channel's home (from the mapping)
            # named in a title that names no other place (WqIQf-JUdSY, "Historic Nashville Street Cruise", and
            # ZGvpLGNIPOA, yt9wvzJ7IWA were proposed with no locality; user, 2026-10-19). Of 2,339 reviewed titles
            # naming their channel's home 2,222 are there; the others name a more particular place too
            elif not in_title and home and re.search(rf'\b{re.escape(home[0])}\b', p['title'] or '', re.I):
                in_title = {tuple(home[:3]): home[0]}
            area = DRIVE_AREA.search(p['title'])
            if len(in_title) > 1 and area:
                # "Driving from Longwood to West Farms in the Bronx, New York": the drive is in the Bronx
                inside = place_locality([area.group(1)] + [p_ for p_ in place_phrases(p['title'])
                                                           if p_.lower() in add_video.US_STATE_CODES], df[reach], home)
                if inside:
                    in_title = {tuple(inside[0]): inside[1]}
            # ... one of them a town the channel filmed before: that one, the others named in a note (of 1,506 such
            # reviewed titles, 1,279 were approved in that town alone, 147 in both, 80 elsewhere)
            if len(in_title) > 1 and mine and tuple(mine) in in_title:
                others = [loc[0] for loc in in_title if loc != tuple(mine)]
                in_title = {tuple(mine): in_title[tuple(mine)]}
                p['note'] = (f"{p['note']}; the title also names {' and '.join(others)}: check").lstrip('; ')
            if len(in_title) > 1:
                p['note'] = (f"{p['note']}; the title names " + ' and '.join(loc[0] for loc in in_title)
                             + ': set the locality').lstrip('; ')
                continue
            found = next(iter(in_title.items()), None)
            if found and (start := route_start(found[0], found[1], description, df, home)):
                found = (start, found[1])
            # ... a "Town, State" of the description whose town the title names first: "Mystic, Connecticut" in
            # "Sunset in Mystic 4K Drive", not the "CITY COMPS: Newport, Rhode Island" above it (SbnPMoc4wuM; user,
            # 2026-10-24). Of the reviewed videos located from their description it changes 3: Mystic, Dayton, Chicago
            named = [f'{a}, {b}' for a, b in TOWN_STATE.findall(description) if b.lower() in _state_and_country_keys()
                     and re.search(rf'\b{re.escape(a)}\b', p['title'] or '', re.I)]
            # the description's places in the countries the title names, when it names any: "Driving in Switzerland"
            # whose description tells of the "Rhine Gorge" (the Ruinaulta in Graubünden) is not in Sankt Goar on the
            # Middle Rhine (pjLHZFohk50; user, 2026-11-13). Of 2,079 reviewed videos whose title names a country,
            # 18 were approved elsewhere, most by a country's name in a longer one ("Jersey City", "Mt. Lebanon",
            # "Jamaica Queens"), which does not count here
            told = told_countries(p['title'])
            told_reach = df['country'].isin(told) if told else in_reach
            found = found or (named and place_locality(named[:3], df[told_reach], home))
            # ... the place YouTube shows above the comments, as the uploader set it, before the description's
            found = found or youtube_location(metas.get(p['video'], {}), df, home)
            found = found or place_locality(place_phrases(description, limit=3), df[told_reach], home)
            # ... else the district on most of the number plates read (in the country the title names, else the
            # channel's)
            found = found or plate_locality(os.path.join(out_dir, f"{p['video']}_signals.npz"), df, home,
                                            (title_countries(p['title']) or [country.strip()])[0])
            # ... else where a drive "from A to B" of the description starts, else ends: "From Ai Giannis beach to
            # Toroni" (MFuh50Eliqg; user, 2026-11-02; reviewed "from Alanya to Antalya" was Alanya)
            # (its places' words only: "From Downtown to Pudong Int'l Airport" was Downtown Baltimore, H785KgAcS9I;
            # wherever home is when the title names another country, as title_places)
            drive = FROM_TO[0].search(description)
            there = None if home and any(c != home[2] for c in title_countries(p['title'])) else home
            found = found or (drive and place_locality([ph for x in drive.groups()[:2] for ph in place_phrases(x)],
                                                       df[told_reach], there))
            # a freeway drive whose only place is a region or a sight, or none: no town to give it, unless its GPS
            # overlay says (HXJ9w8h4CwA, "Southern California freeway drive" was Los Angeles; user, 2026-10-16)
            sig_path = os.path.join(out_dir, f"{p['video']}_signals.npz")
            # ... else the street names on its road signs (street_town)
            streets = None if found else street_town(sig_path, df, home)
            if ((HIGHWAY_TITLE.search(p['title'] or '') or motorway_title(p['title']))
                    and not (found and _name_key(found[0][0]) in _name_key(found[1])) and not streets
                    and not (os.path.exists(sig_path) and 'gps' in np.load(sig_path).files)):
                p.pop('entries')
                p['exclude'] = 'freeway drive with no town named (title, description, chapters or GPS)'
                break
            if found:
                e['locality'], e['guessed'] = list(found[0]), True
                p['note'] = f"{p['note']}; locality {found[0][0]} from where '{found[1]}' is".lstrip('; ')
            elif streets:
                e['locality'], e['guessed'] = list(streets[0]), True
                p['note'] = (f"{p['note']}; locality {streets[0][0]} from the streets its road signs name "
                             f"({', '.join(streets[1])}: check)").lstrip('; ')
            elif (abroad := [c for c in title_countries(p['title'])
                             if not (usual := usual_locality(plan) or mapped) or c != usual[2]]):
                # a title naming another country is not the channel's usual place (X53fh12knn8: "Pakistan's
                # Busiest City Karachi To Lahore" was New York; an hour cannot be Karachi to Lahore either, so it is
                # left to the reviewer; user, 2026-10-16)
                p['note'] = (f"{p['note']}; the title names {', '.join(abroad)}: set the locality").lstrip('; ')
            elif (usual := usual_locality(plan)):  # nothing names a place: where this channel mostly drives
                e['locality'], e['guessed'] = list(usual), True
                p['note'] = (f"{p['note']}; locality {usual[0]}: where most of this channel's reviewed videos are "
                             '(nothing in the title or description names a place: check)').lstrip('; ')
            elif (usual := mapped):  # ... or of its videos in the mapping
                e['locality'], e['guessed'] = list(usual), True
                p['note'] = (f"{p['note']}; locality {usual[0]}: where nearly all this channel's videos in the "
                             'mapping are (nothing in the title or description names a place: check)').lstrip('; ')
            elif (hint := channel_named_town(out_dir, df, home[2] if home else
                                             (title_countries(p['title']) or [None])[0])):
                # ... else no locality, but the town the channel's other videos name, as a hint (channel_named_town)
                p['note'] = (f"{p['note']}; nothing in this video names a place, but this channel's titles and "
                             f"descriptions name {hint[0]} in {hint[1]} of its {hint[2]} videos: set the locality "
                             '(maybe there)').lstrip('; ')
    # ... and again for a video only that step located: its chapters' villages are looked up around the town its
    # description names ("Glarus Süd" for iAQelX1hQYU's chapters Matt, Elm, Matt, Schwanden; user, 2026-11-29)
    split_chapters([p for p in new if p['video'] in unlocated and len(p.get('entries') or []) == 1
                    and p['entries'][0].get('locality')])
    # a drive "from A to B" without chapters passes through A, B and the towns between: split it along its route
    for p in new:
        sig_path = os.path.join(out_dir, f"{p['video']}_signals.npz")
        reach = df[title_reach(df, in_reach, p.get('drive_title') or p['title'])]
        split_gps(p, df, out_dir, reach) or split_route(p, reach, home, sig_path)
        if 'entries' in p:  # road signs read (a drive between towns): their towns noted, with a route or not
            note_signs(p, sign_towns(sig_path, [e['locality'] for e in p['entries'] if e.get('locality')],
                                     df[title_reach(df, in_reach, p['title'])], (p.get('route') or {}).get('path')))
    if home:
        iso2 = common.get_iso2_country_code(common.correct_country(home[2]))
        # a route's towns come from its points on the map, so none is a namesake of a place near home
        # (3HN-bS3aZk8: Miami to Orlando passed a Charleston that became New York; user, 2026-10-16)
        for p in (p for p in new if not p.get('route')):
            for e in p.get('entries', []):
                loc = e.get('locality')
                if not loc or not e.get('guessed') or e.get('gps') or tuple(loc) == home[:3]:
                    continue
                _, row = add_video.get_existing_locality_row(df, *loc)
                if row is None or _km(home[3], home[4], float(row['lat']), float(row['lon'])) < 100:
                    continue
                # a big city is meant as itself, not a place of its name near home (zvCKHw9rKPg: Osaka)
                if float(pd.to_numeric(row.get('population_locality'), errors='coerce') or 0) >= TITLE_CITY_POP:
                    continue
                # a title naming a state means that state: "Milton, Pennsylvania" is not the Milton near New York,
                # and "… in Arlington, Virginia" is no place near New York at all
                named = {code for name, code in add_video.US_STATE_CODES.items()
                         if re.search(rf'\b{re.escape(name)}\b|,\s*{code}\b', p['title'] or '', re.I)}
                if named and (loc[1] in named or home[1] not in named):
                    continue
                # ... and a title naming the town's country, not home's, means that country: "Rijeka, vožnja autom
                # kroz grad, Kvarner, Hrvatska" is Rijeka, Croatia, not the Rijeka near Banja Luka (jW6Y45dG6jE; user,
                # 2026-12-06: "city in title"). Of 20 reviewed videos this rule moved so, 5 were approved in the
                # country named (4 Rijeka, Monaco), none near home, the other 15 rejected
                if loc[2] != home[2] and loc[2] in title_countries(p['title']):
                    continue
                if near_context(row, p, e, df):
                    continue
                if iso2 and _place_near(loc[0], iso2, home[3], home[4]):
                    p['note'] = f"{p['note']}; {loc[0]} here is the place of that name near {home[0]}, " \
                                f"not {', '.join(filter(None, loc))}".lstrip('; ')
                    e['locality'] = list(home[:3])
    # a video the title puts in one place ("Driving by Milton, Pennsylvania") is all in it: a quiet street there is no
    # rural or highway driving to leave out (Kutztown, Bellefonte, Milton); those checks are for drives between towns
    for p in new:
        es, sig_path = p.get('entries', []), os.path.join(out_dir, f"{p['video']}_signals.npz")
        if (len(es) == 1 and es[0].get('locality') and not p.get('route') and os.path.exists(sig_path)
                and not es[0].get('gps') and not es[0].get('chapters')  # cut by its chapters (ODe2OYlGuP4)
                and not any(s.get('decision') or s.get('applied') for s in es[0]['segments'])):
            if (role := title_role(p['title'], es[0]['locality'])):
                p['entries'] = by_role(propose(load_signals(sig_path, p['title']))[0], es[0]['locality'], role)
                p['note'] = (f"{p['note']}; the title drives {'to' if role == 'end' else 'from'} "
                             f"{es[0]['locality'][0]}: only its {role} is there, set the locality of the rest")
                continue
            if (why := motorway_only(p, sig_path)):
                p.pop('entries')
                p['exclude'] = why
                continue
            es[0]['segments'] = one_place_segments(p, sig_path)
    # nothing names a place, neither title, description, chapters nor GPS (iHwHqW98IRQ, "Driving tour view with my
    # friends on the holiday"; user, 2026-10-19: no way to learn its locality): the channel's city when it mostly
    # films in one, else left out. Of 38 reviewed such videos, the 4 of channels spread wider all rejected
    cities = {}
    for p in new:
        es, meta = p.get('entries') or [], metas.get(p['video'], {})
        sig_path = os.path.join(out_dir, f"{p['video']}_signals.npz")
        if (not es or any(e.get('locality') for e in es) or p.get('route') or meta.get('chapters')
                or not names_nothing(p.get('title')) or not names_nothing(meta.get('description'))
                or (os.path.exists(sig_path) and 'gps' in np.load(sig_path).files)):
            continue
        ch = p.get('channel_id')
        if ch not in cities:
            cities[ch] = channel_city(ch, df)
        if cities[ch] and cities[ch][1] >= CHANNEL_CITY_SHARE:
            for e in es:
                e['locality'], e['guessed'] = list(cities[ch][0]), True
            p['note'] = (f"{p.get('note') or ''}; locality {cities[ch][0][0]}: nothing names a place, and "
                         f"{cities[ch][1]:.0%} of the channel's videos are there (check)").lstrip('; ')
        else:
            p.pop('entries')
            p['exclude'] = ('nothing names a place (title, description, chapters, GPS) and the channel films in no '
                            'one city: no locality to give it')
    for p in new:  # a state or town only in another script is not offered (s4w6a0_vGfQ: Chenjia Village, 浙江省;
        # user, 2026-10-30: "don't offer names of localities and states in local language"); Faʻaʻā is fine
        for e in p.get('entries', []):
            if (loc := e.get('locality')) and not_latin(loc[0]) and (own := title_spelling(loc[0], p.get('title'))):
                e['locality'] = [own, None if not_latin(loc[1]) else loc[1], loc[2]]  # as the title writes it
            elif loc and not_latin(loc[0]):
                p['note'] = f"{p.get('note') or ''}; locality {loc[0]} left out (not in Latin letters)".lstrip('; ')
                e['locality'] = None
            elif loc and not_latin(loc[1]):
                e['locality'] = [loc[0], None, loc[2]]
    merges = load_merges()
    for p in new:  # a town the reviewer counts in a bigger city nearby (merged_locality): that city
        for e in p.get('entries', []):
            if (e.get('locality') and e.get('guessed')
                    and (to := merged_locality(e['locality'], merges) or compass_city(e['locality'], df))):
                p['note'] = (f"{p.get('note') or ''}; {e['locality'][0]} counts as {to[0]} (as in your reviews)"
                             ).lstrip('; ')
                e['locality'] = list(to)
    for p in new:  # chapters whose places turned out the same ("Hollywood", "Los Angeles") are one group
        if len(p.get('entries', [])) > 1:
            merged = {}
            for e in p['entries']:
                key = tuple(e['locality']) if e.get('locality') else None
                if key in merged:
                    merged[key]['segments'] = sorted(merged[key]['segments'] + e['segments'], key=lambda s: s['start'])
                else:
                    merged[key] = e
            p['entries'] = list(merged.values())
    for p in new:  # the openings trimmed off stay off after the steps above proposed videos again
        if not any(s.get('decision') or s.get('applied') for e in p.get('entries', []) for s in e['segments']):
            keep_trim(p)

    def has_signals(v):
        return os.path.exists(os.path.join(out_dir, f'{v}_signals.npz'))

    fresh = {p['video'] for p in new if 'entries' in p and has_signals(p['video'])}
    sigs = {v: dict(np.load(os.path.join(out_dir, f'{v}_signals.npz')))
            for v, p in plan.items() if 'entries' in p and has_signals(v)}
    dates = {v: p.get('upload_date') for v, p in plan.items()}
    for later, earlier in find_reuploads(sigs, dates).items():
        if later in fresh:  # never overrule entries already being reviewed
            plan[later].pop('entries')
            plan[later]['exclude'] = f're-upload of {earlier} (same footage)'

    for p in new:
        # localities looked for; a cut-off run leaves this unset, and so does a lookup that failed (no connection, a
        # refusing server) for a video that got none: the next run tries it again
        if failures_before == LOOKUP_FAILURES[0] or any(e.get('locality') for e in p.get('entries', [])):
            p['located'] = True
        # ... and one found in the US without the title saying so ("Driving in Miami" from a channel elsewhere)
        in_us = any(len(e.get('locality') or ()) > 2 and e['locality'][2] == 'United States'
                    for e in p.get('entries', []))
        if not deferred and country.strip().lower() not in US_NAMES and undecided(p) and in_us:
            plan[p['video']] = {'video': p['video'], 'title': p['title'], 'deferred': 'us',
                                'exclude': 'held back for later: proposed in the US (footage from outside the US '
                                           'first)'}
    # a batch of walks: its earlier videos that bob like one too (WALK_BATCH_BOB)
    if (share := walk_share(plan, approved=False)):
        for v, p in list(plan.items()):
            if ('entries' not in p or not undecided(p) or v not in sigs or gps_drive(sigs[v])
                    or MOVING_TITLE.search(p.get('title') or '')):
                continue
            if (float(sigs[v].get('step_bob', 0)) < WALK_BATCH_BOB or (bob_share(sigs[v]) or 0) < WALK_BATCH_HI) \
                    and not walk_near(p, sigs[v]):
                continue
            committed.setdefault(v, json.dumps(p, sort_keys=True))  # replaced only if nobody changed it since
            plan[v] = {'video': v, 'title': p['title'], 'analysed': True,
                       'exclude': f'probably a walk: {share[0]} of {share[1]} long videos of this batch were walks, '
                                  f"and it bobs like one ({float(sigs[v]['step_bob']):.0%} of its shake)"}
            touched.append(v)
    for v, p in list(plan.items()):  # any batch: a walk among people close by (WALK_NEAR_ALONE)
        if ('entries' not in p or not undecided(p) or v not in sigs or gps_drive(sigs[v])
                or MOVING_TITLE.search(title_text(p.get('title') or ''))):
            continue
        wv = np.asarray(sigs[v].get('walk_view', np.zeros((0, 2)))).reshape(-1, 2)
        near = len(wv) and wv[:, 0].mean() >= WALK_NEAR_ALONE
        if near and walk_near(p, sigs[v]) or never_stands(sigs[v]) and walk_near(p, sigs[v], WALK_NEVER_PERSON):
            why = (f'people close by in {wv[:, 0].mean():.0%} of the frames' if near
                   else 'it never stands still a second, as a car at lights does')
            why = f"probably a walk: {why}, and it bobs like one ({float(sigs[v]['step_bob']):.0%} of its shake)"
        elif quiet := walk_quiet(p, sigs[v], os.path.join(out_dir, f'{v}.jpg')):
            why = (f'probably a walk: it bobs like one in {quiet[0]:.0%} of its footage, a vehicle ahead in only '
                   f'{quiet[1]:.0%} of the frames, people close by in {quiet[2]:.0%}, and {quiet[3]} sampled '
                   f"frame{'s' * (quiet[3] > 1)} taken on foot")
        else:
            continue
        committed.setdefault(v, json.dumps(p, sort_keys=True))  # replaced only if nobody changed it since
        plan[v] = {'video': v, 'title': p['title'], 'analysed': True, 'exclude': why}
        touched.append(v)
    if (inset := batch_inset(plan, out_dir)):  # the batch's inset, faint in its other videos (PIP_BATCH_N)
        for v, p in list(plan.items()):
            frames = sheet_frames(os.path.join(out_dir, f'{v}.jpg')) if 'entries' in p and undecided(p) else []
            if not frames:
                continue
            if min(inset_borders(frames, inset[0])) >= PIP_BORDER:
                committed.setdefault(v, json.dumps(p, sort_keys=True))  # replaced only if nobody changed it since
                plan[v] = {'video': v, 'title': p['title'], 'analysed': True,
                           'exclude': 'another camera is shown in a corner of the picture (picture-in-picture, faint: '
                                      f'where {inset[1]} videos of this batch show one)'}
                touched.append(v)
    commit(touched)
    sort_kept_copies(out_dir, plan)
    kept = sum('entries' in p for p in new)
    print(f'{len(new)} videos added or re-analysed: {kept} proposed, {len(new) - kept} excluded -> {plan_path}')
    if stopped:
        print(f'Stopped early: {stopped}. Run the same command later to continue.')
    left = sum(v not in in_mapping and (v not in plan or (v in reanalyse and v not in touched))
               and (scope is None or v in scope) for v in ids)
    if left:
        print(f'{left} videos of this channel are still to do: run the same command again for the next batch.')
    elif not stopped:
        print(CHANNEL_DONE)  # run_channels.py moves on to the next channel only on this line
    return plan_path


# the codes the add-video form accepts
VEHICLE_TYPES = {0: 'car', 1: 'bus', 2: 'truck', 3: 'two-wheeler', 4: 'bicycle/e-bicycle', 5: 'automated car',
                 6: 'electric scooter', 7: 'monowheel/unicycle', 8: 'emergency vehicle', 9: 'automated bus',
                 10: 'automated truck', 11: 'automated two-wheeler', 12: 'non-electric scooter'}

# the country names the add-video form offers, read from its template so both stay the same list
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'templates', 'add_video.html'),
          encoding='utf-8') as _f:
    COUNTRIES = re.findall(r'<option value="([^"]+)" \{\{ "selected" if country ==', _f.read())

REVIEW_PAGE = 50  # videos with something left to decide shown at once in the review page
MAX_MERGE_GAP_S = 2  # wider gaps are excluded footage (stops, freeway), not suggested splits
CHANNEL_DONE = 'Every video of this channel is proposed or in the mapping.'
BIG_CITY_ANYWHERE = 500000  # a city this big named in a title is that city, wherever the batch is
# ... and one this big written with its capital: "Foggy Eindhoven" from a Moroccan channel (0g6gudtNclE; user,
# 2026-12-02). Of reviewed videos with no locality offered, 200,000 instead of 500,000 locates 7 more right and
# 3 more wrong, 2 of them lowercase suburbs ("boronia to doncaster": Doncaster, UK), which the capital rules out
BIG_CITY_NAMED = 200000
HARD_CUTS, HARD_CUTS_H = 10, 60  # this many hard cuts, this many an hour: a vlog cut together, left out
EDITED_CUTS, EDITED_GHOSTS_H = 8, 40  # this many edit cuts with this many ghosts an hour: an edited drive, left out
CHANNEL_REJECTED = 'channel_rejected'  # a file in a channel's folder: the reviewer rejected the whole channel
REJECT_ON_WORKERS = """
import sys, sync_workers as s
name, mark = sys.argv[1:3]
for host in s.WORKERS:
    try:
        s.ssh(host, f'mkdir -p {s.place(host)[1]}/_output/proposals/{name} && '
                    f'touch {s.place(host)[1]}/_output/proposals/{name}/{mark}')
    except Exception:  # a worker down hears at the next sync
        pass
"""


def reject_undecided(plan):
    """Reject every undecided segment of the plan (a rejected channel); returns how many."""
    n = 0
    for p in plan:
        for e in p.get('entries', []):
            for seg in e['segments']:
                if not seg.get('decision') and not seg.get('applied'):
                    seg['decision'] = 'reject'
                    n += 1
    return n


WALK_HINT = "the camera bobs like a walker's steps"  # the start of propose's walk hint in a note
WALK_CHANNEL_MIN, WALK_CHANNEL_SHARE = 20, 0.7  # analysed videos, the share with WALK_HINT: a channel of walks
# a channel whose first DEAD_CHANNEL_MIN fully analysed videos gave no proposal films no drives (user, 2026-10-29:
# UCIbunI2vKACwZVoZ9r2By1w, sermons and prayers, 186 analysed in days on wsl5090b, none proposed). Of 591 channels'
# plans this stops 6 that never had a proposal (~380 analyses saved); 2 others had their first proposal later
# (MiezProduction, OaxacaTravel: 7 of 6,943 approved videos)
DEAD_CHANNEL_MIN = 30
# exclusions decided before a video is analysed (title, length, ...): they do not count towards DEAD_CHANNEL_MIN
NOT_ANALYSED = re.compile(r'title mentions|minimum|^held back|^unavailable|^could not analyse|^portrait|'
                          r'title names|^a drive from one town|^highway driving', re.I)
MARKED_REJECT = 2  # videos marked sped up (or with ghosts) in review that reject their channel (user, 2026-10-10)
# plan key -> (what the review button marks, the channel's habit it shows)
REVIEW_MARKS = {'sped_up': ('sped up', 'speeds up its drives'),
                'ghosts': ('with ghosts', 'joins scenes with dissolves (ghosts: people and cars fading out)')}

LOCALITY_FIELDS = ('lat', 'lon', 'gmp', 'population_locality', 'population_country', 'traffic_mortality',
                   'continent', 'locality_aka', 'literacy_rate', 'avg_height', 'med_age', 'gini', 'traffic_index')


SAME_PLACE_KM = 30  # a mapping row of a locality's name in another state this near is that locality


def same_state(a, b):
    """Whether two states written for one locality may be the same: either unknown, the same name, a US state and
    its code ("MD", "Maryland"), or one an abbreviation of the other ("QUE" Quezon, "KDH" Kedah, "NE" Nueva
    Esparta); not "MD" and "OR"."""
    if not a or not b:
        return True
    codes = add_video.US_STATE_CODES
    ka, kb = (codes.get(k, k).lower() for k in (_name_key(a), _name_key(b)))
    if ka == kb:
        return True
    short, full = sorted((ka, kb), key=len)
    if ' ' in short or len(short) > 4 or len(short) == len(full):
        return False
    rest = iter(full.replace(' ', ''))
    return (full.replace(' ', '').startswith(short) or ''.join(w[0] for w in full.split()) == short
            or short[0] == full[0] and all(c in rest for c in short))


# countries whose place names carry Arabic's article, written apart or not: "El Aouina" is Aouina, "Ras El Jebel"
# Ras Jebel (both were made new rows beside the mapping's, tnpovnow; user, 2026-12-02: "it causes duplicate cities")
ARTICLE_COUNTRIES = {'TN', 'DZ', 'MA', 'LY', 'EG', 'SA', 'AE', 'QA', 'KW', 'BH', 'OM', 'JO', 'LB', 'SY', 'IQ', 'YE',
                     'SD', 'PS', 'MR'}
ARABIC_ARTICLE = re.compile(r'\b(?:el|al|ad|ar|as|at|az|ech|ed|en|er|es|et|ez)\s+(?=\w)')


def _locality_keys(name, articles):
    key = _name_key(name)
    return {key, ARABIC_ARTICLE.sub('', key)} if articles else {key}


def mapping_locality(loc, df):
    """An offered [locality, state, country] as the mapping writes it: the row of that name (or another name of it)
    in the country with the same state (same_state: a state the mapping does not write counts), else the locality
    without a state where the country's rows carry none. The chapters' "Tunis, Tunis" (OpenStreetMap's governorate)
    was offered as a new locality beside the mapping's Tunis (oB6mmweqO40; user, 2026-12-02: "it causes duplicate
    cities")."""
    if not loc or not loc[0] or len(loc) < 3 or not loc[2]:
        return loc
    name, state, country = loc[:3]
    rows = df[df['country'] == country]
    articles = _iso2(country) in ARTICLE_COUNTRIES
    keys = _locality_keys(name, articles)
    for r in rows.itertuples():
        there = None if pd.isna(r.state) else r.state
        if same_state(state, there) and any(keys & _locality_keys(n, articles) for n in
                                            [r.locality] + add_video._parse_flat_list_cell(r.locality_aka)):
            return [r.locality, there, country, *loc[3:]]
    if state and len(rows) and rows['state'].notna().mean() <= 0.5:
        return [name, None, country, *loc[3:]]
    return list(loc)


def apply_segments(video_id, locality, state, country, segments, vehicle_type, upload_date, channel_id, near=None,
                   at=None):
    """Add reviewed segments to a locality through the add-video form's own submit path, so its overlap and
    value checks apply. A locality not in the mapping yet is created from the same lookups the form makes.
    at=(lat, lon): where the reviewer put a new locality on the map. Writes the mapping file."""
    client = add_video.app.test_client()
    new_row = None
    locality, state, country = mapping_locality([locality, state, country], add_video.load_csv(add_video.FILE_PATH))
    for seg in segments:
        _, row = add_video.get_existing_locality_row(add_video.load_csv(add_video.FILE_PATH), locality, state, country)
        if row is None and new_row is None:
            # another name of a locality the mapping has, accents aside ("Hà Nội" is Hanoi, dFeQ32cS3WM)
            df = add_video.load_csv(add_video.FILE_PATH)
            key, there = _name_key(locality), df[df['country'] == country]
            hit = next((r for r in there.itertuples() if key in {_name_key(n) for n in
                        [r.locality] + add_video._parse_flat_list_cell(r.locality_aka)}
                        and same_state(state, None if pd.isna(r.state) else r.state)), None)
            # ... but not a namesake in another state: Elkton, Maryland went onto Elkton, Oregon (7OvvVSiXVHI), Medina,
            # Texas onto Medina, Ohio (user, 2026-12-02: "states of localities in title"); a state the mapping writes
            # otherwise ("Hokkaidō", "Quezon" for "QUE") is the same, and so is a row where the lookup puts the place
            if hit is None and state:
                hit = next((r for r in there.itertuples() if key in {_name_key(n) for n in
                            [r.locality] + add_video._parse_flat_list_cell(r.locality_aka)}), None)
                if hit is not None:
                    new_row = add_video.new_locality_row(locality, state, country, osm_aka(locality, country),
                                                         near=near, at=at)
                    if new_row['lat'] is not None and new_row['lon'] is not None \
                            and _km(new_row['lat'], new_row['lon'], hit.lat, hit.lon) <= SAME_PLACE_KM:
                        new_row = None
                    else:
                        hit = None
                        if new_row['lat'] is None or new_row['lon'] is None:
                            new_row = None  # (made again below, which says so)
            if hit is not None:
                locality, state = hit.locality, None if pd.isna(hit.state) else hit.state
                _, row = add_video.get_existing_locality_row(df, locality, state, country)
        if row is None:
            if new_row is None:
                df = add_video.load_csv(add_video.FILE_PATH)
                same = df[(df['country'] == country) & (df['state'].fillna('') == (state or ''))]
                # a typo of a locality the mapping has ("Montouk" for Montauk) is no new locality
                close = difflib.get_close_matches(locality, same['locality'].dropna().tolist(), n=1, cutoff=0.85)
                if close and not at:
                    raise ValueError(f'"{locality}" is not in the mapping, but {close[0]} is: pick it, or put the new '
                                     f'locality on the map if it really is another place')
                # with OpenStreetMap's other names for it ("Gùspini" for Guspini)
                new_row = add_video.new_locality_row(locality, state or None, country, osm_aka(locality, country),
                                                     near=near, at=at)
                if new_row['lat'] is None or new_row['lon'] is None:
                    raise ValueError(f'no coordinates found for "{locality}": check its spelling, '
                                     'or put it on the map')
            row = new_row
        # the form re-saves the locality fields it shows, so send them back exactly as it would render them
        form = {k: str(row[k]) for k in LOCALITY_FIELDS}
        form.update({
            'locality': row['locality'], 'state': '' if state is None else state, 'country': row['country'],
            'video_url': _url(video_id), 'time_of_day': str(seg['night']), 'vehicle_type': str(vehicle_type),
            'start_time': str(seg['start']), 'end_time': str(seg['end']),
            'upload_date_video': upload_date or '', 'channel_video': channel_id or '', 'submit_data': '1',
        })
        # one change to the mapping at a time across processes: two review pages applying at once would each save
        # the mapping they read, and the later save would drop the other's rows
        with plan_lock(add_video.FILE_PATH):
            html = client.post('/', data=form).get_data(as_text=True)
        if 'Video added or updated successfully' not in html:
            msg = html.split('<h3>', 1)[-1].split('</h3>', 1)[0].strip()
            raise RuntimeError(f'{video_id} {seg}: {msg}')


SIGN_NOTE = re.compile(r'localities from the town signs \(check them\): ([^;]*)')
SIGN_SHOWN = 4  # sign frames shown under a locality at most


def locality_signs(p):
    """{entry index: [[second, 'start' or 'end'], ...]} of the town signs that set where each locality of a proposal
    starts or ends (town_sign_split), for the review page (user, 2026-11-14: "if sign is used as a way to get start
    and/or end of locality, show image with the sign under the locality"). Proposals made before the entries kept
    them: the start signs the note names ("Stans from 6:36")."""
    ents, out = p.get('entries') or [], {}
    for i, e in enumerate(ents):
        if e.get('signs'):
            out[i] = [list(x) for x in e['signs']][:SIGN_SHOWN]
    if out or not (m := SIGN_NOTE.search(p.get('note') or '')):
        return out
    for name, mins, secs in re.findall(r'(.+?) from (\d+):(\d{2})(?:, |$)', m.group(1)):
        t = int(mins) * 60 + int(secs)
        near = [(min(abs(g['start'] - t), abs(g['end'] - t)) if not g['start'] <= t < g['end'] else 0, i)
                for i, e in enumerate(ents) if e.get('locality') and e['locality'][0] == name for g in e['segments']]
        if near and (i := min(near)[1]) is not None and len(out.setdefault(i, [])) < SIGN_SHOWN:
            out[i].append([t, 'start'])
    return out


REVIEW_HTML = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>{% if channel %}{{ channel.name }} · {% endif %}Review proposals</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22>
<text y=%22.9em%22 font-size=%2290%22>🚕</text></svg>">
<style>
body { font-family: Arial, sans-serif; margin: 0; background: #f6f6f6; color: #222; }
header { position: sticky; top: 0; z-index: 1; background: #fff; border-bottom: 1px solid #ddd;
         display: flex; gap: 20px; padding: 10px 20px; align-items: center; }
/* the player keeps its size: a longer keys line beside it squeezed it (user, 2026-10-19); at most about a third
   of the window's height, so the frames and a segment with its buttons show below it (user, 2026-10-20) */
#player, #local-player { width: clamp(400px, min(34vw, 62vh), 900px); height: auto; aspect-ratio: 16 / 9; border: 0;
                         background: #000; flex: 0 0 auto; }
header > div { min-width: 0; }
#status { font-size: 15px; line-height: 1.6; }
#apply { padding: 10px 18px; font-size: 15px; border: 0; border-radius: 4px;
         background: #007bff; color: #fff; cursor: pointer; }
#reject-channel { padding: 10px 18px; font-size: 15px; border: 0; border-radius: 4px;
                  background: #c62828; color: #fff; cursor: pointer; }
#apply:disabled { background: #9bb; cursor: not-allowed; }
#log { font-size: 13px; white-space: pre-wrap; max-width: 520px; }
main { padding: 10px 20px 40px; max-width: 1400px; }
.video { background: #fff; border: 1px solid #ddd; border-radius: 6px; padding: 12px 16px; margin: 12px 0; }
.video, tr.seg { scroll-margin-top: calc(var(--head, 300px) + 8px); }  /* land below the sticky player */
.video { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 380px); gap: 16px; }
.desc { font-size: 13px; color: #333; max-height: 520px; overflow-y: auto; border-left: 1px solid #eee;
        padding-left: 12px; }
.desctext { white-space: pre-wrap; overflow-wrap: anywhere; }
.tr { background: rgba(255, 196, 0, 0.18); border-bottom: 1px dashed #b58900; cursor: pointer; }
.tr[data-lang]:not([data-lang=""])::before { content: '🌐 from ' attr(data-lang); }
.tr.orig::before { content: '🌐 original · click for English' !important; }
.tr::before { content: '🌐 translated'; font-size: 11px; font-weight: bold; color: #fff; background: #b58900;
              border-radius: 3px; padding: 0 4px; margin-right: 5px; vertical-align: middle; }
.chapters { margin-bottom: 8px; }
input.at { width: 56px; font-size: 13px; padding: 2px 4px; }
@media (max-width: 900px) { .video { grid-template-columns: 1fr; } .desc { border-left: 0; padding-left: 0; } }
.video h3 { margin: 0 0 4px; font-size: 16px; }
.note { color: #8a5300; font-size: 13px; margin: 2px 0 8px; }
#local-note { color: #b00; font-size: 13px; }
.note .warn { color: #c62828; font-weight: 600; }
.sheet { width: 640px; max-width: 100%; display: block; margin: 8px 0; }
.townsign { display: flex; align-items: center; gap: 8px; margin: 4px 0 8px; }
.townsign img { width: 320px; max-width: 50%; border-radius: 4px; }
.thumb { width: 320px; max-width: 100%; display: block; margin: 8px 0; }
table { border-collapse: collapse; }
td { padding: 4px 8px; font-size: 14px; border-top: 1px solid #eee; }
button.tod.night { background: #2a3f8f; color: #fff; border-color: #2a3f8f; }
label.vehicle { margin-left: 16px; font-size: 14px; }
tr.entryhead td { border-top: 0; padding-top: 8px; }
.locbox { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
/* the sign frames right beside the map, level with it (user, 2026-11-15: "to save space"): the map's box as wide as
   the map, its line of text and paste field running on past it above the frames */
.locrow { flex-basis: 100%; display: flex; gap: 10px; align-items: flex-end; flex-wrap: nowrap; }
.locmap { font-size: 12px; color: #666; flex: none; }
.locmap:has(.leafmap) { width: 422px; white-space: nowrap; }
.locsigns { display: flex; gap: 8px; flex-wrap: nowrap; min-width: 0; }
.locsigns figure { margin: 0; font-size: 12px; color: #666; flex: 0 1 300px; min-width: 160px; }
.locsigns img { width: 100%; display: block; border-radius: 4px; margin-bottom: 2px; }
.locmap .leafmap { width: 420px; height: 240px; border: 1px solid #ccc; margin-top: 4px; }
.locmap .paste-at { font-size: 12px; margin-left: 6px; }
.locmap .paste-at.bad { border-color: #c00; background: #fee; }
/* Leaflet's own layers reach z-index 1000: keep them under the sticky player and the locality suggestions */
.routemap, .locmap .leafmap { position: relative; z-index: 0; }
tr.seg.likely td.times::after { content: ' ✓ likely'; color: #2e7d32; font-size: 11px; }
.locbox input, .locbox select { font-size: 14px; padding: 3px 6px; }
.locwrap { position: relative; }
.loc-suggestions { display: none; position: absolute; top: 100%; left: 0; min-width: 320px; z-index: 5;
                   background: #fff; border: 1px solid #ccc; max-height: 260px; overflow-y: auto;
                   box-shadow: 0 6px 12px rgba(0, 0, 0, 0.15); }
.loc-suggestions.open { display: block; }
.loc-suggestions div { padding: 6px 10px; cursor: pointer; font-size: 14px; }
.loc-suggestions div:hover { background: #f0f8ff; }
input.t-start, input.t-end { width: 62px; font-size: 13px; padding: 2px 4px; }
button.small { padding: 3px 8px; font-size: 13px; cursor: pointer;
               border: 1px solid #bbb; border-radius: 3px; background: #fafafa; }
.channel { font-size: 16px; font-weight: 600; margin-bottom: 4px; }
.chplaces { font-size: 12px; color: #555; margin: -2px 0 4px; max-width: 560px; }
.chplaces a.chplace { color: inherit; text-decoration: underline dotted; cursor: pointer; }
#vid, #clock { cursor: pointer; }
#vid { font-family: monospace; }
#vid-yt { text-decoration: none; }
.channel a { color: #1a5fb4; text-decoration: none; }
.channel a:hover { text-decoration: underline; }
button.small.yes, button.small.go { background: #dff3e2; border-color: #7cbf86; color: #1d6b2a; }
button.small.no, button.small.stop { background: #fbe3e3; border-color: #d98a8a; color: #9b2222; }
.seg.approve td { background: #e8f6ea; }
.seg.reject td { background: #fbe9e9; color: #888; }
.seg.approve .yes, .seg.reject .no { font-weight: bold; border-color: #333; }
.seg.applied td { background: #e3ecf8; }
.seg.problem td { background: #fff3cd; box-shadow: inset 0 2px 0 #c62828, inset 0 -2px 0 #c62828; }
#log a.problem { color: #b71c1c; }
tr.split td { font-size: 12px; color: #777; border-top: 0; padding-top: 0; padding-bottom: 0; }
tr.split td:first-child { max-width: 0; }  /* the reason wraps in the columns the segments set, never widens them */
.excluded { color: #777; font-size: 14px; }
.night { color: #2a3f8f; font-weight: bold; }
.guess { color: #b36b00; font-size: 12px; }
.clock { font-size: 18px; margin-bottom: 4px; }
#clock { color: #c00; cursor: pointer; text-decoration: underline; font-variant-numeric: tabular-nums; }
#copied { color: green; font-size: 13px; }
.keys { font-size: 12px; color: #555; margin-bottom: 6px; }
tr.seg.active td:first-child { box-shadow: inset 4px 0 #007bff; }
tr.split.playing td:first-child { box-shadow: inset 4px 0 #e8890c; }
tr.split.playing { background: #fff4e5; }
/* its own stacking context: Leaflet's layers (z-index 400+) would otherwise scroll over the sticky player */
.routemap { width: 640px; max-width: 100%; height: 300px; margin: 8px 0; border: 1px solid #ccc;
            position: relative; z-index: 0; }
.routemap .leaflet-tooltip { font-size: 11px; padding: 1px 4px; }
html[data-theme=dark]{filter:invert(.9) hue-rotate(180deg);background:#fff}
html[data-theme=dark] img,html[data-theme=dark] iframe,html[data-theme=dark] video,
html[data-theme=dark] .leaflet-container,html[data-theme=dark] .locmap,html[data-theme=dark] .routemap
{filter:invert(1) hue-rotate(180deg)}
#theme{position:fixed;right:12px;bottom:12px;z-index:9999;padding:6px 10px;border:1px solid #bbb;border-radius:16px;
background:#fff;color:#222;font-size:13px;cursor:pointer}
</style>
<script>
// dark unless switched to light; a cookie, not localStorage: the hub and each review page run on their own port,
// and cookies are shared across the ports of a host
(function () {
  const m = document.cookie.match(/(?:^|; )theme=(dark|light)/);
  document.documentElement.dataset.theme = m ? m[1] : 'dark';
  addEventListener('DOMContentLoaded', () => {
    const b = document.createElement('button');
    b.id = 'theme';
    const label = () => { b.textContent = document.documentElement.dataset.theme === 'dark' ? '☀️ Light' : '🌙 Dark'; };
    b.onclick = () => {
      const t = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.dataset.theme = t;
      document.cookie = `theme=${t}; path=/; max-age=31536000; SameSite=Lax`;
      label();
    };
    label();
    document.body.appendChild(b);
  });
})();
</script>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
</head><body>
<header>
  <div id="player"></div>
  <video id="local-player" style="display: none" controls muted playsinline></video>
  <div>
    {% if channel %}<div class="channel">🚕 <a href="{{ channel.url }}" target="_blank" rel="noopener">
      {{- channel.name }}</a></div>{% endif %}
    {% if channel_places %}<div class="chplaces" title="the localities of this channel's videos in the mapping, by
      videos; click one to set it as the locality of the selected video">Earlier videos
      ({{ '{:,}'.format(channel_places.total) }}):
      {% for label, loc, n, pct in channel_places.top %}<a href="#" class="chplace" data-loc='{{ loc | tojson }}'
        onclick="useChannelPlace(this); return false">{{ label }}</a> {{ pct }}% ({{ '{:,}'.format(n) }})
      {{- ' · ' if not loop.last }}{% endfor %}</div>{% endif %}
    <div class="clock">Video: <span id="vid" title="click to copy">–</span>
      <a id="vid-yt" href="#" target="_blank" rel="noopener" title="open on YouTube here">↗</a>
      <span id="vid-copied"></span> <span id="local-note"></span></div>
    <div class="clock">Time: <span id="clock" title="click to copy">0:00</span> <span id="copied"></span></div>
    <div class="keys">Keys for the outlined segment (the one clicked last): <b>A</b> start here · <b>S</b> end here ·
      <b>D</b> whole video · <b>Q</b> day · <b>W</b> night · <b>F</b> split time here · <b>C</b> copy the time ·
      <b>V</b> copy the video and time · <b>B</b> copy the video's ID · <b>E</b> approve ·
      <b>R</b> reject (both then on to the next) ·
      <b>T</b> approve rest · <b>Y</b> reject rest (of its video) · in a time box <b>↑↓</b> ±1 s, <b>←→</b> ±10 s</div>
    {% if locating %}<div class="clock" title="its run looks up the places of all its videos at its end">
      {{ locating }} more video{{ 's' if locating > 1 }} of this batch will show once the run has looked up
      {{ 'their localities' if locating > 1 else 'its locality' }}</div>{% endif %}
    <div id="status"></div>
    {% if likely %}<div class="keys">Likely approvals (✓ likely: no warning in the note, and this batch is 90%+
      approved so far; 97% of such segments were approved): <button class="small" onclick="approveLikely()">Approve
      all likely ones…</button></div>{% endif %}
    {% if waiting > open_videos | length %}<div class="keys">Showing {{ open_videos | length }} of {{ waiting }}
      videos left to decide; the next appear as you finish these.</div>{% endif %}
    <button id="apply" disabled>Apply approved segments to the mapping</button>
    <button id="reject-channel" onclick="rejectChannel()" title="reject every undecided segment and stop the channel"
            >Reject the whole channel</button>
    <div id="log"></div>
  </div>
</header>
<main>
{% for p in plan if p.entries and p.video in open_videos %}
<div class="video" data-video="{{ p.video }}" data-duration="{{ durations.get(p.video) or '' }}"><div class="main">
  <h3 class="vtitle">{{ p.title }}</h3>
  <a href="https://www.youtube.com/watch?v={{ p.video }}" target="_blank">{{ p.video }}</a>
  {% if p.upload_date and (p.upload_date | string).isdigit() %}{% set u = '%08d' % (p.upload_date | int) %}
  <span class="uploaded" title="upload date (day, month, year)">· uploaded {{ u[:2] }}.{{ u[2:4] }}.{{ u[4:] }}</span>
  {% endif %}
  <label class="vehicle">Vehicle (whole video):
    <select autocomplete="off" onchange="setVehicle('{{ p.video }}', this)">
    {% for code, name in vehicle_types.items() %}
      <option value="{{ code }}" {{ 'selected' if code == p.vehicle_type }}>{{ code }} ({{ name }})</option>
    {% endfor %}
    </select></label>
  {% if p.note %}<div class="note">{{ note_html(p.note) }}</div>{% endif %}
  {% if p.analysed is false %}
  <img class="thumb" src="https://i.ytimg.com/vi/{{ p.video }}/hqdefault.jpg" loading="lazy"
       alt="YouTube thumbnail of {{ p.video }} (not analysed)">
  {% else %}
  <img class="sheet" src="sheet/{{ p.video }}.jpg" loading="lazy" alt="frames from {{ p.video }}">
  {% set ts = p.town_sign %}{% if ts %}{% for e in p.entries if e.locality and e.locality[0] == ts.locality
     and e.segments and not e.segments[0].applied and e.segments[0].start < ts.t < e.segments[0].end %}
  <div class="townsign"><img src="sign/{{ p.video }}.jpg" loading="lazy" alt="the sign at {{ ts.t }} s"
       onerror="this.remove()">
    <span>a sign names {{ ts.locality }} at {{ '%d:%02d' % (ts.t // 60, ts.t % 60) }}</span>
    <button class="small" onclick="play('{{ p.video }}', {{ ts.t }})">▶ sign</button>
    <button class="small" data-video="{{ p.video }}" data-entry="{{ loop.index0 }}" data-t="{{ ts.t }}"
            onclick="startAtSign(this)">Start {{ ts.locality }} here</button></div>
  {% endfor %}{% endif %}
  {% set route = p.route or routes.get(p.video) %}
  <div class="routeslot" data-video="{{ p.video }}">
  {% if route %}{% set times = {} %}{% for e in p.entries if e.locality %}{% set _ = times.setdefault(
       e.locality[0], []).extend(e.segments | rejectattr('decision', 'equalto', 'reject')) %}{% endfor %}
  <div class="routemap" data-route='{{ route | tojson }}' data-times='{{ times | tojson }}'
       title="{{ 'the car route the localities were estimated from' if p.route else
                 'the localities in the order the video passes them' }}"></div>{% endif %}</div>
  {% endif %}
  <table>
  {% for e in p.entries %}{% set ei = loop.index0 %}
    <tr class="entryhead"><td colspan="5">
      {% if e.segments | selectattr('applied') | list %}Locality: {{ e.locality | select | join(', ') }}
      {% else %}
      <div class="locbox" data-video="{{ p.video }}" data-entry="{{ ei }}">
        <span class="locwrap"><input class="loc-name" placeholder="Locality" autocomplete="off" size="22"
            value="{{ e.locality[0] if e.locality else '' }}" oninput="suggest(this)"
            onblur="hideSuggestions(this)" onchange="saveLocality(this)">
          <div class="loc-suggestions"></div></span>
        <input class="loc-state" placeholder="State (optional)" size="14" autocomplete="off"
            value="{{ e.locality[1] if e.locality and e.locality[1] else '' }}" onchange="saveLocality(this)">
        <select class="loc-country" autocomplete="off" onfocus="fillCountries(this)" onmousedown="fillCountries(this)"
            onchange="saveLocality(this)"><option value="">Country</option>
          {% set known = p.entries | selectattr('locality') | map(attribute='locality') | list %}
          {%- set c = e.locality[2] if e.locality else known[0][2] if known else video_country[p.video] %}
          {%- if c %}<option selected>{{ c }}</option>{% endif %}</select>
        <span class="locstatus guess">{% if e.guessed %}guessed from title{% elif not e.locality %}
          ⚠ not set: approved segments cannot be added{% endif %}</span>
        {% if not e.segments %}<button class="drop" data-video="{{ p.video }}" data-entry="{{ ei }}"
          onclick="dropGroup(this)" title="this group has no segments: remove it">✕ remove</button>{% endif %}
        <div class="locrow"><div class="locmap"{% if e.locality and e.locality | tojson in new_localities %}
             data-new="1"{% endif %}></div>
        {%- set shown = signs.get(p.video, {}).get(ei) %}{% if shown %}
          <div class="locsigns">{% for t, kind in shown %}
            <figure><a href="signframe/{{ p.video }}/{{ t }}.jpg" target="_blank" rel="noopener"
              title="the whole frame"><img src="signframe/{{ p.video }}/{{ t }}.jpg" loading="lazy"
              alt="the sign at {{ t }} s" onerror="this.closest('figure').remove()"></a>
              <figcaption>{{ 'start' if kind == 'start' else 'end' }}: a sign at {{ '%d:%02d' % (t // 60, t % 60) }}
              <button class="small" onclick="play('{{ p.video }}', {{ t }})">▶ sign</button></figcaption>
            </figure>{% endfor %}</div>{% endif %}</div>
      </div>
      {% endif %}
    </td></tr>
  {% for s in e.segments %}
    <tr class="seg {{ s.decision or '' }} {{ 'applied' if s.applied else '' }}
               {{- ' likely' if p.video in likely and not s.decision and not s.applied else '' }}"
        data-video="{{ p.video }}" data-entry="{{ ei }}" data-seg="{{ loop.index0 }}"
        data-start="{{ s.start }}" data-end="{{ s.end }}">
      <td class="times">{% set t0 = '%d:%02d' % (s.start // 60, s.start % 60) %}
          {%- set t1 = '%d:%02d' % (s.end // 60, s.end % 60) %}
          {%- if s.applied %}{{ t0 }} – {{ t1 }}{% else %}
          <input class="t-start" value="{{ t0 }}" title="start (m:ss)" autocomplete="off"
                 onchange="editTimes(this)"> –
          <input class="t-end" value="{{ t1 }}" title="end (m:ss)" autocomplete="off"
                 onchange="editTimes(this)">{% endif %}
          <span class="dur">({{ '%d:%02d' % ((s.end - s.start) // 60, (s.end - s.start) % 60) }})</span></td>
      <td>{% if s.applied %}{{ 'night' if s.night else 'day' }}{% else %}
          <button class="small tod {{ 'night' if s.night else '' }}" title="switch day/night"
                  onclick="toggleNight(this)">{{ 'night' if s.night else 'day' }}</button>{% endif %}</td>
      <td><button class="small" onclick="playRow(this, 'start')">▶ start</button>
          <button class="small" onclick="playRow(this, 'end')">▶ end</button></td>
      <td>{% if s.applied %}added{% else %}
          <button class="small yes" onclick="decide(this, 'approve', true)">Approve</button>
          <button class="small no" onclick="decide(this, 'reject', true)">Reject</button>{% endif %}</td>
      <td>{% if not s.applied %}
          <input class="at" placeholder="m:ss"
                 autocomplete="off" title="time to split at, e.g. where the drive enters another locality">
          <button class="small" onclick="splitAt(this)">Split</button>
          <button class="small" onclick="moveSegment(this)" title="put this segment under another locality">
          → other locality</button>{% endif %}</td>
    </tr>
    {% if not loop.last %}{% set n = e.segments[loop.index] %}
    {% set split = n.start - s.end <= max_merge_gap and n.night == s.night %}
    <tr class="split" data-video="{{ p.video }}" data-start="{{ s.end }}" data-end="{{ n.start }}">
      <td colspan="2">{% if split %}suggested split at {{ '%d:%02d' % (s.end // 60, s.end % 60) }}
        {% elif n.start > s.end %}left out {{ '%d:%02d' % (s.end // 60, s.end % 60) }}–{{
          '%d:%02d' % (n.start // 60, n.start % 60) }}{% else %}{% endif %}
        {%- set why = gap_reason(p.note, s.end, n.start, n.night != s.night) %}{% if why %}: {{ why }}{% endif %}</td>
      <td><button class="small" onclick="play('{{ p.video }}', {{ s.end }})">▶ {{
          'split' if split else 'gap' }}</button></td>
      <td>{% if not s.applied and not n.applied %}<button class="small"
          onclick="mergeSplit(this, '{{ p.video }}', {{ ei }}, {{ loop.index0 }})"{% if not split %}
          title="one segment from {{ '%d:%02d' % (s.start // 60, s.start % 60) }} to {{
          '%d:%02d' % (n.end // 60, n.end % 60) }}, the left-out part and the first one's day/night included"
          {% endif %}>{{ 'Remove split' if split else 'Join' }}</button>{% endif %}
          {%- if loop.index0 == 0 and e.segments | length > 2 and not e.segments | selectattr('applied') | list %}
          <button class="small" onclick="mergeAll(this, '{{ p.video }}', {{ ei }}, {{ e.segments | length }})"
          title="one segment of all {{ e.segments | length }} of this locality, the left-out parts included">Join all
          </button>{% endif %}</td>
    </tr>
    {% endif %}
  {% endfor %}
    <tr class="addrow"><td colspan="5">
      <button class="small newseg" data-video="{{ p.video }}" data-entry="{{ ei }}" onclick="newSegment(this)"
              title="from the current video time (or after the last segment) to the next segment or the end">
        + new segment{{ ' in ' ~ e.locality[0] if e.locality }}</button>
      {%- if e.locality %}
      <button class="small newseg" data-video="{{ p.video }}" data-entry="{{ ei }}" data-new-locality="1"
              onclick="newSegment(this)" title="the same, under a new locality group whose locality you then pick">
        + new segment in a new locality</button>{% endif %}</td></tr>
  {% endfor %}
  </table>
  <button class="small" data-video="{{ p.video }}" onclick="addLocality(this)"
          title="an empty locality group: pick its locality, then add segments to it with + new segment">
    + add a locality</button>
  <button class="small go approve-rest" onclick="approveRest(this)"
          title="approve every undecided segment of this video">Approve rest</button>
  <button class="small stop reject-rest" onclick="rejectRest(this)"
          title="reject every undecided segment of this video">Reject rest</button>
  <button class="small stop" onclick="rejectVideo(this)"
          title="reject every segment of this video">Reject video</button>
  <button class="small" data-video="{{ p.video }}" onclick="markSpedUp(this)"
          title="the footage plays faster than real time: rejects this video; two such videos reject the channel"
          >{{ '⏩ Sped up ✓' if p.sped_up else '⏩ Sped up' }}</button>
  <button class="small" data-video="{{ p.video }}" onclick="markGhosts(this)"
          title="scenes joined with a dissolve (people or cars fade out mid-picture): rejects this video; two such
                 videos reject the channel">{{ '👻 Ghosts ✓' if p.ghosts else '👻 Ghosts' }}</button>
  {% for t in (p.removed_splits or []) | unique | sort %}<button class="small" data-video="{{ p.video }}"
    data-at="{{ t }}" onclick="putSplitBack(this)" title="split the segment that contains {{ '%d:%02d' % (t // 60,
    t % 60) }} there again (a split removed earlier)">↺ split at {{ '%d:%02d' % (t // 60, t % 60) }}</button>
  {% endfor %}
  <button class="small" data-video="{{ p.video }}" onclick="undoRedo(this, 'undo')"{{ ' disabled' if not p.undo }}
          title="undo the last change to this video only (splits, joins, decisions, localities, times)">↶ Undo{{
          ' (%d)' % p.undo|length if p.undo }}</button>
  <button class="small" data-video="{{ p.video }}" onclick="undoRedo(this, 'redo')"{{ ' disabled' if not p.redo }}
          title="redo the change to this video just undone">↷ Redo{{ ' (%d)' % p.redo|length if p.redo }}</button>
  </div>
  <div class="desc">{% set d = descriptions.get(p.video) %}
    {% if d %}
      <div class="desctext">{{ d.html }}</div>
      <div class="chapters" data-video="{{ p.video }}"{% if not d.fetched %} data-pending="1"{% endif %}>
        {% if d.chapters %}<b>Chapters</b>{% for t, title in d.chapters %}
        <div><a href="#" onclick="play('{{ p.video }}', {{ t }}); return false;">
          {{ '%d:%02d' % (t // 60, t % 60) }}</a> {{ title }}</div>{% endfor %}{% endif %}</div>
    {% else %}<span class="excluded">no description saved for this video</span>{% endif %}
  </div>
</div>
{% endfor %}
{% if not open_videos %}<p>Nothing left to decide in this plan.</p>
{% elif more %}<p class="more">{{ more }} more videos to decide:
  they appear here as you finish these (reload the page).</p>{% endif %}
<p class="more">{% if show_done %}<a href="?">hide the videos already applied</a>{% elif applied %}
  <a href="?done=1">show the {{ applied }} videos already applied</a> (to correct one){% endif %}
  {% if show_rejected %}· <a href="?">hide the rejected videos</a>{% elif rejected %}
  · <a href="?rejected=1">show the {{ rejected }} rejected videos</a> (to correct one){% endif %}</p>
<details><summary>Excluded videos ({{ plan | selectattr('exclude') | list | length }})</summary>
{% for p in plan if p.exclude %}
<div class="excluded" data-video="{{ p.video }}"><a href="https://www.youtube.com/watch?v={{ p.video }}"
  target="_blank">{{ p.video }}</a> {{ p.title }} — <span class="why">{{ p.exclude }}</span></div>
{% endfor %}
</details>
</main>
<script>
let yt = null, ytReady = false, pending = null;
// a video YouTube's embedded player will not play ("This video is unavailable" here, fine on YouTube: L6UOZXjIxw0;
// user, 2026-11-01) plays from a copy the page server fetches (LOCAL_VIDEOS), in a plain video player behind the
// same calls as YouTube's
const local = { el: null, video: null, ready: new Set({{ local_ready | tojson }}), fetching: new Set(),
                refused: 0, askedAll: false };
let asked = null;  // the video play() asked for last
const ytPlayer = {
  mute() { yt.mute(); local.el.muted = true; },
  seekTo(t) { if (local.video) local.el.currentTime = t; else yt.seekTo(t, true); },
  playVideo() { if (local.video) local.el.play().catch(() => {}); else yt.playVideo(); },
  loadVideoById(o) {
    asked = o.videoId;
    if (local.ready.has(o.videoId)) { showLocal(o.videoId, o.startSeconds); return; }
    showYouTube();
    yt.loadVideoById(o);
  },
  getVideoUrl() { return local.video ? `https://www.youtube.com/watch?v=${local.video}` : yt.getVideoUrl(); },
  getCurrentTime() { return local.video ? local.el.currentTime : yt.getCurrentTime(); },
  getDuration() { return local.video ? local.el.duration || 0 : yt.getDuration(); },
  getPlayerState() {
    if (!local.video) return yt.getPlayerState();
    return !local.el.paused ? YT.PlayerState.PLAYING : local.el.readyState < 3 ? YT.PlayerState.BUFFERING
      : YT.PlayerState.PAUSED;
  },
};
function showLocal(video, t) {
  if (!local.video) { try { yt.pauseVideo(); } catch (e) {} }
  local.video = video;
  document.getElementById('player').style.display = 'none';
  local.el.style.display = '';
  if (local.el.dataset.video !== video) { local.el.src = `local/${video}.mp4`; local.el.dataset.video = video; }
  local.el.currentTime = Math.max(0, t || 0);
  local.el.muted = true;
  local.el.play().catch(() => {});
}
function showYouTube() {
  if (!local.video) return;
  local.video = null;
  local.el.pause();
  local.el.style.display = 'none';
  document.getElementById('player').style.display = '';
}
function localNote(text) { document.getElementById('local-note').textContent = text; }
async function onYouTubeError(e) {
  const video = asked;
  if (!video || local.ready.has(video) || local.fetching.has(video)) return;
  const t = want && want.video === video ? want.t : 0;
  want = null;  // no more tries on YouTube
  // only videos YouTube refuses get a copy: a browser where every video fails (headless Chrome gets error 150 for
  // all) would fetch them all, so after 3 refusals in a row, nothing played between, ask first (user, 2026-11-01)
  if (++local.refused >= 3 && !local.askedAll) {
    if (!confirm(`YouTube's player has refused ${local.refused} videos in a row here, which may be this browser `
                 + `rather than the videos. Fetch a copy of ${video} to play anyway?`)) {
      localNote(`YouTube will not play ${video} here (error ${e.data}): no copy fetched`);
      return;
    }
    local.askedAll = true;
  }
  local.fetching.add(video);
  // a few minutes, not one (AXwrav7ugn8, 2026-11-03: 2.5 min, the page left 2 s before), so leaving is fine
  localNote(`YouTube will not play ${video} here (error ${e.data}): fetching a copy to play instead (a few `
            + 'minutes; it stays fetched if you move on, and plays when you come back)');
  for (;;) {
    let r = {};
    try { r = await (await fetch(`local/${video}`, { method: 'POST' })).json(); } catch (err) {}
    if (r && r.ready) break;
    if (r && r.error) {
      local.fetching.delete(video);
      localNote(`YouTube will not play ${video} here, and no copy could be fetched: ${r.error}`);
      return;
    }
    await new Promise(done => setTimeout(done, 3000));
  }
  local.fetching.delete(video);
  local.ready.add(video);
  localNote('');
  if (asked === video) showLocal(video, t);
}
// a time in an exclusion reason or a proposal's note ("skips footage at 4:53", "highway driving 0-1856s", "camera
// not facing forward 48-154s") plays the video from there (notes: user, 2026-10-16); each text piece on its own,
// so the note's red warnings stay
document.querySelectorAll('.excluded .why, .video .note').forEach(el => {
  const times = /\\b(\\d+):(\\d\\d)(?::(\\d\\d))?\\b|\\b(\\d+)(?:-\\d+)?s\\b/g;  // m:ss, h:mm:ss, 123s, 123-456s
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  nodes.forEach(node => {
    const text = node.textContent, frag = document.createDocumentFragment();
    let last = 0;
    for (const m of text.matchAll(times)) {
      const [all, a, b, c, sec] = m;
      const t = sec !== undefined ? +sec : c !== undefined ? +a * 3600 + +b * 60 + +c : +a * 60 + +b;
      frag.append(text.slice(last, m.index));
      const link = Object.assign(document.createElement('a'), { href: '#', className: 'at', textContent: all });
      link.dataset.t = t;
      frag.append(link);
      last = m.index + all.length;
    }
    if (!last) return;
    frag.append(text.slice(last));
    node.replaceWith(frag);
  });
});
document.addEventListener('click', e => {
  const a = e.target.closest('.excluded a.at, .video .note a.at');
  if (!a) return;
  e.preventDefault();
  play(a.closest('[data-video]').dataset.video, Math.max(+a.dataset.t - 3, 0));  // 3 s before, as ▶ end (user)
});
function onYouTubeIframeAPIReady() {
  local.el = document.getElementById('local-player');
  yt = new YT.Player('player', { width: 480, height: 270, playerVars: { autoplay: 1, playsinline: 1, rel: 0 },
    events: { onReady: () => { ytReady = true; if (pending) play(...pending); }, onError: onYouTubeError } });
}
// what play() asked for, until the player plays it: YouTube sometimes leaves a video it was switched to unstarted
// (state -1) at the right time (user, 2026-10-12: "the player gets stuck"; 2 of 3 quick switches in a test)
let want = null;
function play(video, t) {
  if (!ytReady) { pending = [video, t]; return; }
  pending = null;
  want = { video, t, at: Date.now(), tries: 0 };
  ytPlayer.mute();
  // the video already in the player: jump there (reloading it can start it at 0:00 instead)
  if (playingVideo() === video) { ytPlayer.seekTo(Math.max(0, Math.floor(t)), true); ytPlayer.playVideo(); return; }
  ytPlayer.loadVideoById({ videoId: video, startSeconds: Math.max(0, Math.floor(t)) });
}
function playRow(btn, which) {
  const r = btn.closest('tr');
  if (which === 'start') play(r.dataset.video, +r.dataset.start);
  else play(r.dataset.video, Math.max(+r.dataset.end - 3, +r.dataset.start));
}
const pad = n => String(n).padStart(2, '0');
const fmt = t => `${Math.floor(t / 60)}:${pad(Math.floor(t) % 60)}`;
function playingVideo() {
  try { return new URL(ytPlayer.getVideoUrl()).searchParams.get('v'); } catch (e) { return null; }
}
function activeRow() {
  // the segment of the playing video that the current time is in, decided or not (the line follows the
  // playback); between segments the nearest undecided one, a decided one only when none is left
  const video = ytReady && playingVideo();
  if (!video) return null;
  const t = ytPlayer.getCurrentTime();
  const rows = [...document.querySelectorAll(`tr.seg:not(.applied)[data-video="${video}"]`)];
  const here = rows.find(r => +r.dataset.start <= t && t <= +r.dataset.end);
  if (here) return here;
  const open = rows.filter(r => !r.classList.contains('approve') && !r.classList.contains('reject'));
  let best = null, bestDistance = Infinity;
  for (const r of open.length ? open : rows) {
    const distance = Math.max(0, +r.dataset.start - t, t - +r.dataset.end);
    if (distance < bestDistance) { best = r; bestDistance = distance; }
  }
  return best;
}
// the keys act on the segment clicked last (any of its buttons or boxes) while its video plays, whatever part of
// the video is showing (user, 2026-10-11); else on the one the playback is in
let clickedRow = null;
document.addEventListener('click', e => { const r = e.target.closest('tr.seg'); if (r) clickedRow = r; }, true);
function keyRow() {
  // the row clicked last, until the playback reaches another segment of the video: then the outline follows it
  // (user, 2026-10-14: XDBi8ukETEA's stayed on the first segment while the second played)
  const video = ytReady && playingVideo(), here = activeRow();
  if (clickedRow && document.contains(clickedRow) && clickedRow.dataset.video === video) {
    const t = ytPlayer.getCurrentTime();
    if (!(here && here !== clickedRow && +here.dataset.start <= t && t <= +here.dataset.end)) return clickedRow;
    clickedRow = null;
  }
  return here;
}
setInterval(() => {
  if (!ytReady) return;
  if (want) {  // a switch not playing where asked after 2 s: seek and start it; after 6 s: load it again (3 tries)
    const state = ytPlayer.getPlayerState(), waited = Date.now() - want.at;
    const right = playingVideo() === want.video
      && Math.abs(ytPlayer.getCurrentTime() - want.t) <= 3 + waited / 1000;  // there, or played on from there
    if (state === YT.PlayerState.PLAYING && right) want = null;
    if (state === YT.PlayerState.PLAYING && !local.video) local.refused = 0;  // YouTube plays videos here
    else if (want.tries >= 3) want = null;
    else if (waited > 6000) {
      ytPlayer.loadVideoById({ videoId: want.video, startSeconds: Math.max(0, Math.floor(want.t)) });
      want = { ...want, at: Date.now(), tries: want.tries + 1, nudged: false };
    } else if (waited > 2000 && !want.nudged && state !== YT.PlayerState.BUFFERING) {
      // a quick later switch can be lost while the one before still loads, and YouTube may leave it unstarted
      // or paused: once, go where asked and play
      if (playingVideo() === want.video) {
        ytPlayer.seekTo(Math.max(0, Math.floor(want.t)), true); ytPlayer.playVideo();
      }
      else ytPlayer.loadVideoById({ videoId: want.video, startSeconds: Math.max(0, Math.floor(want.t)) });
      want.nudged = true;
    }
  }
  document.getElementById('clock').textContent = fmt(ytPlayer.getCurrentTime() || 0);
  const vid = playingVideo();
  if (vid && document.getElementById('vid').textContent !== vid) document.getElementById('vid').textContent = vid;
  if (vid) document.getElementById('vid-yt').href =
    `https://www.youtube.com/watch?v=${vid}&t=${Math.floor(ytPlayer.getCurrentTime() || 0)}s`;
  // playing a left-out stretch between two segments: the line moves to that gap, in orange
  const t = ytPlayer.getCurrentTime(), video = playingVideo();
  const gap = [...document.querySelectorAll(`tr.split[data-video="${video}"]`)]
    .find(r => +r.dataset.start < t && t < +r.dataset.end);
  document.querySelectorAll('tr.split.playing').forEach(r => { if (r !== gap) r.classList.remove('playing'); });
  if (gap) gap.classList.add('playing');
  const row = gap ? null : keyRow();
  document.querySelectorAll('tr.seg.active').forEach(r => { if (r !== row) r.classList.remove('active'); });
  if (row) row.classList.add('active');
}, 250);
function copyText(text) {
  // the Clipboard API exists only on https and localhost; served from mini over http, the old way
  if (navigator.clipboard) return navigator.clipboard.writeText(text).catch(() => {});
  const box = Object.assign(document.createElement('textarea'), { value: text });
  document.body.appendChild(box);
  box.select();
  document.execCommand('copy');
  box.remove();
}
document.getElementById('vid').onclick = async () => {
  await copyText(document.getElementById('vid').textContent);
  document.getElementById('vid-copied').textContent = 'copied';
  setTimeout(() => { document.getElementById('vid-copied').textContent = ''; }, 1000);
};
document.getElementById('clock').onclick = async () => {
  await copyText(document.getElementById('clock').textContent);
  document.getElementById('copied').textContent = 'copied';
  setTimeout(() => { document.getElementById('copied').textContent = ''; }, 1000);
};
function showBounds(row) {
  const start = +row.dataset.start, end = +row.dataset.end;
  row.querySelector('.t-start').value = fmt(start);
  row.querySelector('.t-end').value = fmt(end);
  row.querySelector('.dur').textContent = `(${fmt(end - start)})`;
}
async function setBounds(row, start, end) {
  if (!(start < end)) { alert('The start must be before the end.'); showBounds(row); return; }
  const res = await fetch('bounds', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video: row.dataset.video, entry: +row.dataset.entry, seg: +row.dataset.seg,
                           bounds: [[+row.dataset.start, +row.dataset.end]], start, end }) });
  if (!res.ok) { alert((await res.json()).error); showBounds(row); return; }
  row.dataset.start = start;
  row.dataset.end = end;
  showBounds(row);
}
function startAtSign(btn) {  // the town's first segment starts at its sign (town_sign_hint)
  const row = document.querySelector(`tr.seg[data-video="${btn.dataset.video}"][data-entry="${btn.dataset.entry}"]`);
  const box = row && row.querySelector('.t-start');
  if (!box) return;
  box.value = fmt(+btn.dataset.t);
  editTimes(box);
}
function editTimes(input) {
  const row = input.closest('tr');
  const start = parseTime(row.querySelector('.t-start').value), end = parseTime(row.querySelector('.t-end').value);
  if (!Number.isFinite(start) || !Number.isFinite(end)) {
    alert('Times are m:ss or h:mm:ss, e.g. 2:05 or 1:02:05');
    showBounds(row);
    return;
  }
  setBounds(row, start, end);
}
let stepSave;
document.addEventListener('keydown', e => {
  // up/down arrows in a time box step it by a second, right/left by ten (user, 2026-10-17), show that moment, and
  // save once the stepping pauses
  const input = e.target;
  const STEP = { ArrowUp: 1, ArrowDown: -1, ArrowRight: 10, ArrowLeft: -10 };
  if (!(e.key in STEP) || !input.matches('input.t-start, input.t-end, input.at')) return;
  const t = parseTime(input.value);
  if (!Number.isFinite(t)) return;
  e.preventDefault();
  const next = Math.max(0, t + STEP[e.key]);
  input.value = fmt(next);
  const row = input.closest('tr');
  if (ytReady && playingVideo() === row.dataset.video) ytPlayer.seekTo(next, true);
  if (input.matches('.at')) return;
  clearTimeout(stepSave);
  stepSave = setTimeout(() => editTimes(input), 600);
});
document.addEventListener('keydown', e => {
  // same keys as the add-video form; never while typing in a box or with a modifier held
  if (['input', 'textarea', 'select'].includes(document.activeElement.tagName.toLowerCase())) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  let key = e.key.toLowerCase();
  if (!/^[a-z]$/.test(key) && /^Key[A-Z]$/.test(e.code)) key = e.code.slice(3).toLowerCase();  // Cyrillic layouts
  if (!['a', 's', 'd', 'q', 'w', 'f', 'c', 'v', 'b', 'e', 'r', 't', 'y'].includes(key)) return;
  if (key === 'c') {  // the current time to the clipboard, as a click on it does (user, 2026-10-16)
    e.preventDefault();
    document.getElementById('clock').click();
    return;
  }
  if (key === 'v') {  // the playing video and its time, as reports give them: "qecK5ZfxoY4 Time: 9:01" (2026-10-25)
    e.preventDefault();
    const video = ytReady && playingVideo();
    if (!video) return;
    copyText(`${video} Time: ${fmt(Math.floor(ytPlayer.getCurrentTime() || 0))}`);
    document.getElementById('copied').textContent = 'video and time copied';
    setTimeout(() => { document.getElementById('copied').textContent = ''; }, 1500);
    return;
  }
  if (key === 'b') {  // just the video's ID: the playing one, else the one in view (user, 2026-11-09)
    e.preventDefault();
    const video = (ytReady && playingVideo()) || keyRow()?.dataset.video;
    if (!video) return;
    copyText(video);
    document.getElementById('copied').textContent = `${video} copied`;
    setTimeout(() => { document.getElementById('copied').textContent = ''; }, 1500);
    return;
  }
  const row = keyRow();
  if (!row) return;
  e.preventDefault();
  if (key === 'e' || key === 'r') {  // its Approve or Reject button, then on to the next (user, 2026-10-19)
    row.querySelector(key === 'e' ? 'button.yes' : 'button.no')?.click();
    return;
  }
  if (key === 't' || key === 'y') {  // its video's Approve rest or Reject rest button (user, 2026-10-19)
    row.closest('.video').querySelector(key === 't' ? 'button.approve-rest' : 'button.reject-rest')?.click();
    return;
  }
  const t = Math.floor(ytPlayer.getCurrentTime());
  if (key === 'f') {  // current time into the Split box of the segment it falls in, and to the clipboard
    row.querySelector('input.at').value = fmt(t);
    copyText(fmt(t));
    document.getElementById('copied').textContent = `${fmt(t)} in the Split box`;
    setTimeout(() => { document.getElementById('copied').textContent = ''; }, 1500);
  }
  if (key === 'a') setBounds(row, t, +row.dataset.end);
  if (key === 's') setBounds(row, +row.dataset.start, t);
  // the saved length: right after a switch the player still reports the previous video's
  const length = +row.closest('.video').dataset.duration || Math.floor(ytPlayer.getDuration());
  if (key === 'd') setBounds(row, 0, length - 1);
  const tod = row.querySelector('button.tod');
  if (tod && (key === 'q' || key === 'w') && tod.classList.contains('night') !== (key === 'w')) toggleNight(tod);
});
async function approveLikely() {
  // every undecided segment marked likely, after the reviewer says yes (never by itself)
  const rows = [...document.querySelectorAll('tr.seg.likely')].filter(r =>
    !r.classList.contains('approve') && !r.classList.contains('reject'));
  if (!rows.length || !confirm(`Approve ${rows.length} likely segments of `
      + `${new Set(rows.map(r => r.dataset.video)).size} videos?`)) return;
  for (const r of rows) {
    const btn = r.querySelector('button.yes');
    if (btn && !(await decide(btn, 'approve'))) break;
    r.classList.remove('likely');
  }
}
async function decide(btn, decision, advance = false) {
  const row = btn.closest('tr');
  const res = await fetch('decide', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video: row.dataset.video, entry: +row.dataset.entry, seg: +row.dataset.seg, decision,
                           bounds: [[+row.dataset.start, +row.dataset.end]] }) });
  if (!res.ok) { alert((await res.json()).error); return false; }
  row.classList.remove('approve', 'reject');
  row.classList.add(decision);
  update();
  if (advance) goToNextOpen(row);
  return true;
}
function nextOpen(row, otherVideo = false) {
  // next undecided segment: this video's first, also those above (unless otherVideo; the page moved on to the
  // next video while one above in this video was still open: user, 2026-10-16), then the following videos, then
  // from the top
  const mine = r => r.dataset.video === row.dataset.video;
  const open = r => !r.classList.contains('approve') && !r.classList.contains('reject') && !(otherVideo && mine(r));
  const rows = [...document.querySelectorAll('tr.seg:not(.applied)')];
  const i = rows.indexOf(row);
  const after = rows.slice(i + 1), before = rows.slice(0, Math.max(i, 0));
  return (!otherVideo && [...after, ...before].find(r => mine(r) && open(r))) || after.find(open) || before.find(open);
}
// the sticky player's height as it is, so a video scrolled to lands below it: a fixed 300 px left the next
// video's title under the player once the header grew (user, 2026-10-22)
new ResizeObserver(() => document.documentElement.style.setProperty(
  '--head', document.querySelector('header').offsetHeight + 'px')).observe(document.querySelector('header'));
function goToNextOpen(row) {
  const next = nextOpen(row);
  if (!next) return;
  clickedRow = next;  // the keys go on with it
  const target = next.closest('.video') === row.closest('.video') ? next : next.closest('.video');
  target.scrollIntoView({ behavior: 'smooth', block: 'start' });
  play(next.dataset.video, +next.dataset.start);
}
const COUNTRIES = {{ countries | tojson }};
const STATE_COUNTRIES = {{ state_countries | tojson }};
function fillCountries(select) {
  // the full list is added on first use, so 100 videos do not each carry 248 options
  if (select.dataset.filled) return;
  const current = select.value;
  select.innerHTML = '<option value="">Country</option>';
  for (const c of COUNTRIES) select.appendChild(new Option(c, c, false, c === current));
  select.dataset.filled = '1';
}
async function suggest(input) {
  const box = input.parentElement.querySelector('.loc-suggestions');
  const q = input.value.trim();
  const mine = input._request = (input._request || 0) + 1;  // only the newest response is shown
  box.classList.remove('open');
  if (q.length < 2) return;
  await new Promise(r => setTimeout(r, 120));  // a pause in the typing: one request, not one a key
  if (mine !== input._request) return;
  // a refused request says so: the public address's login timed out ("Log in again: reload the page", 401) or the
  // page is restarting, not an empty list (user, 2026-11-28: "Paphos" showed no Pafos)
  let res, list;
  try { res = await fetch('localities?q=' + encodeURIComponent(q)); } catch (err) { res = null; }
  if (mine !== input._request) return;
  box.innerHTML = '';
  if (!res || !res.ok) {
    const div = document.createElement('div');
    div.textContent = '⚠ ' + ((res && (await res.text()).trim()) || 'the page does not answer: reload it');
    box.appendChild(div);
    box.classList.add('open');
    return;
  }
  list = await res.json();
  for (const item of list) {
    const div = document.createElement('div');
    div.textContent = item.label;
    div.onmousedown = e => { e.preventDefault(); choose(input, item.value); };
    box.appendChild(div);
  }
  box.classList.toggle('open', list.length > 0);
}
// a locality of the channel's earlier videos (header), clicked: set for the selected video, in the group of its
// outlined segment, else its first group whose locality can still change (user, 2026-11-17)
function useChannelPlace(a) {
  const row = keyRow(), video = row ? row.dataset.video : ytReady && playingVideo();
  const boxes = [...document.querySelectorAll(`.locbox[data-video="${video}"]`)];
  const box = (row && boxes.find(b => b.dataset.entry === row.dataset.entry)) || boxes[0];
  if (!box) { alert(video ? `${video}: its locality cannot change any more` : 'Play or click a video first'); return; }
  choose(box.querySelector('.loc-name'), JSON.parse(a.dataset.loc));
  box.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}
function hideSuggestions(input) {
  setTimeout(() => input.parentElement.querySelector('.loc-suggestions').classList.remove('open'), 150);
}
function choose(input, [locality, state, country]) {
  const box = input.closest('.locbox');
  box.querySelector('.loc-name').value = locality;
  box.querySelector('.loc-state').value = state || '';
  const select = box.querySelector('.loc-country');
  fillCountries(select);
  select.value = country;
  box.querySelector('.loc-suggestions').classList.remove('open');
  saveLocality(input);
}
async function saveLocality(el) {
  const box = el.closest('.locbox');
  const locality = box.querySelector('.loc-name').value.trim();
  const state = box.querySelector('.loc-state').value.trim();
  const country = box.querySelector('.loc-country').value;
  const status = box.querySelector('.locstatus');
  if (!locality || !country) { status.textContent = '⚠ not set: give a locality and a country'; return; }
  // the mapping writes a state for these countries: without one typed, a best guess is filled in, to check (user,
  // 2026-10-22: offered, not refused)
  if (!state && STATE_COUNTRIES.includes(country)) {
    status.textContent = 'guessing the state…';
    let guess = {};
    try {
      guess = await (await fetch('state_guess?' + new URLSearchParams(
        { locality, country, video: box.dataset.video }))).json();
    } catch (e) {}
    if (!guess.state) { status.textContent = '⚠ no state found: add it (e.g. PA) to save'; return; }
    box.querySelector('.loc-state').value = guess.state;
    await saveLocality(el);
    status.textContent = `state ${guess.state} guessed from ${guess.source}: check it · ${status.textContent}`;
    return;
  }
  const res = await fetch('locality', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video: box.dataset.video, entry: +box.dataset.entry,
                           locality: [locality, state, country] }) });
  if (!res.ok) { alert((await res.json()).error); return; }
  const out = await res.json();
  if (out.merged) { reloadKeepingPlace(); return; }  // joined another group of this video with that locality
  updateApproveRest(box.closest('.video'));
  // the group's "+ new segment in …" names the locality just set, not the one the page was loaded with
  const add = document.querySelector(
    `button.newseg[data-video="${box.dataset.video}"][data-entry="${box.dataset.entry}"]:not([data-new-locality])`);
  if (add) add.textContent = `+ new segment in ${locality}`;
  // ... and it gets "+ new segment in a new locality" beside it, which the page draws only for a group that had a
  // locality when it was loaded: a group added with + add a locality had none (user, 2026-12-01)
  if (add && !add.parentNode.querySelector('button[data-new-locality]')) {
    const more = add.cloneNode(false);
    more.dataset.newLocality = '1';
    more.title = 'the same, under a new locality group whose locality you then pick';
    more.textContent = '+ new segment in a new locality';
    more.onclick = () => newSegment(more);
    add.after(' ', more);
  }
  status.textContent = out.new ? 'new locality: created on Apply, with the lookups the add-video form makes'
                               : '✓ in the mapping';
  showMap(box, out.new);
  refreshRoute(box.dataset.video);
}
// lat, lon as Google Maps gives them (user, 2026-10-28: the lookups are sometimes off and checked there): copied
// from its right-click menu ("52.36760, 4.90410"), its degrees ("52°22'03.4"N 4°54'14.8"E") or a link (a place's
// !3d...!4d..., else the view's @lat,lon)
const DMS = String.raw`(\\d+(?:\\.\\d+)?)°\\s*(?:(\\d+(?:\\.\\d+)?)['′]\\s*)?(?:(\\d+(?:\\.\\d+)?)["″]\\s*)?`;
function parseLatLon(text) {
  const t = String(text).trim();
  let m = t.match(/!3d(-?\\d+(?:\\.\\d+)?)!4d(-?\\d+(?:\\.\\d+)?)/);
  m = m || t.match(/@(-?\\d+(?:\\.\\d+)?),(-?\\d+(?:\\.\\d+)?)/);
  let lat, lon;
  if (m) {
    [lat, lon] = [+m[1], +m[2]];
  } else if ((m = t.match(new RegExp(DMS + '([NS])[\\\\s,;]*' + DMS + '([EW])', 'i')))) {
    const deg = (d, mi, s, h) => (+d + (+mi || 0) / 60 + (+s || 0) / 3600) * (/[SW]/i.test(h) ? -1 : 1);
    [lat, lon] = [deg(m[1], m[2], m[3], m[4]), deg(m[5], m[6], m[7], m[8])];
  } else if ((m = t.match(/^\\(?\\s*(-?\\d+(?:\\.\\d+)?)\\s*[,;\\s]\\s*(-?\\d+(?:\\.\\d+)?)\\s*\\)?$/))) {
    [lat, lon] = [+m[1], +m[2]];
  } else {
    return null;
  }
  return Math.abs(lat) <= 90 && Math.abs(lon) <= 180 ? { lat, lon } : null;
}
async function showMap(box, isNew) {
  // a locality not in the mapping yet: where the add-video lookups put it, to check before Apply creates it
  const map = box.querySelector('.locmap');
  // only the latest lookup draws: a slower one for a name typed before ("Middle Rive", MD) came back after the
  // corrected name's and put the marker 60 km off (xKSV3YwBNrI; user, 2026-10-28)
  const ticket = box.dataset.mapTicket = String(+(box.dataset.mapTicket || 0) + 1);
  map.innerHTML = '';
  if (!isNew) return;
  const q = new URLSearchParams({ locality: box.querySelector('.loc-name').value.trim(),
    state: box.querySelector('.loc-state').value.trim(), country: box.querySelector('.loc-country').value,
    video: box.dataset.video, entry: box.dataset.entry });
  map.textContent = 'finding it on the map…';
  const res = await fetch('where?' + q);
  const out = await res.json();
  if (box.dataset.mapTicket !== ticket) return;
  if (!res.ok) { map.textContent = '⚠ ' + out.error; return; }
  map.innerHTML = '<span class="where"></span> <input class="paste-at" size="30" ' +
    'placeholder="or paste lat, lon from Google Maps" title="as Google Maps copies them: 52.36760, 4.90410; ' +
    '52°22&#39;03.4&quot;N 4°54&#39;14.8&quot;E; or a Google Maps link"><div class="leafmap"></div>';
  const where = map.querySelector('.where'), paste = map.querySelector('.paste-at');
  const say = (lat, lon, moved) => where.textContent =
    `new locality at ${lat.toFixed(4)}, ${lon.toFixed(4)}` +
    (moved ? ' (moved by hand)' : ': drag the marker if it is off');
  say(out.lat, out.lon, out.moved);
  let marker = null, leaf = null;
  const setAt = async (lat, lon) => {
    const res = await fetch('at', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ video: box.dataset.video, entry: +box.dataset.entry, lat, lon }) });
    if (!res.ok) { alert((await res.json()).error); return false; }
    say(lat, lon, true);
    return true;
  };
  const pasted = async () => {
    const at = parseLatLon(paste.value);
    if (!at) { paste.classList.add('bad'); paste.title = 'not a lat, lon: e.g. 52.36760, 4.90410'; return; }
    paste.classList.remove('bad');
    if (!await setAt(at.lat, at.lon)) return;
    paste.value = '';
    if (marker) { marker.setLatLng([at.lat, at.lon]); leaf.setView([at.lat, at.lon], Math.max(leaf.getZoom(), 12)); }
  };
  paste.addEventListener('paste', () => setTimeout(pasted));  // the pasted text is in the box after the event
  paste.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); pasted(); } });
  if (!window.L) { where.textContent += ' (the map needs internet: Leaflet from unpkg.com)'; return; }
  leaf = L.map(map.querySelector('.leafmap'), { scrollWheelZoom: false }).setView([out.lat, out.lon], 12);
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
              { maxZoom: 18, attribution: '&copy; OpenStreetMap contributors' }).addTo(leaf);
  marker = L.marker([out.lat, out.lon], { draggable: true }).addTo(leaf);
  marker.on('dragend', () => { const { lat, lng } = marker.getLatLng(); setAt(lat, lng); });
}
document.querySelectorAll('.locmap[data-new]').forEach(m => showMap(m.closest('.locbox'), true));
const esc = x => String(x).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
// English for text in another language, marked with its language; the original on hover, and in its place on a
// click (and back) (translate; user, 2026-10-20)
const shownTr = (en, original, lang, html, origHtml) =>
  `<span class="tr" data-lang="${esc(lang || '')}" title="${esc((lang || 'the') + ' original: ' + original)}" ` +
  `data-other="${esc(origHtml || esc(original))}" onclick="flipTr(event, this)">${html || esc(en)}</span>`;
function flipTr(e, el) {
  if (e.target.closest('a')) return;  // a time in it plays
  // text selected to copy is left as it is (user, 2026-10-22): a drag ends in a click, and a double or triple click
  // selects a word or the line; so a single click flips only when no selection followed it
  clearTimeout(el.flip);
  if (e.detail > 1) return;
  el.flip = setTimeout(() => {
    if (String(getSelection())) return;
    const shown = el.innerHTML;
    el.innerHTML = el.dataset.other;
    el.dataset.other = shown;
    el.classList.toggle('orig');
  }, 300);
}
const TIMESTAMP = /(?<![\\d:])(?:(\\d{1,2}):)?(\\d{1,2}):(\\d{2})(?![\\d:])/g;
const URL_RE = /https?:\\/\\/[^\\s<>"]+[^\\s<>".,;:!?)\\]]/g;
const playLinks = (video, text) => esc(text)
  .replace(URL_RE, u => `<a href="${u}" target="_blank" rel="noopener">${u}</a>`)
  .replace(/(<a [^>]*>.*?<\\/a>)|(?<![\\d:])(?:(\\d{1,2}):)?(\\d{1,2}):(\\d{2})(?![\\d:])/g,
    (m, a, h, mi, se) => a ? a :
    `<a href="#" onclick="play('${video}', ${(+h || 0) * 3600 + +mi * 60 + +se}); return false;">${m}</a>`);
// a video's title, description and chapter names in English (translate); the chapters again once fetched; a text
// Google did not answer (its language null) is asked again a minute later, up to 10 times
function translateLater(div) {
  const tries = +(div.dataset.trTries || 0);
  if (tries >= 10) return;
  div.dataset.trTries = tries + 1;
  setTimeout(() => translateVideo(div), 60000);
}
async function translateVideo(div) {
  const video = div.dataset.video;
  try {
    const tr = await (await fetch('translate/' + video)).json();
    if (tr.title[1] === null || tr.description[1] === null || tr.chapters.some(c => c[3] === null)) {
      translateLater(div);
    }
    const h3 = div.querySelector('h3.vtitle');
    if (tr.title[0] && h3 && !h3.querySelector('.tr')) {
      h3.innerHTML = shownTr(tr.title[0], h3.textContent, tr.title[1]);
    }
    const desc = div.querySelector('.desctext');
    if (tr.description[0] && desc && !desc.querySelector('.tr')) {
      desc.innerHTML = shownTr('', desc.textContent, tr.description[1], playLinks(video, tr.description[0]),
                               desc.innerHTML);
    }
    const box = div.querySelector('.chapters');
    if (box && tr.chapters.some(c => c[2]) && !box.querySelector('.tr')) {
      box.innerHTML = '<b>Chapters</b>' + tr.chapters.map(([t, name, en, lang]) =>
        `<div><a href="#" onclick="play('${video}', ${t}); return false;">${fmt(t)}</a> ` +
        `${en ? shownTr(en, name, lang) : esc(name)}</div>`).join('');
    }
  } catch (e) { translateLater(div); /* no connection: shown untranslated meanwhile */ }
}
// translations at once, top to bottom (user, 2026-10-20: ZYbdS5u7OR4's Vietnamese waited for every video's chapters)
(async () => {
  for (const div of document.querySelectorAll('.video[data-video]')) await translateVideo(div);
})();
// YouTube's chapters, fetched once per video and one video at a time so the page stays quick
(async () => {
  for (const box of document.querySelectorAll('.chapters[data-pending]')) {
    try {
      const list = await (await fetch('chapters/' + box.dataset.video)).json();
      if (!list.length) continue;
      box.innerHTML = '<b>Chapters</b>' + list.map(([t, title]) =>
        `<div><a href="#" onclick="play('${box.dataset.video}', ${t}); return false;">${fmt(t)}</a> ` +
        `${esc(title)}</div>`).join('');
      await translateVideo(box.closest('.video'));
    } catch (e) { /* no connection: the next page load tries again */ }
  }
})();
// after a reload (a join, a split) the browser refills inputs by position, so rows that moved would show another
// row's times, which a later edit would then save: always show the saved ones
window.addEventListener('pageshow', () => {
  document.querySelectorAll('tr.seg').forEach(r => { if (r.querySelector('.t-start')) showBounds(r); });
  document.querySelectorAll('input.at').forEach(i => { i.value = ''; });
  // and the saved country and vehicle, not what the browser restored by position ("Country" after a reload)
  document.querySelectorAll('select').forEach(s => {
    const saved = [...s.options].find(o => o.defaultSelected);
    if (saved) s.value = saved.value;
  });
});
function parseTime(text) {
  // m:ss, h:mm:ss, seconds (754), YouTube's 754s and a link with t=754 or t=12m34s (user, 2026-10-16: videos that
  // only play on YouTube itself give the time in seconds)
  text = text.trim();
  const link = text.match(/[?&#]t=(?:(\\d+)h)?(?:(\\d+)m)?(\\d+)s?\\b/);
  if (link) return (+link[1] || 0) * 3600 + (+link[2] || 0) * 60 + +link[3];
  text = text.replace(/s$/, '');
  const parts = text.split(':').map(Number);
  return parts.length && parts.every(n => Number.isFinite(n)) ? parts.reduce((a, b) => a * 60 + b, 0) : NaN;
}
function reloadKeepingPlace(video, t) {
  // after a reload, come back to the same video and moment instead of an empty player
  if (!video && ytReady && playingVideo()) { video = playingVideo(); t = ytPlayer.getCurrentTime(); }
  // nothing playing: come back to the same scroll position
  sessionStorage.setItem('resume', JSON.stringify(video ? { video, t: t || 0 } : { y: window.scrollY }));
  location.reload();
}
async function newSegment(btn) {
  const video = btn.dataset.video;
  const here = ytReady && playingVideo() === video;
  const res = await fetch('add', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video, entry: +btn.dataset.entry, new_locality: !!btn.dataset.newLocality,
                           at: here ? Math.floor(ytPlayer.getCurrentTime()) : null,
                           duration: here ? Math.floor(ytPlayer.getDuration()) : null }) });
  if (!res.ok) { alert((await res.json()).error); return; }
  reloadKeepingPlace(video, (await res.json()).start);
}
async function postSegment(row, url, extra) {
  const res = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video: row.dataset.video, entry: +row.dataset.entry, seg: +row.dataset.seg,
                           bounds: [[+row.dataset.start, +row.dataset.end]], ...extra }) });
  if (!res.ok) { alert((await res.json()).error); return; }
  reloadKeepingPlace();
}
async function splitAt(btn) {
  const row = btn.closest('tr');
  const text = row.querySelector('input.at').value.trim();
  const at = parseTime(text);
  if (!Number.isFinite(at)) { alert(`"${text}" is not a time: use m:ss or h:mm:ss, e.g. 17:29`); return; }
  if (!(at > +row.dataset.start && at < +row.dataset.end)) {
    alert(`${text} is outside this segment (${fmt(+row.dataset.start)}–${fmt(+row.dataset.end)}): ` +
          'use the Split box of the segment that contains it, or press F while the video plays there');
    return;
  }
  await postSegment(row, 'split', { at });
}
async function putSplitBack(btn) {
  // the segment of this video that now holds the moment a split was removed at
  const at = +btn.dataset.at;
  const row = [...document.querySelectorAll(`tr.seg[data-video="${btn.dataset.video}"]`)]
    .find(r => +r.dataset.start < at && at < +r.dataset.end && !r.classList.contains('applied'));
  if (!row) { alert(`No open segment of this video contains ${fmt(at)}.`); return; }
  await postSegment(row, 'split', { at });
}
async function moveSegment(btn) {
  await postSegment(btn.closest('tr'), 'move', {});
}
async function toggleNight(btn) {
  const row = btn.closest('tr');
  const res = await fetch('night', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video: row.dataset.video, entry: +row.dataset.entry, seg: +row.dataset.seg,
                           bounds: [[+row.dataset.start, +row.dataset.end]] }) });
  if (!res.ok) { alert((await res.json()).error); return; }
  const { night } = await res.json();
  btn.textContent = night ? 'night' : 'day';
  btn.classList.toggle('night', !!night);
}
async function setVehicle(video, select) {
  const res = await fetch('vehicle', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video, vehicle_type: +select.value }) });
  if (!res.ok) { alert((await res.json()).error); location.reload(); }
}
async function mergeSplit(btn, video, entry, seg) {
  // the segments' times as they are now: A, S, D and the time boxes change them without a reload
  const row = i => document.querySelector(`tr.seg[data-video="${video}"][data-entry="${entry}"][data-seg="${i}"]`);
  const bounds = [row(seg), row(seg + 1)].map(r => [+r.dataset.start, +r.dataset.end]);
  btn.disabled = true;  // a second click would send the segments that are already joined
  const res = await fetch('merge', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video, entry, seg, bounds }) });
  if (!res.ok) { btn.disabled = false; alert((await res.json()).error); return; }
  reloadKeepingPlace();
}
// all segments of a locality as one (user, 2026-10-16), after a confirmation
async function mergeAll(btn, video, entry, count) {
  const rows = [...Array(count).keys()].map(i =>
    document.querySelector(`tr.seg[data-video="${video}"][data-entry="${entry}"][data-seg="${i}"]`));
  const bounds = rows.map(r => [+r.dataset.start, +r.dataset.end]);
  const t = s => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  const a = Math.min(...bounds.map(b => b[0])), b = Math.max(...bounds.map(b => b[1]));
  if (!confirm(`Join all ${count} segments of this locality into one, ${t(a)}–${t(b)}? `
               + 'The left-out parts between them are included and their decisions cleared.')) return;
  btn.disabled = true;
  const res = await fetch('merge_all', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video, entry, seg: 0, bounds }) });
  if (!res.ok) { btn.disabled = false; alert((await res.json()).error); return; }
  reloadKeepingPlace();
}
// approving needs a locality: without one the approved segments could not be added to the mapping
function updateApproveRest(video) {
  const btn = video && video.querySelector('.approve-rest');
  if (!btn) return;
  const missing = [...video.querySelectorAll('.locbox')].some(b =>
    !b.querySelector('.loc-name').value.trim() || !b.querySelector('.loc-country').value);
  btn.disabled = missing;
  btn.title = missing ? 'set the locality (and its country) first' : '';
}
document.querySelectorAll('.video').forEach(updateApproveRest);
async function approveRest(btn) {
  const video = btn.closest('.video');
  for (const row of video.querySelectorAll('tr.seg:not(.approve):not(.reject):not(.applied)')) {
    if (!await decide(row.querySelector('.yes'), 'approve')) return;
  }
  const last = [...video.querySelectorAll('tr.seg')].pop();
  if (last) goToNextOpen(last);
}
async function rejectRest(btn) {
  const video = btn.closest('.video');
  for (const row of video.querySelectorAll('tr.seg:not(.approve):not(.reject):not(.applied)')) {
    if (!await decide(row.querySelector('.no'), 'reject')) return;
  }
  const last = [...video.querySelectorAll('tr.seg')].pop();
  if (last) goToNextOpen(last);
}
async function rejectChannel() {
  if (!confirm('Reject the whole channel? Every undecided segment in this batch is rejected, the fetcher stops ' +
               'the channel, and the channels sheet will say Rejected.')) return;
  const res = await fetch('reject_channel', { method: 'POST' });
  if (!res.ok) { alert((await res.json()).error); return; }
  const out = await res.json();
  alert(`${out.rejected} segments rejected; the channel is rejected.`);
  location.reload();
}
async function dropGroup(btn) {
  const res = await fetch('drop_group', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video: btn.dataset.video, entry: +btn.dataset.entry }) });
  if (!res.ok) { alert((await res.json()).error); return; }
  reloadKeepingPlace();
}
async function addLocality(btn) {
  const res = await fetch('add_locality', { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ video: btn.dataset.video }) });
  if (!res.ok) { alert((await res.json()).error); return; }
  reloadKeepingPlace();
}
async function markVideo(btn, what, label) {
  const res = await fetch('mark', { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                    body: JSON.stringify({ video: btn.dataset.video, what: what }) });
  if (!res.ok) { alert((await res.json()).error); return; }
  const out = await res.json();
  if (out.rejects_channel) alert(`${out.marked} videos of this channel are marked ${label}: the fetcher rejects ` +
                                 'the channel before its next batch, and the sheet will say Rejected.');
  // the marked video leaves the page: go on with the next video's first undecided segment
  const next = nextOpen(btn.closest('.video').querySelector('tr.seg') || btn, true);
  reloadKeepingPlace(next ? next.dataset.video : null, next ? +next.dataset.start : 0);
}
const markSpedUp = btn => markVideo(btn, 'sped_up', 'sped up');
const markGhosts = btn => markVideo(btn, 'ghosts', 'with ghosts');
async function undoRedo(btn, what) {
  const res = await fetch(what, { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                  body: JSON.stringify({ video: btn.dataset.video }) });
  if (!res.ok) { alert((await res.json()).error); return; }
  // stay on this video (at the player's moment if it is the one playing), not on another one in the player
  const v = btn.dataset.video;
  reloadKeepingPlace(v, ytReady && playingVideo() === v ? ytPlayer.getCurrentTime() : 0);
}
async function rejectVideo(btn) {
  const video = btn.closest('.video');
  const rows = [...video.querySelectorAll('tr.seg:not(.reject):not(.applied)')];
  if (rows.length) {  // one request for all: one per segment rewrote the plan as many times (slow on long videos)
    const res = await fetch('reject_segments', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ segments: rows.map(r => ({ video: r.dataset.video, entry: +r.dataset.entry,
        seg: +r.dataset.seg, bounds: [[+r.dataset.start, +r.dataset.end]] })) }) });
    if (!res.ok) { alert((await res.json()).error); return; }
    for (const row of rows) { row.classList.remove('approve'); row.classList.add('reject'); }
    update();
  }
  const last = [...video.querySelectorAll('tr.seg')].pop();
  if (last) goToNextOpen(last);
}
function update() {
  const rows = [...document.querySelectorAll('tr.seg:not(.applied)')];
  const yes = rows.filter(r => r.classList.contains('approve')).length;
  const no = rows.filter(r => r.classList.contains('reject')).length;
  const open = rows.length - yes - no;
  // "N undecided" goes to the first undecided segment of the list (user, 2026-10-17)
  document.getElementById('status').innerHTML =
    `${rows.length} segments to review: ${yes} approved, ${no} rejected, ` +
    (open ? `<a href="#" onclick="toFirstOpen(); return false" title="go to the first undecided segment">` +
            `${open} undecided</a>` : '0 undecided') +
    (APPROVED_HIDDEN ? ` (+${APPROVED_HIDDEN} approved in finished videos, waiting for Apply)` : '');
  document.getElementById('apply').disabled = yes + APPROVED_HIDDEN === 0;
}
function toFirstOpen() {
  const row = [...document.querySelectorAll('tr.seg:not(.applied)')]
    .find(r => !r.classList.contains('approve') && !r.classList.contains('reject'));
  if (!row) return;
  clickedRow = row;  // the keys go on with it
  // at once, not smoothly: the jump can cross the whole page
  window.scrollTo({ top: row.closest('.video').getBoundingClientRect().top + window.scrollY - 8 });
  play(row.dataset.video, +row.dataset.start);
}
const APPROVED_HIDDEN = {{ approved_hidden }};  // approved segments of finished videos, which are not shown
document.getElementById('apply').onclick = async () => {
  const rows = [...document.querySelectorAll('tr.seg:not(.applied)')];
  const yes = rows.filter(r => r.classList.contains('approve')).length + APPROVED_HIDDEN;
  const open = rows.filter(r => !r.classList.contains('approve') && !r.classList.contains('reject')).length;
  if (!confirm(`Write ${yes} approved segment(s) to the mapping file?` +
               (open ? `\n${open} undecided segment(s) stay here for later.` : ''))) return;
  const btn = document.getElementById('apply');
  btn.disabled = true; btn.textContent = 'Applying…';
  let res = null, out;
  try {
    res = await fetch('apply', { method: 'POST' });
    out = await res.json();
  } catch (e) {  // the answer got lost (server restarted, sleep): what was added is marked applied in the plan
    out = { error: `No answer from the page server (${e.message}). Reload the page: segments already added ` +
                   'show as applied, the others can be applied again.' };
  }
  document.getElementById('log').textContent = out.error || out.log.join('\\n');
  btn.disabled = false; btn.textContent = 'Apply approved segments to the mapping';
  // a segment not added keeps the log on screen: the reload hid why (Bridge of Walls, user, 2026-10-24)
  const missed = (out.log || []).filter(line => /not added|not set|changed on the page/.test(line));
  if (missed.length && !out.error) showProblems(missed);
  if (res && res.ok && !out.error && !missed.length) setTimeout(() => location.reload(), 4000);
};
// what Apply could not add, alone in the list, each line a link to its segment, which is marked on the page; the
// first is shown (user, 2026-10-25: a video without its locality was lost among the lines of the added ones)
function showProblems(lines) {
  const log = document.getElementById('log');
  log.textContent = '';
  const first = [];
  for (const line of lines) {
    const m = line.match(/^([\\w-]{11})(?: (\\d+)-(\\d+))?:/);
    const rows = !m ? [] : [...document.querySelectorAll(`tr.seg[data-video="${m[1]}"]:not(.applied)`)].filter(r =>
      m[2] ? +r.dataset.start === +m[2] : r.classList.contains('approve') && !entryLocality(r));
    rows.forEach(r => r.classList.add('problem'));
    const a = document.createElement('a');
    a.href = '#'; a.className = 'problem'; a.textContent = line;
    a.onclick = e => { e.preventDefault(); goToProblem(rows[0], m && m[1]); };
    log.append(a, document.createElement('br'));
    if (!first.length) first.push(rows[0], m && m[1]);
  }
  goToProblem(...first);
}
function entryLocality(row) {
  const box = row.closest('.video').querySelector(`.locbox[data-entry="${row.dataset.entry}"]`);
  return !box || (box.querySelector('.loc-name').value.trim() && box.querySelector('.loc-country').value);
}
function goToProblem(row, video) {
  const el = row || (video && document.querySelector(`.video[data-video="${video}"]`));
  if (!el) return;
  if (row) clickedRow = row;  // the keys go on with it
  window.scrollTo({ top: el.closest('.video').getBoundingClientRect().top + window.scrollY - 8 });
  if (row) play(row.dataset.video, +row.dataset.start);
  else play(video, 0);
}
update();
const resume = JSON.parse(sessionStorage.getItem('resume') || 'null');
if (resume) {
  sessionStorage.removeItem('resume');
  history.scrollRestoration = 'manual';  // otherwise the browser's own scroll restore wins after loading
  const row = resume.video && document.querySelector(`tr.seg[data-video="${resume.video}"]`);
  const scroll = () => row ? row.closest('.video').scrollIntoView({ block: 'start' })
                           : window.scrollTo(0, resume.y || 0);
  scroll();
  window.addEventListener('load', () => setTimeout(scroll, 50));
  if (resume.video) play(resume.video, resume.t);
}
</script>
<script>
// a drive "from A to B": its car route, with where each locality on the way starts and its segments' times
function drawRoute(el) {
  if (!window.L) { el.textContent = 'the map needs internet (Leaflet from unpkg.com)'; return; }
  const route = JSON.parse(el.dataset.route), times = JSON.parse(el.dataset.times);
  const mss = t => `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`;
  const map = L.map(el, { scrollWheelZoom: false });
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',
              { maxZoom: 18, attribution: '&copy; OpenStreetMap contributors' }).addTo(map);
  const line = L.polyline(route.path, { color: '#2a6fdb', weight: 4 }).addTo(map);
  route.stops.forEach(([lat, lon, name], i) => {
    L.circleMarker([lat, lon], { radius: 5, color: i ? '#c0392b' : '#27ae60', fillOpacity: 1 })
      .bindTooltip(`${i + 1}. ${name}` +
                   (times[name] || []).map((s, j) => `${j ? ',' : ''} ${mss(s.start)}–${mss(s.end)}`)
                    .join(''), { permanent: true, direction: 'right' }).addTo(map);
  });
  map.fitBounds(line.getBounds(), { padding: [20, 20] });
}
document.querySelectorAll('.routemap').forEach(drawRoute);
// ... drawn again as localities are set, without reloading the page (user, 2026-11-09: the map "does not get
// updated when more localities are assigned to segments")
async function refreshRoute(video) {
  const slot = document.querySelector(`.routeslot[data-video="${video}"]`);
  if (!slot) return;
  let out;
  try { out = await (await fetch('route?' + new URLSearchParams({ video }))).json(); } catch (e) { return; }
  slot.innerHTML = '';
  if (!out.route) return;
  const el = document.createElement('div');
  el.className = 'routemap';
  el.dataset.route = JSON.stringify(out.route);
  el.dataset.times = JSON.stringify(out.times);
  el.title = out.car ? 'the car route the localities were estimated from'
                     : 'the localities in the order the video passes them';
  slot.appendChild(el);
  drawRoute(el);
}
</script>
<script src="https://www.youtube.com/iframe_api"></script>
</body></html>"""


# Likely approvals (user, 2026-11-12: "pre-filling likely decisions … you only confirm"): in a batch whose decided
# segments are LIKELY_RATE+ approved (LIKELY_MIN at least), an undecided segment of a video whose note warns of
# nothing (LIKELY_WARN): of such reviewed segments 97% were approved (99.5% at a batch rate of 95%); the page marks
# them and approves them all on one confirmed click, never by itself
LIKELY_RATE, LIKELY_MIN = 0.9, 20
LIKELY_WARN = re.compile(r'check|\?|walk|sped|ghost|edit|reject|driver|not facing|rear|dusk|night|drone|stopped|cut')


def likely_videos(plan):
    """The videos whose undecided segments the review page marks as likely approvals (see LIKELY_RATE)."""
    done = [g['decision'] == 'approve' for p in plan for e in p.get('entries', []) for g in e['segments']
            if g.get('decision')]
    if len(done) < LIKELY_MIN or sum(done) < LIKELY_RATE * len(done):
        return set()
    return {p['video'] for p in plan if 'entries' in p and not any(
        LIKELY_WARN.search(x) for x in (p.get('note') or '').split('; ')
        if x and not x.startswith(('stationary', 'vehicle from', 'intro', 'outro', 'locality')))}


def localities_route(p, plan_dir, mapping):
    """{'path', 'stops'} for the review page's map of a video with several localities and no car route (split by
    its chapters or a GPS overlay; user, 2026-10-11): the GPS track if the picture has one, else straight lines
    between the towns; a stop per locality where its first segment starts. None for fewer than two placed stops."""
    entries = sorted((e for e in p.get('entries', []) if e.get('locality') and e['segments']),
                     key=lambda e: min(s['start'] for s in e['segments']))
    if len({tuple(e['locality']) for e in entries}) < 2:
        return None
    sig_path = os.path.join(plan_dir, f"{p['video']}_signals.npz")
    gps = np.zeros((0, 3))
    if os.path.exists(sig_path):
        with np.load(sig_path) as z:
            gps = np.asarray(z['gps']).reshape(-1, 3) if 'gps' in z else gps
    # with the signs split_gps placed its towns by (gps_fit): passeios_no_rio_com_uber's overlay read without its
    # minus signs put Rio's track in Saudi Arabia (kZkUHpCBmtI; user, 2026-12-06: "map shows locations not in Brazil")
    if len(gps):
        track = [tuple(x) for x in gps.tolist()]
        fit = gps_fit(track, mapping[mapping['country'].isin({e['locality'][2] for e in entries})]) \
            or gps_fit(track, mapping)
        gps = np.asarray(fit).reshape(-1, 3) if fit else np.zeros((0, 3))
    stops, seen = [], set()
    for e in entries:
        name = e['locality'][0]
        if name in seen:
            continue
        seen.add(name)
        start = min(s['start'] for s in e['segments'])
        if len(gps):
            _, lat, lon = gps[np.argmin(np.abs(gps[:, 0] - start))]
        else:
            _, row = add_video.get_existing_locality_row(mapping, *e['locality'])
            # ... a locality not in the mapping yet where its marker was put, else where OpenStreetMap has it
            # (user, 2026-11-09: the map showed only once two of a video's localities were in the mapping)
            if row is not None and pd.notna(row['lat']):
                lat, lon = float(row['lat']), float(row['lon'])
            elif e.get('at'):
                lat, lon = e['at'][0], e['at'][1]
            elif (code := _iso2(e['locality'][2])) and (h := _osm_place(
                    ', '.join(x for x in e['locality'][:2] if x), (code,))):
                lat, lon = h[4], h[5]
            else:
                continue
        stops.append([float(lat), float(lon), name])
    if len(stops) < 2:
        return None
    path = gps[::max(1, len(gps) // 300), 1:].tolist() if len(gps) >= 2 else [st[:2] for st in stops]
    return {'path': path, 'stops': stops}


def review(plan_path, port=None):
    """Local page to approve or reject every proposed segment, then apply only the approved ones."""
    from flask import Flask, jsonify, render_template_string, request, send_from_directory
    from markupsafe import Markup, escape

    plan_dir = os.path.dirname(os.path.abspath(plan_path))
    IN_REVIEW_PAGE[0] = True
    app = Flask(__name__)
    app.jinja_env.globals["note_html"] = note_html  # the note, its warnings in red
    app.jinja_env.globals["gap_reason"] = gap_reason  # why two segments are apart, on the split rows
    channel_cache = {}
    local_dir = os.path.join(plan_dir, LOCAL_VIDEOS)
    fetching = {}  # video: its download's thread, then why it failed ('' when done)

    def channel_link(plan):
        """{name, url} of the batch's YouTube channel, shown above the clock (user, 2026-10-13): its title from the
        YouTube Data API, once per page server, else the folder's name."""
        if not channel_cache:
            cid = next((p['channel_id'] for p in plan if p.get('channel_id')), None)
            name = os.path.basename(plan_dir)
            if cid:
                try:
                    items = _api('channels', part='snippet', id=cid).get('items', [])
                    snippet = items[0]['snippet'] if items else {}
                    name = snippet.get('title') or name
                    handle = snippet.get('customUrl')
                    url = f'https://www.youtube.com/{handle}' if handle else f'https://www.youtube.com/channel/{cid}'
                except (RuntimeError, KeyError, IndexError, requests.RequestException):
                    url = f'https://www.youtube.com/channel/{cid}'
                channel_cache.update(name=name, url=url)
        return channel_cache or None

    def load():
        if not os.path.exists(plan_path):  # a channel run that has not finished its first video yet
            return []
        with open(plan_path) as f:
            return json.load(f)

    def save(plan):
        tmp = plan_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(plan, f, indent=1)
        os.replace(tmp, plan_path)

    # every change holds the plan lock from reading to saving, so a channel run writing the same plan
    # (adding analysed videos while you review) never interleaves with it
    held = {}

    # undo and redo per video, kept in the plan itself (p['undo'], p['redo']: the video's entry before each change,
    # newest last), so they outlast a restarted review page and are the same in every tab (user, 2026-10-10: an undo
    # held only in one page's memory looked like it changed other videos)
    UNDO_KEEP = 10
    before = {}

    def bare(p):
        return {k: v for k, v in p.items() if k not in ('undo', 'redo')}

    @app.before_request
    def take_lock():
        # not Apply: it looks up new localities (WorldPop alone took minutes) and every other click on the page
        # waited behind it (user, 2026-10-24); it takes the lock only to record each segment (mark_applied)
        if request.method == 'POST' and request.path != '/apply':
            key = id(request._get_current_object())
            held[key] = lock = plan_lock(plan_path)
            lock.__enter__()
            video = (request.get_json(silent=True) or {}).get('video')
            if video and request.path not in ('/apply', '/undo', '/redo'):
                p = next((p for p in load() if p['video'] == video), None)
                if p is not None:
                    before[key] = (video, json.dumps(bare(p)))

    @app.after_request
    def remember(response):
        change = before.pop(id(request._get_current_object()), None)
        if change and response.status_code < 400:  # still under the plan lock: teardown releases it
            plan = load()
            p = next((p for p in plan if p['video'] == change[0]), None)
            if p is not None and json.dumps(bare(p)) != change[1]:
                p['undo'] = (p.get('undo', []) + [change[1]])[-UNDO_KEEP:]
                p.pop('redo', None)
                save(plan)
        return response

    @app.teardown_request
    def release_lock(exc):
        before.pop(id(request._get_current_object()), None)  # a request that failed leaves no change behind
        lock = held.pop(id(request._get_current_object()), None)
        if lock:
            lock.__exit__(None, None, None)

    def step(back, forward):
        """Put a video back to the state on top of its back stack ('undo' or 'redo'), its current one going on
        forward."""
        video = request.get_json()['video']
        plan = load()
        i = next((i for i, p in enumerate(plan) if p['video'] == video), None)
        if i is None:
            return jsonify(error=stale), 409
        p = plan[i]
        if not p.get(back):
            return jsonify(error=f'nothing to {back} for this video'), 400
        if any(s.get('applied') for e in p.get('entries', []) for s in e['segments']):
            return jsonify(error='this video is already (partly) in the mapping: change it there'), 409
        stacks = {back: p[back][:-1], forward: (p.get(forward, []) + [json.dumps(bare(p))])[-UNDO_KEEP:]}
        plan[i] = {**json.loads(p[back][-1]), **{k: v for k, v in stacks.items() if v}}
        save(plan)
        return jsonify(ok=True, undo=len(plan[i].get('undo', [])), redo=len(plan[i].get('redo', [])))

    @app.route('/undo', methods=['POST'])
    def undo():
        return step('undo', 'redo')

    @app.route('/redo', methods=['POST'])
    def redo():
        return step('redo', 'undo')

    @app.route('/')
    def index():
        # the first REVIEW_PAGE videos with something left to decide; finished ones stay in the plan but off the
        # page, and make room for the next on reload
        plan = load()
        segs = {p['video']: [s for e in p['entries'] for s in e['segments']] for p in plan if 'entries' in p}
        waiting = [v for v, ss in segs.items() if any(not s.get('decision') and not s.get('applied') for s in ss)]
        # ... but not one whose batch is still running and has not looked for its locality yet: a run shows each
        # video as soon as it is analysed and locates them all at its end ("located"), so the page offered them with
        # none (DcoqzhHHzaQ "No Traffic On Easter Day | Hamilton | New Zealand", livenewzealand on lin5080c; user,
        # 2026-12-03: "city in title")
        locating = unlocated(plan) if batch_processing(plan_dir) else set()
        waiting = [v for v in waiting if v not in locating]
        open_videos = set(waiting[:REVIEW_PAGE])
        # approved but held back for want of a locality: shown until it is set, or Apply can never add them
        open_videos |= {p['video'] for p in plan for e in p.get('entries', []) if not e.get('locality')
                        and any(s.get('decision') == 'approve' and not s.get('applied') for s in e['segments'])}
        # a locality group just added, with no segment yet: the reviewer is adding to it (a video whose segments were
        # all decided vanished on "+ add a locality": 5f3r-Q3Wtrc, vx4nUURTgHA; user, 2026-10-13)
        open_videos |= {p['video'] for p in plan for e in p.get('entries', []) if not e['segments']}
        # decided and not applied yet: stays, to be corrected before Apply (user, 2026-10-14: finished videos vanished
        # on the reload a merge makes); ?done=1 shows the applied ones too
        # (a rejection until the next Apply marks it done: it is never applied, and would stay for ever)

        def pending(s):
            return s.get('decision') == 'approve' and not s.get('applied') or \
                s.get('decision') == 'reject' and not s.get('done')
        open_videos |= {v for v, ss in segs.items() if any(pending(s) for s in ss)}
        applied = {v for v, ss in segs.items() if any(s.get('applied') for s in ss)}
        if request.args.get('done'):
            open_videos |= applied
        # a video with every segment rejected is off the page from the next load on, Apply or not (user, 2026-11-25:
        # "don't show videos that I rejected previously"); ?rejected=1 shows those not past an Apply yet
        rejected = {v for v, ss in segs.items() if ss and all(s.get('decision') == 'reject' for s in ss)
                    and not all(s.get('done') for s in ss)} - applied
        if not request.args.get('rejected'):
            open_videos -= rejected
        approved_hidden = sum(s.get('decision') == 'approve' and not s.get('applied')
                              for v, ss in segs.items() if v not in open_videos for s in ss)
        descriptions = {v: describe(v) for v in open_videos}
        mapping = add_video.load_csv(add_video.FILE_PATH)
        shown = {tuple(e['locality']) for p in plan if p['video'] in open_videos
                 for e in p['entries'] if e.get('locality')}
        new_localities = {json.dumps(list(loc)) for loc in shown
                          if add_video.get_existing_locality_row(mapping, *loc)[0] is None}
        # a new locality group starts in the country of the video's other groups, else the one its title names
        # ("…,Puerto Rico"), else the batch's usual one
        usual = (Counter(e['locality'][2] for p in plan for e in p.get('entries', []) if e.get('locality'))
                 .most_common(1) or [(None,)])[0][0]
        video_country = {p['video']: next(iter(title_countries(p.get('title'))), usual)
                         for p in plan if p['video'] in open_videos}
        local_ready = sorted(f[:-4] for f in os.listdir(local_dir) if f.endswith('.mp4')
                             and not f.endswith(('.dl.mp4', LOCAL_KEPT))) if os.path.isdir(local_dir) else []
        return render_template_string(REVIEW_HTML, plan=plan, open_videos=open_videos, approved_hidden=approved_hidden,
                                      locating=len(locating),
                                      local_ready=local_ready,
                                      channel=channel_link(plan),
                                      channel_places=channel_places(
                                          Counter(p.get('channel_id') for p in plan if p.get('channel_id'))
                                          .most_common(1)[0][0] if any(p.get('channel_id') for p in plan) else None,
                                          add_video._mtime_ns(add_video.FILE_PATH)),
                                      video_country=video_country,
                                      state_countries=sorted(c for c, has in mapping.groupby('country')['state']
                                                             .agg(lambda x: x.notna().mean() > 0.5).items() if has),
                                      new_localities=new_localities, waiting=len(waiting),
                                      more=len(set(waiting) - open_videos), show_done=bool(request.args.get('done')),
                                      rejected=len(rejected), show_rejected=bool(request.args.get('rejected')),
                                      applied=len(applied - (open_videos if not request.args.get('done') else set())),
                                      durations={v: video_duration(v) for v in open_videos},
                                      routes={p['video']: r for p in plan if p['video'] in open_videos
                                              and not p.get('route')
                                              and (r := localities_route(p, plan_dir, mapping))},
                                      likely=likely_videos(plan),
                                      signs={p['video']: s for p in plan if p['video'] in open_videos
                                             and (s := locality_signs(p))},
                                      max_merge_gap=MAX_MERGE_GAP_S, countries=COUNTRIES, vehicle_types=VEHICLE_TYPES,
                                      descriptions={v: d for v, d in descriptions.items() if d})

    def lookup(plan, d):
        """The video and segment list the page refers to, or (None, None) when the page shows an older plan."""
        p = next((p for p in plan if p['video'] == d['video']), None)
        try:
            segs = p['entries'][d['entry']]['segments']
            shown = [[s['start'], s['end']] for s in segs[d['seg']:d['seg'] + len(d['bounds'])]]
        except (TypeError, IndexError, KeyError):
            return None, None
        return (p, segs) if shown == d['bounds'] else (None, None)

    stale = 'The plan changed since this page was loaded. Reload the page and try again.'

    def overlap(p, seg, start, end):
        """Error text when start-end would overlap another segment of the video, else None. Rejected segments
        never reach the mapping, so a segment may take over their time."""
        for e in p['entries']:
            for o in e['segments']:
                if o is not seg and o.get('decision') != 'reject' and start < o['end'] and o['start'] < end:
                    return (f"that would overlap this video's segment {o['start'] // 60}:{o['start'] % 60:02d}"
                            f"–{o['end'] // 60}:{o['end'] % 60:02d}")
        return None

    def video_duration(video_id):
        """The video's length in s from its saved metadata, or None."""
        if (meta := read_meta(os.path.join(plan_dir, f'{video_id}_meta.json'))) is None:
            return None
        duration = meta.get('duration')
        return int(duration) if duration else None

    def describe(video_id):
        """Description (escaped, with its timestamps as play links) and chapters from the saved metadata."""
        if (meta := read_meta(os.path.join(plan_dir, f'{video_id}_meta.json'))) is None:
            return None
        text, parts, last = meta.get('description') or '', [], 0
        # links open in a new tab (a route on Google Maps: 2k7ZlvIZJoA; user, 2026-10-26), timestamps play
        link = r'(https?://[^\s<>"]+[^\s<>".,;:!?)\]])'
        for m in re.finditer(link + r'|(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?![\d:])', text):
            url, h, mins, secs = m.groups()
            parts += [escape(text[last:m.start()]),
                      Markup('<a href="{}" target="_blank" rel="noopener">{}</a>').format(url, url) if url else
                      Markup('<a href="#" onclick="play(\'{}\', {}); return false;">{}</a>').format(
                          video_id, int(h or 0) * 3600 + int(mins) * 60 + int(secs), m.group(0))]
            last = m.end()
        parts.append(escape(text[last:]))
        chapters = video_chapters(meta)  # YouTube's, else the description's timestamped lines
        return {'html': Markup('').join(parts), 'chapters': chapters, 'fetched': 'yt_chapters' in meta}

    @app.route('/translate/<video_id>')
    def translate(video_id):
        """English for a video's title, description and chapter names written in another language (user,
        2026-10-20: iLggcDY7PD0's Korean): {'title': [English, language], 'description': [...], 'chapters':
        [[s, name, English, language]]}, '' where the text is English already."""
        path = os.path.join(plan_dir, f'{video_id}_meta.json')
        meta = {}
        if re.fullmatch(r'[\w-]{11}', video_id):
            meta = read_meta(path) or {}
        p = next((p for p in load() if p['video'] == video_id), {})
        title = p.get('title') or meta.get('title')
        keep = [e['locality'][0] for e in p.get('entries', []) if e.get('locality')]  # the town names as written
        names = [name for _, name in video_chapters(meta)]
        joined, lang = shown_english('\n'.join(names), keep) if names else ('', '')  # one request for them all
        both = [(en, lang) for en in joined.split('\n')]
        if len(both) != len(names):
            both = [shown_english(name, keep) for name in names]
        return jsonify(title=shown_english(title, keep), description=shown_english(meta.get('description'), keep),
                       chapters=[[t, name, en.strip(), lang] for (t, name), (en, lang)
                                 in zip(video_chapters(meta), both)])

    @app.route('/chapters/<video_id>')
    def chapters(video_id):
        """The video's chapters, fetched from YouTube once (the Data API that listed the channel has none)."""
        path = os.path.join(plan_dir, f'{video_id}_meta.json')
        if not re.fullmatch(r'[\w-]{11}', video_id) or (meta := read_meta(path)) is None:
            return jsonify([])
        if 'yt_chapters' not in meta:
            try:
                meta['chapters'] = fetch_metadata(video_id)['chapters']
            except Exception:  # a bot check or no connection: try again on the next page load
                return jsonify(video_chapters(meta))
            meta['yt_chapters'] = True
            with open(path + '.tmp', 'w') as f:
                json.dump(meta, f)
            os.replace(path + '.tmp', path)
        return jsonify(video_chapters(meta))

    @app.route('/bounds', methods=['POST'])
    def bounds():
        """New start and end for a segment (the A, S and D keys); it may not overlap the video's other segments
        that are not rejected."""
        d = request.get_json()
        plan = load()
        p, segs = lookup(plan, d)
        if p is None:
            return jsonify(error=stale), 409
        s = segs[d['seg']]
        if s.get('applied'):
            return jsonify(error='this segment is already in the mapping'), 409
        start, end = int(d['start']), int(d['end'])
        if not 0 <= start < end:
            return jsonify(error='the start must be before the end'), 400
        length = video_duration(p['video'])
        if length and end > length:
            return jsonify(error=f'the video is only {length // 60}:{length % 60:02d} long'), 400
        if s.get('decision') != 'reject' and (error := overlap(p, s, start, end)):
            return jsonify(error=error), 400
        s['start'], s['end'] = start, end
        save(plan)
        return jsonify(start=start, end=end)

    @app.route('/add', methods=['POST'])
    def add_segment():
        """A new segment under a locality group, from the given time (or after the video's last segment)
        up to the video's next segment or its end. new_locality: under a new locality group instead (the video's
        empty one if it has one), whose locality is then picked (user, 2026-11-29: "+ new segment in a new
        locality" beside "+ new segment in Elm")."""
        d = request.get_json()
        plan = load()
        p = next((p for p in plan if p['video'] == d['video'] and 'entries' in p), None)
        if p is None or d['entry'] >= len(p['entries']):
            return jsonify(error=stale), 409
        e = p['entries'][d['entry']]
        if d.get('new_locality'):
            e = next((x for x in p['entries'] if not x['segments'] and not x.get('locality')), None)
            if e is None:
                e = {'locality': None, 'guessed': False, 'segments': []}
                p['entries'].append(e)
        taken = sorted((s['start'], s['end']) for x in p['entries'] for s in x['segments']
                       if s.get('decision') != 'reject')
        start = int(d['at']) if d.get('at') is not None else max((b for _, b in taken), default=0)
        if any(a <= start < b for a, b in taken):
            return jsonify(error=f'{start // 60}:{start % 60:02d} is inside an existing segment: split that '
                                 'segment instead, or play a part of the video no segment covers'), 400
        # the saved length first: right after a switch the player still reports the previous video's
        duration = video_duration(p['video']) or d.get('duration')
        ends = [a for a, _ in taken if a > start] + ([int(duration)] if duration else [])
        if not ends:
            return jsonify(error="the video's length is unknown: play it first, then add the segment"), 400
        end = min(ends)
        if end - start < 1:
            return jsonify(error='no room for a new segment there'), 400
        # day or night as the segment before it, in this group (in any group for a new one)
        before = sorted((s for x in ([e] if e['segments'] else p['entries']) for s in x['segments']
                         if s['end'] <= start), key=lambda s: s['end'])
        night = before[-1]['night'] if before else (e['segments'][0]['night'] if e['segments'] else 0)
        e['segments'] = sorted(e['segments'] + [{'start': start, 'end': end, 'night': night}],
                               key=lambda s: s['start'])
        save(plan)
        return jsonify(start=start, end=end)

    @app.route('/split', methods=['POST'])
    def split():
        d = request.get_json()
        plan = load()
        p, segs = lookup(plan, d)
        if p is None:
            return jsonify(error=stale), 409
        s = segs[d['seg']]
        if s.get('applied'):
            return jsonify(error='this segment is already in the mapping'), 409
        at = int(d['at'])
        if not s['start'] < at < s['end'] - 1:
            return jsonify(error='the split time must be inside the segment'), 400
        # the second part from the next second: the two do not share a second (user, 2026-10-16)
        segs[d['seg']:d['seg'] + 1] = [{'start': s['start'], 'end': at, 'night': s['night']},
                                       {'start': at + 1, 'end': s['end'], 'night': s['night']}]
        if at in p.get('removed_splits', []):  # put back: no false cut after all
            p['removed_splits'] = [t for t in p['removed_splits'] if t != at]
        save(plan)
        return jsonify(ok=True)

    @app.route('/add_locality', methods=['POST'])
    def add_locality():
        """An empty locality group for a video, for a locality its proposal missed; segments come with + new
        segment, or move in with → other locality."""
        d = request.get_json()
        plan = load()
        p = next((p for p in plan if p['video'] == d['video'] and 'entries' in p), None)
        if p is None:
            return jsonify(error=stale), 409
        if any(not e['segments'] and not e.get('locality') for e in p['entries']):
            return jsonify(error='this video already has an empty group: set its locality first'), 400
        p['entries'].append({'locality': None, 'guessed': False, 'segments': []})
        save(plan)
        return jsonify(ok=True)

    @app.route('/drop_group', methods=['POST'])
    def drop_group():
        """Remove a locality group with no segments (added by + add a locality and not used)."""
        d = request.get_json()
        plan = load()
        p = next((p for p in plan if p['video'] == d['video'] and 'entries' in p), None)
        if p is None or not 0 <= d['entry'] < len(p['entries']) or p['entries'][d['entry']]['segments']:
            return jsonify(error=stale), 409
        del p['entries'][d['entry']]
        save(plan)
        return jsonify(ok=True)

    @app.route('/move', methods=['POST'])
    def move():
        """Put a segment under a new locality group of the same video, whose locality is then picked."""
        d = request.get_json()
        plan = load()
        p, segs = lookup(plan, d)
        if p is None:
            return jsonify(error=stale), 409
        s = segs[d['seg']]
        if s.get('applied'):
            return jsonify(error='this segment is already in the mapping'), 409
        s.pop('decision', None)
        segs.pop(d['seg'])
        if not segs:
            p['entries'].pop(d['entry'])
        p['entries'].append({'locality': None, 'guessed': False, 'segments': [s]})
        save(plan)
        return jsonify(ok=True)

    def label(locality, state, country):
        return ', '.join(x for x in (locality, state, country) if x)

    names_cache = {}

    def locality_names():
        """([(lower-case names and aliases, locality, state, country)] of the mapping, {(lower-case name, country)}),
        read again only when the mapping changes: reading it on every key took half a second (user, 2026-10-20:
        the suggestions are slow to appear)."""
        mtime = os.path.getmtime(add_video.FILE_PATH)
        if names_cache.get('mtime') != mtime:
            df = add_video.load_csv(add_video.FILE_PATH)
            rows = []
            for locality, aka, state, country in zip(df['locality'], df['locality_aka'], df['state'], df['country']):
                names = [locality] + ([a.strip() for a in aka[1:-1].split(',')] if isinstance(aka, str) else [])
                rows.append(([n.lower() for n in names if isinstance(n, str)], locality,
                             state if isinstance(state, str) else None, country))
            names_cache.update(mtime=mtime, rows=rows, known={(n, r[3]) for r in rows for n in r[0]})
        return names_cache['rows'], names_cache['known']

    @app.route('/localities')
    def localities():
        """Mapping localities whose name or alternative name contains the query, as canonical rows."""
        q = request.args.get('q', '').strip().lower()
        if len(q) < 2:
            return jsonify([])
        rows, known = locality_names()
        hits = []
        for lower, locality, state, country in rows:
            if any(q in n for n in lower):
                # exact name or alias first ("la" -> Los Angeles), then names starting with it, then the rest
                rank = 0 if q in lower else 1 if any(n.startswith(q) for n in lower) else 2
                hits.append((rank, locality, state, country, False))
        # localities typed in for other videos of this plan that Apply has not created yet
        pending = {tuple(e['locality']) for p in load() for e in p.get('entries', []) if e.get('locality')}
        for locality, state, country in pending:
            low = locality.lower()
            if q in low and (low, country) not in known:
                hits.append((0 if low == q else 1 if low.startswith(q) else 2, locality, state, country, True))
        # of equal matches, those in the batch's countries first, then the bigger: "Brisbane" is Brisbane, QLD for an
        # Australian channel, not Brisbane, CA, which came first by its state (-wd7AeHc2io; user, 2026-11-23)
        here = {c for _, _, c in pending}
        pop = _populations(add_video._mtime_ns(add_video.FILE_PATH))
        people = {k: v for k, v in pop.items() if pd.notna(v)}
        hits.sort(key=lambda h: (h[0], h[3] not in here, -people.get((h[1], h[2], h[3]), 0), h[1], h[2] or '',
                                 h[3]))  # some localities have no state
        return jsonify([{'label': label(*h[1:4]) + (' (new: created on Apply)' if h[4] else ''),
                         'value': list(h[1:4])} for h in hits[:30]])

    @lru_cache(maxsize=None)
    def coordinates(locality, state, country):
        country = common.correct_country(country)
        data = add_video.get_locality_data(locality, common.get_iso2_country_code(country), state)
        return add_video.get_coordinates(locality, state, country, data)

    @app.route('/state_guess')
    def state_guess():
        """A state for a locality typed without one, in a country the mapping writes them for: a best guess to check,
        not a refusal (user, 2026-10-22). The mapping's locality of that name in the country (the one with the most
        videos), else the state OpenStreetMap puts it in, as the mapping writes it; a state the video's title names
        first (xKSV3YwBNrI: "Essex, Maryland To Middle River, Maryland" was guessed MN; user, 2026-10-28)."""
        locality, country = request.args.get('locality', '').strip(), request.args.get('country', '')
        rows = add_video.load_csv(add_video.FILE_PATH)
        rows = rows[rows['country'] == country]
        named = rows[rows['state'].notna() & (rows['locality'].map(_name_key) == _name_key(locality))]
        p = next((p for p in load() if p['video'] == request.args.get('video')), None)
        in_title = title_states(p.get('title')) if p and country == 'United States' else set()
        if len(named[named['state'].isin(in_title)]):
            named = named[named['state'].isin(in_title)]
        elif len(in_title) == 1:
            return jsonify(state=next(iter(in_title)), source='the title')
        if len(named):
            best = max(named.itertuples(), key=lambda r: len(add_video._parse_flat_list_cell(r.videos)))
            return jsonify(state=best.state, source='the mapping')
        try:
            hit = _nominatim('geocode', f'{locality}, {country}', addressdetails=True, language='en', timeout=15)
        except Exception:  # the lookups raise anything from network errors to missing fields
            hit = None
        state = _mapping_state(hit.raw.get('address', {}).get('state'), rows, country) if hit else None
        return jsonify(state=state, source='OpenStreetMap')

    @app.route('/where')
    def where():
        """Coordinates of a locality not in the mapping yet: where the marker was dragged to, else found as the
        add-video form will find them."""
        locality, country = request.args.get('locality', ''), request.args.get('country', '')
        p = next((p for p in load() if p['video'] == request.args.get('video') and 'entries' in p), None)
        entry = int(request.args.get('entry', -1))
        if p and 0 <= entry < len(p['entries']) and p['entries'][entry].get('at'):
            lat, lon = p['entries'][entry]['at']
            return jsonify(lat=lat, lon=lon, moved=True)
        # where the route put it (a drive through several towns): Apply takes it when the lookup by name lands
        # over 15 km away, at a namesake
        stops = ((p or {}).get('route') or {}).get('stops', [])
        near = next(((la, lo) for la, lo, name in stops if name == locality), None)
        try:
            lat, lon = coordinates(locality, request.args.get('state') or None, country)
        except Exception as e:  # the lookups raise anything from network errors to missing fields
            if not near:
                return jsonify(error=f'could not find {locality} ({e})'), 404
            lat = lon = None
        if near and (lat is None or lon is None or _km(float(lat), float(lon), *near) > 15):
            lat, lon = near
        if lat is None or lon is None:
            return jsonify(error=f'could not find {locality}, {country} on the map'), 404
        return jsonify(lat=float(lat), lon=float(lon))

    @app.route('/at', methods=['POST'])
    def set_at():
        """Where a new locality is, as dragged on its map: for every group of the plan with that locality."""
        d = request.get_json()
        plan = load()
        p = next((p for p in plan if p['video'] == d['video'] and 'entries' in p), None)
        if p is None or d['entry'] >= len(p['entries']) or not p['entries'][d['entry']].get('locality'):
            return jsonify(error=stale), 409
        loc = p['entries'][d['entry']]['locality']
        for e in (e for q in plan for e in q.get('entries', []) if e.get('locality') == loc):
            e['at'] = [round(float(d['lat']), 6), round(float(d['lon']), 6)]
        save(plan)
        return jsonify(ok=True)

    @app.route('/route')
    def route_now():
        """The map of a video's localities as the plan has them now (refreshRoute), with each one's kept times."""
        p = next((p for p in load() if p['video'] == request.args.get('video') and 'entries' in p), None)
        if p is None:
            return jsonify(route=None)
        route = p.get('route') or localities_route(p, plan_dir, add_video.load_csv(add_video.FILE_PATH))
        times = {}
        for e in p['entries']:
            if e.get('locality'):
                times.setdefault(e['locality'][0], []).extend(
                    s for s in e['segments'] if s.get('decision') != 'reject')
        return jsonify(route=route, times=times, car=bool(p.get('route')))

    @app.route('/locality', methods=['POST'])
    def set_locality():
        d = request.get_json()
        plan = load()
        p = next((p for p in plan if p['video'] == d['video'] and 'entries' in p), None)
        if p is None or d['entry'] >= len(p['entries']):
            return jsonify(error=stale), 409
        e = p['entries'][d['entry']]
        if any(s.get('applied') for s in e['segments']):
            return jsonify(error='these segments are already in the mapping'), 409
        suggested = e.get('locality') if e.get('guessed') else None
        locality, state, country = (str(x or '').strip() for x in d['locality'])
        state = state or None
        if not locality or country not in COUNTRIES:
            return jsonify(error='give a locality and pick a country'), 400
        rows = add_video.load_csv(add_video.FILE_PATH)
        rows = rows[rows['country'] == country]
        if not state and len(rows) and rows['state'].notna().mean() > 0.5:
            # without it Apply would make a second Northampton next to Northampton, MA
            return jsonify(error=f'give the state too: the mapping writes one for {country} (e.g. PA)'), 400
        if suggested and suggested != [locality, state, country]:
            try:  # a bigger city nearby for the town suggested: learnt for later suggestions
                record_merge(suggested, [locality, state, country], p['video'])
            except (OSError, ValueError, KeyError, TypeError):
                pass
        same = [o for o in p['entries'] if o is not e and o.get('locality') == [locality, state, country]]
        if same:  # this video already has a group for that locality: join it, overlapping segments as one
            joined = []
            for s in sorted(same[0]['segments'] + e['segments'], key=lambda s: s['start']):
                prev = joined[-1] if joined else None
                if (prev and s['start'] < prev['end'] and not prev.get('applied') and not s.get('applied')
                        and prev.get('decision') == s.get('decision')):
                    prev['end'] = max(prev['end'], s['end'])  # 40:19-46:27 inside 0:27-64:20 (rQ_b0lwCwCA)
                else:
                    joined.append(s)
            same[0]['segments'] = joined
            p['entries'].remove(e)
            save(plan)
            return jsonify(ok=True, merged=True)
        e['locality'], e['guessed'] = [locality, state, country], False
        # a marker dragged for this locality elsewhere in the plan holds here too; one for the old locality not
        at = next((o['at'] for q in plan for o in q.get('entries', []) if o is not e and o.get('at')
                   and o.get('locality') == e['locality']), None)
        e.pop('at', None)
        if at:
            e['at'] = at
        save(plan)
        idx, _ = add_video.get_existing_locality_row(add_video.load_csv(add_video.FILE_PATH), locality, state, country)
        return jsonify(ok=True, new=idx is None)

    @app.route('/night', methods=['POST'])
    def night():
        d = request.get_json()
        plan = load()
        p, segs = lookup(plan, d)
        if p is None:
            return jsonify(error=stale), 409
        seg = segs[d['seg']]
        if seg.get('applied'):
            return jsonify(error='this segment is already in the mapping'), 409
        seg['night'] = 1 - int(seg['night'])
        save(plan)
        return jsonify(night=seg['night'])

    @app.route('/reject_channel', methods=['POST'])
    def reject_channel():
        """Reject every undecided segment of the batch and mark the channel rejected: the fetcher stops it (here,
        or on a worker after the hourly sync) and the sheet says Rejected."""
        plan = load()
        n = reject_undecided(plan)
        save(plan)
        with open(os.path.join(plan_dir, CHANNEL_REJECTED), 'w') as f:
            f.write(f'rejected in review on {time.strftime("%Y-%m-%d")}')
        # every worker hears at once, not at the next hourly sync: it stops before its next video (user, 2026-10-19:
        # "stop workers from processing videos of a channel that has been rejected")
        subprocess.Popen([sys.executable, '-c', REJECT_ON_WORKERS, os.path.basename(plan_dir.rstrip('/')),
                          CHANNEL_REJECTED], cwd=HERE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return jsonify(ok=True, rejected=n)

    @app.route('/mark', methods=['POST'])
    def mark():
        """Mark a video sped up or with ghosts (REVIEW_MARKS) and reject what is left of it; two such videos
        reject the channel (the fetcher checks before each batch)."""
        d = request.get_json()
        if d.get('what') not in REVIEW_MARKS:
            return jsonify(error='unknown mark'), 400
        plan = load()
        p = next((p for p in plan if p['video'] == d['video']), None)
        if p is None:
            return jsonify(error=stale), 409
        p[d['what']] = True
        for e in p.get('entries', []):
            for seg in e['segments']:
                if not seg.get('applied'):
                    seg['decision'] = 'reject'
        save(plan)
        n = sum(bool(q.get(d['what'])) for q in plan)
        return jsonify(ok=True, marked=n, rejects_channel=n >= MARKED_REJECT)

    @app.route('/vehicle', methods=['POST'])
    def vehicle():
        d = request.get_json()
        plan = load()
        p = next((p for p in plan if p['video'] == d['video'] and 'entries' in p), None)
        if p is None:
            return jsonify(error=stale), 409
        if any(s.get('applied') for e in p['entries'] for s in e['segments']):
            return jsonify(error='this video is already in the mapping; change its vehicle in the mapping file'), 409
        if d['vehicle_type'] not in VEHICLE_TYPES:
            return jsonify(error='unknown vehicle type'), 400
        p['vehicle_type'] = d['vehicle_type']
        save(plan)
        return jsonify(ok=True)

    @app.route('/merge', methods=['POST'])
    def merge():
        d = request.get_json()
        plan = load()
        p, segs = lookup(plan, d)
        if p is None:
            return jsonify(error=stale), 409
        i = d['seg']
        a, b = segs[i], segs[i + 1]
        if a.get('applied') or b.get('applied'):
            return jsonify(error='one of these segments is already in the mapping'), 409
        # joining over a gap or a day/night change takes in the left-out footage and the first one's time of day
        segs[i:i + 2] = [{'start': min(a['start'], b['start']), 'end': max(a['end'], b['end']), 'night': a['night']}]
        if 0 <= b['start'] - a['end'] <= MAX_MERGE_GAP_S and a['night'] == b['night']:
            p.setdefault('removed_splits', []).append(a['end'])  # false cuts, kept for tuning the detector
        save(plan)
        return jsonify(ok=True)

    @app.route('/merge_all', methods=['POST'])
    def merge_all():
        """All segments of one locality of a video as one (Join all)."""
        d = request.get_json()
        plan = load()
        p, segs = lookup(plan, d)
        if p is None or len(d['bounds']) != len(segs):
            return jsonify(error=stale), 409
        if any(s.get('applied') for s in segs):
            return jsonify(error='one of these segments is already in the mapping'), 409
        for a, b in zip(segs, segs[1:]):
            if 0 <= b['start'] - a['end'] <= MAX_MERGE_GAP_S and a['night'] == b['night']:
                p.setdefault('removed_splits', []).append(a['end'])  # false cuts, kept for tuning the detector
        segs[:] = [{'start': min(s['start'] for s in segs), 'end': max(s['end'] for s in segs),
                    'night': segs[0]['night']}]
        save(plan)
        return jsonify(ok=True)

    @app.route('/local/<video_id>', methods=['POST'])
    def local_video(video_id):
        """Fetch a copy of a video YouTube's embedded player will not play (see LOCAL_VIDEOS): {ready} once it is
        there, {error} when it cannot be fetched, else {} while it downloads."""
        if not re.fullmatch(r'[\w-]{11}', video_id):
            return jsonify(error='no such video'), 404
        if os.path.exists(os.path.join(local_dir, f'{video_id}{LOCAL_KEPT}')):  # a worker's analysis copy
            os.replace(os.path.join(local_dir, f'{video_id}{LOCAL_KEPT}'), os.path.join(local_dir, f'{video_id}.mp4'))
        if os.path.exists(os.path.join(local_dir, f'{video_id}.mp4')):
            return jsonify(ready=True)
        job = fetching.get(video_id)
        if isinstance(job, str):  # failed: said once, then tried again when asked again
            del fetching[video_id]
            return jsonify(error=job or 'the download left no file')
        if job is None:
            def run():
                fetching[video_id] = fetch_local_video(video_id, local_dir)
            fetching[video_id] = threading.Thread(target=run, daemon=True)
            fetching[video_id].start()
        return jsonify(fetching=True)

    @app.route('/local/<video_id>.mp4')
    def local_file(video_id):
        return send_from_directory(local_dir, f'{video_id}.mp4')  # with ranges: the player seeks in it

    @app.route('/sheet/<video_id>.jpg')
    def sheet(video_id):
        return send_from_directory(plan_dir, f'{video_id}.jpg')

    @app.route('/sign/<video_id>.jpg')
    def town_sign(video_id):
        return send_from_directory(plan_dir, f'{video_id}_townsign.jpg')

    streams, frame_locks = {}, defaultdict(threading.Lock)

    @app.route('/signframe/<video_id>/<int:t>.jpg')
    def sign_frame(video_id, t):
        """The frame of a town sign that sets where a locality starts or ends (locality_signs), taken once from the
        reviewer's copy of the video, else YouTube's stream, and kept as VIDEO_signT.jpg."""
        if not re.fullmatch(r'[\w-]{11}', video_id):
            return 'no such video', 404
        name = f'{video_id}_sign{t}.jpg'
        with frame_locks[video_id]:
            if not os.path.exists(path := os.path.join(plan_dir, name)):
                local = os.path.join(local_dir, f'{video_id}.mp4')
                try:
                    if os.path.exists(local):
                        src, headers = local, []
                    else:
                        if time.time() - streams.get(video_id, (0,))[0] > 3600:  # its URL lasts some hours
                            streams[video_id] = (time.time(), *_stream(video_id))
                        src, headers = streams[video_id][1], ['-headers', streams[video_id][2]]
                    _stream_ffmpeg(['ffmpeg', '-v', 'error', '-y', *headers, '-ss', f'{t + 0.3:.1f}', '-i', src,
                                    '-frames:v', '1', '-vf', 'scale=960:-2', '-q:v', '3', path + '.tmp.jpg'])
                    if os.path.exists(path + '.tmp.jpg'):
                        os.replace(path + '.tmp.jpg', path)
                except (RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as e:
                    return f'no frame: {e}', 404
            if not os.path.exists(path):
                return 'no frame', 404
        return send_from_directory(plan_dir, name)

    @app.route('/decide', methods=['POST'])
    def decide():
        d = request.get_json()
        plan = load()
        p, segs = lookup(plan, d)
        if p is None:
            return jsonify(error=stale), 409
        seg = segs[d['seg']]
        if seg.get('applied'):
            return jsonify(error='this segment is already in the mapping'), 409
        if d['decision'] != 'reject' and (error := overlap(p, seg, seg['start'], seg['end'])):
            return jsonify(error=f'{error}: shorten one of them first'), 400
        seg['decision'] = d['decision']
        save(plan)
        return jsonify(ok=True)

    @app.route('/reject_segments', methods=['POST'])
    def reject_segments():
        """Reject several segments (Reject video) with one load and save of the plan, not one per segment."""
        plan = load()
        found = [(*lookup(plan, d), d) for d in request.get_json()['segments']]
        if any(p is None for p, _, _ in found):
            return jsonify(error=stale), 409
        for p, segs, d in found:
            if not segs[d['seg']].get('applied'):
                segs[d['seg']]['decision'] = 'reject'
        save(plan)
        return jsonify(ok=True)

    applying = threading.Lock()  # one Apply at a time on this page (two tabs): a segment is added once

    def mark_applied(video, locality, seg):
        """The segment applied in the plan as it is now, under the plan lock (decisions made meanwhile stay); False
        when it was changed or applied meanwhile."""
        with plan_lock(plan_path):
            plan = load()
            for p in plan:
                for e in (p.get('entries', []) if p['video'] == video else []):
                    for s in (e['segments'] if e.get('locality') == locality else []):
                        if (s['start'], s['end']) == (seg['start'], seg['end']) and not s.get('applied'):
                            s['applied'] = True
                            save(plan)
                            return True
        return False

    @app.route('/apply', methods=['POST'])
    def apply():
        if not applying.acquire(blocking=False):
            return jsonify(log=['an Apply is already running on this page: wait for it'],
                           error='an Apply is already running on this page: wait for it'), 409
        log = []
        try:
            _apply(load(), log)
        except Exception as ex:  # an answer either way, or the page waits for ever
            log.append(f'stopped: {ex}')
            return jsonify(log=log, error='\n'.join(log)), 500
        finally:
            applying.release()
        # a group added and never used would keep its video on the page with nothing to decide (5f3r-Q3Wtrc);
        # and the rejections are done: off the page from now on, as the applied ones
        with plan_lock(plan_path):
            plan = load()
            for p in plan:
                if 'entries' in p:
                    p['entries'] = [e for e in p['entries'] if e['segments']]
                    for e in p['entries']:
                        for seg in e['segments']:
                            if seg.get('decision') == 'reject':
                                seg['done'] = True
            save(plan)
        return jsonify(log=log or ['nothing to add'])

    def near_others(p, e):
        """(lat, lon) of the place of a new locality's name OpenStreetMap finds nearest the video's other
        localities, within 60 km, else None: "Zwoleń - Radom" (g_Pu48rf_pA) went through the Gózd between them,
        not the one 45 km north that the lookup by name took (user, 2026-10-18)."""
        df = add_video.load_csv(add_video.FILE_PATH)
        if add_video.get_existing_locality_row(df, *e['locality'])[1] is not None:
            return None
        rows = [r for x in p['entries'] if x is not e and x.get('locality')
                and (r := add_video.get_existing_locality_row(df, *x['locality'])[1]) is not None]
        code = common.get_iso2_country_code(common.correct_country(e['locality'][2]))
        at = rows and (float(rows[0]['lat']), float(rows[0]['lon']))
        hit = at and code and _osm_place(e['locality'][0], (code,), at, 60)
        return (hit[4], hit[5]) if hit else None

    def _apply(plan, log):
        for p in plan:
            for e in p.get('entries', []):
                if not e.get('locality'):
                    if any(s.get('decision') == 'approve' and not s.get('applied') for s in e['segments']):
                        log.append(f"{p['video']}: locality not set, approved segments not added")
                    continue
                done = 0
                for s in e['segments']:
                    if s.get('decision') != 'approve' or s.get('applied'):
                        continue
                    try:
                        # where the route put this locality: a new locality is located there, not at a namesake
                        near = next(((lat, lon) for lat, lon, name in (p.get('route') or {}).get('stops', [])
                                     if name == e['locality'][0]), None)
                        failed = LOOKUP_FAILURES[0]
                        near = near or (None if e.get('at') else near_others(p, e))
                        if near is None and LOOKUP_FAILURES[0] > failed:
                            # placed without it, a new locality may land on a namesake far away (near_others)
                            raise RuntimeError('OpenStreetMap did not answer (too many requests or no connection); '
                                               'press Apply again in a few minutes, or put the locality on the map')
                        apply_segments(p['video'], *e['locality'], [s], p['vehicle_type'],
                                       p['upload_date'], p['channel_id'], near, e.get('at'))
                    except Exception as ex:
                        log.append(f"{p['video']} {s['start']}-{s['end']}: not added: {ex}")
                        continue
                    # recorded after every segment, so a failure part way never re-applies one
                    if not mark_applied(p['video'], e['locality'], s):
                        log.append(f"{p['video']} {s['start']}-{s['end']}: added, but changed on the page meanwhile: "
                                   'check it in the mapping')
                    done += 1
                if done:
                    # city, state and country (user, 2026-10-17), and the vehicle (user, 2026-10-18)
                    log.append(f"{p['video']}: {done} segment(s) added to {', '.join(x for x in e['locality'] if x)} "
                               f"({VEHICLE_TYPES.get(p['vehicle_type'], p['vehicle_type'])})")

    port = port or 5000 + random.randint(0, 999)
    Timer(1.25, lambda: webbrowser.open(f'http://127.0.0.1:{port}')).start()
    app.run(host=os.environ.get('REVIEW_HOST', '127.0.0.1'), port=port, debug=False)  # see review_hub.py


# how long each step of an analysis takes, one log line per video (user, 2026-11-27: "make the processing faster";
# 4 weeks of worker logs gave no step times): each step's own seconds, a step's time inside another timed step
# counted for the inner one only; yt-dlp and CLIP calls apart from the steps calling them
TIMED_STEPS = ('fetch_metadata', 'download_low_res', 'signals', 'skip_events', 'skip_norm', 'fade_events',
               'dusk_colours', 'ghost_and_urban', 'garage_edges', 'lit_garages', 'car_park_stretches', 'parked_edges',
               'parking_lots', 'kerb_stops', 'cross_traffic', 'walk_cadence', 'repeated_frames', 'clip_intro',
               'clip_outro', 'town_scene_track', 'night_scene_track', 'night_clip_track', 'light_spots_track',
               'aerial_track', 'driver_clip_track', 'step_bob_track', 'opening_texts', 'rear_camera', 'caption_end',
               'montage_label', 'map_frame', 'read_signs', 'head_signs', 'gps_track', 'refine_clock_cuts',
               'side_forward_track', 'off_road_track', 'contact_sheet', 'hd_file', '_hd_fetch', '_yt_dlp', '_clip_run',
               '_frame_text')
STEP_TIMES = {'stack': threading.local(), 'own': Counter(), 'lock': threading.Lock()}


def _timed(name, fn):
    """fn, its own seconds added to STEP_TIMES['own'][name]; a yt-dlp, CLIP or tesseract call's under its step's
    name too ("yt_dlp/head_signs")."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        local, t0 = STEP_TIMES['stack'], time.time()  # each thread its own (the YOLO pass runs beside the rest)
        stack = local.__dict__.setdefault('steps', [])
        key = name if not name.startswith('_') or not stack else f'{name.strip("_")}/{stack[-1][0]}'
        stack.append([name.strip('_'), 0.0])
        try:
            return fn(*args, **kwargs)
        finally:
            spent = time.time() - t0
            inner = stack.pop()[1]
            with STEP_TIMES['lock']:
                STEP_TIMES['own'][key] += spent - inner
            if stack:
                stack[-1][1] += spent
    return run


def step_times_line(total):
    """The log line of an analysis' step times (STEP_TIMES), the longest first, steps under 5 s left out (side by side
    steps, the YOLO pass and the 720p fetch, add up to more than the total)."""
    own = STEP_TIMES['own']
    parts = [f'{k.strip("_")} {v:.0f}' for k, v in own.most_common() if v >= 5]
    return f"  step times (s, of {total:.0f}): {', '.join(parts)}"


for _name in TIMED_STEPS:
    globals()[_name] = _timed(_name, globals()[_name])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--channel', metavar='URL', help='propose segments for every new video of a channel')
    ap.add_argument('--country', help='country of the channel as written in the mapping, for locality guesses')
    ap.add_argument('--out', help='output folder (default: _output/proposals/<channel>)')
    ap.add_argument('--pause', type=float, default=15, help='seconds between downloads')
    ap.add_argument('--limit', type=int, help='stop after this many new proposals (one batch to review)')
    ap.add_argument('--new-only', action='store_true',
                    help='only uploads newer than the channel\'s newest video in the mapping')
    ap.add_argument('--no-download', action='store_true',
                    help='propose whole videos from YouTube Data API metadata, without downloading or analysing')
    ap.add_argument('--deferred', nargs='?', const='multi_city',
                    help='propose the drives through several localities that --single-city held back, or with "us" '
                         'the videos in the US of a channel elsewhere')
    ap.add_argument('--single-city', action='store_true',
                    help='leave out drives from one town to another ("from A to B"): only drives within one city')
    ap.add_argument('--review', metavar='PLAN_JSON', help='open the review page for a plan file')
    ap.add_argument('--split-routes', metavar='PLAN_JSON',
                    help='split untouched drives "from A to B" in a plan into the localities along their route')
    args = ap.parse_args()
    if args.review:
        review(args.review)
    elif args.split_routes:
        print(f'{split_routes(args.split_routes)} drives split along their route in {args.split_routes}')
    elif args.channel:
        name = channel_folder(args.channel)
        out = process_channel(args.channel, args.country, args.out or os.path.join('_output/proposals', name),
                              args.pause, args.limit, download=not args.no_download, single_city=args.single_city,
                              new_only=args.new_only, deferred=args.deferred)
        if out:
            with open(out) as f:
                if any('entries' in p for p in json.load(f)):
                    print(f'Review with: python propose_segments.py --review {out}')
    else:
        ap.print_help()
