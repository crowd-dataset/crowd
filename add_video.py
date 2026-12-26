"""Adding new data to the mapping file."""
# by Pavlo Bazilinskyy <pavlo.bazilinskyy@gmail.com>
from flask import Flask, request, render_template
import pandas as pd
import os
import common
from pytubefix import YouTube
try:
    import yt_dlp
except ImportError:
    yt_dlp = None
import webbrowser
from threading import Timer
import random
import requests
from requests.exceptions import RequestException
import ast
import contextlib
import fcntl
import gzip
import html
import io
import json
import threading
import time
import re
import unicodedata
from geopy.geocoders import Nominatim
from geopy.exc import GeocoderTimedOut, GeocoderUnavailable, GeocoderServiceError
from geopy.distance import geodesic
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor

app = Flask(__name__)

# the mapping file: CROWD_MAPPING when set (the form served on mini writes mapping-pavlo.csv, whose new videos the
# hub's "Merge mapping-name & push" adds to mapping.csv; user, 2026-11-28), else the config's
FILE_PATH = os.environ.get('CROWD_MAPPING') or common.get_configs("mapping")
COUNTRY_CACHE_FILE = os.path.join(os.path.join(common.root_dir, 'cache_countries.json'))

# average height data from kaggle
height_data = pd.read_csv(common.data_path('height_data.csv'))
# average age data from https://simplemaps.com/data/countries
age_data = pd.read_csv(common.data_path('countries.csv'))


def _load_cache() -> dict:
    if os.path.exists(COUNTRY_CACHE_FILE):
        try:
            with open(COUNTRY_CACHE_FILE, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            return {}
    return {}


def _save_cache(cache: dict) -> None:
    try:
        with open(COUNTRY_CACHE_FILE, 'w') as f:
            json.dump(cache, f, indent=2)
    except OSError as e:
        print(f"Error saving country cache: {e}")


def format_locality_label(locality, state, country, iso3):
    if isinstance(state, str) and state.strip():
        return f"{locality}, {state}, {country} ({iso3})"
    return f"{locality}, {country} ({iso3})"


@lru_cache(maxsize=1)
def _build_locality_index(_mtime_ns):
    """(normalized_name, entry) pairs covering every locality and alt name.

    Keyed on the mapping file's mtime so it is rebuilt only after a save
    rather than on every keystroke.
    """
    df = load_csv(FILE_PATH)

    index = []
    seen = set()

    cols = [c for c in ("locality", "state", "country", "iso3", "locality_aka") if c in df.columns]
    for row in df[cols].to_dict("records"):  # iterrows took most of the 1.2 s (10.8k rows)
        locality = row.get("locality")
        state = row.get("state")
        country = row.get("country")
        iso3 = row.get("iso3")

        if not all(isinstance(x, str) for x in [locality, country]):
            continue

        state_norm = state.strip().lower() if isinstance(state, str) else ""

        names = [locality.strip()]  # pyright: ignore[reportOptionalMemberAccess]
        aka = row.get("locality_aka")
        if isinstance(aka, str) and aka.startswith("[") and aka.endswith("]"):
            names += [item.strip() for item in aka[1:-1].split(",") if item.strip()]

        for name in names:
            name_norm = name.lower()
            key = (name_norm, state_norm, country, iso3)
            if key in seen:
                continue
            seen.add(key)

            index.append((name_norm, {
                "locality": name,
                "state": state if isinstance(state, str) else "",
                "country": country,
                "iso3": iso3,
                "label": format_locality_label(name, state, country, iso3)
            }))

    return index


def _mtime_ns(path):
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return 0


def get_locality_index():
    return _build_locality_index(_mtime_ns(FILE_PATH))


@lru_cache(maxsize=1)
def _locality_list(_mtime_ns):
    """The whole index for the page ([name, state, country, iso3] each), as JSON and gzipped."""
    rows = [[e["locality"], e["state"], e["country"], e["iso3"]] for _, e in _build_locality_index(_mtime_ns)]
    raw = json.dumps(rows, separators=(",", ":"), ensure_ascii=False).encode()
    return raw, gzip.compress(raw)


_warmed = [None]  # the mapping version whose list is being built or ready


@app.context_processor
def _locality_version():
    """locality_v for the page's address of the list: a save gives a new one. A new version's list is built in the
    background right away, so it is ready when the page asks for it."""
    v = _mtime_ns(FILE_PATH)
    if _warmed[0] != v:
        _warmed[0] = v
        threading.Thread(target=_locality_list, args=(v,), daemon=True).start()
    return dict(locality_v=v)


@app.route("/autocomplete/all")
def autocomplete_all():
    """Every locality and alt name at once: the page filters them as one types, with no request per key (user,
    2026-11-28: suggestions came slowly through the tunnel, each key a request; 2 letters gave 700 of them, 80 KB).
    The browser keeps it for a day under ?v=the mapping's version."""
    v = _mtime_ns(FILE_PATH)
    raw, gz = _locality_list(v)
    zipped = "gzip" in request.headers.get("Accept-Encoding", "")
    resp = app.response_class(gz if zipped else raw, mimetype="application/json")
    if zipped:
        resp.headers["Content-Encoding"] = "gzip"
    resp.headers["Vary"] = "Accept-Encoding"
    resp.headers["Cache-Control"] = "private, max-age=86400" if request.args.get("v") == str(v) else "no-cache"
    return resp


@app.route("/autocomplete/localities")
def autocomplete_localities():
    q = request.args.get("q", "").strip().lower()
    if len(q) < 2:
        return []

    matches = [pair for pair in get_locality_index() if q in pair[0]]
    matches.sort(key=lambda pair: (not pair[0].startswith(q), pair[0]))

    return [entry for _, entry in matches]


def extract_locality_autocomplete(file_path):
    """
    Extract unique locality names from `locality` and `locality_aka` columns
    for autocomplete.
    """
    if not os.path.exists(file_path):
        return []

    df = pd.read_csv(file_path)

    cities = set()

    for _, row in df.iterrows():
        locality = row.get("locality")
        if isinstance(locality, str) and locality.strip():
            cities.add(locality.strip())

        aka = row.get("locality_aka")
        if isinstance(aka, str) and aka.strip():
            try:
                parsed = ast.literal_eval(aka)
                if isinstance(parsed, list):
                    for name in parsed:
                        if isinstance(name, str) and name.strip():
                            cities.add(name.strip())
            except Exception:
                pass

    return sorted(cities)


@lru_cache(maxsize=4)
def _read_csv_cached(file_path, _mtime_ns):
    df = pd.read_csv(file_path)
    for col in ('population_locality', 'population_country'):
        if col in df.columns:
            df[col] = df[col].astype('Int64')
    return df


def load_csv(file_path):
    if os.path.exists(file_path):
        # callers edit the frame in place, so the cached one must never be handed out
        return _read_csv_cached(file_path, _mtime_ns(file_path)).copy()
    else:
        return pd.DataFrame(columns=[
            'locality', 'locality_aka', 'state', 'country', 'iso3', 'videos',
            'time_of_day', 'vehicle_type', 'start_time', 'end_time', 'gmp',
            'population_locality', 'population_country', 'traffic_mortality',
            'continent', 'literacy_rate', 'avg_height', 'med_age',
            'upload_date', 'channel', 'gini', 'traffic_index'
        ])


def save_csv(df, file_path):
    for col in ('population_locality', 'population_country'):
        if col in df.columns:
            df[col] = df[col].astype('Int64')
    # written beside it and swapped in: a process stopped while writing (a server restart during Apply) leaves the
    # old mapping whole instead of a file cut off part way
    tmp = f'{file_path}.{os.getpid()}.tmp'
    df.to_csv(tmp, index=False)
    os.replace(tmp, file_path)


def _compact_python_literal(value):
    """Serialise Python values compactly while preserving None as None."""
    if value is None:
        return 'None'
    if isinstance(value, bool):
        return 'True' if value else 'False'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return '[' + ','.join(_compact_python_literal(item) for item in value) + ']'
    if isinstance(value, tuple):
        inner = ','.join(_compact_python_literal(item) for item in value)
        if len(value) == 1:
            inner += ','
        return '(' + inner + ')'
    if isinstance(value, dict):
        return '{' + ','.join(
            f"{_compact_python_literal(k)}:{_compact_python_literal(v)}"
            for k, v in value.items()
        ) + '}'
    return json.dumps(str(value), ensure_ascii=False)


def compact_nested_list(value):
    """Serialise nested lists without spaces while preserving None as None."""
    return _compact_python_literal(value)


def _compact_flat_token(value):
    """Serialise flat list items without quoting strings."""
    if value is None:
        return 'None'
    if isinstance(value, bool):
        return 'True' if value else 'False'
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)

    text = str(value).strip()
    return text if text else 'None'


def compact_flat_list(value):
    """Serialise flat lists without spaces and without quoting strings."""
    if value is None:
        return 'None'
    if isinstance(value, list):
        return '[' + ','.join(_compact_flat_token(item) for item in value) + ']'
    return _compact_flat_token(value)


def locality_matches(row, locality_input):
    locality_input = locality_input.strip().lower()
    main = str(row['locality']).strip().lower()

    aka_raw = str(row.get('locality_aka', '')).strip()
    aka_list = []
    if aka_raw.startswith("[") and aka_raw.endswith("]"):
        aka_list = [item.strip().lower() for item in aka_raw[1:-1].split(',') if item.strip()]

    return locality_input == main or locality_input in aka_list


def _is_missing(x):
    try:
        return x is None or (
            isinstance(x, float) and pd.isna(x)
        ) or (
            isinstance(x, str) and x.strip() in ["", "None", "nan", "null"]
        )
    except Exception:
        return x is None


def _safe_literal_eval(val, default):
    """Safely parse stringified Python literals used in the mapping file."""
    if _is_missing(val):
        return default
    if isinstance(val, (list, dict, tuple)):
        return val
    s = str(val).strip()
    if not s:
        return default
    try:
        return ast.literal_eval(s)
    except Exception:
        return default


def _parse_flat_list_cell(value):
    """Parse flat list cells that may be JSON, Python literals, or comma separated strings."""
    if _is_missing(value):
        return []

    if isinstance(value, list):
        return value

    s = str(value).strip()
    if not s:
        return []

    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return parsed
    except Exception:
        pass

    if s.startswith('[') and s.endswith(']'):
        s = s[1:-1]

    if not s.strip():
        return []

    return [item.strip().strip('"').strip("'") for item in s.split(',')]


def _normalize_optional_text(value):
    """Return stripped text or None for missing values."""
    if _is_missing(value):
        return None

    text = str(value).strip()
    return text or None


def _extract_video_id(video_url):
    """Pull the video id straight out of the URL — no network call.

    Mirrors pytubefix.extract.video_id but avoids constructing a
    YouTube object (which can trigger a request) just to read this.
    """
    match = re.search(
        r'(?:v=|/shorts/|/embed/|youtu\.be/)([a-zA-Z0-9_-]{11})',
        video_url or ''
    )
    return match.group(1) if match else None


def _fetch_channel_id_from_ytdlp(video_url):
    """Fallback: use yt-dlp to extract the channel id.

    yt-dlp is far more actively maintained against YouTube's changes
    than pytubefix, so it's tried before falling back to raw HTML
    scraping.
    """
    if yt_dlp is None:
        return None

    try:
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "extract_flat": False,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
        return _normalize_optional_text(info.get("channel_id")) if info else None
    except Exception:
        return None


def _fetch_channel_id_from_html(video_url, timeout=10):
    """Fallback: fetch the raw video page HTML and regex out channelId.

    pytubefix's channel_id can come back empty depending on which
    internal client (ANDROID_VR/WEB/etc.) served the response, so as a
    last resort we scrape the plain video page HTML directly, where
    YouTube embeds the value as e.g. "channelId":"UCxxxxxxxx".
    """
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(video_url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        match = re.search(r'"channelId":"(UC[a-zA-Z0-9_-]{10,})"', resp.text)
        if match:
            return match.group(1)
    except Exception:
        pass

    return None


YOUTUBE_TZ = ZoneInfo('America/Los_Angeles')  # the day YouTube shows under a video is in Pacific time


def youtube_day(when):
    """The day YouTube shows for an upload moment (epoch seconds, or an ISO time such as the Data API's
    publishedAt in UTC), as a datetime at midnight: an evening upload in California is the next day in UTC."""
    if isinstance(when, (int, float)):
        moment = datetime.fromtimestamp(when, timezone.utc)
    else:
        moment = datetime.fromisoformat(when.replace('Z', '+00:00'))
    return datetime.combine(moment.astimezone(YOUTUBE_TZ).date(), datetime.min.time())


def _fetch_upload_date(yt, video_url, timeout=10):
    """Upload date (datetime) of a video, or None. pytubefix's publish_date comes back empty or raises when
    YouTube throttles a busy day of fetching, so fall back to the date in the raw page HTML, then yt-dlp,
    then the YouTube Data API, which YouTube's bot check does not block."""
    try:
        if yt.publish_date:
            return yt.publish_date
    except Exception:
        pass
    try:
        resp = requests.get(video_url, params={'hl': 'en'}, timeout=timeout, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/124.0.0.0 Safari/537.36",
            "Accept-Language": "en-US,en"})
        match = re.search(r'"(?:publishDate|uploadDate)":"(\d{4}-\d{2}-\d{2})', resp.text)
        if match:  # the page's own (Pacific) day
            return datetime.strptime(match.group(1), '%Y-%m-%d')
        # a throttled page has only the shown text, e.g. "Jun 17, 2021" or "Streamed live on Jun 17, 2021"
        match = re.search(r'"(?:publishDate|dateText)":\{"simpleText":"[^"]*?([A-Z][a-z]{2} \d{1,2}, \d{4})"',
                          resp.text)
        if match:
            return datetime.strptime(match.group(1), '%b %d, %Y')
    except Exception:
        pass
    if yt_dlp is not None:
        try:
            with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True}) as ydl:
                info = ydl.extract_info(video_url, download=False)
            if info and info.get("timestamp"):
                return youtube_day(info["timestamp"])
            if info and info.get("upload_date"):
                return datetime.strptime(info["upload_date"], '%Y%m%d')
        except Exception:
            pass
    try:
        resp = requests.get('https://www.googleapis.com/youtube/v3/videos', timeout=timeout, params={
            'part': 'snippet', 'id': _extract_video_id(video_url), 'key': common.get_secrets('youtube_api_key')})
        items = resp.json().get('items', [])
        if items:
            return youtube_day(items[0]['snippet']['publishedAt'])
    except Exception:
        pass
    return None


def _parse_videos_cell(videos_cell):
    """Return list of video ids from the mapping CSV videos cell."""
    if _is_missing(videos_cell):
        return []

    s = str(videos_cell).strip()
    if s.startswith('[') and s.endswith(']'):
        # ids are stored unquoted, which literal_eval cannot parse, so only try it on quoted cells
        parsed = _safe_literal_eval(s, None) if ('"' in s or "'" in s) else None
        if isinstance(parsed, list):
            out = []
            for x in parsed:
                if _is_missing(x):
                    continue
                out.append(str(x).strip().strip('"').strip("'"))
            return [x for x in out if x]
        s = s[1:-1]

    parts = [p.strip().strip('"').strip("'") for p in s.split(',')]
    return [p for p in parts if p]


@lru_cache(maxsize=1)
def _build_video_rows(mtime_ns):
    """video_id -> indices of the saved rows containing it, rebuilt only after the mapping file changes."""
    rows = {}
    for idx, cell in _read_csv_cached(FILE_PATH, mtime_ns)['videos'].items():
        for vid in dict.fromkeys(_parse_videos_cell(cell)):
            rows.setdefault(vid, []).append(idx)
    return rows


def _rows_with_video(video_id):
    """(index, row) for each saved row containing video_id; rows come from the cached frame, read only."""
    mtime_ns = _mtime_ns(FILE_PATH)
    df = _read_csv_cached(FILE_PATH, mtime_ns)
    return [(idx, df.loc[idx]) for idx in _build_video_rows(mtime_ns).get(video_id, [])]


def _segments_for_video_in_row(row, video_id):
    """Return list of (start, end) segments for video_id within a single mapping row."""
    vids = _parse_videos_cell(row.get('videos', ''))
    if video_id not in vids:
        return []
    pos = vids.index(video_id)

    starts_all = _safe_literal_eval(row.get('start_time', ''), [])
    ends_all = _safe_literal_eval(row.get('end_time', ''), [])

    try:
        starts = starts_all[pos] if pos < len(starts_all) else []
        ends = ends_all[pos] if pos < len(ends_all) else []
    except Exception:
        starts, ends = [], []

    segs = []
    for st, et in zip(starts, ends):
        try:
            segs.append((int(st), int(et)))
        except Exception:
            continue
    return segs


def _segments_overlap_allow_touch(a_start, a_end, b_start, b_end):
    """Return True if two segments overlap."""
    a_start = int(a_start)
    a_end = int(a_end)
    b_start = int(b_start)
    b_end = int(b_end)
    return a_start < b_end and b_start < a_end


def _find_overlapping_segment(existing_segs, new_start, new_end):
    """Return the first (start, end) segment that overlaps the proposed segment, else None."""
    for st, et in existing_segs:
        try:
            if _segments_overlap_allow_touch(st, et, new_start, new_end):
                return (int(st), int(et))
        except Exception:
            continue
    return None


def find_overlap_across_mapping(video_hits, new_start, new_end, exclude_idxs=None):
    """Return info about the first overlapping segment found for this video anywhere in the mapping file."""
    if exclude_idxs:
        try:
            exclude = set(exclude_idxs)
        except Exception:
            exclude = set()
    else:
        exclude = set()

    for h in (video_hits or []):
        if not isinstance(h, dict):
            continue
        idx = h.get('idx')
        if idx in exclude:
            continue
        label = format_locality_label(
            str(h.get('locality', '')).strip(),
            h.get('state', ''),
            str(h.get('country', '')).strip(),
            str(h.get('iso3', '')).strip(),
        )
        for st, et in (h.get('segments', []) or []):
            try:
                if _segments_overlap_allow_touch(st, et, new_start, new_end):
                    return {'label': label, 'start': int(st), 'end': int(et), 'idx': idx}
            except Exception:
                continue
    return None


def find_video_occurrences(video_id):
    """Every row of the saved mapping file that contains video_id. Returns list of dicts."""
    if not video_id:
        return []
    return [{
        'idx': idx,
        'locality': row.get('locality', ''),
        'state': row.get('state', ''),
        'country': row.get('country', ''),
        'iso3': row.get('iso3', ''),
        'segments': _segments_for_video_in_row(row, video_id),
    } for idx, row in _rows_with_video(video_id)]


def _format_segments(segs):
    if not segs:
        return "no segments saved"
    return ", ".join([f"{st} to {et}" for st, et in segs])


def build_video_occurrence_note(video_id, max_rows=8, exclude_idxs=None):
    """Build a user facing note listing where the video already exists and its segments."""
    hits = find_video_occurrences(video_id)
    if exclude_idxs:
        try:
            exclude = set(exclude_idxs)
        except Exception:
            exclude = set()
        hits = [h for h in hits if h.get('idx') not in exclude]
    if not hits:
        return ""

    parts = []
    for h in hits[:max_rows]:
        label = format_locality_label(
            str(h.get('locality', '')).strip(),
            h.get('state', ''),
            str(h.get('country', '')).strip(),
            str(h.get('iso3', '')).strip()
        )
        parts.append(f"{label}: {_format_segments(h.get('segments', []))}")

    extra = ""
    if len(hits) > max_rows:
        extra = f" (plus {len(hits) - max_rows} more)"

    return (
        "Video already exists elsewhere in the mapping file. Existing segments: "
        "<span style='color: red;'>" + "; ".join(parts) + extra + "</span>"
    )


# the mapping the hub keeps (the config's): when the form writes another file (mapping-pavlo.csv on mini), a video
# already in that mapping is refused: the hub's Merge adds only videos it lacks, so new segments of it would be lost
# (user, 2026-11-28)
MAIN_MAPPING = common.get_configs("mapping")


def in_main_mapping(video_id):
    """Where video_id already is in MAIN_MAPPING (HTML), or '' when it is not or the form writes that file."""
    if not video_id or not os.path.exists(MAIN_MAPPING) or os.path.abspath(FILE_PATH) == os.path.abspath(MAIN_MAPPING):
        return ''
    df = _read_csv_cached(MAIN_MAPPING, _mtime_ns(MAIN_MAPPING))
    rows = df[df['videos'].astype(str).str.contains(video_id, regex=False)]
    hits = [f"{html.escape(row_label(r))}: {_format_segments(_segments_for_video_in_row(r, video_id))}"
            for _, r in rows.iterrows() if video_id in _parse_videos_cell(r.get('videos'))]
    if not hits:
        return ''
    return (f"<span style='color: red;'>This video is already in {html.escape(os.path.basename(MAIN_MAPPING))} "
            f"({'; '.join(hits)}). The Merge on the review hub adds only videos that file lacks, so segments added "
            f"here would be lost: change it there instead.</span>")


def _iso_seconds(duration):
    """PT1H2M3S -> 3723 (the Data API's contentDetails.duration), else None."""
    m = re.fullmatch(r'P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?', duration or '')
    if not m or not any(m.groups()):
        return None
    d, h, mi, sec = (int(x or 0) for x in m.groups())
    return ((d * 24 + h) * 60 + mi) * 60 + sec


def video_details_fallback(video_url, timeout=10):
    """{id, upload_date (datetime), channel, description, length} without pytubefix, for when YouTube refuses it:
    the YouTube Data API (no bot check), then yt-dlp as the pipeline runs it (its cookies, and another machine's when
    YouTube asks this one to sign in). None when neither can."""
    video_id = _extract_video_id(video_url)
    if not video_id:
        return None
    try:
        resp = requests.get('https://www.googleapis.com/youtube/v3/videos', timeout=timeout, params={
            'part': 'snippet,contentDetails', 'id': video_id, 'key': common.get_secrets('youtube_api_key')})
        items = resp.json().get('items', [])
        if items:
            sn, cd = items[0]['snippet'], items[0].get('contentDetails', {})
            return dict(id=video_id, upload_date=youtube_day(sn['publishedAt']), channel=sn.get('channelId'),
                        description=sn.get('description', ''), length=_iso_seconds(cd.get('duration')))
    except Exception:  # noqa: BLE001 (no key, quota, network: yt-dlp next)
        pass
    try:
        import propose_segments  # here only: it imports this module, and it is slow to load
        m = propose_segments.fetch_metadata(video_id)
        day = datetime.strptime(m['upload_date'], '%d%m%Y') if m.get('upload_date') else None
        return dict(id=video_id, upload_date=day, channel=m.get('channel_id'), description=m.get('description', ''),
                    length=int(m['duration']) if m.get('duration') else None)
    except Exception:  # noqa: BLE001
        return None


def row_label(row):
    return format_locality_label(
        str(row.get('locality', '')).strip(),
        row.get('state', ''),
        str(row.get('country', '')).strip(),
        str(row.get('iso3', '')).strip()
    )


def get_existing_locality_row(df, locality, state, country):
    """Return (index, row_dict) for the exact locality/state/country match, else (None, None)."""
    if not locality or not country:
        return None, None

    if state:
        matches = df[
            (df['locality'] == locality) &
            (df['state'] == state) &
            (df['country'] == country)
        ]
    else:
        matches = df[
            (df['locality'] == locality) &
            (df['country'] == country)
        ]

    if matches.empty:
        return None, None

    idx = matches.index[0]
    return idx, matches.iloc[0].to_dict()


def get_video_state_from_row(row, video_id):
    """Extract the existing segment and metadata state for a video within one locality row."""
    state = {
        'upload_date_video': '',
        'channel_video': None,
        'start_time_video': [],
        'end_time_video': [],
        'vehicle_type_video': None,
        'time_of_day_video': []
    }

    if not row or not video_id:
        return state

    videos_list = _parse_videos_cell(row.get('videos', ''))
    if video_id not in videos_list:
        return state

    pos = videos_list.index(video_id)

    upload_date_list = _parse_flat_list_cell(row.get('upload_date', ''))
    channel_list = [_normalize_optional_text(channel) for channel in _parse_flat_list_cell(row.get('channel', ''))]
    vehicle_type_list = _parse_flat_list_cell(row.get('vehicle_type', ''))
    start_time_list = _safe_literal_eval(row.get('start_time', ''), [])
    end_time_list = _safe_literal_eval(row.get('end_time', ''), [])
    time_of_day_list = _safe_literal_eval(row.get('time_of_day', ''), [])

    if pos < len(upload_date_list) and not _is_missing(upload_date_list[pos]):
        state['upload_date_video'] = str(upload_date_list[pos]).strip()
    if pos < len(channel_list):
        state['channel_video'] = _normalize_optional_text(channel_list[pos])
    if pos < len(start_time_list):
        state['start_time_video'] = start_time_list[pos]
    if pos < len(end_time_list):
        state['end_time_video'] = end_time_list[pos]
    if pos < len(vehicle_type_list) and not _is_missing(vehicle_type_list[pos]):
        try:
            state['vehicle_type_video'] = int(vehicle_type_list[pos])
        except Exception:
            state['vehicle_type_video'] = vehicle_type_list[pos]
    if pos < len(time_of_day_list):
        state['time_of_day_video'] = time_of_day_list[pos]

    return state


def get_global_max_end_time(video_id):
    """Return the highest end time for video_id across all rows in the saved mapping."""
    best = 0
    for _, row in _rows_with_video(video_id):
        state = get_video_state_from_row(row.to_dict(), video_id)
        for val in (state.get('end_time_video') or []):
            try:
                best = max(best, int(val))
            except (TypeError, ValueError):
                continue
    return best


def get_latest_segment_index(end_times):
    """Return index of the segment with the largest valid end time."""
    if not isinstance(end_times, list) or not end_times:
        return None

    best_idx = None
    best_end = None

    for i, value in enumerate(end_times):
        try:
            end_val = int(value)
        except (TypeError, ValueError):
            continue

        if best_end is None or end_val > best_end:
            best_end = end_val
            best_idx = i

    return best_idx


def get_latest_segment_values(start_times, end_times, time_of_day_values):
    """Return latest segment-derived values."""
    idx = get_latest_segment_index(end_times)
    if idx is None:
        return {
            "idx": None,
            "start": "",
            "end": "",
            "time_of_day_last": 0,
        }

    out = {
        "idx": idx,
        "start": "",
        "end": "",
        "time_of_day_last": 0,
    }

    try:
        out["start"] = str(start_times[idx])
    except Exception:
        out["start"] = ""

    try:
        out["end"] = str(end_times[idx])
    except Exception:
        out["end"] = ""

    try:
        out["time_of_day_last"] = int(time_of_day_values[idx])
    except Exception:
        out["time_of_day_last"] = 0

    return out


COUNTRY_COLUMNS = ('population_country', 'traffic_mortality', 'literacy_rate', 'avg_height', 'med_age', 'gini')


def mapping_country_values(iso3):
    """Country-level values of a country already in the mapping (set by tools/update_params.py), so a new
    locality matches its other localities; the web lookups below use other sources and years."""
    df = load_csv(FILE_PATH)
    same = df[df['iso3'] == iso3]
    if same.empty:
        return {}
    return {c: ('' if pd.isna(v) else v) for c, v in same.iloc[0][list(COUNTRY_COLUMNS)].items()}


# ... and ß is ss: Hoßkirch is also Hosskirch (user, 2026-10-26)
PLAIN_LETTERS = str.maketrans({'Đ': 'D', 'đ': 'd', 'Ø': 'O', 'ø': 'o', 'Ł': 'L', 'ł': 'l', 'ı': 'i',
                               '’': "'", '‘': "'", 'ʻ': "'", 'ß': 'ss', 'ẞ': 'SS'})


# countries that do not write their towns in Latin letters (ISO 3166-1 alpha-2): GeoNames' accents there are a
# transliteration (Karāchi, Thessaloníki), not how the town is spelled
TRANSLITERATED = set('AE AF AM BD BG BH BT BY CN CY DJ EG ER ET GE GR HK IL IN IQ IR JO KG KH KP KR KW KZ LA LB LK '
                     'LY MK MM MN MO MR MV NP OM PK PS QA RU SA SD SY TH TJ TW UA YE'.split())


def _plain_name(name):
    """A name in letters without accents (Đồng Lê: Dong Le; Hoßkirch: Hosskirch)."""
    return ''.join(c for c in unicodedata.normalize('NFKD', name.translate(PLAIN_LETTERS))
                   if not unicodedata.combining(c))


def accented_names(locality, iso2_code, data, lat, lon):
    """The spelling with accents of a town written in plain letters, from the GeoNames places found for it (data, see
    get_locality_data) within 15 km of lat, lon: [Čortanovci] for Cortanovci; [] without. Montreal had no Montréal
    (user, 2026-12-22). Only of the same name, and not in countries of another script (TRANSLITERATED)."""
    if not locality.isascii() or lat is None or lon is None or iso2_code in TRANSLITERATED:
        return []

    def same(name):
        return ' '.join(_plain_name(name).replace('-', ' ').casefold().split())

    names = []
    for place in (data or {}).get('geonames') or []:
        if place.get('countryCode') != iso2_code \
                or geodesic((float(place['lat']), float(place['lng'])), (float(lat), float(lon))).km > 15:
            continue
        for name in (place.get('toponymName'), place.get('name')):
            # (GeoNames has the Icelandic Ð for the Vietnamese Đ, and Romanian with cedillas for commas below)
            name = (name or '').translate(str.maketrans({'’': "'", '‘': "'"}))
            if iso2_code == 'VN':
                name = name.replace('Ð', 'Đ')
            elif iso2_code in ('RO', 'MD'):
                name = name.translate(str.maketrans('ŞşŢţ', 'ȘșȚț'))
            if not name.isascii() and same(name) == same(locality) and name not in names:
                names.append(name)
    return names[:1]


def latin_names(names):
    """names without what is in another alphabet, accents and umlauts kept: Samyang got its Korean spelling too
    (jRBjhOzxo-0; user, 2026-12-26: "just different names in latin"). Of a name in two alphabets the Latin part."""
    def latin(ch):  # (the okina of Hawaiian and the ordinals of Portuguese are letters too)
        return not ch.isalpha() or ch in '\u00aa\u00ba\u02bb\u02bc' or 'LATIN' in unicodedata.name(ch, '')

    kept = (' '.join(w for w in str(n).split() if all(map(latin, w))).strip(' /|-\u2013') for n in names)
    return list(dict.fromkeys(n for n in kept if any(ch.isalpha() for ch in n)))


def aka_without_name(cell, locality):
    """A locality_aka cell "[a,b]" without the locality's own name and repeats (user, 2026-12-26: "don't duplicate
    exactly the same value"), as it is without any."""
    names = cell.strip()[1:-1].split(',') if isinstance(cell, str) and re.fullmatch(r'\[.*\]', cell.strip()) else []
    kept = [n for n in dict.fromkeys(n.strip() for n in names) if n != str(locality).strip()]
    return cell if len(kept) == len(names) else f"[{','.join(kept)}]"


def plain_names(locality, aka):
    """A locality's other names aka, those in Latin letters, with its plain spellings added."""
    aka = [n for n in latin_names(aka) if n != locality]
    # letters that are no letter plus accent come apart by hand: Đồng Lê is Dong Le, Lee’s Summit Lee's Summit
    # (both were left without a plain name; user, 2026-10-17)
    plain = _plain_name(locality)
    if plain != locality and plain.isascii() and plain not in aka:  # not for other scripts or letters like ß
        aka.append(plain)
    # a name with hyphens also goes with spaces: La Grande-Motte is La Grande Motte (user, 2026-11-28)
    for name in [locality, *aka]:
        spaced = ' '.join(name.replace('-', ' ').split())
        if spaced != name and spaced != locality and spaced not in aka:
            aka.append(spaced)
    return aka


def new_locality_row(locality, state, country, locality_aka=None, near=None, at=None):
    """Row values for a locality not yet in the mapping, looked up from the web services. near=(lat, lon): where
    the locality is known to be (footage filmed there); a lookup by name landing farther away found a namesake
    (Butler Township, PA in Butler County for the one near Hazleton), so near is used instead. at=(lat, lon):
    where the reviewer put it on the map, used as is. A name with accents also gets its plain spelling as an
    alternative name (Guánica: Guanica), and one in plain letters its spelling with accents (accented_names)."""
    aka = plain_names(locality, [a.strip() for a in (locality_aka[1:-1].split(',') if isinstance(locality_aka, str)
                                                     else locality_aka or []) if a.strip()])
    country_corrected = common.correct_country(country)
    iso2_code = common.get_iso2_country_code(country_corrected)
    iso3_code = common.get_iso3_country_code(country_corrected)

    def locate():
        data = get_locality_data(locality, iso2_code, state)
        lat, lon = get_coordinates(locality, state, country_corrected, data)
        return data, lat, lon, get_traffic_index_lat_lon(lat, lon)

    # the web lookups are independent of each other, so run them together
    with ThreadPoolExecutor() as pool:
        country_future = pool.submit(get_country_data, iso3_code)
        locate_future = pool.submit(locate)
        mortality_future = pool.submit(get_country_traffic_mortality, iso3_code)
        literacy_future = pool.submit(get_country_literacy_rate, iso3_code)
        gmp_future = pool.submit(get_gmp, locality, state, iso3_code, aka)
    country_data = country_future.result()
    locality_data, lat, lon, traffic = locate_future.result()
    near = at or near
    namesake = bool(near and (lat is None or lon is None or geodesic((lat, lon), near).km > 15))
    if namesake or at:
        lat, lon = near
        traffic = get_traffic_index_lat_lon(lat, lon)
    # the spelling with accents, unless OpenStreetMap or the reviewer gave one
    if not any(a != locality and not a.isascii() and _plain_name(a).casefold() == locality.casefold() for a in aka):
        for name in accented_names(locality, iso2_code, locality_data, lat, lon):
            aka += [n for n in dict.fromkeys((name, ' '.join(name.replace('-', ' ').split()))) if n not in aka]

    if iso2_code == 'XK':
        country_population = 1578000
    else:
        country_population = get_country_population(country_data)
    row = {
        'locality': locality,
        'locality_aka': f"[{','.join(aka)}]",  # as the mapping writes it
        'country': country,
        'iso3': iso3_code,
        'lat': None if lat is None else round(float(lat), 7),  # as the mapping keeps them: 7 decimals
        'lon': None if lon is None else round(float(lon), 7),
        'state': state,
        'videos': [],
        'time_of_day': [],
        'gmp': gmp_future.result() or '',
        # GeoNames picks by name, so for a namesake its figure is the other place's: Wikidata, by location, first
        'population_locality': int((namesake and get_wikidata_population(locality, lat, lon))
                                   or get_locality_population(locality_data, locality, state)
                                   or (lat and lon and get_wikidata_population(locality, lat, lon))
                                   or (lat and lon and get_nearby_population(locality, lat, lon))
                                   or (lat and lon and get_worldpop_population(lat, lon)) or 0),
        'population_country': country_population,
        'traffic_mortality': mortality_future.result(),
        'start_time': [],
        'end_time': [],
        'continent': get_country_continent(country_data) or known_continent(country),
        'literacy_rate': literacy_future.result(),
        'avg_height': get_country_average_height(iso3_code),
        'med_age': get_country_median_age(iso2_code),
        'upload_date': [],
        'channel': [],
        'vehicle_type': [],
        'gini': get_country_gini(country_data),
        # empty when TomTom has no reading here, so it is not mistaken for free-flowing traffic (0)
        'traffic_index': '' if traffic is None else traffic
    }
    row.update(mapping_country_values(iso3_code))
    return row


# when each video was first saved by the form running on its own (__main__, mini's mapping-pavlo.csv): the hub's
# "videos added" table counts it on that day, not the day the Merge brings it into mapping.csv
# (dashboards/added_videos.py; user, 2026-11-28), as reviewed videos count on the day of their Apply
FORM_ADDED = os.path.join(common.root_dir, '_output', 'proposals', 'form_added.json')


def note_added(video_id, by=None):
    """Note when a video was first saved here and, when saved by another reviewer than Pavlo (by: the reviewer the
    hub's switch set in this browser; user, 2026-12-25), that it is theirs."""
    if not LOCK_SAVES or not video_id:  # only the form on its own; its save holds the file's lock
        return
    try:
        with open(FORM_ADDED) as f:
            added = json.load(f)
    except (OSError, ValueError):
        added = {}
    if video_id not in added:
        from utils.analytics import contributors  # (here: the workers have no utils/)
        if by in contributors.REVIEWERS:
            try:
                with open(os.path.join(common.root_dir, 'mapping.csv'), encoding='utf-8') as f:
                    known = video_id in contributors.video_ids(f.read())
            except OSError:
                known = False
            if not known:
                contributors.note_reviewer(video_id, by)
        added[video_id] = time.time()
        os.makedirs(os.path.dirname(FORM_ADDED), exist_ok=True)
        with open(FORM_ADDED + '.tmp', 'w') as f:
            json.dump(added, f)
        os.replace(FORM_ADDED + '.tmp', FORM_ADDED)


# a save takes the file's lock only when this form runs on its own (__main__): the review pages' Apply and the hub
# post to it (propose_segments.apply_segments) while holding that lock already, and waited on themselves for ever
# (albertvideomaker's Apply, 2026-11-28)
LOCK_SAVES = False


@contextlib.contextmanager
def mapping_lock(path=FILE_PATH):
    """The lock propose_segments.plan_lock takes on a mapping file (<file>.lock): a save reads, changes and writes the
    file under it, so two saves at once, or the hub's Merge copying the merged mapping over mapping-pavlo.csv, lose
    nothing."""
    with open(path + '.lock', 'w') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


@app.route('/', methods=['GET', 'POST'])
def form():
    if LOCK_SAVES and request.method == 'POST' and 'submit_data' in request.form:
        with mapping_lock():
            return _form()
    return _form()


def _form():
    df = load_csv(FILE_PATH)
    message = ''
    locality = ''
    locality_aka = []
    country = ''
    video_url = ''
    state = ''
    existing_data_row = None
    video_id = ''
    time_of_day = []
    start_time = []
    end_time = []
    start_time_input = ''
    end_time_input = ''
    gmp = ''
    population_locality = ''
    population_country = ''
    traffic_mortality = ''
    continent = ''
    literacy_rate = ''
    avg_height = ''
    med_age = ''
    upload_date_list = ''
    channel_list = ''
    vehicle_type_list = ''
    gini = ''
    traffic_index = ''
    upload_date_video = ''
    channel_video = None
    yt_title = ''
    yt_upload_date = ''
    yt_channel = None
    yt_description = ''
    yt_length = None  # seconds, when known: an end time past it is refused
    start_time_video = []
    end_time_video = []
    vehicle_type_video = 0
    time_of_day_video = 0

    def render_current_template():
        nonlocal upload_date_video, channel_video

        if not upload_date_video and yt_upload_date:
            upload_date_video = yt_upload_date.strftime('%d%m%Y')

        if channel_video is None and yt_channel:
            channel_video = yt_channel

        try:
            vehicle_type_video_for_render = int(vehicle_type_video) if vehicle_type_video not in [None, ''] else None
        except (TypeError, ValueError):
            vehicle_type_video_for_render = vehicle_type_video

        latest_segment_idx = get_latest_segment_index(end_time_video)

        latest_segment = get_latest_segment_values(
            start_time_video,
            end_time_video,
            time_of_day_video if isinstance(time_of_day_video, list) else []
        )

        time_of_day_last = latest_segment["time_of_day_last"]

        timestamp_value = 0
        try:
            if latest_segment["end"] not in [None, '']:
                timestamp_value = int(latest_segment["end"])
        except (TypeError, ValueError):
            timestamp_value = 0

        # Use the globally highest end time for this video across all cities
        # so the embed player always starts at the latest known position.
        if video_id:
            global_max = get_global_max_end_time(video_id)
            if global_max > timestamp_value:
                timestamp_value = global_max

        try:
            if latest_segment_idx is not None and isinstance(time_of_day_video, list):
                time_of_day_last = int(time_of_day_video[latest_segment_idx])
        except (TypeError, ValueError, IndexError):
            time_of_day_last = None

        return render_template(
            "add_video.html",
            message=message,
            df=df,
            locality=locality,
            country=country,
            state=state,
            video_url=video_url,
            video_id=video_id,
            existing_data=existing_data_row,
            upload_date_video=upload_date_video,
            channel_video=channel_video,
            timestamp=timestamp_value,
            yt_title=yt_title,
            yt_description=yt_description,
            yt_upload_date=yt_upload_date,
            yt_channel=yt_channel,
            start_time_video=start_time_video,
            end_time_video=end_time_video,
            vehicle_type_video=vehicle_type_video_for_render,
            time_of_day_video=time_of_day_video,
            time_of_day_last=time_of_day_last,
            start_time_input=start_time_input,
            end_time_input=end_time_input,
            video_length=yt_length
        )

    if request.method == 'POST':
        if 'fetch_data' in request.form:
            locality = request.form.get('locality')
            if locality == 'None' or locality == 'nan':
                locality = None
            elif locality is not None:
                locality = locality.strip()

            country = request.form.get('country')
            if country == 'None' or country == 'nan':
                country = None
            elif country is not None:
                country = country.strip()

            state = request.form.get('state')
            if state == 'None' or state == 'nan':
                state = None
            elif state is not None:
                state = state.strip()

            video_url = request.form.get('video_url')

            failed, video_global_note = None, ''
            try:
                yt = YouTube(video_url)  # type: ignore
                video_id = yt.video_id

                yt_upload_date = _fetch_upload_date(yt, video_url)
                yt_channel = _normalize_optional_text(getattr(yt, 'channel_id', None))
                if not yt_channel:
                    yt_channel = _fetch_channel_id_from_html(video_url)
                if not yt_channel:
                    yt_channel = _fetch_channel_id_from_ytdlp(video_url)

                for n in range(6):
                    try:
                        yt_description = yt.initial_data["engagementPanels"][n]["engagementPanelSectionListRenderer"]["content"]["structuredDescriptionContentRenderer"]["items"][1]["expandableVideoDescriptionBodyRenderer"]["attributedDescriptionBodyText"]["content"]  # noqa: E501
                    except Exception:
                        continue
                try:
                    yt_length = int(yt.length)
                except Exception:  # noqa: BLE001
                    yt_length = (video_details_fallback(video_url) or {}).get('length')
                video_global_note = build_video_occurrence_note(video_id)
            except Exception as e:
                # pytubefix refused (YouTube's bot check, a changed page): the Data API or yt-dlp instead
                got = video_details_fallback(video_url)
                if got:
                    video_id, yt_upload_date, yt_channel = got['id'], got['upload_date'], got['channel']
                    yt_description, yt_length = got['description'], got['length']
                    video_global_note = build_video_occurrence_note(video_id)
                else:
                    failed = str(e)
            main_note = in_main_mapping(video_id) if video_id else ''
            if failed is not None:
                return render_template(
                    "add_video.html",
                    message=f"Invalid YouTube URL: {html.escape(failed)}",
                    df=df,
                    locality=locality,
                    country=country,
                    state=state,
                    video_url=video_url,
                    video_id=video_id,
                    existing_data=existing_data_row,
                    upload_date_video=upload_date_video,
                    channel_video=channel_video,
                    yt_title=yt_title,
                    yt_description=yt_description,
                    yt_upload_date=yt_upload_date
                )

            if state:
                filtered_df = df[(df['state'] == state) & (df['country'] == country)]
            else:
                filtered_df = df[df['country'] == country]

            existing_data = filtered_df[filtered_df.apply(lambda row: locality_matches(row, locality), axis=1)]
            # without a state, a name several states have was taken from the first of them (Aberdeen: MS and WA; 221
            # such names, 2026-11-28): the state is asked for instead
            states = sorted({str(x) for x in existing_data['state'] if not _is_missing(x)})
            if not state and len(states) > 1:
                message = (f"{html.escape(str(locality))} is in more than one state of {html.escape(str(country))} "
                           f"({', '.join(map(html.escape, states))}): fill in the state and fetch again.")
                return render_current_template()

            if not existing_data.empty:
                existing_data_row = existing_data.iloc[0].to_dict()
                n_videos = len(_parse_videos_cell(existing_data_row.get('videos', '')))
                message = f"Entry for locality found ({n_videos} videos). You can update data."
                existing_data_row = existing_data.iloc[0].to_dict()
                locality = existing_data_row.get('locality')
                if not state and not _is_missing(existing_data_row.get('state')):
                    state = existing_data_row.get('state')  # the save looks the row up by its state too

                existing_video_state = get_video_state_from_row(existing_data_row, video_id)
                if existing_video_state['upload_date_video']:
                    upload_date_video = existing_video_state['upload_date_video']
                if existing_video_state['channel_video'] is not None:
                    channel_video = existing_video_state['channel_video']
                if existing_video_state['start_time_video']:
                    start_time_video = existing_video_state['start_time_video']
                if existing_video_state['end_time_video']:
                    end_time_video = existing_video_state['end_time_video']
                if existing_video_state['vehicle_type_video'] is not None:
                    vehicle_type_video = existing_video_state['vehicle_type_video']
                if existing_video_state['time_of_day_video']:
                    time_of_day_video = existing_video_state['time_of_day_video']

            else:
                message = "No entry for locality found. You can add new data."
                existing_data_row = new_locality_row(locality, state, country, locality_aka)

            # For a new city, if the video already exists elsewhere, carry over its
            # metadata so the embed player starts at the right timestamp and vehicle
            # type is pre-selected correctly.
            if not end_time_video:
                video_hits = find_video_occurrences(video_id)
                if video_hits:
                    for hit in video_hits:
                        hit_row = df.loc[hit['idx']].to_dict()
                        hit_state = get_video_state_from_row(hit_row, video_id)
                        if hit_state['end_time_video']:
                            # end_time_video = hit_state['end_time_video']
                            # start_time_video = hit_state['start_time_video']
                            if hit_state['vehicle_type_video'] is not None:
                                vehicle_type_video = hit_state['vehicle_type_video']
                            if hit_state['time_of_day_video']:
                                time_of_day_video = hit_state['time_of_day_video']
                            break

            # a video the save will refuse gets that note alone: "Entry for locality found ... You can update data" and
            # the note on where else it is (the same segments) only contradicted it (user, 2026-11-28)
            if main_note:
                message = main_note
            elif video_global_note:
                message = (message + " " + video_global_note).strip()

        elif 'submit_data' in request.form:
            locality = request.form.get('locality')
            if locality == 'None' or locality == 'nan':
                locality = None
            elif locality is not None:
                locality = locality.strip()

            country = request.form.get('country')
            if country == 'None' or country == 'nan':
                country = None
            elif country is not None:
                country = country.strip()

            state = request.form.get('state')
            if state == 'None' or state == 'nan':
                state = None
            elif state is not None:
                state = state.strip()

            video_url = request.form.get('video_url')
            time_of_day = request.form.getlist('time_of_day')
            start_time = request.form.getlist('start_time')
            end_time = request.form.getlist('end_time')
            start_time_input = start_time[-1] if start_time else ''
            end_time_input = end_time[-1] if end_time else ''
            gmp = request.form.get('gmp')
            population_locality = request.form.get('population_locality')
            lat = request.form.get('lat')
            lon = request.form.get('lon')
            population_country = request.form.get('population_country')
            traffic_mortality = request.form.get('traffic_mortality')
            continent = request.form.get('continent')
            locality_aka = aka_without_name(request.form.get('locality_aka'), locality)
            literacy_rate = request.form.get('literacy_rate')
            avg_height = request.form.get('avg_height')
            med_age = request.form.get('med_age')
            upload_date_video = request.form.get('upload_date_video')
            channel_video = _normalize_optional_text(request.form.get('channel_video'))
            vehicle_type_video = request.form.get('vehicle_type')
            time_of_day_video = request.form.get('time_of_day')
            gini = request.form.get('gini')
            traffic_index = request.form.get('traffic_index')
            yt_length = extract_last_int(request.form.get('video_length'))  # from the fetch, when known

            try:
                vehicle_type_video_int = int(vehicle_type_video)  # pyright: ignore[reportArgumentType]
            except (TypeError, ValueError):
                vehicle_type_video_int = None

            try:
                video_id = _extract_video_id(video_url)  # pyright: ignore[reportArgumentType]
                video_matches_anywhere = find_video_occurrences(video_id)
                yt_upload_date = request.form.get('yt_upload_date', '')
                yt_description = request.form.get('yt_description', '')
                yt_channel = None

                # Only hit the network if the submitted form is missing
                # data that a normal fetch step would have filled in
                # (e.g. direct/edited submissions, or an upstream fetch
                # that partially failed). Otherwise this is just a save.
                if not upload_date_video or not channel_video:
                    try:
                        yt = YouTube(video_url)  # pyright: ignore[reportArgumentType]
                        video_id = yt.video_id
                        if not upload_date_video:
                            yt_upload_date = _fetch_upload_date(yt, video_url)
                        if not channel_video:
                            yt_channel = _normalize_optional_text(getattr(yt, 'channel_id', None))
                            if not yt_channel:
                                yt_channel = _fetch_channel_id_from_html(video_url)
                            if not yt_channel:
                                yt_channel = _fetch_channel_id_from_ytdlp(video_url)
                    except Exception:  # pytubefix refused: the Data API or yt-dlp instead
                        got = video_details_fallback(video_url)
                        if not got:
                            raise
                        video_id = got['id']
                        if not upload_date_video:
                            yt_upload_date = got['upload_date']
                        if not channel_video:
                            yt_channel = got['channel']
                    video_matches_anywhere = find_video_occurrences(video_id)
                    # ... and saved with the video (they were fetched, then left out of the row)
                    if not upload_date_video and yt_upload_date:
                        upload_date_video = yt_upload_date.strftime('%d%m%Y')
                    if not channel_video and yt_channel:
                        channel_video = yt_channel
            except Exception as e:
                return render_template(
                    "add_video.html",
                    message=f"Invalid YouTube URL: {html.escape(str(e))}",
                    df=df,
                    locality=locality,
                    country=country,
                    state=state,
                    video_url=video_url,
                    video_id=video_id,
                    existing_data=existing_data_row,
                    upload_date_video=upload_date_video,
                    channel_video=channel_video,
                    yt_title=yt_title,
                    yt_description=yt_description,
                    yt_upload_date=yt_upload_date,
                    yt_channel=yt_channel
                )

            current_idx, existing_data_row = get_existing_locality_row(
                df, locality, state, country
            )
            check_existing = current_idx is not None

            existing_video_state = get_video_state_from_row(existing_data_row, video_id)
            if existing_video_state['upload_date_video']:
                upload_date_video = existing_video_state['upload_date_video']
            if existing_video_state['channel_video'] is not None:
                channel_video = existing_video_state['channel_video']
            if existing_video_state['start_time_video']:
                start_time_video = existing_video_state['start_time_video']
            if existing_video_state['end_time_video']:
                end_time_video = existing_video_state['end_time_video']
            if existing_video_state['vehicle_type_video'] is not None:
                vehicle_type_video = existing_video_state['vehicle_type_video']
            if existing_video_state['time_of_day_video']:
                time_of_day_video = existing_video_state['time_of_day_video']

            try:
                times = [(int(st), int(et)) for st, et in zip(start_time, end_time)]
            except ValueError:
                times = None
            if not time_of_day or not start_time or not end_time:
                message = "Time of day, start time and end time are all needed."
            elif times is None or any(st < 0 for st, _ in times):
                message = "Start and end times must be whole seconds, 0 or more."
            elif any(t not in ['0', '1'] for t in time_of_day):
                message = "Time of day must be either 0 or 1."
            elif vehicle_type_video_int not in range(13):
                message = "Type of vehicle must be one of: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12."
            elif any(int(et) <= int(st) for st, et in zip(start_time, end_time)):
                message = "End time must be larger than start time."
            elif yt_length and any(et > yt_length for _, et in times):
                message = f"The video is only {yt_length} s long: an end time past that cannot be right."
            elif (main_note := in_main_mapping(video_id)):
                message = main_note

            if message:
                return render_current_template()

            else:
                global_note_for_display = ""
                duplicate_elsewhere = [h for h in video_matches_anywhere if h.get('idx') != current_idx]

                if duplicate_elsewhere:
                    global_note_for_display = build_video_occurrence_note(
                        video_id,
                        exclude_idxs={current_idx} if current_idx is not None else None
                    )

                try:
                    new_start_global = int(start_time[-1])
                    new_end_global = int(end_time[-1])
                except Exception:
                    new_start_global = None
                    new_end_global = None

                overlap_global = None
                if new_start_global is not None and new_end_global is not None:
                    overlap_global = find_overlap_across_mapping(
                        video_matches_anywhere,
                        new_start_global,
                        new_end_global,
                        exclude_idxs={current_idx} if current_idx is not None else None
                    )

                if overlap_global:
                    next_start = int(overlap_global['end'])
                    message = (
                        f"Cannot add segment {new_start_global} to {new_end_global} because it overlaps existing segment "  # noqa: E501
                        f"{overlap_global['start']} to {overlap_global['end']} for this video in {overlap_global['label']}. "  # noqa: E501
                        f"<span style='color: red;'>Please use start time of {next_start} or later.</span>"
                    )
                    if current_idx is not None:
                        existing_data_row = df.loc[current_idx].to_dict()
                    return render_current_template()

                if not message:
                    if check_existing:
                        if state:
                            idx = df[
                                (df['locality'] == locality) &
                                (df['state'] == state) &
                                (df['country'] == country)
                            ].index[0]
                        else:
                            idx = df[
                                (df['locality'] == locality) &
                                (df['country'] == country)
                            ].index[0]

                        videos_list = df.at[idx, 'videos'].split(',') if pd.notna(df.at[idx, 'videos']) else []  # type: ignore # noqa: E501
                        videos_list = [video.strip('[]') for video in videos_list]  # type: ignore

                        time_of_day_list = _safe_literal_eval(df.at[idx, 'time_of_day'], [])
                        start_time_list = _safe_literal_eval(df.at[idx, 'start_time'], [])
                        end_time_list = _safe_literal_eval(df.at[idx, 'end_time'], [])

                        upload_date_list = df.at[idx, 'upload_date'].split(',') if pd.notna(df.at[idx, 'upload_date']) else []  # type: ignore  # noqa: E501
                        upload_date_list = [upload_date.strip('[]') for upload_date in upload_date_list]  # type: ignore  # noqa: E501

                        channel_list = _parse_flat_list_cell(df.at[idx, 'channel']) if pd.notna(df.at[idx, 'channel']) else []  # type: ignore # noqa: E501
                        channel_list = [_normalize_optional_text(channel) for channel in channel_list]

                        vehicle_type_list = df.at[idx, 'vehicle_type'].split(',') if pd.notna(df.at[idx, 'vehicle_type']) else []    # type: ignore # noqa: E501
                        vehicle_type_list = [vehicle_type.strip('[]') for vehicle_type in vehicle_type_list]  # type: ignore # noqa: E501

                        if video_id not in videos_list:
                            videos_list.append(video_id)
                            video_index = videos_list.index(video_id)
                            time_of_day_list.append([int(time_of_day[-1])])
                            start_time_list.append([int(start_time[-1])])
                            end_time_list.append([int(end_time[-1])])

                            if upload_date_video != 'None' and upload_date_video:
                                upload_date_list.append(int(upload_date_video))
                            else:
                                upload_date_list.append(None)

                            channel_list.append(channel_video)
                            vehicle_type_list.append(vehicle_type_video_int)
                        else:
                            video_index = videos_list.index(video_id)
                            new_start = int(start_time[-1])
                            new_end = int(end_time[-1])
                            existing_segs = list(zip(start_time_list[video_index], end_time_list[video_index]))
                            overlap = _find_overlapping_segment(existing_segs, new_start, new_end)

                            if overlap:
                                next_start = int(overlap[1])
                                message = (
                                    f"Cannot add segment {new_start} to {new_end} because it overlaps "
                                    f"existing segment {overlap[0]} to {overlap[1]} for this video in this locality. "
                                    f"Please use a start time of {next_start} or later."
                                )
                                existing_data_row = df.loc[idx].to_dict()
                                start_time_video = start_time_list[video_index]
                                end_time_video = end_time_list[video_index]
                                time_of_day_video = time_of_day_list[video_index]

                                if not upload_date_video and yt_upload_date:
                                    upload_date_video = yt_upload_date.strftime('%d%m%Y')

                                if channel_video is None and yt_channel:
                                    channel_video = yt_channel

                                # (the player's time and time of day: render_current_template)
                                return render_current_template()

                            time_of_day_list[video_index].append(int(time_of_day[-1]))
                            start_time_list[video_index].append(new_start)
                            end_time_list[video_index].append(new_end)

                            if upload_date_video != 'None' and upload_date_video:
                                upload_date_list[video_index] = int(upload_date_video)
                            else:
                                upload_date_list[video_index] = None

                            channel_list[video_index] = _normalize_optional_text(channel_video)
                            vehicle_type_list[video_index] = vehicle_type_video_int

                        start_time_video = start_time_list[video_index]
                        end_time_video = end_time_list[video_index]
                        time_of_day_video = time_of_day_list[video_index]

                        df.at[idx, 'videos'] = '[' + ','.join(videos_list) + ']'  # type: ignore
                        df.at[idx, 'time_of_day'] = compact_nested_list(time_of_day_list)
                        df.at[idx, 'start_time'] = compact_nested_list(start_time_list)
                        df.at[idx, 'end_time'] = compact_nested_list(end_time_list)
                        # a field left blank keeps the row's value: blanks were saved as 0 (Aberdeen WA's height,
                        # median age and population in a test, 2026-11-28), or emptied the mortality
                        for col, raw, conv in (
                                ('gmp', gmp, to_optional_float),
                                ('population_locality', population_locality, to_int_safe),
                                ('population_country', population_country, to_int_safe),
                                ('traffic_mortality', traffic_mortality, to_optional_float),
                                ('continent', continent, str), ('locality_aka', locality_aka, str),
                                ('literacy_rate', literacy_rate, to_optional_float),
                                ('avg_height', avg_height, to_float_safe), ('med_age', med_age, to_float_safe),
                                ('lat', lat, to_float_safe), ('lon', lon, to_float_safe)):
                            if not _is_missing(raw):
                                df.at[idx, col] = conv(raw)

                        for i in range(len(upload_date_list)):
                            if upload_date_list[i] != 'None' and upload_date_list[i]:
                                upload_date_list[i] = int(upload_date_list[i])
                            else:
                                upload_date_list[i] = None
                        df.at[idx, 'upload_date'] = compact_flat_list(upload_date_list)

                        channel_list = [_normalize_optional_text(channel) for channel in channel_list]
                        df.at[idx, 'channel'] = compact_flat_list(channel_list)

                        vehicle_type_list = [int(x) for x in vehicle_type_list]
                        df.at[idx, 'vehicle_type'] = compact_flat_list(vehicle_type_list)

                        for col, raw in (('gini', gini), ('traffic_index', traffic_index)):
                            if not _is_missing(raw):
                                df.at[idx, col] = to_optional_float(raw)

                    else:
                        new_row = {
                            'id': int(df['id'].max() + 1) if len(df) else 1,
                            'locality': locality,
                            'locality_aka': locality_aka,
                            'state': state,
                            'country': country,
                            'iso3': common.get_iso3_country_code(common.correct_country(country)),
                            'lat': lat,
                            'lon': lon,
                            'videos': '[' + video_id + ']',
                            'time_of_day': compact_nested_list([[int(x) for x in time_of_day]]),
                            'start_time': compact_nested_list([[int(x) for x in start_time]]),
                            'end_time': compact_nested_list([[int(x) for x in end_time]]),
                            'gmp': gmp,
                            'population_locality': to_int_safe(population_locality),
                            'population_country': to_int_safe(population_country),
                            'traffic_mortality': traffic_mortality,
                            'continent': continent,
                            'literacy_rate': literacy_rate,
                            'avg_height': avg_height,
                            'med_age': med_age,
                            'upload_date': compact_flat_list([int(upload_date_video)]) if upload_date_video and upload_date_video != 'None' else '[None]',  # noqa: E501
                            'channel': compact_flat_list([_normalize_optional_text(channel_video)]),
                            'vehicle_type': compact_flat_list([vehicle_type_video_int]),
                            'gini': gini,
                            'traffic_index': traffic_index,
                        }
                        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
                        start_time_video = [int(x) for x in start_time]
                        end_time_video = [int(x) for x in end_time]
                        time_of_day_video = [int(x) for x in time_of_day]

                    save_csv(df, FILE_PATH)
                    note_added(video_id, request.cookies.get('reviewer'))
                    message = "Video added or updated successfully."
                    if global_note_for_display:
                        message = message + " " + global_note_for_display
                    start_time_input = ''
                    end_time_input = ''

    if state:
        if locality and state and country:
            existing_data = df[(df['locality'] == locality) & (df['state'] == state) & (df['country'] == country)]
            if not existing_data.empty:
                existing_data_row = existing_data.iloc[0].to_dict()
    else:
        if locality and country:
            existing_data = df[(df['locality'] == locality) & (df['country'] == country)]
            if not existing_data.empty:
                existing_data_row = existing_data.iloc[0].to_dict()

    return render_current_template()


@app.route('/fetch_video', methods=['POST'])
def fetch_video():
    return form()


@app.route('/submit_data', methods=['POST'])
def submit_data():
    return form()


def get_country_data(iso3_code: str):
    if not iso3_code:  # a country pycountry does not know
        return None
    iso3_code = iso3_code.upper()
    cache = _load_cache()

    if iso3_code in cache:
        return cache[iso3_code]

    try:
        response = requests.get(
            f'https://api.restcountries.com/countries/v5?q={iso3_code}',
            headers={'Authorization': 'Bearer ' + common.get_secrets('restcountries_api_key')},
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        objects = data.get('data', {}).get('objects', [])

        # Filter to exact match only — v5 returns neighboring/related countries too
        exact = [
            obj for obj in objects
            if obj.get('codes', {}).get('alpha_3', '').upper() == iso3_code
            or obj.get('codes', {}).get('fifa', '').upper() == iso3_code
        ]

        cache[iso3_code] = exact
        _save_cache(cache)
        return exact
    except RequestException as e:
        print(f"Error fetching country data for '{iso3_code}': {e}")
        return None


def known_continent(country):
    """The continent the mapping's rows of this country have, for a country lookup that gave none (three new
    localities in Kenya had none; user, 2026-10-17)."""
    try:
        df = load_csv(FILE_PATH)
        rows = df[(df['country'] == country) & df['continent'].fillna('').astype(str).str.strip().ne('')]
        return str(rows['continent'].mode().iloc[0]) if len(rows) else ''
    except Exception:  # noqa: BLE001 (no mapping to read: the field stays empty)
        return ''


def get_country_continent(country_data: list):
    if country_data:
        return country_data[0].get('continents', [''])[0]
    return ''


def get_country_population(country_data: list):
    if country_data:
        return country_data[0].get('population', 0)
    return 0


def get_country_gini(country_data: list):
    if country_data:
        # v5: gini moved to economy.gini_coefficient
        gini_data = country_data[0].get('economy', {}).get('gini_coefficient', {})
        if gini_data:
            return list(gini_data.values())[-1]  # most recent year
    return ''  # unknown: empty, not 0


def get_country_literacy_rate(iso3_code):
    try:
        api_url = f"http://api.worldbank.org/v2/country/{iso3_code}/indicator/SE.ADT.LITR.ZS?format=json"
        response = requests.get(api_url, timeout=30)
        if response.status_code == 200:
            data = response.json()
            if data and len(data) > 1 and data[1]:
                for entry in data[1]:
                    if entry['value'] is not None:
                        return round(entry['value'], 2)
            return ''
        else:
            return ''
    except Exception as e:
        print(f"Error fetching literacy rate: {e}")
        return ''


def get_country_traffic_mortality(iso3_code):
    try:
        api_url = f"http://api.worldbank.org/v2/country/{iso3_code}/indicator/SH.STA.TRAF.P5?format=json"
        response = requests.get(api_url, timeout=30)
        if response.status_code == 200:
            data = response.json()
            if data and len(data) > 1 and data[1]:
                for entry in data[1]:
                    if entry['value'] is not None:
                        return round(entry['value'], 2)
            return ''
    except Exception as e:
        print(f"Error fetching traffic mortality rate: {e}")
        return ''


def get_locality_data(locality, country_code, state=None, fuzzy=None):
    if not country_code:  # a country pycountry does not know
        return None
    params = {
        "q": locality,
        "country": country_code,
        "maxRows": 10,
        "featureClass": "P",   # populated places only — filters out admin regions, parks, etc.
        "username": common.get_secrets('geonames_username')
    }
    if fuzzy:
        params["fuzzy"] = fuzzy  # 0-1: how close a misspelt name must be

    state_clean = str(state).strip() if state and str(state).strip().lower() not in ('', 'none', 'nan') else None

    if state_clean:
        if country_code.upper() == 'US':
            code = _resolve_state_code(state_clean)
            if code:
                params["adminCode1"] = code
        else:
            # for non-US, pass adminName1 as a hint but don't rely on it exclusively
            params["adminName1"] = state_clean

    url = "http://api.geonames.org/searchJSON"
    try:
        response = requests.get(url, params=params, timeout=10)
    except requests.exceptions.RequestException as e:  # also a read timeout (GeoNames slow, 2026-10-10)
        print(f"Connection error while getting locality data for {locality}, {country_code}: {e}.")
        return None

    if response.status_code != 200:
        return None

    data = response.json()

    # if adminName1 filtering returned nothing, retry without it
    # (handles cases where local name differs from user input)
    if state_clean and country_code.upper() != 'US':
        if not data.get("geonames"):
            params.pop("adminName1", None)
            try:
                response = requests.get(url, params=params, timeout=10)
                data = response.json()
            except Exception:
                pass

    return data


US_STATE_CODES = {
    'alabama': 'AL', 'alaska': 'AK', 'arizona': 'AZ', 'arkansas': 'AR',
    'california': 'CA', 'colorado': 'CO', 'connecticut': 'CT', 'delaware': 'DE',
    'florida': 'FL', 'georgia': 'GA', 'hawaii': 'HI', 'idaho': 'ID',
    'illinois': 'IL', 'indiana': 'IN', 'iowa': 'IA', 'kansas': 'KS',
    'kentucky': 'KY', 'louisiana': 'LA', 'maine': 'ME', 'maryland': 'MD',
    'massachusetts': 'MA', 'michigan': 'MI', 'minnesota': 'MN', 'mississippi': 'MS',
    'missouri': 'MO', 'montana': 'MT', 'nebraska': 'NE', 'nevada': 'NV',
    'new hampshire': 'NH', 'new jersey': 'NJ', 'new mexico': 'NM', 'new york': 'NY',
    'north carolina': 'NC', 'north dakota': 'ND', 'ohio': 'OH', 'oklahoma': 'OK',
    'oregon': 'OR', 'pennsylvania': 'PA', 'rhode island': 'RI', 'south carolina': 'SC',
    'south dakota': 'SD', 'tennessee': 'TN', 'texas': 'TX', 'utah': 'UT',
    'vermont': 'VT', 'virginia': 'VA', 'washington': 'WA', 'west virginia': 'WV',
    'wisconsin': 'WI', 'wyoming': 'WY', 'district of columbia': 'DC',
}


def _resolve_state_code(state: str):
    if not state:
        return None
    s = state.strip()
    if len(s) == 2:
        return s.upper()
    return US_STATE_CODES.get(s.lower())


def get_locality_population(locality_data, locality, state=None):
    if not locality_data or not isinstance(locality_data, dict):
        return 0

    geonames = locality_data.get("geonames")
    if not isinstance(geonames, list) or not geonames:
        return 0

    locality_norm = locality.strip().lower()
    state_clean = str(state).strip() if state and str(state).strip().lower() not in ('', 'none', 'nan') else None
    state_norm = state_clean.lower() if state_clean else None

    def score(entry):
        name = str(entry.get("name", "")).strip().lower()
        toponym = str(entry.get("toponymName", "")).strip().lower()
        admin1 = str(entry.get("adminName1", "")).strip().lower()
        admin_code = str(entry.get("adminCode1", "")).strip().upper()
        fcode = str(entry.get("fcode", ""))
        s = 0

        # name match
        if name == locality_norm or toponym == locality_norm:
            s += 100
        elif locality_norm in name or name in locality_norm:
            s += 50
        elif locality_norm in toponym or toponym in locality_norm:
            s += 40

        # state match (only when state was provided)
        if state_norm:
            state_code = _resolve_state_code(state_norm) or ""
            if admin_code and state_code and admin_code == state_code:
                s += 60  # strong: code-level match (reliable for US)
            elif admin1 == state_norm:
                s += 50  # strong: exact name match
            elif state_norm in admin1 or admin1 in state_norm:
                s += 25  # partial match

        # feature code preference: PPLC (capital) > PPLA (admin) > PPL (town)
        if fcode == 'PPLC':
            s += 15
        elif fcode.startswith('PPLA'):
            s += 12
        elif fcode.startswith('PPL'):
            s += 10

        return s

    scored = sorted(geonames, key=score, reverse=True)
    best = scored[0]
    best_score = score(best)

    print(f"Locality match: '{best.get('name')}, {best.get('adminName1')}' "
          f"fcode={best.get('fcode')} score={best_score} "
          f"(query: '{locality}, {state}')")

    return best.get("population", 0)


def get_wikidata_population(locality, lat, lon, max_km=25):
    """Population from Wikidata of the place called locality nearest to lat/lon (within max_km), else 0. GeoNames
    has no population for many US townships ("Sugarloaf Township", PA); Wikidata has the census figure."""
    api = 'https://www.wikidata.org/w/api.php'
    headers = {'User-Agent': 'youtube-pedestrian/1.0 (research dataset)'}
    try:
        hits = requests.get(api, params={'action': 'wbsearchentities', 'search': locality, 'language': 'en',
                                         'type': 'item', 'limit': 20, 'format': 'json'},
                            headers=headers, timeout=20).json().get('search', [])
        if not hits:
            return 0
        entities = requests.get(api, params={'action': 'wbgetentities', 'ids': '|'.join(h['id'] for h in hits),
                                             'props': 'claims', 'format': 'json'},
                                headers=headers, timeout=20).json().get('entities', {})
    except (RequestException, ValueError):
        return 0
    best = None
    for entity in entities.values():
        claims = entity.get('claims', {})
        coords = [c['mainsnak'].get('datavalue', {}).get('value') for c in claims.get('P625', [])]
        coords = [c for c in coords if c]
        pops = [c for c in claims.get('P1082', []) if c['mainsnak'].get('datavalue') and c.get('rank') != 'deprecated']
        if not coords or not pops:
            continue
        km = geodesic((lat, lon), (coords[0]['latitude'], coords[0]['longitude'])).km
        if km > max_km or (best and km >= best[0]):
            continue

        # the preferred figure, else the latest by its "point in time"
        def when(c):
            t = c.get('qualifiers', {}).get('P585', [{}])[0].get('datavalue', {}).get('value', {}).get('time', '')
            return (c.get('rank') == 'preferred', t)
        amount = max(pops, key=when)['mainsnak']['datavalue']['value']['amount']
        best = (km, int(float(amount)))
    return best[1] if best else 0


def get_nearby_population(locality, lat, lon, km=10):
    """Population of the places GeoNames has around lat/lon, for a locality no source has a figure for: the places
    whose name the locality's names ("Wildwoods": Wildwood, North Wildwood, Wildwood Crest) added up, else the
    nearest place. 0 when GeoNames is unreachable or knows no place there."""
    try:
        places = requests.get('http://api.geonames.org/findNearbyPlaceNameJSON',
                              params={'lat': lat, 'lng': lon, 'radius': km, 'maxRows': 20, 'cities': 'cities1000',
                                      'username': common.get_secrets('geonames_username')},
                              timeout=10).json().get('geonames') or []
    except (RequestException, ValueError):
        return 0
    stem = re.sub(r'^the\s+|s$', '', locality.strip().lower())
    named = {g['name']: int(g.get('population') or 0) for g in places if stem in g['name'].lower()}
    return sum(named.values()) or (int(places[0].get('population') or 0) if places else 0)


def get_worldpop_population(lat, lon, km=3):
    """People living within km of lat/lon by WorldPop's 2025 grid (its free API, no key), for a locality no source
    has a figure for and no GeoNames place is near (Chatoloma, Malawi: 37 km from the nearest). Within 3 km it
    roughly matches known towns. 0 when the service does not answer. Its old address (v1/services/stats) answers
    404 since late 2026, which left about 90 villages with population 0 (2026-12-23)."""
    for attempt in range(3):
        try:
            answer = requests.post('https://api.worldpop.org/v3/catchment', timeout=30, json={
                'points': [{'lat': float(lat), 'lon': float(lon)}], 'radii_km': [km], 'year': 2025})
            if answer.status_code == 200:
                return int(round(answer.json()['points'][0]['rings'][0]['cumulative'] or 0))
            print(f'WorldPop: HTTP {answer.status_code}')  # an address that moved again must be seen
        except (RequestException, ValueError, KeyError, IndexError, TypeError) as e:
            print(f'WorldPop: {type(e).__name__}')
        if attempt < 2:
            time.sleep(5)
    return 0


def get_country_average_height(iso3_code):
    """Average of men's and women's mean height (cm), empty for a country without height data (as gini): 0.0 went
    into McMurdo Station, Mata-Utu and Diego Garcia (2026-11-28)."""
    try:
        row = height_data[height_data['cca3'].str.lower() == iso3_code.lower()]
        if not row.empty:
            male_height = row.iloc[0]['meanHeightMale']
            female_height = row.iloc[0]['meanHeightFemale']
            avg_height = (male_height + female_height) / 2
            return round(avg_height)
        else:
            return ''
    except Exception as e:
        print(f"Error fetching height data: {e}")
        return ''


def get_country_median_age(iso2_code):
    try:
        row = age_data[age_data['iso2'].str.lower() == iso2_code.lower()]
        if not row.empty:
            return row.iloc[0]['median_age']
        else:
            return 0.0
    except Exception as e:
        print(f"Error fetching height data: {e}")
        return 0.0


GMP_YEAR = 2022  # the year of the GDP figures already in the mapping
# Connecticut's 2023 metro areas are made of planning regions, whose BEA GDP starts in 2024; for GMP_YEAR use the
# 2020 county-based areas (OMB Bulletin 20-01). ponytail: hand-coded, only these four name a Connecticut city.
_CT_2020_METROS = {'Bridgeport-Stamford-Norwalk, CT': ['09001'],
                   'Hartford-East Hartford-Middletown, CT': ['09003', '09007', '09013'],
                   'New Haven-Milford, CT': ['09009'], 'Norwich-New London, CT': ['09011']}
# OECD names a few urban areas in the local language or after a region, the mapping in English or after the city
_FUA_ALIASES = {'Athens': 'Athina', 'Aarhus': 'Århus', 'Venice': 'Venezia', 'Brighton': 'Brighton and Hove',
                'Birmingham': 'West Midlands urban area', 'Ljubljana': 'Osrednjeslovenska', 'Maribor': 'Podravska',
                'Las Palmas de Gran Canaria': 'Palmas de Gran Canaria, Las',
                'Las Palmas': 'Palmas de Gran Canaria, Las',
                'Vitoria-Gasteiz': 'Vitoria/Gasteiz', 'Halle': 'Halle an der Saale', 'Dundee': 'Dundee City',
                'Blackburn': 'Blackburn with Darwen', 'Reggio Emilia': "Reggio nell'Emilia"}
_FUA_ISO3 = {'AT': 'AUT', 'BE': 'BEL', 'BG': 'BGR', 'CH': 'CHE', 'CZ': 'CZE', 'DE': 'DEU', 'DK': 'DNK', 'EE': 'EST',
             'EL': 'GRC', 'ES': 'ESP', 'FI': 'FIN', 'FR': 'FRA', 'HR': 'HRV', 'HU': 'HUN', 'IE': 'IRL', 'IT': 'ITA',
             'JPN': 'JPN', 'KOR': 'KOR', 'LT': 'LTU', 'LU': 'LUX', 'LV': 'LVA', 'NL': 'NLD', 'NO': 'NOR', 'NZL': 'NZL',
             'PL': 'POL', 'PT': 'PRT', 'RO': 'ROU', 'SE': 'SWE', 'SI': 'SVN', 'SK': 'SVK', 'TR': 'TUR', 'UK': 'GBR'}


def _place_key(name):
    """Name compared without accents, case or punctuation: "Córdoba" and "Cordoba", "St. Louis" and "St Louis"."""
    name = unicodedata.normalize('NFKD', str(name)).encode('ascii', 'ignore').decode().lower()
    return ' '.join(name.replace('.', ' ').replace("'", ' ').split())


@lru_cache(maxsize=1)
def _us_metro_gdp():
    """{(city, state code): (metro title, GDP in billion USD)} for every city named in a metropolitan area's
    title. The BEA API serves GDP by county only, so an area's GDP is summed over its counties in the Census 2023
    delineation; an area with a county BEA has no figure for is left out rather than undercounted."""
    r = requests.get('https://apps.bea.gov/api/data/', timeout=120, params={
        'UserID': common.get_secrets('bea_api_key'), 'method': 'GetData', 'datasetname': 'Regional',
        'TableName': 'CAGDP2', 'LineCode': '1', 'GeoFips': 'COUNTY', 'Year': str(GMP_YEAR), 'ResultFormat': 'json'})
    rows = r.json()['BEAAPI']['Results']['Data']
    gdp, combined = {}, {}
    for row in rows:
        value = float(row['DataValue'].replace(',', '')) / 1e6  # thousands of dollars
        if value > 0:  # the API sends 0 where BEA has no figure
            gdp[row['GeoFips']] = value
        if '+' in row['GeoName']:  # Virginia and Hawaii report some counties with the cities inside them
            places, _ = row['GeoName'].rstrip('*').rsplit(', ', 1)
            for place in places.replace(' + ', ',').split(','):
                combined[(_place_key(place), row['GeoFips'][:2])] = row['GeoFips']
    d = pd.read_excel('https://www2.census.gov/programs-surveys/metro-micro/geographies/reference-files/2023/'
                      'delineation-files/list1_2023.xlsx', header=2, dtype=str).dropna(subset=['FIPS County Code'])
    d = d[d['Metropolitan/Micropolitan Statistical Area'] == 'Metropolitan Statistical Area']
    metros = {}
    for title, g in d.groupby('CBSA Title'):
        parts = set()
        for st, county, name in zip(g['FIPS State Code'], g['FIPS County Code'], g['County/County Equivalent']):
            fips = st.zfill(2) + county.zfill(3)
            base = _place_key(name.replace(' County', '').replace(' city', '').replace(' Municipio', ''))
            parts.add(fips if fips in gdp else combined.get((base, fips[:2])))
        if None not in parts and all(f in gdp for f in parts):
            metros[title] = sum(gdp[f] for f in parts)
    for title, counties in _CT_2020_METROS.items():
        if all(f in gdp for f in counties):
            metros[title] = sum(gdp[f] for f in counties)
    table = {}
    for title, value in metros.items():
        cities, states = title.rsplit(', ', 1)
        parts = cities.split('-')
        for i in range(len(parts)):  # "Winston-Salem" is one city written with a hyphen
            for j in range(i + 1, len(parts) + 1):
                for st in states.split('-'):
                    table[(_place_key('-'.join(parts[i:j])), st)] = (title, value)
    return table


@lru_cache(maxsize=1)
def _oecd_metro_gdp():
    """{(name, iso3): (urban area, GDP in billion current USD, year)} for the OECD's functional urban areas:
    their PPP GDP converted with the country's ratio of current-dollar to PPP GDP (World Bank), so the figures
    match the current-dollar ones in the mapping."""
    r = requests.get('https://sdmx.oecd.org/public/rest/data/OECD.CFE.EDS,DSD_FUA_ECO@DF_ECONOMY,1.1/all',
                     params={'startPeriod': GMP_YEAR - 4, 'dimensionAtObservation': 'AllDimensions',
                             'format': 'csvfilewithlabels'}, timeout=120)
    p = pd.read_csv(io.StringIO(r.text), dtype=str)
    p = p[(p['MEASURE'] == 'GDP') & (p['UNIT_MEASURE'] == 'USD_PPP')]
    wb = {}
    for indicator in ('NY.GDP.MKTP.CD', 'NY.GDP.MKTP.PP.CD'):
        data = requests.get(f'https://api.worldbank.org/v2/country/all/indicator/{indicator}', timeout=120,
                            params={'date': f'{GMP_YEAR - 4}:{GMP_YEAR}', 'format': 'json', 'per_page': 20000}).json()
        for x in data[1]:
            if x['value']:
                wb[(indicator, x['countryiso3code'], int(x['date']))] = x['value']
    table = {}
    for (code, area), g in p.groupby(['REF_AREA', 'Reference area']):
        prefix = next((k for k in _FUA_ISO3 if code.startswith(k)), None)
        if prefix is None:  # US areas come from BEA
            continue
        iso3 = _FUA_ISO3[prefix]
        values = {int(t): float(v) * 10 ** int(m) / 1e9
                  for t, v, m in zip(g['TIME_PERIOD'], g['OBS_VALUE'], g['UNIT_MULT'])}
        year = next((y for y in range(GMP_YEAR, GMP_YEAR - 5, -1) if y in values
                     and ('NY.GDP.MKTP.CD', iso3, y) in wb and ('NY.GDP.MKTP.PP.CD', iso3, y) in wb), None)
        if year is None:
            continue
        value = values[year] * wb[('NY.GDP.MKTP.CD', iso3, year)] / wb[('NY.GDP.MKTP.PP.CD', iso3, year)]
        names = {area} | set(area.replace(' (', '/').replace(')', '').split('/')) | set(area.split('-'))
        names |= {alias for alias, target in _FUA_ALIASES.items() if target == area}
        for name in names:
            table.setdefault((_place_key(name), iso3), (area, value, year))
    return table


def get_gmp(locality, state, iso3, locality_aka=None):
    """GDP (billion current USD) of the metropolitan area a locality names, or None. US cities named in their
    metropolitan area's title get its BEA GDP; elsewhere a locality named like an OECD functional urban area gets
    its GDP. Suburbs and countries outside the OECD's data get None, to be filled in by hand."""
    names = {_place_key(n) for n in [locality, *(locality_aka or [])] if n}
    try:
        if iso3 == 'USA':
            hit = next((_us_metro_gdp()[(n, state)] for n in names if (n, state) in _us_metro_gdp()), None)
        else:
            hit = next((_oecd_metro_gdp()[(n, iso3)] for n in names if (n, iso3) in _oecd_metro_gdp()), None)
    except (RequestException, KeyError, ValueError) as e:
        print(f"Error fetching GDP of {locality}: {e}")
        return None
    return round(hit[1], 3) if hit else None


def get_traffic_index_lat_lon(lat, lon):
    """Congestion on the road segment nearest to (lat, lon) right now: how much slower traffic is than free flow (%),
    from TomTom. None when there is no reading (TomTom has no road segment near the point, or the request failed)."""
    url = f"https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json?key={common.get_secrets('tomtom_api_key')}&point={lat},{lon}"  # noqa: E501
    try:
        response = requests.get(url, timeout=30)
        if response.status_code != 200:
            print(f"Error fetching traffic index for {lat}, {lon}: {response.status_code}")
            return None
        data = response.json()
        if "flowSegmentData" not in data:
            return None
        current_speed = data["flowSegmentData"]["currentSpeed"]
        free_flow_speed = data["flowSegmentData"]["freeFlowSpeed"]
        if not free_flow_speed:
            return None
        return round((1 - current_speed / free_flow_speed) * 100, 2)
    except requests.exceptions.RequestException as e:
        print(f"An error occurred: {e}")
        return None


class LocationIQ(Nominatim):
    """LocationIQ: Nominatim on OpenStreetMap data with a free key (5,000 requests a day, 2 a second)."""
    geocode_path, reverse_path = '/v1/search', '/v1/reverse'

    def __init__(self, key):
        super().__init__(user_agent='crowd-dataset-propose-segments', domain='us1.locationiq.com', scheme='https')
        self.key = key

    def _construct_url(self, base_api, params):
        return super()._construct_url(base_api, {**params, 'key': self.key})


# OpenStreetMap places that are no town: an island of a town's name is not where the town is
NOT_SETTLEMENTS = ('island', 'islet', 'archipelago', 'square', 'sea', 'ocean', 'locality', 'farm', 'isolated_dwelling')


def is_settlement(raw):
    """Whether a geocoder hit (Nominatim's or LocationIQ's raw answer) is a town, village, hamlet, district or
    municipality, not a river, summit, road or shop of that name."""
    cls = raw.get('class') or raw.get('category')  # (jsonv2 says "category")
    return cls == 'place' and raw.get('type') not in NOT_SETTLEMENTS \
        or cls == 'boundary' and raw.get('type') == 'administrative'


def get_coordinates(locality, state, country, locality_data=None):
    """Get locality coordinates: LocationIQ when its key is set, then the public Nominatim (it refused mini's lookups
    as too many, so Apply could not place Bridge of Walls; 2026-10-24), then GeoNames."""
    if state and str(state).lower() not in ('', 'nan', 'none'):
        location_query = f"{locality}, {state}, {country}"
    else:
        location_query = f"{locality}, {country}"
    try:
        key = common.get_secrets('locationiq_api_key')
    except (KeyError, OSError, ValueError):
        key = None
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # in that country only: asked for "Kuzmin, Poland" (a town typed over a proposal's Śrem, Poland), a free search
    # found Kuzmin in Serbia, and Apply added a row "Kuzmin, Poland" at Serbian coordinates (gTKo0wLb6Ts; user,
    # 2026-12-06: "Serbia")
    try:
        code = common.get_iso2_country_code(common.correct_country(country))
    except (KeyError, LookupError, ValueError):
        code = None
    # a town of that name before a river or summit of it: "Crawle River, Jamaica" found two rivers before the hamlet
    # of Crawle River in Clarendon, and the first one was taken (_VMzDcTKg4U; user, 2026-12-09: "prioritise names of
    # towns instead of geographical objects such as rivers and summits"); else that feature, if nothing else has it
    feature = None
    for name, geolocator in ([('LocationIQ', LocationIQ(key))] if key else []) + [
            ('Nominatim', Nominatim(user_agent=f"my_geocoding_script_{current_time}"))]:
        try:
            found = geolocator.geocode(location_query, exactly_one=False, limit=10, timeout=5,
                                       **({'country_codes': code} if code else {}))
            if found:
                town = next((x for x in found if is_settlement(x.raw)), None)
                if town:
                    return town.latitude, town.longitude
                feature = (found[0].latitude, found[0].longitude)
                print(f"{name} found no town for '{location_query}', only a {found[0].raw.get('type')}.")
                break  # (the other geocoder reads the same OpenStreetMap data)
            print(f"{name} returned no result for '{location_query}', trying fallback.")
        except (GeocoderTimedOut, GeocoderUnavailable, GeocoderServiceError) as e:
            print(f"{name} error for '{locality}, {country}': {e}")

    # --- fallback: extract from GeoNames locality_data if available ---
    if locality_data and isinstance(locality_data, dict):
        geonames = locality_data.get("geonames")
        if isinstance(geonames, list) and geonames:
            locality_norm = locality.strip().lower()
            # pick the entry whose name best matches
            for entry in geonames:
                name = str(entry.get("name", "")).strip().lower()
                toponym = str(entry.get("toponymName", "")).strip().lower()
                if name == locality_norm or toponym == locality_norm:
                    lat = entry.get("lat")
                    lon = entry.get("lng")
                    if lat and lon:
                        print(f"GeoNames fallback coords for '{locality}': {lat}, {lon}")
                        return float(lat), float(lon)

            # no exact match — the river or summit of that name the geocoder found, else GeoNames' first town
            if feature:
                return feature
            first = geonames[0]
            lat, lon = first.get("lat"), first.get("lng")
            if lat and lon:
                print(f"GeoNames fallback (first result) for '{locality}': {lat}, {lon}")
                return float(lat), float(lon)

    if feature:
        return feature
    print(f"Failed to geocode '{locality}, {country}' via all methods.")
    return None, None


def extract_last_int(value):
    if isinstance(value, int):
        return value

    if isinstance(value, list):
        if len(value) > 0:
            try:
                return int(value[-1])
            except Exception:
                return None
        return None

    if isinstance(value, str):
        val = value.strip()

        try:
            return int(val)
        except Exception:
            pass

        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list) and len(parsed) > 0:
                return int(parsed[-1])
            return None
        except Exception:
            return None

    return None


def to_int_safe(value):
    if value is None:
        return 0
    try:
        f = float(value)
        return int(f)
    except Exception:
        return 0


def to_optional_float(value):
    """Float for a filled-in value; None (an empty cell) for a missing one, so it is not mistaken for 0."""
    try:
        return float(value) if value not in (None, '') else None
    except (TypeError, ValueError):
        return None


def to_float_safe(value):
    if value is None:
        return 0.0
    try:
        return float(value)
    except Exception:
        return 0.0


if __name__ == "__main__":
    LOCK_SAVES = True
    if os.environ.get('ADD_VIDEO_PORT'):  # served (mini's tmux addvideo, behind the tunnel's password): no browser
        app.run(host=os.environ.get('REVIEW_HOST', '127.0.0.1'), port=int(os.environ['ADD_VIDEO_PORT']), debug=False)
        raise SystemExit
    port = 5000 + random.randint(0, 999)
    url = "http://127.0.0.1:{0}".format(port)
    Timer(1.25, lambda: webbrowser.open(url)).start()
    app.run(port=port, debug=False)
