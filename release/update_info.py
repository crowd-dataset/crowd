# by Pavlo Bazilinskyy <pavlo.bazilinskyy@gmail.com>
"""Refresh mapping_metadata.csv: fetch title, upload date, channel, views, description and chapters of every mapping
video not in it yet, and again of those with a missing title, upload date, channel or views. Rows of videos no longer
in the mapping are dropped (the ids of the other rows stay).

The YouTube Data API ("youtube_api_key" in the secret file) gives 50 videos a call and 10,000 calls a day. YouTube
answers "429 Too Many Requests" to pytubefix after about 100 videos, which left 12,318 videos without a title from
2026-10-26 to 2026-12-21, so pytubefix is only used without a key or when the API does not answer. A video the API does
not know is private or removed.

The API's videos are written BATCH at a time, pytubefix's as soon as each is fetched, so an interrupted run keeps what
it has: a new video is appended as a row, a retried one rewritten in place (the whole file, atomically) only when the
retry succeeds; a failed retry leaves its row as it was."""

import pandas as pd
from pytubefix import YouTube
from tqdm import tqdm
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import os
import re
import requests
import socket
import sys
import time
import csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # top folder: common, logmod, ...
os.chdir(sys.path[0])  # files such as mapping.csv are opened relative to the top folder
import common  # noqa: E402
from release import split_large_files  # noqa: E402
from utils.core.parsing import parse_videos  # noqa: E402
from custom_logger import CustomLogger  # noqa: E402
from logmod import logs  # noqa: E402

logs(show_level=common.get_configs("logger_level"), show_color=True)
logger = CustomLogger(__name__)

metadata_file = "mapping_metadata.csv"
csv_headers = [
    "id", "video", "title", "upload_date", "channel", "views", "description",
    "chapters", "segments", "date_updated"
]
API = "https://www.googleapis.com/youtube/v3/videos"
PER_CALL = 50  # videos the API takes in one call
BATCH = 1000  # videos written at a time (the whole file is rewritten for retried ones)
socket.setdefaulttimeout(60)  # a stalled YouTube connection must not hang the weekly job forever


def clean_text(val):
    """A cell as one line of text: a list as its repr, NaN as ''."""
    if isinstance(val, list):
        return str(val)
    if pd.isna(val):
        return ""
    return str(val).replace("\n", " ").replace("\r", " ").strip()


def is_missing(value):
    """Return True if value is None, NaN, empty, or 'nan'."""
    if value is None:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    s = str(value).strip().lower()
    return s == "" or s == "nan"


def to_int_safe(x):
    """x as an int ('21092024.0' -> 21092024); 0 for missing or unparsable values."""
    try:
        if is_missing(x):
            return 0
        s = str(x).strip()
        return int(float(s)) if "." in s else int(s)
    except (TypeError, ValueError, OverflowError):
        return 0


def get_video_info(video_id):
    """The metadata fields of one video; empty strings for all of them when it cannot be fetched."""
    try:
        # OAuth asks for a sign-in in the terminal, which a scheduled run cannot answer
        yt = YouTube(
            f"https://www.youtube.com/watch?v={video_id}",
            use_oauth=sys.stdin.isatty(),
            allow_oauth_cache=True,
        )
        title = yt.title
        description = yt.description
        channel = yt.channel_id
        views = yt.views
        upload_date = yt.publish_date.strftime("%d%m%Y") if yt.publish_date else ""

        chapters = []
        for c in yt.chapters or []:
            try:
                chapters.append({
                    "title": c.title,
                    "timestamp": str(timedelta(seconds=c.start_seconds))
                })
            except Exception as e:
                logger.error(f"⚠️ failed to extract chapter for {video_id}: {e}")

        logger.info(
            "✅ fetched: {} | title: {} | upload: {} | channel: {} | views: {}",
            video_id, title, upload_date, channel, views
        )

        return {
            "video": video_id,
            "title": clean_text(title),
            "upload_date": upload_date,
            "channel": clean_text(channel),
            "views": views,
            "description": clean_text(description),
            "chapters": clean_text(chapters),
        }

    except Exception as e:  # unavailable, private, needs a login, network error: retried next run
        logger.info("❌ failed to fetch {}: {}", video_id, e)
        return {
            "video": video_id,
            "title": "",
            "upload_date": "",
            "channel": "",
            "views": "",
            "description": "",
            "chapters": "",
        }


EMPTY = {"title": "", "upload_date": "", "channel": "", "views": "", "description": "", "chapters": ""}


def chapters_of(description):
    """The chapters YouTube makes of a description: its longest list of rising times from 0:00, at least 3 of them, as
    [{"title", "timestamp"}] like get_video_info."""
    best, now = [], []
    for line in str(description or "").splitlines():
        m = re.match(r"\W*((?:\d{1,2}:)?\d{1,2}:\d{2})\b\W*(.*)", line.strip())
        if not m:
            continue
        seconds = 0
        for part in m[1].split(":"):
            seconds = seconds * 60 + int(part)
        if seconds == 0:
            now = []
        elif not now or seconds <= now[-1][0]:
            now = []  # not from 0:00, or not rising: no list
            continue
        now.append((seconds, m[2].strip()))
        best = max(best, now, key=len)  # the first of the longest; now grows in place while it is the best
    return [{"title": t, "timestamp": str(timedelta(seconds=s))} for s, t in best] if len(best) >= 3 else []


def api_info(item):
    """The metadata fields of one video of the API's answer."""
    snippet = item["snippet"]
    # the day in US Pacific time, as pytubefix gives it
    day = datetime.fromisoformat(snippet["publishedAt"].replace("Z", "+00:00")).astimezone(
        ZoneInfo("America/Los_Angeles"))
    return {
        "video": item["id"],
        "title": clean_text(snippet["title"]),
        "upload_date": day.strftime("%d%m%Y"),
        "channel": snippet["channelId"],
        "views": to_int_safe(item.get("statistics", {}).get("viewCount")),  # 0 when the channel hides it
        "description": clean_text(snippet.get("description", "")),
        "chapters": clean_text(chapters_of(snippet.get("description"))),
    }


def fetch_api(video_ids, key, get=requests.get, wait=5):
    """{video: its metadata fields} of video_ids by the YouTube Data API, empty fields for the videos it does not know
    (private or removed). Videos of a call that failed three times are left out: they are fetched another way."""
    found = {}
    for i in range(0, len(video_ids), PER_CALL):
        ids = video_ids[i:i + PER_CALL]
        for attempt in range(3):
            try:
                answer = get(API, params={"part": "snippet,statistics", "id": ",".join(ids), "key": key}, timeout=30)
                items = answer.json()["items"] if answer.status_code == 200 else None
                problem = f"HTTP {answer.status_code}"
            except (requests.RequestException, ValueError, KeyError) as e:
                items, problem = None, type(e).__name__  # never the message: its address holds the key
            if items is not None:
                found.update({v: {"video": v, **EMPTY} for v in ids})
                found.update({item["id"]: api_info(item) for item in items})
                break
            logger.info("❌ the YouTube Data API failed: {}", problem)
            time.sleep(wait * (attempt + 1))
    return found


def api_key():
    """The YouTube Data API key of the secret file, '' without one."""
    try:
        return common.get_secrets("youtube_api_key") or ""
    except (OSError, KeyError, ValueError):
        return ""


def save(df, path=metadata_file):
    """Write df to the metadata file atomically (the weekly job pushes it); views as integers."""
    df = df.copy()
    df["views"] = df["views"].apply(to_int_safe)
    tmp = f"{path}.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def ensure_trailing_newline(path):
    """Cut a half-written last row (a run that was killed while writing it); that video is then fetched again."""
    with open(path, "rb+") as f:
        data = f.read()
        if data and not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)


def append_row(path, info):
    """Append one row to the metadata file and force it to disk."""
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerow([info.get(h, "") for h in csv_headers])
        f.flush()
        os.fsync(f.fileno())


CRITICAL_COLUMNS = ["title", "upload_date", "channel", "views"]


def update(df_map, path=metadata_file, fetch=get_video_info, fetch_many=None):
    """Fetch the metadata of the uploads of df_map that are not in the file yet, and retry those with missing values;
    returns (new videos, retries that succeeded, retries that failed again). fetch_many (a list of videos ->
    {video: fields}) is asked first, BATCH videos at a time, and fetch for each video it leaves out."""
    # all video IDs found in the mapping file, with the number of locality records each is in
    video_count = pd.Series([vid for row in df_map["videos"] for vid in parse_videos(row)]).value_counts().to_dict()
    unique_video_ids = list(video_count.keys())

    if os.path.exists(path):
        ensure_trailing_newline(path)
        existing_df = pd.read_csv(path, dtype=str)
        existing_df["id"] = existing_df["id"].astype(int)  # id must stay numeric
        last_id = existing_df["id"].max() if not existing_df.empty else 0  # before dropping: ids are never reused
        # videos no longer in the mapping (removed, or merged away) leave the file
        gone = ~existing_df["video"].astype(str).isin(video_count)
        if gone.any():
            logger.info(f"🗑️ dropping {int(gone.sum())} videos no longer in the mapping")
            existing_df = existing_df[~gone].reset_index(drop=True)
            save(existing_df, path)
        existing_ids = set(existing_df["video"].astype(str).tolist())
        logger.info(f"🗃️ found {len(existing_ids)} videos in existing metadata")

        # detect missing data
        failed_mask = existing_df[CRITICAL_COLUMNS].map(is_missing).any(axis=1)
        failed_ids = set(existing_df.loc[failed_mask, "video"].astype(str).tolist())
        logger.info(f"🔁 found {len(failed_ids)} videos with missing metadata")
    else:
        # no file: create one with the header
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, quoting=csv.QUOTE_MINIMAL, lineterminator="\n").writerow(csv_headers)
        existing_df = pd.DataFrame(columns=csv_headers)
        existing_ids, failed_ids, last_id = set(), set(), 0
        logger.info("📁 created new metadata file")

    missing_in_metadata = [vid for vid in unique_video_ids if vid not in existing_ids]
    retry_videos = list(failed_ids)
    videos_to_fetch = missing_in_metadata + retry_videos
    logger.info(f"🔍 total videos to fetch: {len(videos_to_fetch)} "
                f"({len(missing_in_metadata)} missing, {len(retry_videos)} need update)")

    now = datetime.now().strftime("%d%m%Y")
    current_id = last_id
    existing_df["video"] = existing_df["video"].astype(str)
    added = []  # rows appended to the file in this run (existing_df holds the rows that were in it before)
    new, retried_ok, retried_failed = 0, 0, 0

    row_of = {v: i for i, v in existing_df["video"].items()}
    videos_to_fetch = [str(v) for v in videos_to_fetch]
    size = BATCH if fetch_many else 1
    for start in tqdm(range(0, len(videos_to_fetch), size)):
        batch = videos_to_fetch[start:start + size]
        infos = fetch_many(batch) if fetch_many else {}
        rewrite = False
        for vid in batch:
            info = infos.get(vid) or fetch(vid)
            info["segments"] = video_count.get(vid, 1)
            info["date_updated"] = now
            if vid in row_of:  # a retry
                if any(is_missing(info.get(c)) for c in CRITICAL_COLUMNS):
                    retried_failed += 1  # keep what the row has: a failed request must not blank its fields
                    continue
                for col, val in info.items():
                    existing_df.at[row_of[vid], col] = str(val)
                rewrite = True
                retried_ok += 1
            else:  # a new video: appended at once, also when the fetch failed (the next run retries it)
                current_id += 1
                info["id"] = current_id
                info["views"] = to_int_safe(info.get("views"))
                append_row(path, info)
                added.append({h: info.get(h, "") for h in csv_headers})
                new += 1
        if rewrite:
            save(pd.concat([existing_df, pd.DataFrame(added, columns=csv_headers)], ignore_index=True), path)
        logger.info(f"💾 {start + len(batch)} of {len(videos_to_fetch)} videos done")
    return new, retried_ok, retried_failed


# -----------------------------------------------------
# main
# -----------------------------------------------------

if __name__ == "__main__":
    split_large_files.join(metadata_file)  # the file may be stored in parts
    key = api_key()
    if not key:
        logger.warning("⚠️ no youtube_api_key in the secret file: fetching with pytubefix, which YouTube soon refuses")
    result = update(pd.read_csv(common.get_configs("mapping")),
                    fetch_many=(lambda videos: fetch_api(videos, key)) if key else None)
    logger.info("✅ done: {} new, {} retries succeeded, {} retries failed again.", *result)
