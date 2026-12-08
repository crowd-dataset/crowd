#!/usr/bin/env python3
"""Read the exact frame rate of videos from the file server, for apply_cuts.py --rates on a machine without the videos.

The videos are on lin4080's drives, which the file server (config "ftp_server", login in the secret file) serves as
v/{alias}/files/{video_id}.mp4. ffprobe on this machine reads only the header of each video over HTTP: nothing is
downloaded and nothing runs on lin4080 (it only stores and serves videos). The rate is the stream's r_frame_rate, the
same exact rate video_timing.clip_fps reads from a local file (e.g. 30000/1001 or 29807/1000).

    python -m tools.fetch_rates [--videos-from CSV ...] [--video ID ...] [--out FILE] [--workers N]

The video ids come from --video and from the video_id column of each --videos-from CSV (default
_output/skipped_no_rate.csv, the sources apply_cuts.py skipped for want of a rate). Results are added to --out
(default _output/rates.csv: video_id, fps, duration, alias); videos already in it with a rate are not read again.
Videos not found on the server, or whose header could not be read, are listed at the end and left out of the file.

apply_cuts.py calls fetch() itself for the videos it cuts that are not on this machine, so running this by hand is
only needed to read rates ahead of time (e.g. for a list of videos) or after a run with --no-fetch-rates.
"""
import argparse
import base64
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # top folder: common, ...
os.chdir(sys.path[0])  # config, secret and _output are relative to the top folder
import common  # noqa: E402
sys.path.insert(0, os.path.join(sys.path[0], "utils", "core"))
import video_timing  # noqa: E402

# Folders of the file server, most videos first; a 404 on one moves on to the next.
ALIASES = ("tue4", "tue5", "tue3", "tue2", "tuecoco")
# The server is slow under load and the downloader shares it: few readers at a time, and retries.
DEFAULT_WORKERS = 3
RETRY_PAUSES_SECONDS = (5, 15, 45)
FIELDS = ["video_id", "fps", "duration", "alias"]


def _auth_header():
    raw = f"{common.get_secrets('ftp_username')}:{common.get_secrets('ftp_password')}".encode()
    return "Authorization: Basic " + base64.b64encode(raw).decode()


def _status(url, header):
    """HTTP status of a HEAD request ('000' when the server did not answer)."""
    out = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-I", "--max-time", "60",
                          "-H", header, url], capture_output=True, text=True).stdout.strip()
    return out or "000"


def _probe(url, header):
    """(r_frame_rate text, duration or None, error text) of the video's first video stream, read from its header."""
    p = subprocess.run([video_timing._ffprobe(), "-v", "error", "-headers", header + "\r\n",
                        "-rw_timeout", "120000000", "-select_streams", "v:0",
                        "-show_entries", "stream=r_frame_rate:format=duration", "-of", "default=nw=1", url],
                       capture_output=True, text=True)
    kv = dict(x.split("=", 1) for x in p.stdout.splitlines() if "=" in x)
    duration = kv.get("duration")
    try:
        duration = float(duration)
    except (TypeError, ValueError):
        duration = None
    return kv.get("r_frame_rate", ""), duration, p.stderr.strip()[-200:]


def read_rate(video_id, base, header, aliases=ALIASES):
    """dict(video_id, fps, duration, alias); fps None (and a 'problem') when not found or not readable."""
    for alias in aliases:
        url = f"{base}v/{alias}/files/{video_id}.mp4"
        status = "000"
        for pause in (0,) + RETRY_PAUSES_SECONDS:
            time.sleep(pause)
            status = _status(url, header)
            if status != "000" and not status.startswith("5"):
                break
        if status == "404":
            continue
        if status != "200":
            return {"video_id": video_id, "fps": None, "alias": alias, "problem": f"server answered {status}"}
        err = ""
        for pause in (0,) + RETRY_PAUSES_SECONDS:
            time.sleep(pause)
            rate, duration, err = _probe(url, header)
            if video_timing.parse_rate(rate):
                return {"video_id": video_id, "fps": rate, "duration": duration, "alias": alias}
        return {"video_id": video_id, "fps": None, "alias": alias, "problem": f"header not readable: {err}"}
    return {"video_id": video_id, "fps": None, "alias": None, "problem": "not on the file server"}


def load_known(path):
    """video_id -> row of an earlier --out file (only rows with a rate)."""
    if not Path(path).is_file():
        return {}
    with open(path, newline="") as f:
        return {r["video_id"]: r for r in csv.DictReader(f) if video_timing.parse_rate(r.get("fps") or "")}


def write_rates(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".part")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for video_id in sorted(rows):
            w.writerow({**rows[video_id], "duration": rows[video_id].get("duration") or ""})
    tmp.replace(path)


def wanted_videos(csv_paths, ids):
    videos = set(ids or [])
    for path in csv_paths:
        if not Path(path).is_file():
            print(f"{path}: not found, skipped")
            continue
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if "video_id" not in (reader.fieldnames or []):
                sys.exit(f"{path} has no video_id column")
            videos |= {r["video_id"].strip() for r in reader if r["video_id"].strip()}
    return videos


def fetch(videos, out="_output/rates.csv", workers=DEFAULT_WORKERS, log=print):
    """Read the rates of `videos` not yet in `out` from the file server and add them to `out`.
    Returns (video_id -> row of every video in `out`, list of rows of videos without a rate)."""
    known = load_known(out)
    todo = sorted(v for v in set(videos) if v not in known)
    log(f"{len(set(videos))} videos, {len(set(videos)) - len(todo)} already in {out}, {len(todo)} to read "
        f"from the file server")
    problems = []
    if not todo:
        return known, problems

    base = str(common.get_configs("ftp_server")).rstrip("/") + "/"
    header = _auth_header()
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for n, row in enumerate(pool.map(lambda v: read_rate(v, base, header), todo), 1):
            if row["fps"]:
                known[row["video_id"]] = row
                write_rates(out, known)  # after each video, so a stopped run keeps what it read
            else:
                problems.append(row)
            if n % 25 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)} read, {len(problems)} without a rate")

    log(f"{len(todo) - len(problems)} rates added to {out} ({len(known)} in all)")
    for row in problems:
        log(f"  no rate: {row['video_id']} ({row['problem']})")
    return known, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--videos-from", nargs="*", default=None,
                        help="CSV files with a video_id column (default _output/skipped_no_rate.csv)")
    parser.add_argument("--video", nargs="*", default=[], help="video ids")
    parser.add_argument("--out", default="_output/rates.csv", help="rates file to add to (default %(default)s)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="videos read at a time (default 3)")
    args = parser.parse_args()

    if args.videos_from is not None:
        sources = args.videos_from
    else:
        sources = [] if args.video else ["_output/skipped_no_rate.csv"]
    videos = wanted_videos(sources, args.video)
    fetch(videos, args.out, args.workers)


if __name__ == "__main__":
    main()
