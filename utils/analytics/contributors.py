"""
Who added each video to the dataset, from the mapping file it first appeared in.

Each contributor adds videos to their own mapping file: mapping.csv is Pavlo's, and mapping-NAME.csv is NAME's (for
example mapping-olena.csv is Olena's; a trailing number is ignored), except files in FILE_OWNERS (mapping-epfl*.csv:
Shadab's). Videos added to
mapping.csv in commits from the account of another contributor (ACCOUNTS, e.g., Shadab) are credited to them. A video
is credited to the file it appeared in first; when it appeared in mapping.csv and another file in the same commit, it
is credited to mapping.csv, since contributors' files are refreshed with copies of mapping.csv.

The credits are kept in video_contributors.csv (video, contributor, added_utc: the time of the commit that added
the video, file: the mapping file it first appeared in). It is the record of who added what once the history of the
mapping files is gone, so keep it when rewriting the history:
- `python -m utils.analytics.contributors` builds it from the git history (needs the full history; run once);
- update(), run by analysis.py, credits videos that are new since: from the commits of the last LOOKBACK_DAYS
  before the newest credit (as the backfill, so a video Olena added to mapping-olena.csv before it was copied to
  mapping.csv is hers), and videos found in no such commit (uncommitted, or no history: a shallow clone) from the
  mapping files as they are now, with the time of the last commit that changed the file (or the current time while it
  has uncommitted changes).

Videos others add on Pavlo's review hub go to mapping.csv in his commits: the hub's "Reviewing as" switch notes them in
video_reviewers.csv (video, contributor, added_utc; note_reviewer), pushed with the mapping, and update() credits those
of MAIN found there to that person (user, 2026-12-25).
"""

import csv
import fcntl
import glob
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import common

FILE = common.data_path("video_contributors.csv")
MAIN = "Pavlo"  # contributor of mapping.csv
REVIEWERS = ("Shadab", "Olena")  # who else reviews on the hub (its "Reviewing as" switch)
REVIEWERS_FILE = os.path.join(common.data_dir, "video_reviewers.csv")
# the GitHub accounts of REVIEWERS (GitHub's own no-reply address), author and committer of what they push from the hub
HUB_AUTHORS = {"Shadab": ("Md Shadab Alam", "88769183+Shaadalam9@users.noreply.github.com")}
# last line of such a commit's message: it also takes what others applied since the last push, so its author says
# nothing about who added its videos; those are MAIN's, but for the ones REVIEWERS_FILE notes
HUB_TRAILER = "Pushed-from: review hub"
AUTHOR = "%an <%ae>%(trailers:key=Pushed-from,separator=%x20)"  # git log format of what account_owner reads
# a bracketed, comma-separated list of 11-character YouTube video IDs, e.g. [abcdEFGH123,ZYXW-_98765]
VIDEO_LIST = re.compile(r"\[((?:[A-Za-z0-9_-]{11},?)+)\]")
VIDEO_URL = re.compile(r"(?:watch\?v=|youtu\.be/)([A-Za-z0-9_-]{11})")  # the first versions stored YouTube links
FILE_OWNERS = {"epfl": "Shadab"}  # mapping-NAME.csv files kept by another contributor
# contributors who also commit to mapping.csv from their own account: a word in the commit author's name or email
ACCOUNTS = {"shadab": "Shadab", "fayefang": "Faye", "ying.fayeda": "Faye"}
# how far before the newest credit update() reads the history: a video waits in a contributor's file until it is
# reviewed into mapping.csv
LOOKBACK_DAYS = 60


def account_owner(author: str) -> str:
    """Contributor of videos added to mapping.csv in a commit by `author` ("name <email>", with HUB_TRAILER after it
    when pushed from the hub): Pavlo unless the author is in ACCOUNTS and committed it from their own checkout."""
    if author.endswith(HUB_TRAILER):
        return MAIN
    return next((who for key, who in ACCOUNTS.items() if key in author.lower()), MAIN)


def contributor(path: str) -> str | None:
    """mapping.csv -> Pavlo, mapping-olena.csv -> Olena, mapping-epfl2.csv -> Shadab; None for other files."""
    name = os.path.basename(path)
    if name == "mapping.csv":
        return MAIN
    m = re.fullmatch(r"mapping-([A-Za-z]+?)\d*\.csv", name)
    if not m:
        return None
    who = m.group(1)
    return FILE_OWNERS.get(who.lower(), who.capitalize())


def video_ids(text: str) -> set:
    """Video IDs in lines of a mapping file."""
    ids = set(VIDEO_URL.findall(text))
    for match in VIDEO_LIST.finditer(text):
        # an 11-letter name in another list (e.g., other names of a locality) is read as an ID too: harmless, as it
        # never matches a video in the dataset, while real IDs can be letters only (e.g., Gmfidadvlbo)
        ids.update(v for v in match.group(1).split(",") if v)
    return ids


def load() -> dict:
    """video -> (contributor, added_utc, file)."""
    if not os.path.exists(FILE):
        return {}
    with open(FILE, newline="", encoding="utf-8") as f:
        return {r["video"]: (r["contributor"], r["added_utc"], r.get("file", "")) for r in csv.DictReader(f)}


def save(credits: dict) -> None:
    """Write video_contributors.csv (oldest first), atomically."""
    tmp = FILE + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "contributor", "added_utc", "file"])
        for video, (who, when, path) in sorted(credits.items(), key=lambda kv: (kv[1][1], kv[0])):
            w.writerow([video, who, when, path])
    os.replace(tmp, FILE)


def reviewers() -> dict:
    """video -> who added it on the review hub, of the videos REVIEWERS added there."""
    if not os.path.exists(REVIEWERS_FILE):
        return {}
    with open(REVIEWERS_FILE, newline="", encoding="utf-8") as f:
        return {r["video"]: r["contributor"] for r in csv.DictReader(f)}


def note_reviewer(video: str, who: str) -> None:
    """Note that a video new to the mapping was added by who, one of REVIEWERS; the first note of a video stays."""
    if who not in REVIEWERS:
        raise ValueError(f"no reviewer {who}")
    os.makedirs(os.path.dirname(REVIEWERS_FILE), exist_ok=True)
    with open(REVIEWERS_FILE, "a+", newline="", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)  # several review pages note at once
        f.seek(0)
        rows = list(csv.DictReader(f))
        if any(r["video"] == video for r in rows):
            return
        w = csv.writer(f, lineterminator="\n")
        if not rows:
            f.truncate(0)
            w.writerow(["video", "contributor", "added_utc"])
        w.writerow([video, who, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")])


def backfill_from_git(since: str | None = None, only: set | None = None) -> dict:
    """Credit every video in the history of the mapping files (commits after `since` only, and videos in `only`) to the
    file it first appeared in. Reads the history as a stream: commits that replace a whole mapping file have diffs of
    several MB."""
    proc = subprocess.Popen(
        ["git", "log", "--reverse", "--date-order", "-p", "--unified=0", "--no-color",
         f"--format=@@COMMIT %ct {AUTHOR}", *([f"--since={since}"] if since else []),
         "--", "mapping.csv", "mapping-*.csv"],
        cwd=common.root_dir, stdout=subprocess.PIPE, text=True, errors="replace")
    credits: dict = {}
    added: dict = {}  # (contributor, file) -> new video IDs in the current commit
    stamp, who, owner, path = None, None, MAIN, None

    def flush():
        # mapping.csv first: a video added to it and to a contributor's copy in the same commit is a copy; videos added
        # to mapping.csv go to the owner of the commit's account (Pavlo unless in ACCOUNTS)
        for w, f in sorted(added, key=lambda k: k[0] != MAIN):
            for video in added[(w, f)] - credits.keys():
                if only is None or video in only:
                    credits[video] = (owner if w == MAIN else w, stamp, f)
        added.clear()

    for line in proc.stdout:
        if line.startswith("@@COMMIT "):
            flush()
            _, timestamp, author = line.rstrip("\n").split(" ", 2)
            stamp = datetime.fromtimestamp(int(timestamp), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            owner = account_owner(author)
        elif line.startswith("diff --git "):
            path = line.rstrip("\n").split(" b/", 1)[-1]
            who = contributor(path)
        elif who and line.startswith("+") and not line.startswith("+++"):
            ids = video_ids(line)
            if ids:
                added.setdefault((who, path), set()).update(ids)
    flush()
    if proc.wait():  # a failed git log would otherwise save an empty record over video_contributors.csv
        raise RuntimeError(f"git log failed (exit code {proc.returncode}); video_contributors.csv not changed")
    return credits


def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=common.root_dir, capture_output=True, text=True).stdout.strip()


def _author_of_mapping() -> str:
    """Who added the latest changes to mapping.csv: the local git user while it has uncommitted changes, else the
    author of the last commit that changed it (also in a shallow clone, as in the GitHub Action)."""
    if _git("status", "--porcelain", "--", "mapping.csv"):
        return f"{_git('config', 'user.name')} <{_git('config', 'user.email')}>"
    return _git("log", "-1", f"--format={AUTHOR}", "--", "mapping.csv")


def _added_time(path: str) -> str:
    """When the videos new in a mapping file were added: the time of the last commit that changed it, or now while
    it has uncommitted changes (or no commit: a file not in git)."""
    name = os.path.relpath(path, common.root_dir)
    if not _git("status", "--porcelain", "--", name):
        stamp = _git("log", "-1", "--format=%ct", "--", name)
        if stamp:
            return datetime.fromtimestamp(int(stamp), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def update() -> dict:
    """Credit videos not in video_contributors.csv yet, from the mapping files as they are now, and save. Returns
    video -> (contributor, added_utc, file)."""
    credits = load()
    files = {path: contributor(path) for path in glob.glob(os.path.join(common.root_dir, "mapping*.csv"))}
    current = []  # (contributor, file name, time it was added, video IDs)
    for path, who in files.items():
        if who:
            with open(path, encoding="utf-8", errors="replace") as f:
                current.append((who, os.path.basename(path), _added_time(path), video_ids(f.read())))
    new_ids = set().union(*(ids for *_, ids in current)) - credits.keys()
    if new_ids and credits and _git("rev-parse", "--is-shallow-repository") == "false":
        newest = datetime.strptime(max(when for _, when, _ in credits.values()), "%Y-%m-%dT%H:%M:%SZ")
        since = (newest - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
        credits.update(backfill_from_git(since, new_ids))
    owner = account_owner(_author_of_mapping())
    for who, name, when, ids in sorted(current, key=lambda c: c[0] != MAIN):  # in mapping.csv and a copy: credited
        for video in ids - credits.keys():                                    # for mapping.csv
            credits[video] = (owner if who == MAIN else who, when, name)
    noted = {video: who for video, who in reviewers().items() if video in credits and credits[video][0] == MAIN}
    for video, who in noted.items():
        credits[video] = (who, *credits[video][1:])
    if new_ids or noted or not os.path.exists(FILE):
        save(credits)
    return credits


if __name__ == "__main__":
    shallow = subprocess.run(["git", "rev-parse", "--is-shallow-repository"], cwd=common.root_dir,
                             capture_output=True, text=True).stdout.strip()
    if shallow == "true":
        sys.exit("The repository has no full history (shallow clone): run `git fetch --unshallow` first.")
    assert contributor("mapping.csv") == "Pavlo" and contributor("x/mapping-olena.csv") == "Olena"
    assert contributor("mapping-epfl2.csv") == "Shadab" and contributor("mapping_remaining.csv") is None
    assert account_owner("MD SHADAB ALAM <88769183+Shaadalam9@users.noreply.github.com>") == "Shadab"
    assert account_owner("Pavlo Bazilinskyy <pavlo.bazilinskyy@gmail.com>") == "Pavlo"
    assert account_owner("FayeFang-creator <ying.fayeda@gmail.com>") == "Faye"
    assert account_owner(f"Md Shadab Alam <a@b.c>{HUB_TRAILER}") == "Pavlo"
    assert contributor("mapping-faye.csv") == "Faye" and video_ids("x,https://www.youtube.com/watch?v=G1I_PlmL_YA,0") \
        == {"G1I_PlmL_YA"}
    assert video_ids("1,A,[abcdEFGH123,ZYXW-_98765],[Gmfidadvlbo],[UC20vyRWEaC2GIS8DkmeRQaA]") == {
        "abcdEFGH123", "ZYXW-_98765", "Gmfidadvlbo"}
    credits = backfill_from_git()
    save(credits)
    counts: dict = {}
    for who, *_ in credits.values():
        counts[who] = counts.get(who, 0) + 1
    print(f"{len(credits):,} videos credited:", ", ".join(f"{w} {n:,}" for w, n in sorted(counts.items(),
                                                                                          key=lambda kv: -kv[1])))
