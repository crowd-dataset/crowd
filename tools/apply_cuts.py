#!/usr/bin/env python3
"""Apply the confirmed cuts of cut_times.csv to the mapping and to the detection files (step 3 of the review of cuts).

A candidate marked "yes" in cut_times.csv at time t splits its segment in the mapping into a part that ends at
floor(t) and a part that starts at ceil(t), so one to two seconds around the cut are dropped. Parts shorter than
MIN_SEGMENT_LENGTH_SEC are discarded. The detection CSV of the segment is split at the same frames, with frame
numbers restarted at 1.

Frame k of a detection CSV is at segment_start + (k - 1) / F in the upload (from the first frame at or after
segment_start), where F is the exact nominal rate of the upload's video stream (r_frame_rate, e.g. 30000/1001 or
29807/1000; utils/core/video_timing.py): main.py trims each segment with MoviePy 1.0.3, whose ffmpeg pipe passes the
upload's frames on one per 1/F. F is read from the original video (not OpenCV's average rate, e.g. 29.997 for a
variable-rate upload, not MoviePy's printed rate, rounded to 29.81 for 29.807, and not the integer in the file name)
and checked against the highest frame-count of the CSV. Without the video, F is read from the file server (below).

    python -m tools.apply_cuts [--videos FOLDER ...] [--bbox FOLDER ...] [--rates FILE] [--no-fetch-rates]
                               [--allow-guessed-rate]

A source is split only with the exact rate: from its video (--videos, or the config's "videos"), from --rates (CSV
video_id,fps[,duration]), or, for a video not on this machine, from the file server: ffprobe here reads only the
header of the video over HTTPS (tools/fetch_rates.py; nothing is downloaded and nothing runs on lin4080), kept in
_output/rates.csv so each video is read once (--no-fetch-rates to skip). A source with no exact rate from any of these
is skipped and listed in _output/skipped_no_rate.csv. Detection files that still cover more than their
segment (made before the cut was applied, or added after an earlier run) are split too, into the mapping's segments
inside them (_output/late_files_log.csv), so running this again after new files arrive cuts those as well; a
segment that already has its own file keeps it.

Writes _output/mapping_split.csv, the split detection files in _output/bbox_split/ and logs; copy them back by hand
and delete the source files listed in _output/source_csvs_to_remove.csv. The folders of the videos and of the detection
files are the "videos" and (the bbox of) the "data" of the config unless the options give others (any number).
"""
import argparse
import math
import os
import shutil
from pathlib import Path

import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # top folder: common, logmod, ...
os.chdir(sys.path[0])  # files such as mapping.csv are opened relative to the top folder
import common  # noqa: E402
sys.path.insert(0, os.path.join(sys.path[0], "utils", "core"))
import video_timing  # noqa: E402


# =========================
# FILES AND FOLDERS
# =========================

MAPPING_CSV = Path(common.get_configs("mapping"))
CUT_TIMES_CSV = Path("cut_times.csv")

# folders of the detection files: the data folders of the config, each also with its bbox subfolder
CSV_INPUT_DIRS = [Path(d).expanduser() for d in common.get_configs("data")]

OUTPUT_MAPPING_CSV = Path("_output/mapping_split.csv")
OUTPUT_LOG_CSV = Path("_output/mapping_split_log.csv")
UNMATCHED_CUTS_LOG_CSV = Path("_output/unmatched_cuts_log.csv")

CSV_OUTPUT_DIR = Path("_output/bbox_split")
CSV_SPLIT_LOG_CSV = Path("_output/csv_split_log.csv")
SOURCE_CSVS_TO_REMOVE_CSV = Path("_output/source_csvs_to_remove.csv")
SKIPPED_NO_RATE_CSV = Path("_output/skipped_no_rate.csv")
LATE_FILES_LOG_CSV = Path("_output/late_files_log.csv")

# Folders holding the original {video_id}.mp4 files. Used to read the true
# (unrounded) frame rate, e.g. 29.97 instead of the rounded 30 that appears
# in the CSV file name.
VIDEO_DIRS = [Path(d).expanduser() for d in common.get_configs("videos")]

OVERWRITE_OUTPUTS = True

USE_ONLY_YES_ROWS = True

MIN_SEGMENT_LENGTH_SEC = 1
# two answers this close to each other in a video are about the same cut
SAME_CUT_SEC = 0.5

CSV_CHUNKSIZE = 500_000

# The fps in the CSV file name is an integer (int() of OpenCV's rate when the
# segment was processed, so 29 for 29.97), but frame-count follows F, the
# exact rate of the upload (see the docstring). Using another rate
# moves the split point by (rate error) x (seconds into the segment), so F is
# resolved per segment:
#   1. read from the original video file (VIDEO_DIRS, video_timing.clip_fps),
#      if the file is there and the CSV's highest frame-count
#      does not contradict it;
#   2. otherwise inferred from the highest frame-count in the source CSV
#      (the clip has about duration x F frames);
#   3. otherwise inferred from the cut timestamps, when they all lie on the
#      frame grid of only one candidate rate (unreliable for variable-rate
#      uploads, hence last).
# Candidates for 2 and 3 are the file name's integer n and n + 1, each also at
# the 1000/1001 (NTSC) rate. If none of these works, the file name's rate is
# used and the segment is flagged "filename_unverified" in the CSV split log
# (skipped unless --allow-guessed-rate, see EXACT_FPS_SOURCES).
# Split only with the exact rate (from the video or --rates). A guessed rate (frame count, cut times, file name) is
# right only for the common rates and put whole files seconds off on 2026-12-06 (29.807 split as 30); such sources are
# skipped and listed in _output/skipped_no_rate.csv unless --allow-guessed-rate.
EXACT_FPS_SOURCES = {"video", "rates_file"}
ALLOW_GUESSED_FPS = False
FRAME_GRID_TOLERANCE = 0.05
FRAME_COUNT_TOLERANCE = 2

# The paper states that mapping.csv keeps the manually selected segment
# end_time, while the processed pseudo-label CSVs are generated using
# end_time - 1 second. Keep this True to make split CSVs follow the same
# convention as the released CROWD files.
APPLY_PAPER_ENDPOINT_ADJUSTMENT_TO_CSV = True
PROCESSED_ENDPOINT_OFFSET_SEC = 1

# Force split CSV outputs to the per-segment pseudo-label schema described
# in the paper. Extra source columns are dropped; missing required columns
# raise an error.
FORCE_PAPER_CSV_SCHEMA = True

PAPER_CSV_COLUMNS = [
    "yolo-id",
    "x-center",
    "y-center",
    "width",
    "height",
    "unique-id",
    "confidence",
    "frame-count",
]


# =========================
# MAPPING COLUMNS
# =========================

NESTED_COLUMNS = [
    "time_of_day",
    "start_time",
    "end_time",
]

FLAT_COLUMNS = [
    "videos",
    "vehicle_type",
    "upload_date",
    "channel",
]


# =========================
# BASIC HELPERS
# =========================

def floor_time(value):
    return int(math.floor(float(value)))


def ceil_time(value):
    return int(math.ceil(float(value)))


def normalise_time_key(value):
    return round(float(value), 3)


def format_number(value):
    value = float(value)

    if math.isclose(value, round(value), abs_tol=1e-9):
        return str(int(round(value)))

    return str(value)


def parse_csv_file_name(csv_file):
    """
    Expected:
    {video_id}_{segment_start_time}_{fps}.csv

    Example:
    -0fvEC1AZRU_16619_30.csv
    """
    stem = Path(str(csv_file)).stem
    parts = stem.rsplit("_", 2)

    if len(parts) != 3:
        return None, None, None, None

    video_id = parts[0]

    try:
        segment_start_time = float(parts[1])
    except ValueError:
        return None, None, None, None

    fps_token = parts[2]

    try:
        fps = float(fps_token)
    except ValueError:
        return None, None, None, None

    if fps <= 0 or not math.isfinite(fps):
        return None, None, None, None

    return video_id, segment_start_time, fps, fps_token


def make_csv_name(video_id, segment_start_time, fps_token):
    return f"{video_id}_{int(segment_start_time)}_{fps_token}.csv"


def get_processed_csv_end_time(segment_start, segment_end):
    """
    Return the endpoint used for the detection/tracking CSV.

    The mapping keeps the manually selected end_time. The paper describes
    the actual processed CSV/video endpoint as end_time - 1 second, with a
    safeguard that leaves the endpoint unchanged if the adjusted interval
    would be non-positive.
    """
    segment_start = int(segment_start)
    segment_end = int(segment_end)

    if not APPLY_PAPER_ENDPOINT_ADJUSTMENT_TO_CSV:
        return segment_end

    adjusted_end = segment_end - int(PROCESSED_ENDPOINT_OFFSET_SEC)

    if adjusted_end <= segment_start:
        return segment_end

    return adjusted_end


def get_frame_bounds_for_processed_csv(segment_start, segment_end, original_start, fps):
    """
    Convert a mapping segment into source CSV frame-count bounds.

    Source and output CSV frame-count values are segment-local and 1-based.
    For a segment starting at t_start, frame 1 is the upload's first frame at or after t_start.
    """
    processed_end = get_processed_csv_end_time(
        segment_start=segment_start,
        segment_end=segment_end,
    )

    # the upload frame a MoviePy clip starts with: the first at or after its start, or (no seek, start x r at most
    # 100) the one at or before it (video_timing.first_frame_at)
    origin = video_timing.first_frame_at(int(original_start), fps)
    start_offset_frames = video_timing.first_frame_at(int(segment_start), fps) - origin
    end_offset_frames = video_timing.first_frame_at(processed_end, fps) - origin

    return {
        "processed_end": processed_end,
        "start_offset_frames": start_offset_frames,
        "first_old_frame": start_offset_frames + 1,
        "last_old_frame": end_offset_frames,
    }


def validate_paper_csv_columns(csv_path, columns):
    missing_columns = [
        column
        for column in PAPER_CSV_COLUMNS
        if column not in columns
    ]

    if missing_columns:
        raise ValueError(
            f"{csv_path} is missing required paper CSV column(s): "
            f"{missing_columns}"
        )


# =========================
# TRUE FPS RESOLUTION
# =========================

_video_info_cache = {}

# video_id -> (r, duration or None) from --rates: exact rates read elsewhere (e.g. from the file server's headers), for
# a run where the videos are not on this machine
RATES = {}


def load_rates(path):
    """--rates file: CSV with columns video_id, fps (exact, e.g. 29.807 or 30000/1001), optional duration; or the JSON
    {video_id: [fps, duration, ...]} that real/changed_splits.py writes."""
    path = Path(path)
    rates = {}
    if path.suffix == ".json":
        import json
        for video_id, value in json.loads(path.read_text()).items():
            if value and value[0]:
                rates[video_id] = (float(value[0]), float(value[1]) if len(value) > 1 and value[1] else None)
        return rates
    for row in pd.read_csv(path, dtype=str, keep_default_na=False).itertuples(index=False):
        fps = video_timing.parse_rate(str(row.fps))
        if fps:
            duration = getattr(row, "duration", None)
            rates[str(row.video_id)] = (fps, float(duration) if duration not in (None, "", "nan") else None)
    return rates


# Exact rates read from the file server (tools/fetch_rates.py) are kept here, read at the start of every run and
# added to when a video to cut is not on this machine, so each video is read from the server only once.
RATES_CACHE_CSV = Path("_output/rates.csv")


def local_video(video_id):
    """True if {video_id}.mp4 is in one of the video folders."""
    return any((Path(d) / f"{video_id}.mp4").is_file() for d in VIDEO_DIRS)


def fetch_missing_rates(split_plans, csv_index):
    """Read from the file server the exact rate of each video this run cuts that is neither on this machine nor in
    RATES (tools/fetch_rates.py: ffprobe here reads only the video's header over HTTPS, nothing runs on lin4080), and
    add them to RATES and RATES_CACHE_CSV. Videos the server does not have stay without a rate (skipped as before)."""
    from tools import fetch_rates
    videos = {plan["video_id"] for key, plan in split_plans.items() if csv_index.get(key)}
    missing = sorted(v for v in videos if v not in RATES and not local_video(v))
    if not missing:
        return
    print(f"Exact rates of {len(missing)} videos not on this machine: reading them from the file server")
    fetch_rates.fetch(missing, RATES_CACHE_CSV)
    RATES.update({v: r for v, r in load_rates(RATES_CACHE_CSV).items() if v in missing})
    for video_id in missing:  # looked up before (plans_from_files) without a rate
        _video_info_cache.pop(video_id, None)


def ntsc_fps(rounded_fps):
    return float(rounded_fps) * 1000.0 / 1001.0


def candidate_fps(name_fps):
    """Rates the clip may have had, from the file name's rate n: n and n + 1 (the name is int() of OpenCV's rate, so
    29 for 29.97), each also at the 1000/1001 rate. A non-integer name is taken as it is."""
    name_fps = float(name_fps)
    if name_fps != int(name_fps):
        return [name_fps]
    out = []
    for n in (int(name_fps), int(name_fps) + 1):
        out += [float(n), ntsc_fps(n)]
    return out


def is_plausible_fps(true_fps, name_fps):
    return -1.0 <= float(true_fps) - float(name_fps) <= 2.0


def probe_video_info(video_id):
    """(r, duration) of {video_id}.mp4, or None if no file. r is the exact nominal rate of the video stream
    (video_timing.clip_fps, e.g. 29807/1000): the frames of a detection file follow each other every 1/r in the upload.
    MoviePy's printed rate is rounded (29.81) and drifts a frame every few minutes, so it is not used."""
    if video_id in _video_info_cache:
        return _video_info_cache[video_id]

    if video_id in RATES:
        _video_info_cache[video_id] = RATES[video_id]
        return RATES[video_id]

    info = None

    for video_dir in VIDEO_DIRS:
        video_path = Path(video_dir) / f"{video_id}.mp4"

        if not video_path.is_file():
            continue

        try:
            from moviepy.video.io.ffmpeg_reader import ffmpeg_parse_infos

            fps = float(video_timing.clip_fps(str(video_path)))
            duration = float(ffmpeg_parse_infos(str(video_path)).get("duration") or 0.0)
        except Exception as error:
            print(f"  could not read fps from {video_path}: {error}")
            continue

        if fps > 0 and math.isfinite(fps):
            info = (fps, duration if duration > 0 and math.isfinite(duration) else None)
            break

    if info is not None:  # no rate is not kept: the rate may still come from the file server (fetch_missing_rates)
        _video_info_cache[video_id] = info
    return info


def clip_duration(original_start, original_end, video_duration=None):
    """Length of the trimmed clip: to end_time - 1 (get_processed_csv_end_time), and, as in trim_video, at most to a
    second before the end of the file."""
    start = int(original_start)
    end = get_processed_csv_end_time(original_start, original_end)
    if video_duration:
        end = min(end, max(video_duration - 1, start + 1))
    return end - start


def expected_frames(duration, fps):
    """Frames MoviePy writes for a clip (one per 1/fps from 0 to the duration)."""
    return math.ceil(duration * fps - 1e-6)


def is_on_frame_grid(offset_sec, fps):
    frames = float(offset_sec) * float(fps)
    return abs(frames - round(frames)) <= FRAME_GRID_TOLERANCE


def infer_fps_from_cut_times(cut_times, original_start, name_fps):
    """
    Cut timestamps are frame times of the upload, e.g. 230.13 s after the
    segment start is frame 6897 at 29.97 fps but not a whole frame at 30 fps.
    Return the candidate that every cut agrees with, or None if ambiguous.
    """
    offsets = [float(t) - float(original_start) for t in cut_times]

    if not offsets:
        return None

    matching = [
        fps
        for fps in candidate_fps(name_fps)
        if all(is_on_frame_grid(offset, fps) for offset in offsets)
    ]

    if len(matching) == 1:
        return matching[0]

    return None


def read_max_frame_count(csv_path):
    max_frame = None

    for chunk in pd.read_csv(csv_path, usecols=["frame-count"], chunksize=CSV_CHUNKSIZE):
        value = pd.to_numeric(chunk["frame-count"], errors="coerce").max()

        if pd.notna(value) and (max_frame is None or value > max_frame):
            max_frame = float(value)

    return max_frame


def contradicts_frame_count(max_frame, duration, fps):
    """True if the CSV has a frame beyond the clip's last frame at this rate (frames without detections at the end
    can only make the highest frame-count lower, never higher)."""
    return max_frame is not None and max_frame > expected_frames(duration, fps) + FRAME_COUNT_TOLERANCE


def infer_fps_from_frame_count(max_frame, duration, name_fps):
    """
    The source CSV covers the whole clip, so its highest frame-count is at
    most about duration * F, and equal to it when the last frames have
    detections. Return the only candidate rate whose frame total the highest
    frame-count reaches without exceeding, or None if inconclusive.
    """
    if max_frame is None or duration <= 0:
        return None

    matching = [
        fps
        for fps in candidate_fps(name_fps)
        if abs(max_frame - expected_frames(duration, fps)) <= FRAME_COUNT_TOLERANCE
    ]

    if len(matching) == 1:
        return matching[0]

    return None


def resolve_true_fps(plan, csv_info):
    """Return (fps, source) for the frame arithmetic of one source CSV."""
    name_fps = float(csv_info["fps"])
    max_frame = read_max_frame_count(csv_info["path"])

    video_info = probe_video_info(plan["video_id"])

    if video_info is not None:
        video_fps, video_duration = video_info
        duration = clip_duration(plan["original_start"], plan["original_end"], video_duration)

        if not is_plausible_fps(video_fps, name_fps):
            print(
                f"  video fps {video_fps:.3f} does not match file name fps "
                f"{csv_info['fps_token']}; ignoring video"
            )
        # A file can run past its segment's end in the mapping: it was made before the segment was shortened, cut
        # or had its start moved (the rows past the end are dropped when it is split). Only more frames than the
        # rest of the video means a wrong rate. The clip has duration x MoviePy's printed rate frames (29.81 for
        # r = 29.807), a few more on a long clip.
        elif contradicts_frame_count(max_frame, max(duration, (video_duration or 0) - int(plan["original_start"])),
                                     max(video_fps, round(video_fps, 2))):
            room = max(duration, (video_duration or 0) - int(plan["original_start"]))
            print(
                f"  video fps {video_fps:.3f} gives {expected_frames(room, video_fps)} frames to the end of the "
                f"video, but the CSV has frame {int(max_frame)}; ignoring video"
            )
        else:
            return video_fps, ("rates_file" if plan["video_id"] in RATES else "video")

    duration = clip_duration(plan["original_start"], plan["original_end"])

    count_fps = infer_fps_from_frame_count(max_frame, duration, name_fps)

    if count_fps is not None:
        return count_fps, "csv_frame_count"

    grid_fps = infer_fps_from_cut_times(
        cut_times=plan["cut_times"],
        original_start=plan["original_start"],
        name_fps=name_fps,
    )

    if grid_fps is not None and not contradicts_frame_count(max_frame, duration, grid_fps):
        return grid_fps, "cut_times"

    return name_fps, "filename_unverified"


# =========================
# LIST PARSING AND FORMATTING
# =========================

def parse_flat_list(value):
    text = str(value).strip()

    if text == "" or text.lower() == "nan":
        return []

    if not text.startswith("[") or not text.endswith("]"):
        raise ValueError(f"Expected flat list, got: {text[:100]}")

    inner = text[1:-1].strip()

    if inner == "":
        return []

    return [item.strip() for item in inner.split(",")]


def parse_number_token(token):
    token = str(token).strip()

    if token == "":
        return None

    value = float(token)

    if math.isclose(value, round(value), abs_tol=1e-9):
        return int(round(value))

    return value


def parse_nested_number_list(value):
    """
    Parses:
    [[0,6639,9696],[25],[100,500]]
    """
    text = str(value).strip()

    if text == "" or text.lower() == "nan":
        return []

    if text == "[]":
        return []

    if not text.startswith("[") or not text.endswith("]"):
        raise ValueError(f"Expected nested list, got: {text[:100]}")

    result = []
    current_group = []
    token = ""
    inside_group = False

    for char in text[1:-1]:
        if char == "[":
            inside_group = True
            current_group = []
            token = ""

        elif char == "]":
            if token.strip() != "":
                current_group.append(parse_number_token(token))

            result.append(current_group)
            current_group = []
            token = ""
            inside_group = False

        elif char == ",":
            if inside_group:
                if token.strip() != "":
                    current_group.append(parse_number_token(token))
                    token = ""

        else:
            if inside_group:
                token += char

    return result


def format_flat_list(values):
    return "[" + ",".join(str(value) for value in values) + "]"


def format_nested_number_list(values):
    groups = []

    for group in values:
        group_text = "[" + ",".join(format_number(value) for value in group) + "]"
        groups.append(group_text)

    return "[" + ",".join(groups) + "]"


def parse_mapping_row(row):
    parsed = {}

    for column in FLAT_COLUMNS:
        parsed[column] = parse_flat_list(row[column])

    for column in NESTED_COLUMNS:
        parsed[column] = parse_nested_number_list(row[column])

    return parsed


def validate_mapping_lists(row_index, parsed):
    videos = parsed["videos"]
    expected_len = len(videos)

    for column_name in [
        "time_of_day",
        "start_time",
        "end_time",
        "vehicle_type",
        "upload_date",
        "channel",
    ]:
        values = parsed[column_name]

        if len(values) != expected_len:
            raise ValueError(
                f"Row {row_index}: videos has length {expected_len}, "
                f"but {column_name} has length {len(values)}"
            )

    for video_index in range(expected_len):
        video_id = videos[video_index]

        start_len = len(parsed["start_time"][video_index])
        end_len = len(parsed["end_time"][video_index])
        tod_len = len(parsed["time_of_day"][video_index])

        if start_len != end_len or start_len != tod_len:
            raise ValueError(
                f"Row {row_index}, video {video_id}: "
                f"start_time length={start_len}, "
                f"end_time length={end_len}, "
                f"time_of_day length={tod_len}"
            )


# =========================
# CUT LOADING
# =========================

def load_yes_cuts(cut_times_csv):
    df = pd.read_csv(cut_times_csv, dtype={"csv_file": str})

    required_columns = ["csv_file", "absolute_time_sec"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(f"cut_times.csv is missing required column: {column}")

    if USE_ONLY_YES_ROWS:
        if "is_correct" not in df.columns:
            raise ValueError(
                "USE_ONLY_YES_ROWS=True, but cut_times.csv has no is_correct column."
            )

        df = df[
            df["is_correct"]
            .astype(str)
            .str.strip()
            .str.lower()
            .eq("yes")
        ].copy()

    cuts_by_segment = {}

    for _, row in df.iterrows():
        csv_file = str(row["csv_file"])
        raw_cut_time = float(row["absolute_time_sec"])

        video_id, segment_start_time, fps, fps_token = parse_csv_file_name(csv_file)

        if video_id is None:
            print(f"Skipping malformed csv_file: {csv_file}")
            continue

        key = (
            video_id,
            normalise_time_key(segment_start_time),
        )

        cuts_by_segment.setdefault(key, []).append({
            "csv_file": csv_file,
            "raw_cut_time": raw_cut_time,
            "reviewed_at": str(row.get("reviewed_at", "")),
            "previous_end_time": floor_time(raw_cut_time),
            "next_start_time": ceil_time(raw_cut_time),
        })

    for key in cuts_by_segment:
        deduped = {}

        for item in cuts_by_segment[key]:
            dedupe_key = (
                item["previous_end_time"],
                item["next_start_time"],
            )
            deduped[dedupe_key] = item

        cuts_by_segment[key] = sorted(
            deduped.values(),
            key=lambda item: item["raw_cut_time"],
        )

    return cuts_by_segment


def load_later_no_times(cut_times_csv):
    """Times answered "no" per video, with the time of the answer: {video_id: [(cut time, reviewed_at), ...]}."""
    df = pd.read_csv(cut_times_csv, dtype=str, keep_default_na=False)
    times = {}
    if "is_correct" not in df.columns or "reviewed_at" not in df.columns:
        return times
    for _, row in df[df["is_correct"].str.strip().str.lower().eq("no")].iterrows():
        video_id = parse_csv_file_name(row["csv_file"])[0]
        if video_id is not None:
            times.setdefault(video_id, []).append((float(row["absolute_time_sec"]), row["reviewed_at"]))
    return times


def cuts_from_other_starts(cuts_by_video, no_times, video_id, segment_start, segment_end):
    """
    Cuts inside a segment that were reviewed on a clip of the same video with another start: the segment's start has
    changed since (trimmed, or split at another cut), so the start in the name of the clip no longer finds it.
    A cut that a later answer calls "no" (within SAME_CUT_SEC) is left out.
    """
    return [
        cut for key, cut in cuts_by_video.get(video_id, [])
        if key[1] != normalise_time_key(segment_start) and segment_start < cut["raw_cut_time"] < segment_end
        and not any(abs(t - cut["raw_cut_time"]) <= SAME_CUT_SEC and at > cut["reviewed_at"]
                    for t, at in no_times.get(video_id, []))
    ]


def get_valid_cuts_for_segment(cuts, segment_start, segment_end):
    valid_cuts = []

    for item in cuts:
        next_start = int(item["next_start_time"])

        # A cut inside the first second (e.g. 43.5 in a segment starting at
        # 43) is kept: make_split_segments drops the empty piece before it
        # and the segment then starts at ceil(cut).
        if float(item["raw_cut_time"]) <= segment_start:
            continue

        # A cut inside the last second lies after the processed CSV
        # endpoint (end_time - 1), so it is already excluded.
        if next_start >= segment_end:
            continue

        valid_cuts.append(item)

    return valid_cuts


def make_split_segments(segment_start, segment_end, valid_cuts):
    """
    For a fractional cut:
    previous end = floor(cut)
    next start   = ceil(cut)

    Example:
    original segment: 43 to 200
    cuts: 143.533, 154.367

    mapping output:
    43 to 143
    144 to 154
    155 to 200

    The split mapping keeps these end_time values. When writing the
    pseudo-label CSVs, each segment uses the paper's processed endpoint
    convention: CSV endpoint = mapping end_time - 1 second, unless that
    would make the processed interval non-positive.
    """
    segment_start = int(segment_start)
    segment_end = int(segment_end)

    segments = []

    current_start = segment_start

    for cut in valid_cuts:
        previous_end = int(cut["previous_end_time"])
        next_start = int(cut["next_start_time"])

        if previous_end - current_start >= MIN_SEGMENT_LENGTH_SEC:
            segments.append({
                "start": current_start,
                "end": previous_end,
            })

        current_start = next_start

    if segment_end - current_start >= MIN_SEGMENT_LENGTH_SEC:
        segments.append({
            "start": current_start,
            "end": segment_end,
        })

    return segments


# =========================
# MAPPING SPLITTING
# =========================

def register_split_plan(split_plans, key, video_id, original_start, original_end, segments, cut_times):
    plan = {
        "video_id": video_id,
        "original_start": int(original_start),
        "original_end": int(original_end),
        "segments": segments,
        "cut_times": list(cut_times),
    }

    if key not in split_plans:
        split_plans[key] = plan
        return

    old_segments = split_plans[key]["segments"]

    if old_segments != segments:
        print(f"Warning: duplicate split plan differs for {key}")


def split_mapping_and_build_plans(mapping_csv, cut_times_csv):
    mapping_df = pd.read_csv(
        mapping_csv,
        dtype=str,
        keep_default_na=False,
    )

    cuts_by_segment = load_yes_cuts(cut_times_csv)
    cuts_by_video = {}
    for cut_key, items in cuts_by_segment.items():
        cuts_by_video.setdefault(cut_key[0], []).extend((cut_key, item) for item in items)
    no_times = load_later_no_times(cut_times_csv)
    moved_cuts = 0

    split_plans = {}
    split_logs = []
    used_cut_keys = set()

    for row_index, row in mapping_df.iterrows():
        parsed = parse_mapping_row(row)
        validate_mapping_lists(row_index, parsed)

        videos = parsed["videos"]
        start_time = parsed["start_time"]
        end_time = parsed["end_time"]
        time_of_day = parsed["time_of_day"]

        for video_index, video_id in enumerate(videos):
            new_start_list = []
            new_end_list = []
            new_time_of_day_list = []

            for segment_index in range(len(start_time[video_index])):
                segment_start = int(start_time[video_index][segment_index])
                segment_end = int(end_time[video_index][segment_index])
                time_of_day_value = time_of_day[video_index][segment_index]

                key = (
                    video_id,
                    normalise_time_key(segment_start),
                )

                candidate_cuts = cuts_by_segment.get(key, [])
                other_cuts = cuts_from_other_starts(cuts_by_video, no_times, video_id, segment_start, segment_end)
                if other_cuts:
                    moved_cuts += len(get_valid_cuts_for_segment(other_cuts, segment_start, segment_end))
                    by_second = {cut["previous_end_time"]: cut for cut in other_cuts + candidate_cuts}
                    candidate_cuts = sorted(by_second.values(), key=lambda cut: cut["raw_cut_time"])

                valid_cuts = get_valid_cuts_for_segment(
                    cuts=candidate_cuts,
                    segment_start=segment_start,
                    segment_end=segment_end,
                )

                if not valid_cuts:
                    new_start_list.append(segment_start)
                    new_end_list.append(segment_end)
                    new_time_of_day_list.append(time_of_day_value)
                    continue

                segments = make_split_segments(
                    segment_start=segment_start,
                    segment_end=segment_end,
                    valid_cuts=valid_cuts,
                )

                for segment in segments:
                    new_start_list.append(segment["start"])
                    new_end_list.append(segment["end"])
                    new_time_of_day_list.append(time_of_day_value)

                register_split_plan(
                    split_plans=split_plans,
                    key=key,
                    video_id=video_id,
                    original_start=segment_start,
                    original_end=segment_end,
                    segments=segments,
                    cut_times=[cut["raw_cut_time"] for cut in valid_cuts],
                )

                used_cut_keys.add(key)

                for cut in valid_cuts:
                    split_logs.append({
                        "mapping_row_index": row_index,
                        "locality": row.get("locality", ""),
                        "country": row.get("country", ""),
                        "video_id": video_id,
                        "csv_file": cut["csv_file"],
                        "original_start_time": segment_start,
                        "original_end_time": segment_end,
                        "raw_cut_time": cut["raw_cut_time"],
                        "previous_end_time": cut["previous_end_time"],
                        "next_start_time": cut["next_start_time"],
                    })

            start_time[video_index] = new_start_list
            end_time[video_index] = new_end_list
            time_of_day[video_index] = new_time_of_day_list

        mapping_df.at[row_index, "videos"] = format_flat_list(parsed["videos"])
        mapping_df.at[row_index, "vehicle_type"] = format_flat_list(parsed["vehicle_type"])
        mapping_df.at[row_index, "upload_date"] = format_flat_list(parsed["upload_date"])
        mapping_df.at[row_index, "channel"] = format_flat_list(parsed["channel"])

        mapping_df.at[row_index, "start_time"] = format_nested_number_list(parsed["start_time"])
        mapping_df.at[row_index, "end_time"] = format_nested_number_list(parsed["end_time"])
        mapping_df.at[row_index, "time_of_day"] = format_nested_number_list(parsed["time_of_day"])

    OUTPUT_MAPPING_CSV.parent.mkdir(parents=True, exist_ok=True)
    mapping_df.to_csv(OUTPUT_MAPPING_CSV, index=False)

    log_df = pd.DataFrame(
        split_logs,
        columns=[
            "mapping_row_index",
            "locality",
            "country",
            "video_id",
            "csv_file",
            "original_start_time",
            "original_end_time",
            "raw_cut_time",
            "previous_end_time",
            "next_start_time",
        ],
    )

    OUTPUT_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    log_df.to_csv(OUTPUT_LOG_CSV, index=False)

    all_cut_keys = set(cuts_by_segment.keys())
    unused_cut_keys = all_cut_keys - used_cut_keys

    print(f"Input mapping rows: {len(mapping_df)}")
    print(f"Verified cut segment keys: {len(all_cut_keys)}")
    print(f"Matched and split segment keys: {len(used_cut_keys)}")
    print(f"Unmatched cut segment keys: {len(unused_cut_keys)}")
    print(f"Total split cuts applied: {len(split_logs)}")
    print(f"Of these, found by their time in a segment whose start has changed: {moved_cuts}")
    print(f"Saved updated mapping: {OUTPUT_MAPPING_CSV}")
    print(f"Saved mapping split log: {OUTPUT_LOG_CSV}")

    unmatched_cut_rows = []

    for video_id, segment_start_time in sorted(unused_cut_keys):
        unmatched_cut_rows.append({
            "video_id": video_id,
            "segment_start_time": format_number(segment_start_time),
            "cut_key": f"{video_id}_{format_number(segment_start_time)}",
        })

    unmatched_cut_df = pd.DataFrame(
        unmatched_cut_rows,
        columns=[
            "video_id",
            "segment_start_time",
            "cut_key",
        ],
    )

    UNMATCHED_CUTS_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    unmatched_cut_df.to_csv(UNMATCHED_CUTS_LOG_CSV, index=False)
    print(f"Saved unmatched cuts log: {UNMATCHED_CUTS_LOG_CSV}")

    if unused_cut_keys:
        print()
        print(f"Unmatched cuts, all {len(unused_cut_keys)}:")

        for row in unmatched_cut_rows:
            print(f"  {row['cut_key']}")

    return split_plans


# =========================
# CSV SPLITTING
# =========================

def build_csv_index(csv_input_dirs):
    """Index the detection files of all folders (and of their bbox subfolders) by video and segment start."""
    csv_index = {}

    csv_paths = sorted(
        (p for d in csv_input_dirs for folder in (Path(d), Path(d) / "bbox") if folder.is_dir()
         for p in folder.glob("*.csv")),
        key=lambda path: path.name,
    )

    for csv_path in csv_paths:
        video_id, segment_start_time, fps, fps_token = parse_csv_file_name(csv_path.name)

        if video_id is None:
            continue

        key = (
            video_id,
            normalise_time_key(segment_start_time),
        )

        csv_index.setdefault(key, []).append({
            "path": csv_path,
            "video_id": video_id,
            "segment_start_time": segment_start_time,
            "fps": fps,
            "fps_token": fps_token,
        })

    return csv_index


def last_frame_count(csv_path):
    """frame-count of the last row (rows are in frame order), from the end of the file only; None if empty."""
    with open(csv_path, "rb") as handle:
        header = handle.readline().decode("utf-8", "replace").strip().split(",")
        if "frame-count" not in header:
            return None
        column = header.index("frame-count")
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - 65536))
        lines = [x for x in handle.read().decode("utf-8", "replace").splitlines() if x.strip()]
    for line in reversed(lines[1:] if size <= 65536 else lines):
        fields = line.split(",")
        if len(fields) == len(header):
            try:
                return float(fields[column])
            except ValueError:
                return None
    return None


def mapping_segments_by_video(mapping_csv):
    """video_id -> sorted [(start, end)] of a mapping file."""
    segments = {}
    for _, row in pd.read_csv(mapping_csv, dtype=str, keep_default_na=False).iterrows():
        parsed = parse_mapping_row(row)
        for video_index, video_id in enumerate(parsed["videos"]):
            for start, end in zip(parsed["start_time"][video_index], parsed["end_time"][video_index]):
                segments.setdefault(video_id, []).append((int(start), int(end)))
    return {video_id: sorted(set(items)) for video_id, items in segments.items()}


def plans_from_files(csv_index, segments_by_video, video_ids, split_plans):
    """
    Plans for detection files that still cover more than their mapping segment: files made for a segment before it
    was cut (a run that started before the cut was applied, or a file added after apply_cuts ran), which no plan of
    this run splits because the mapping is already cut. Such a file is split into the mapping segments inside it;
    a segment that already has its own file keeps it. Only videos with verified cuts are looked at.
    A file covers frames 1..its last frame-count; its segment's clip has
    first_frame_at(end - 1) - first_frame_at(start) frames. More than a second beyond that and it is cut.
    """
    plans = {}
    late_logs = []
    for (video_id, start_key), infos in sorted(csv_index.items()):
        if video_id not in video_ids or (video_id, start_key) in split_plans:
            continue
        info = infos[0]
        start = int(info["segment_start_time"])
        segments = segments_by_video.get(video_id, [])
        rate_info = probe_video_info(video_id)
        fps = rate_info[0] if rate_info else float(info["fps"])
        last = last_frame_count(info["path"])
        if last is None:
            continue
        origin = video_timing.first_frame_at(start, fps)
        own = [seg for seg in segments if seg[0] == start]
        own_frames = ""
        if own:
            own_frames = video_timing.first_frame_at(get_processed_csv_end_time(*own[0]), fps) - origin
            if last <= own_frames + fps:
                continue  # the file matches its segment
        inside = [seg for seg in segments
                  if seg[0] >= start and video_timing.first_frame_at(seg[0], fps) - origin < last]
        if not inside:
            continue
        keep = [seg for seg in inside
                if seg[0] == start or (video_id, normalise_time_key(seg[0])) not in csv_index]
        late_logs.append({"csv_file": info["path"].name, "video_id": video_id, "last_frame_count": int(last),
                          "segment_frames": own_frames, "segments_inside": len(inside),
                          "segments_written": len(keep), "own_segment": bool(own)})
        plans[(video_id, start_key)] = {
            "video_id": video_id,
            "original_start": start,
            "original_end": max(end for _, end in inside),
            "segments": [{"start": s0, "end": e0} for s0, e0 in keep],
            "cut_times": [],
            "from": "late_file",
        }
    pd.DataFrame(late_logs, columns=["csv_file", "video_id", "last_frame_count", "segment_frames", "segments_inside",
                                     "segments_written", "own_segment"]).to_csv(LATE_FILES_LOG_CSV, index=False)
    print(f"Files still covering more than their segment (cut too): {len(plans)} -> {LATE_FILES_LOG_CSV}")
    return plans


def prepare_csv_output_folder():
    if OVERWRITE_OUTPUTS and CSV_OUTPUT_DIR.exists():
        shutil.rmtree(CSV_OUTPUT_DIR)

    CSV_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_output_segment_path(video_id, segment_start, fps_token):
    csv_name = make_csv_name(
        video_id=video_id,
        segment_start_time=segment_start,
        fps_token=fps_token,
    )

    return CSV_OUTPUT_DIR / csv_name


def initialise_empty_csv(output_path, columns):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(columns=columns).to_csv(
        output_path,
        index=False,
    )


def split_one_csv_file(plan, csv_info, fps, fps_source):
    original_path = csv_info["path"]
    video_id = csv_info["video_id"]
    fps = float(fps)
    fps_token = csv_info["fps_token"]

    original_start = int(plan["original_start"])
    segments = plan["segments"]

    output_paths = []

    for segment in segments:
        output_path = get_output_segment_path(
            video_id=video_id,
            segment_start=segment["start"],
            fps_token=fps_token,
        )

        output_paths.append(output_path)

        if output_path.exists():
            output_path.unlink()

    wrote_header = {
        str(path): False
        for path in output_paths
    }

    detected_columns = None
    output_columns = None

    written_counts = {
        str(path): 0
        for path in output_paths
    }

    segment_frame_bounds = []

    for segment in segments:
        bounds = get_frame_bounds_for_processed_csv(
            segment_start=segment["start"],
            segment_end=segment["end"],
            original_start=original_start,
            fps=fps,
        )
        segment_frame_bounds.append(bounds)

    for chunk in pd.read_csv(original_path, chunksize=CSV_CHUNKSIZE):
        if detected_columns is None:
            detected_columns = list(chunk.columns)
            validate_paper_csv_columns(
                csv_path=original_path,
                columns=detected_columns,
            )

            if FORCE_PAPER_CSV_SCHEMA:
                output_columns = PAPER_CSV_COLUMNS
            else:
                output_columns = detected_columns

        original_frame_count = pd.to_numeric(
            chunk["frame-count"],
            errors="coerce",
        )

        for segment, output_path, bounds in zip(segments, output_paths, segment_frame_bounds):
            first_old_frame = int(bounds["first_old_frame"])
            last_old_frame = int(bounds["last_old_frame"])
            start_offset_frames = int(bounds["start_offset_frames"])

            mask = (
                original_frame_count.notna()
                & (original_frame_count >= first_old_frame)
                & (original_frame_count <= last_old_frame)
            )

            if not mask.any():
                continue

            part = chunk.loc[mask].copy()

            part["frame-count"] = (
                original_frame_count.loc[mask].astype(float)
                - start_offset_frames
            ).round().astype(int)

            if FORCE_PAPER_CSV_SCHEMA:
                part = part[PAPER_CSV_COLUMNS]

            part.to_csv(
                output_path,
                mode="a",
                header=not wrote_header[str(output_path)],
                index=False,
            )

            wrote_header[str(output_path)] = True
            written_counts[str(output_path)] += len(part)

    if detected_columns is None:
        detected_columns = []
        output_columns = PAPER_CSV_COLUMNS if FORCE_PAPER_CSV_SCHEMA else []

    for output_path in output_paths:
        if not wrote_header[str(output_path)]:
            initialise_empty_csv(
                output_path=output_path,
                columns=output_columns,
            )

    csv_logs = []

    for segment, output_path, bounds in zip(segments, output_paths, segment_frame_bounds):
        csv_logs.append({
            "source_csv": original_path.name,
            "output_csv": output_path.name,
            "video_id": video_id,
            "segment_start": int(segment["start"]),
            "segment_end": int(segment["end"]),
            "csv_processed_end": int(bounds["processed_end"]),
            "fps": fps_token,
            "fps_used": round(fps, 6),
            "fps_source": fps_source,
            "first_old_frame": int(bounds["first_old_frame"]),
            "last_old_frame": int(bounds["last_old_frame"]),
            "rows_written": written_counts[str(output_path)],
        })

    return csv_logs


def split_csv_files(split_plans, csv_index=None):
    prepare_csv_output_folder()

    if csv_index is None:
        csv_index = build_csv_index(CSV_INPUT_DIRS)

    all_csv_logs = []
    source_csvs_to_remove = []
    fps_source_counts = {}
    skipped_no_rate = []

    print(f"CSV segments to split: {len(split_plans)}")
    print(f"Writing only split CSV files into: {CSV_OUTPUT_DIR}")

    for index, (key, plan) in enumerate(sorted(split_plans.items()), start=1):
        matches = csv_index.get(key, [])

        if not matches:
            print(f"[{index}/{len(split_plans)}] Missing source CSV for {key}")
            continue

        if len(matches) > 1:
            print(f"[{index}/{len(split_plans)}] Multiple CSVs found for {key}; using first")

        csv_info = matches[0]

        fps, fps_source = resolve_true_fps(plan, csv_info)
        fps_source_counts[fps_source] = fps_source_counts.get(fps_source, 0) + 1

        print(
            f"[{index}/{len(split_plans)}] Splitting {csv_info['path'].name} "
            f"(fps {fps:.3f}, from {fps_source})"
        )

        if fps_source not in EXACT_FPS_SOURCES and not ALLOW_GUESSED_FPS:
            print("  skipped: no exact rate (not on the file server either; give its video or its rate)")
            skipped_no_rate.append({"source_csv": csv_info["path"].name, "video_id": plan["video_id"],
                                    "guessed_fps": round(fps, 6), "guessed_from": fps_source,
                                    "plan_from": plan.get("from", "cut")})
            continue

        csv_logs = split_one_csv_file(
            plan=plan,
            csv_info=csv_info,
            fps=fps,
            fps_source=fps_source,
        )

        all_csv_logs.extend(csv_logs)

        # The split files replace the source CSV. If no split file has the
        # source name (the first piece was dropped), the source must be
        # deleted by hand when the split files are copied back.
        output_names = {log["output_csv"] for log in csv_logs}

        if csv_info["path"].name not in output_names:
            source_csvs_to_remove.append({
                "source_csv": csv_info["path"].name,
                "source_path": str(csv_info["path"]),
                "replaced_by": ";".join(sorted(output_names)),
            })

        print(f"  created {len(csv_logs)} split CSV files")

    csv_log_df = pd.DataFrame(
        all_csv_logs,
        columns=[
            "source_csv",
            "output_csv",
            "video_id",
            "segment_start",
            "segment_end",
            "csv_processed_end",
            "fps",
            "fps_used",
            "fps_source",
            "first_old_frame",
            "last_old_frame",
            "rows_written",
        ],
    )

    CSV_SPLIT_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    csv_log_df.to_csv(CSV_SPLIT_LOG_CSV, index=False)

    remove_df = pd.DataFrame(
        source_csvs_to_remove,
        columns=["source_csv", "source_path", "replaced_by"],
    )
    SOURCE_CSVS_TO_REMOVE_CSV.parent.mkdir(parents=True, exist_ok=True)
    remove_df.to_csv(SOURCE_CSVS_TO_REMOVE_CSV, index=False)

    pd.DataFrame(skipped_no_rate, columns=["source_csv", "video_id", "guessed_fps", "guessed_from", "plan_from"]
                 ).to_csv(SKIPPED_NO_RATE_CSV, index=False)
    print(f"Sources skipped for want of an exact rate: {len(skipped_no_rate)} -> {SKIPPED_NO_RATE_CSV}")
    print(f"fps source counts: {fps_source_counts}")
    print(f"Saved split CSV folder: {CSV_OUTPUT_DIR}")
    print(f"Saved CSV split log: {CSV_SPLIT_LOG_CSV}")
    print(
        f"Source CSVs with no same-name replacement (delete these when "
        f"copying split files back): {len(remove_df)} -> {SOURCE_CSVS_TO_REMOVE_CSV}"
    )


# =========================
# MAIN
# =========================

def main():
    global VIDEO_DIRS, CSV_INPUT_DIRS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--videos", nargs="+", help="folders with {video_id}.mp4, instead of the config")
    parser.add_argument("--bbox", nargs="+", help="folders with the detection files, instead of the config data")
    parser.add_argument("--rates", help="exact frame rates per video (CSV video_id,fps[,duration] or rates.json), "
                                        "for videos not on this machine")
    parser.add_argument("--no-fetch-rates", action="store_true",
                        help="do not read missing rates from the file server (those sources are then skipped)")
    parser.add_argument("--allow-guessed-rate", action="store_true",
                        help="also split sources whose rate is only guessed (frame count, cut times, file name)")
    args = parser.parse_args()
    global ALLOW_GUESSED_FPS
    ALLOW_GUESSED_FPS = args.allow_guessed_rate
    if RATES_CACHE_CSV.is_file():
        RATES.update(load_rates(RATES_CACHE_CSV))
        print(f"Exact rates read from the file server earlier ({RATES_CACHE_CSV}): {len(RATES)} videos")
    if args.rates:
        RATES.update(load_rates(args.rates))
        print(f"Exact rates from {args.rates}: {len(RATES)} videos")
    if args.videos:
        VIDEO_DIRS = [Path(d).expanduser() for d in args.videos]
    if args.bbox:
        CSV_INPUT_DIRS = [Path(d).expanduser() for d in args.bbox]

    split_plans = split_mapping_and_build_plans(
        mapping_csv=MAPPING_CSV,
        cut_times_csv=CUT_TIMES_CSV,
    )

    csv_index = build_csv_index(CSV_INPUT_DIRS)
    cut_videos = {video_id for video_id, _ in load_yes_cuts(CUT_TIMES_CSV)}
    split_plans.update(plans_from_files(csv_index, mapping_segments_by_video(OUTPUT_MAPPING_CSV), cut_videos,
                                        split_plans))
    if not args.no_fetch_rates:
        fetch_missing_rates(split_plans, csv_index)
    split_csv_files(split_plans, csv_index)

    print()
    print("Done.")
    print(f"New mapping file: {OUTPUT_MAPPING_CSV}")
    print(f"New split CSV folder: {CSV_OUTPUT_DIR}")


if __name__ == "__main__":
    main()
