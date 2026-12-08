"""
Re-cut detection files that an earlier apply_cuts run split at the wrong frames.

Before 2026-12-08 apply_cuts took the frame rate of a source CSV from OpenCV, the frame count, the cut times or the
file name, and rounded the frame offset of each part. Frame k of a detection file is the upload's frame k - 1 after
the first one at or after the segment start, frames following each other every 1/r, r the exact rate of the upload
(utils/core/video_timing.py). A wrong rate puts every part after the first seconds off (2026-12-06: qtUG2hX2YYo,
r = 29.807 split as 30, part 480 s started 3.1 s late).

For each source CSV of a split log (apply_cuts' _output/csv_split_log.csv) this rebuilds the source's rows, from the
source if it still exists (--originals), otherwise from its parts (each part's frame k is old frame first_old_frame +
k - 1, exactly as the log says), and cuts them again with r (--rates) and video_timing.first_frame_at. Frames that fell
into the gap of a cut (the second or so apply_cuts drops) are not in the parts: a part that needs more than
EDGE_FRAMES of them is shortened to the whole seconds it has frames for (or, for a hole inside it, cut there into
two), and its segment in the mapping with it (mapping_changes.csv, one row per new segment); up to EDGE_FRAMES
missing frames are left without rows.

Nothing is changed in place. Writes into --out:
  bbox/                 the re-cut files (only those whose rows differ from the current file)
  plan.csv              per part: old file, new file, old and new segment, shift, rows, status
  mapping_changes.csv   segments to shorten (or drop) in mapping.csv: video_id, old_start, old_end, new_start, new_end

    python -m tools.repair_splits --log LOG.csv --rates rates.json --parts DIR [--originals DIR] --mapping mapping.csv
                                  --out DIR

Status per part: unchanged (same rows), recut (same name and segment, other rows), shortened (segment and maybe the
name change), split (a hole inside: two or more segments), dropped (under 2 s left), mapping_changed (the segment is not in the mapping any more: left alone),
part_changed (the part file is not the one the log wrote: its whole source is left alone), left (--leave), gone
(no such part file any more), no_rate. A log whose rows_written is 0 is not checked against the row count.
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import apply_cuts as ac  # noqa: E402  (also puts utils/core on the path)
import video_timing  # noqa: E402

MIN_SECONDS = 2  # a shortened part with less than this is dropped
EDGE_FRAMES = 3  # up to this many frames missing at an edge are left empty instead of shortening by a second
ALL = 10 ** 12


def rows_empty():
    return pd.DataFrame(columns=ac.PAPER_CSV_COLUMNS + ["old"])


def frame_of(time_s, fps):
    return video_timing.first_frame_at(time_s, fps)


def read_csv(path):
    df = pd.read_csv(path)
    for column in ac.PAPER_CSV_COLUMNS:
        if column not in df.columns:
            raise ValueError(f"{path} lacks column {column}")
    return df[ac.PAPER_CSV_COLUMNS]


def rebuild_source(source, parts, parts_dir, originals_dir, leave=()):
    """(rows with column 'old' = frame-count in the source, covered [(first, last)] old frames) or (None, reason).
    Parts that are gone or in `leave` are not used: their frames count as missing."""
    original = Path(originals_dir) / source if originals_dir else None
    if original is not None and original.is_file():
        df = read_csv(original)
        df["old"] = df["frame-count"].astype(int)
        return df, [(1, ALL)]
    pieces, covered = [], []
    for part in parts.itertuples(index=False):
        path = Path(parts_dir) / part.output_csv
        if not path.is_file() or part.output_csv in leave:
            continue
        df = read_csv(path)
        if int(part.rows_written) and len(df) != int(part.rows_written):
            return None, f"part {part.output_csv} has {len(df)} rows, the log wrote {part.rows_written}"
        df["old"] = df["frame-count"].astype(int) + int(part.first_old_frame) - 1
        pieces.append(df)
        covered.append((int(part.first_old_frame), int(part.last_old_frame)))
    if not pieces:
        return None, "no part left"
    pieces = [p for p in pieces if len(p)]
    if not pieces:
        return rows_empty(), sorted(covered)
    return pd.concat(pieces, ignore_index=True), sorted(covered)


def cover_pieces(first, last, covered):
    """The parts of old frames [first, last] that the rows cover, as [(lo, hi)]: covered intervals closer than
    EDGE_FRAMES are joined, and a piece within EDGE_FRAMES of an edge is stretched to it (those frames just have no
    rows). More than one piece means a hole (the gap of an old cut) inside the segment: it is cut there too."""
    joined = []
    for lo, hi in sorted(covered):
        if joined and lo - joined[-1][1] - 1 <= EDGE_FRAMES:
            joined[-1] = (joined[-1][0], max(joined[-1][1], hi))
        else:
            joined.append((lo, hi))
    pieces = [(max(first, lo), min(last, hi)) for lo, hi in joined if max(first, lo) <= min(last, hi)]
    if pieces and pieces[0][0] - first <= EDGE_FRAMES:
        pieces[0] = (first, pieces[0][1])
    if pieces and last - pieces[-1][1] <= EDGE_FRAMES:
        pieces[-1] = (pieces[-1][0], last)
    return pieces


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", required=True)
    parser.add_argument("--rates", required=True)
    parser.add_argument("--parts", required=True)
    parser.add_argument("--originals")
    parser.add_argument("--mapping", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--leave", help="text file of part names to leave alone (e.g. made again by YOLO since)")
    args = parser.parse_args()
    leave = set(Path(args.leave).read_text().split()) if args.leave else set()

    out = Path(args.out)
    (out / "bbox").mkdir(parents=True, exist_ok=True)
    rates = ac.load_rates(args.rates)
    segments = {v: set(s) for v, s in ac.mapping_segments_by_video(args.mapping).items()}
    log = pd.read_csv(args.log)
    plan, changes = [], []

    for source, parts in log.groupby("source_csv", sort=True):
        video_id, origin_start, _, token = ac.parse_csv_file_name(source)
        origin_start = int(origin_start)
        base = {"source_csv": source, "video_id": video_id}
        if video_id not in rates:
            plan += [{**base, "old_file": p.output_csv, "status": "no_rate"} for p in parts.itertuples()]
            continue
        fps = rates[video_id][0]
        rows, covered = rebuild_source(source, parts, args.parts, args.originals, leave)
        if rows is None:
            plan += [{**base, "old_file": p.output_csv, "status": "part_changed", "note": covered}
                     for p in parts.itertuples()]
            continue
        origin = frame_of(origin_start, fps)
        for part in parts.itertuples(index=False):
            start, end = int(part.segment_start), int(part.segment_end)
            entry = {**base, "old_file": part.output_csv, "old_start": start, "old_end": end,
                     "fps_used": part.fps_used, "fps_source": part.fps_source, "rate": round(fps, 6),
                     "rows_old": int(part.rows_written)}
            if part.output_csv in leave:
                plan.append({**entry, "status": "left"})
                continue
            if not (Path(args.parts) / part.output_csv).is_file():
                plan.append({**entry, "status": "gone"})
                continue
            if (start, end) not in segments.get(video_id, set()):
                plan.append({**entry, "status": "mapping_changed"})
                continue
            first = frame_of(start, fps) - origin + 1
            last = frame_of(ac.get_processed_csv_end_time(start, end), fps) - origin
            entry["shift_frames"] = first - int(part.first_old_frame)
            entry["shift_s"] = round(entry["shift_frames"] / fps, 3)
            pieces = cover_pieces(first, last, covered)
            processed_end = ac.get_processed_csv_end_time(start, end)
            segments_new = []
            for lo, hi in pieces:
                new_start = start
                while frame_of(new_start, fps) - origin + 1 < lo:
                    new_start += 1
                if hi == last:
                    new_end = end
                else:
                    pe = processed_end
                    while pe > new_start and frame_of(pe, fps) - origin > hi:
                        pe -= 1
                    new_end = pe + 1
                if new_end - new_start >= MIN_SECONDS:
                    segments_new.append((new_start, new_end))
            if not segments_new:
                plan.append({**entry, "new_start": "", "new_end": "", "status": "dropped"})
                changes.append({"video_id": video_id, "old_start": start, "old_end": end, "new_start": "",
                                "new_end": ""})
                continue
            kind = "recut" if segments_new == [(start, end)] else ("shortened" if len(segments_new) == 1 else "split")
            for new_start, new_end in segments_new:
                first = frame_of(new_start, fps) - origin + 1
                last_new = frame_of(ac.get_processed_csv_end_time(new_start, new_end), fps) - origin
                new = rows[(rows["old"] >= first) & (rows["old"] <= last_new)].copy()
                new["frame-count"] = new["old"] - (first - 1)
                new = new[ac.PAPER_CSV_COLUMNS].sort_values("frame-count", kind="stable").reset_index(drop=True)
                new_file = ac.make_csv_name(video_id, new_start, token)
                current_path = Path(args.parts) / part.output_csv
                same = (kind == "recut" and new_file == part.output_csv and current_path.is_file()
                        and read_csv(current_path).reset_index(drop=True).equals(new))
                status = "unchanged" if same else kind
                if status != "unchanged":
                    new.to_csv(out / "bbox" / new_file, index=False)
                if status in ("shortened", "split"):
                    changes.append({"video_id": video_id, "old_start": start, "old_end": end,
                                    "new_start": new_start, "new_end": new_end})
                plan.append({**entry, "new_file": new_file, "new_start": new_start, "new_end": new_end,
                             "rows_new": len(new), "status": status})

    columns = ["source_csv", "video_id", "old_file", "new_file", "old_start", "old_end", "new_start", "new_end",
               "fps_used", "fps_source", "rate", "shift_frames", "shift_s", "rows_old", "rows_new", "status", "note"]
    plan_df = pd.DataFrame(plan).reindex(columns=columns)
    plan_df.to_csv(out / "plan.csv", index=False)
    pd.DataFrame(changes, columns=["video_id", "old_start", "old_end", "new_start", "new_end"]).to_csv(
        out / "mapping_changes.csv", index=False)
    print(plan_df.status.value_counts().to_string())
    moved = plan_df[plan_df.status.isin(["recut", "shortened", "split"])]
    if len(moved):
        print("shift at the start (frames), parts that change:",
              moved.shift_frames.abs().describe()[["count", "50%", "max"]].round(1).to_dict())
    print(f"mapping segments to change: {len(changes)}; written to {out}")


if __name__ == "__main__":
    main()
