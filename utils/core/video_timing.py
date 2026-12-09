"""Where a frame of a CROWD detection file is in the upload, and reading the upload's frames by time.

A detection file ``{video}_{start}_{fps}.csv`` was made by YOLO on a clip that the CROWD pipeline
(pedestrians-in-youtube, ``helper_script.trim_video``) cut with MoviePy 1.0.3. MoviePy does not resample: its ffmpeg
pipe passes the upload's frames on, one per 1/r (r = the stream's nominal rate, ``r_frame_rate``, e.g. 30000/1001 or
29807/1000; a gap in a variable-rate upload is filled as ffmpeg's constant-rate conversion fills it), starting with the
first frame at or after the segment start. So frame k of the file is (about) the frame at

    segment_start + (k - 1) / r

Two exceptions, each at most one frame (found by crowd-jaywalking, 2026-12-09; modelled from MoviePy 1.0.3's reader and
ffmpeg 7.1's fftools/ffmpeg_filter.c video_sync_process and checked against MoviePy's own clips of synthetic uploads):

1. MoviePy seeks only when the first frame is more than 100 frames into the upload (get_frame: pos > self.pos + 100).
   A segment whose start x r is at most 100 (1 to 3 s at 30000/1001) is read from the upload's start instead and
   begins at frame int(start x r), the frame at or BEFORE the start (``first_frame_at``).
2. Where frames are missing (variable rate), ffmpeg repeats the frame before the gap only in the first
   round(gap + e - 0.6) slots of the gap (none for a one-frame gap), and shows the frame after the gap in the rest;
   e is where the frames fall between two slots of the clip's own clock (``FrameReader`` does this). This matches
   MoviePy on short gaps; on a long gap (12 frames, crowd-city's test) MoviePy kept the frame before in every slot,
   so the last slot of a gap can be one frame off. Not pursued further (Shadab, 2026-12-09: one frame at a gap's
   edge does not matter for the analyses).

Not OpenCV's ``CAP_PROP_FPS`` (an average for a variable-rate upload: 29.9 for r = 30), not MoviePy's printed rate
(rounded: 29.81 for 29807/1000, which drifts a frame every ~5 min), not the integer in the file name; and not seeking
by frame number (``CAP_PROP_POS_FRAMES`` lands on a nearby frame). ``clip_fps`` gives r, ``detection_time``/
``detection_frame`` convert, ``first_frame_at`` gives the upload frame a clip starts with, and
``FrameReader.frame_at(t, segment_start)`` reads frame k of a file from the frames' own timestamps.

This file lives in pedestrians-in-youtube (crowd-dataset/crowd) only; other projects import it from a checkout of it.
"""
from __future__ import annotations

import functools
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

NTSC = 1000.0 / 1001.0


def _ffmpeg() -> str:
    try:  # the binary MoviePy itself uses, when installed
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg") or "ffmpeg"


def _rate(line: str, unit: str) -> Optional[float]:
    """The number before `unit` ("tbr" or "fps") in ffmpeg's stream line, read as MoviePy 1.0.3 reads it."""
    match = re.search("( [0-9]*.| )[0-9]* " + unit, line)
    if not match:
        return None
    text = line[match.start():match.end()].split(" ")[1]
    return float(text.replace("k", "")) * 1000 if "k" in text else float(text)


def _ffprobe() -> str:
    ff = _ffmpeg()
    probe = Path(ff).with_name(Path(ff).name.replace("ffmpeg", "ffprobe"))
    return str(probe) if probe.is_file() else (shutil.which("ffprobe") or "ffprobe")


def parse_rate(text: str) -> Optional[float]:
    """'30000/1001' or '29.97' -> float, None for 0/0 or nonsense."""
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            return float(num) / float(den) if float(den) else None
        return float(text) or None
    except ValueError:
        return None


@functools.lru_cache(maxsize=4096)
def clip_fps(video_path: str | Path) -> float:
    """r: the nominal rate of the upload's video stream (ffprobe's r_frame_rate, exact), the rate at which the frames
    of the clip YOLO read follow each other. Falls back to ffmpeg's printed tbr when ffprobe is missing."""
    try:
        out = subprocess.run([_ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=r_frame_rate", "-of", "default=nw=1:nk=1", str(video_path)],
                             capture_output=True, text=True).stdout.strip()
        rate = parse_rate(out.splitlines()[0]) if out else None
        if rate:
            return rate
    except OSError:
        pass
    err = subprocess.run([_ffmpeg(), "-hide_banner", "-i", str(video_path)], capture_output=True, text=True).stderr
    line = next((x for x in err.splitlines() if " Video: " in x and re.search(r"\d+x\d+", x)), None)
    if line is None:
        raise ValueError(f"no video stream in {video_path}")
    fps = _rate(line, "tbr") or _rate(line, "fps")
    if not fps:
        raise ValueError(f"no frame rate in {video_path}: {line.strip()}")
    for x in (23, 24, 25, 30, 50, 60):
        if fps != x and abs(fps - x * NTSC) < 0.01:
            fps = x * NTSC
    return fps


def detection_time(segment_start: float, frame_count: float, fps: float) -> float:
    """Time in the upload (s) of frame `frame_count` (1-based) of a detection file whose segment starts at
    `segment_start`, up to one frame early (read the frame with FrameReader.frame_at(t, segment_start=...));
    `fps` is clip_fps of the upload."""
    return float(segment_start) + (float(frame_count) - 1.0) / float(fps)


# MoviePy 1.0.3 seeks (restarts ffmpeg at the time) only when the frame asked for is more than this many frames after
# the one its reader is at; a new VideoFileClip's reader is at frame 0
MOVIEPY_SEEK_FRAMES = 100


def moviepy_seeks(time_s: float, fps: float) -> bool:
    """True if a MoviePy 1.0.3 clip of the upload starting at `time_s` is read through a seek (ffmpeg -ss), False if
    its reader starts at the upload's start and skips forward (int(start x r) at most 100)."""
    return int(float(fps) * float(time_s) + 0.00001) > MOVIEPY_SEEK_FRAMES


def first_frame_at(time_s: float, fps: float) -> int:
    """Index (0-based) of the frame a MoviePy 1.0.3 clip of the upload starting at `time_s` starts with, the upload's
    frames being at i / fps: the first frame at or after `time_s` (checked on CROWD uploads, 2026-12-08), except when
    MoviePy does not seek (`moviepy_seeks` False, start x fps at most 100): then int(start x fps), the frame at or
    before it (2026-12-09). Frame k of the detection file of a segment starting at s is frame k of the file of a longer
    segment starting at o, plus first_frame_at(s) - first_frame_at(o)."""
    if not moviepy_seeks(time_s, fps):
        return int(float(fps) * float(time_s) + 0.00001)
    return int(math.ceil(float(time_s) * float(fps) - 1e-3))


def detection_frame(segment_start: float, time_s: float, fps: float) -> int:
    """The frame of a detection file (1-based) on screen at `time_s` in the upload; the inverse of detection_time."""
    return int(round((float(time_s) - float(segment_start)) * float(fps))) + 1


class FrameReader:
    """Frames of a video by time, from the frames' own timestamps (so neither OpenCV's inexact seeking nor a variable
    frame rate moves them). Seeks a little before the time asked for and decodes forward; times asked for in
    increasing order are read without seeking again.

    ``frame_at(t)`` is the frame on screen at t (the last one whose timestamp is not after it). For frame k of a
    detection file pass the segment start too, ``frame_at(detection_time(start, k, r), segment_start=start)``: the
    frame MoviePy's clip had in that place (the module docstring: where the clip starts, and how a gap of a
    variable-rate upload is filled); without segment_start the frame can be one off.

        reader = FrameReader(path)  # or FrameReader(path, rate=r) when r is known (clip_fps cannot read every path)
        frame = reader.frame_at(detection_time(start, k, reader.rate), segment_start=start)  # BGR, None past the end
        reader.close()

    `offset`: for a file that holds a piece of the upload, the piece's first timestamp in the upload (times passed in
    and returned stay the file's own); it tells whether MoviePy seeked for a segment (see ``first_frame_at``).

    A split part (a file cut from a longer segment's file) holds the frames the longer segment's clip had; at a gap
    those can differ by one frame from what a clip of the part itself would show.
    """

    PREROLL_S = 2.0
    MAX_GAP_S = 10.0  # decode forward rather than seek when the next time is at most this far ahead
    EPS_S = 1e-4  # timestamps this close count as equal (rounding of time bases)

    def __init__(self, path: str | Path, rate: Optional[float] = None, offset: float = 0.0):
        import cv2
        self._cv2 = cv2
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise ValueError(f"cannot open {self.path}")
        self._shown = None  # (timestamp, frame) of the last frame returned or passed
        self._next = None  # (timestamp, frame) decoded but after the last time asked for
        self._phase: dict[float, float] = {}  # segment start -> first frame time at or after it, minus the start
        self._clocks: dict = {}  # (segment start, start_lead) -> (anchor, e, first slot): see _clock
        self._rate: Optional[float] = float(rate) if rate else None
        self.offset = float(offset)
        self.last_time: Optional[float] = None  # timestamp (s) of the frame frame_at returned last

    @property
    def rate(self) -> float:
        if self._rate is None:
            try:
                self._rate = clip_fps(self.path)
            except (OSError, ValueError):
                self._rate = self.cap.get(self._cv2.CAP_PROP_FPS) or 30.0
        return self._rate

    def _read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        return self.cap.get(self._cv2.CAP_PROP_POS_MSEC) / 1000.0, frame

    def _seek(self, time_s: float) -> None:
        preroll = self.PREROLL_S
        while True:
            self.cap.set(self._cv2.CAP_PROP_POS_MSEC, max(0.0, time_s - preroll) * 1000.0)
            first = self._read()
            if first is None or first[0] <= time_s or time_s - preroll <= 0:
                break
            preroll *= 4  # OpenCV landed after the time (it seeks by its average rate): start earlier
            if preroll > 3600:
                self.cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
                first = self._read()
                break
        self._shown, self._next = None, first

    def _on_screen(self, time_s: float):
        here = self._shown[0] if self._shown else None
        ahead = self._next[0] if self._next else None
        if (here is not None and time_s < here - self.EPS_S) or (here is None and (ahead is None or time_s < ahead)) \
                or (here is not None and time_s - here > self.MAX_GAP_S):
            self._seek(time_s)
        while self._next is not None and self._next[0] <= time_s + self.EPS_S:
            self._shown, self._next = self._next, self._read()
        if self._shown is None:  # the time is before the first frame
            self._shown = self._next
        if self._shown is None or (self._next is None and time_s - self._shown[0] > 1.0):
            return None  # past the end
        self.last_time = self._shown[0]
        return self._shown[1]

    def phase(self, segment_start: float) -> float:
        """Time from `segment_start` to the first frame at or after it, modulo one frame (0 <= phase < 1/r)."""
        segment_start = float(segment_start)
        if segment_start not in self._phase:
            self._on_screen(segment_start - self.EPS_S)
            nxt = self._next if self._shown is None or self._shown[0] < segment_start - self.EPS_S else self._shown
            # modulo one frame: the segment start may be before this file's first frame (a cut that starts early)
            self._phase[segment_start] = (nxt[0] - segment_start) % (1.0 / self.rate) if nxt else 0.0
        return self._phase[segment_start]

    def segment_lead(self, segment_start: float) -> Optional[float]:
        """Time (s) from `segment_start` to the first frame at or after it, not modulo a frame (more than a frame when
        the start is in a gap of a variable-rate upload); None if no frame follows. Measure it on a file that holds
        the segment start and pass it as frame_at(..., start_lead=) to a reader of a piece that begins after it."""
        lead = self._lead(float(segment_start))
        if lead is None:
            return None
        rate = self.rate
        phase = self.phase(float(segment_start)) * rate
        return (phase + round(lead * rate - phase)) / rate

    def _clock(self, start: float, start_lead: Optional[float]):
        """(anchor, e, first slot) of the clip of a segment starting at `start`, worked out once per start: the time
        (file's own) where ffmpeg's clock starts, where the frames fall between two of its slots, and the slot of
        frame-count 1."""
        key = (start, start_lead)
        if key not in self._clocks:
            rate = self.rate
            seeks = moviepy_seeks(start + self.offset, rate)
            if seeks:
                # ffmpeg -ss start: its clock starts at the start, the clip at the first frame at or after it
                anchor = start
                if start_lead is not None:
                    phase = float(start_lead) * rate
                else:
                    phase = self.phase(start) * rate
                    lead = self._lead(start)  # whole slots too, when the start is in a gap
                    if lead is not None:
                        phase += round(lead * rate - phase)
            else:
                # read from the upload's start (first_frame_at): the clock starts there
                anchor = -self.offset
                phase = self.phase(0.0) * rate if self.offset == 0 else 0.0
            shift = round(phase)  # ffmpeg (VSCFR) does not repeat the first frame when it is half a slot or more late
            first = shift if seeks else first_frame_at(start + self.offset, rate) + shift
            self._clocks[key] = (anchor, phase - shift, first)
        return self._clocks[key]

    def _lead(self, time_s: float) -> Optional[float]:
        """Time from `time_s` to the first frame at or after it (not modulo a frame), None if there is none."""
        self._on_screen(time_s - self.EPS_S)
        nxt = self._next if self._shown is None or self._shown[0] < time_s - self.EPS_S else self._shown
        return None if nxt is None else max(0.0, nxt[0] - time_s)

    def frame_at(self, time_s: float, segment_start: Optional[float] = None, start_lead: Optional[float] = None):
        """The frame on screen at `time_s` (s from the start of the file), or None after the last frame. With
        `segment_start` (`time_s` from detection_time for a detection file of that segment): frame k of that file.
        `start_lead`: segment_lead(segment_start) measured elsewhere, for a file (a piece) that does not hold the
        segment start; otherwise it is measured here, once per start."""
        time_s = float(time_s)
        if segment_start is None:
            return self._on_screen(time_s)
        rate, start = self.rate, float(segment_start)
        k = int(round((time_s - start) * rate)) + 1
        anchor, e, first = self._clock(start, start_lead)
        slot = first + (k - 1)
        # the last frame whose own slot (its time on the clock, less e, rounded) is at most this one
        frame = self._on_screen(anchor + (slot + e + 0.5) / rate - 2 * self.EPS_S)
        if frame is None or self._shown is None:
            return frame
        own = round((self._shown[0] - anchor) * rate - e)
        if own >= slot or self._next is None:
            return frame
        # a gap: ffmpeg repeats the frame before it in the first round(drift - 0.6) slots (if drift > 1.1), then
        # shows the frame after it (fftools/ffmpeg_filter.c video_sync_process, VSYNC_CFR)
        drift = (self._next[0] - anchor) * rate - (own + 1)
        repeats = round(drift - 0.6) if drift > 1.1 else 0
        if slot - own - 1 < repeats:
            return frame
        self.last_time = self._next[0]
        return self._next[1]

    def close(self) -> None:
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
