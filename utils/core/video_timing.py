"""Where a frame of a CROWD detection file is in the upload, and reading the upload's frames by time.

A detection file ``{video}_{start}_{fps}.csv`` was made by YOLO on a clip that the CROWD pipeline (pedestrians-in-youtube,
``helper_script.trim_video``) cut with MoviePy 1.0.3. MoviePy does not resample: its ffmpeg pipe passes the upload's
frames on, one per 1/r (r = the stream's nominal rate, ``r_frame_rate``, e.g. 30000/1001 or 29807/1000; a gap in a
variable-rate upload is filled by repeating a frame), starting with the first frame at or after the segment start. So
frame k of the file is the frame at or just after

    segment_start + (k - 1) / r

(checked against MoviePy's own frames on CROWD uploads, 2026-12-08). Not OpenCV's ``CAP_PROP_FPS`` (an average for a
variable-rate upload: 29.9 for r = 30), not MoviePy's printed rate (rounded: 29.81 for 29807/1000, which drifts a frame
every ~5 min), not the integer in the file name; and not seeking by frame number (``CAP_PROP_POS_FRAMES`` lands on a
nearby frame). ``clip_fps`` gives r, ``detection_time``/``detection_frame`` convert, and ``FrameReader.frame_at(t, segment_start)``
reads that frame from the frames' own timestamps.

The same file is in pedestrians-in-youtube, crowd-city, crowd-jaywalking and crowd-cycling; keep the copies equal.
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
    """r: the nominal rate of the upload's video stream (ffprobe's r_frame_rate, exact), the rate at which the frames of
    the clip YOLO read follow each other. Falls back to ffmpeg's printed tbr when ffprobe is missing."""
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


def first_frame_at(time_s: float, fps: float) -> int:
    """Index (0-based) of the upload's first frame at or after `time_s`, frames being at i / fps: the frame a MoviePy
    clip of the upload starting at `time_s` starts with (checked on CROWD uploads, 2026-12-08). Frame k of the detection
    file of a segment starting at s is frame k of the file of a longer segment starting at o, plus
    first_frame_at(s) - first_frame_at(o)."""
    return int(math.ceil(float(time_s) * float(fps) - 1e-3))


def detection_frame(segment_start: float, time_s: float, fps: float) -> int:
    """The frame of a detection file (1-based) on screen at `time_s` in the upload; the inverse of detection_time."""
    return int(round((float(time_s) - float(segment_start)) * float(fps))) + 1


class FrameReader:
    """Frames of a video by time, from the frames' own timestamps (so neither OpenCV's inexact seeking nor a variable
    frame rate moves them). Seeks a little before the time asked for and decodes forward; times asked for in
    increasing order are read without seeking again.

    ``frame_at(t)`` is the frame on screen at t (the last one whose timestamp is not after it). For frame k of a
    detection file pass the segment start too, ``frame_at(detection_time(start, k, r), segment_start=start)``: MoviePy's
    clip starts at the first frame at or after the segment start, which can be up to a frame after it, and the frames
    of the file follow that one every 1/r; without segment_start the frame can be one too early.

        reader = FrameReader(path)
        frame = reader.frame_at(detection_time(start, k, clip_fps(path)), segment_start=start)  # BGR, None past the end
        reader.close()
    """

    PREROLL_S = 2.0
    MAX_GAP_S = 10.0  # decode forward rather than seek when the next time is at most this far ahead
    EPS_S = 1e-4  # timestamps this close count as equal (rounding of time bases)

    def __init__(self, path: str | Path):
        import cv2
        self._cv2 = cv2
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise ValueError(f"cannot open {self.path}")
        self._shown = None  # (timestamp, frame) of the last frame returned or passed
        self._next = None  # (timestamp, frame) decoded but after the last time asked for
        self._phase: dict[float, float] = {}  # segment start -> first frame time at or after it, minus the start
        self._rate: Optional[float] = None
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

    def frame_at(self, time_s: float, segment_start: Optional[float] = None):
        """The frame on screen at `time_s` (s from the start of the file), or None after the last frame. With
        `segment_start` (`time_s` from detection_time for a detection file of that segment): frame k of that file."""
        time_s = float(time_s)
        if segment_start is not None:
            # the file's frames are those at start + phase + (k-1)/r; a frame missing there (variable rate) was filled
            # with the one before it
            time_s += self.phase(segment_start) + 0.5 / self.rate
        return self._on_screen(time_s)

    def close(self) -> None:
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
