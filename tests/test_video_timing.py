"""utils/core/video_timing.py against the frames MoviePy 1.0.3 (helper_script.trim_video) puts in a clip.

Synthetic uploads whose pictures carry their number as bars. The expected pictures were measured with MoviePy 1.0.3
and imageio-ffmpeg 0.6.0 (ffmpeg 7.1), 2026-12-09; test_same_frames_as_moviepy compares with MoviePy itself when it is
installed.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils" / "core"))
import video_timing as vt  # noqa: E402

cv2 = pytest.importorskip("cv2")
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")

W, H, BITS = 192, 96, 12


def picture(n):
    image = np.zeros((H, W), np.uint8)
    bar = W // BITS
    for bit in range(BITS):
        if (n >> bit) & 1:
            image[:, bit * bar:(bit + 1) * bar] = 255
    return image


def number(frame):
    grey = frame.mean(axis=2) if frame.ndim == 3 else frame
    bar = W // BITS
    return sum(1 << bit for bit in range(BITS) if grey[:, bit * bar + 3:(bit + 1) * bar - 3].mean() > 127)


def encode(path, rate, frames, drop=()):
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "gray",
               "-s", f"{W}x{H}", "-r", rate, "-i", "-"]
    if drop:
        expr = "+".join(f"eq(n\\,{n})" for n in drop)
        command += ["-vf", f"select='not({expr})'", "-fps_mode", "vfr"]
    command += ["-c:v", "libx264", "-crf", "10", "-g", "30", "-pix_fmt", "yuv420p", str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for n in range(frames):
        process.stdin.write(picture(n).tobytes())
    process.stdin.close()
    assert process.wait() == 0


GAPS30 = (50, 120, 121, 200, 201, 202, 400, 520, 521, 700, 701, 702, 703, 704)
GAPS2997 = (40, 41, 90, 300, 430, 431, 432, 650, 900, 901)


@pytest.fixture(scope="module")
def uploads(tmp_path_factory):
    folder = tmp_path_factory.mktemp("uploads")
    made = {}
    for name, rate, n, drop in (("c2997", "30000/1001", 700, ()), ("vfr30", "30", 800, GAPS30),
                                ("vfr2997", "30000/1001", 800, GAPS2997)):
        path = folder / f"{name}.mp4"
        encode(path, rate, n, drop)
        made[name] = path
    return made


def pictures(path, start, count):
    rate = vt.clip_fps(path)
    with vt.FrameReader(path) as reader:
        return [number(reader.frame_at(vt.detection_time(start, k, rate), segment_start=start))
                for k in range(1, count + 1)]


@pytest.mark.parametrize("start, first", [(0, 0), (1, 29), (2, 59), (3, 89), (3.34, 100), (4, 120), (7, 210),
                                          (17, 510)])
def test_first_frame_at_is_where_moviepy_starts(start, first):
    # MoviePy seeks only past frame 100: below that the clip starts at the frame at or before the start
    assert vt.first_frame_at(start, 30000 / 1001) == first


def test_first_frame_at_whole_rates_unchanged():
    for start in (0, 1, 2, 3, 4, 17):
        assert vt.first_frame_at(start, 30) == 30 * start
        assert vt.first_frame_at(start, 25) == 25 * start


@pytest.mark.parametrize("start", [0, 1, 2, 3, 4, 7, 17])
def test_constant_rate_frames(uploads, start):
    first = vt.first_frame_at(start, 30000 / 1001)
    assert pictures(uploads["c2997"], start, 90) == list(range(first, first + 90))


def test_gaps_without_seek(uploads):
    # measured with MoviePy: the last slot of a gap shows the frame after it, the others the frame before
    got = pictures(uploads["vfr30"], 0, 260)
    assert got[49:52] == [49, 51, 51]
    assert got[119:123] == [119, 119, 122, 122]
    assert got[199:204] == [199, 199, 199, 203, 203]


def test_gaps_after_a_seek_depend_on_where_the_start_falls(uploads):
    # start 9.2 s at 30000/1001: frames fall 0.28 of a slot after the clip's clock, so a one-frame gap (picture 300)
    # keeps the frame before it (MoviePy, measured)
    got = pictures(uploads["vfr2997"], 9.2, 40)
    assert got[23:26] == [299, 299, 301]
    # start 17 s: 0.51 of a slot, the first frame is not repeated (ffmpeg's VSCFR start)
    got = pictures(uploads["vfr2997"], 17, 10)
    assert got[:3] == [510, 511, 512]


def test_segment_starting_in_a_gap(uploads):
    # 4 s at r 30 is picture 120, missing (120 and 121): the clip starts at 122
    assert pictures(uploads["vfr30"], 4, 3) == [122, 123, 124]


def test_rate_given(uploads):
    with vt.FrameReader(uploads["c2997"], rate=30000 / 1001) as reader:
        assert reader.rate == 30000 / 1001


@pytest.mark.parametrize("name, start", [("vfr30", 0), ("vfr30", 2), ("vfr30", 13.37), ("vfr2997", 1),
                                         ("vfr2997", 9.2), ("vfr2997", 21.6)])
def test_same_frames_as_moviepy(uploads, name, start):
    pytest.importorskip("moviepy")
    from moviepy.video.io.VideoFileClip import VideoFileClip
    clip = VideoFileClip(str(uploads[name]), audio=False)
    try:
        truth = [number(f) for f in clip.subclip(start, start + 6).iter_frames()]
    finally:
        clip.close()
    assert pictures(uploads[name], start, len(truth)) == truth


def test_segment_start_measured_once(uploads, monkeypatch):
    # the clock of a segment is worked out once per start, not on every frame (crowd-jaywalking: 100x slower)
    calls = []
    original = vt.FrameReader._lead

    def counting(self, time_s):
        calls.append(time_s)
        return original(self, time_s)

    monkeypatch.setattr(vt.FrameReader, "_lead", counting)
    assert pictures(uploads["c2997"], 7, 200) == list(range(210, 410))
    assert len(calls) == 1


def test_piece_after_the_segment_start_with_start_lead(uploads, tmp_path):
    # a piece of the upload that begins after the segment start: the start's lead is measured on the whole upload
    rate, start = 30000 / 1001, 17
    first_in_piece = 545  # upload frame the piece begins with (about 1 s after the start's frame 510)
    piece = tmp_path / "piece.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(uploads["c2997"]), "-vf",
                    f"select='gte(n\\,{first_in_piece})'", "-fps_mode", "passthrough", "-c:v", "libx264", "-crf", "10",
                    "-pix_fmt", "yuv420p", str(piece)], check=True)
    with vt.FrameReader(uploads["c2997"]) as whole:
        lead = whole.segment_lead(start)
    with vt.FrameReader(piece) as own:
        own.frame_at(0.0)
        piece_start = own.last_time  # the piece's own time of its first frame
    offset = first_in_piece / rate - piece_start  # its first timestamp in the upload, less its own
    with vt.FrameReader(piece, rate=rate, offset=offset) as reader:
        got = [number(reader.frame_at(vt.detection_time(start, k, rate) - offset, segment_start=start - offset,
                                      start_lead=lead)) for k in range(40, 100)]
    assert got == list(range(510 + 39, 510 + 99))
