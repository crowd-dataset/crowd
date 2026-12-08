from tools import apply_cuts as c


def cut(t):
    return {"raw_cut_time": t, "previous_end_time": int(t // 1), "next_start_time": int(-(-t // 1))}


def test_a_cut_splits_into_floor_and_ceil():
    # the example of the docstring: a segment 43..200 with cuts at 143.533 and 154.367
    assert c.make_split_segments(43, 200, [cut(143.533), cut(154.367)]) == [
        {"start": 43, "end": 143}, {"start": 144, "end": 154}, {"start": 155, "end": 200}]


def test_short_parts_are_dropped():
    # a cut in the first second leaves no first part, and the segment then starts at ceil(cut)
    assert c.make_split_segments(43, 200, [cut(43.5)]) == [{"start": 44, "end": 200}]
    # a cut in the last second leaves less than MIN_SEGMENT_LENGTH_SEC for the last part
    assert c.make_split_segments(43, 100, [cut(99.5)]) == [{"start": 43, "end": 99}]


def test_cuts_outside_the_processed_part_are_ignored():
    cuts = [cut(43.0), cut(99.5), cut(70.2)]
    assert [x["raw_cut_time"] for x in c.get_valid_cuts_for_segment(cuts, 43, 100)] == [70.2]


def test_candidate_rates_cover_rounded_and_truncated_names():
    # a name of 30 can be a 30 or a 29.97 clip; a name of 29 (int() of 29.97 or 29.997) can be a 30 or 29.97 clip
    assert 30.0 in c.candidate_fps(30) and abs(min(c.candidate_fps(30)) - 29.97003) < 1e-4
    assert 30.0 in c.candidate_fps(29) and any(abs(f - 29.97003) < 1e-4 for f in c.candidate_fps(29))


def test_frame_count_picks_the_rate_of_the_clip():
    # a 500 s clip has 15000 frames at 30 fps and 14985 at 29.97
    assert c.infer_fps_from_frame_count(15000, 500, 30) == 30.0
    assert abs(c.infer_fps_from_frame_count(14985, 500, 30) - 29.97003) < 1e-4
    # no detections near the end: inconclusive
    assert c.infer_fps_from_frame_count(12000, 500, 30) is None


def test_a_frame_past_the_clip_contradicts_the_rate():
    assert c.contradicts_frame_count(15000, 500, 29.97003)
    assert not c.contradicts_frame_count(14985, 500, 29.97003)
    assert not c.contradicts_frame_count(9000, 500, 30.0)


def test_clip_duration_follows_trim_video():
    # end_time - 1, and at most a second before the end of the file
    assert c.clip_duration(100, 400) == 299
    assert c.clip_duration(100, 400, video_duration=350.5) == 249.5


def test_rate_of_a_variable_frame_rate_video_is_read_as_moviepy_does(tmp_path, monkeypatch):
    # a 30 fps video with one frame in 300 dropped: OpenCV reports the average (29.9), but MoviePy, and so the trimmed
    # clip that YOLO read, uses 30
    import shutil
    import subprocess
    import pytest
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    video = tmp_path / "abcdefghijk.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=size=160x90:rate=30", "-t", "20",
                    "-vf", "select='not(eq(mod(n,300),150))'", "-fps_mode", "vfr", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", str(video)], check=True)
    monkeypatch.setattr(c, "VIDEO_DIRS", [tmp_path])
    monkeypatch.setattr(c, "_video_info_cache", {})
    fps, duration = c.probe_video_info("abcdefghijk")
    assert fps == 30.0 and 19 < duration <= 20.1
