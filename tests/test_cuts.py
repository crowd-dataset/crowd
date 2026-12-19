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


def test_exact_rate_not_rejected_by_frame_count_of_rounded_clip():
    # r = 29.807, MoviePy wrote the 1286 s clip at 29.81: 38336 frames, 4 more than at r
    from tools import apply_cuts as ac
    duration, r = 1286, 29.807
    assert ac.contradicts_frame_count(38336, duration, r)
    assert not ac.contradicts_frame_count(38336, duration, max(r, round(r, 2)))


def test_frame_bounds_start_at_first_frame_at_or_after():
    # at 30000/1001 the upload's first frame at or after 110 s is frame 3297 (110.010 s); a segment from 100 s starts
    # at frame 2998, so the part from 110 s starts at old frame 3297 - 2998 + 1
    from tools import apply_cuts as ac
    b = ac.get_frame_bounds_for_processed_csv(110, 200, 100, 30000 / 1001)
    assert b["first_old_frame"] == 3297 - 2998 + 1


def test_rates_file_csv_and_json(tmp_path):
    from tools import apply_cuts as ac
    (tmp_path / "r.csv").write_text("video_id,fps\nabc,30000/1001\nxyz,29.807\n")
    (tmp_path / "r.json").write_text('{"abc": [29.807, 100.0, "tue4"], "gone": [null, null, null]}')
    assert ac.load_rates(tmp_path / "r.csv") == {"abc": (30000 / 1001, None), "xyz": (29.807, None)}
    assert ac.load_rates(tmp_path / "r.json") == {"abc": (29.807, 100.0)}


def test_late_file_covering_cut_segments_is_planned(tmp_path, monkeypatch):
    # vid_0_30.csv was made for 0-100 before the cut at 50.4; the mapping now has 0-50 and 51-100
    from tools import apply_cuts as ac
    rows = "\n".join(f"0,0.5,0.5,0.1,0.1,1,{k},0.9" for k in range(1, 2971))
    header = "yolo-id,x-center,y-center,width,height,unique-id,frame-count,confidence"
    (tmp_path / "vid_0_30.csv").write_text(header + "\n" + rows + "\n")
    monkeypatch.setattr(ac, "RATES", {"vid": (30.0, None)})
    monkeypatch.setattr(ac, "_video_info_cache", {})
    monkeypatch.setattr(ac, "LATE_FILES_LOG_CSV", tmp_path / "late.csv")
    index = ac.build_csv_index([tmp_path])
    plans = ac.plans_from_files(index, {"vid": [(0, 50), (51, 100)]}, {"vid"}, {})
    assert plans[("vid", 0.0)]["segments"] == [{"start": 0, "end": 50}, {"start": 51, "end": 100}]
    # a file that matches its segment is left alone
    plans = ac.plans_from_files(index, {"vid": [(0, 100)]}, {"vid"}, {})
    assert plans == {}


def test_fetch_missing_rates_reads_only_videos_without_video_or_rate(tmp_path, monkeypatch):
    """Videos to cut that are not on this machine and have no rate are read from the file server (stubbed here) and
    their rates used; videos with a local file or a known rate are not read."""
    from tools import apply_cuts as ac
    from tools import fetch_rates
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "local.mp4").write_bytes(b"")
    cache = tmp_path / "rates.csv"
    monkeypatch.setattr(ac, "VIDEO_DIRS", [videos])
    monkeypatch.setattr(ac, "RATES_CACHE_CSV", cache)
    monkeypatch.setattr(ac, "RATES", {"known": (25.0, None)})
    asked = []

    def fake_fetch(ids, out, workers=3, log=print):
        asked.extend(ids)
        fetch_rates.write_rates(out, {"remote": {"video_id": "remote", "fps": "29807/1000", "duration": 60.0,
                                                 "alias": "tue4"}})
        return {}, [{"video_id": "gone", "fps": None, "problem": "not on the file server"}]

    monkeypatch.setattr(fetch_rates, "fetch", fake_fetch)
    plans = {(v, 0): {"video_id": v} for v in ("local", "known", "remote", "gone", "no_csv")}
    index = {(v, 0): [object()] for v in ("local", "known", "remote", "gone")}
    ac.fetch_missing_rates(plans, index)
    assert sorted(asked) == ["gone", "remote"]
    assert ac.RATES["remote"] == (29.807, 60.0) and "gone" not in ac.RATES


def test_late_file_of_a_video_not_on_this_machine_gets_the_fetched_rate(tmp_path, monkeypatch):
    """A file that arrived after the mapping was cut, for a video not on this machine: the late-file check looks the
    rate up first (none yet); the rate fetched from the file server afterwards must still be used for the split."""
    from tools import apply_cuts as ac
    from tools import fetch_rates
    cache = tmp_path / "rates.csv"
    monkeypatch.setattr(ac, "VIDEO_DIRS", [tmp_path / "no_videos"])
    monkeypatch.setattr(ac, "RATES_CACHE_CSV", cache)
    monkeypatch.setattr(ac, "RATES", {})
    monkeypatch.setattr(ac, "_video_info_cache", {})
    assert ac.probe_video_info("late") is None  # as in plans_from_files, before the fetch

    def fake_fetch(ids, out, workers=3, log=print):
        fetch_rates.write_rates(out, {"late": {"video_id": "late", "fps": "30000/1001", "duration": None,
                                               "alias": "tue4"}})
        return {}, []

    monkeypatch.setattr(fetch_rates, "fetch", fake_fetch)
    ac.fetch_missing_rates({("late", 0): {"video_id": "late", "from": "late_file"}}, {("late", 0): [object()]})
    assert ac.probe_video_info("late") == (30000 / 1001, None)


def test_file_running_past_its_shortened_segment_keeps_the_exact_rate(tmp_path, monkeypatch):
    # vid_0_30.csv was made for 0-120 s; the mapping now has 0-50 only (shortened), the video lasts 200 s. Its last
    # frame (3600) is past the segment but within the video: the exact rate stays, not a guess from the name
    from tools import apply_cuts as ac
    header = "yolo-id,x-center,y-center,width,height,unique-id,frame-count,confidence"
    (tmp_path / "vid_0_30.csv").write_text(header + "\n0,0.5,0.5,0.1,0.1,1,3600,0.9\n")
    monkeypatch.setattr(ac, "RATES", {"vid": (30000 / 1001, 200.0)})
    monkeypatch.setattr(ac, "_video_info_cache", {})
    info = ac.build_csv_index([tmp_path])[("vid", 0.0)][0]
    plan = {"video_id": "vid", "original_start": 0, "original_end": 50, "cut_times": []}
    assert ac.resolve_true_fps(plan, info) == (30000 / 1001, "rates_file")
    # more frames than the whole video at that rate: the rate is not taken
    monkeypatch.setattr(ac, "RATES", {"vid": (30000 / 1001, 100.0)})
    monkeypatch.setattr(ac, "_video_info_cache", {})
    assert ac.resolve_true_fps(plan, info)[1] != "rates_file"
