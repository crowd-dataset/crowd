import pandas as pd

from release import update_info as u

V1, V2, V3 = "v0000000001", "v0000000002", "v0000000003"


def mapping(*videos):
    return pd.DataFrame({"videos": [f"[{','.join(videos)}]"]})


def info(video, **fields):
    row = {"video": video, "title": "t " + video, "upload_date": "01012024", "channel": "UCx", "views": 5,
           "description": "d", "chapters": "[]"}
    return {**row, **fields}


def rows(path):
    return pd.read_csv(path, dtype=str).fillna("")


def test_each_video_is_in_the_file_before_the_next_is_fetched(tmp_path):
    path = str(tmp_path / "meta.csv")
    seen = []

    def fetch(video):
        seen.append(len(rows(path)) if (tmp_path / "meta.csv").exists() else 0)
        return info(video)

    assert u.update(mapping(V1, V2, V3), path, fetch) == (3, 0, 0)
    assert seen == [0, 1, 2]  # the rows of the earlier videos were already written
    df = rows(path)
    assert list(df["id"]) == ["1", "2", "3"] and list(df["video"]) == [V1, V2, V3] and set(df["views"]) == {"5"}


def test_failed_fetch_of_a_new_video_is_written_empty_and_retried_next_time(tmp_path):
    path = str(tmp_path / "meta.csv")
    u.update(mapping(V1), path, lambda v: info(v, title="", upload_date="", channel="", views=""))
    assert rows(path).loc[0, "title"] == ""
    assert u.update(mapping(V1), path, lambda v: info(v, title="back")) == (0, 1, 0)
    df = rows(path)
    assert len(df) == 1 and df.loc[0, "title"] == "back" and df.loc[0, "id"] == "1"


def test_failed_retry_does_not_blank_the_row(tmp_path):
    path = str(tmp_path / "meta.csv")
    u.update(mapping(V1), path, lambda v: info(v, channel=""))  # channel missing: the row will be retried
    assert u.update(mapping(V1), path, lambda v: info(v, title="", upload_date="", channel="", views="")) == (0, 0, 1)
    row = rows(path).loc[0]
    assert row["title"] == "t " + V1 and row["views"] == "5"  # what the row had stays


def test_successful_retry_keeps_the_rows_added_in_the_same_run(tmp_path):
    path = str(tmp_path / "meta.csv")
    u.update(mapping(V1), path, lambda v: info(v, channel=""))
    assert u.update(mapping(V1, V2), path, lambda v: info(v, title="new " + v)) == (1, 1, 0)
    df = rows(path)
    assert sorted(df["video"]) == [V1, V2] and set(df["title"]) == {"new " + V1, "new " + V2}


def test_half_written_last_row_is_cut_and_fetched_again(tmp_path):
    path = tmp_path / "meta.csv"
    u.update(mapping(V1, V2), str(path), lambda v: info(v))
    path.write_text(path.read_text().rstrip("\n")[:-15], encoding="utf-8")  # a run killed while writing the last row
    assert u.update(mapping(V1, V2), str(path), lambda v: info(v)) == (1, 0, 0)
    assert sorted(rows(str(path))["video"]) == [V1, V2]


def test_videos_that_left_the_mapping_are_dropped_and_ids_are_not_reused(tmp_path):
    path = str(tmp_path / "meta.csv")
    u.update(mapping(V1, V2), path, lambda v: info(v))
    u.update(mapping(V1, V3), path, lambda v: info(v))
    df = rows(path)
    assert sorted(df["video"]) == [V1, V3] and df.set_index("video").loc[V3, "id"] == "3"


class Answer:
    def __init__(self, items, status_code=200):
        self.items, self.status_code = items, status_code

    def json(self):
        return {"items": self.items}


def item(video, **snippet):
    return {"id": video, "statistics": {"viewCount": "7"},
            "snippet": {"title": "t " + video, "publishedAt": "2026-01-02T03:00:00Z", "channelId": "UCx",
                        "description": "d", **snippet}}


def test_api_fields_and_a_removed_video():
    got = u.fetch_api([V1, V2], "k", get=lambda *a, **k: Answer([item(V1)]))
    assert got[V1]["title"] == "t " + V1 and got[V1]["views"] == 7 and got[V1]["channel"] == "UCx"
    assert got[V1]["upload_date"] == "01012026"  # the day in US Pacific time
    assert got[V2]["title"] == ""  # not in the answer: private or removed


def test_api_takes_50_videos_a_call_and_leaves_out_a_failed_call():
    asked = []

    def get(url, params, timeout):
        asked.append(params["id"].split(","))
        return Answer([item(v) for v in asked[-1]], 200 if len(asked[-1]) == 50 else 403)

    videos = [f"v{i:010d}" for i in range(60)]
    got = u.fetch_api(videos, "k", get=get, wait=0)
    assert [len(a) for a in asked] == [50, 10, 10, 10]  # the last call tried three times
    assert set(got) == set(videos[:50])


def test_videos_the_api_leaves_out_are_fetched_one_by_one(tmp_path):
    path = str(tmp_path / "meta.csv")
    u.update(mapping(V1), path, lambda v: info(v, title="", upload_date="", channel="", views=""))
    single = []

    def fetch(video):
        single.append(video)
        return info(video, title="single")

    got = u.update(mapping(V1, V2, V3), path, fetch, lambda videos: {V1: info(V1, title="api"), V2: info(V2)})
    assert got == (2, 1, 0) and single == [V3]
    df = rows(path).set_index("video")
    assert df.loc[V1, "title"] == "api" and df.loc[V2, "title"] == "t " + V2 and df.loc[V3, "title"] == "single"
    assert list(df["id"]) == ["1", "2", "3"]


def test_a_video_the_api_does_not_know_is_not_asked_again_in_the_run(tmp_path):
    path = str(tmp_path / "meta.csv")

    def fetch(video):
        raise AssertionError("pytubefix asked for a removed video")

    gone = {"video": V1, **u.EMPTY}
    assert u.update(mapping(V1), path, fetch, lambda videos: {V1: dict(gone)}) == (1, 0, 0)
    assert u.update(mapping(V1), path, fetch, lambda videos: {V1: dict(gone)}) == (0, 0, 1)


def test_chapters_of_a_description():
    text = "Hello\n0:00 Start\n1:30 - Bridge\n1:02:03 End\nmore at 5:00"
    assert u.chapters_of(text) == [{"title": "Start", "timestamp": "0:00:00"},
                                   {"title": "Bridge", "timestamp": "0:01:30"},
                                   {"title": "End", "timestamp": "1:02:03"}]
    assert u.chapters_of("0:00 a\n1:00 b") == [] and u.chapters_of("1:00 a\n2:00 b\n3:00 c") == []
    assert u.chapters_of("") == [] and u.chapters_of(None) == []
