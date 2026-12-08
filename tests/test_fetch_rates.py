"""tools/fetch_rates.py without the file server: the server calls are replaced."""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools import fetch_rates as fr  # noqa: E402


def _no_sleep(monkeypatch):
    monkeypatch.setattr(fr.time, "sleep", lambda s: None)


def test_read_rate_tries_the_next_folder_after_a_404(monkeypatch):
    _no_sleep(monkeypatch)
    monkeypatch.setattr(fr, "_status", lambda url, h: "200" if "/tue5/" in url else "404")
    monkeypatch.setattr(fr, "_probe", lambda url, h: ("29807/1000", 1287.1, ""))
    row = fr.read_rate("vid", "https://server/", "h")
    assert row == {"video_id": "vid", "fps": "29807/1000", "duration": 1287.1, "alias": "tue5"}


def test_read_rate_not_on_server(monkeypatch):
    _no_sleep(monkeypatch)
    monkeypatch.setattr(fr, "_status", lambda url, h: "404")
    row = fr.read_rate("vid", "https://server/", "h")
    assert row["fps"] is None and row["problem"] == "not on the file server"


def test_read_rate_retries_server_errors_then_unreadable_header(monkeypatch):
    _no_sleep(monkeypatch)
    answers = iter(["503", "200"])
    monkeypatch.setattr(fr, "_status", lambda url, h: next(answers))
    monkeypatch.setattr(fr, "_probe", lambda url, h: ("0/0", None, "moov atom not found"))
    row = fr.read_rate("vid", "https://server/", "h", aliases=("tue4",))
    assert row["fps"] is None and "moov atom not found" in row["problem"]


def test_rates_file_round_trip_and_wanted_videos(tmp_path):
    out = tmp_path / "rates.csv"
    fr.write_rates(out, {"b": {"video_id": "b", "fps": "30000/1001", "duration": None, "alias": "tue4"},
                         "a": {"video_id": "a", "fps": "25/1", "duration": 10.0, "alias": "tue5"}})
    known = fr.load_known(out)
    assert sorted(known) == ["a", "b"] and known["b"]["fps"] == "30000/1001" and known["b"]["duration"] == ""
    src = tmp_path / "skipped.csv"
    with open(src, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_csv", "video_id"])
        w.writerows([["a_0_25.csv", "a"], ["c_0_30.csv", "c"], ["c_9_30.csv", "c"]])
    assert fr.wanted_videos([src], ["d"]) == {"a", "c", "d"}
