"""tools/download_videos.py: which drive gets the next video, and which videos count as present."""
import collections
import os

from tools import download_videos as dv

Usage = collections.namedtuple('Usage', 'total used free')


def test_target_fills_drives_in_order(tmp_path, monkeypatch):
    a, b = tmp_path / 'a' / 'videos', tmp_path / 'b' / 'videos'
    free = {str(tmp_path / 'a'): 104e9, str(tmp_path / 'b'): 900e9}  # a: just under 100 GB reserve + 5 GB
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    monkeypatch.setattr(dv.shutil, 'disk_usage', lambda p: Usage(0, 0, free[p]))
    assert dv.target([str(a), str(b)], 100) == str(b)  # a is full down to its reserve: the next drive
    free[str(tmp_path / 'a')] = 200e9
    assert dv.target([str(a), str(b)], 100) == str(a)  # room on a again: a first
    free[str(tmp_path / 'b')] = 1e9
    free[str(tmp_path / 'a')] = 1e9
    assert dv.target([str(a), str(b)], 100) is None


def test_unmounted_media_drive_is_skipped():
    assert dv.mounted('/home/someone/videos')
    assert not dv.mounted('/media/nobody/not-a-drive-here/videos')


def test_present(tmp_path):
    (tmp_path / 'x.mp4').write_bytes(b'')
    (tmp_path / 'y.part').write_bytes(b'')
    assert dv.present([str(tmp_path), os.path.join(str(tmp_path), 'missing')]) == {'x'}


def test_mapping_files():
    names = ['README.md', 'mapping-olena.csv', 'mapping.csv', 'mapping_metadata.csv', 'mapping_remaining.csv',
             'mapping-bob.csv', 'archive', 'mapping.csv.lock']
    assert dv.mapping_files(names) == ['mapping.csv', 'mapping-bob.csv', 'mapping-olena.csv']


def test_report_writes_whole_status(tmp_path, monkeypatch):
    monkeypatch.setattr(dv, 'STATUS', str(tmp_path / '_output' / 'download_status.json'))
    status = dict(state='starting', recent=[])
    dv.report(status, [str(tmp_path)], state='downloading', queue=7)
    import json
    with open(dv.STATUS) as f:
        written = json.load(f)
    assert written['state'] == 'downloading' and written['queue'] == 7 and written['updated'] > 0
    assert written['drives'][0]['path'] == str(tmp_path) and written['drives'][0]['total_gb'] > 0


def test_blocked_counts_only_youtube_refusing():
    assert dv.BLOCKED.search("ERROR: [youtube] abc: Sign in to confirm you’re not a bot. Use --cookies")
    assert dv.BLOCKED.search("ERROR: unable to download video data: HTTP Error 403: Forbidden")
    assert not dv.BLOCKED.search("ERROR: [youtube] abc: Video unavailable")  # gone: no reason to pause
    assert not dv.BLOCKED.search("ERROR: [youtube] abc: Private video. Sign in if you've been granted access")


def test_unseen_waits_for_a_drive_that_dropped_off(tmp_path, monkeypatch):
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    for i in range(200):
        (a / f'v{i}.mp4').write_bytes(b'')
    monkeypatch.setattr(dv, 'on_drive', lambda d: True)  # the temporary folders stand for drives under /media
    monkeypatch.setattr(dv, 'mounted', lambda d: True)
    gone, now = dv.unseen([str(a), str(b)], {})
    assert gone == [] and {d: len(v) for d, v in now.items()} == {str(a): 200, str(b): 0}
    for i in range(150):  # most of its videos moved to another folder: no drive gone (crowd-tue-3, 2026-12-11)
        (a / f'v{i}.mp4').rename(b / f'v{i}.mp4')
    gone, moved = dv.unseen([str(a), str(b)], now)
    assert gone == []
    for i in range(150):  # most of its videos in no folder at once: a drive dropping off, not a cleanup
        (b / f'v{i}.mp4').unlink()
    gone, _ = dv.unseen([str(a), str(b)], now)
    assert [d for d, _ in gone] == [str(a)]
    gone, _ = dv.unseen([str(a), str(b)], moved)  # from the look after the move: b's 150 are now in no folder
    assert [d for d, _ in gone] == [str(b)]
    monkeypatch.setattr(dv, 'on_drive', lambda d: False)  # a folder off /media (main.py's on the system disk)
    gone, _ = dv.unseen([str(a), str(b)], now)
    assert gone == []
    monkeypatch.undo()
    gone, _ = dv.unseen(['/media/nobody/not-a-drive-here/videos'], {})
    assert gone[0][1] == 'drive not mounted'


def test_known_videos_kept_over_a_restart(tmp_path, monkeypatch):
    monkeypatch.setattr(dv, 'KNOWN', str(tmp_path / '_output' / 'download_folders.json'))
    assert dv.load_known() == {}  # never written: nothing known, so a missing drive still stops the downloads
    dv.save_known({'/media/x/videos': {'b', 'a'}, '/media/y/videos': set()})
    assert dv.load_known() == {'/media/x/videos': {'a', 'b'}, '/media/y/videos': set()}
