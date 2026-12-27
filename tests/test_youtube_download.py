"""helper_script's YouTube download: sound in the file, and 720p where any downloader is offered it."""
import subprocess

import pytest

helper_script = pytest.importorskip("helper_script")
Helper = helper_script.Youtube_Helper
FFMPEG = helper_script.video_timing._ffmpeg()


def make(path, picture=True, sound=True, size="1280x720"):
    """A one-second mp4 with a picture, a sound, or both."""
    command = [FFMPEG, "-y", "-loglevel", "error"]
    if picture:
        command += ["-f", "lavfi", "-i", f"testsrc=size={size}:rate=30:duration=1"]
    if sound:
        command += ["-f", "lavfi", "-i", "sine=duration=1"]
    subprocess.run([*command, "-pix_fmt", "yuv420p", str(path)] if picture else [*command, str(path)], check=True)


def kinds(path):
    """The streams of a file: {"Video", "Audio"}."""
    text = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True).stderr
    return {k for k in ("Video", "Audio") if f": {k}: " in text}


class Stream:
    mime_type = "video/mp4"

    def __init__(self, resolution=None, picture=True, sound=False, abr=None, original=True, fails=False):
        self.resolution, self.abr, self.fails = resolution, abr, fails
        self.includes_video_track, self.includes_audio_track = picture, sound
        self.is_progressive = picture and sound
        self.is_default_audio_track = original
        self.downloaded = False

    def download(self, folder, filename):
        if self.fails:
            raise OSError("no connection")
        self.downloaded = True
        make(f"{folder}/{filename}", self.includes_video_track, self.includes_audio_track)


@pytest.fixture
def helper(monkeypatch):
    h = Helper.__new__(Helper)
    h.use_pytubefix, h.update_package, h.need_authentication, h.client = True, False, False, "WEB"
    h.js_runtimes, h.cookies_browser, h.cookies_file = None, None, None
    h.asked = []

    def offer(streams, ytdlp_height=None):
        class YouTube:
            title = "a drive"

            def __init__(self, *args, **kwargs):
                self.streams = streams

        class YoutubeDL:
            def __init__(self, options):
                self.path = options["outtmpl"].replace("%(ext)s", "mp4")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def extract_info(self, url, download):
                h.asked.append(url)
                if ytdlp_height is None:
                    raise helper_script.yt_dlp.utils.DownloadError("Video unavailable")
                make(self.path, size=f"{ytdlp_height * 16 // 9}x{ytdlp_height}")
                return {"title": "a drive", "duration": 1}

        monkeypatch.setattr(helper_script, "YouTube", YouTube)
        monkeypatch.setattr(helper_script.yt_dlp, "YoutubeDL", YoutubeDL)
    h.offer = offer
    return h


def test_720p_without_sound_gets_the_sound(helper, tmp_path):
    dub = Stream(picture=False, sound=True, abr="160kbps", original=False)
    original = Stream(picture=False, sound=True, abr="128kbps")
    helper.offer([Stream("360p", sound=True), Stream("720p"), Stream("1080p"), dub, original])
    path, vid, resolution, _ = helper.download_video_with_resolution("x", output_path=str(tmp_path))
    assert (vid, resolution, kinds(path)) == ("x", "720p", {"Video", "Audio"})
    assert original.downloaded and not dub.downloaded
    assert not helper.asked and not list((tmp_path / ".ftp_tmp").iterdir())  # no parts left behind


def test_video_without_sound_is_still_downloaded(helper, tmp_path):
    helper.offer([Stream("720p")])
    path = helper.download_video_with_resolution("x", output_path=str(tmp_path))[0]
    assert kinds(path) == {"Video"}


def test_low_resolution_offered_ytdlp_finds_720p(helper, tmp_path):
    low = Stream("360p", sound=True)
    helper.offer([low], ytdlp_height=720)
    assert helper.download_video_with_resolution("x", output_path=str(tmp_path))[2] == "720p"
    assert helper.asked and not low.downloaded


def test_low_resolution_is_taken_when_ytdlp_fails(helper, tmp_path):
    helper.offer([Stream("360p", sound=True)])
    assert helper.download_video_with_resolution("x", output_path=str(tmp_path))[2] == "360p"
    assert helper.download_error is None


def test_nothing_works(helper, tmp_path):
    helper.offer([Stream("360p", sound=True, fails=True)])
    assert helper.download_video_with_resolution("x", output_path=str(tmp_path)) is None
    assert helper.download_error
