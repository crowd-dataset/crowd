"""utils/plotting/io.py: the small PNG files in figures/ look the same as those rendered."""
import io

import pytest

np = pytest.importorskip("numpy")
Image = pytest.importorskip("PIL.Image")
plotting_io = pytest.importorskip("utils.plotting.io")


def png(pixels):
    out = io.BytesIO()
    Image.fromarray(pixels).save(out, "PNG")
    return out.getvalue()


def picture():
    """A noisy gradient (many colours, as a map) with a small blue spot (as a flag)."""
    ramp = np.linspace(120, 255, 300)[None, :, None] * np.array([1.0, 0.6, 0.3])
    pixels = np.repeat(ramp, 200, axis=0) + np.random.default_rng(1).integers(-6, 7, (200, 300, 3))
    pixels[50:58, 50:62] = (0, 38, 150)
    return np.clip(pixels, 0, 255).astype("uint8")


def test_smaller_and_the_same_to_the_eye():
    pixels = picture()
    data = png(pixels)
    small = plotting_io.small_png(data)
    assert len(small) < len(data) * 0.6  # noise is the worst case: real figures are under 0.35
    new = np.asarray(Image.open(io.BytesIO(small)).convert("RGB")).astype(int)
    assert new.shape == pixels.shape
    assert np.abs(new - pixels).mean() < 5
    assert np.abs(new[50:58, 50:62] - pixels[50:58, 50:62].astype(int)).max() < 20  # the blue is still blue


def test_transparent_is_left_as_it_is():
    pixels = np.zeros((20, 20, 4), "uint8")
    assert plotting_io.small_png(png(pixels)) == png(pixels)
