"""Regression tests for the clock overlay bar - it must always span the
full width of the image, at any resolution (see the git history for two
separate bugs here: a vertical-position bug and a hardcoded 512px cap)."""

from datetime import datetime

from PIL import Image

from flowervase.overlay import draw_clock_overlay


def _bar_spans_full_width(image_width: int, image_height: int) -> bool:
    """True if the tinted bar extends all the way to the image's right edge."""
    background = (40, 80, 40)
    image = Image.new("RGB", (image_width, image_height), background)
    result = draw_clock_overlay(image, datetime(2026, 9, 8, 14, 30))

    assert result.size == (image_width, image_height)

    # Sample near the bottom-right corner, a few pixels in from the true
    # edge to avoid anti-aliasing right at the border.
    sample = result.getpixel((image_width - 3, image_height - 3))
    return sample != background


def test_bar_spans_full_width_at_z_image_resolution():
    # 768x1344 (Z-Image-Turbo's 9:16 preset) - this is exactly the
    # resolution that exposed the hardcoded-512px-cap bug.
    assert _bar_spans_full_width(768, 1344)


def test_bar_spans_full_width_at_default_resolution():
    # 512x960 (the SDXL-Turbo default) - the width the old hardcoded cap
    # happened to match, so this must keep passing too.
    assert _bar_spans_full_width(512, 960)


def test_bar_is_anchored_to_the_bottom_not_the_middle():
    # Regression for the very first overlay bug: the bar must be near the
    # bottom edge, not the vertical middle of the image.
    background = (40, 80, 40)
    height = 960
    image = Image.new("RGB", (512, height), background)
    result = draw_clock_overlay(image, datetime(2026, 9, 8, 14, 30))

    middle_pixel = result.getpixel((10, height // 2))
    bottom_pixel = result.getpixel((10, height - 3))

    assert middle_pixel == background  # untouched
    assert bottom_pixel != background  # tinted by the bar
