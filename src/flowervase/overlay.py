"""Draws the current-time text overlay onto a generated image.

The original scripts loaded a specific font file, ``Umpush-Bold.ttf``, that
was never actually included anywhere in the project - so the overlay step
crashed with ``OSError`` on every run, right after paying for a GPU
generation. Here, a custom font is optional (``display.font_path`` in the
config); if it's not set or can't be found, Pillow's built-in scalable
default font is used instead, so this step can never fail for a missing
file.
"""

from __future__ import annotations

import logging
from datetime import datetime

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)

_TINT_COLOR = (0, 0, 0)  # black
_TRANSPARENCY = 0.2
_TEXT_COLOR = "goldenrod"


def _load_font(font_path: str | None, font_size: int) -> ImageFont.ImageFont:
    if font_path:
        try:
            return ImageFont.truetype(font_path, font_size)
        except OSError:
            logger.warning("Could not load font %r; falling back to the default font.", font_path)
    try:
        # Pillow >= 10.1 supports a scalable default font via `size=`.
        return ImageFont.load_default(size=font_size)
    except TypeError:
        # Older Pillow: load_default() has no `size` argument (fixed small bitmap font).
        return ImageFont.load_default()


def draw_clock_overlay(
    image: Image.Image,
    now: datetime,
    *,
    font_path: str | None = None,
    font_size: int = 36,
) -> Image.Image:
    """Return a copy of ``image`` with the current time stamped in a bar
    along the bottom edge."""
    text = now.strftime("%-I:%M %p")
    font = _load_font(font_path, font_size)

    image = image.convert("RGBA")
    overlay = Image.new("RGBA", image.size, _TINT_COLOR + (0,))
    draw = ImageDraw.Draw(overlay)

    _, _, w, h = draw.textbbox((0, 0), text, font=font)
    opacity = int(255 * _TRANSPARENCY)

    # Anchored to the bottom of the image, spanning its full width. (The
    # original script's version of this math used a hardcoded `1920/2` for
    # the vertical position, which happened to equal the real image height
    # since it generated at half resolution - carrying that forward as a
    # literal `image.height / 2` here was a bug: it put the bar at the
    # vertical *middle* of the image instead of the bottom edge. A second,
    # separate bug capped the bar at a hardcoded 512px wide - fine for the
    # 512px-wide SDXL-Turbo default, but left a gap on wider images like
    # Z-Image-Turbo's 768px preset.)
    bar_width = image.width
    draw.rectangle(((0, image.height - h - 10), (bar_width, image.height)), fill=_TINT_COLOR + (opacity,))
    draw.text((bar_width / 2 - w / 2, image.height - h - 15), text, fill=_TEXT_COLOR, font=font)

    composited = Image.alpha_composite(image, overlay)
    return composited.convert("RGB")
