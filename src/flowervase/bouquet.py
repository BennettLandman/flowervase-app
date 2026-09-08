"""Seasonal bouquet description and day-of-week wilting text.

Ported from foo13.py's ``create_bouquet_sentence`` and ``flower_description``.
Two behaviors are preserved deliberately even though they look a little odd:

- The bouquet is reseeded on a fixed cadence (every hour, by default - see
  ``bouquet_reseed_seconds`` in the config) rather than once per calendar
  day, even though the original function's name and docstring said "each
  day". That's what the original code actually did, and it's a reasonable
  choice (rotates through combinations more often), so it's kept as the
  default here - just made configurable instead of hardcoded.
- flower_description()'s first dict (mapping day-of-week to more poetic
  "petals bright and full of life" -> "a memory of earlier days" text) was
  defined and then immediately overwritten by a second, plainer dict before
  the function returned - so only the second dict was ever actually used.
  Only that second (plainer) dict is kept here.
"""

from __future__ import annotations

import random
from datetime import date, datetime

FLOWERS_WINTER = ["white winter roses", "red camellias", "evergreens", "poinsettias", "holly berries", "snowdrops"]
FLOWERS_SPRING = ["tulips", "daffodils", "hyacinths", "cherry blossoms", "peonies", "forsythia"]
FLOWERS_SUMMER = ["sunflowers", "zinnias", "dahlias", "lavender", "roses", "lilies"]
FLOWERS_FALL = ["chrysanthemums", "asters", "goldenrod", "sedum", "marigolds", "ornamental kale"]

_MONTH_TO_FLOWERS = {
    1: FLOWERS_WINTER, 2: FLOWERS_WINTER,
    3: FLOWERS_SPRING, 4: FLOWERS_SPRING, 5: FLOWERS_SPRING, 6: FLOWERS_SPRING,
    7: FLOWERS_SUMMER, 8: FLOWERS_SUMMER,
    9: FLOWERS_FALL, 10: FLOWERS_FALL,
    11: FLOWERS_WINTER, 12: FLOWERS_WINTER,
}

# Keyed by datetime.weekday(): 0 = Monday ... 6 = Sunday.
WILTING_DESCRIPTIONS = {
    0: "The flowers are freshly bloomed.",
    1: "The flowers have slightly softened petals.",
    2: "The flowers are starting to curl at the edges.",
    3: "The flowers are drooping with muted, less vibrant colors.",
    4: "The flowers have wilted petals, some falling away.",
    5: "The flowers have fragile, shriveled petals.",
    6: "The flowers are fully wilted with crumpled petals.",
}


def seasonal_bouquet_sentence(when: date, rng: random.Random) -> str:
    """A one-sentence description of three randomly chosen in-season flowers."""
    flowers = _MONTH_TO_FLOWERS[when.month]
    a, b, c = rng.sample(flowers, 3)
    return f"The seasonal bouquet features {a}, {b}, and {c}."


def wilting_description(when: date) -> str:
    """How wilted the flowers look, based on day of week (fresh Monday, wilted Sunday)."""
    return WILTING_DESCRIPTIONS[when.weekday()]


def make_bouquet_rng(now: datetime, reseed_seconds: int) -> random.Random:
    """A Random instance that stays the same combination for ``reseed_seconds``
    at a time, then rotates - independent of the process's global random state.
    """
    bucket = int(now.timestamp() // max(reseed_seconds, 1))
    return random.Random(bucket)
