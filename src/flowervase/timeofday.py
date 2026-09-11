"""Descriptive time-of-day phrase, based on sunrise/sunset for a location.

Ported from the original ``getTimeString`` in foo13.py, with two changes:
the returned phrase has no leading/trailing space or period (the prompt
template controls punctuation, instead of relying on string concatenation
that produced "outside  at night.The weather is..." double-spacing and
missing sentence breaks in the original), and a sun-position calculation
that fails (e.g. for locations near the poles during part of the year,
where sunrise/sunset may not occur) is caught and degrades to a generic
phrase instead of crashing the app.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from astral import LocationInfo
from astral.sun import sun

logger = logging.getLogger(__name__)

FALLBACK_PHRASE = "outside"


def make_location(
    city: str, region: str, country: str, latitude: float, longitude: float, timezone: str = "UTC"
) -> LocationInfo:
    # `country` isn't a field astral's LocationInfo has (it only takes name,
    # region, timezone, latitude, longitude) and nothing reads it back off
    # the object afterwards, so it's accepted here for a readable call site
    # but not forwarded. Previously it was being passed positionally into
    # LocationInfo's *timezone* slot instead - a second, independent cause
    # of the day/night mismatch bug, dormant only because nothing used to
    # read location.timezone either.
    return LocationInfo(city, region, timezone, latitude=latitude, longitude=longitude)


def time_of_day_phrase(now: datetime, location: LocationInfo) -> str:
    """Return a short phrase like "at sunrise" or "in the afternoon"."""
    try:
        # astral's sun() defaults to UTC when no tzinfo is given, regardless of
        # LocationInfo's own timezone field. Without this, sun_times below would
        # come back several hours off from the naive local `now` passed in
        # (e.g. real 7:41am local reading as "night" for a UTC-5 location,
        # since dawn/sunrise would be expressed in UTC clock digits).
        sun_times = sun(location.observer, now, tzinfo=ZoneInfo(location.timezone))
    except Exception:  # noqa: BLE001 - astral can raise ValueError for no sunrise/sunset
        logger.warning("Could not compute sun position; using a generic time phrase.", exc_info=True)
        return FALLBACK_PHRASE

    def naive(key: str) -> datetime:
        return sun_times[key].replace(tzinfo=None)

    if now < naive("dawn") - timedelta(seconds=1800):
        return "at night"
    if now < naive("sunrise") + timedelta(seconds=1800):
        return "at sunrise"
    if now < naive("noon") - timedelta(seconds=3600):
        return "in the morning"
    if now < naive("noon") + timedelta(seconds=3600):
        return "at midday"
    if now < naive("sunset") - timedelta(seconds=1800):
        return "in the afternoon"
    if now < naive("dusk") + timedelta(seconds=1800):
        return "at sunset"
    return "at night"
