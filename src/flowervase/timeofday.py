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

from astral import LocationInfo
from astral.sun import sun

logger = logging.getLogger(__name__)

FALLBACK_PHRASE = "outside"


def make_location(city: str, region: str, country: str, latitude: float, longitude: float) -> LocationInfo:
    return LocationInfo(city, region, country, latitude=latitude, longitude=longitude)


def time_of_day_phrase(now: datetime, location: LocationInfo) -> str:
    """Return a short phrase like "at sunrise" or "in the afternoon"."""
    try:
        sun_times = sun(location.observer, now)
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
