"""Current weather lookup via Open-Meteo.

This mirrors what the original scripts did, with one important fix: the
original ``getWeather()`` fetched the real weather code and then
immediately overwrote it with a hardcoded ``82`` ("violent rain showers")
before returning - almost certainly a leftover debug line, since it made
the app describe rainstorms no matter the actual weather. That override
is gone here; the fetched code is used as-is.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# WMO weather interpretation codes, as used by Open-Meteo.
# https://open-meteo.com/en/docs (see "WMO Weather interpretation codes")
_WEATHER_CODE_DESCRIPTIONS: dict[int, str] = {
    0: "clear skies",
    1: "mostly clear skies",
    2: "partly cloudy",
    3: "overcast",
    45: "foggy",
    48: "heavy fog",
    51: "light drizzle",
    52: "moderate drizzle",
    55: "heavy drizzle",
    56: "light freezing drizzle",
    57: "heavy freezing drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "freezing heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    77: "heavy snow grains",
    80: "slight rain showers",
    81: "moderate rain showers",
    82: "violent rain showers",
    85: "light snow showers",
    86: "heavy snow showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "thunderstorm with heavy hail",
}

# Used when Open-Meteo returns a code we don't have a phrase for, or when
# the request fails outright - the show must go on even if the weather API
# is briefly unavailable.
FALLBACK_DESCRIPTION = "changing skies"


def describe_weather_code(code: int | None) -> str:
    """Map a WMO weather code to a short descriptive phrase."""
    if code is None:
        return FALLBACK_DESCRIPTION
    return _WEATHER_CODE_DESCRIPTIONS.get(int(code), FALLBACK_DESCRIPTION)


def fetch_current_weather_code(
    latitude: float,
    longitude: float,
    *,
    timeout_seconds: int = 10,
    cache_path: str = ".flowervase_weather_cache",
) -> int | None:
    """Fetch the current WMO weather code for a location from Open-Meteo.

    Returns ``None`` (rather than raising) on any network or parsing
    failure, so a single flaky request never crashes the whole app - the
    caller falls back to a generic description via
    :func:`describe_weather_code`.
    """
    try:
        import openmeteo_requests
        import requests_cache
        from retry_requests import retry
    except ImportError:
        logger.warning("Weather dependencies not installed; skipping weather lookup.")
        return None

    try:
        cache_session = requests_cache.CachedSession(cache_path, expire_after=3600)
        retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
        client = openmeteo_requests.Client(session=retry_session)

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": "weather_code",
            "timeout": timeout_seconds,
        }
        responses = client.weather_api(url, params=params)
        current = responses[0].Current()
        return int(current.Variables(0).Value())
    except Exception:  # noqa: BLE001 - any failure here should degrade, not crash
        logger.warning("Could not fetch current weather; using a generic description.", exc_info=True)
        return None
