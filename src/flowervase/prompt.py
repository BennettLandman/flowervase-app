"""Assembles the four ingredients (time, weather, bouquet, wilting) into
the final text-to-image prompt, using the configurable template."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from . import bouquet, timeofday, weather
from .config import Config

if TYPE_CHECKING:
    # Only needed for the type hint below - keeps `prompt.PromptContext`
    # (used by screenshots.py) importable without astral installed.
    from astral import LocationInfo


@dataclass
class PromptContext:
    """The individual pieces that went into a prompt, kept around for logging."""

    time_phrase: str
    weather_description: str
    bouquet_sentence: str
    wilting_sentence: str
    prompt: str


def build_prompt(config: Config, location: LocationInfo, now: datetime) -> PromptContext:
    time_phrase = timeofday.time_of_day_phrase(now, location)

    weather_code = None
    if config.weather.enabled:
        weather_code = weather.fetch_current_weather_code(
            config.location.latitude,
            config.location.longitude,
            timeout_seconds=config.weather.request_timeout_seconds,
        )
    weather_description = weather.describe_weather_code(weather_code)

    rng = bouquet.make_bouquet_rng(now, config.generation.bouquet_reseed_seconds)
    bouquet_sentence = bouquet.seasonal_bouquet_sentence(now.date(), rng)
    wilting_sentence = bouquet.wilting_description(now.date())

    prompt = config.generation.prompt_template.format(
        time_phrase=time_phrase,
        weather=weather_description,
        bouquet=bouquet_sentence,
        wilting=wilting_sentence,
        city=config.location.city,
    )

    return PromptContext(
        time_phrase=time_phrase,
        weather_description=weather_description,
        bouquet_sentence=bouquet_sentence,
        wilting_sentence=wilting_sentence,
        prompt=prompt,
    )
