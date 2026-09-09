"""Generates a set of representative sample images for documentation
(e.g. the project README), without needing a live weather API call or the
real current date/time.

Rather than running the live app and hoping to catch a variety of
interesting moments, this builds one image per day of the week - reusing
the day-of-week "wilting" feature (fresh Monday, wilted Sunday) as a
natural way to also show off a spread of times of day, weather, and
seasonal bouquets in a single, reproducible batch. Requires the same GPU
(or Apple Silicon) setup as `flowervase run` - see the README.
"""

from __future__ import annotations

import hashlib
import logging
import random
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path

from . import bouquet, weather
from .config import Config
from .prompt import PromptContext

logger = logging.getLogger(__name__)

# Any real Monday works here; it's only ever used to compute a date with a
# specific weekday(), never displayed or otherwise meaningful.
_REFERENCE_MONDAY = date(2024, 1, 1)
# Day 15 of an arbitrary non-leap year, used only to get a date with a
# specific month() for seasonal bouquet selection.
_REFERENCE_YEAR = 2026


@dataclass(frozen=True)
class Scene:
    key: str
    caption: str
    weekday: int  # 0 = Monday ... 6 = Sunday - drives the wilting stage
    month: int  # drives which season's flowers are picked
    weather_code: int
    time_phrase: str
    clock_hour: int
    clock_minute: int


# One scene per day of the week, so the gallery doubles as a demonstration
# of the wilting progression (Monday fresh -> Sunday fully wilted) while
# also covering all six time-of-day phrases, a spread of seasons, and a
# spread of weather - including 82 ("violent rain showers"), the code that
# the original scripts' debug override used to hardcode regardless of
# actual weather.
DEFAULT_SCENES: list[Scene] = [
    Scene("monday-sunrise", "Monday, at sunrise - fresh bouquet", 0, 4, 1, "at sunrise", 6, 20),
    Scene("tuesday-morning", "Tuesday, in the morning", 1, 7, 0, "in the morning", 9, 10),
    Scene("wednesday-midday", "Wednesday, at midday", 2, 10, 51, "at midday", 12, 30),
    Scene("thursday-afternoon", "Thursday, in the afternoon", 3, 1, 71, "in the afternoon", 15, 40),
    Scene("friday-sunset", "Friday, at sunset", 4, 4, 82, "at sunset", 19, 35),
    Scene("saturday-night", "Saturday, at night", 5, 7, 95, "at night", 22, 50),
    Scene("sunday-wilted", "Sunday, in the morning - fully wilted", 6, 10, 3, "in the morning", 10, 0),
]

SCENES_BY_KEY: dict[str, Scene] = {scene.key: scene for scene in DEFAULT_SCENES}


def _weekday_date(weekday: int) -> date:
    return _REFERENCE_MONDAY + timedelta(days=weekday)


def _month_date(month: int) -> date:
    return date(_REFERENCE_YEAR, month, 15)


def _stable_seed(key: str) -> int:
    """A deterministic 32-bit seed derived from a scene key.

    Deliberately not Python's builtin hash(), which is randomized per
    process (PYTHONHASHSEED) for str values - that would make each
    `flowervase screenshots` run pick a different image for the same scene.
    """
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def scene_overlay_time(scene: Scene) -> datetime:
    """A synthetic timestamp for the clock overlay - any date, the scene's clock time."""
    return datetime.combine(_month_date(scene.month), time(scene.clock_hour, scene.clock_minute))


def build_scene_prompt(config: Config, scene: Scene) -> PromptContext:
    """Build the same kind of PromptContext app.py builds, from a fixed scene
    instead of the live date/time/weather - so screenshots are reproducible.
    """
    weather_description = weather.describe_weather_code(scene.weather_code)

    # Seeded by the scene's own key so re-running `flowervase screenshots`
    # reproduces the same bouquet choice each time, rather than a new random
    # one on every run.
    rng = random.Random(scene.key)
    bouquet_sentence = bouquet.seasonal_bouquet_sentence(_month_date(scene.month), rng)
    wilting_sentence = bouquet.wilting_description(_weekday_date(scene.weekday))

    prompt = config.generation.prompt_template.format(
        time_phrase=scene.time_phrase,
        weather=weather_description,
        bouquet=bouquet_sentence,
        wilting=wilting_sentence,
        city=config.location.city,
    )

    return PromptContext(
        time_phrase=scene.time_phrase,
        weather_description=weather_description,
        bouquet_sentence=bouquet_sentence,
        wilting_sentence=wilting_sentence,
        prompt=prompt,
    )


def generate_screenshots(
    config: Config,
    *,
    scenes: list[Scene] | None = None,
    out_dir: Path,
    device_override: str | None = None,
    dry_run: bool = False,
) -> list[Path]:
    """Generate one image per scene and save it to out_dir/<scene.key>.png.

    Returns the list of paths written (empty in dry-run mode, where only
    the prompts are logged).
    """
    scenes = scenes if scenes is not None else DEFAULT_SCENES
    out_dir.mkdir(parents=True, exist_ok=True)

    contexts = {scene.key: build_scene_prompt(config, scene) for scene in scenes}
    for scene in scenes:
        logger.info("[%s] %s", scene.key, contexts[scene.key].prompt)

    if dry_run:
        return []

    from .generator import ImageGenerator
    from .overlay import draw_clock_overlay

    generator = ImageGenerator(
        config.generation.model,
        device=device_override or config.generation.device,
        pipeline=config.generation.pipeline,
        dtype=config.generation.dtype,
        huggingface_token=config.generation.huggingface_token,
        attention_slicing=config.generation.attention_slicing,
        vae_tiling=config.generation.vae_tiling,
        cpu_offload=config.generation.cpu_offload,
        quantization=config.generation.quantization,
        num_inference_steps=config.generation.num_inference_steps,
    )

    written: list[Path] = []
    for i, scene in enumerate(scenes, start=1):
        logger.info("Generating %d/%d: %s", i, len(scenes), scene.key)
        ctx = contexts[scene.key]
        image = generator.generate(
            ctx.prompt,
            width=config.generation.width,
            height=config.generation.height,
            num_inference_steps=config.generation.num_inference_steps,
            guidance_scale=config.generation.guidance_scale,
            seed=_stable_seed(scene.key),
        )
        if config.display.show_clock_overlay:
            image = draw_clock_overlay(
                image,
                scene_overlay_time(scene),
                font_path=config.display.font_path,
                font_size=config.display.font_size,
            )
        path = out_dir / f"{scene.key}.png"
        image.save(path)
        written.append(path)

    return written


def build_contact_sheet(
    image_paths: list[Path],
    captions: list[str],
    out_path: Path,
    *,
    columns: int = 4,
    thumb_width: int = 220,
) -> Path:
    """Tile the given images (with captions underneath) into one grid image."""
    from PIL import Image, ImageDraw, ImageFont

    if not image_paths:
        raise ValueError("No images to build a contact sheet from.")

    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()

    thumbs = []
    for path in image_paths:
        img = Image.open(path).convert("RGB")
        ratio = thumb_width / img.width
        thumb = img.resize((thumb_width, int(img.height * ratio)))
        thumbs.append(thumb)

    row_count = -(-len(thumbs) // columns)  # ceil division
    caption_height = 22
    cell_height = max(t.height for t in thumbs) + caption_height
    padding = 12

    sheet_width = columns * thumb_width + (columns + 1) * padding
    sheet_height = row_count * cell_height + (row_count + 1) * padding

    sheet = Image.new("RGB", (sheet_width, sheet_height), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)

    for i, (thumb, caption) in enumerate(zip(thumbs, captions)):
        col, row = i % columns, i // columns
        x = padding + col * (thumb_width + padding)
        y = padding + row * (cell_height + padding)
        sheet.paste(thumb, (x, y))
        draw.text((x, y + thumb.height + 4), caption, fill="white", font=font)

    sheet.save(out_path)
    return out_path
