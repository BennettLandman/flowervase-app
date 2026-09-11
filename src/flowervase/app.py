"""The main run loop: generate, overlay, save, display, sleep, repeat."""

from __future__ import annotations

import logging
import time
from datetime import datetime

from .config import Config
from .display import Display
from .generator import ImageGenerator
from .overlay import draw_clock_overlay
from .prompt import build_prompt
from .timeofday import make_location

logger = logging.getLogger(__name__)


def _sleep_until_next_cycle(config: Config, cycle_started_at: float) -> None:
    if config.schedule.align_to_minute:
        seconds_to_sleep = 60 - datetime.now().second
    else:
        elapsed = time.monotonic() - cycle_started_at
        seconds_to_sleep = max(config.schedule.refresh_seconds - elapsed, 0)
    if seconds_to_sleep > 0:
        time.sleep(seconds_to_sleep)


def run(config: Config, *, once: bool = False, dry_run: bool = False) -> None:
    """Run the generate/display loop.

    :param once: generate and display a single image, then return, instead
        of looping forever. Useful for testing a config/deployment.
    :param dry_run: build and log the prompt without generating an image or
        opening a display window. Useful for testing on a machine with no
        GPU (or no diffusers/torch install) at all.
    """
    location = make_location(
        config.location.city,
        config.location.region,
        config.location.country,
        config.location.latitude,
        config.location.longitude,
        config.location.timezone,
    )

    config.output.image_path.parent.mkdir(parents=True, exist_ok=True)
    if config.output.save_history:
        config.output.log_dir.mkdir(parents=True, exist_ok=True)

    generator = None
    display = None
    if not dry_run:
        generator = ImageGenerator(
            config.generation.model,
            device=config.generation.device,
            pipeline=config.generation.pipeline,
            dtype=config.generation.dtype,
            huggingface_token=config.generation.huggingface_token,
            attention_slicing=config.generation.attention_slicing,
            vae_tiling=config.generation.vae_tiling,
            cpu_offload=config.generation.cpu_offload,
            quantization=config.generation.quantization,
            num_inference_steps=config.generation.num_inference_steps,
        )
        display = Display(config.display)

    try:
        while True:
            cycle_started_at = time.monotonic()
            try:
                _run_one_cycle(config, location, generator, display, dry_run=dry_run)
            except Exception:  # noqa: BLE001 - one bad cycle should never kill the process
                logger.exception("Cycle failed; will retry after a short backoff.")
                time.sleep(config.schedule.error_backoff_seconds)
                continue

            if once:
                return
            if display is not None and display.poll_quit():
                logger.info("Quit requested; exiting.")
                return
            _sleep_until_next_cycle(config, cycle_started_at)
            if display is not None and display.poll_quit():
                logger.info("Quit requested; exiting.")
                return
    finally:
        if display is not None:
            display.close()


def _run_one_cycle(config: Config, location, generator, display, *, dry_run: bool) -> None:
    now = datetime.now()
    ctx = build_prompt(config, location, now)
    logger.info("Prompt: %s", ctx.prompt)

    if dry_run:
        return

    image = generator.generate(
        ctx.prompt,
        width=config.generation.width,
        height=config.generation.height,
        num_inference_steps=config.generation.num_inference_steps,
        guidance_scale=config.generation.guidance_scale,
        seed=config.generation.seed,
    )

    if config.display.show_clock_overlay:
        image = draw_clock_overlay(
            image,
            now,
            font_path=config.display.font_path,
            font_size=config.display.font_size,
        )

    image.save(config.output.image_path)
    if config.output.save_history:
        history_path = config.output.log_dir / f"{now.strftime('%Y%m%d-%H%M%S')}.jpg"
        image.convert("RGB").save(history_path)
        # Same name as the jpeg, .txt instead - lets you check, for any saved
        # image, exactly what prompt (including the time-of-day phrase) produced it.
        history_path.with_suffix(".txt").write_text(ctx.prompt + "\n", encoding="utf-8")

    if display is not None:
        display.show(str(config.output.image_path))
