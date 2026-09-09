"""Configuration loading for flowervase.

Everything a person needs to change to point flowervase at a different
city, model, screen, or output location lives in one TOML file. See
``config/config.example.toml`` for a fully commented template.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - project requires >=3.11
    import tomli as tomllib  # type: ignore[no-redef]


class ConfigError(Exception):
    """Raised when a config file is missing, malformed, or invalid."""


def _expand(path_str: str) -> Path:
    return Path(os.path.expanduser(os.path.expandvars(path_str)))


@dataclass
class LocationConfig:
    city: str = "Nashville"
    region: str = "Tennessee"
    country: str = "United States"
    latitude: float = 36.1659
    longitude: float = -86.7844
    timezone: str = "America/Chicago"


_KNOWN_PIPELINES = {"auto", "z-image", "sdxl-lightning"}
_KNOWN_CPU_OFFLOAD = {"none", "model", "sequential"}
_KNOWN_QUANTIZATION = {"none", "4bit", "8bit"}
# SDXL-Lightning ships four distilled checkpoints, one per step count -
# generation.num_inference_steps picks which one gets loaded (see
# generator.py), so it can't be an arbitrary positive int for this pipeline.
_SDXL_LIGHTNING_STEPS = {1, 2, 4, 8}


@dataclass
class GenerationConfig:
    model: str = "stabilityai/sdxl-turbo"
    device: str = "auto"  # auto | cuda | mps | cpu
    # Which diffusers pipeline class to load the model with. "auto" uses
    # AutoPipelineForText2Image, which works for SDXL/SDXL-Turbo-style
    # self-contained checkpoints. A few models need something else - set
    # this to match when using one of those (see config.example.toml):
    # "z-image" for Tongyi-MAI/Z-Image-Turbo, or "sdxl-lightning" for a
    # SDXL-Lightning UNet layered onto a base SDXL pipeline (model = the
    # base SDXL checkpoint, not SDXL-Lightning itself).
    pipeline: str = "auto"
    dtype: str = "auto"  # auto | float16 | bfloat16 | float32
    width: int = 512
    height: int = 960
    num_inference_steps: int = 1
    guidance_scale: float = 0.0
    seed: int | None = None
    huggingface_token: str | None = None
    # VRAM-saving knobs - see "Reducing VRAM usage" in the README.
    # Attention slicing and VAE tiling are effectively free; leave them on.
    attention_slicing: bool = True
    vae_tiling: bool = True
    # none | model | sequential - the big lever for a GPU that's genuinely
    # too small for a model at full speed. Costs real generation speed;
    # "sequential" costs a lot of it. CUDA-only, ignored elsewhere.
    cpu_offload: str = "none"
    # none | 4bit | 8bit - loads the model's weights themselves in reduced
    # precision via bitsandbytes, instead of just managing where fp16/bf16
    # weights live. The biggest single VRAM reduction available, at some
    # image-quality cost. Only wired up for pipeline = "z-image" right now;
    # requires the "quantization" extra (see pyproject.toml). Combinable
    # with cpu_offload = "model" (often necessary together, not just
    # either/or - quantization alone was observed over budget on an 11GB
    # card); not combinable with cpu_offload = "sequential".
    quantization: str = "none"
    prompt_template: str = (
        "Modern black glass vase with a bouquet sitting on a table outside "
        "{time_phrase}. The weather is {weather}. {bouquet} {wilting} "
        "The skyline of the city of {city} is in the background."
    )
    bouquet_reseed_seconds: int = 3600

    def __post_init__(self) -> None:
        if self.device not in {"auto", "cuda", "mps", "cpu"}:
            raise ConfigError(
                f"generation.device must be one of auto/cuda/mps/cpu, got {self.device!r}"
            )
        if self.pipeline not in _KNOWN_PIPELINES:
            raise ConfigError(
                f"generation.pipeline must be one of {sorted(_KNOWN_PIPELINES)}, got {self.pipeline!r}"
            )
        if self.dtype not in {"auto", "float16", "bfloat16", "float32"}:
            raise ConfigError(
                f"generation.dtype must be one of auto/float16/bfloat16/float32, got {self.dtype!r}"
            )
        if self.cpu_offload not in _KNOWN_CPU_OFFLOAD:
            raise ConfigError(
                f"generation.cpu_offload must be one of {sorted(_KNOWN_CPU_OFFLOAD)}, got {self.cpu_offload!r}"
            )
        if self.quantization not in _KNOWN_QUANTIZATION:
            raise ConfigError(
                f"generation.quantization must be one of {sorted(_KNOWN_QUANTIZATION)}, got {self.quantization!r}"
            )
        if self.quantization != "none" and self.pipeline != "z-image":
            raise ConfigError(
                "generation.quantization is currently only supported with pipeline = \"z-image\" "
                f"(got pipeline={self.pipeline!r}, quantization={self.quantization!r})"
            )
        if self.quantization != "none" and self.cpu_offload == "sequential":
            raise ConfigError(
                "generation.quantization is not currently combinable with "
                'generation.cpu_offload = "sequential" (unverified - no published recipe for it); '
                '"model" is fine and often necessary together with quantization.'
            )
        if self.pipeline == "sdxl-lightning":
            if self.num_inference_steps not in _SDXL_LIGHTNING_STEPS:
                raise ConfigError(
                    "generation.num_inference_steps must be one of "
                    f"{sorted(_SDXL_LIGHTNING_STEPS)} for pipeline = \"sdxl-lightning\" (it "
                    f"selects which published checkpoint to load), got {self.num_inference_steps!r}"
                )
            if self.guidance_scale != 0.0:
                raise ConfigError(
                    "generation.guidance_scale must be 0.0 for pipeline = \"sdxl-lightning\" "
                    f"(the published checkpoints are distilled for CFG-free sampling), got "
                    f"{self.guidance_scale!r}"
                )
        if self.num_inference_steps < 1:
            raise ConfigError("generation.num_inference_steps must be >= 1")
        if self.width <= 0 or self.height <= 0:
            raise ConfigError("generation.width and generation.height must be positive")


@dataclass
class DisplayConfig:
    mode: str = "fullscreen"  # fullscreen | window | none
    monitor_index: int = 0
    show_clock_overlay: bool = True
    font_path: str | None = None
    font_size: int = 36

    def __post_init__(self) -> None:
        if self.mode not in {"fullscreen", "window", "none"}:
            raise ConfigError("display.mode must be one of fullscreen/window/none")


@dataclass
class OutputConfig:
    image_path: Path = field(default_factory=lambda: _expand("~/.local/share/flowervase/foo.png"))
    log_dir: Path = field(default_factory=lambda: _expand("~/.local/share/flowervase/flower-log"))
    save_history: bool = True


@dataclass
class WeatherConfig:
    enabled: bool = True
    request_timeout_seconds: int = 10


@dataclass
class ScheduleConfig:
    align_to_minute: bool = True
    refresh_seconds: int = 60
    error_backoff_seconds: int = 15


@dataclass
class Config:
    location: LocationConfig = field(default_factory=LocationConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        path = Path(path).expanduser()
        if not path.is_file():
            raise ConfigError(
                f"Config file not found: {path}\n"
                f"Run `flowervase init --path {path}` to create one from the template."
            )
        try:
            with path.open("rb") as f:
                raw = tomllib.load(f)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigError(f"Could not parse {path}: {exc}") from exc
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Config":
        location = LocationConfig(**raw.get("location", {}))
        generation = GenerationConfig(**raw.get("generation", {}))
        display = DisplayConfig(**raw.get("display", {}))

        output_raw = dict(raw.get("output", {}))
        if "image_path" in output_raw:
            output_raw["image_path"] = _expand(output_raw["image_path"])
        if "log_dir" in output_raw:
            output_raw["log_dir"] = _expand(output_raw["log_dir"])
        output = OutputConfig(**output_raw)

        weather = WeatherConfig(**raw.get("weather", {}))
        schedule = ScheduleConfig(**raw.get("schedule", {}))

        # A token can also come from the environment; env var wins only if the
        # config left it unset, so a shared config.toml never needs a secret in it.
        if not generation.huggingface_token:
            generation.huggingface_token = os.environ.get("HUGGINGFACE_TOKEN") or os.environ.get(
                "HF_TOKEN"
            )

        return cls(
            location=location,
            generation=generation,
            display=display,
            output=output,
            weather=weather,
            schedule=schedule,
        )
