"""Text-to-image generation, loaded once and reused across the whole run.

The original scripts reloaded the entire diffusion pipeline from disk/hub
on every single loop iteration (inside ``while True:``), which meant every
one-minute refresh paid the full model-load cost again. Here the pipeline
is loaded once, in :meth:`ImageGenerator.__init__`, and reused for every
:meth:`ImageGenerator.generate` call.

Most models (SDXL, SDXL-Turbo, SDXL-Lightning, ...) load fine through
diffusers' generic ``AutoPipelineForText2Image`` - that's the "auto"
pipeline below. A few newer models ship their own pipeline class instead;
Z-Image-Turbo (see config.example.toml) is the one currently supported here
via ``pipeline = "z-image"``.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def select_device(preference: str) -> str:
    """Resolve "auto" to the best available torch device string."""
    import torch

    if preference != "auto":
        return preference
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# Per-pipeline default dtype, used when generation.dtype = "auto". fp16 is
# fast and well supported on CUDA for the "auto" (SDXL-family) pipelines.
# Z-Image-Turbo's own model card recommends bfloat16 - note that on
# pre-Ampere NVIDIA GPUs (e.g. Turing/RTX 20-series, which includes the
# 2080 Ti) bf16 has no dedicated tensor-core acceleration the way fp16
# does, so it may run slower there than fp16; override with
# `generation.dtype = "float16"` in config.toml if you hit that.
_DEFAULT_DTYPE_BY_PIPELINE = {
    "auto": "float16",
    "z-image": "bfloat16",
}


def _resolve_dtype(pipeline: str, device: str, dtype_override: str):
    import torch

    if device != "cuda":
        # fp16/bf16 are flaky-to-unsupported on CPU and inconsistent on MPS;
        # fall back to fp32 for correctness over speed on those devices.
        return torch.float32

    name = dtype_override if dtype_override != "auto" else _DEFAULT_DTYPE_BY_PIPELINE.get(pipeline, "float16")
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


class ImageGenerator:
    """Wraps a diffusers text-to-image pipeline, loaded once and reused."""

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        pipeline: str = "auto",
        dtype: str = "auto",
        huggingface_token: str | None = None,
    ) -> None:
        import torch

        self.device = select_device(device)
        self.dtype = _resolve_dtype(pipeline, self.device, dtype)
        logger.info("Loading %s onto %s (%s, pipeline=%s)...", model_id, self.device, self.dtype, pipeline)

        kwargs: dict = {"torch_dtype": self.dtype}
        if huggingface_token:
            kwargs["token"] = huggingface_token

        if pipeline == "z-image":
            from diffusers import ZImagePipeline

            self.pipe = ZImagePipeline.from_pretrained(model_id, **kwargs)
        else:
            from diffusers import AutoPipelineForText2Image

            # variant="fp16" only makes sense for SDXL-style checkpoints
            # that ship separate fp16-variant weight files.
            if self.dtype == torch.float16:
                kwargs["variant"] = "fp16"
            self.pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)

        self.pipe.to(self.device)
        logger.info("Model loaded.")

    def generate(
        self,
        prompt: str,
        *,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int | None = None,
    ):
        """Generate a single PIL image for ``prompt``."""
        import torch

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        result = self.pipe(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=int(width),
            height=int(height),
            generator=generator,
        )
        return result.images[0]
