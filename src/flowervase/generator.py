"""Text-to-image generation, loaded once and reused across the whole run.

The original scripts reloaded the entire diffusion pipeline from disk/hub
on every single loop iteration (inside ``while True:``), which meant every
one-minute refresh paid the full model-load cost again. Here the pipeline
is loaded once, in :meth:`ImageGenerator.__init__`, and reused for every
:meth:`ImageGenerator.generate` call.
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


def _dtype_for(device: str):
    import torch

    # fp16 is fast and well supported on CUDA. It's flaky on MPS and
    # unsupported on CPU, so both fall back to fp32 for correctness over speed.
    if device == "cuda":
        return torch.float16
    return torch.float32


class ImageGenerator:
    """Wraps a diffusers text-to-image pipeline, loaded once and reused."""

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        huggingface_token: str | None = None,
    ) -> None:
        import torch
        from diffusers import AutoPipelineForText2Image

        self.device = select_device(device)
        self.dtype = _dtype_for(self.device)
        logger.info("Loading %s onto %s (%s)...", model_id, self.device, self.dtype)

        kwargs: dict = {"torch_dtype": self.dtype}
        if self.dtype == torch.float16:
            kwargs["variant"] = "fp16"
        if huggingface_token:
            kwargs["token"] = huggingface_token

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
