"""Text-to-image generation, loaded once and reused across the whole run.

The original scripts reloaded the entire diffusion pipeline from disk/hub
on every single loop iteration (inside ``while True:``), which meant every
one-minute refresh paid the full model-load cost again. Here the pipeline
is loaded once, in :meth:`ImageGenerator.__init__`, and reused for every
:meth:`ImageGenerator.generate` call.

Most self-contained models (SDXL, SDXL-Turbo, ...) load fine through
diffusers' generic ``AutoPipelineForText2Image`` - that's the "auto"
pipeline below. A few models need something else:

* Z-Image-Turbo (see config.example.toml) ships its own pipeline class -
  ``pipeline = "z-image"``.
* SDXL-Lightning isn't a self-contained checkpoint at all - it's a UNet
  meant to replace the base SDXL pipeline's own UNet - so it's loaded via
  ``pipeline = "sdxl-lightning"``, following the loading recipe published
  at https://huggingface.co/ByteDance/SDXL-Lightning. ``generation.model``
  should be a base SDXL checkpoint (e.g.
  "stabilityai/stable-diffusion-xl-base-1.0"), not SDXL-Lightning itself.
  ``generation.num_inference_steps`` must be 1, 2, 4, or 8 - it picks
  which of the four published checkpoints to load, not just how the
  sampler runs, so it can't be changed per-generation the way it can for
  other pipelines.

VRAM footprint is kept down a few different ways, roughly in order of
"free" to "costs real speed":

* Memory-efficient attention (PyTorch's scaled_dot_product_attention) is
  used automatically by diffusers whenever torch>=2.0 is installed, which
  it always is here (see pyproject.toml) - no flag needed, and there's no
  separate xformers install to add on top of it.
* ``generation.attention_slicing`` and ``generation.vae_tiling`` (both on
  by default) trade a small amount of speed - often not even measurable -
  for meaningfully lower peak memory, especially at larger resolutions.
* ``generation.cpu_offload`` ("none" by default) is a lever for a GPU
  that's genuinely too small for a model at full speed: "model" keeps
  only the pipeline component that's actively running on the GPU at any
  moment (real memory savings, a real but usually modest speed cost from
  shuttling weights over PCIe each step); "sequential" offloads at a much
  finer grain for the smallest possible footprint, at a much larger speed
  cost - likely too slow for a once-a-minute refresh unless nothing else
  fits.
* ``generation.quantization`` ("none" by default; "4bit"/"8bit" via
  bitsandbytes) shrinks the model's weights themselves rather than just
  managing where full-precision weights live - the biggest single
  reduction available, at some image-quality cost. Currently only wired
  up for ``pipeline = "z-image"``, following the loading recipe the
  model's own authors published at
  https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/discussions/64. On a
  genuinely tight card, combine it with ``cpu_offload = "model"`` (also
  from that recipe) - quantization alone got observed peak VRAM on an
  11GB RTX 2080 Ti *over* budget at 768x1344/9 steps, so don't assume
  quantization alone is enough on a card that size; "sequential" isn't
  combinable with quantization (unverified, no published recipe for it).

See the "Reducing VRAM usage" section in the README for the full picture.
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
    "sdxl-lightning": "float16",
}


def _resolve_dtype(pipeline: str, device: str, dtype_override: str):
    import torch

    if device != "cuda":
        # fp16/bf16 are flaky-to-unsupported on CPU and inconsistent on MPS;
        # fall back to fp32 for correctness over speed on those devices.
        return torch.float32

    name = dtype_override if dtype_override != "auto" else _DEFAULT_DTYPE_BY_PIPELINE.get(pipeline, "float16")
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def _load_quantized_z_image_pipeline(
    model_id: str, dtype, quantization: str, token: str | None, device: str, offload_after_load: bool
):
    """Load Z-Image-Turbo with its transformer and text encoder quantized
    via bitsandbytes, following the loading recipe the model's own authors
    published at
    https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/discussions/64
    (community reports ~9.5GB peak VRAM quantized alone, ~5.4GB quantized
    + cpu_offload, vs. ~16GB unquantized - all on an RTX 3090; a smaller
    card can need the offload too, not just quantization alone).

    bitsandbytes quantization itself needs a CUDA kernel to produce the
    packed low-bit weights, so components are always loaded via
    ``device_map=device`` (straight onto the GPU) regardless of
    ``offload_after_load`` - there's no way to quantize directly onto CPU.
    When ``offload_after_load`` is set (cpu_offload = "model" alongside
    quantization), each component is moved back to CPU right after that
    load, matching the published recipe's own ``USE_CPU_OFFLOAD`` branch;
    the caller then calls ``pipe.enable_model_cpu_offload()`` instead of
    ``pipe.to(device)``, which manages GPU placement itself from there.

    Requires the "quantization" extra: pip install -e ".[z-image,quantization]"
    """
    from diffusers import AutoModel, ZImagePipeline
    from diffusers import BitsAndBytesConfig as DiffusersBitsAndBytesConfig
    from transformers import BitsAndBytesConfig as TransformersBitsAndBytesConfig

    if quantization == "4bit":
        bnb_kwargs: dict = {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_compute_dtype": dtype,
            "bnb_4bit_use_double_quant": True,
        }
    else:  # "8bit"
        bnb_kwargs = {"load_in_8bit": True}

    token_kwargs: dict = {"token": token} if token else {}

    # Skipping quantization on this specific module is part of the
    # published recipe - left as-is rather than guessed at.
    transformer_skip = {"llm_int8_skip_modules": ["transformer_blocks.0.img_mod"]} if quantization == "4bit" else {}
    transformer = AutoModel.from_pretrained(
        model_id,
        subfolder="transformer",
        quantization_config=DiffusersBitsAndBytesConfig(**bnb_kwargs, **transformer_skip),
        torch_dtype=dtype,
        device_map=device,
        **token_kwargs,
    )
    if offload_after_load:
        transformer = transformer.to("cpu")

    text_encoder = AutoModel.from_pretrained(
        model_id,
        subfolder="text_encoder",
        quantization_config=TransformersBitsAndBytesConfig(**bnb_kwargs),
        torch_dtype=dtype,
        device_map=device,
        **token_kwargs,
    )
    if offload_after_load:
        text_encoder = text_encoder.to("cpu")

    return ZImagePipeline.from_pretrained(
        model_id,
        transformer=transformer,
        text_encoder=text_encoder,
        torch_dtype=dtype,
        **token_kwargs,
    )


_LIGHTNING_REPO = "ByteDance/SDXL-Lightning"
_LIGHTNING_STEPS = (1, 2, 4, 8)


def _load_sdxl_lightning_pipeline(model_id: str, num_inference_steps: int, dtype, token: str | None, device: str):
    """Load SDXL-Lightning: a UNet checkpoint from ByteDance/SDXL-Lightning
    layered onto a base SDXL pipeline (``model_id``, e.g.
    "stabilityai/stable-diffusion-xl-base-1.0" - not SDXL-Lightning itself,
    which only publishes UNet weights, not a full pipeline), following the
    loading recipe published at
    https://huggingface.co/ByteDance/SDXL-Lightning

    Which of the four published checkpoints gets loaded is controlled by
    ``num_inference_steps`` (1/2/4/8, matching config.toml) rather than a
    separate setting - each checkpoint is distilled for exactly that many
    steps, so generation.num_inference_steps must match at call time too
    (ImageGenerator enforces this - see generate() below).
    """
    from diffusers import EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    if num_inference_steps not in _LIGHTNING_STEPS:
        raise RuntimeError(
            f"pipeline = \"sdxl-lightning\" requires generation.num_inference_steps to be one "
            f"of {_LIGHTNING_STEPS} (it selects which published checkpoint to load - see "
            f"https://huggingface.co/ByteDance/SDXL-Lightning), got {num_inference_steps!r}"
        )

    token_kwargs: dict = {"token": token} if token else {}

    ckpt = (
        "sdxl_lightning_1step_unet_x0.safetensors"
        if num_inference_steps == 1
        else f"sdxl_lightning_{num_inference_steps}step_unet.safetensors"
    )
    unet = UNet2DConditionModel.from_config(model_id, subfolder="unet", **token_kwargs).to(device, dtype)
    unet.load_state_dict(load_file(hf_hub_download(_LIGHTNING_REPO, ckpt), device=device))

    pipe_kwargs: dict = {"torch_dtype": dtype}
    if dtype == __import__("torch").float16:
        pipe_kwargs["variant"] = "fp16"
    pipe = StableDiffusionXLPipeline.from_pretrained(model_id, unet=unet, **pipe_kwargs, **token_kwargs)

    # The 1-step checkpoint predicts the clean sample directly rather than
    # noise (prediction_type="sample"); 2/4/8-step checkpoints use the
    # pipeline's normal epsilon prediction. Both need "trailing" timestep
    # spacing - part of the published recipe, not a guess.
    scheduler_kwargs: dict = {"timestep_spacing": "trailing"}
    if num_inference_steps == 1:
        scheduler_kwargs["prediction_type"] = "sample"
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, **scheduler_kwargs)

    return pipe


class ImageGenerator:
    """Wraps a diffusers text-to-image pipeline, loaded once and reused."""

    def __init__(
        self,
        model_id: str,
        device: str = "auto",
        pipeline: str = "auto",
        dtype: str = "auto",
        huggingface_token: str | None = None,
        attention_slicing: bool = True,
        vae_tiling: bool = True,
        cpu_offload: str = "none",
        quantization: str = "none",
        num_inference_steps: int = 1,
    ) -> None:
        import torch

        self.device = select_device(device)
        self.dtype = _resolve_dtype(pipeline, self.device, dtype)
        logger.info(
            "Loading %s onto %s (%s, pipeline=%s, quantization=%s)...",
            model_id,
            self.device,
            self.dtype,
            pipeline,
            quantization,
        )

        if quantization != "none" and self.device != "cuda":
            raise RuntimeError(
                f"generation.quantization={quantization!r} requires a CUDA device (bitsandbytes is "
                f"CUDA-only), but the resolved device is {self.device!r}. Set generation.device = "
                "\"cuda\" explicitly or generation.quantization = \"none\"."
            )

        kwargs: dict = {"torch_dtype": self.dtype}
        if huggingface_token:
            kwargs["token"] = huggingface_token

        quantized_load = pipeline == "z-image" and quantization != "none"

        # SDXL-Lightning bakes num_inference_steps into which checkpoint gets
        # loaded, so a later generate() call with a different value would
        # silently produce nonsense - remember it here so generate() can
        # check.
        self._fixed_num_inference_steps = num_inference_steps if pipeline == "sdxl-lightning" else None

        if quantized_load:
            self.pipe = _load_quantized_z_image_pipeline(
                model_id,
                self.dtype,
                quantization,
                huggingface_token,
                self.device,
                offload_after_load=(cpu_offload == "model"),
            )
        elif pipeline == "z-image":
            from diffusers import ZImagePipeline

            self.pipe = ZImagePipeline.from_pretrained(model_id, **kwargs)
        elif pipeline == "sdxl-lightning":
            self.pipe = _load_sdxl_lightning_pipeline(
                model_id, num_inference_steps, self.dtype, huggingface_token, self.device
            )
        else:
            from diffusers import AutoPipelineForText2Image

            # variant="fp16" only makes sense for SDXL-style checkpoints
            # that ship separate fp16-variant weight files.
            if self.dtype == torch.float16:
                kwargs["variant"] = "fp16"
            self.pipe = AutoPipelineForText2Image.from_pretrained(model_id, **kwargs)

        # Cheap-to-free memory savings: slice attention computation and VAE
        # decoding into chunks instead of doing them in one big pass. Safe to
        # leave on unconditionally - the effect is negligible at low
        # resolutions and helpful at high ones.
        if attention_slicing:
            self.pipe.enable_attention_slicing()
        if vae_tiling and hasattr(self.pipe, "enable_vae_tiling"):
            self.pipe.enable_vae_tiling()

        # CPU offload replaces the usual pipe.to(device) - it manages which
        # component lives on the GPU at any given moment itself. Only
        # meaningful (and only supported by accelerate) on a CUDA device;
        # ignored elsewhere, where nothing needs offloading anyway. For a
        # quantized_load, the transformer/text_encoder were already moved
        # back to CPU by _load_quantized_z_image_pipeline above when
        # cpu_offload == "model" - enable_model_cpu_offload() takes it from
        # there, exactly as in the recipe this follows.
        if cpu_offload != "none" and self.device != "cuda":
            logger.warning(
                "generation.cpu_offload=%r has no effect on device=%r (CPU offload is CUDA-only); ignoring.",
                cpu_offload,
                self.device,
            )
            cpu_offload = "none"

        if cpu_offload == "model":
            self.pipe.enable_model_cpu_offload()
        elif cpu_offload == "sequential":
            self.pipe.enable_sequential_cpu_offload()
        else:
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

        if self._fixed_num_inference_steps is not None and num_inference_steps != self._fixed_num_inference_steps:
            raise RuntimeError(
                f"This pipeline was loaded with the sdxl-lightning "
                f"{self._fixed_num_inference_steps}-step checkpoint, but generate() was called with "
                f"num_inference_steps={num_inference_steps!r}. These must match - change "
                f"generation.num_inference_steps in config.toml instead (it selects the checkpoint)."
            )

        generator = None
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)

        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        result = self.pipe(
            prompt=prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=int(width),
            height=int(height),
            generator=generator,
        )

        if self.device == "cuda":
            peak_gb = torch.cuda.max_memory_allocated() / 1e9
            logger.debug("Peak VRAM this generation: %.2f GB", peak_gb)

        return result.images[0]
