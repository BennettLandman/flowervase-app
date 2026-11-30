# AI Flower Vase

Repo: https://github.com/bennettlandman/flowervase-app

A digital vase that regenerates its own picture once a minute: a fresh
AI-rendered bouquet, in a black glass vase, in front of the local skyline —
reflecting the real time of day, the real current weather, a randomly
chosen seasonal bouquet, and how many days it's been since the "flowers"
went out (fresh Monday, fully wilted by Sunday).

Originally built as a project for Vanderbilt's "Studio in AI" course - a
hand-written pile of scratch scripts (`foo5.py` … `foo13.py`, run in a
loop by `fo.sh`). This repo is now also a demonstration of porting and
extending that hand-written code with Claude: the rewrite into an
installable, configurable, documented package described below, and
everything added since (additional models, VRAM-reduction options, the
screenshot gallery), was built and iterated on with Claude rather than by
hand. The rewrite fixed the bugs found along the way:

- The original weather lookup fetched the real forecast and then
  unconditionally overwrote it with a hardcoded "violent rain showers"
  before using it. Removed — the real forecast is used.
- The original text overlay loaded a font file (`Umpush-Bold.ttf`) that
  didn't exist anywhere in the project, so every run crashed right after
  paying for a GPU image generation. Now a custom font is optional; the
  default falls back to Pillow's built-in font, which needs no file at all.
- The original save path (`./flower-log/...`) assumed a directory that was
  never created. Now output directories are created automatically.
- The original diffusion pipeline was reloaded from scratch on every single
  one-minute cycle. Now it's loaded once and reused for the life of the run.
- The original loop had no error handling at all, so any transient failure
  (a flaky weather request, a GPU hiccup) killed the process, and the outer
  `fo.sh while true` loop would restart it — paying the full model-load
  cost again. Now a single bad cycle is logged and retried after a short
  backoff, without restarting the whole process.
- Location, model, image size, refresh cadence, display mode, and prompt
  wording are all in one config file instead of hardcoded — so you (or
  anyone you hand this to) can point it at a different city without editing
  code.

## Screenshots

<!-- Generated with `flowervase screenshots` - see below. Re-run it and
     commit the updated PNGs any time you want to refresh this gallery. -->

| | | | |
|---|---|---|---|
| ![Monday, at sunrise](screenshots/monday-sunrise.png) | ![Tuesday, in the morning](screenshots/tuesday-morning.png) | ![Wednesday, at midday](screenshots/wednesday-midday.png) | ![Thursday, in the afternoon](screenshots/thursday-afternoon.png) |
| Monday, at sunrise — fresh bouquet | Tuesday, in the morning | Wednesday, at midday | Thursday, in the afternoon |
| ![Friday, at sunset](screenshots/friday-sunset.png) | ![Saturday, at night](screenshots/saturday-night.png) | ![Sunday, in the morning, fully wilted](screenshots/sunday-wilted.png) | |
| Friday, at sunset | Saturday, at night | Sunday, in the morning — fully wilted | |

One image per day of the week, so the gallery doubles as a demo of the
day-of-week wilting feature (fresh Monday → fully wilted Sunday) alongside
a spread of times of day, seasons, and weather.

These were generated at 512x896 (the fast-but-below-Z-Image-Turbo's-
recommended-resolution-range option documented in
[`config/config.example.toml`](config/config.example.toml)) - included here
as a real answer to "does that actually look OK": yes, no obvious
degradation at this size.

Generate these yourself — needs the same GPU (or Apple Silicon) setup as
`flowervase run`, see [Requirements](#requirements) below:

```bash
flowervase screenshots
```

This writes `monday-sunrise.png` … `sunday-wilted.png` plus a combined
`contact-sheet.png` to `./screenshots/` (pass `--out-dir` to change that),
using fixed, reproducible prompts rather than the real current date/weather
— so the gallery looks the same regardless of when you run it. Useful
flags:

```bash
flowervase screenshots --dry-run          # log the 7 prompts, generate nothing
flowervase screenshots --scenes monday-sunrise,sunday-wilted   # just a couple
flowervase screenshots --device mps       # override generation.device for this run
flowervase screenshots --no-contact-sheet # skip the combined grid image
```

Commit the resulting PNGs to the repo once you're happy with them so the
table above renders on GitHub.

## Requirements

- Python 3.11+
- An NVIDIA GPU with CUDA for reasonable speed (SDXL-Turbo can also run on
  CPU or Apple Silicon via `device = "mps"`, but a full-resolution image
  every 60 seconds needs a GPU — CPU/MPS are fine for testing with
  `--dry-run` or a longer `refresh_seconds`).
- A display (physical monitor, or an X session with `DISPLAY` set) for the
  fullscreen window. Headless boxes can still generate images with
  `display.mode = "none"` and serve `foo.png` some other way.

## Install

```bash
git clone https://github.com/bennettlandman/flowervase-app.git
cd flowervase-app

python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch first, matching your platform/CUDA version — see
# https://pytorch.org/get-started/locally/ for the exact command for your
# machine. For example, on a CUDA 12.1 GPU server:
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Then install flowervase itself and its remaining dependencies:
pip install -e .
```

## Configure

```bash
flowervase init                       # writes ~/.config/flowervase/config.toml
$EDITOR ~/.config/flowervase/config.toml
```

See [`config/config.example.toml`](config/config.example.toml) for every
available setting with comments — city/coordinates, which model to use,
image size, refresh cadence, display mode, and the prompt template itself.
If you just want a working config for one of the three supported models on
an 11GB-class GPU (RTX 2080 Ti), skip straight to
[`config/examples/`](config/examples/) - see "Alternate models" below.

If a model needs a Hugging Face token (SDXL-Turbo, the default, does not),
set it as an environment variable rather than in the config file, so it
never ends up in a config you share or commit:

```bash
export HUGGINGFACE_TOKEN=hf_...
```

## Alternate models

`stabilityai/sdxl-turbo` (the default) is the safe choice: it's fast
enough to regenerate an image every minute on almost any CUDA GPU. Two
alternatives worth knowing about. For all three,
[`config/examples/`](config/examples/) has a complete, ready-to-copy
`config.toml` tuned for an 11GB RTX 2080 Ti (`sdxl-turbo.toml`,
`sdxl-lightning.toml`, `z-image-turbo.toml`) - a different GPU may have
room to loosen the VRAM-saving settings in the Z-Image-Turbo one, or want
them added to the other two.

**SDXL-Lightning** ([ByteDance](https://huggingface.co/ByteDance/SDXL-Lightning))
is a near-drop-in upgrade - same architecture and VRAM footprint as
SDXL-Turbo, noticeably better image quality, still comfortably fast. It's
supported here via `generation.pipeline = "sdxl-lightning"`. Two things
that make it different from a plain `model =` swap:

1. It doesn't ship a full pipeline, only a UNet checkpoint meant to
   replace the base SDXL pipeline's own UNet - so `generation.model`
   should point at a base SDXL checkpoint (e.g.
   `stabilityai/stable-diffusion-xl-base-1.0`), not SDXL-Lightning itself.
2. `generation.num_inference_steps` isn't just a sampling-quality knob for
   this pipeline - it picks *which* of the four published checkpoints
   gets loaded (1, 2, 4, or 8 steps; anything else is rejected at config
   load time), so it has to match at both config-load time and every
   `generate()` call. `generation.guidance_scale` has to stay `0.0` too -
   these checkpoints are distilled for CFG-free sampling.

**Z-Image-Turbo** ([Tongyi-MAI](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo),
Apache 2.0) is newer and larger (6B params), aiming for close-to-FLUX
quality at a fraction of the compute, in 8-9 steps. It's supported here via
`generation.pipeline = "z-image"`. Two things to know before switching to
it:

1. As of this writing, its diffusers pipeline class (`ZImagePipeline`)
   isn't in a tagged PyPI release yet - only on the diffusers git `main`
   branch. Install the `z-image` extra instead of the base dependency to
   pick that up:
   ```bash
   pip install -e ".[z-image]"
   ```
   If a newer diffusers release ships `ZImagePipeline`, a plain
   `pip install -e .` will be enough and you can skip this - check
   https://github.com/huggingface/diffusers/releases.

2. Its own model card recommends `torch.bfloat16`. That's fine on Ampere+
   GPUs (RTX 30-series and up, A100/H100, ...), but pre-Ampere cards -
   Turing / RTX 20-series, including the 2080 Ti - have no dedicated
   tensor-core acceleration for bfloat16 the way they do for float16. If
   generation is slower than expected on an older card, set
   `generation.dtype = "float16"` in your config to override it.

[`config/config.example.toml`](config/config.example.toml) also has a
ready-to-uncomment `[generation]` block for each of these under "Alternate
models" (one for SDXL-Lightning, and two for Z-Image-Turbo - a resolution
in its officially recommended range vs. the smaller, faster,
technically-off-that-range option that [`config/examples/z-image-turbo.toml`](config/examples/z-image-turbo.toml)
uses; see the comments there for the tradeoff) - use these instead of the
ready-made examples above if you're adapting settings for different
hardware rather than just an 11GB 2080 Ti. If Z-Image-Turbo is tight on
your GPU's VRAM, see "Reducing VRAM usage" below.

## Reducing VRAM usage

If a model doesn't comfortably fit your GPU's memory - or you'd rather
free up headroom for something else running on the same card -
`[generation]` has four knobs, cheapest/safest first:

1. **Nothing to do** - diffusers automatically uses PyTorch's built-in
   memory-efficient attention (`scaled_dot_product_attention`) whenever
   torch 2.0+ is installed, which it always is here. There's no separate
   xformers install needed to get this.
2. **`attention_slicing = true` and `vae_tiling = true`** (both on by
   default) - process attention and VAE decoding in chunks instead of one
   big pass. The speed cost is small to unmeasurable; leave these on
   unless you have a specific reason not to.
3. **`quantization`** - `"none"` by default; `"4bit"` or `"8bit"` loads
   the model's own weights via bitsandbytes instead of full-precision -
   the single biggest reduction available, since it shrinks the weights
   themselves rather than just managing where they live, at some
   image-quality cost. Currently wired up only for `pipeline = "z-image"`,
   following the loading recipe
   [Z-Image-Turbo's own authors published](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/discussions/64).
   Needs the `quantization` extra:
   ```bash
   pip install -e ".[z-image,quantization]"
   ```
   **Don't assume quantization alone is enough on an 11GB card** - on an
   RTX 2080 Ti at 768x1344/9 steps, `"4bit"` alone still hit `CUDA out of
   memory` partway through generation (the process was already using
   ~10.3GB of a ~10.6GB usable budget before the OOM). Combine it with
   `cpu_offload = "model"` (below) if you hit that - the published recipe
   covers this combination too and reports ~5.4GB peak VRAM that way
   (vs. ~9.5GB quantized alone, vs. ~16GB unquantized - all on a roomier
   RTX 3090, so treat the exact numbers as directional, not a promise for
   your card).
4. **`cpu_offload`** - `"none"` by default. Set to `"model"` to keep only
   the pipeline component that's actively running on the GPU at any given
   moment, moving the rest to CPU RAM between steps; this is a real
   reduction in peak VRAM for a real (but usually modest) speed cost from
   shuttling weights over PCIe. `"sequential"` offloads at a much finer
   grain for the smallest possible footprint, at a much larger speed cost
   - likely too slow for a once-a-minute refresh unless nothing else fits.
   Both require a CUDA device; they're ignored (with a logged warning) on
   `device = "cpu"`/`"mps"`, where there's no separate GPU memory to
   manage. `"model"` is combinable with `quantization` (see above -
   often necessary together, not just either/or); `"sequential"` isn't
   (unverified, no published recipe for that combination).

Run `flowervase run --once --verbose` after changing any of these - the
log line `Peak VRAM this generation: N.NN GB` shows exactly how much
headroom you have (or don't).

## Run

```bash
# Try it once, without opening a display window or needing a GPU:
flowervase run --dry-run

# Generate and show a single image, to check your config/hardware:
flowervase run --once

# Run continuously (Ctrl+C, or press "q"/Escape in the window, to stop):
flowervase run
```

By default flowervase looks for `~/.config/flowervase/config.toml`; pass
`--config /path/to/config.toml` to use a different one.

## Run it as a service (Linux, e.g. a shared GPU server)

See [`systemd/flowervase.service`](systemd/flowervase.service) for an
example unit that starts flowervase on boot and restarts it automatically
if it ever exits — a more robust replacement for the original
`fo.sh`/`while true` shell loop. It needs a couple of paths edited for your
setup; instructions are in the file's comments.

## Troubleshooting

**`git push` fails with `Permission ... denied to deploy key`** — your
SSH setup is presenting a repo-scoped deploy key (often left over from
another project) instead of your personal GitHub key. Easiest fix: switch
this repo's remote to HTTPS and push again:
```bash
git remote set-url origin https://github.com/bennettlandman/flowervase-app.git
git push -u origin main
```
To fix it at the SSH level instead, check `~/.ssh/config` for a `Host
github.com` block pinning a specific `IdentityFile` and point it at your
personal key (or give the deploy key its own host alias).

**`ImportError` for `diffusers`/`torch`/`cv2` etc.** — make sure you
activated the virtualenv (`source .venv/bin/activate`) and ran
`pip install -e .` from this directory.

**PyTorch installed but `flowervase run` says CUDA isn't available** —
two different root causes look similar; check which one you have.

- No CUDA build at all: you likely installed the CPU-only PyTorch wheel.
  Reinstall following https://pytorch.org/get-started/locally/ for your
  CUDA version, or set `generation.device = "cpu"` in your config to run
  (slowly) on CPU.
- `UserWarning: CUDA initialization: The NVIDIA driver on your system is
  too old (found version NNNNN)`: the opposite problem - you have a CUDA
  build, but it was compiled for a newer CUDA runtime than your installed
  driver supports. Check what your driver actually supports with
  `nvidia-smi` (top-right corner, "CUDA Version: X.Y"), then reinstall
  torch pinned to a wheel at or below that version - e.g. if `nvidia-smi`
  says 12.6:
  ```bash
  pip uninstall -y torch
  pip install torch --index-url https://download.pytorch.org/whl/cu126
  ```
  Verify with `python -c "import torch; print(torch.cuda.is_available())"`
  before running flowervase again. Without this fix flowervase won't
  crash - `generation.device = "auto"` just silently falls back to CPU,
  which is far too slow for a one-minute refresh cycle.

**The fullscreen window never appears / `cv2.error` about a display** —
OpenCV needs a real X display to draw a window into. If you're SSH'd into
a headless server, either run flowervase from a session that has
`DISPLAY` set to a real X server, or set `display.mode = "none"` in your
config and just use the saved image file at `output.image_path`.

**It opens in a normal window instead of fullscreen (e.g. after an Ubuntu
upgrade)** — newer Ubuntu releases run GNOME on Wayland, where OpenCV's
window goes through XWayland and a fullscreen request made before the
window is first shown can be ignored. flowervase now asks again after each
image is shown, so update to the latest version (`git pull`). If it still
stays windowed, check `echo $XDG_SESSION_TYPE` (`wayland` vs `x11`) and,
as a fallback, pick "Ubuntu on Xorg" from the gear menu on the login
screen if your release still offers it.

**Weather always says the same thing** — check `flowervase run --verbose`
for a logged warning; if the Open-Meteo request is failing (no network, or
the server has no outbound internet access), weather falls back to a
generic "changing skies" phrase rather than crashing.

## Project layout

```
src/flowervase/
  config.py      # config file loading + validation
  weather.py     # Open-Meteo lookup + weather-code -> phrase mapping
  timeofday.py   # sunrise/sunset -> time-of-day phrase (astral)
  bouquet.py     # seasonal flower picks + day-of-week wilting text
  prompt.py      # combines the above into the final image prompt
  generator.py   # diffusers pipeline: load once, generate on demand
  overlay.py     # draws the current-time text onto the generated image
  display.py     # OpenCV fullscreen/windowed display
  app.py         # the run loop tying it all together
  screenshots.py # builds the fixed set of sample images for the README gallery
  cli.py         # `flowervase run` / `flowervase init` / `flowervase screenshots`
tests/           # unit tests for the non-GPU logic (weather, time, bouquet, config, screenshots)
config/config.example.toml
config/examples/   # ready-to-copy config.toml per supported model, tuned for an 11GB 2080 Ti
screenshots/        # committed sample gallery (see "Screenshots" above)
systemd/flowervase.service
```

## License

MIT — see [`LICENSE`](LICENSE).
