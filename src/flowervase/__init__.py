"""flowervase - an AI-generated flower vase display.

Every refresh cycle, flowervase composes a text prompt from the current
time of day, the local weather, a randomized seasonal bouquet, and how
many days it has been since the "flowers" were put out - then renders
that prompt with a fast text-to-image diffusion model and displays the
result fullscreen.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("flowervase")
except PackageNotFoundError:  # pragma: no cover - not installed, e.g. running from source
    __version__ = "0.0.0+dev"
