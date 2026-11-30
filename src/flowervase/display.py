"""Fullscreen (or windowed) image display via OpenCV.

Adds one thing the original scripts didn't have: a clean way to quit.
The original ``cv.waitKey(1)`` call polled the window for 1ms just to keep
the GUI event loop alive - it never checked what key (if any) was pressed,
so there was no way to stop the display short of killing the process. Here,
pressing "q" or Escape closes the window and stops the run loop.
"""

from __future__ import annotations

import logging

import cv2

from .config import DisplayConfig

logger = logging.getLogger(__name__)

_WINDOW_NAME = "flowervase"
_QUIT_KEYS = {ord("q"), 27}  # 'q' or Escape


class Display:
    """A single OpenCV window that shows one image at a time."""

    def __init__(self, config: DisplayConfig) -> None:
        self.config = config
        self._enabled = config.mode != "none"
        if not self._enabled:
            return

        import screeninfo

        self._fullscreen = config.mode == "fullscreen"
        cv2.namedWindow(_WINDOW_NAME, cv2.WINDOW_NORMAL)
        if self._fullscreen:
            try:
                monitors = screeninfo.get_monitors()
                monitor = monitors[config.monitor_index]
                self._width, self._height = monitor.width, monitor.height
                # Put the window on the chosen monitor first, so fullscreen
                # fills that monitor rather than whichever one it opened on.
                cv2.moveWindow(_WINDOW_NAME, monitor.x, monitor.y)
            except Exception:  # noqa: BLE001 - any monitor-detection failure should degrade, not crash
                logger.warning("Could not read monitor info; falling back to 1920x1080.", exc_info=True)
                self._width, self._height = 1920, 1080
            self._request_fullscreen()
        else:
            self._width, self._height = None, None

    def _request_fullscreen(self) -> None:
        cv2.setWindowProperty(_WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def _ensure_fullscreen(self) -> None:
        """Re-request fullscreen if the window isn't fullscreen right now.

        Asking once, before the window has ever been shown, isn't enough
        everywhere: some window managers (notably GNOME on Wayland, the
        default on recent Ubuntu releases, where OpenCV's window goes through
        XWayland) ignore a fullscreen request made before the window is
        mapped, leaving a plain window. Asking again once something is on
        screen fixes that, and doing it on every frame also recovers if the
        window manager later drops fullscreen (screen lock, monitor hotplug).
        """
        try:
            is_fullscreen = (
                cv2.getWindowProperty(_WINDOW_NAME, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
            )
        except cv2.error:
            is_fullscreen = False
        if not is_fullscreen:
            self._request_fullscreen()
            cv2.waitKey(1)  # let the GUI backend process the request

    def show(self, image_path: str) -> None:
        if not self._enabled:
            return
        image = cv2.imread(image_path)
        if image is None:
            logger.warning("Could not read %s for display.", image_path)
            return
        if self._width and self._height:
            image = cv2.resize(image, (self._width, self._height))
        cv2.imshow(_WINDOW_NAME, image)
        if self._fullscreen:
            self._ensure_fullscreen()

    def poll_quit(self, wait_ms: int = 1) -> bool:
        """Pump the GUI event loop; return True if the user asked to quit."""
        if not self._enabled:
            return False
        key = cv2.waitKey(wait_ms) & 0xFF
        return key in _QUIT_KEYS

    def close(self) -> None:
        if self._enabled:
            cv2.destroyAllWindows()
