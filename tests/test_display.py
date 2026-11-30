"""Regression tests for fullscreen display.

After an Ubuntu upgrade (GNOME on Wayland, OpenCV's window via XWayland)
the window came up as a plain window: the single fullscreen request made
before the window was ever shown was ignored. The display must re-request
fullscreen once an image is on screen.

These use a fake ``cv2``/``screeninfo`` so they run without OpenCV or a
real display.
"""

import sys
import types

import numpy as np
import pytest

from flowervase.config import DisplayConfig


class FakeCv2(types.ModuleType):
    WINDOW_NORMAL = 0
    WND_PROP_FULLSCREEN = 0
    WINDOW_FULLSCREEN = 1
    WINDOW_NORMAL_PROP = 0

    class error(Exception):
        pass

    def __init__(self, honor_early_fullscreen: bool):
        super().__init__("cv2")
        self.honor_early_fullscreen = honor_early_fullscreen
        self.shown = False
        self.fullscreen = False
        self.fullscreen_requests = 0
        self.moved_to = None

    def namedWindow(self, name, flags):
        pass

    def moveWindow(self, name, x, y):
        self.moved_to = (x, y)

    def setWindowProperty(self, name, prop, value):
        self.fullscreen_requests += 1
        # Like GNOME/Wayland: a request before the window is mapped is ignored.
        if self.shown or self.honor_early_fullscreen:
            self.fullscreen = value == self.WINDOW_FULLSCREEN

    def getWindowProperty(self, name, prop):
        return self.WINDOW_FULLSCREEN if self.fullscreen else self.WINDOW_NORMAL_PROP

    def imread(self, path):
        return np.zeros((4, 4, 3), dtype=np.uint8)

    def resize(self, image, size):
        return image

    def imshow(self, name, image):
        self.shown = True

    def waitKey(self, ms):
        return -1

    def destroyAllWindows(self):
        pass


def _install_fakes(monkeypatch, *, honor_early_fullscreen: bool) -> FakeCv2:
    cv2 = FakeCv2(honor_early_fullscreen)
    screeninfo = types.ModuleType("screeninfo")
    monitor = types.SimpleNamespace(x=1920, y=0, width=1920, height=1080)
    screeninfo.get_monitors = lambda: [types.SimpleNamespace(x=0, y=0, width=1, height=1), monitor]
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "screeninfo", screeninfo)
    monkeypatch.delitem(sys.modules, "flowervase.display", raising=False)
    return cv2


@pytest.mark.parametrize("honor_early_fullscreen", [False, True])
def test_window_ends_up_fullscreen_after_first_show(monkeypatch, honor_early_fullscreen):
    cv2 = _install_fakes(monkeypatch, honor_early_fullscreen=honor_early_fullscreen)
    from flowervase.display import Display

    display = Display(DisplayConfig(mode="fullscreen", monitor_index=1))
    display.show("ignored.png")

    assert cv2.fullscreen
    assert cv2.moved_to == (1920, 0)


def test_fullscreen_is_not_re_requested_once_it_sticks(monkeypatch):
    cv2 = _install_fakes(monkeypatch, honor_early_fullscreen=False)
    from flowervase.display import Display

    display = Display(DisplayConfig(mode="fullscreen"))
    display.show("ignored.png")
    requests_after_first_show = cv2.fullscreen_requests
    display.show("ignored.png")
    display.show("ignored.png")

    assert cv2.fullscreen_requests == requests_after_first_show


def test_window_mode_never_requests_fullscreen(monkeypatch):
    cv2 = _install_fakes(monkeypatch, honor_early_fullscreen=True)
    from flowervase.display import Display

    display = Display(DisplayConfig(mode="window"))
    display.show("ignored.png")

    assert cv2.fullscreen_requests == 0
    assert not cv2.fullscreen
