"""
End-to-end check of the Dot Map camera scanner with real numpy + OpenCV.

Run by tests/test_dot_map_camera.py in a separate process, because the
regular test suite replaces numpy with a MagicMock (see tests/base.py).

Synthetic photos of Dot Map cards (tilted, in perspective) are fed as camera
frames to `DotMapScanScreen._run()`, exactly as the Pi camera would deliver
them (sideways), and the decoded result is checked. Prints "OK <case>" lines;
exits non-zero on the first failure.
"""
import sys
from unittest.mock import MagicMock

# Only the Raspberry Pi hardware modules are mocked; numpy and cv2 are real.
for name in ("RPi", "RPi.GPIO", "spidev", "picamera", "picamera.array",
             "seedsigner.hardware.buttons", "seedsigner.gui.renderer",
             "seedsigner.hardware.pivideostream"):
    sys.modules[name] = MagicMock()

import cv2
import numpy as np
from embit import bip39
from PIL import Image, ImageDraw

from seedsigner.gui.screens.scan_screens import (DotMapOverlay, DotMapScanScreen,
                                                  render_dot_map_preview, upright_frame)
from seedsigner.models.dot_map import mnemonic_to_rows
from seedsigner.models.seed import Seed

WORDLIST = Seed.get_wordlist()


def card_photo(rows, seed: int, upside_down=False, size=(480, 640)) -> np.ndarray:
    """An upright (portrait) photo of a printed Dot Map card on a table."""
    rng = np.random.default_rng(seed)
    pitch = 40
    n_rows, n_cols = len(rows), len(rows[0])
    card = Image.new("L", (n_cols * pitch + 2 * pitch, n_rows * pitch + 2 * pitch), 245)
    d = ImageDraw.Draw(card)
    for r, row in enumerate(rows):
        for c, bit in enumerate(row):
            cx, cy = pitch * 1.5 + c * pitch, pitch * 1.5 + r * pitch
            box = (cx - 14, cy - 14, cx + 14, cy + 14)
            if bit:
                d.ellipse(box, fill=20)
            else:
                d.ellipse(box, outline=40, width=3)
    card = np.array(card)
    if upside_down:
        card = card[::-1, ::-1]
    w, h = size
    ch, cw = card.shape
    fill = rng.uniform(0.7, 0.85)
    s = h * fill / ch
    qw, qh = cw * s, ch * s
    cx, cy = w / 2 + rng.uniform(-10, 10), h / 2 + rng.uniform(-10, 10)
    dst = np.float32([[cx - qw / 2, cy - qh / 2], [cx + qw / 2, cy - qh / 2],
                      [cx + qw / 2, cy + qh / 2], [cx - qw / 2, cy + qh / 2]])
    dst += rng.uniform(-0.04, 0.04, (4, 2)).astype(np.float32) * qh   # perspective / tilt
    src = np.float32([[0, 0], [cw, 0], [cw, ch], [0, ch]])
    M = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(card, M, (w, h), borderValue=110)
    photo = cv2.GaussianBlur(photo, (0, 0), 0.8)
    photo = np.clip(photo + rng.normal(0, 3, photo.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(photo, cv2.COLOR_GRAY2RGB)


def as_camera_frame(upright_rgb: np.ndarray, rotation: int) -> np.ndarray:
    """Undo the display rotation: what the sideways-mounted camera delivers."""
    return np.array(upright_frame(Image.fromarray(upright_rgb), -rotation))


class FakeCamera:
    def __init__(self, frames, camera_rotation=0):
        self.frames = list(frames)
        self._camera_rotation = camera_rotation
        self._video_stream = object()
        self.stopped = False

    def read_video_stream(self, as_image=False):
        # A new array object per frame, like PiVideoStream
        return self.frames.pop(0).copy() if self.frames else None

    def stop_video_stream_mode(self):
        self.stopped = True


def scan(frames, camera_rotation=0):
    screen = DotMapScanScreen.__new__(DotMapScanScreen)
    screen.camera = FakeCamera(frames, camera_rotation)
    screen.hw_inputs = MagicMock()
    screen.hw_inputs.check_for_low.return_value = False
    screen.wordlist = WORDLIST
    screen.row_counts = (24, 12)
    screen.overlay = DotMapOverlay()
    result = screen._run_until_frames_used()
    assert screen.camera.stopped, "camera not stopped"
    return result, screen


def _run_until_frames_used(self):
    """_run(), but give up when the fake camera runs out of frames."""
    cam = self.camera
    original = cam.read_video_stream

    def read(as_image=False):
        frame = original(as_image)
        if frame is None:
            raise StopIteration
        return frame
    cam.read_video_stream = read
    try:
        return self._run()
    except StopIteration:
        return "no decision"


DotMapScanScreen._run_until_frames_used = _run_until_frames_used


def check(name, cond):
    if not cond:
        print(f"FAIL {name}")
        sys.exit(1)
    print(f"OK {name}")


def main():
    words24 = bip39.mnemonic_from_bytes(bytes(range(32))).split()
    words12 = bip39.mnemonic_from_bytes(bytes(range(100, 116))).split()
    rows24, rows12 = mnemonic_to_rows(words24, WORDLIST), mnemonic_to_rows(words12, WORDLIST)

    for rot in (0, 180):  # SeedSigner's camera rotation setting
        frames = [as_camera_frame(card_photo(rows24, i), 90 + rot) for i in range(4)]
        result, screen = scan(frames, camera_rotation=rot)
        check(f"24 words, camera rotation {rot}",
              result != "no decision" and result.is_valid and result.mnemonic == words24
              and not result.was_upside_down)
        check(f"outline drawn (rotation {rot})", screen.overlay.corners is not None)

    frames = [as_camera_frame(card_photo(rows12, 10 + i, upside_down=True), 90) for i in range(4)]
    result, _ = scan(frames)
    check("12 words held upside down", result != "no decision" and result.is_valid
          and result.was_upside_down and result.mnemonic == words12)

    bad = [r[:] for r in rows24]
    bad[7][2] ^= 1
    frames = [as_camera_frame(card_photo(bad, 20 + i), 90) for i in range(5)]
    result, _ = scan(frames)
    check("invalid checksum reported", result != "no decision" and not result.is_valid)

    blank = np.full((640, 480, 3), 120, np.uint8)
    result, screen = scan([as_camera_frame(blank, 90)] * 3)
    check("no grid, no decision", result == "no decision" and screen.overlay.corners is None)

    preview = render_dot_map_preview(Image.fromarray(card_photo(rows24, 3)),
                                     DotMapOverlay(corners=[(10, 10), (400, 10), (400, 600), (10, 600)],
                                                   frame_size=(480, 640), status="Hold steady",
                                                   color="#30D158"),
                                     240, 240, "< back | Scan Dot Map")
    check("preview is screen sized", preview.size == (240, 240))


if __name__ == "__main__":
    main()
