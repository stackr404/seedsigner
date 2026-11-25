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

from seedsigner.gui.screens.scan_screens import (DotMapDetector, DotMapOverlay, DotMapScanScreen,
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
    def __init__(self, frames, camera_rotation=0, loop=False):
        self.frames = list(frames)
        self.loop = loop
        self._camera_rotation = camera_rotation
        self._video_stream = object()
        self.stopped = False

    def read_video_stream(self, as_image=False):
        # A new array object per frame, like PiVideoStream
        if not self.frames:
            return None
        frame = self.frames.pop(0)
        if self.loop:
            self.frames.append(frame)
        return frame.copy()

    def stop_video_stream_mode(self):
        self.stopped = True
        self._video_stream = None


def scan(frames, camera_rotation=0):
    """Feed frames to the detector until it decides (or the frames run out)."""
    overlay = DotMapOverlay()
    detector = DotMapDetector(WORDLIST, overlay, 90 + camera_rotation)
    for frame in frames:
        decision = detector.process(frame)
        if decision is not None:
            return decision, overlay
    return "no decision", overlay


def threaded_screen(frames, back_after=None, slow_detection=0.0):
    """
    Run the real DotMapScanScreen._run() with its detection thread, a fake
    camera and fake buttons. `back_after`: seconds until "back" is held.
    """
    screen = DotMapScanScreen.__new__(DotMapScanScreen)
    screen.camera = FakeCamera(frames, loop=True)
    screen.overlay = DotMapOverlay()
    detector = DotMapDetector(WORDLIST, screen.overlay, 90)
    if slow_detection:
        real = detector.process
        def slow(frame):
            time.sleep(slow_detection)
            return real(frame)
        detector.process = slow
    screen.detection_thread = DotMapScanScreen.DetectionThread(camera=screen.camera, detector=detector)
    start = time.time()
    screen.hw_inputs = MagicMock()
    screen.hw_inputs.check_for_low.side_effect = (
        lambda key: back_after is not None and time.time() - start > back_after)
    screen.detection_thread.start()
    result = screen._run()
    return result, time.time() - start, screen


def check(name, cond):
    if not cond:
        print(f"FAIL {name}")
        sys.exit(1)
    print(f"OK {name}")


import time


def main():
    words24 = bip39.mnemonic_from_bytes(bytes(range(32))).split()
    words12 = bip39.mnemonic_from_bytes(bytes(range(100, 116))).split()
    rows24, rows12 = mnemonic_to_rows(words24, WORDLIST), mnemonic_to_rows(words12, WORDLIST)

    for rot in (0, 180):
        frames = [as_camera_frame(card_photo(rows24, i), 90 + rot) for i in range(4)]
        result, overlay = scan(frames, camera_rotation=rot)
        check(f"24 words, camera rotation {rot}",
              result != "no decision" and result.is_valid and result.mnemonic == words24
              and not result.was_upside_down)
        check(f"outline and status drawn (rotation {rot})",
              overlay.corners is not None and "24 rows" in (overlay.detail or ""))

    frames = [as_camera_frame(card_photo(rows12, 10 + i, upside_down=True), 90) for i in range(4)]
    result, _ = scan(frames)
    check("12 words held upside down", result != "no decision" and result.is_valid
          and result.was_upside_down and result.mnemonic == words12)

    bad = [r[:] for r in rows24]
    bad[7][2] ^= 1
    frames = [as_camera_frame(card_photo(bad, 20 + i), 90) for i in range(5)]
    result, _ = scan(frames)
    check("invalid checksum reported", result != "no decision" and not result.is_valid
          and result.num_words == 24)

    rows23 = rows24[:23]
    frames = [as_camera_frame(card_photo(rows23, 30 + i), 90) for i in range(5)]
    result, overlay = scan(frames)
    check("23-row grid reported as not a seed", result != "no decision" and not result.is_valid
          and result.num_words == 23)

    blank = np.full((640, 480, 3), 120, np.uint8)
    result, overlay = scan([as_camera_frame(blank, 90)] * 3)
    check("no grid, no decision", result == "no decision" and overlay.corners is None
          and "no grid" in overlay.detail)

    # The real screen loop with its detection thread
    frames = [as_camera_frame(card_photo(rows24, 40 + i), 90) for i in range(3)]
    result, secs, screen = threaded_screen(frames)
    check("threaded scan returns the seed", result is not None and result.mnemonic == words24
          and screen.camera.stopped)

    result, secs, screen = threaded_screen([as_camera_frame(blank, 90)], back_after=0.3,
                                           slow_detection=3.0)
    check(f"back works during a slow detection ({secs:.2f} s)", result is None and secs < 0.8
          and screen.camera.stopped)

    preview = render_dot_map_preview(Image.fromarray(card_photo(rows24, 3)),
                                     DotMapOverlay(corners=[(10, 10), (400, 10), (400, 600), (10, 600)],
                                                   frame_size=(480, 640), status="Hold steady",
                                                   color="#30D158"),
                                     240, 240, "< back | Scan Dot Map")
    check("preview is screen sized", preview.size == (240, 240))


if __name__ == "__main__":
    main()
