import logging
import time

from dataclasses import dataclass
from gettext import gettext as _
from PIL import Image, ImageDraw

from seedsigner.gui import renderer
from seedsigner.gui.components import GUIConstants, Fonts, resize_image_to_fill
from seedsigner.models.decode_qr import DecodeQR
from seedsigner.models.threads import BaseThread, ThreadsafeCounter

from .screen import BaseScreen

logger = logging.getLogger(__name__)




@dataclass
class ScanScreen(BaseScreen):
    """
    Live preview has to balance three competing threads:
    * Camera capturing frames and making them available to read.
    * Decoder analyzing frames for QR codes.
    * Live preview display writing frames to the screen.

    All of this would ideally be rewritten as in C/C++/Rust with python bindings for
    vastly improved performance.

    Until then, we have to balance the resources the Pi Zero has to work with. Thus, we
    set a modest fps target for the camera: 5fps. At this pace, the decoder and the live
    display can more or less keep up with the flow of frames without much wasted effort
    in any of the threads.

    Note: performance tuning was targeted for the Pi Zero.

    The resolution (480x480) has not been tweaked in order to guarantee that our
    decoding abilities remain as-is. It's possible that more optimizations could be made
    here (e.g. higher res w/no performance impact? Lower res w/same decoding but faster
    performance? etc).

    Note: This is quite a lot of important tasks for a Screen to be managing; much of
    this should probably be refactored into the Controller.
    """
    decoder: DecodeQR = None
    instructions_text: str = None
    resolution: tuple[int,int] = (480, 480)
    framerate: int = 6  # TODO: alternate optimization for Pi Zero 2W?
    render_rect: tuple[int,int,int,int] = None

    FRAME__ADDED_PART = 1
    FRAME__REPEATED_PART = 2
    FRAME__MISS = 3

    def __post_init__(self):
        from seedsigner.hardware.camera import Camera
        # Initialize the base class
        super().__post_init__()

        # TODO: Arrange this with UI elements rather than text
        self.instructions_text = "< " + _("back") + "  |  " + _(self.instructions_text)

        self.camera = Camera.get_instance()
        self.camera.start_video_stream_mode(resolution=self.resolution, framerate=self.framerate, format="rgb")

        self.frames_decode_status = ThreadsafeCounter()

        self.threads.append(ScanScreen.LivePreviewThread(
            decoder=self.decoder,
            renderer=self.renderer,
            instructions_text=self.instructions_text,
            render_rect=self.render_rect,
            frame_decode_status=self.frames_decode_status,
        ))


    class LivePreviewThread(BaseThread):
        def __init__(self, decoder: DecodeQR, renderer: renderer.Renderer, instructions_text: str, render_rect: tuple[int,int,int,int], frame_decode_status: ThreadsafeCounter):
            from seedsigner.hardware.camera import Camera

            self.camera = Camera.get_instance()
            self.decoder = decoder
            self.renderer = renderer
            self.instructions_text = instructions_text
            if render_rect:
                self.render_rect = render_rect            
            else:
                self.render_rect = (0, 0, self.renderer.canvas_width, self.renderer.canvas_height)
            self.frame_decode_status = frame_decode_status
            self.render_width = self.render_rect[2] - self.render_rect[0]
            self.render_height = self.render_rect[3] - self.render_rect[1]
            self.decoder_fps = "0.0"

            super().__init__()


        def run(self):
            instructions_font = Fonts.get_font(GUIConstants.get_body_font_name(), GUIConstants.get_button_font_size())

            # pre-calculate how big the animated QR percent display can be
            (left, top, right, bottom) = instructions_font.getbbox("100%")
            progress_text_width = right - left

            num_frames = 0
            while self.keep_running:
                frame = self.camera.read_video_stream(as_image=True)
                if frame is not None:
                    num_frames += 1
                    
                    scan_text = None
                    progress_percentage = self.decoder.get_percent_complete()
                    if progress_percentage == 0:
                        # We've just started scanning, no results yet
                        scan_text = self.instructions_text

                    with self.renderer.lock:
                        # Use nearest neighbor resizing for max speed
                        frame = resize_image_to_fill(frame, self.render_width, self.render_height, sampling_method=Image.Resampling.NEAREST)

                        if scan_text:
                            # Note: shadowed text (adding a 'stroke' outline) can
                            # significantly slow down the rendering.
                            # Temp solution: render a slight 1px shadow behind the text
                            # TODO: Replace the instructions_text with a disappearing
                            # toast/popup (see: QR Brightness UI)?
                            draw = ImageDraw.Draw(frame)
                            draw.text(xy=(
                                        int(self.renderer.canvas_width/2 + 2),
                                        self.renderer.canvas_height - GUIConstants.EDGE_PADDING + 2
                                     ),
                                     text=scan_text,
                                     fill="black",
                                     font=instructions_font,
                                     anchor="ms")

                            # Render the onscreen instructions
                            draw.text(xy=(
                                        int(self.renderer.canvas_width/2),
                                        self.renderer.canvas_height - GUIConstants.EDGE_PADDING
                                     ),
                                     text=scan_text,
                                     fill=GUIConstants.BODY_FONT_COLOR,
                                     font=instructions_font,
                                     anchor="ms")

                        else:
                            # Render the progress bar
                            rectangle = Image.new('RGBA', (self.renderer.canvas_width - 2*GUIConstants.EDGE_PADDING, GUIConstants.BUTTON_HEIGHT), (0, 0, 0, 0))
                            draw = ImageDraw.Draw(rectangle)

                            # Start with a background rounded rectangle, same dims as the buttons
                            overlay_color = (0, 0, 0, 191)  # opacity ranges from 0-255
                            draw.rounded_rectangle(
                                (
                                    (0, 0),
                                    (rectangle.width, rectangle.height)
                                ),
                                fill=overlay_color,
                                radius=8,
                                outline=overlay_color,
                                width=2,
                            )

                            progress_bar_thickness = 4
                            progress_bar_width = rectangle.width - 2*GUIConstants.EDGE_PADDING - progress_text_width - int(GUIConstants.EDGE_PADDING/2)
                            progress_bar_xy = (
                                    (GUIConstants.EDGE_PADDING, int((rectangle.height - progress_bar_thickness) / 2)),
                                    (GUIConstants.EDGE_PADDING + progress_bar_width, int(rectangle.height + progress_bar_thickness) / 2)
                                )
                            draw.rounded_rectangle(
                                progress_bar_xy,
                                fill=GUIConstants.INACTIVE_COLOR,
                                radius=8
                            )

                            progress_percentage = self.decoder.get_percent_complete(weight_mixed_frames=True)
                            draw.rounded_rectangle(
                                (
                                    progress_bar_xy[0],
                                    (GUIConstants.EDGE_PADDING + int(progress_percentage * progress_bar_width / 100.0), progress_bar_xy[1][1])
                                ),
                                fill=GUIConstants.GREEN_INDICATOR_COLOR,
                                radius=8
                            )

                            # TRANSLATOR_NOTE: Inserts the percentage value of the animated QR scan progress
                            text = _("{}%").format(progress_percentage)

                            draw.text(
                                xy=(rectangle.width - GUIConstants.EDGE_PADDING, int(rectangle.height / 2)),
                                text=text,
                                fill=GUIConstants.BODY_FONT_COLOR,
                                font=instructions_font,
                                anchor="rm",  # right-justified, middle
                            )

                            frame.paste(rectangle, (GUIConstants.EDGE_PADDING, self.renderer.canvas_height - GUIConstants.EDGE_PADDING - rectangle.height), rectangle)

                            # Render the dot to indicate successful QR frame read
                            indicator_size = 10
                            status_color_map = {
                                ScanScreen.FRAME__ADDED_PART: GUIConstants.SUCCESS_COLOR,
                                ScanScreen.FRAME__REPEATED_PART: GUIConstants.INACTIVE_COLOR,
                                ScanScreen.FRAME__MISS: None,
                            }
                            status_color = status_color_map.get(self.frame_decode_status.cur_count)
                            if status_color:
                                # Good! Most recent frame successfully decoded.
                                # Draw the onscreen indicator dot
                                draw = ImageDraw.Draw(frame)
                                draw.ellipse(
                                    (
                                        (self.renderer.canvas_width - GUIConstants.EDGE_PADDING - indicator_size, self.renderer.canvas_height - GUIConstants.EDGE_PADDING - GUIConstants.BUTTON_HEIGHT - GUIConstants.COMPONENT_PADDING - indicator_size),
                                        (self.renderer.canvas_width - GUIConstants.EDGE_PADDING, self.renderer.canvas_height - GUIConstants.EDGE_PADDING - GUIConstants.BUTTON_HEIGHT - GUIConstants.COMPONENT_PADDING)
                                    ),
                                    fill=status_color,
                                    outline="black",
                                    width=1,
                                )

                        self.renderer.show_image(frame, show_direct=True)

                if self.camera._video_stream is None:
                    break


    def _run(self):
        """
            _render() is mostly meant to be a one-time initial drawing call to set up the
            Screen. Once interaction starts, the display updates have to be managed in
            _run(). The live preview is an extra-complex case.
        """
        from seedsigner.hardware.buttons import HardwareButtonsConstants
        from seedsigner.models.decode_qr import DecodeQRStatus

        num_frames = 0
        start_time = time.time()
        while True:
            frame = self.camera.read_video_stream()
            if frame is not None:
                status = self.decoder.add_image(frame)

                num_frames += 1
                decoder_fps = f"{num_frames / (time.time() - start_time):0.2f}"
                self.threads[0].decoder_fps = decoder_fps

                if status in (DecodeQRStatus.COMPLETE, DecodeQRStatus.INVALID):
                    self.camera.stop_video_stream_mode()
                    break

                # Notify the live preview thread how our most recent decode went
                if status == DecodeQRStatus.FALSE:
                    # Did not find anything to decode in the current frame
                    self.frames_decode_status.set_value(self.FRAME__MISS)

                else:
                    if status == DecodeQRStatus.PART_COMPLETE:
                        # We received a valid frame that added new data
                        self.frames_decode_status.set_value(self.FRAME__ADDED_PART)

                    elif status == DecodeQRStatus.PART_EXISTING:
                        # We received a valid frame, but we've already seen in
                        self.frames_decode_status.set_value(self.FRAME__REPEATED_PART)
                
                if self.hw_inputs.check_for_low(HardwareButtonsConstants.KEY_RIGHT) or self.hw_inputs.check_for_low(HardwareButtonsConstants.KEY_LEFT):
                    self.camera.stop_video_stream_mode()
                    return False




def upright_frame(frame, rotation_degrees: int) -> Image.Image:
    """
    Camera frame (RGB ndarray or PIL image) turned counter-clockwise by a
    multiple of 90 degrees, without cropping. `Camera.read_video_stream`
    crops non-square frames when it rotates them, so the Dot Map scanner,
    which uses a 4:3 frame, rotates them itself.
    """
    img = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
    k = (rotation_degrees // 90) % 4
    if k:
        img = img.transpose({1: Image.Transpose.ROTATE_90,
                             2: Image.Transpose.ROTATE_180,
                             3: Image.Transpose.ROTATE_270}[k])
    return img



@dataclass
class DotMapOverlay:
    """What the live preview draws over the camera image (shared between threads)."""
    corners: list = None        # grid outline in upright-frame pixel coords
    frame_size: tuple = None    # (width, height) of the upright frame
    status: str = None          # None = show the instructions
    color: str = None
    detail: str = None          # small diagnostic line at the top of the screen



def render_dot_map_preview(frame: Image.Image, overlay: DotMapOverlay, canvas_width: int,
                           canvas_height: int, instructions_text: str) -> Image.Image:
    """
    The whole camera frame scaled to fit the screen (so the user sees exactly
    what is being read), the detected grid outline, and status lines.
    """
    scale = min(canvas_width / frame.width, canvas_height / frame.height)
    w, h = max(1, int(frame.width * scale)), max(1, int(frame.height * scale))
    x0, y0 = (canvas_width - w) // 2, (canvas_height - h) // 2
    canvas = Image.new("RGB", (canvas_width, canvas_height), GUIConstants.BACKGROUND_COLOR)
    canvas.paste(frame.convert("RGB").resize((w, h), Image.Resampling.NEAREST), (x0, y0))
    draw = ImageDraw.Draw(canvas)

    if overlay.corners and overlay.frame_size:
        s = min(canvas_width / overlay.frame_size[0], canvas_height / overlay.frame_size[1])
        ox = (canvas_width - overlay.frame_size[0] * s) / 2
        oy = (canvas_height - overlay.frame_size[1] * s) / 2
        pts = [(ox + x * s, oy + y * s) for x, y in overlay.corners]
        draw.line(pts + [pts[0]], fill=overlay.color or GUIConstants.ACCENT_COLOR, width=3)

    font = Fonts.get_font(GUIConstants.get_body_font_name(), GUIConstants.get_button_font_size())
    text = overlay.status or instructions_text
    xy = (int(canvas_width / 2), canvas_height - GUIConstants.EDGE_PADDING)
    draw.text((xy[0] + 2, xy[1] + 2), text, fill="black", font=font, anchor="ms")
    draw.text(xy, text, fill=overlay.color if overlay.status else GUIConstants.BODY_FONT_COLOR,
              font=font, anchor="ms")

    if overlay.detail:
        small = Fonts.get_font(GUIConstants.get_body_font_name(), GUIConstants.get_body_font_size() - 2)
        draw.rectangle((0, 0, canvas_width, GUIConstants.get_body_font_size() + 4), fill="black")
        draw.text((int(canvas_width / 2), 2), overlay.detail, fill=GUIConstants.BODY_FONT_COLOR,
                  font=small, anchor="mt")
    return canvas



class DotMapDetector:
    """
    Turns camera frames into a Dot Map decision (see `DotMapScanTracker`) and
    keeps the preview overlay up to date. Needs numpy + OpenCV.

    Grids of 23 rows are looked for too, even though they can't be a BIP-39
    seed, so that the user is told why such a grid is not accepted instead of
    seeing nothing happen.
    """
    DETECT_ROWS = (24, 23, 12)

    def __init__(self, wordlist: list, overlay: DotMapOverlay, rotation: int):
        from seedsigner.helpers.gridreader import DetectorConfig
        from seedsigner.models.dot_map import DotMapScanTracker
        self.config = DetectorConfig(rows=self.DETECT_ROWS)
        self.tracker = DotMapScanTracker(wordlist=wordlist)
        self.overlay = overlay
        self.rotation = rotation
        self.frames = 0
        self.last_ms = 0.0


    def process(self, frame):
        """One camera frame (RGB ndarray, as delivered). Returns a decision or None."""
        import numpy as np
        from seedsigner.helpers.gridreader import detect_grid

        start = time.time()
        gray = np.asarray(upright_frame(frame, self.rotation).convert("L"))
        grid = detect_grid(gray, self.config)
        self.frames += 1
        self.last_ms = (time.time() - start) * 1000
        decision = self.tracker.add(grid.bits.tolist() if grid is not None else None)
        self._update_overlay(grid, gray.shape)
        return decision


    def _update_overlay(self, grid, frame_shape):
        timing = f"{self.last_ms / 1000:.1f}s"
        if grid is None:
            self.overlay.corners = None
            self.overlay.status = None
            self.overlay.detail = _("no grid") + f" · {timing}"
            return
        import numpy as np
        rows, cols = grid.bits.shape
        pts = np.array([[-0.5, -0.5, 1], [cols - 0.5, -0.5, 1],
                        [cols - 0.5, rows - 0.5, 1], [-0.5, rows - 0.5, 1]])
        q = pts @ grid.homography.T
        corners = [(float(x / w), float(y / w)) for x, y, w in q]
        last = self.tracker.last
        if last is not None and last.is_valid:
            color, status = GUIConstants.SUCCESS_COLOR, _("Hold steady")
            note = _("seed OK")
            needed = self.tracker.valid_reads
        else:
            color, status = GUIConstants.WARNING_COLOR, _("Checking dot map")
            from seedsigner.models.dot_map import SUPPORTED_ROW_COUNTS
            note = _("checksum bad") if rows in SUPPORTED_ROW_COUNTS else _("not a seed")
            needed = self.tracker.invalid_reads
        self.overlay.frame_size = (frame_shape[1], frame_shape[0])
        self.overlay.corners = corners
        self.overlay.color = color
        self.overlay.status = status
        # TRANSLATOR_NOTE: Dot Map scan status, e.g. "24 rows: checksum bad 2/3 · 0.6s"
        self.overlay.detail = _("{} rows").format(rows) + f": {note} {min(self.tracker.streak, needed)}/{needed} · {timing}"



@dataclass
class DotMapScanScreen(BaseScreen):
    """
    Live camera preview that reads a Dot Map (a grid of black/white dots, one
    row per BIP-39 word).

    Three threads: the camera (PiVideoStream), the live preview, and grid
    detection (a few hundred ms per frame on a Pi Zero 2). The screen's own
    loop only watches the buttons, so "back" responds immediately.

    Returns a `DotMapDecodeResult` (valid, or invalid when the checksum fails
    either way up), or None if the user pressed back.
    """
    instructions_text: str = None
    wordlist: list = None
    resolution: tuple[int,int] = (640, 480)
    framerate: int = 8

    def __post_init__(self):
        from seedsigner.hardware.camera import Camera

        super().__post_init__()
        self.instructions_text = "< " + _("back") + "  |  " + _(self.instructions_text)
        self.overlay = DotMapOverlay()

        self.camera = Camera.get_instance()
        self.camera.start_video_stream_mode(resolution=self.resolution, framerate=self.framerate, format="rgb")
        self.threads.append(DotMapScanScreen.LivePreviewThread(
            camera=self.camera,
            renderer=self.renderer,
            overlay=self.overlay,
            instructions_text=self.instructions_text,
        ))
        self.detection_thread = DotMapScanScreen.DetectionThread(
            camera=self.camera,
            detector=DotMapDetector(self.wordlist, self.overlay, self.rotation),
        )
        self.threads.append(self.detection_thread)


    @property
    def rotation(self) -> int:
        # Same orientation SeedSigner uses for its QR preview, incl. the user's
        # camera rotation setting.
        return 90 + (self.camera._camera_rotation or 0)


    class LivePreviewThread(BaseThread):
        def __init__(self, camera, renderer: renderer.Renderer, overlay: DotMapOverlay, instructions_text: str):
            self.camera = camera
            self.renderer = renderer
            self.overlay = overlay
            self.instructions_text = instructions_text
            super().__init__()


        def run(self):
            last = None
            while self.keep_running:
                if self.camera._video_stream is None:
                    break
                frame = self.camera.read_video_stream()
                if frame is None or frame is last:
                    time.sleep(0.02)
                    continue
                last = frame
                rotation = 90 + (self.camera._camera_rotation or 0)
                image = render_dot_map_preview(
                    upright_frame(frame, rotation), self.overlay,
                    self.renderer.canvas_width, self.renderer.canvas_height,
                    self.instructions_text)
                with self.renderer.lock:
                    self.renderer.show_image(image, show_direct=True)


    class DetectionThread(BaseThread):
        def __init__(self, camera, detector: DotMapDetector):
            self.camera = camera
            self.detector = detector
            self.decision = None
            self.error = None
            super().__init__()


        def run(self):
            last = None
            try:
                while self.keep_running and self.decision is None:
                    if self.camera._video_stream is None:
                        break
                    frame = self.camera.read_video_stream()
                    if frame is None or frame is last:
                        time.sleep(0.02)
                        continue
                    last = frame
                    self.decision = self.detector.process(frame)
            except Exception as e:
                import traceback
                logger.error(traceback.format_exc())
                self.error = e


    def _run(self):
        from seedsigner.hardware.buttons import HardwareButtonsConstants

        try:
            while True:
                # Poll often: SeedSigner reads the current button state, so a short
                # press is only seen if we look while it is held down.
                if (self.hw_inputs.check_for_low(HardwareButtonsConstants.KEY_RIGHT)
                        or self.hw_inputs.check_for_low(HardwareButtonsConstants.KEY_LEFT)):
                    return None
                if self.detection_thread.error is not None:
                    raise self.detection_thread.error
                if self.detection_thread.decision is not None:
                    return self.detection_thread.decision
                time.sleep(0.02)
        finally:
            self.detection_thread.stop()
            self.camera.stop_video_stream_mode()
