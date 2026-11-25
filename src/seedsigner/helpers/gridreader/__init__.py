"""
gridreader: finds a grid of black/white dots in a camera frame (used by the
Dot Map scanner).

Vendored from the grid-pattern-recognition project (`gridreader/detector.py`,
unchanged). It needs numpy and OpenCV (`cv2`), which is why it is only
imported while a Dot Map is being scanned. To update it, copy the newer
`detector.py` over this one.
"""
from .detector import DetectorConfig, GridResult, detect_grid

__all__ = ["DetectorConfig", "GridResult", "detect_grid"]
