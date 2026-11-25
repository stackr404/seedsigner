"""Detect an 11 x 24 (or 11 x 23) grid of black/white dots or squares in a camera image.

Pipeline (all steps are cheap enough for a Raspberry Pi Zero):

1. Down-scale the image so its longest side is ``work_size`` pixels.
2. Adaptive-threshold it twice (dark-on-light and light-on-dark) and collect
   small, compact connected components ("markers"): filled black dots, the
   white centres of outlined dots, white squares on a grey card, etc.
3. Link markers to their nearest neighbours of similar size and keep the big
   clusters - a printed grid forms one dense cluster, background clutter
   rarely does.
4. Take the convex hull of a cluster, reduce it to its four corners and use
   them to seed a homography from grid coordinates (col, row) to pixels.
   This is what makes the detector tolerant of tilt, rotation and
   perspective (a hand-held camera).
5. Refine the homography by snapping every marker to its nearest lattice
   point and re-fitting with RANSAC, then find the 11 x 24 window that the
   markers fill.
6. Warp the grid to a flat, square-celled image, flatten the lighting, and
   sample the centre of each cell.  The samples are split into two classes
   (Otsu); dark = 1, light = 0.

If the white positions are completely invisible (only black dots are
printed) the cluster cannot tell where the grid ends, so a second strategy
("border") looks for a printed rectangular frame around the grid instead
and uses ``border_margin`` to locate the cells inside it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

MODES = ("auto", "markers", "border")


@dataclass
class DetectorConfig:
    cols: int = 11
    # Accepted number of rows: one size, or several tried in order.  The
    # default accepts both 24-row and 23-row grids.  A grid is only ever
    # read at its true size: a 23-row window inside a 24-row grid is
    # rejected because the extra row just outside it is populated.
    rows: int | tuple[int, ...] = (24, 23)
    mode: str = "auto"
    # Longest side (px) of the image used to locate the grid.  Smaller is
    # faster; the grid must still be a few pixels per cell at this size.
    work_size: int = 640
    # Markers mode: markers that must be detected outright (as a fraction of
    # the cells) to start fitting a lattice.  Black dots alone are enough.
    min_markers: float = 0.2
    # Markers mode: fraction of the cells in which a (possibly faint) marker
    # must be visible once the lattice is known.
    min_coverage: float = 0.85
    # Markers mode: contrast score (0..1) above which a cell counts as
    # holding a marker.
    presence_threshold: float = 0.12
    # Ruled-table grids: line contrast (0..1) on all four sides of a cell
    # above which an empty box still counts as part of the grid.
    ruled_threshold: float = 0.08
    # Markers mode: max median distance of markers from their lattice point,
    # in cell pitches.
    max_residual: float = 0.15
    # Border mode: distance from the INSIDE edge of the printed frame to the
    # centre of the first column / row, in cell pitches (x, y).
    border_margin: tuple[float, float] = (1.2, 1.2)
    # Radius of the square patch sampled at each cell centre, in pitches.
    sample_radius: float = 0.15
    # Minimum brightness gap (0..1, after lighting normalisation) between the
    # mean "white" and mean "black" cell.
    min_contrast: float = 0.25
    # Every cell must be at least this far from its black/white threshold,
    # as a fraction of the local black-to-white contrast (0 = on the
    # threshold, 0.5 = exactly at the black or white level); otherwise the
    # read is rejected as ambiguous.  Clean prints score ~0.4-0.5.
    min_margin: float = 0.15


@dataclass
class GridResult:
    bits: np.ndarray          # shape (rows, cols), values 0/1
    homography: np.ndarray    # 3x3, maps grid (col, row) -> input image pixels
    values: np.ndarray        # shape (rows, cols), normalised cell brightness
    threshold: np.ndarray     # per-cell brightness threshold between 0 and 1
    method: str               # "markers" or "border"
    contrast: np.ndarray | float = 1.0  # local white level minus black level
    # How the grid's extent was established: "cells" (marks visible in nearly
    # every cell, or a ruled table), "marks" (detected marks alone), or
    # "frame" (printed frame, border mode).
    extent: str = "cells"

    def lines(self) -> list[str]:
        return ["".join(str(int(b)) for b in row) for row in self.bits]

    @property
    def margin(self) -> float:
        """Smallest distance of any cell from its threshold, as a fraction of
        the local contrast (0 = ambiguous, 0.5 = ideal)."""
        return float(np.min(np.abs(self.values - self.threshold) / self.contrast))


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

def detect_grid(image: np.ndarray, config: DetectorConfig | None = None) -> GridResult | None:
    """Find the grid in a BGR or grayscale image. Returns None if not found."""
    cfg = config or DetectorConfig()
    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    # One config per accepted grid size, largest first; internals use an int.
    sizes = sorted({cfg.rows} if isinstance(cfg.rows, int) else set(cfg.rows), reverse=True)
    if not sizes:
        raise ValueError("rows must name at least one grid size")
    variants = [replace(cfg, rows=r) for r in sizes]

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, cfg.work_size / max(gray.shape))
    small = gray if scale == 1.0 else cv2.resize(
        gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Maps small-image pixels back to full-resolution pixels.
    unscale = np.diag([1.0 / scale, 1.0 / scale, 1.0])

    dark, dark_paper, dark_strict, bright = _threshold_masks(small)
    sets = _marker_sets(dark, dark_paper, dark_strict, bright)
    dark_markers = next(sets)

    result = None
    if cfg.mode in ("auto", "markers"):
        result = _detect_by_markers(gray, small, dark_markers, unscale, variants)
        for markers in sets:  # remaining marker sets, in order
            if result is not None:
                break
            result = _detect_by_markers(gray, small, markers, unscale, variants)
    # When only detected marks fixed the extent, blank rows at the edge of
    # the grid are invisible (e.g. black dots only, an all-white first row),
    # so a 24-row card could pass as 23 rows.  A printed frame, if there is
    # one, fixes the extent independently, so its answer takes precedence.
    check_frame = result is None or (result.extent == "marks" and cfg.mode == "auto")
    for v in variants if cfg.mode in ("auto", "border") and check_frame else ():
        framed = _detect_by_border(gray, dark_strict, dark_markers, unscale, v)
        if framed is not None:
            framed.extent = "frame"
            return framed
    return result


# --------------------------------------------------------------------------
# Marker extraction
# --------------------------------------------------------------------------

def _odd(n: int) -> int:
    n = max(3, int(n))
    return n if n % 2 else n + 1


def _threshold_masks(small: np.ndarray, offset: int = 10):
    """Locally-adaptive masks: (dark, dark_paper, dark_strict, bright).

    ``dark`` is a plain adaptive threshold (below local mean - offset); it
    keeps thin outlines such as hollow rings.  ``dark_paper`` is anything
    clearly darker than the local paper (local max); it catches blurred,
    low-contrast hollow markers next to solid black ones, which pull the
    local mean down.  The strict masks additionally
    require the pixel to be past the midpoint between the local mean and the
    local min/max, which keeps a mid-grey card background out of them when
    the grid uses black and white squares on grey.
    """
    blur = cv2.GaussianBlur(small, (3, 3), 0)
    block = _odd(max(small.shape) // 20)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (block, block))
    mean = cv2.blur(blur, (block, block)).astype(np.int16)
    lo = cv2.erode(blur, kernel).astype(np.int16)
    hi = cv2.dilate(blur, kernel).astype(np.int16)
    px = blur.astype(np.int16)
    dark = px < mean - offset
    paper = px < hi - np.maximum(offset, (hi - lo) // 4)
    strict = dark & (2 * px < mean + lo)
    bright = (px > mean + offset) & (2 * px > mean + hi)
    return tuple(m.astype(np.uint8) * 255 for m in (dark, paper, strict, bright))


def _blob_filter(area, w, h, img_area):
    aspect = w / h
    fill = area / (w * h)
    return ((area >= 6) & (area <= img_area / 150) & (w >= 2) & (h >= 2)
            & (aspect > 1 / 3) & (aspect < 3) & (fill >= 0.45))


def _dedupe(markers: np.ndarray) -> np.ndarray:
    """Drop markers centred inside a bigger marker (e.g. the same blob found
    in two masks, or the hole of a ring)."""
    if len(markers) < 2:
        return markers
    markers = markers[np.argsort(-markers[:, 2])]   # biggest first
    cell = max(4.0, float(markers[:, 2].max()) * 0.35)
    buckets: dict[tuple[int, int], list[int]] = {}
    keep = []
    for i, (x, y, size, _) in enumerate(markers):
        bx, by = int(x // cell), int(y // cell)
        dup = False
        for key in ((bx + dx, by + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            for j in buckets.get(key, ()):
                if (markers[j, 0] - x) ** 2 + (markers[j, 1] - y) ** 2 < (0.35 * markers[j, 2]) ** 2:
                    dup = True
                    break
            if dup:
                break
        if not dup:
            keep.append(i)
            buckets.setdefault((bx, by), []).append(i)
    return markers[keep]


def _dark_blobs(dark: np.ndarray, img_area: int) -> np.ndarray:
    contours, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    rows = []
    if contours:
        outer = [c for c, hh in zip(contours, hier[0]) if hh[3] < 0 and len(c) >= 3]
        if outer:
            rects = np.array([cv2.boundingRect(c) for c in outer], np.float32)
            w, h = rects[:, 2] + 1, rects[:, 3] + 1
            for i in np.flatnonzero(_blob_filter(w * h * 0.8, w, h, img_area)):
                m = cv2.moments(outer[i])
                if m["m00"] <= 0:
                    continue
                # Polygon area runs through boundary pixel centres; add the
                # half-pixel rim back so small blobs are not under-sized.
                area = m["m00"] + 0.5 * cv2.arcLength(outer[i], True)
                rows.append((m["m10"] / m["m00"], m["m01"] / m["m00"], area, w[i], h[i]))
    if not rows:
        return np.zeros((0, 4), np.float32)
    r = np.array(rows, np.float32)
    keep = _blob_filter(r[:, 2], r[:, 3], r[:, 4], img_area)
    return np.column_stack([r[keep, :2], np.sqrt(r[keep, 2]), np.zeros(keep.sum())])


def _bright_blobs(bright: np.ndarray, img_area: int) -> np.ndarray:
    n, _, stats, cents = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if n <= 1:
        return np.zeros((0, 4), np.float32)
    stats, cents = stats[1:], cents[1:]
    keep = _blob_filter(stats[:, cv2.CC_STAT_AREA].astype(np.float32),
                        stats[:, cv2.CC_STAT_WIDTH].astype(np.float32),
                        stats[:, cv2.CC_STAT_HEIGHT].astype(np.float32), img_area)
    return np.column_stack([cents[keep], np.sqrt(stats[keep, cv2.CC_STAT_AREA]),
                            np.ones(keep.sum())]).astype(np.float32)


def _cap(markers: np.ndarray, max_markers: int = 2000) -> np.ndarray:
    """Keep the CPU bounded on cluttered scenes (keeps the biggest blobs)."""
    if len(markers) > max_markers:
        markers = markers[np.argsort(-markers[:, 2])[:max_markers]]
    return markers.astype(np.float32)


def _marker_sets(dark, dark_paper, dark_strict, bright):
    """Candidate marker sets ``[x, y, size, polarity]``, tried in order.

    1. Dark blobs only (holes filled).  Hollow rings/squares and filled dots
       are all dark outlines, so every cell is present.  Bright blobs are
       left out on purpose: the paper gaps between hollow markers form a
       second lattice offset by half a cell that would confuse the fit.
    2. Strict dark + bright blobs, for black and white squares on a
       mid-grey card (the plain dark mask would pick up the grey gaps).
    3. Bright blobs only, for a dark board (e.g. beads in a black board
       on a light table), where the whole board counts as "dark" and the
       dark masks merge into one region; the highlights on the beads are
       the reliable marks.
    """
    area = dark.shape[0] * dark.shape[1]
    strict = _dark_blobs(dark_strict, area)
    dark_all = _cap(_dedupe(np.vstack([_dark_blobs(dark, area),
                                       _dark_blobs(dark_paper, area), strict])))
    yield dark_all
    bright_all = _bright_blobs(bright, area)
    yield _cap(np.vstack([strict, bright_all]))
    yield _cap(bright_all)


def _clusters(markers: np.ndarray, k: int = 6) -> list[np.ndarray]:
    """Group markers that are near neighbours of similar size.

    Returns index arrays, biggest cluster first.
    """
    n = len(markers)
    if n < 2:
        return [np.arange(n)] if n else []
    pts = markers[:, :2]
    size = markers[:, 2]
    k = min(k, n - 1)

    nbr = np.empty((n, k), np.int32)
    nbr_d = np.empty((n, k), np.float32)
    for s in range(0, n, 256):  # chunked to bound memory on a Pi Zero
        d = np.linalg.norm(pts[s:s + 256, None, :] - pts[None, :, :], axis=2)
        d[np.arange(d.shape[0]), np.arange(s, s + d.shape[0])] = np.inf
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        nbr[s:s + 256] = idx
        nbr_d[s:s + 256] = np.take_along_axis(d, idx, axis=1)

    nn = nbr_d.min(axis=1)
    parent = np.arange(n)

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    edges = []
    for i in range(n):
        for j, dij in zip(nbr[i], nbr_d[i]):
            ratio = size[i] / size[j]
            if (dij < 2.5 * min(nn[i], nn[j]) and 0.45 < ratio < 2.2
                    and dij > 0.8 * max(size[i], size[j])):
                edges.append((i, int(j)))
    # A stray blob touching the grid typically has a single link; grid
    # markers (even corners) have at least three.  Ignore weakly linked ones.
    degree = np.zeros(n, int)
    for i, j in set((min(e), max(e)) for e in edges):
        degree[i] += 1
        degree[j] += 1
    for i, j in edges:
        if degree[i] >= 2 and degree[j] >= 2:
            a, b = find(i), find(j)
            if a != b:
                parent[a] = b
    roots = np.array([find(i) for i in range(n)])
    groups = [np.flatnonzero(roots == r) for r in np.unique(roots)]
    groups.sort(key=len, reverse=True)
    return groups


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------

def _orientations(quad: np.ndarray, cols: int, rows: int, margin=(0.0, 0.0)):
    """Yield candidate homographies (grid -> image) for a 4-corner quad.

    The quad's long sides are matched to the grid's 24-row axis, and of the
    two remaining choices (0 / 180 degrees) the one that keeps row 0 at the
    top of the image is tried first.
    """
    q = quad.astype(np.float32)
    # Same winding as the canonical corners below (clockwise on screen).
    x, y = q[:, 0], q[:, 1]
    if 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y) < 0:
        q = q[::-1].copy()
    mx, my = margin
    g = np.array([[-mx, -my], [cols - 1 + mx, -my],
                  [cols - 1 + mx, rows - 1 + my], [-mx, rows - 1 + my]], np.float32)

    side = [np.linalg.norm(q[(i + 1) % 4] - q[i]) for i in range(4)]
    cands = []
    for k in range(4):
        qk = np.roll(q, -k, axis=0)
        short = side[k] + side[(k + 2) % 4]            # mapped to the 11-col edges
        long_ = side[(k + 1) % 4] + side[(k + 3) % 4]  # mapped to the 24-row edges
        aspect_ok = (short < long_) == (cols < rows)
        down = ((qk[2] + qk[3]) / 2 - (qk[0] + qk[1]) / 2)[1]  # row axis pointing down
        cands.append((not aspect_ok, -down, k, qk))
    cands.sort(key=lambda c: (c[0], c[1]))
    # cands[1] is the 180-degree twin of cands[0]; it would fit equally well,
    # so it is never tried (use the BIP39 checksum option to resolve it).
    for cand in (cands[0], cands[2]):
        yield cv2.getPerspectiveTransform(g, cand[3])


def _to_grid(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    if len(pts) == 0:  # OpenCV returns None for an empty input
        return np.zeros((0, 2))
    return cv2.perspectiveTransform(
        pts.reshape(-1, 1, 2).astype(np.float64), np.linalg.inv(H)).reshape(-1, 2)


def _snap(H: np.ndarray, pts: np.ndarray, tol: float):
    """Match points to lattice cells. Returns (cells, point indices, residuals),
    one point per cell (the closest)."""
    if len(pts) == 0:
        return np.zeros((0, 2), int), np.zeros(0, int), np.zeros(0)
    g = _to_grid(H, pts)
    r = np.round(g)
    res = np.linalg.norm(g - r, axis=1)
    idx = np.flatnonzero(res < tol)
    idx = idx[np.argsort(res[idx])]
    seen, keep = set(), []
    for i in idx:
        key = (int(r[i, 0]), int(r[i, 1]))
        if key not in seen:
            seen.add(key)
            keep.append(i)
    keep = np.array(keep, dtype=int)
    return r[keep].astype(int), keep, res[keep]


def _refine(H: np.ndarray, pts: np.ndarray, pitch_px: float, iters: int = 5):
    for it in range(iters):
        tol = 0.45 if it == 0 else 0.3
        cells, idx, _ = _snap(H, pts, tol)
        if len(idx) < 8:
            return None
        Hn, _ = cv2.findHomography(cells.astype(np.float64), pts[idx].astype(np.float64),
                                   cv2.RANSAC, max(1.0, 0.25 * pitch_px))
        if Hn is None:
            return None
        H = Hn
    return H


# --------------------------------------------------------------------------
# Strategy 1: every position shows a marker (black and white)
# --------------------------------------------------------------------------

_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1),             # neighbours
          (1, 1), (1, -1), (-1, 1), (-1, -1),         # diagonals
          (2, 0), (-2, 0), (0, 2), (0, -2))           # skip one missing cell


def _grow_lattice(pts: np.ndarray, sizes: np.ndarray, d: np.ndarray, seed: int):
    """Assign integer lattice coordinates to markers by walking outwards
    from ``seed``.

    The two basis vectors are measured at the seed and re-measured at every
    unit step, so the walk follows perspective distortion.  A point is
    accepted only if it lies within 0.3 pitch of the predicted position and
    is of similar size, so blobs that are not on the lattice (clutter, gaps
    between markers) are not picked.  Diagonal and two-cell steps let the
    walk cross cells whose marker was not detected (often faint hollow ones).
    Returns (coords (M, 2) int, point indices (M,)) or None.
    """
    order = np.argsort(d[seed])[1:13]
    ratio = sizes[order] / sizes[seed]
    order = order[(ratio > 0.7) & (ratio < 1.4)]
    if len(order) < 2:
        return None
    offs = pts[order] - pts[seed]
    lens = np.linalg.norm(offs, axis=1)
    u = offs[np.argmin(lens)]
    cosang = np.abs(offs @ u) / (lens * np.linalg.norm(u) + 1e-9)
    perp = np.flatnonzero(cosang < 0.5)
    if not len(perp):
        return None
    v = offs[perp[np.argmin(lens[perp])]]
    # If the true neighbour was missed, v may be a diagonal (u + w).  Gauss
    # lattice reduction turns any basis into the shortest, most orthogonal
    # one spanning the same lattice (u + w -> w).
    for _ in range(8):
        if v @ v < u @ u:
            u, v = v, u
        k = round(float(v @ u) / float(u @ u))
        if k == 0:
            break
        v = v - k * u

    # Every step lands within ~2.3 pitch, so only near neighbours can match.
    k = min(24, len(pts) - 1)
    near = np.argpartition(d, k, axis=1)[:, :k + 1]

    coords = {seed: (0, 0)}
    basis = {seed: (u, v)}
    taken = {(0, 0)}
    queue = [seed]
    head = 0
    while head < len(queue):
        i = queue[head]
        head += 1
        a, b = coords[i]
        bu, bv = basis[i]
        tol = 0.3 * min(np.linalg.norm(bu), np.linalg.norm(bv))
        for da, db in _STEPS:
            key = (a + da, b + db)
            if key in taken:
                continue
            pred = pts[i] + bu * da + bv * db
            cand = near[i]
            diff = pts[cand] - pred
            dist2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
            best = int(np.argmin(dist2))
            j = int(cand[best])
            if dist2[best] > tol * tol or j in coords or not 0.6 < sizes[j] / sizes[i] < 1.6:
                continue
            actual = pts[j] - pts[i]
            coords[j] = key
            taken.add(key)
            if db == 0 and abs(da) == 1:
                basis[j] = (actual * da, bv)
            elif da == 0 and abs(db) == 1:
                basis[j] = (bu, actual * db)
            else:
                basis[j] = (bu, bv)
            queue.append(j)
    idx = np.array(list(coords.keys()))
    return np.array([coords[i] for i in idx]), idx


def _cell_presence(small: np.ndarray, H: np.ndarray, a0: int, a1: int, b0: int, b1: int,
                   cell: int = 10, pad: int = 3) -> np.ndarray:
    """Score in [0, 1] for "a marker is printed here" for each lattice cell
    (a0..a1) x (b0..b1): how much the middle of the cell differs from the
    paper gaps at its corners.  Works for faint hollow outlines too, because
    even a thin ring changes the average brightness of the cell centre.
    Cells whose centre falls outside the image score 0.  ``pad`` is how many
    cells of the region lie outside the detected marks; the contrast scale
    is measured inside them only.
    """
    na, nb = a1 - a0 + 1, b1 - b0 + 1
    to_lattice = np.array([[1 / cell, 0, a0 - 0.5], [0, 1 / cell, b0 - 0.5], [0, 0, 1]])
    warped = cv2.warpPerspective(small, H @ to_lattice, (na * cell, nb * cell),
                                 flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    centre = cv2.blur(warped, (7, 7))[cell // 2::cell, cell // 2::cell][:nb, :na]
    # Compare the centre with the 4 cell corners, the points furthest from
    # any mark.  A real mark is darker than at least 3 corners (black dot,
    # hollow ring) or brighter than at least 3 (white square, silver bead):
    # the 2nd-smallest difference allows one corner darkened by a neighbour.
    # A cell straddling the card / board edge has corners on both sides of
    # the edge and so scores ~0, whatever the background.
    b3 = cv2.blur(warped, (3, 3))
    ys = np.clip(np.arange(nb + 1) * cell, 0, nb * cell - 1)
    xs = np.clip(np.arange(na + 1) * cell, 0, na * cell - 1)
    cg = b3[np.ix_(ys, xs)]
    corners = np.stack([cg[:-1, :-1], cg[:-1, 1:], cg[1:, :-1], cg[1:, 1:]])
    darker = np.sort(corners - centre, axis=0)[1]
    brighter = np.sort(centre - corners, axis=0)[1]
    # Normalise by the spread of the cell centres (marks and background),
    # not of all pixels, so a bright table around a dark board does not
    # squash the grid's own contrast.
    inside_marks = (slice(pad, nb - pad), slice(pad, na - pad)) if nb > 2 * pad and na > 2 * pad \
        else (slice(None), slice(None))
    lo, hi = np.percentile(centre[inside_marks], [3, 97])
    scale = max(hi - lo, 20.0)
    darker, brighter = np.maximum(darker, 0) / scale, np.maximum(brighter, 0) / scale
    # Which kinds of mark does this grid use?  On paper the background is the
    # brightest thing, so "brighter than the background" marks do not exist;
    # counting them anyway makes the cells just past a narrow card margin
    # (paper centre, dark corners) look like marks.  A polarity is used only
    # if at least 10% of the cells among the detected marks show it.
    for side in (darker, brighter):
        if np.mean(side[inside_marks] > 0.12) < 0.1:
            side[:] = 0
    # Cells centred outside the image cannot be judged.
    aa, bb = np.meshgrid(np.arange(a0, a1 + 1), np.arange(b0, b1 + 1))
    p = cv2.perspectiveTransform(
        np.stack([aa, bb], -1).reshape(-1, 1, 2).astype(np.float64), H).reshape(nb, na, 2)
    h, w = small.shape
    inside = (p[..., 0] >= 0) & (p[..., 0] < w) & (p[..., 1] >= 0) & (p[..., 1] < h)
    # Indexed [b - b0, a - a0]: (dark-mark score, bright-mark score).
    return np.where(inside, darker, 0.0), np.where(inside, brighter, 0.0)



def _ruled_presence(small: np.ndarray, H: np.ndarray, a0: int, a1: int, b0: int, b1: int,
                    cell: int = 12) -> np.ndarray:
    """Score in [0, 1] for "this cell is drawn as a box of ruled lines", for
    grids printed as a table with a dot in some of the boxes (empty box = 0).

    For every cell edge, measure how much darker a thin line on it is than
    the paper on its brighter side; a cell's score is its WEAKEST edge.  So
    a cell needs a line on all four sides: the cell just outside the grid
    (one shared line) and a plain grey card (no line contrast) score ~0.
    """
    na, nb = a1 - a0 + 1, b1 - b0 + 1
    to_lattice = np.array([[1 / cell, 0, a0 - 1.5], [0, 1 / cell, b0 - 1.5], [0, 0, 1]])
    w = cv2.warpPerspective(small, H @ to_lattice, ((na + 2) * cell, (nb + 2) * cell),
                            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    off = 3                                              # "beside the line", in px
    darkest_v = cv2.erode(w, np.ones((3, 1), np.uint8))  # thin line, wherever within +-1 px
    darkest_h = cv2.erode(w, np.ones((1, 3), np.uint8))
    ys = (1 + np.arange(nb + 1)) * cell                  # horizontal edge positions
    xs = (1 + np.arange(na + 1)) * cell                  # vertical edge positions
    h_con = np.maximum(w[ys - off], w[ys + off]) - darkest_v[ys]              # (nb+1, width)
    v_con = np.maximum(w[:, xs - off], w[:, xs + off]) - darkest_h[:, xs]     # (height, na+1)
    # Average along each cell's edge, skipping 2 px at the corners.
    spans = [slice(s + 2, s + cell - 2) for s in (1 + np.arange(max(na, nb))) * cell]
    h_edge = np.stack([h_con[:, spans[i]].mean(axis=1) for i in range(na)], axis=1)  # (nb+1, na)
    v_edge = np.stack([v_con[spans[j], :].mean(axis=0) for j in range(nb)], axis=0)  # (nb, na+1)
    weakest = np.min(np.stack([h_edge[:-1], h_edge[1:], v_edge[:, :-1], v_edge[:, 1:]]), axis=0)
    lo, hi = np.percentile(w, [3, 97])
    return np.clip(weakest / max(hi - lo, 20.0), 0, None)  # indexed [b - b0, a - a0]


def _window_sums(m: np.ndarray, h: int, w: int) -> np.ndarray:
    """Sum of every h x w window of m (valid positions only)."""
    if m.shape[0] < h or m.shape[1] < w:
        return np.zeros((0, 0))
    ii = np.pad(m, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]


def _locate_window(small, H, cells, cfg):
    """Find the cols x rows block of cells that hold markers.

    Returns a homography mapping (col, row) of that block to image pixels,
    or None if no clean, fully populated block of the right size exists.
    """
    pad = 3
    a0, b0 = cells.min(axis=0) - pad
    a1, b1 = cells.max(axis=0) + pad
    if (a1 - a0) > 4 * max(cfg.cols, cfg.rows) or (b1 - b0) > 4 * max(cfg.cols, cfg.rows):
        return None  # implausibly large lattice: not our grid
    darker, brighter = _cell_presence(small, H, a0, a1, b0, b1)
    score = np.maximum(darker, brighter)
    # Adapt to the print contrast.  Black cells score far higher than hollow
    # ones, so anchor on the weakest real markers: the 10th percentile of
    # the best-scoring cols x rows cells.
    top = np.sort(score.ravel())[::-1][:cfg.cols * cfg.rows]
    thr = max(cfg.presence_threshold, 0.6 * float(np.percentile(top, 10)))
    present = score > thr
    # Grids printed as a ruled table: an empty box has no mark but is still
    # part of the grid, which the line test detects.  Evidence is only ever
    # added, never substituted, so the check that the grid does not continue
    # past the block can only get stricter.
    ruled = _ruled_presence(small, H, a0, a1, b0, b1) > cfg.ruled_threshold
    if ruled.sum() >= 0.2 * cfg.cols * cfg.rows:
        # An empty box is itself a bright centre with dark corners (line
        # crossings), so for a table the bright-mark score is meaningless and
        # would also flag the cells just past a narrow card margin.  Boxes
        # come from the line test; the dark-mark score still sees the dots.
        present = (darker > thr) | ruled
    any_evidence = present
    marked = np.zeros_like(present)
    marked[cells[:, 1] - b0, cells[:, 0] - a0] = True
    present = (present | marked).astype(np.float64)
    any_evidence = (any_evidence | marked).astype(np.float64)
    marked = marked.astype(np.float64)

    best = None
    for swap in (False, True):
        wa, wb = (cfg.rows, cfg.cols) if swap else (cfg.cols, cfg.rows)
        sums = _window_sums(present, wb, wa)
        if not sums.size:
            continue
        j, i = np.unravel_index(np.argmax(sums), sums.shape)
        if best is None or sums[j, i] > best[0]:
            best = (sums[j, i], swap, i, j, wa, wb)
    if best is None:
        return None
    total, swap, i, j, wa, wb = best
    # The lines just outside the block must be inside the examined region,
    # or a bigger grid could not be told apart from this one.
    if i == 0 or j == 0 or i + wa >= present.shape[1] or j + wb >= present.shape[0]:
        return None

    def outside_lines(m):
        return [line for line in (
            m[j:j + wb, i - 1] if i > 0 else None,
            m[j:j + wb, i + wa] if i + wa < m.shape[1] else None,
            m[j - 1, i:i + wa] if j > 0 else None,
            m[j + wb, i:i + wa] if j + wb < m.shape[0] else None) if line is not None]

    # Accept the block on either kind of evidence:
    # (a) nearly every cell visibly holds a mark, every row and column is
    #     populated (rejects smaller grids padded with blanks) and the lines
    #     just outside are nearly empty (rejects bigger grids / misfits; on
    #     correct reads they show <= 0.13, a missed real row >= 0.36); or
    # (b) the DETECTED marks alone pin the block down: every row and column
    #     contains some, and the lines just outside contain almost none.
    #     Detected marks cannot see rows whose marks were all missed, so
    #     here the lines outside must also show no other evidence at all.
    win = present[j:j + wb, i:i + wa]
    by_presence = (total >= cfg.min_coverage * cfg.cols * cfg.rows
                   and win.mean(axis=0).min() >= 0.5 and win.mean(axis=1).min() >= 0.5
                   and all(line.mean() <= 0.25 for line in outside_lines(present)))
    mwin = marked[j:j + wb, i:i + wa]
    by_marks = (mwin.mean() >= 0.4
                and mwin.mean(axis=0).min() >= 0.25 and mwin.mean(axis=1).min() >= 0.25
                and all(line.sum() == 0 for line in outside_lines(marked))
                and all(line.mean() <= 0.1 for line in outside_lines(any_evidence)))
    if not (by_presence or by_marks):
        return None
    # Detected marks land on the lattice only where something is printed, so
    # if they continue past the block the grid is bigger than this block.
    if any(line.mean() > 0.25 for line in outside_lines(marked)):
        return None

    sa, sb = a0 + i, b0 + j  # lattice coords of the block's first cell
    if swap:   # lattice axis a runs along the rows
        T = np.array([[0, 1, sa], [1, 0, sb], [0, 0, 1]], np.float64)
    else:
        T = np.array([[1, 0, sa], [0, 1, sb], [0, 0, 1]], np.float64)
    return _orient(H @ T, cfg), ("cells" if by_presence else "marks")


def _orient(H, cfg):
    """Make (col, row) read like the page: not mirrored, row 0 at the top."""
    cols, rows = cfg.cols, cfg.rows
    c = np.array([(cols - 1) / 2, (rows - 1) / 2])
    p = cv2.perspectiveTransform(np.array([[c, c + [1, 0], c + [0, 1]]], np.float64), H)[0]
    dc, dr = p[1] - p[0], p[2] - p[0]
    if dc[0] * dr[1] - dc[1] * dr[0] < 0:   # mirrored: flip the columns
        H = H @ np.array([[-1, 0, cols - 1], [0, 1, 0], [0, 0, 1]], np.float64)
        dc = -dc
    if dr[1] < 0:                            # upside down: rotate 180 degrees
        H = H @ np.array([[-1, 0, cols - 1], [0, -1, rows - 1], [0, 0, 1]], np.float64)
    return H


def _detect_by_markers(gray, small, markers, unscale, variants):
    """``variants``: one config per accepted grid size, tried in order once
    the lattice has been fitted."""
    cfg = variants[-1]  # smallest grid: the most permissive marker count
    n_cells = cfg.cols * cfg.rows
    need = int(cfg.min_markers * n_cells)
    for group in _clusters(markers)[:3]:
        if len(group) < need:
            break
        m = markers[group]
        # Drop size outliers inside the cluster.
        med = np.median(m[:, 2])
        m = m[(m[:, 2] > 0.4 * med) & (m[:, 2] < 2.5 * med)]
        pts, sizes = m[:, :2].astype(np.float64), m[:, 2]
        if len(pts) < need:
            continue
        d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
        np.fill_diagonal(d, np.inf)
        pitch = float(np.median(d.min(axis=1)))
        np.fill_diagonal(d, 0)

        # Seeds: points with the most neighbours about one pitch away (so the
        # basis measured there is a true one-cell step), nearest the middle
        # first.  Try a few and keep the biggest lattice.
        support = np.sum(d < 1.3 * pitch, axis=1) - 1
        centre_dist = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
        seeds = np.lexsort((centre_dist, -support))[:5]
        best = None
        for seed in seeds:
            grown = _grow_lattice(pts, sizes, d, int(seed))
            if grown is not None and (best is None or len(grown[1]) > len(best[1])):
                best = grown
            if best is not None and len(best[1]) >= 0.8 * len(pts):
                break
        if best is None or len(best[1]) < need:
            continue
        cells, idx = best
        H, _ = cv2.findHomography(cells.astype(np.float64), pts[idx], cv2.RANSAC,
                                  max(1.0, 0.25 * pitch))
        if H is None:
            continue
        H = _refine(H, pts, pitch, iters=2)
        if H is None:
            continue
        cells, _, res = _snap(H, pts, 0.3)
        if len(cells) < need or np.median(res) > cfg.max_residual:
            continue
        for v in variants:
            located = _locate_window(small, H, cells, v)
            if located is None:
                continue
            Hw, extent = located
            res = _classify(gray, unscale @ Hw, v, "markers")
            if res is not None:
                res.extent = extent
                return res
    return None


# --------------------------------------------------------------------------
# Strategy 2: only black positions are visible, grid sits inside a frame
# --------------------------------------------------------------------------

def _find_frame(dark: np.ndarray) -> np.ndarray | None:
    """Corners of the inside edge of a printed rectangular frame.

    The inside edge (frame against the white card) has strong contrast
    whatever the background, unlike the outside edge.  It is the boundary of
    a *hole* in the dark mask.
    """
    contours, hier = cv2.findContours(dark, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    min_area = 0.03 * dark.shape[0] * dark.shape[1]
    best, best_area = None, 0.0
    for c, h in zip(contours, hier[0]):
        if h[3] < 0:          # not a hole
            continue
        area = cv2.contourArea(c)
        if area < min_area or area <= best_area:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            best, best_area = approx.reshape(4, 2), area
    return best


def _detect_by_border(gray, dark, dark_markers, unscale, cfg):
    quad = _find_frame(dark)
    if quad is None:
        return None
    pts = dark_markers[:, :2] if len(dark_markers) else np.zeros((0, 2), np.float32)
    H = next(_orientations(quad, cfg.cols, cfg.rows, cfg.border_margin))
    # Nudge the fit with the black dots, without letting it shift cells.
    if len(pts) >= 12:
        g = _to_grid(H, pts)
        inside = ((g[:, 0] > -0.5) & (g[:, 0] < cfg.cols - 0.5)
                  & (g[:, 1] > -0.5) & (g[:, 1] < cfg.rows - 0.5))
        cells, idx, _ = _snap(H, pts[inside], 0.35)
        if len(idx) >= 12:
            Hn, _ = cv2.findHomography(cells.astype(np.float64),
                                       pts[inside][idx].astype(np.float64),
                                       cv2.RANSAC, 2.0)
            if Hn is not None:
                # Accept the nudge only if no cell centre moved by more than
                # 0.3 pitch; a bigger move means the dots don't fit the frame.
                grid = np.array([[c, r] for r in (0, cfg.rows - 1) for c in (0, cfg.cols - 1)],
                                np.float64).reshape(-1, 1, 2)
                moved = _to_grid(H, cv2.perspectiveTransform(grid, Hn)) - grid.reshape(-1, 2)
                if np.linalg.norm(moved, axis=1).max() > 0.3:
                    return None
                H = Hn
    res = _classify(gray, unscale @ H, cfg, "border")
    if res is None:
        return None
    # Validate: the cells read as black should coincide with black dots.
    n_black = int(res.bits.sum())
    if n_black == 0:
        return None
    g = _to_grid(H, pts) if len(pts) else np.zeros((0, 2))
    r = np.round(g).astype(int)
    ok = (np.linalg.norm(g - r, axis=1) < 0.3) & (r[:, 0] >= 0) & (r[:, 0] < cfg.cols) \
        & (r[:, 1] >= 0) & (r[:, 1] < cfg.rows)
    hit = {(c, rr) for c, rr in r[ok] if res.bits[rr, c] == 1}
    if len(hit) < 0.8 * n_black:
        return None
    # ...and the dots inside the frame must sit on the lattice, with none
    # outside the cols x rows area (that would be a bigger grid).
    if len(pts):
        frame = quad.reshape(-1, 1, 2).astype(np.float32)
        within = np.array([cv2.pointPolygonTest(frame, (float(x), float(y)), True) > 2
                           for x, y in pts])
        if within.any():
            if ok[within].mean() < 0.9:
                return None
            gw = g[within]
            outside = ((gw[:, 0] < -0.5) | (gw[:, 0] > cfg.cols - 0.5)
                       | (gw[:, 1] < -0.5) | (gw[:, 1] > cfg.rows - 0.5))
            if outside.sum() > 1:
                return None
    return res


# --------------------------------------------------------------------------
# Sampling and classification
# --------------------------------------------------------------------------

def rectify(gray: np.ndarray, H: np.ndarray, cols: int, rows: int, cell: int = 24) -> np.ndarray:
    """Warp the grid area to a flat image with ``cell`` px per cell."""
    a = np.array([[1 / cell, 0, -0.5], [0, 1 / cell, -0.5], [0, 0, 1]], np.float64)
    return cv2.warpPerspective(gray, H @ a, (cols * cell, rows * cell),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)


def _otsu(v: np.ndarray) -> tuple[float, float]:
    """Best two-class split of 1-D values. Returns (threshold, class gap)."""
    s = np.sort(v.ravel())
    n = len(s)
    c = np.cumsum(s)
    i = np.arange(1, n)
    m_lo = c[:-1] / i
    m_hi = (c[-1] - c[:-1]) / (n - i)
    score = i * (n - i) * (m_hi - m_lo) ** 2
    k = int(np.argmax(score))
    return float((s[k] + s[k + 1]) / 2), float(m_hi[k] - m_lo[k])


def _classify(gray, H_full, cfg, method) -> GridResult | None:
    cell = 24
    flat = rectify(gray, H_full, cfg.cols, cfg.rows, cell).astype(np.float32)
    # Flatten uneven lighting: divide by the local paper brightness.
    k = _odd(3 * cell)
    paper = cv2.dilate(flat, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    paper = cv2.blur(paper, (k, k))
    norm = flat / np.maximum(paper, 1.0)

    r = max(1, int(round(cfg.sample_radius * cell)))
    centres = np.arange(cell // 2, cell * max(cfg.cols, cfg.rows), cell)
    integ = cv2.integral(norm)
    ys = centres[:cfg.rows][:, None]
    xs = centres[:cfg.cols][None, :]
    total = (integ[ys + r + 1, xs + r + 1] - integ[ys - r, xs + r + 1]
             - integ[ys + r + 1, xs - r] + integ[ys - r, xs - r])
    values = total / float((2 * r + 1) ** 2)

    thr, gap = _otsu(values)
    if gap >= cfg.min_contrast:
        bits = (values < thr).astype(np.uint8)
        thr = _local_threshold(values, bits)
        if thr is None:
            return None
        bits = (values < thr).astype(np.uint8)
        white, black = _local_level(values, bits, 0), _local_level(values, bits, 1)
        if white is None or black is None:
            return None
        contrast = white - black
        # The local black and white levels must stay well apart everywhere.
        if np.min(contrast) < cfg.min_contrast:
            return None
    else:
        contrast = 1.0
        # Every cell looks the same: all white or all black.
        med = float(np.median(values))
        if med > 0.75:
            thr, bits = 0.5, np.zeros_like(values, np.uint8)
        elif med < 0.45:
            thr, bits = 1.0, np.ones_like(values, np.uint8)
        else:
            return None
    thr = np.broadcast_to(np.asarray(thr, np.float64), values.shape)
    result = GridResult(bits=bits, homography=H_full, values=values,
                        threshold=thr, method=method, contrast=contrast)
    return result if result.margin >= cfg.min_margin else None


def _local_level(values: np.ndarray, bits: np.ndarray, cls: int, sigma: float = 3.0):
    """Brightness of class ``cls`` around each cell: a Gaussian-weighted
    (``sigma`` cells) mean of the cells currently in that class."""
    rows, cols = values.shape
    yy, xx = np.mgrid[0:rows, 0:cols]
    p = np.stack([yy.ravel(), xx.ravel()], 1).astype(np.float64)
    w = np.exp(-((p[:, None] - p[None]) ** 2).sum(-1) / (2 * sigma ** 2))
    member = (bits.ravel() == cls)
    if not member.any():
        return None
    wsum = w[:, member].sum(1)
    level = (w[:, member] @ values.ravel()[member]) / np.maximum(wsum, 1e-9)
    return level.reshape(rows, cols)


def _local_threshold(values: np.ndarray, bits: np.ndarray, iters: int = 2):
    """Per-cell threshold halfway between the local black and white levels.

    Follows lighting gradients across the grid (e.g. a board lit from one
    side) that a single global threshold cannot.  An ambiguous sample still
    lands near the local midpoint, so the margin check keeps rejecting it.
    """
    thr = None
    for _ in range(iters):
        white = _local_level(values, bits, 0)
        black = _local_level(values, bits, 1)
        if white is None or black is None:
            return None
        thr = (white + black) / 2
        bits = (values < thr).astype(np.uint8)
    return thr


# --------------------------------------------------------------------------
# Debug drawing
# --------------------------------------------------------------------------

def draw_result(image: np.ndarray, result: GridResult) -> np.ndarray:
    """Overlay the detected lattice: green = 0 (white), red = 1 (black)."""
    out = image.copy() if image.ndim == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    rows, cols = result.bits.shape
    grid = np.array([[c, r] for r in range(rows) for c in range(cols)], np.float64)
    px = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), result.homography).reshape(-1, 2)
    corners = cv2.perspectiveTransform(
        np.array([[[-0.5, -0.5]], [[cols - 0.5, -0.5]], [[cols - 0.5, rows - 0.5]],
                  [[-0.5, rows - 0.5]]], np.float64), result.homography)
    cv2.polylines(out, [corners.astype(np.int32)], True, (255, 160, 0), 2)
    rad = max(2, int(np.linalg.norm(px[1] - px[0]) * 0.25))
    for (x, y), b in zip(px, result.bits.ravel()):
        cv2.circle(out, (int(round(x)), int(round(y))), rad,
                   (0, 0, 255) if b else (0, 200, 0), 2)
    cv2.circle(out, tuple(int(v) for v in px[0]), rad * 2, (255, 0, 255), 2)  # row 0, col 0
    return out
