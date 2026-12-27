"""Automatic board detection: finds the dartboard in a frame and returns the
homography (camera px -> flat board canvas) that the manual calibration would
have produced.

Method (no learned models, only OpenCV/numpy):
  1. Bull: the 20 spokes are straight lines that all pass through the bull
     (perspective preserves that), so the point where most line segments
     intersect is the bull. Or pass ``bull=(x, y)`` if the user clicked it.
  2. Pose search around that centre: board size, tilt and rotation. For each
     rotation the 20 single-segment wedges should alternate black/cream; peaks
     repeat every 36 degrees. Double-ring colours (red on the even sectors,
     including 20) reject the opposite 18-degree phase. Sector 20 is then the
     peak whose 20 lies closest to image-up, so a board may hang a little off
     vertical. Wedge brightness and ring colour both repeat every 36 degrees,
     so a board whose 20 is far from the top of the image needs either a
     ``twenty`` click on the physical D20 outer wire or the full manual
     calibration.
  3. Refinement: the ideal wire layout (20 spokes + 6 rings) is fitted to the
     image's edges by chamfer matching, moving the four outer-wire anchor
     points (a full 8-parameter homography) with a coarse-to-fine pattern search.

The result is a proposal: the caller shows it over the live view and the user
accepts or falls back to clicking. ``confidence`` is the fraction of wire
points that land on an image edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from . import board

WORK_WIDTH = 640  # detection runs on a downscaled copy
R_OUT_MM = 225.0  # outer edge of the black number ring (approx.)
MAX_UP_DEVIATION_DEG = 22.0  # how far the 20 may sit from image-up
ORIENT_STEP_DEG = 3
# Double-ring colour must beat the next candidate by this margin before it
# overrides the alternation / image-up choice.
COLOR_ORIENT_MARGIN = 0.15
SCALE_TRIALS = (0.92, 0.96, 1.0, 1.04, 1.08)
SEARCH_STEPS = (10.0, 5.0, 2.5, 1.2, 0.6, 0.3)  # percent of the board radius

_CANVAS_ANCHORS = np.array(
    [board.polar_to_canvas(board.DOUBLE_OUTER_PX, a) for a in (0, 90, 180, 270)], np.float32
)


@dataclass
class AutoResult:
    H: np.ndarray  # camera px (original frame) -> canvas
    confidence: float  # 0..1, fraction of wire points sitting on an edge
    mean_edge_px: float  # mean distance (original px) from wire points to the nearest edge


# ---------- template ----------
def _template_points() -> tuple[np.ndarray, np.ndarray]:
    """Wire sample points in canvas coords plus the unit direction of the wire at each."""
    pts, dirs = [], []
    for i in range(20):
        a = board.sector_wire_angle(i)
        rad = math.radians(a)
        d = (math.sin(rad), -math.cos(rad))  # radial direction (canvas, y down)
        for r in np.arange(board.OUTER_BULL_PX + 6, board.DOUBLE_OUTER_PX - 2, 7.0):
            pts.append(board.polar_to_canvas(float(r), a))
            dirs.append(d)
    for r in board.RING_RADII_PX[1:]:  # inner bull ring is too small to be reliable
        for a in range(0, 360, 2):
            rad = math.radians(a)
            pts.append(board.polar_to_canvas(float(r), float(a)))
            dirs.append((math.cos(rad), math.sin(rad)))  # tangent
    return np.array(pts, np.float32).reshape(-1, 1, 2), np.array(dirs, np.float32)


_TEMPLATE, _TDIRS = _template_points()
# outer wires count more: a tiny board squeezed onto the dense centre must not look good
_TW = (
    np.hypot(_TEMPLATE[:, 0, 0] - board.CENTER[0], _TEMPLATE[:, 0, 1] - board.CENTER[1])
    / board.DOUBLE_OUTER_PX
).astype(np.float32)
_TW /= _TW.sum()
N_BINS = 8


# ---------- helpers ----------
def _work_image(frame: np.ndarray) -> tuple[np.ndarray, float]:
    f = min(1.0, WORK_WIDTH / frame.shape[1])
    img = cv2.resize(frame, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1.0 else frame
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.GaussianBlur(gray, (5, 5), 0), f


def bull_candidates(gray: np.ndarray, top: int = 3) -> list[tuple[float, float]]:
    """Points where many straight edge segments meet (the spokes meet at the bull)."""
    med = float(np.median(gray))
    edges = cv2.Canny(gray, max(10, 0.5 * med), max(30, 1.3 * med))
    segs = cv2.HoughLinesP(
        edges, 1, np.pi / 180, 25, minLineLength=max(25, gray.shape[1] // 18), maxLineGap=6
    )
    if segs is None:
        return []
    segs = segs.reshape(-1, 4).astype(np.float64)
    length = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    order = np.argsort(-length)[:300]
    segs, length = segs[order], length[order]
    p, d = segs[:, :2], segs[:, 2:] - segs[:, :2]
    d /= np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    n = len(segs)
    i, j = np.triu_indices(n, 1)
    cross = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0]
    ok = np.abs(cross) > math.sin(math.radians(10))
    i, j, cross = i[ok], j[ok], cross[ok]
    if len(i) == 0:
        return []
    t = ((p[j, 0] - p[i, 0]) * d[j, 1] - (p[j, 1] - p[i, 1]) * d[j, 0]) / cross
    pt = p[i] + d[i] * t[:, None]
    h, w = gray.shape
    inb = (pt[:, 0] >= 0) & (pt[:, 0] < w) & (pt[:, 1] >= 0) & (pt[:, 1] < h)
    pt, wgt = pt[inb], np.minimum(length[i], length[j])[inb]
    cell = 6
    hist = np.zeros((h // cell + 2, w // cell + 2), np.float32)
    np.add.at(hist, ((pt[:, 1] // cell).astype(int), (pt[:, 0] // cell).astype(int)), wgt)
    hist = cv2.GaussianBlur(hist, (0, 0), 1.2)
    out = []
    for _ in range(top):
        y, x = np.unravel_index(int(hist.argmax()), hist.shape)
        if hist[y, x] <= 0:
            break
        out.append(((x + 0.5) * cell, (y + 0.5) * cell))
        hist[max(0, y - 6) : y + 7, max(0, x - 6) : x + 7] = 0
    return out


def _init_H(center, semi: float, ratio: float, ang: float, phi_deg: float) -> np.ndarray:
    """Canvas -> image affine map: double-wire circle -> ellipse (semi-major ``semi``)."""
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    cp, sp = math.cos(math.radians(phi_deg)), math.sin(math.radians(phi_deg))
    rot_e = np.array([[ca, -sa], [sa, ca]])
    rot_p = np.array([[cp, -sp], [sp, cp]])
    m = rot_e @ np.diag([semi, semi * ratio]) @ rot_p / board.DOUBLE_OUTER_PX
    H = np.eye(3)
    H[:2, :2] = m
    H[:2, 2] = np.array(center) - m @ np.array(board.CENTER)
    return H


def _up_deviation_deg(H_ci: np.ndarray) -> float:
    p = cv2.perspectiveTransform(
        np.array([[board.CENTER, (board.CENTER[0], board.CENTER[1] - 100)]], np.float32), H_ci
    )[0]
    v = p[1] - p[0]
    return math.degrees(math.atan2(v[0], -v[1]))  # 0 = straight up in the image


def _wedge_points() -> np.ndarray:
    pts = [
        board.polar_to_canvas(r * board.PX_PER_MM, i * 18.0 + d)
        for i in range(20)
        for r in (122, 134, 148)
        for d in (-3.0, 0.0, 3.0)
    ]
    return np.array(pts, np.float32).reshape(-1, 1, 2)


_WEDGES = _wedge_points()
_ALT = np.array([1.0 if i % 2 else -1.0 for i in range(20)])


def _double_points() -> np.ndarray:
    mid = 0.5 * (board.DOUBLE_INNER_PX + board.DOUBLE_OUTER_PX)
    pts = [board.polar_to_canvas(mid, i * 18.0) for i in range(20)]
    return np.array(pts, np.float32).reshape(-1, 1, 2)


_DOUBLES = _double_points()


def _double_color_score(bgr: np.ndarray, H_ci: np.ndarray) -> float:
    """How well double-ring colours match red on even sectors and green on odd ones.

    Returns a value near 0 when the rings are not distinctly red/green, so a
    grey or uniformly red synthetic board does not override the orientation.
    """
    q = cv2.perspectiveTransform(_DOUBLES, H_ci).reshape(-1, 2)
    xs = np.clip(q[:, 0].round().astype(int), 0, bgr.shape[1] - 1)
    ys = np.clip(q[:, 1].round().astype(int), 0, bgr.shape[0] - 1)
    pix = bgr[ys, xs].astype(np.float64)
    red = pix[:, 2] - 0.5 * (pix[:, 1] + pix[:, 0])
    green = pix[:, 1] - 0.5 * (pix[:, 2] + pix[:, 0])
    # Even sectors, including 20, have red doubles on a standard board.
    expect = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(20)])
    chroma = red - green
    denom = float(np.abs(chroma).mean()) + 1e-6
    if denom < 8.0:
        return 0.0
    return float((chroma * expect).sum() / (denom * 20.0))


def _alternation_score(gray: np.ndarray, H_ci: np.ndarray) -> float:
    """Correlation of the 20 wedge brightnesses with the black/cream alternation."""
    q = cv2.perspectiveTransform(_WEDGES, H_ci).reshape(-1, 2)
    xs = np.clip(q[:, 0].round().astype(int), 0, gray.shape[1] - 1)
    ys = np.clip(q[:, 1].round().astype(int), 0, gray.shape[0] - 1)
    g = gray[ys, xs].astype(np.float64).reshape(20, 9).mean(axis=1)
    return float(((g - g.mean()) * _ALT).sum() / (g.std() * 20 + 1e-6))


class _Chamfer:
    """Oriented chamfer matching: a wire only matches edges running the same way."""

    def __init__(self, gray: np.ndarray) -> None:
        med = float(np.median(gray))
        edges = cv2.Canny(gray, max(10, 0.5 * med), max(30, 1.3 * med))
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        theta = (np.degrees(np.arctan2(gy, gx)) + 90.0) % 180.0  # edge direction, 0..180
        b = np.floor(theta / (180.0 / N_BINS)).astype(int) % N_BINS
        on = edges > 0
        self.dt = np.empty((N_BINS,) + gray.shape, np.float32)
        for k in range(N_BINS):
            near = on & ((b == k) | (b == (k + 1) % N_BINS) | (b == (k - 1) % N_BINS))
            self.dt[k] = cv2.distanceTransform(
                np.where(near, 0, 255).astype(np.uint8), cv2.DIST_L2, 3
            )
        self.h, self.w = gray.shape

    def _dists(self, H_ci: np.ndarray, trunc: float) -> np.ndarray:
        q = cv2.perspectiveTransform(_TEMPLATE, H_ci).reshape(-1, 2)
        q2 = cv2.perspectiveTransform(_TEMPLATE + _TDIRS.reshape(-1, 1, 2) * 3.0, H_ci).reshape(
            -1, 2
        )
        ang = np.degrees(np.arctan2(q2[:, 1] - q[:, 1], q2[:, 0] - q[:, 0])) % 180.0
        bins = np.floor(ang / (180.0 / N_BINS)).astype(int) % N_BINS
        x, y = q[:, 0].round().astype(int), q[:, 1].round().astype(int)
        inside = (x >= 0) & (x < self.w) & (y >= 0) & (y < self.h)
        d = np.full(len(q), trunc, np.float32)
        d[inside] = np.minimum(self.dt[bins[inside], y[inside], x[inside]], trunc)
        return d

    def cost(self, H_ci: np.ndarray, trunc: float) -> float:
        return float((self._dists(H_ci, trunc) * _TW).sum())

    def inliers(self, H_ci: np.ndarray, tol: float) -> tuple[float, float]:
        d = self._dists(H_ci, 30.0)
        return float(((d <= tol) * _TW).sum()), float((d * _TW).sum())


def _anchors_to_H(img4: np.ndarray) -> Optional[np.ndarray]:
    try:
        return cv2.getPerspectiveTransform(_CANVAS_ANCHORS, img4.astype(np.float32))
    except cv2.error:
        return None


def _quad_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


MAX_DRIFT = 0.22  # anchors may move this fraction of their own radius away from the start
MIN_AREA_FRAC = 0.6  # ...and the anchor quad must keep this much of its starting area

# Post-fit sanity budgets (full-resolution image px unless noted).
SANITY_MAX_BULL_FRAC = 0.22  # bull reprojection vs detected bull, as a fraction of anchor radius
SANITY_MAX_ANCHOR_EDGE_PX = 26.0  # mean chamfer distance at the four outer-double wires
SANITY_MIN_QUAD_AREA_FRAC = 0.42  # outer-wire quad vs mean anchor radius (inscribed-square model)


def _refine(
    ch: _Chamfer, H_ci: np.ndarray, steps=None, drift: float = MAX_DRIFT
) -> tuple[Optional[np.ndarray], float]:
    """Pattern search over the four outer-wire anchor positions (bounded, so it cannot collapse)."""
    p0 = (
        cv2.perspectiveTransform(_CANVAS_ANCHORS.reshape(-1, 1, 2), H_ci)
        .reshape(4, 2)
        .astype(np.float64)
    )
    area0 = _quad_area(p0)
    radius = math.sqrt(area0 / 2.0)  # a circle's inscribed square has area 2 r^2
    p = p0.copy()

    def eval_(pp, trunc):
        if np.abs(pp - p0).max() > drift * radius or _quad_area(pp) < MIN_AREA_FRAC * area0:
            return 1e9, None
        H = _anchors_to_H(pp)
        if H is None or abs(np.linalg.det(H)) < 1e-12:
            return 1e9, None
        return ch.cost(H, trunc), H

    best_cost, best_H = eval_(p, 14.0)
    for step in steps or SEARCH_STEPS:
        step = step * radius / 100.0 if radius > 0 else step
        trunc = max(3.0, min(14.0, step * 2.0))
        best_cost, best_H = eval_(p, trunc)
        improved, guard = True, 0
        while improved and guard < 40:
            improved = False
            guard += 1
            for i in range(4):
                for j in range(2):
                    for sgn in (-1.0, 1.0):
                        q = p.copy()
                        q[i, j] += sgn * step
                        c, H = eval_(q, trunc)
                        if c < best_cost - 1e-6:
                            p, best_cost, best_H, improved = q, c, H, True
    final_cost, final_H = eval_(p, 3.0)
    return final_H, final_cost


def _outer_quad_ok(anchors: np.ndarray) -> bool:
    """The four outer-double points should form a simple convex quadrilateral."""
    if anchors.shape != (4, 2):
        return False
    contour = anchors.astype(np.float32).reshape(-1, 1, 2)
    if not cv2.isContourConvex(contour):
        return False
    cross = []
    for i in range(4):
        a, b, c = anchors[i], anchors[(i + 1) % 4], anchors[(i + 2) % 4]
        cross.append((b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]))
    return all(c > 0 for c in cross) or all(c < 0 for c in cross)


def _chamfer_mean_at_canvas(
    ch: _Chamfer, H_ci: np.ndarray, canvas_pts: np.ndarray, trunc: float
) -> float:
    """Mean oriented edge distance for calibration points projected with ``H_ci``."""
    pts = canvas_pts.reshape(-1, 1, 2).astype(np.float32)
    q = cv2.perspectiveTransform(pts, H_ci).reshape(-1, 2)
    dists = []
    for i, (x, y) in enumerate(q):
        xi, yi = int(round(x)), int(round(y))
        if xi < 0 or yi < 0 or xi >= ch.w or yi >= ch.h:
            dists.append(trunc)
            continue
        # At anchor points a single orientation bin can miss the edge; take the best bin.
        d = float(min(min(ch.dt[k, yi, xi], trunc) for k in range(N_BINS)))
        dists.append(d)
    return float(np.mean(dists)) if dists else trunc


def sanity_check(
    frame: np.ndarray,
    H_cam: np.ndarray,
    *,
    bull_img: Optional[tuple[float, float]] = None,
    mean_edge_px: float = 0.0,
) -> Optional[str]:
    """Return a short reason if ``H_cam`` fails post-fit checks, else None."""
    try:
        H_ci = np.linalg.inv(H_cam)
    except np.linalg.LinAlgError:
        return "homography is singular"

    anchors = cv2.perspectiveTransform(_CANVAS_ANCHORS.reshape(-1, 1, 2), H_ci).reshape(4, 2)
    if not _outer_quad_ok(anchors):
        return "outer-double quad is not convex or ordered"
    bull_cam = cv2.perspectiveTransform(np.array([[board.CENTER]], np.float32), H_ci).reshape(2)
    rad = float(np.linalg.norm(anchors - bull_cam, axis=1).mean())
    if rad < 8.0:
        return "outer-double quad collapsed"
    area = _quad_area(anchors)
    if area < SANITY_MIN_QUAD_AREA_FRAC * 2.0 * rad * rad:
        return "outer-double quad area too small"

    if bull_img is not None:
        drift = math.hypot(bull_cam[0] - bull_img[0], bull_cam[1] - bull_img[1])
        if drift > SANITY_MAX_BULL_FRAC * rad:
            return f"bull reprojection drift {drift:.1f}px exceeds budget"

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    ch = _Chamfer(gray)
    anchor_mean = _chamfer_mean_at_canvas(ch, H_ci, _CANVAS_ANCHORS, 30.0)
    budget = min(SANITY_MAX_ANCHOR_EDGE_PX, max(12.0, mean_edge_px * 3.5))
    if anchor_mean > budget:
        return f"wire anchors mean edge distance {anchor_mean:.1f}px exceeds {budget:.1f}px"
    return None


# ---------- public API ----------
SEMI_FRACS = tuple(np.geomspace(0.10, 0.55, 11))  # double-wire semi-major axis / image width
RATIOS = (0.45, 0.6, 0.75, 0.9)  # minor / major axis
ANGLES = tuple(range(0, 180, 20))  # ellipse orientation
N_REFINE = 5
POLISH_STEPS = (1.5, 0.8, 0.4, 0.2)  # percent of the board radius, at full resolution
POLISH_DRIFT = 0.06
# Half a sector is 9 degrees; allow a little click slop past the wire.
TWENTY_HINT_MAX_DEV_DEG = 12.0


def _twenty_hint_ok(
    H_cam: np.ndarray, twenty_img: tuple[float, float], max_dev_deg: float = TWENTY_HINT_MAX_DEV_DEG
) -> bool:
    """True when ``twenty_img`` maps into the 20 sector under ``H_cam``."""
    p = cv2.perspectiveTransform(np.array([[twenty_img]], np.float32), H_cam)[0, 0]
    dx = float(p[0]) - board.CENTER[0]
    dy = float(p[1]) - board.CENTER[1]
    if math.hypot(dx, dy) < board.OUTER_BULL_PX:
        return False
    ang = math.degrees(math.atan2(dx, -dy)) % 360.0
    return min(ang, 360.0 - ang) <= max_dev_deg


def _choose_phi(
    gray: np.ndarray,
    color: Optional[np.ndarray],
    center,
    semi: float,
    ratio: float,
    ang: float,
    twenty: Optional[tuple[float, float]] = None,
) -> float:
    """Pick the board rotation.

    Alternation peaks every 36 degrees. Colour separates the two 18-degree
    phases when the rings are distinctly red and green. Among the remaining
    peaks, sector 20 is the one nearest image-up, matching manual calibration.
    ``twenty`` (working-image px on the physical D20 outer wire) overrides
    the image-up rule so a rotated board can still be labelled correctly.
    """
    scored = []
    for p in range(0, 360, ORIENT_STEP_DEG):
        H = _init_H(center, semi, ratio, ang, float(p))
        scored.append((float(p), _alternation_score(gray, H), H))
    best_alt = max(s[1] for s in scored)
    peaks = [s for s in scored if s[1] >= best_alt - 0.05] or scored
    if twenty is not None:
        target = np.asarray(twenty, np.float32).reshape(1, 1, 2)
        d20 = np.asarray([[board.polar_to_canvas(board.DOUBLE_OUTER_PX, 0.0)]], np.float32)
        return min(
            peaks,
            key=lambda s: float(np.linalg.norm(cv2.perspectiveTransform(d20, s[2]) - target)),
        )[0]
    near = [s for s in peaks if abs(_up_deviation_deg(s[2])) <= MAX_UP_DEVIATION_DEG]
    pool = near or peaks
    if color is not None:
        by_color = sorted(
            ((_double_color_score(color, H), phi, alt) for phi, alt, H in pool),
            reverse=True,
        )
        if by_color[0][0] >= COLOR_ORIENT_MARGIN and (
            len(by_color) == 1 or by_color[0][0] >= by_color[1][0] + COLOR_ORIENT_MARGIN
        ):
            return by_color[0][1]
    if near:
        return max(near, key=lambda s: s[1])[0]
    return min(peaks, key=lambda s: abs(_up_deviation_deg(s[2])))[0]


def _fit_around(
    ch: _Chamfer,
    gray: np.ndarray,
    center,
    color: Optional[np.ndarray] = None,
    twenty: Optional[tuple[float, float]] = None,
) -> Optional[tuple[float, np.ndarray]]:
    w = gray.shape[1]
    hyps = []
    for ang in ANGLES:
        for ratio in RATIOS:
            for fr in SEMI_FRACS:
                semi = fr * w
                phi = _choose_phi(gray, color, center, semi, ratio, ang, twenty)
                H0 = _init_H(center, semi, ratio, ang, phi)
                hyps.append((ch.cost(H0, 8.0), H0))
    hyps.sort(key=lambda t: t[0])
    best = None
    for _, H0 in hyps[:N_REFINE]:
        H, cost = _refine(ch, H0)
        if H is None:
            continue
        score = ch.inliers(H, 1.6)[0]
        if best is None or score > best[0]:
            best = (score, H)
    return best


def detect_board(
    frame: np.ndarray,
    bull: Optional[tuple[float, float]] = None,
    twenty: Optional[tuple[float, float]] = None,
) -> Optional[AutoResult]:
    """Find the board in a BGR frame.

    ``bull`` (x, y in frame px) skips the bull search. ``twenty`` is an optional
    image point on the physical D20 outer wire and disambiguates sector labels
    when the board is rotated away from image-up.

    Returns None if nothing board-like is found or post-fit sanity checks fail.
    """
    gray, f = _work_image(frame)
    color = None
    if frame.ndim == 3:
        color = (
            cv2.resize(frame, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA)
            if f < 1.0
            else frame
        )
    ch = _Chamfer(gray)
    if bull is not None:
        centers = [(bull[0] * f, bull[1] * f)]
        center_meta = [bull]
    else:
        centers = bull_candidates(gray)
        center_meta = [(c[0] / f, c[1] / f) if f < 1.0 else c for c in centers]

    hint = (twenty[0] * f, twenty[1] * f) if twenty is not None else None
    hyps: list[tuple[float, np.ndarray, tuple[float, float]]] = []
    for c, c_orig in zip(centers, center_meta):
        r = _fit_around(ch, gray, c, color, hint)
        if r is not None:
            hyps.append((r[0], r[1], c_orig))
    hyps.sort(key=lambda t: t[0], reverse=True)
    for score, H_ci, c_orig in hyps:
        conf, mean_d = ch.inliers(H_ci, 1.6)
        S = np.diag([f, f, 1.0])  # original px -> working px
        H_full = np.linalg.inv(S) @ H_ci  # canvas -> original px
        if f < 1.0:  # polish at full resolution for the last pixels
            g_full = cv2.GaussianBlur(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame, (5, 5), 0
            )
            H2, _ = _refine(_Chamfer(g_full), H_full, steps=POLISH_STEPS, drift=POLISH_DRIFT)
            if H2 is not None:
                H_full = H2
        H_cam = np.linalg.inv(H_full)  # original px -> canvas
        mean_px = mean_d / f
        reason = sanity_check(frame, H_cam, bull_img=c_orig, mean_edge_px=mean_px)
        if reason is None and twenty is not None and not _twenty_hint_ok(H_cam, twenty):
            reason = "D20 hint does not land in sector 20"
        if reason is None:
            return AutoResult(H=H_cam, confidence=conf, mean_edge_px=mean_px)
    return None
