"""Measure a gasket from one backlit image, then judge it against the drawing."""
from dataclasses import dataclass, field

import cv2
import numpy as np

from .part import HOLES, Spec
from .scene import MM_PER_PIXEL


@dataclass
class Measurement:
    width: float = np.nan
    height: float = np.nan
    holes: np.ndarray = field(default_factory=lambda: np.full(4, np.nan))      # diameters
    offsets: np.ndarray = field(default_factory=lambda: np.full(4, np.nan))    # distance of each hole from nominal
    edge: float = np.nan                                                       # deepest local fault on any edge
    problem: str = ""                                                          # set if the part cannot be measured


def edges(img, contour, subpixel=True, reach=5.0, samples=41):
    """Edge points in mm. Sub-pixel: where brightness along the normal is halfway between dark and bright."""
    c = contour.reshape(-1, 2).astype(float)
    if not subpixel:
        return c * MM_PER_PIXEL
    step = 4
    tangent = np.roll(c, -step, 0) - np.roll(c, step, 0)
    length = np.linalg.norm(tangent, axis=1)
    c, tangent = c[length > 0], tangent[length > 0] / length[length > 0, None]
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    t = np.linspace(-reach, reach, samples)
    at = (c[:, None] + t[None, :, None] * normal[:, None]).astype(np.float32)
    g = cv2.remap(img, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    flip = g[:, :4].mean(1) > g[:, -4:].mean(1)
    g[flip] = g[flip, ::-1]
    lo, hi = g[:, :4].mean(1), g[:, -4:].mean(1)
    half = (lo + hi) / 2
    k = np.argmax(g > half[:, None], axis=1)
    i = np.flatnonzero((hi - lo > 60) & (k > 0))
    s = t[k[i] - 1] + (half[i] - g[i, k[i] - 1]) / (g[i, k[i]] - g[i, k[i] - 1]) * (t[1] - t[0])
    return (c[i] + np.where(flip[i], -s, s)[:, None] * normal[i]) * MM_PER_PIXEL


def fit_line(p, along, rounds=4):
    """Robust fit of across = m * along + c. Returns m, c."""
    a, b = p[:, along], p[:, 1 - along]
    keep = np.ones(len(p), bool)
    for _ in range(rounds):
        m, c = np.polyfit(a[keep], b[keep], 1)
        r = np.abs(b - (m * a + c))
        keep = r <= max(3 * np.median(r), 0.01)
    return m, c


def fit_circle(p, rounds=4):
    """Robust least-squares circle. Returns centre and diameter."""
    keep = np.ones(len(p), bool)
    for _ in range(rounds):
        A = np.column_stack([2 * p[keep], np.ones(keep.sum())])
        x, y, k = np.linalg.lstsq(A, (p[keep] ** 2).sum(1), rcond=None)[0]
        radius = np.sqrt(k + x * x + y * y)
        r = np.abs(np.hypot(p[:, 0] - x, p[:, 1] - y) - radius)
        keep = r <= max(3 * np.median(r), 0.01)
    return np.array([x, y]), 2 * radius


def _local_fault(gap, window=5):
    """Deepest deviation that is not a single noisy point: the median of `window` neighbours."""
    g = np.concatenate([gap, gap[:window - 1]])
    return float(np.abs(np.median(np.lib.stride_tricks.sliding_window_view(g, window), axis=1)).max())


def measure(img, spec=Spec(), subpixel=True, level=None):
    """level=None finds the threshold from the image; a number fixes it, as a simple tool would."""
    if level is None:
        level = (float(np.percentile(img, 2)) + float(np.percentile(img, 98))) / 2
    mask = (img < level).astype(np.uint8)
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    big = [i for i in range(len(contours)) if cv2.contourArea(contours[i]) * MM_PER_PIXEL ** 2 > 0.2]
    outside = [i for i in big if tree[0][i][3] < 0]
    if len(outside) != 1:
        return Measurement(problem=f"{len(outside)} parts in view")
    x, y, w, h = cv2.boundingRect(contours[outside[0]])
    if x <= 1 or y <= 1 or x + w >= img.shape[1] - 1 or y + h >= img.shape[0] - 1:
        return Measurement(problem="part touches the edge of the image")
    outer = edges(img, contours[outside[0]], subpixel)
    inner = [edges(img, contours[i], subpixel) for i in big if tree[0][i][3] == outside[0]]

    # Part frame: start from the bounding box, then refine with lines fitted to the four straight sides.
    (cx, cy), (bw, bh), angle = cv2.minAreaRect(outer.astype(np.float32))
    centre, turn = np.array([cx, cy]), np.radians(angle if bw > bh else angle + 90)
    turn = (turn + np.pi / 2) % np.pi - np.pi / 2              # the outline looks the same turned by 180 degrees
    hw, hh, r = spec.width / 2, spec.height / 2, spec.corner + 1.0
    for _ in range(3):
        R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
        q = (outer - centre) @ R
        near = [(np.abs(q[:, 0]) < hw - r) & (np.abs(q[:, 1] - s * hh) < 2.0) for s in (1, -1)]
        near += [(np.abs(q[:, 1]) < hh - r) & (np.abs(q[:, 0] - s * hw) < 2.0) for s in (1, -1)]
        if min(n.sum() for n in near) < 50:
            return Measurement(problem="outline does not look like this gasket")
        (mt, top), (mb, bottom) = fit_line(q[near[0]], 0), fit_line(q[near[1]], 0)
        (_, right), (_, left) = fit_line(q[near[2]], 1), fit_line(q[near[3]], 1)
        centre = centre + R @ np.array([(right + left) / 2, (top + bottom) / 2])
        turn += (mt + mb) / 2
    out = Measurement(width=right - left, height=top - bottom)

    # Local faults: distance of the outline from a rounded rectangle of the *measured* size.
    R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    q = np.abs((outer - centre) @ R) - np.array([out.width / 2 - spec.corner, out.height / 2 - spec.corner])
    gap = np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - spec.corner
    faults = [_local_fault(gap)]

    for p in inner:
        p = (p - centre) @ R
        c = (p.max(0) + p.min(0)) / 2
        if np.linalg.norm(c) < 5:                              # the window in the middle
            continue
        c, d = fit_circle(p)
        i = int(np.linalg.norm(HOLES - c, axis=1).argmin())
        out.holes[i], out.offsets[i] = d, np.linalg.norm(HOLES[i] - c)
        faults.append(_local_fault(np.linalg.norm(p - c, axis=1) - d / 2))
    out.edge = max(faults)
    return out


def judge(m, spec=Spec(), guard=0.0):
    """List of reasons to reject; empty means pass. guard (mm) tightens every limit by that much."""
    if m.problem:
        return [m.problem]
    why = []
    for name, value, nominal in (("width", m.width, spec.width), ("height", m.height, spec.height)):
        if not abs(value - nominal) <= spec.size_tol - guard:      # written so that NaN rejects
            why.append(f"{name} {value:.3f} mm")
    for i in range(4):
        if np.isnan(m.holes[i]):
            why.append(f"hole {i + 1} missing")
            continue
        if not abs(m.holes[i] - spec.hole) <= spec.hole_tol - guard:
            why.append(f"hole {i + 1} diameter {m.holes[i]:.3f} mm")
        if not m.offsets[i] <= spec.position_tol - guard:
            why.append(f"hole {i + 1} off by {m.offsets[i]:.3f} mm")
    if not m.edge <= spec.edge_limit - guard:
        why.append(f"edge fault {m.edge:.2f} mm")
    return why
