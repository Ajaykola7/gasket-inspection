"""The gasket: its drawing, its tolerances, and the true geometry of one made part."""
from dataclasses import dataclass, field

import numpy as np

HOLES = np.array([[24.0, 14.0], [-24.0, 14.0], [-24.0, -14.0], [24.0, -14.0]])


@dataclass(frozen=True)
class Spec:
    """Nominal sizes and limits in mm."""
    width: float = 60.0
    height: float = 40.0
    corner: float = 5.0
    window: tuple = (34.0, 16.0)
    hole: float = 5.0
    size_tol: float = 0.15             # width and height, +/-
    hole_tol: float = 0.10             # hole diameter, +/-
    position_tol: float = 0.15         # hole centre, radius of the allowed circle
    edge_limit: float = 0.30           # deepest allowed nick, flash or leftover material


@dataclass
class Part:
    """What was really made. The inspection never sees this; it is used to draw and to mark the answer."""
    width: float
    height: float
    holes: np.ndarray                  # diameters; 0 = not punched
    centres: np.ndarray
    blemish: tuple = None              # (kind, centre x, centre y, outward angle, depth)
    made_as: str = "good"

    def is_good(self, spec):
        return bool(abs(self.width - spec.width) <= spec.size_tol and abs(self.height - spec.height) <= spec.size_tol
                    and (np.abs(self.holes - spec.hole) <= spec.hole_tol).all()
                    and (np.linalg.norm(self.centres - HOLES, axis=1) <= spec.position_tol).all()
                    and (self.blemish is None or self.blemish[4] <= spec.edge_limit))


DEFECTS = ["size", "hole size", "hole position", "missing hole", "nick", "flash", "slug in hole"]


def make_part(rng, kind="good", spec=Spec()):
    """Normal process variation plus, for a defect kind, one fault whose size runs from marginal to obvious."""
    p = Part(spec.width + rng.normal(0, 0.035), spec.height + rng.normal(0, 0.035),
             spec.hole + rng.normal(0, 0.02, 4), HOLES + rng.normal(0, 0.025, (4, 2)), made_as=kind)
    i, sign = rng.integers(4), rng.choice([-1, 1])
    if kind == "size":
        p.width = spec.width + sign * rng.uniform(0.15, 0.5)
    elif kind == "hole size":
        p.holes[i] = spec.hole + sign * rng.uniform(0.10, 0.4)
    elif kind == "hole position":
        a = rng.uniform(0, 2 * np.pi)
        p.centres[i] = HOLES[i] + rng.uniform(0.15, 0.6) * np.array([np.cos(a), np.sin(a)])
    elif kind == "missing hole":
        p.holes[i] = 0.0
    elif kind in ("nick", "flash"):
        depth = rng.uniform(0.3, 1.5)
        if rng.random() < 0.6:
            p.blemish = (kind, rng.uniform(-20, 20), sign * p.height / 2, sign * np.pi / 2, depth)
        else:
            p.blemish = (kind, sign * p.width / 2, rng.uniform(-11, 11), 0.0 if sign > 0 else np.pi, depth)
    elif kind == "slug in hole":
        a = rng.uniform(0, 2 * np.pi)
        x, y = p.centres[i] + p.holes[i] / 2 * np.array([np.cos(a), np.sin(a)])
        p.blemish = (kind, x, y, a + np.pi, rng.uniform(0.3, 2.0))
    return p


def rounded_rectangle(w, h, r, n=24):
    out = []
    for cx, cy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        a = np.radians(np.linspace(start, start + 90, n))
        out.append(np.column_stack([cx * (w / 2 - r) + r * np.cos(a), cy * (h / 2 - r) + r * np.sin(a)]))
    return np.vstack(out)


def circle(centre, diameter, n=96):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.asarray(centre) + diameter / 2 * np.column_stack([np.cos(a), np.sin(a)])
