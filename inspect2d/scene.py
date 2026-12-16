"""Draw a backlit image of a part, as a telecentric camera would see it."""
from dataclasses import dataclass

import cv2
import numpy as np

from .part import Spec, circle, rounded_rectangle

MM_PER_PIXEL = 0.05
SIZE = (1480, 1080)


@dataclass
class Setup:
    """The things that differ between shifts and operators."""
    light: float = 1.0                 # 1.0 puts the backlight at 200 of 255 grey levels
    blur: float = 1.2                  # pixels; lens and focus
    noise: float = 2.0                 # grey levels
    max_shift: float = 1.5             # how loosely the part is put down, mm
    max_turn: float = 3.0              # degrees


def coverage(polygons, scale=4):
    """Exact-area drawing: the average of the shape and the inverse of its complement."""
    w, h, shift = *SIZE, 8
    fixed = [np.rint((p * scale + (scale - 1) / 2) * 2 ** shift).astype(np.int32) for p in polygons]
    frame = np.array([[-9, -9], [w * scale + 9, -9], [w * scale + 9, h * scale + 9], [-9, h * scale + 9]], np.int32) * 2 ** shift
    a, b = np.zeros((h * scale, w * scale), np.uint8), np.zeros((h * scale, w * scale), np.uint8)
    cv2.fillPoly(a, fixed, 255, shift=shift)
    cv2.fillPoly(b, [frame, *fixed], 255, shift=shift)
    a, b = (cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 for m in (a, b))
    return (a + 1 - b) / 2


def photograph(part, rng, setup=Setup(), spec=Spec()):
    turn = np.radians(rng.uniform(-setup.max_turn, setup.max_turn))
    shift = rng.uniform(-setup.max_shift, setup.max_shift, 2)
    R = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])

    def px(points):
        return (points @ R.T + shift) / MM_PER_PIXEL + np.array(SIZE) / 2

    shapes = [rounded_rectangle(part.width, part.height, spec.corner), rounded_rectangle(*spec.window, 2.0)]
    shapes += [circle(c, d) for c, d in zip(part.centres, part.holes) if d > 0]
    cover = coverage([px(s) for s in shapes])
    if part.blemish:
        kind, x, y, angle, depth = part.blemish
        out, along = np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])
        half = 0.5 + 0.4 * depth
        at = np.array([x, y])
        if kind == "nick":
            tri = np.array([at + half * along + 0.5 * out, at + half * along, at - depth * out, at - half * along, at - half * along + 0.5 * out])
            cover = cover * (1 - coverage([px(tri)]))
        else:                                                  # extra material: flash outside, or a slug inside a hole
            tri = np.array([at + half * along - 0.5 * out, at + half * along, at + depth * out, at - half * along, at - half * along - 0.5 * out])
            cover = np.maximum(cover, coverage([px(tri)]))
    light = 200.0 * setup.light * (1 - cover) + 12.0 * cover
    light = cv2.GaussianBlur(light.astype(np.float32), (0, 0), setup.blur)
    return np.clip(np.rint(light + rng.normal(0, setup.noise, light.shape)), 0, 255).astype(np.uint8)
