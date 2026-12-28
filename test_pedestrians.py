"""Logic checks for PedestrianTracker, on drawn scenes. Needs no detector weights.  python test_pedestrians.py"""
import math

import numpy as np

from model import H, W
from pedestrians import PedestrianTracker

POSE = (1.6, 14., 510.)              # camera height, tilt, focal length
SIDEWALK, ROAD = 1, 4


def row(d):
    """Image row of the ground d metres ahead."""
    h, p, f = POSE[0], math.radians(POSE[1]), POSE[2]
    return H / 2 + f * (h * math.cos(p) - d * math.sin(p)) / (d * math.cos(p) + h * math.sin(p))


def scene(d, half_width=0):
    """Straight curb d metres ahead; optionally something standing at it, half_width metres to each side."""
    s, people = np.zeros((H, W), np.uint8), np.zeros((H, W), bool)
    edge = min(H, max(0, round(row(max(d, .3)))))
    s[round(row(12 + d)):edge] = ROAD
    s[edge:] = SIDEWALK
    if half_width and d > .8:
        px = round(half_width * POSE[2] / d)
        people[:round(row(d - .5)), max(0, W // 2 - px):W // 2 + px] = True
        s[people] = 0
    return s, people


def walk(half_width=0, start=8.):
    trk, out, prev = PedestrianTracker(POSE[0]), [], start
    for d in np.arange(start, -.01, -.5):
        out.append((d, trk.update(prev - d, *scene(d, half_width), *POSE)))
        prev = d
    return out


for name, half in (("clear view", 0), ("one person at the curb", .25)):
    o = walk(half)
    assert all(r.distance is not None and abs(r.distance - d) < .3 for d, r in o), [(d, r.distance) for d, r in o]
    assert o[-1][1].stop and not any(r.stop for d, r in o if d > 2)
    print(f"ok  {name}: counts down to the curb and stops there")
o = walk(8)
assert all(r.distance is None for d, r in o if d > 1)
assert all(r.blocked or r.stop for d, r in o if 1 < d < 2.5)
print("ok  fully blocked view: warns, and gives no made-up distance")
