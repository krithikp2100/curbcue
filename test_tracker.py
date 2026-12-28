"""Logic checks for EdgeTracker.  python test_tracker.py"""
import numpy as np

from tracker import EdgeTracker, Reading, alert

BLIND = 1.8


def walk(start, stop, step=.25, see=lambda d, i: ("ahead", d) if d > BLIND else ("at_edge", BLIND), motion=lambda m: m, trk=None):
    trk, out, prev = trk or EdgeTracker(1.5), [], start
    for i, d in enumerate(np.arange(start, stop - 1e-9, -step)):
        s, z = see(d, i)
        out.append((d, trk.update(motion(prev - d), s, z, BLIND)))
        prev = d
    return out


def err(o): return max(abs(r.distance - d) for d, r in o if r.distance is not None)


o = walk(8, 0)
assert err(o) < .05 and o[-1][1].stop and o[-1][1].source == "remembered" and not any(r.stop for d, r in o if d > 1.5)
print("ok  counts down to 0 after the edge leaves view")
o = walk(8, 0, see=lambda d, i: ("ahead", d) if d > BLIND else ("ahead", d + 9))
assert err(o) < .05 and o[-1][1].stop
print("ok  opposite curb is not mistaken for the near one")
o = walk(8, 0, see=lambda d, i: ("ahead", d + (4 if i % 5 == 2 else 0)) if d > BLIND else ("at_edge", BLIND))
assert err([x for x in o if x[0] <= 3]) < .1
print("ok  one-off bad sightings are ignored once close (within 3 m)")
o = walk(8, 0, see=lambda d, i: ("none", None) if i == 6 else ("ahead", d * .8 if d > 5 else d) if d > BLIND else ("at_edge", BLIND))
assert all(abs(r.distance - (d * .8 if d > 5 else d)) < 1e-9 for d, r in o if d > 4 and r.distance is not None) and o[6][1].distance is None
assert o[-1][1].stop and o[-1][1].distance is not None
print("ok  far away reports each image alone; memory takes over when close")
o = walk(8, 0, see=lambda d, i: ("ahead", 13. if i < 2 else d) if d > BLIND else ("at_edge", BLIND))
assert err(o[8:]) < .1
print("ok  recovers when the first sightings were wrong")
r = EdgeTracker(1.5).update(0, "at_edge", BLIND, BLIND)
assert r.stop and r.distance is None
print("ok  no history: warns at once, gives no made-up number")
t = EdgeTracker(1.5); t.update(0, "ahead", 6., BLIND); t.update(.3, "at_edge", BLIND, BLIND)
assert t.update(.3, "at_edge", BLIND, BLIND).stop
print("ok  camera repeatedly showing street at the feet overrides the memory")
t = EdgeTracker(1.5); t.update(0, "ahead", 5., BLIND)
for _ in range(200): r = t.update(0, "ahead", 5.5, BLIND)
assert len(t.obs) == 1
print("ok  standing still does not pile up evidence")
o = walk(8, 0, motion=lambda m: m * 1.03)
assert abs(o[-1][1].distance) < .1
print("ok  3% motion-tracking drift stays under 10 cm")
o = walk(8, -2.5, see=lambda d, i: ("ahead", d) if d > BLIND else ("ahead", d + 9))
assert o[-1][1].distance > 4
print("ok  after stepping into the street, picks up the next edge")


def label(d, stop=False, blocked=False, seen=True): return alert(Reading("", d, .1, "", stop, blocked), seen)


assert [label(d) for d in (8.1, 8., 3.1, 3., 0., -1.)] == ["", "APPROACHING", "APPROACHING", "CAUTION", "CAUTION", "CAUTION"]
assert label(None, seen=False) == "NOT SURE" and label(None) == ""
assert label(None, stop=True, seen=False) == "CAUTION"        # road at the feet
assert label(None, blocked=True, seen=False) == label(5., blocked=True) == "VIEW BLOCKED" and label(2., blocked=True) == "CAUTION"
print("ok  alert labels")
