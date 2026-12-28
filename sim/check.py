"""Independent label checks: files, mask agreement, and distance recomputed from pixels alone."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
near_ok = near_n = 0
err, dist, vis, types, cover, bad = [], [], [], Counter(), Counter(), []
for f in sorted((root / "labels").glob("*.json")):
    r = json.loads(f.read_text())
    n, k, c = r["name"], r["intrinsics"], r["camera"]
    im = np.asarray(Image.open(root / "images" / f"{n}.jpg").convert("L"))
    m = np.asarray(Image.open(root / "masks" / f"{n}.png"))
    if im.shape != m.shape or im.mean() < 12 or im.mean() > 243:
        bad.append((n, im.shape, round(float(im.mean()), 1)))
    for i in np.unique(m):
        cover[int(i)] += 1
    # every labelled transition pixel should have road-side AND walk-side classes close by
    H, W = m.shape
    for s in r["transitions"]:
        for x, y, gd, h in s["points"][::5]:
            x, y = int(x), int(y)
            if 6 < x < W - 7 and 6 < y < H - 7:
                below = int(k["fy"] * h / max(gd, .5)) + 7   # curb face hides the road for this many px
                p = m[y - 6:y + below, x - 6:x + 7]
                near_n += 1
                near_ok += bool(np.isin(p, (4, 5)).any() and np.isin(p, (1, 2, 3, 6)).any())
    dist.append(r["distance_ahead_m"]); vis.append(r["ahead_visible"]); types[r["ahead_type"]] += 1
    # distance from pixel + camera height + tilt only (what a phone would compute)
    if r["ahead_px"] and r["distance_ahead_m"] < 10:
        x, y = (r["ahead_px"][0] - k["cx"]) / k["fx"], (r["ahead_px"][1] - k["cy"]) / k["fy"]
        ro, pi = np.radians(c["roll"]), np.radians(c["pitch"])
        rx, ry = x * np.cos(ro) + y * np.sin(ro), -x * np.sin(ro) + y * np.cos(ro)
        down, fwd = np.sin(pi) + ry * np.cos(pi), np.cos(pi) - ry * np.sin(pi)
        drop = c["height"] + c["ground_z"] - r["ahead_drop_m"]
        err.append(abs(drop * np.hypot(fwd, rx) / down - r["distance_ahead_m"]))
d = np.array([x for x in dist if x is not None])
print("frames", len(dist), "| bad images", bad)
print(f"transition points between road and walk classes: {near_ok}/{near_n} = {near_ok / max(near_n, 1):.3f}")
print(f"geometry vs label distance: n={len(err)} median={np.median(err):.3f} m max={max(err):.3f} m")
print("distance histogram 0-1-2-3-6-12-20 m:", np.histogram(d, [0, 1, 2, 3, 6, 12, 20])[0], "| none:", dist.count(None))
for a, b in ((0, 1), (1, 2), (2, 3), (3, 6), (6, 12)):
    q = [v for x, v in zip(dist, vis) if x is not None and a <= x < b]
    print(f"  {a}-{b} m: point ahead visible in {sum(q)}/{len(q)}")
print("types", dict(types), "| frames containing class", dict(sorted(cover.items())))
