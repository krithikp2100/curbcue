"""Estimate the distance to the curb for each photo of a walk.

    python estimate.py                       # every walk in data/
    python estimate.py data/corner_G         # one walk
    python estimate.py --pedestrians         # for walks with people in the way

A walk is a folder with photos and a measurements.csv (see README.md). If a photo is marked is_curb_line = yes,
the estimates are also scored against it. The mark is never used to make an estimate.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from model import H, W, Net, read_ahead
from tracker import EdgeTracker, alert

HERE = Path(__file__).parent
FOCAL_35MM = 26        # main phone camera, 35 mm equivalent; the photos do not record it
NEEDED = ("file", "camera_height", "pitch_deg", "distance_m", "distance_from_first_m")


def load_walk(folder):
    """Rows of measurements.csv in walking order (some walks were photographed from the curb backwards)."""
    with open(folder / "measurements.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        empty = [c for c in NEEDED if not (r.get(c) or "").strip()]
        if empty:
            raise SystemExit(f"{folder / 'measurements.csv'}: photo {r.get('photo')} has no {', '.join(empty)}")
    return sorted(rows, key=lambda r: float(r["distance_from_first_m"]))


def true_distances(rows):
    """Distance from each photo to the one marked is_curb_line = yes, or None if no photo is marked."""
    at = [float(r["distance_from_first_m"]) for r in rows]
    marked = [a for a, r in zip(at, rows) if (r.get("is_curb_line") or "").strip().lower() == "yes"]
    if len(marked) > 1:
        raise SystemExit("Only one photo per walk can be marked is_curb_line = yes")
    return [marked[0] - a for a in at] if marked else None


def load_net(device):
    net = Net().to(device).eval()
    net.load_state_dict(torch.load(HERE / "weights/best.pt", map_location=device)["model"])
    return net


def look(net, device, folder, r):
    """One row -> photo, surface labels, edge labels, (camera height, tilt down in degrees, focal length in pixels)."""
    im = ImageOps.exif_transpose(Image.open(folder / r["file"])).convert("RGB")
    # 43.27 mm is the diagonal of a 35 mm frame; the photo is then scaled and centre-cropped to W x H
    focal = FOCAL_35MM / 43.27 * np.hypot(*im.size) * max(W / im.width, H / im.height)
    x = torch.from_numpy(np.array(ImageOps.fit(im, (W, H), Image.LANCZOS))).permute(2, 0, 1)
    with torch.no_grad():
        surface, edge = (p.argmax(1)[0].cpu().numpy() for p in net(x[None].to(device).float() / 255))
    return im, surface, edge, (float(r["camera_height"]), -float(r["pitch_deg"]), focal)


def estimate_walk(net, device, folder, rows, find_people=None):
    """find_people: a pedestrians.PeopleFinder, to use the pedestrian-aware estimator instead of the clear-view tracker."""
    height = float(rows[0]["camera_height"])
    if find_people:
        from pedestrians import PedestrianTracker
        trk = PedestrianTracker(height)
    else:
        trk = EdgeTracker(height)
    out = []
    for i, r in enumerate(rows):
        im, surface, edge, pose = look(net, device, folder, r)
        moved = float(r["distance_m"]) if i else 0.
        if find_people:
            people = find_people(ImageOps.fit(im, find_people.SIZE, Image.LANCZOS))
            out.append(trk.update(moved, surface, people, *pose))
        else:
            out.append(trk.update(moved, *read_ahead(surface, edge, *pose)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("walks", nargs="*", type=Path, help="walk folders (default: every walk in data/)")
    ap.add_argument("--pedestrians", action="store_true", help="use the pedestrian-aware estimator (slower)")
    args = ap.parse_args()
    walks = args.walks or sorted(p.parent for p in (HERE / "data").glob("*/measurements.csv"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_net(device)
    find_people = None
    if args.pedestrians:
        from pedestrians import PeopleFinder
        find_people = PeopleFinder(device)

    errors, unmarked = [], []
    for folder in walks:
        rows = load_walk(folder)
        truth = true_distances(rows)
        if truth is None:
            unmarked.append(folder.name)
        print(f"\n{folder.name}\n  {'photo':14s} {'estimate':>9s} {'+-':>5s}  {'source':10s} {'alert':12s}" + ("   true  error" if truth else ""))
        seen = False
        for i, (r, o) in enumerate(zip(rows, estimate_walk(net, device, folder, rows, find_people))):
            known = o.distance is not None
            seen = seen or known
            line = f"  {r['file']:14s} " + (f"{o.distance:7.2f} m {o.sigma:5.2f}" if known else f"{'-':>9s} {'-':>5s}")
            line += f"  {o.source or '-':10s} {alert(o, seen):12s}"
            if truth:
                line += f" {truth[i]:6.2f}" + (f" {o.distance - truth[i]:+6.2f}" if known else "      -")
                if known:
                    errors.append(abs(o.distance - truth[i]))
            print(line)
    if errors:
        print(f"\nScored {len(errors)} estimates: median error {np.median(errors):.2f} m, worst {max(errors):.2f} m")
    if unmarked:
        print(f"\nNot scored (no photo marked is_curb_line = yes): {', '.join(unmarked)}")


if __name__ == "__main__":
    main()
