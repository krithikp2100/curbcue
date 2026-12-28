"""Finds the street edge when people block part of the view.

    find_people = PeopleFinder(device)
    trk = PedestrianTracker(camera_height)
    r = trk.update(moved_m, surface, find_people(photo), height, tilt_deg, focal)      # once per photo
    r.distance, r.sigma, r.source, r.stop, r.blocked

1. People are detected, and pieces of the street edge touching them are ignored.
2. The near edge of the road is kept as a line on the ground, moved closer by the distance walked, and corrected by the
   parts of the edge that are visible. A smooth curve through it gives the distance straight ahead.
3. While the view is blocked, only sightings that clearly fit the remembered line are accepted. If the line is not
   reliable, `blocked` warns that the edge may be near.
"""
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models.detection import maskrcnn_resnet50_fpn_v2
from torchvision.models.segmentation import deeplabv3_resnet101

from model import H, W, STREET, ray_pixels
from tracker import Reading

GRID = np.arange(-4, 4.01, .1)      # metres to the side of the walking line
MID = len(GRID) // 2                # straight ahead
STRIP = (-45, -20, 0, 20, 45)       # pixel columns, relative to the centre, that count as the path ahead
# outline settings, tuned on simulated scenes
KERNEL, MIN_AREA, SPLIT_PX, MIN_WIDTH, JUMP_COST, GAP_COST = 5, .0005, 8, 6, 2, .05


class PeopleFinder:
    """Photo -> H x W mask of people. Combines two pretrained detectors; their weights (about 430 MB) download on first use."""
    SIZE = (768, 1024)              # give photos at this size

    def __init__(self, device):
        self.device = device
        self.pixels = deeplabv3_resnet101(weights="DEFAULT").to(device).eval()
        self.bodies = maskrcnn_resnet50_fpn_v2(weights="DEFAULT", box_nms_thresh=.75, box_score_thresh=.2).to(device).eval()
        self.mean, self.std = (torch.tensor(v, device=device).view(3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))

    def __call__(self, photo):
        x = torch.from_numpy(np.array(photo).transpose(2, 0, 1)).to(self.device).float() / 255
        small = (F.interpolate(x[None], size=(768, 576), mode="area")[0] - self.mean) / self.std
        with torch.no_grad():
            a = (self.pixels(small[None])["out"].softmax(1)[0, 15] > .3).cpu().numpy()      # class 15 is "person"
            o = self.bodies([x])[0]
        k = (o["labels"] == 1) & (o["scores"] > .3)
        b = (o["masks"][k, 0] > .5).any(0).cpu().numpy() if k.any() else np.zeros(x.shape[1:], bool)
        a, b = (np.array(Image.fromarray(m).resize((W, H), Image.NEAREST)) for m in (a, b))
        return a | b


def road_bottom(surface):
    """For each column, the lowest road pixel -> (column has road, row)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (KERNEL, KERNEL))
    m = np.isin(surface, STREET).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
    n, label, stats, _ = cv2.connectedComponentsWithStats(m)
    m = np.isin(label, [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > MIN_AREA * H * W])
    has = m.any(0)
    return has, np.where(has, H - 1 - m[::-1].argmax(0), -1)


def pieces(has, low):
    """Split the outline where it is missing or jumps -> [(columns, rows)]."""
    out, a = [], None
    for x in range(W + 1):
        go = x < W and has[x]
        if a is not None and (not go or abs(int(low[x]) - int(low[x - 1])) > SPLIT_PX):
            if x - a >= MIN_WIDTH:
                out.append((np.arange(a, x), low[a:x].astype(float)))
            a = None
        if go and a is None:
            a = x
    return out


def chain(parts):
    """Best left-to-right run of pieces: long pieces score, gaps that need a jump off the local direction cost."""
    if not parts:
        return []

    def end(f, right):
        k = slice(-25, None) if right else slice(0, 25)
        x, y = f[0][k], f[1][k]
        slope = np.polyfit(x, y, 1)[0] if len(x) >= 12 else None
        return (x[-1], y[-1], slope) if right else (x[0], y[0], slope)

    score, prev = [], []
    for j, f in enumerate(parts):
        best, p = 0, -1
        for i in range(j):
            (xa, ya, ga), (xb, yb, gb) = end(parts[i], True), end(f, False)
            gap = max(xb - xa, 1)
            need = (yb - ya) / gap
            off = [abs(need - q) * gap for q in (ga, gb) if q is not None] or [abs(yb - ya)]
            v = score[i] - JUMP_COST * min(off) - GAP_COST * gap
            if v > best:
                best, p = v, i
        score.append(best + len(f[0]))
        prev.append(p)
    j, out = int(np.argmax(score)), []
    while j >= 0:
        out.append(parts[j])
        j = prev[j]
    return out[::-1]


def road_at_feet(has, low, rows):
    """True if the near road edge, straight ahead, is at or below the closest visible ground."""
    ch = chain(pieces(has, low))
    if not ch or not len(rows):
        return False
    x, y = (np.concatenate([f[i] for f in ch]) for i in (0, 1))
    return x[0] <= W // 2 <= x[-1] and np.interp(W // 2, x, y) >= rows[0] - 2


def visible_edge(has, low, people, height, tilt_deg, focal):
    """Distance to the near road edge at each GRID position; nan where it is not visible or a person is in the way."""
    grown = cv2.dilate(people.astype(np.uint8), np.ones((9, 9), np.uint8))
    count = np.vstack([np.zeros((1, W), int), np.cumsum(grown, 0)])
    a, b, x = np.clip(low - 40, 0, H), np.clip(low + 11, 0, H), np.arange(W)
    ch = chain(pieces(has & (count[b, x] == count[a, x]), low))      # nobody at, just above or just below the edge
    out = np.full(len(GRID), np.nan)
    if not ch:
        return out
    u, v = (np.concatenate([f[i] for f in ch]) for i in (0, 1))
    k = (v < H - 4) & (u > 2) & (u < W - 3)                          # the picture border is not an edge
    p, xc, yc = math.radians(tilt_deg), (u[k] - W / 2) / focal, (v[k] - H / 2) / focal
    down = math.sin(p) + yc * math.cos(p)
    q = np.where(down > .02, height / np.maximum(down, .02), np.nan)
    side, dist = q * xc, q * (math.cos(p) - yc * math.sin(p))
    good = np.isfinite(dist) & (dist < 15)
    side, dist = side[good], dist[good]
    i = np.round((side - GRID[0]) / .1).astype(int)
    for j in np.unique(i):
        if 0 <= j < len(GRID):
            out[j] = np.median(dist[i == j])
    return out


def fit(line):
    """Smooth curve through the known parts. None unless they lie on both sides of the path or within 1 m of it."""
    k = np.isfinite(line)
    if k.sum() < 3:
        return None
    x, y = GRID[k], line[k]
    if np.abs(x).min() > 1 and not x.min() < 0 < x.max():
        return None
    w, X = np.exp(-np.abs(x) / 1.5) + .05, np.stack([np.ones_like(x), x, x * x], 1)
    q, stiff = np.ones_like(x), np.diag([0, .02, .5])
    for _ in range(6):                                               # repeated, giving outliers less weight
        A = (X * (w * q)[:, None]).T
        c = np.linalg.solve(A @ X + stiff, A @ y)
        q = .1 / np.maximum(np.abs(y - X @ c), .1)
    return c[0] + c[1] * GRID + c[2] * GRID ** 2


class PedestrianTracker:
    def __init__(self, camera_height, stop_m=1.2, near_m=3.5, block_m=2.5):
        self.h, self.stop_m, self.near_m = camera_height, stop_m, near_m
        self.block_m = block_m           # something this close hides the path
        self.travel, self.near_votes, self.direct = 0., 0, False
        self.stopped_at = self.blocked_at = None
        self.reset()

    def reset(self):
        self.line, self.sg, self.best, self.rival, self.block = None, 0., 0., [], False

    def sight_sigma(self, d):
        """Expected error of one sighting: outline, camera tilt, and unknown slope of the ground."""
        return math.hypot(.08, (d * d + self.h ** 2) / self.h * math.radians(.8), .025 * d * d / self.h)

    def update(self, moved_m, surface, people, height, tilt_deg, focal):
        t, v = ray_pixels(height, tilt_deg, focal)
        blind = float(t[0]) if len(t) else 0.
        self.travel += moved_m
        ground = np.where(people, 0, surface)                        # 0 is anything that is not ground
        hidden = np.mean([ground[v, W // 2 + d] == 0 for d in STRIP], 0)
        has, low = road_bottom(surface)
        seen = visible_edge(has, low, people, height, tilt_deg, focal)

        # how much of the path, up to the expected edge, is hidden
        curve = None if self.line is None else fit(self.line)
        upto = None if curve is None else curve[MID] - moved_m
        k = t <= (upto if upto is not None and upto > blind + .5 else 6)
        d, sg, source, stop = self._move_line(moved_m, seen, blind, float(hidden[k].mean()) if k.any() else 0., float(people.mean()))

        # closest place where the path stops being visible ground
        near = np.where((np.convolve(hidden, np.ones(9) / 9, "same") > .4) & (t < 6))[0] if len(t) else []
        block = float(t[near[0]]) if len(near) else None
        if self.line is None:
            self.direct = False
        elif source == "seen" and not self.block:
            self.direct = True                                       # the edge was once seen straight ahead, not only beside people
        if block is None and road_at_feet(has, low, v):              # clear view, and already road at the feet
            self.near_votes += 1
            stop = stop or d is None or d < blind + max(.5, 2 * sg) or self.near_votes > 1
        else:
            self.near_votes = 0
        if stop:
            self.stopped_at = self.travel
        stop = self.stopped_at is not None and self.travel - self.stopped_at < 3      # the stop signal stays on for 3 m
        sure = d is not None and self.direct and sg < .5
        if block is not None and block < self.block_m and not sure:
            self.blocked_at = self.travel
        warn = not stop and not sure and self.blocked_at is not None and self.travel - self.blocked_at < 1
        state = "at_edge" if stop else "none" if d is None else "passed" if d < -.3 else "ahead"
        return Reading(state, d, sg, source, stop, warn)

    def _move_line(self, moved_m, seen, blind, hidden, people_share):
        """Move the remembered line, then correct it with what is visible -> (distance, sigma, source, stop)."""
        self.block = hidden > .3 or (self.block and people_share > .1)
        if self.line is not None:
            self.line = self.line - moved_m
            self.sg = math.hypot(self.sg, .02 * moved_m)
            self.rival = [q - moved_m for q in self.rival]
            curve = fit(self.line)
            if curve is None or curve[MID] < -3:                     # well into the street: look for the next edge
                self.reset()
                self.block = hidden > .3
        curve, ok = fit(seen), np.isfinite(seen)
        ahead = bool(ok[MID - 1:MID + 2].any()) and curve is not None
        d = None if curve is None else float(np.nanmedian(seen[MID - 1:MID + 2])) if ahead else float(curve[MID])
        source = "remembered"
        if self.line is None:
            if d is not None:
                self.line, self.sg = seen.copy(), self.sight_sigma(d)
                self.best, source = self.sg, "seen" if ahead else "beside"
        elif ok.sum() >= 3:
            curve = fit(self.line)
            use = ok & (np.abs(GRID) <= max(1.5, np.abs(GRID[ok]).min() + 1))
            far = float(np.median(seen[use]))
            sg, off = self.sight_sigma(far), float(np.median(seen[use] - curve[use]))
            gate = max(.75, 2 * math.hypot(self.sg, sg))
            if self.block:
                gate = min(gate, max(.5, .15 * far))                 # people in the way: only accept what clearly fits
            if abs(off) <= gate:                                     # same edge: slide the line to fit, then redraw the visible parts
                k = self.sg ** 2 / (self.sg ** 2 + sg ** 2)
                line = self.line + k * off
                self.line = np.where(ok & np.isfinite(line), (1 - k) * line + k * seen, np.where(ok, seen - (1 - k) * off, line))
                self.best = min(self.best, sg)
                self.sg = max(self.sg * math.sqrt(1 - k), min(self.sg, self.best) * .7)
                self.rival, source = [], "seen" if ahead else "beside"
            elif ahead and not self.block and (off < 0 or curve[MID] > blind + .3):      # disagrees: switch only if it repeats
                self.rival = [q for q in self.rival if abs(q - d) < gate] + [d]
                if len(self.rival) >= (2 if off < 0 else 3):
                    self.line, self.sg, self.best, self.rival, source = seen.copy(), sg, sg, [], "seen"
        curve = None if self.line is None else fit(self.line)
        if curve is None:
            return None, None, None, False
        z, sg = float(curve[MID]), self.sg
        if source == "seen" and z > self.near_m:                     # far and visible: this photo's own reading
            z, sg = d, self.sight_sigma(d)
        return z, sg, source, z - sg <= self.stop_m
