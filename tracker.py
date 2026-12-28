"""Remembers where the edge is while walking, so distance still works once the edge drops out of view.

    trk = EdgeTracker(camera_height)
    r = trk.update(moved_m, state, dist, blind_m)      # once per photo; state, dist, blind_m come from model.read_ahead
    r.distance, r.sigma, r.source, r.stop
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Reading:
    state: str                 # none | ahead | at_edge | passed
    distance: float | None     # metres to the edge; None if unknown; negative once past it
    sigma: float | None        # expected error (1 standard deviation), metres
    source: str | None         # seen | remembered | beside (seen only to the side of the path; pedestrians.py)
    stop: bool                 # tell the person they have reached the edge
    blocked: bool = False      # view blocked, the edge may be near (pedestrians.py only)


CAUTION_M, APPROACHING_M = 3., 8.


def alert(r, seen_before):
    """The label for one Reading. seen_before: a distance was given for this or an earlier photo of the walk."""
    d = r.distance
    if r.stop or (d is not None and d <= CAUTION_M):      # r.stop also covers road at the feet with no known distance
        return "CAUTION"
    if r.blocked:                                         # the curb may be near, and any distance is unreliable
        return "VIEW BLOCKED"
    if not seen_before:
        return "NOT SURE"
    return "APPROACHING" if d is not None and d <= APPROACHING_M else ""


class EdgeTracker:
    def __init__(self, camera_height, tilt_err_deg=.8, base_err=.08, drift=.02, stop_m=1.2, keep=60, memory_m=3.5):
        self.h, self.tilt, self.base = camera_height, math.radians(tilt_err_deg), base_err
        self.drift, self.stop_m, self.keep = drift, stop_m, keep
        self.memory_m = memory_m     # farther than this, report each image's own reading; memory is only collected
        self.reset()

    def reset(self):
        self.s = 0.                  # total forward travel
        self.obs = []                # accepted sightings: [distance, sigma, travel when seen, count]
        self.rival = []              # recent sightings that disagree with the track
        self.near_votes = 0          # images in a row saying "street at your feet" against the track

    def sight_sigma(self, d):
        """A tilt error moves the reading by (d^2 + h^2)/h per radian, so far sightings count for less."""
        return math.hypot(self.base, (d * d + self.h ** 2) / self.h * self.tilt)

    def estimate(self):
        """-> (distance now, sigma), from all sightings: weighted median, then weighted mean of those that agree."""
        if not self.obs:
            return None
        o = np.array([[x[2] + x[0], x[1], x[2]] for x in self.obs])
        sg = np.hypot(o[:, 1], self.drift * np.abs(self.s - o[:, 2]))
        w = 1 / sg ** 2
        k = np.argsort(o[:, 0])
        med = o[k, 0][np.searchsorted(np.cumsum(w[k]), w.sum() / 2)]
        ok = np.abs(o[:, 0] - med) <= np.maximum(.4, 3 * sg)
        e = (o[ok, 0] * w[ok]).sum() / w[ok].sum()
        # errors of neighbouring images are related, so never claim to beat the best single sighting
        spread = math.sqrt((w[ok] * (o[ok, 0] - e) ** 2).sum() / w[ok].sum())
        return float(e - self.s), float(math.hypot(sg[ok].min(), spread))

    def _add(self, d):
        sg = self.sight_sigma(d)
        if self.obs and abs(self.s - self.obs[-1][2]) < .1:      # standing still must not pile up votes
            p = self.obs[-1]
            p[0], p[1], p[3] = (p[0] * p[3] + d + self.s - p[2]) / (p[3] + 1), min(p[1], sg), p[3] + 1
        else:
            self.obs = (self.obs + [[d, sg, self.s, 1]])[-self.keep:]

    def update(self, moved_m, state, dist=None, blind_m=0.):
        """moved_m: metres walked since the last image. state/dist: this image's result. blind_m: closest visible ground."""
        self.s += moved_m
        est, seen = self.estimate(), False
        if est and est[0] < -1.:                 # well into the street: forget it, look for the next edge
            self.reset()
            est = None
        if state == "ahead" and dist is not None:
            gate = 0 if est is None else max(.75, 3 * math.hypot(est[1], self.sight_sigma(dist)))
            if est is None or abs(dist - est[0]) <= gate:
                self._add(dist)
                self.rival, self.near_votes, seen = [], 0, True
            elif dist < est[0] or est[0] > blind_m + .3:
                # Disagrees while the tracked edge should be visible: switch if it repeats, sooner if nearer.
                # (If the tracked edge is in the blind zone, a farther one is the opposite curb: ignore it.)
                e = self.s + dist
                self.rival = [r for r in self.rival if abs(r[0] - e) < gate] + [(e, dist, self.s)]
                if len(self.rival) >= (2 if dist < est[0] else 3):
                    self.obs = [[r[1], self.sight_sigma(r[1]), r[2], 1] for r in self.rival]
                    self.rival, seen = [], True
        elif state == "at_edge":
            if est and est[0] > blind_m + max(.5, 2 * est[1]):
                self.near_votes += 1
                if self.near_votes >= 2:         # believe the camera over a track that says there is room
                    self.obs = []
            else:
                self.near_votes = 0
        else:
            self.near_votes = 0
        est = self.estimate()
        if est is None:
            return Reading("at_edge", None, None, "seen", True) if state == "at_edge" else Reading("none", None, None, None, False)
        d, sg = est
        # Far away: this image alone. Close (or about to lose sight of the edge): combine with memory.
        if d > max(self.memory_m, blind_m + .5):
            if state != "ahead" or dist is None:
                return Reading("none", None, None, None, False)
            d, sg, seen = dist, self.sight_sigma(dist), True
        return Reading("passed" if d < -.3 else "at_edge" if d <= self.stop_m else "ahead", d, sg,
                       "seen" if seen else "remembered", d - sg <= self.stop_m)
