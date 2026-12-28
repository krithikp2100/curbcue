"""The network, and the geometry that turns its output into a distance."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

W, H = 384, 512
SURFACES = ["other", "sidewalk", "curb", "curb_ramp", "road", "crosswalk", "tactile"]
EDGES = ["none", "step", "flush"]
STREET = (4, 5)


class Net(nn.Module):
    """MobileNetV3-Large encoder + light U-Net decoder; outputs surface and street-edge scores per pixel."""

    def __init__(self, pretrained=False):         # pretrained: start training from ImageNet weights
        super().__init__()
        self.enc = mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT if pretrained else None).features
        self.taps = [1, 3, 6, 12, 16]             # strides 2, 4, 8, 16, 32
        chans, dec = [16, 24, 40, 112, 960], [24, 32, 64, 96, 128]
        self.lat = nn.ModuleList(nn.Conv2d(c, d, 1) for c, d in zip(chans, dec))
        self.up = nn.ModuleList(self.block(dec[i + 1] + dec[i], dec[i]) for i in range(4))
        self.head = nn.Conv2d(dec[0], len(SURFACES) + len(EDGES), 1)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    @staticmethod
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, i, 3, padding=1, groups=i, bias=False), nn.BatchNorm2d(i), nn.ReLU(True),
                             nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

    def forward(self, x):                         # x in 0..1
        x, size = (x - self.mean) / self.std, x.shape[-2:]
        fs = []
        for i, l in enumerate(self.enc):
            x = l(x)
            if i in self.taps:
                fs.append(x)
        fs = [l(f) for l, f in zip(self.lat, fs)]
        y = fs[-1]
        for i in range(3, -1, -1):
            y = self.up[i](torch.cat([F.interpolate(y, size=fs[i].shape[-2:], mode="bilinear"), fs[i]], 1))
        y = F.interpolate(self.head(y), size=size, mode="bilinear")
        return y[:, :len(SURFACES)], y[:, len(SURFACES):]


def ray_pixels(height, tilt_deg, focal):
    """Ground points straight ahead every 2 cm -> (distances, pixel rows). height in metres, tilt_deg downwards,
    focal in pixels of the W x H image. Assumes the ground is level."""
    t, p = np.arange(.05, 15, .02), math.radians(tilt_deg)
    fwd = t * math.cos(p) + height * math.sin(p)
    v = H / 2 + focal * (height * math.cos(p) - t * math.sin(p)) / fwd
    ok = (fwd > .05) & (v >= 1) & (v < H - 1)
    return t[ok], v[ok].astype(int)


def read_ahead(surface, edge, height, tilt_deg, focal):
    """One image -> (state, distance, closest ground the camera can see).
    'ahead': edge seen at distance. 'at_edge': the closest visible ground is already street, so the edge is below the
    view. 'none': nothing found."""
    t, v = ray_pixels(height, tilt_deg, focal)
    if not len(t):
        return "none", None, 0.
    s, hit = surface[v, W // 2], edge[v, W // 2] > 0
    street, blind = np.isin(s, STREET), float(t[0])
    if not (hit | street).any():
        return "none", None, blind
    i = int(np.argmax(hit | street))       # first edge pixel, or first street pixel if the edge was missed
    if not hit[i]:
        return ("at_edge", blind, blind) if i == np.where(s != 0)[0][0] else ("ahead", float(t[i]), blind)
    j = i
    while j + 1 < len(hit) and hit[j + 1]:
        j += 1
    return "ahead", float((t[i] + t[j]) / 2), blind
