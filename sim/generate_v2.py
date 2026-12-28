"""Realistic dataset generator: photographed surfaces and skies, worn roads, litter, houses, bare trees.
Labels, block geometry and output format are shared with generate.py (v1).
Run sim/fetch_assets.py once first.   generate_v2.py --out data/x --start 0 --count 50
"""
import argparse, json, math, random, time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector
from PIL import Image, ImageDraw

import generate as g1
from generate import (CLASSES, CROSSWALK, CURB, CURB_W, EXT, ID_SCALE, OTHER, RAMP, ROAD, SIDEWALK, TACTILE,
                      Block, Mats, add_mesh, blob, box, cyl, label_frame, quad, render, set_camera)

ASSETS = json.loads(Path("data/assets/manifest.json").read_text())
SKIP = {"worn_concrete_floor", "rough_concrete", "cracked_concrete", "bitumen", "aerial_asphalt_01", "pavement_02",
        "aerial_grass_rock", "withered_grass", "grass_path_2", "stone_pavers", "concrete_pavement", "concrete_pavement_02",
        "concrete_pavement_03"}
BANK = {}
for r_ in ASSETS:
    if r_["name"] not in SKIP:
        BANK.setdefault(r_["kind"], []).append(r_)


class Shader:
    """Small helpers for one material's node tree."""

    def __init__(self, nt, rng):
        self.nt, self.rng = nt, rng
        self.pos = nt.nodes.new("ShaderNodeNewGeometry").outputs["Position"]
        s = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(self.pos, s.inputs[0])
        self.x, self.y, self.z = s.outputs

    def m(self, op, a, b=0.):
        return Mats.math(self.nt, op, a, b)

    def noise(self, scale, detail=4, seed=0.):
        v = self.nt.nodes.new("ShaderNodeVectorMath")
        self.nt.links.new(self.pos, v.inputs[0])
        v.inputs[1].default_value = (seed, seed * 1.7, seed * .3)
        return Mats.noise(self.nt, v.outputs[0], scale, detail)

    def mix(self, f, a, b):
        return Mats.mix(self.nt, f, a, b)

    def step(self, x, lo, hi):
        """Smooth 0..1 ramp from lo to hi."""
        n = self.nt.nodes.new("ShaderNodeMapRange")
        n.interpolation_type = "SMOOTHSTEP"
        self.nt.links.new(x, n.inputs[0])
        n.inputs[1].default_value, n.inputs[2].default_value = lo, hi
        return n.outputs[0]

    def photo(self, a, target, sat=.7, rot=0., off=(0, 0), zoom=1.):
        """Photo texture rescaled to a target mean colour; two offset copies are blended to hide tiling."""
        nt, outs = self.nt, []
        for k in range(2):
            mp = nt.nodes.new("ShaderNodeMapping")
            nt.links.new(self.pos, mp.inputs[0])
            mp.inputs["Location"].default_value = (off[0] + 3.3 * k, off[1] + 1.7 * k, 0)
            mp.inputs["Rotation"].default_value = (0, 0, rot + 2.1 * k)
            s = zoom / a["size_m"]
            mp.inputs["Scale"].default_value = (s, s, s)
            t = nt.nodes.new("ShaderNodeTexImage")
            t.image = bpy.data.images.load(str(Path(a["diff"]).resolve()), check_existing=True)
            t.projection, t.projection_blend = "BOX", .2
            nt.links.new(mp.outputs[0], t.inputs[0])
            outs.append(t.outputs[0])
        c = self.mix(self.step(self.noise(.7, 2, 5), .42, .58), *outs)
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = sat
        nt.links.new(c, hsv.inputs["Color"])
        lum = float(np.dot(a["mean"], (.2126, .7152, .0722)))
        mean = [lum + (v - lum) * sat for v in a["mean"]]
        return self.scale(hsv.outputs[0], tuple(t / max(v, .004) for t, v in zip(target, mean)))

    def scale(self, c, rgb):
        v = self.nt.nodes.new("ShaderNodeVectorMath")
        v.operation = "MULTIPLY"
        self.nt.links.new(c, v.inputs[0])
        v.inputs[1].default_value = rgb
        return v.outputs[0]

    def stains(self, c, amount, scale=1.):
        f = self.m("SUBTRACT", 1 + amount * .5, self.m("MULTIPLY", self.noise(scale, 6, 9), amount))
        v = self.nt.nodes.new("ShaderNodeVectorMath")
        v.operation = "SCALE"
        self.nt.links.new(c, v.inputs[0])
        self.nt.links.new(f, v.inputs["Scale"])
        return v.outputs[0]

    def cracks(self, c, scale, width, cover, col=(.02, .02, .02)):
        n = self.nt.nodes.new("ShaderNodeTexVoronoi")
        n.feature = "DISTANCE_TO_EDGE"
        n.inputs["Scale"].default_value = scale
        wob = self.nt.nodes.new("ShaderNodeTexNoise")
        wob.inputs["Scale"].default_value = scale * 3
        self.nt.links.new(self.pos, wob.inputs["Vector"])
        sc = self.nt.nodes.new("ShaderNodeVectorMath")
        sc.operation = "SCALE"
        sc.inputs["Scale"].default_value = .35 / scale
        self.nt.links.new(wob.outputs["Color"], sc.inputs[0])
        ad = self.nt.nodes.new("ShaderNodeVectorMath")
        self.nt.links.new(self.pos, ad.inputs[0])
        self.nt.links.new(sc.outputs[0], ad.inputs[1])
        self.nt.links.new(ad.outputs[0], n.inputs["Vector"])
        line = self.m("LESS_THAN", n.outputs["Distance"], width * scale)
        return self.mix(self.m("MULTIPLY", line, self.step(self.noise(.35, 2, 3), 1 - cover, 1.05 - cover)), c, col)

    def snow(self, c, amount):
        f = self.step(self.m("ADD", self.m("MULTIPLY", self.noise(6, 8, 21), .7), self.m("MULTIPLY", self.noise(.6, 2, 8), .3)),
                      .72 - .3 * amount, .76 - .3 * amount)
        return self.mix(f, c, (.8, .83, .88))


def surf(M, name, cls, color, rough=.9, bump=.4):
    """color(shader)->socket. Bump comes from the photo's own brightness."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, bsdf = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    bsdf.inputs["Roughness"].default_value = rough
    c = color(Shader(nt, M.rng))
    nt.links.new(c, bsdf.inputs["Base Color"])
    if bump:
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = bump, .008
        nt.links.new(c, b.inputs["Height"])
        nt.links.new(b.outputs[0], bsdf.inputs["Normal"])
    M.cls[m.name] = cls
    return m


# ---------------------------------------------------------------- meshes
def decal(ob):
    """Thin clutter (leaves, grass blades, spray paint): rendered in the photo, ignored by labels."""
    ob["decal"] = True
    ob.hide_viewport = True          # keeps it out of ray casts
    return ob


def instance(src, loc, rot=0., s=1.):
    o = bpy.data.objects.new(src.name, src.data)
    o.location, o.rotation_euler, o.scale = loc, (0, 0, rot), (s, s, s)
    bpy.context.scene.collection.objects.link(o)
    return o


def cards(name, pts, size, mat, nr, flat):
    """Leaf-shaped polygons at pts (N,3). flat=lying on the ground with slight curl."""
    n = len(pts)
    shape = np.array([[0, -1], [.45, -.45], [.38, .1], [.55, .3], [.18, .45], [0, 1], [-.18, .45], [-.55, .3], [-.38, .1], [-.45, -.45]])
    k = len(shape)
    a = nr.uniform(0, 2 * np.pi, n)
    s = size * nr.uniform(.6, 1.4, n)
    ex = np.stack([np.cos(a), np.sin(a), nr.normal(0, .15 if flat else .8, n)], 1)
    ey = np.stack([-np.sin(a), np.cos(a), nr.normal(0, .15 if flat else .8, n)], 1)
    v = pts[:, None] + s[:, None, None] * (shape[None, :, :1] * ex[:, None] + shape[None, :, 1:] * ey[:, None])
    if flat:
        v[..., 2] = np.maximum(v[..., 2], pts[:, None, 2])
    f = np.arange(n * k).reshape(n, k)
    return add_mesh(name, v.reshape(-1, 3), f.tolist(), [mat])


def tree_mesh(name, nr, bark, height, leaves=None, leaf_mat=None):
    segs, tips = [], []

    def grow(p, d, length, r, lvl):
        q = p
        for _ in range(2):                         # two bent pieces per branch
            d = d + nr.normal(0, .1, 3)
            d /= np.linalg.norm(d)
            q2 = q + d * length / 2
            segs.append((q, q2, r, r * .82))
            q, r = q2, r * .82
        if lvl == 0:
            tips.append(q)
            return
        for _ in range(3 if lvl > 1 else 4):
            nd = d + nr.normal(0, .55, 3) + np.array([0, 0, .12])
            grow(q, nd / np.linalg.norm(nd), length * nr.uniform(.6, .85), r * nr.uniform(.5, .72), lvl - 1)

    grow(np.zeros(3), np.array([0, 0, 1.]), height * .3, height * .019, 5)
    P0, P1 = np.array([s[0] for s in segs]), np.array([s[1] for s in segs])
    R0, R1 = np.array([s[2] for s in segs]), np.array([s[3] for s in segs])
    d = P1 - P0
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    e1 = np.cross(d, np.where(np.abs(d[:, :1]) < .9, [[1., 0, 0]], [[0, 1., 0]]))
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(d, e1)
    k = 6
    t = np.arange(k) * 2 * np.pi / k
    ring = e1[:, None] * np.cos(t)[None, :, None] + e2[:, None] * np.sin(t)[None, :, None]
    v = np.concatenate([P0[:, None] + ring * R0[:, None, None], P1[:, None] + ring * R1[:, None, None]], 1).reshape(-1, 3)
    i, j = np.arange(len(segs))[:, None] * 2 * k, np.arange(k)[None]
    f = np.stack([i + j, i + (j + 1) % k, i + k + (j + 1) % k, i + k + j], -1).reshape(-1, 4)
    tr = add_mesh(name, v, f.tolist(), [bark], smooth=True)
    lf = None
    if leaves:
        T = np.array(tips)[nr.integers(0, len(tips), leaves)] + nr.normal(0, .28, (leaves, 3))
        lf = cards(name + "_lf", T, .07, leaf_mat, nr, False)
    return tr, lf


def car(M, rng, x, y, along_x):
    U, C = rng.uniform, rng.choice
    kind = rng.choices(["sedan", "suv", "van"], [.4, .42, .18])[0]
    prof, win, ly = {
        "sedan": ([(-2.3, .35), (-2.35, .8), (-2.2, 1.), (-1.6, 1.05), (-.95, 1.42), (.35, 1.45), (1.15, 1.), (2.15, .85), (2.35, .62), (2.3, .35)],
                  [(-1.45, 1.05), (-.9, 1.36), (.3, 1.38), (.98, 1.02)], 1.8),
        "suv": ([(-2.3, .42), (-2.35, 1.), (-2.2, 1.5), (-1.95, 1.72), (.3, 1.75), (1.15, 1.18), (2.1, 1.05), (2.35, .75), (2.3, .42)],
                [(-2., 1.15), (-1.8, 1.62), (.25, 1.64), (.95, 1.17)], 1.9),
        "van": ([(-2.9, .4), (-2.95, 2.3), (-2.8, 2.45), (1.5, 2.45), (2.3, 1.45), (2.85, 1.2), (2.95, .8), (2.9, .4)],
                [(1.05, 1.4), (1.05, 2.05), (1.5, 2.1), (2., 1.45)], 2.05)}[kind]
    col = C([(.6, .6, .6), (.02, .02, .025), (.35, .02, .02), (.03, .06, .2), (.78, .78, .76), (.12, .12, .13), (.3, .28, .24)])
    paint = M.make("car", OTHER, col, var=.02, rough=.22, bump=0)
    glass = M.make("cg", OTHER, (.015, .02, .022), var=0, rough=.04, bump=0)
    dark = M.make("rub", OTHER, (.015, .015, .015), bump=0)
    hub = M.make("hub", OTHER, (.35, .35, .36), rough=.3, bump=0)
    a = (0 if along_x else math.pi / 2) + (math.pi if rng.random() < .5 else 0)
    n = len(prof)
    v = [(px, s * ly / 2 * (1 if pz < 1.1 else .88), pz) for s in (-1, 1) for px, pz in prof]
    f = [tuple(range(n)), tuple(range(2 * n - 1, n - 1, -1))] + [(i, n + i, n + (i + 1) % n, (i + 1) % n) for i in range(n)]
    idx = [0, 0] + [1 if (kind != "van" and i in ((3, 5) if kind == "sedan" else (1, 4))) or (kind == "van" and i == 3) else 0 for i in range(n)]
    parts = [add_mesh("car", v, f, [paint, glass], idx)]
    b = parts[0].modifiers.new("b", "BEVEL")
    b.width, b.segments = .05, 2
    for s in (-1, 1):
        parts.append(add_mesh("cwin", [(px, s * (ly / 2 * (1 if pz < 1.1 else .88) + .012), pz) for px, pz in win], [(0, 1, 2, 3)], [glass]))
    wr = .34 if kind != "van" else .37
    for i in (-1, 1):
        for s in (-1, 1):
            for r, w, mt in ((wr, .24, dark), (wr * .6, .25, hub)):
                o = cyl("wh", (i * prof[-1][0] * .62, s * (ly / 2 - .1), wr), r, w, mt)
                o.rotation_euler = (math.pi / 2, 0, 0)
                parts.append(o)
    for s in (-1, 1):
        parts.append(box("tl", (prof[1][0] + .02, s * ly * .4, .85), (.08, .25, .18), M.make("tl", OTHER, (.4, .01, .01), rough=.2, bump=0)))
        parts.append(box("hl", (prof[-2][0] - .1, s * ly * .38, .72), (.12, .3, .14), M.make("hl", OTHER, (.8, .8, .75), rough=.1, bump=0)))
    e = bpy.data.objects.new("carroot", None)
    bpy.context.scene.collection.objects.link(e)
    for o in parts:
        o.parent = e
    e.location, e.rotation_euler = (x, y, 0), (0, 0, a)


# ---------------------------------------------------------------- scene
def build_scene(seed):
    rng, nr = random.Random(seed + 777_000_000), np.random.default_rng(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    M = Mats(rng)
    U, C = rng.uniform, rng.choice
    P = {"seed": seed, "generator": 2}
    path_mode = rng.random() < .62               # narrow walk through grass, vs paved to the buildings
    P["setting"] = "residential" if path_mode else "urban"
    P["layout"] = "corner" if rng.random() < .75 else "midblock"
    W, Wp, R, h = U(6.5, 15), U(6.5, 15), U(2.5, 7), U(.07, .18)
    kind = rng.choices(["aligned", "diagonal", "none"], [.78, 0 if path_mode else .12, .14])[0]
    ww = U(1.2, 2.2) if path_mode else U(1.2, 2.6)          # walk / ramp width
    lip, flare = C([0., .005, .01, .02]), U(.15, .5) if path_mode else U(.3, 1.2)
    L = min(CURB_W + h / U(.06, .11), .85 * R)
    xc = R + U(1.4, 4) if P["layout"] == "corner" else R + U(12, 20)
    marked, cw_w = rng.random() < .75, U(2, 3.4)
    snow = U(.25, 1.) if rng.random() < .13 else 0.
    wet = rng.random() < .08
    P.update(cross_width=W, corner_radius=R, curb_height=h, ramp=kind, crosswalk=marked, snow=snow, wet=wet)
    seeds = lambda: dict(rot=U(0, 6.28), off=(U(0, 9), U(0, 9)))

    # --- road: old asphalt + fresh overlays + sealed cracks, one recipe reused under the crosswalk paint
    old = rng.random() < .6
    v = U(.17, .42) if old else U(.03, .14)
    tA, cA = C(BANK["asphalt"]), (v * U(1, 1.08), v, v * U(.88, 1.02))
    v = U(.02, .07) if old else U(.12, .35)
    tB, cB = C(BANK["asphalt"]), (v, v, v * U(.95, 1.05))
    sA, sB = seeds(), seeds()
    patches = []
    for _ in range(rng.choices([0, 1, 2, 3], [.35, .35, .2, .1])[0]):
        if rng.random() < .5:                                 # lane-long overlay
            y0 = U(.3, W * .8)
            patches.append((-80, 80, y0, y0 + U(1.5, W)))
        else:
            x0, y0 = xc + U(-6, 4), U(-.5, W * .7)
            patches.append((x0, x0 + U(.8, 6), y0, y0 + U(.8, 6)))
    seams = [(rng.random() < .6, U(0, W), U(.012, .04), U(.05, .8), U(.3, 1.2), U(0, 50)) for _ in range(rng.choices([0, 2, 4, 7], [.4, .25, .2, .15])[0])]
    ck = (U(.5, 2.2), U(.002, .006), U(.35, .75)) if old and rng.random() < .75 else None
    st = U(.2, .9)

    def road_col(s):
        c = s.photo(tA, cA, .4, **sA)
        if ck:
            c = s.cracks(c, *ck)
        jag = s.m("MULTIPLY", s.m("SUBTRACT", s.noise(3, 3, 4), .5), .08)
        for x0, x1, y0, y1 in patches:
            f = s.m("GREATER_THAN", s.m("ADD", s.y, jag), y0)
            for op, a, k in (("LESS_THAN", s.y, y1), ("GREATER_THAN", s.x, x0), ("LESS_THAN", s.x, x1)):
                f = s.m("MULTIPLY", f, s.m(op, s.m("ADD", a, jag), k))
            c = s.mix(f, c, s.photo(tB, cB, .4, **sB))
        for along, at, w, amp, fr, sd in seams:
            t, o = (s.y, s.x) if along else (s.m("SUBTRACT", s.x, xc - W / 2), s.y)
            d = s.m("ABSOLUTE", s.m("SUBTRACT", s.m("ADD", t, s.m("MULTIPLY", s.m("SUBTRACT", s.noise(fr, 2, sd), .5), amp * 6)), at))
            c = s.mix(s.m("LESS_THAN", d, w), c, (.018, .018, .02))
        c = s.stains(c, st, .6)
        return s.snow(c, snow * .45) if snow else c

    rr = U(.12, .3) if wet else U(.7, .95)
    road = surf(M, "road", ROAD, road_col, rr, .5)
    quad("road", -90, 90, -90, 90, 0, road)
    wear = U(.2, .5)
    wv = U(.55, .85)

    def painted(mask, col=(wv, wv, wv * .96)):
        def f(s):
            worn = s.step(s.m("ADD", s.m("MULTIPLY", s.noise(9, 9, 2), .75), s.m("MULTIPLY", s.noise(1.2, 2, 6), .25)), wear - .02, wear + .05)
            return s.mix(s.m("MULTIPLY", s.m("MULTIPLY", mask(s), worn), U(.8, 1)), road_col(s), s.photo(tA, col, 0., **sA))
        return f

    # --- concrete, paving, grass
    v = U(.28, .55)
    cc = (v * U(1, 1.12), v, v * U(.72, .98))
    tC, sC, cst = C(BANK["concrete"]), seeds(), U(.2, .9)
    slab, jw = U(1.1, 2.), U(.006, .016)

    def conc(tint=1., joint=True, crack=.35, dirt=0.):
        tint = (tint,) * 3 if isinstance(tint, float) else tint

        def f(s):
            c = s.photo(tC, tuple(a * b for a, b in zip(cc, tint)), .6, **sC)
            if crack:
                c = s.cracks(c, .7, .003, crack, (.05, .045, .04))
            if joint:
                b = s.nt.nodes.new("ShaderNodeTexBrick")
                b.offset = 0
                b.inputs["Scale"].default_value, b.inputs["Mortar Size"].default_value = 1, jw
                b.inputs["Brick Width"].default_value, b.inputs["Row Height"].default_value = 50 if path_mode else slab, slab
                s.nt.links.new(s.pos, b.inputs["Vector"])
                c = s.mix(b.outputs[1], c, (.06, .055, .045))
            c = s.stains(c, cst, 1.3)
            if dirt:
                c = s.mix(s.step(s.noise(2.2, 7, 12), .62 - dirt * .3, .75 - dirt * .3), c, s.photo(litter, (.07, .05, .035), 1.))
            return s.snow(c, snow * .7) if snow else c
        return f

    litter = C(BANK["litter"])
    kindw = "slab" if path_mode else rng.choices(["slab", "paver", "asphalt"], [.62, .26, .12])[0]
    P["surface"] = kindw
    if kindw == "paver":
        tp, v = C(BANK["paver"]), U(.15, .4)
        cp = C([(v, v * .95, v * .88), (v * 1.1, v * .55, v * .42)])
        walk_col = lambda s: s.stains(s.photo(tp, cp, .9), .5, 1)
    elif kindw == "asphalt":
        ta, v, sa = C(BANK["asphalt"]), U(.06, .3), seeds()
        walk_col = lambda s: s.stains(s.photo(ta, (v, v, v), .4, **sa), .5, 1)
    else:
        walk_col = conc()
    walk = surf(M, "walk", SIDEWALK, walk_col, .25 if wet else .9)
    green, brown = (U(.05, .11), U(.1, .17), U(.02, .04)), (U(.16, .24), U(.14, .19), U(.06, .09))
    dorm = rng.random()                               # 0 lush .. 1 dormant winter grass
    gcol = tuple(a * (1 - dorm) + b * dorm for a, b in zip(green, brown))
    tG, bare, sG = C(BANK["grass"]), U(.1, .55), seeds()

    def grass_col(s):
        c = s.mix(s.step(s.noise(.9, 6, 15), .75 - bare * .35, .85 - bare * .35), s.photo(tG, gcol, 1., **sG), s.photo(litter, (.1, .07, .045), 1.))
        return s.snow(c, snow * 1.3) if snow else c

    grass = surf(M, "grass", OTHER, grass_col, 1., 1.)
    red = C([(.36, .1, .075), (.36, .1, .075), (.42, .14, .1), (.6, .36, .03), (.25, .25, .24), (.05, .05, .05)])
    tw = U(.2, .5)

    def tact_col(s):
        d = [s.m("SUBTRACT", s.m("FRACT", s.m("DIVIDE", a, .06)), .5) for a in (s.x, s.y)]
        r = s.m("SQRT", s.m("ADD", s.m("MULTIPLY", d[0], d[0]), s.m("MULTIPLY", d[1], d[1])))
        dome = s.step(r, .34, .2)
        c = s.mix(s.m("MULTIPLY", dome, .45), s.photo(tC, red, .3, **sC), s.photo(tC, tuple(min(1, 1.7 * a + .05) for a in red), .3, **sC))
        c = s.mix(s.step(s.noise(1.6, 7, 31), 1 - tw, 1.12 - tw), c, s.photo(tC, cc, .6, **sC))      # worn to concrete
        return s.snow(c, snow * .7) if snow else c

    curb_tint = (U(.75, 1.15),) * 3
    if rng.random() < .1:
        curb_tint = C([(1.4, .9, .1), (1.1, .15, .12)])
    mats = dict(walk=grass if path_mode else walk, curb=surf(M, "curb", CURB, conc(curb_tint, False, .3, U(0, .5)), .9, .6),
                ramp=surf(M, "ramp", RAMP, conc(U(.85, 1.15), False, .25, U(0, .35)), .9), tactile=surf(M, "tact", TACTILE, tact_col, .7, 1.),
                grass=grass)
    verge = 0. if path_mode else (U(.6, 1.6) if rng.random() < .3 else 0.)
    gut = U(.3, .75) if rng.random() < .72 else 0.
    gmat = surf(M, "gutter", ROAD, conc(U(.7, 1.1), False, .4, U(.1, .9)), .9, .7)
    tact = kind != "none" and rng.random() < .72
    blocks = []
    for ox, oy, sx, sy in ((0, 0, 1, -1), (0, W, 1, 1), (-Wp, 0, -1, -1), (-Wp, W, -1, 1)):
        b = Block((ox, oy), sx, sy, R, h, lip, [], L, flare, verge, mats)
        if kind == "aligned":
            b.ramps = [(b.u_of_p(xc), ww)]
            if P["layout"] == "corner" and rng.random() < .6 and b.arc + 2 * (xc - R) > ww + 2 * flare + .3:
                b.ramps.append((-b.u_of_p(xc), ww))
        elif kind == "diagonal":
            b.ramps = [(0., ww)]
        b.build(tact)
        if gut:
            vv, f = [], []
            for i, u in enumerate(np.arange(-b.arc / 2 - 30, b.arc / 2 + 30, .3)):
                p, n = b.curve(u)
                vv += [b.world(p + n * .01, .004), b.world(p - n * gut, .003)]
                if i:
                    f.append((2 * i - 2, 2 * i - 1, 2 * i + 1, 2 * i))
            add_mesh("gutter", vv, f, [gmat])
        if path_mode:
            start = L if kind == "aligned" else CURB_W
            for (p0, p1, q0, q1) in [(xc - ww / 2, xc + ww / 2, start, EXT - 1)] + (
                    [(start if P["layout"] == "corner" else R + 1, EXT - 1, xc - ww / 2, xc + ww / 2)] if P["layout"] == "corner" else []):
                a_, b_ = b.world((p0, q0), 0), b.world((p1, q1), 0)
                quad("path", *sorted((a_[0], b_[0])), *sorted((a_[1], b_[1])), h + .006, walk)
        blocks.append(b)

    # --- markings. "across": bars lie across the walking direction (most common in the user's photos)
    style = rng.choices(["across", "along", "lines", "across_edges", "single"], [.46, .16, .2, .1, .08])[0]
    P["marking"] = style if marked else None
    per, duty, ph = U(.7, 1.6), U(.28, .5), U(0, 1)

    def cw_mask(ax_across, center):
        def f(s):
            t, l = (s.x, s.y) if ax_across == 0 else (s.y, s.x)
            t = s.m("SUBTRACT", t, center)
            edge = s.m("GREATER_THAN", s.m("ABSOLUTE", t), cw_w / 2 - (.3 if style == "lines" else .12))
            bars = lambda k: s.m("LESS_THAN", s.m("FRACT", s.m("ADD", s.m("DIVIDE", k, per), 100 + ph)), duty)
            return {"across": lambda: bars(l), "along": lambda: bars(t), "lines": lambda: edge,
                    "across_edges": lambda: s.m("MAXIMUM", bars(l), edge),
                    "single": lambda: s.m("LESS_THAN", t, -cw_w / 2 + .5)}[style]()
        return f

    g0 = max(gut, .05)
    if marked:
        quad("cw", xc - cw_w / 2, xc + cw_w / 2, g0, W - g0, .005, surf(M, "cw", CROSSWALK, painted(cw_mask(0, xc)), rr, .5))
        if P["layout"] == "corner" and rng.random() < .6:
            quad("cw2", -Wp + g0, -g0, -xc - cw_w / 2, -xc + cw_w / 2, .005, surf(M, "cw2", CROSSWALK, painted(cw_mask(1, -xc)), rr, .5))
    one = lambda s: s.m("ADD", 1., 0.)
    if rng.random() < .55:
        lane = surf(M, "lane", ROAD, painted(one, C([(wv, wv, wv), (.6, .38, .05)])), rr, .5)
        x0 = xc + cw_w / 2 + 1.2
        for d in (-.12, .12):
            quad("l", x0, 60, W / 2 + d - .05, W / 2 + d + .05, .004, lane)
            quad("l", -Wp / 2 + d - .05, -Wp / 2 + d + .05, -60, -xc - cw_w / 2 - 1.2 if P["layout"] == "corner" else -R - 1, .004, lane)
    if rng.random() < .4:
        sb = surf(M, "stop", ROAD, painted(one), rr, .5)
        x0 = xc + C([-1, 1]) * (cw_w / 2 + U(.7, 1.5))
        quad("stop", x0 - .25, x0 + .25, g0 if rng.random() < .5 else W / 2, W - g0, .004, sb)

    # --- clutter that labels ignore
    def ground_z(x, y):
        """Height for x>=0 near the approach; None where undefined."""
        if 0 < y < W:
            return .008
        b, q = (blocks[0], -y) if y <= 0 else (blocks[1], y - W)
        if x < 0:
            return .008
        if x < R and q < R:
            q = R - math.hypot(R - x, R - q)
            return b.h + .01 if q > b.depth else None
        return b.z(b.u_of_p(x), q) + .012

    lv = U(.0, 1.) ** 2
    P["leaves"] = lv
    leafm = []
    for _ in range(3):
        c0, c1 = C([(.3, .15, .05), (.35, .2, .07), (.2, .1, .045), (.42, .26, .08)]), (U(.08, .2), U(.05, .1), .03)
        leafm.append(surf(M, "leaf", OTHER, lambda s, a=c0, b=c1: s.mix(s.noise(14, 2), a, b), .8, 0))
    n = int(1400 * lv)
    if n > 20:
        cl = np.stack([nr.uniform(xc - 6, xc + 6, 14), nr.choice([-1, 1], 14) * 0. + nr.uniform(-12, 1.0, 14)], 1)
        xy = np.concatenate([cl[nr.integers(0, 14, n // 2)] + nr.normal(0, .7, (n // 2, 2)),
                             np.stack([nr.uniform(xc - 7, xc + 7, n // 4), nr.uniform(-12, W + 5, n // 4)], 1),
                             np.stack([nr.uniform(xc - 7, xc + 7, n // 4), nr.normal(gut * .4 + .05, .14, n // 4)], 1)])
        keep = nr.random(len(xy)) < np.where((np.abs(xy[:, 0] - xc) < ww / 2) & (xy[:, 1] < .1), .22, 1)
        pts = [(x, y, z) for (x, y), k in zip(xy, keep) if k and (z := ground_z(x, y)) is not None]
        for i, mt in enumerate(leafm):
            if len(pts[i::3]):
                decal(cards("leaves", np.array(pts[i::3]), .05, mt, nr, True))
    if path_mode or verge:
        nb = 900
        ba, bp = nr.uniform(0, 6.28, nb), nr.uniform(-.35, .35, (nb, 2))
        bh, lean = nr.uniform(.025, .075, nb) * U(.7, 1.3), nr.normal(0, .035, (nb, 2))
        bw = np.stack([np.cos(ba), np.sin(ba)], 1) * .004
        vv = np.stack([np.c_[bp - bw, np.zeros(nb)], np.c_[bp + bw, np.zeros(nb)], np.c_[bp + lean, bh]], 1).reshape(-1, 3)
        bl = surf(M, "blade", OTHER, lambda s: s.mix(s.step(s.noise(5, 3), .35, .65), tuple(1.25 * a for a in gcol), tuple(1.9 * a + .02 for a in gcol)), .7, 0)
        tuft = decal(add_mesh("tuft", vv, np.arange(nb * 3).reshape(-1, 3).tolist(), [bl]))
        tuft.location = (0, 0, -5)
        cnt = 0
        for x, y in zip(nr.uniform(xc - 5, xc + 5, 1400), np.where(nr.random(1400) < .8, nr.uniform(-9, 0, 1400), nr.uniform(W, W + 3, 1400))):
            q = -y if y <= 0 else y - W
            z = ground_z(x, y)
            if z is None or x < .6 or cnt > 520 or q < CURB_W + .33:
                continue
            if path_mode:
                if abs(x - xc) < ww / 2 + .33 + (flare if q < L + .35 else 0) or (P["layout"] == "corner" and abs(q - xc) < ww / 2 + .33):
                    continue
            elif q > CURB_W + verge - .3 or abs(x - xc) < ww / 2 + 1.6:
                continue
            decal(instance(tuft, (x, y, h), U(0, 6.28), U(.8, 1.15)))
            cnt += 1
    if rng.random() < .35:                                    # utility spray paint
        for _ in range(rng.randint(1, 5)):
            c = C([(.8, .8, .8), (.7, .25, .02), (.75, .6, .03), (.05, .5, .3), (.7, .08, .15)])
            mt = surf(M, "spray", OTHER, lambda s, c=c: s.mix(s.step(s.noise(18, 6), .35, .6), cc, c), .8, 0)
            x, y = xc + U(-ww / 2, ww / 2) * .8, -U(.05, 7)
            strokes = [[(-.12, -.12), (.12, .12)], [(-.12, .12), (.12, -.12)]] if rng.random() < .4 else \
                [[(U(-.35, .35), U(-.25, .25)) for _ in range(rng.randint(2, 5))]]
            w = U(.015, .035)
            for s_ in strokes:
                for (ax, ay), (bx, by) in zip(s_, s_[1:]):
                    ln = math.hypot(bx - ax, by - ay) + 1e-6
                    nx, ny = -(by - ay) / ln * w, (bx - ax) / ln * w
                    vs = [(x + ax + nx, y + ay + ny), (x + bx + nx, y + by + ny), (x + bx - nx, y + by - ny), (x + ax - nx, y + ay - ny)]
                    zs = [ground_z(*q) for q in vs]
                    if None not in zs:
                        decal(add_mesh("spray", [(*q, z - .002) for q, z in zip(vs, zs)], [(0, 1, 2, 3)], [mt]))
    iron = surf(M, "iron", OTHER, lambda s: s.mix(s.step(s.noise(30, 4), .4, .6), (.05, .045, .04), (.14, .11, .09)), .6, .8)
    for _ in range(rng.randint(0, 2)):                        # manholes; storm grate
        x, y = xc + U(-4, 4), U(1, W - 1)
        decal(cyl("mh", (x, y, .006), .34, .006, iron, n=40))
    if rng.random() < .35 and gut:
        x = xc + C([-1, 1]) * U(ww / 2 + .6, 4)
        if x > R + .3:
            for i in range(7):
                decal(quad("grate", x + i * .08, x + i * .08 + .04, .03, .03 + min(gut, .4), .012, iron))

    # --- background: houses, trees, street furniture, vehicles, people
    trim = M.make("trim", OTHER, (.75, .75, .73), bump=0)
    glass = M.make("glass", OTHER, (.03, .04, .05), rough=.05, bump=0)
    for b in blocks:
        s0 = xc + ww / 2 + (U(4, 8) if path_mode else U(.8, 2.5))
        spans = [(s0, s0 + U(9, 18))]
        if P["layout"] == "midblock":
            spans.append((R + 3, xc - ww / 2 - (4 if path_mode else 1.5)))
        for p0, p1 in spans:
            if p1 - p0 < 3 or p1 > EXT:
                continue
            q0, D = (U(8, 13), U(7, 10)) if path_mode else (U(3, 5), 18)
            H = U(3, 5.8) if path_mode else U(6, 22)
            cx, cy, _ = b.world(((p0 + p1) / 2, q0 + D / 2), 0)
            if path_mode and rng.random() < .75:
                sc = C([(.7, .7, .68), (.35, .36, .38), (.45, .5, .55), (.55, .5, .4), (.25, .27, .3)])
                lap = U(.12, .2)
                bm = surf(M, "siding", OTHER, lambda s, sc=sc, lap=lap: s.mix(s.m("LESS_THAN", s.m("FRACT", s.m("DIVIDE", s.z, lap)), .1), sc, tuple(.55 * v for v in sc)), .6, .5)
            else:
                tw_ = C(BANK["wall"])
                bm = surf(M, "brick", OTHER, lambda s, t=tw_, k=U(.8, 1.5): s.photo(t, tuple(min(.7, v * k) for v in t["mean"]), .9), .9, .6)
            box("bld", (cx, cy, h + H / 2), (p1 - p0, D, H), bm)
            if path_mode:
                rm = M.make("roof", OTHER, C([(.07, .07, .075), (.12, .09, .07), (.16, .16, .16)]), var=.3, scale=8)
                x0, x1, y0, y1, rh = cx - (p1 - p0) / 2 - .4, cx + (p1 - p0) / 2 + .4, cy - D / 2 - .4, cy + D / 2 + .4, U(1.5, 3)
                z0 = h + H
                add_mesh("roof", [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, cy, z0 + rh), (x1, cy, z0 + rh)],
                         [(0, 1, 5, 4), (2, 3, 4, 5), (0, 4, 3), (1, 2, 5)], [rm, bm], [0, 0, 1, 1])
                if rng.random() < .6:
                    gx, gy, _ = b.world((p1 - 2.6, q0 - .03), 0)
                    box("garage", (gx, gy, h + 1.15), (4.2, .1, 2.3), trim)
            for fl in range(max(1, int(H // 2.7))):
                for wx in np.arange(p0 + 1.2, p1 - (5.5 if path_mode and fl == 0 else 1.5), U(2.2, 3.2)):
                    x, y, _ = b.world((wx, q0), 0)
                    box("trim", (x, y, h + 1.6 + fl * 2.8), (1.3, .08, 1.5), trim)
                    box("win", (x, y, h + 1.6 + fl * 2.8), (1.1, .12, 1.3), glass)
                for wy in np.arange(q0 + 1.5, q0 + D - 1, 2.8):
                    x, y, _ = b.world((p0, wy), 0)
                    box("trim", (x, y, h + 1.6 + fl * 2.8), (.08, 1.3, 1.5), trim)
                    box("win", (x, y, h + 1.6 + fl * 2.8), (.12, 1.1, 1.3), glass)

    tb = C(BANK["bark"])
    bark = surf(M, "bark", OTHER, lambda s: s.photo(tb, (.11, .09, .07), .5), .95, 1.)
    lc = C([(.06, .13, .03), (.1, .16, .03), (.3, .15, .03), (.35, .22, .04)])
    lfm = surf(M, "tleaf", OTHER, lambda s: s.mix(s.step(s.noise(1.5, 4), .35, .65), lc, tuple(.45 * a for a in lc)), .8, 0)
    bare_trees = rng.random() < .6
    P["bare_trees"] = bare_trees
    kinds = [tree_mesh(f"tree{i}", nr, bark, U(8, 14), 0 if bare_trees else 9000, lfm) for i in range(2)]
    for t in kinds:
        for o in t:
            if o:
                o.location = (0, 0, -60)
                o.hide_render = True
    for b in blocks:
        for _ in range(rng.randint(5, 12) if path_mode else rng.randint(0, 2)):
            p, q = U(1.2, 30), U(1.2, 30)
            if min(abs(p - xc), abs(q - xc)) < ww / 2 + .9 or (p < R and q < R) or (not path_mode and min(p, q) > 1.6):
                continue
            t, a, s = C(kinds), U(0, 6.28), U(.75, 1.2)
            for o in t:
                if o:
                    instance(o, b.world((p, q), h - .05), a, s)
    if rng.random() < .5:                                     # bushes
        for _ in range(rng.randint(1, 6)):
            b = C(blocks)
            p, q = U(xc + ww + 1, 25), U(4, 9)
            r = U(.35, .9)
            pt = nr.normal(0, 1, (1500, 3))
            pt = pt / np.linalg.norm(pt, axis=1, keepdims=True) * r * nr.uniform(.75, 1, (1500, 1))
            cards("bush", pt + np.array(b.world((p, q), h + r * .7)), .05, lfm, nr, False)
    metal = M.make("metal", OTHER, C([(.05, .05, .05), (.38, .39, .4), (.38, .39, .4), (.05, .1, .06)]), rough=.45, bump=0)
    for b in blocks:
        for _ in range(rng.randint(0, 3)):
            p, q = (U(.5, 1.3), U(R, 14)) if rng.random() < .4 else (xc + C([-1, 1]) * U(ww / 2 + .35, 2.8), U(.6, 2.2))
            if p < R and q < R:
                continue
            x, y, _ = b.world((p, q), h)
            k = C(["pole", "pole", "stop", "sign", "bin", "hydrant"])
            if k == "pole":
                r = U(.07, .15)
                cyl("pole", (x, y, h + 3.5), r, 7, metal, r2=r * .75)
                cyl("base", (x, y, h + .15), r * 1.9, .3, M.make("base", OTHER, cc))
            elif k in ("stop", "sign"):
                cyl("post", (x, y, h + 1.2), .03, 2.5, metal)
                if k == "stop":
                    a = np.arange(8) * math.pi / 4 + math.pi / 8
                    for r, dy, c in ((.38, .035, (.8, .8, .8)), (.35, .04, (.5, .02, .03))):
                        mt = M.make("st", OTHER, c, var=.03, bump=0)
                        for s in (-1, 1):
                            add_mesh("st", [(x + r * math.cos(t), y + s * dy, h + 2.25 + r * math.sin(t)) for t in a], [tuple(range(8))], [mt])
                else:
                    box("sign", (x, y, h + 2.2), (.45, .03, .6), M.make("sg", OTHER, C([(.7, .7, .7), (.65, .45, .03), (.03, .2, .45)]), bump=0), U(0, 3))
            elif k == "bin":
                cyl("bin", (x, y, h + .5), .28, 1, metal, r2=.33)
            else:
                rd = M.make("hyd", OTHER, C([(.45, .04, .03), (.6, .45, .05)]), rough=.5)
                cyl("hyd", (x, y, h + .3), .11, .6, rd)
                blob("hyd", (x, y, h + .62), (.12, .12, .1), rd, rng)
                cyl("hyd", (x, y, h + .42), .06, .38, rd, axis="x")

    keep = xc + cw_w / 2 + 3.5
    for y in (1.3, W - 1.3):
        x = keep + U(0, 5)
        while x < 40:
            if rng.random() < .35:
                car(M, rng, x, y, True)
            x += U(6.3, 9)
    y = -max(keep, R + 3.5) - U(0, 4)
    while y > -35:
        for x in (-1.3, -Wp + 1.3):
            if rng.random() < .3:
                car(M, rng, x, y, False)
        y -= U(6.3, 9)
    if rng.random() < .28:                                    # traffic passing in front
        car(M, rng, U(xc - 9, xc + 7), W * C([.3, .7]), True)
    if rng.random() < .3:
        for _ in range(rng.randint(1, 3)):
            x, y = xc + U(-1.8, 1.8), C([-U(3, 14), U(1, W - 1), W + U(1, 6)])
            z = 0 if 0 < y < W else h
            top = M.make("cl", OTHER, tuple(U(.02, .4) for _ in range(3)), scale=6)
            leg = M.make("lg", OTHER, C([(.02, .03, .08), (.03, .03, .03), (.25, .2, .13)]))
            skin = M.make("sk", OTHER, C([(.5, .3, .2), (.2, .1, .06), (.65, .45, .33)]), bump=0)
            for s_, st_ in ((-1, .16), (1, -.16)):
                cyl("leg", (x + s_ * .09, y + st_, z + .42), .055, .84, leg, r2=.085)
                blob("arm", (x + s_ * .24, y - st_ * .5, z + 1.14), (.055, .07, .32), top, rng)
            blob("torso", (x, y, z + 1.14), (.21, .14, .35), top, rng)
            blob("head", (x, y, z + 1.63), (.095, .115, .135), skin, rng)

    # --- photographed sky: light + distant background
    sky = C(BANK["hdri"])
    P["sky"], P["lighting"] = sky["name"], "sun" if sky["peak"] > 5000 else "overcast"
    w = bpy.data.worlds.new("w")
    bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    tc, mp, env = (nt.nodes.new(k) for k in ("ShaderNodeTexCoord", "ShaderNodeMapping", "ShaderNodeTexEnvironment"))
    bg, wo = nt.nodes.new("ShaderNodeBackground"), nt.nodes.new("ShaderNodeOutputWorld")
    env.image = bpy.data.images.load(str(Path(sky["hdr"]).resolve()))
    mp.inputs["Rotation"].default_value = (0, 0, U(0, 6.28))
    wb = nt.nodes.new("ShaderNodeVectorMath")                 # like a phone's auto white balance, slightly imperfect
    wb.operation = "MULTIPLY"
    k = U(.7, 1.)
    wb.inputs[1].default_value = [(sky["irradiance"] / v) ** k for v in sky["rgb"]]
    for a, b in ((tc.outputs["Generated"], mp.inputs[0]), (mp.outputs[0], env.inputs[0]), (env.outputs[0], wb.inputs[0]), (wb.outputs[0], bg.inputs[0]), (bg.outputs[0], wo.inputs["Surface"])):
        nt.links.new(a, b)
    bg.inputs[1].default_value = 1 / sky["irradiance"]
    return rng, M, P, blocks, dict(xc=xc, h=h, W=W, ww=ww)


def sample_cameras(rng, n, S):
    """Half the walkers match the user's phone rig (about 53 deg vertical view, tilted down 11-17 deg); half vary widely."""
    U = rng.uniform
    if rng.random() < .5:
        height, pitch, fov = U(1.45, 1.75), U(10, 18), U(50, 57)
    else:
        height, pitch, fov = U(1.1, 1.75), U(8, 45), U(50, 78)
    away = rng.random() < .1
    out = []
    for i in range(n):
        lo, hi = [(.05, 1.4), (1.4, 3), (3, 6), (6, 13)][i % 4]
        out.append(dict(height=height, pitch=pitch + rng.gauss(0, 2), roll=rng.gauss(0, 2), vfov=fov,
                        x=S["xc"] + U(-.35, .35) * S["ww"], y=-U(lo, hi), yaw=rng.gauss(180 if away else 0, 8)))
    return out


def run_scene(seed, out, frames, size, samples):
    rng, M, P, blocks, S = build_scene(seed)
    sc = bpy.context.scene
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.resolution_percentage = 100
    expo = .35 + rng.uniform(-.55, .5)
    look = rng.choice(["AgX - Medium High Contrast", "AgX - High Contrast", "AgX - Base Contrast"])
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.camera = cam
    bpy.context.view_layer.update()
    recs = []
    for i, c in enumerate(sample_cameras(rng, frames, S)):
        b = blocks[0]
        c["ground_z"] = b.z(b.u_of_p(c["x"]), -c["y"])
        set_camera(cam, c, S["h"])
        eye, fwd = cam.matrix_world.translation, cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        hit, loc, *_ = sc.ray_cast(bpy.context.evaluated_depsgraph_get(), eye, fwd)
        if hit and (loc - eye).length < .6:
            continue
        name = f"{seed:06d}_{i:02d}"
        lab, f = label_frame(cam, c, blocks, size)
        sc.view_settings.exposure = expo
        sc.view_settings.view_transform = "AgX"
        sc.view_settings.look = look
        render(out / "images" / f"{name}.jpg", samples, False)
        recs.append((name, c, lab, f))
    for ob in sc.objects:
        if ob.get("decal"):
            ob.hide_render = True
        elif ob.type == "MESH":
            for slot in ob.material_slots:
                if slot.material.name in M.cls:
                    slot.material = M.flat_for(M.cls[slot.material.name])
    for n in sc.world.node_tree.nodes:
        if n.type == "BACKGROUND":
            for l in list(n.inputs[0].links):
                sc.world.node_tree.links.remove(l)
            n.inputs[0].default_value = (0, 0, 0, 1)
    sc.view_settings.exposure = 0
    sc.view_settings.look = "None"
    for name, c, lab, f in recs:
        set_camera(cam, c, S["h"])
        mp = out / "masks" / f"{name}.png"
        render(mp, 1, True)
        a = np.asarray(Image.open(mp).convert("L")).astype(float) / ID_SCALE
        ids = np.rint(a).astype(np.uint8)
        assert np.abs(a - ids).max() < .1 and ids.max() < len(CLASSES), f"bad label values in {name}"
        Image.fromarray(ids).save(mp)
        t = Image.new("L", size, 0)
        d = ImageDraw.Draw(t)
        for s in lab["transitions"]:
            d.line([tuple(p[:2]) for p in s["points"]], fill=1 if s["type"] == "step" else 2, width=3)
        t.save(out / "transitions" / f"{name}.png")
        rec = dict(name=name, scene=P, camera={k: round(v, 4) for k, v in c.items()},
                   intrinsics=dict(fx=f, fy=f, cx=size[0] / 2, cy=size[1] / 2, width=size[0], height=size[1]), **lab)
        (out / "labels" / f"{name}.json").write_text(json.dumps(rec))
    return len(recs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/sim_v2")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--size", type=int, nargs=2, default=(576, 768), metavar=("W", "H"))
    ap.add_argument("--samples", type=int, default=64)
    a = ap.parse_args()
    out = Path(a.out).resolve()
    for d in ("images", "masks", "transitions", "labels"):
        (out / d).mkdir(parents=True, exist_ok=True)
    (out / "classes.json").write_text(json.dumps(dict(masks=CLASSES, transitions=["none", "step", "flush"])))
    t0, n = time.time(), 0
    for s in range(a.start, a.start + a.count):
        n += run_scene(s, out, a.frames, tuple(a.size), a.samples)
        print(f"@@ scene {s} done, {n} frames, {(time.time() - t0) / max(n, 1):.2f} s/frame", flush=True)
