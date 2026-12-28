"""Procedural sidewalk->road dataset generator (Blender / Cycles).

Each scene is a random intersection. Several frames are rendered per scene from a
pedestrian camera approaching the curb. Everything for scene N depends only on N,
so shards can run in parallel:  generate.py --out data/x --start 0 --count 50

World frame: metres, road surface z=0, +y = direction across the cross street.
The near sidewalk block has its road edge at y=0. "v" below = distance from the
road edge into the sidewalk; "u" = arc length along the road edge.
"""
import argparse, json, math, random, time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector
from PIL import Image, ImageDraw

CLASSES = ["other", "sidewalk", "curb", "curb_ramp", "road", "crosswalk", "tactile"]
OTHER, SIDEWALK, CURB, RAMP, ROAD, CROSSWALK, TACTILE = range(7)
ID_SCALE = 30                # class id -> grey level in the label render
FLUSH_MAX = 0.03             # height drop below this counts as a flush (ramp) transition
CURB_W = 0.15
EXT = 45.0                   # block side length
MAX_LABEL_DIST = 20.0


# ---------------------------------------------------------------- materials
class Mats:
    def __init__(self, rng):
        self.rng, self.cls, self.flat = rng, {}, {}

    def make(self, name, cls, col, var=0.15, scale=3.0, bump=0.3, rough=0.9, pattern=None):
        """Noise-textured material in world coordinates. pattern(nt, xyz, color)->color socket."""
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        N, L = nt.nodes.new, nt.links.new
        out, bsdf = N("ShaderNodeOutputMaterial"), N("ShaderNodeBsdfPrincipled")
        L(bsdf.outputs[0], out.inputs["Surface"])
        bsdf.inputs["Roughness"].default_value = rough
        pos = N("ShaderNodeNewGeometry").outputs["Position"]
        big = self.noise(nt, pos, scale * .25, 5)      # stains / patches
        fine = self.noise(nt, pos, scale * 40, 3)      # grain
        f = self.math(nt, "ADD", self.math(nt, "MULTIPLY", big, .7), self.math(nt, "MULTIPLY", fine, .3))
        ramp = N("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = .3, .7
        ramp.color_ramp.elements[0].color = (*[max(0, c * (1 - 2 * var)) for c in col], 1)
        ramp.color_ramp.elements[1].color = (*[min(1, c * (1 + 2 * var)) for c in col], 1)
        L(f, ramp.inputs[0])
        color = ramp.outputs[0]
        if pattern:
            color = pattern(nt, pos, color)
        L(color, bsdf.inputs["Base Color"])
        if bump:
            b = N("ShaderNodeBump")
            b.inputs["Strength"].default_value = bump
            b.inputs["Distance"].default_value = .01
            L(fine, b.inputs["Height"])
            L(b.outputs[0], bsdf.inputs["Normal"])
        self.cls[m.name] = cls
        return m

    @staticmethod
    def noise(nt, vec, scale, detail):
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = scale, detail
        nt.links.new(vec, n.inputs["Vector"])
        return n.outputs[0]

    @staticmethod
    def math(nt, op, a, b=0.0):
        n = nt.nodes.new("ShaderNodeMath")
        n.operation = op
        for i, x in enumerate((a, b)):
            if isinstance(x, (int, float)):
                n.inputs[i].default_value = x
            else:
                nt.links.new(x, n.inputs[i])
        return n.outputs[0]

    @staticmethod
    def mix(nt, fac, a, b):
        n = nt.nodes.new("ShaderNodeMix")
        n.data_type = "RGBA"
        fac_in, a_in, b_in = n.inputs[0], n.inputs[6], n.inputs[7]
        nt.links.new(fac, fac_in)
        for s, x in ((a_in, a), (b_in, b)):
            if isinstance(x, tuple):
                s.default_value = (*x, 1)
            else:
                nt.links.new(x, s)
        return n.outputs[2]

    def joints(self, size, width, offset=0.0, dark=(.08, .08, .075)):
        """Sidewalk slab joints / brick pavers."""
        def f(nt, pos, color):
            b = nt.nodes.new("ShaderNodeTexBrick")
            b.offset = offset
            b.inputs["Scale"].default_value = 1
            b.inputs["Mortar Size"].default_value = width
            b.inputs["Brick Width"].default_value = size[0]
            b.inputs["Row Height"].default_value = size[1]
            nt.links.new(pos, b.inputs["Vector"])
            return self.mix(nt, b.outputs[1], color, dark)
        return f

    def paint(self, axis, center, width, style, period, wear, col=(.8, .8, .77)):
        """Crosswalk markings; axis = coordinate that runs across the crosswalk's width."""
        def f(nt, pos, color):
            sep = nt.nodes.new("ShaderNodeSeparateXYZ")
            nt.links.new(pos, sep.inputs[0])
            t = self.math(nt, "SUBTRACT", sep.outputs[axis], center)
            edge = self.math(nt, "GREATER_THAN", self.math(nt, "ABSOLUTE", t), width / 2 - .3)
            bars = self.math(nt, "LESS_THAN",
                             self.math(nt, "FRACT", self.math(nt, "DIVIDE", self.math(nt, "ADD", t, 100 * period), period)), .5)
            fac = {"lines": edge, "bars": bars, "ladder": self.math(nt, "MAXIMUM", edge, bars)}[style]
            worn = self.math(nt, "GREATER_THAN", self.noise(nt, pos, 7, 8), wear)
            return self.mix(nt, self.math(nt, "MULTIPLY", fac, worn), color, col)
        return f

    def flat_for(self, cls):
        if cls not in self.flat:
            m = bpy.data.materials.new(f"flat{cls}")
            m.use_nodes = True
            nt = m.node_tree
            nt.nodes.clear()
            e, o = nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeOutputMaterial")
            g = cls * ID_SCALE / 255
            e.inputs[0].default_value = (g, g, g, 1)
            nt.links.new(e.outputs[0], o.inputs["Surface"])
            self.flat[cls] = m
        return self.flat[cls]


def add_mesh(name, verts, faces, mats, idx=None, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    for m in mats:
        me.materials.append(m)
    if idx is not None:
        me.polygons.foreach_set("material_index", idx)
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def quad(name, x0, x1, y0, y1, z, mat):
    return add_mesh(name, [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], [(0, 1, 2, 3)], [mat])


def box(name, c, s, mat, rot=0.0, bevel=0.0):
    v = [(sx * s[0] / 2, sy * s[1] / 2, sz * s[2] / 2) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    o = add_mesh(name, v, f, [mat])
    o.location, o.rotation_euler = c, (0, 0, rot)
    if bevel:
        b = o.modifiers.new("b", "BEVEL")
        b.width, b.segments = bevel, 3
    return o


def cyl(name, c, r, h, mat, axis="z", r2=None, rot=0.0, n=20):
    r2 = r if r2 is None else r2
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = [(r * math.cos(t), r * math.sin(t), -h / 2) for t in a] + [(r2 * math.cos(t), r2 * math.sin(t), h / 2) for t in a]
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    o = add_mesh(name, v, f, [mat])
    o.location = c
    o.rotation_euler = (0, math.pi / 2, rot) if axis == "x" else (0, 0, rot)
    return o


def blob(name, c, s, mat, rng, rough=0.0):
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1, location=c)
    o = bpy.context.object
    o.name, o.scale = name, s
    if rough:
        for v in o.data.vertices:
            v.co *= 1 + rng.uniform(-rough, rough)
    o.data.materials.append(mat)
    return o


# ---------------------------------------------------------------- blocks
class Block:
    """Quarter-plane sidewalk block with a rounded corner and curb ramps.
    Local (p,q)>=0; road edge is p=0, q=0. World = origin + (sx*p, sy*q)."""

    def __init__(self, origin, sx, sy, R, h, lip, ramps, ramp_len, flare, verge, mats):
        self.o, self.sx, self.sy, self.R, self.h, self.lip = origin, sx, sy, R, h, lip
        self.ramps, self.L, self.flare = ramps, ramp_len, flare   # ramps: [(u centre, width)]
        self.verge, self.m = verge, mats
        self.depth = min(max(ramp_len, CURB_W + verge) + .02, .9 * R)
        self.arc = R * math.pi / 2

    def u_of_p(self, p):   # u of a point on the q=0 straight
        return self.arc / 2 + (p - self.R)

    def curve(self, u):
        """u=0 at corner middle; returns (point, inward normal)."""
        R, a = self.R, self.arc / 2
        if u < -a:
            return np.array([0, R - (u + a)]), np.array([1., 0])
        if u > a:
            return np.array([R + u - a, 0]), np.array([0, 1.])
        t = math.pi + (u + a) / R
        n = np.array([math.cos(t), math.sin(t)])
        return np.array([R, R]) + R * n, -n

    def drop(self, u):     # 1 inside a ramp, 0 away from it, linear on flares
        return max([0.] + [min(1., max(0., 1 - (abs(u - c) - w / 2) / self.flare)) for c, w in self.ramps])

    def z(self, u, v):
        k = self.drop(u)
        low = self.lip + (self.h - self.lip) * min(1., max(0., (v - CURB_W) / (self.L - CURB_W)))
        return self.h * (1 - k) + low * k

    def world(self, pq, z):
        return (self.o[0] + self.sx * pq[0], self.o[1] + self.sy * pq[1], z)

    def edge_height(self, u):
        return self.z(u, 0)

    def build(self, tactile):
        a = self.arc / 2
        far = EXT - self.R + a
        us = set(np.round(np.arange(-min(far, a + 12), min(far, a + 12), .15), 4)) | {-far, far, -a, a}
        us |= set(np.arange(-far, far, 1.5))
        for c, w in self.ramps:
            us |= {c - w / 2, c + w / 2, c - w / 2 - self.flare, c + w / 2 + self.flare}
        us = sorted(us)
        us = [u for i, u in enumerate(us) if i == 0 or u - us[i - 1] > 1e-4]
        vs = sorted({0., .02, CURB_W, min(CURB_W + .65, self.depth), min(self.L, self.depth), self.depth}
                    | ({CURB_W + self.verge} if self.verge else set()))
        verts, faces, idx = [], [], []
        for u in us:
            p, n = self.curve(u)
            verts.append(self.world(p, -.01))
            for v in vs:
                # slightly rounded curb nose
                verts.append(self.world(p + n * v, self.z(u, v) - (.012 if v == 0 and self.h > .05 else 0) * (1 - self.drop(u))))
        k = len(vs) + 1
        for i in range(len(us) - 1):
            um = (us[i] + us[i + 1]) / 2
            core = any(abs(um - c) < w / 2 for c, w in self.ramps)
            d = self.drop(um)
            for j in range(k - 1):
                faces.append((i * k + j, (i + 1) * k + j, (i + 1) * k + j + 1, i * k + j + 1))
                vm = 0 if j == 0 else (vs[j - 1] + vs[j]) / 2
                if vm < CURB_W:
                    c = 1 if d < .999 else 2
                elif d > 0 and vm < self.L:
                    c = 3 if (core and tactile and vm < CURB_W + .65) else 2
                elif self.verge and vm < CURB_W + self.verge and all(abs(um - c) > w / 2 + 1.2 for c, w in self.ramps):
                    c = 4
                else:
                    c = 0
                idx.append(c)
        inner = [i * k + k - 1 for i in range(len(us))]
        verts.append(self.world((EXT, EXT), self.h))
        faces.append(tuple(inner + [len(verts) - 1]))
        idx.append(0)
        add_mesh("block", verts, faces, [self.m[x] for x in ("walk", "curb", "ramp", "tactile", "grass")], idx)

    def edge_samples(self, step=.1):
        a = self.arc / 2
        out = []
        for u in np.arange(-a - 25, a + 25, step):
            p, n = self.curve(u)
            if max(p) < EXT:
                h = self.edge_height(u)
                out.append((self.world(p + n * .01, h + .005), h))
        return out


# ---------------------------------------------------------------- scene
def build_scene(seed):
    rng = random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    M = Mats(rng)
    U, C = rng.uniform, rng.choice
    P = {"seed": seed}

    P["layout"] = C(["corner", "corner", "corner", "midblock"])
    W, Wp = U(6, 14), U(6, 14)                      # cross street / parallel street widths
    R = U(3, 8)
    h = U(.08, .2)
    ramp_kind = rng.choices(["aligned", "diagonal", "none"], [.62, .15, .23])[0]
    lip = C([0., .005, .01, .02])
    ramp_w, flare = U(1.2, 2.4), U(.3, 1.2)
    L = min(CURB_W + h / U(.07, .11), .85 * R)
    xc = R + U(1.4, 4) if P["layout"] == "corner" else R + U(12, 20)
    marked = rng.random() < .68
    cw_w = U(2, 4)
    verge = U(.6, 1.6) if rng.random() < .35 else 0.
    P.update(cross_width=W, corner_radius=R, curb_height=h, ramp=ramp_kind, crosswalk=marked)

    # ground materials
    g = U(.03, .13)
    asphalt = (g * U(.95, 1.08), g, g * U(.93, 1.05))
    g = U(.22, .5)
    concrete = (g * U(1., 1.1), g, g * U(.82, 1.))
    ras, cas = (asphalt, dict(var=U(.08, .25), scale=U(1.5, 4), bump=U(.3, .9), rough=U(.6, .95))), \
               dict(var=U(.05, .18), scale=U(1, 4), bump=U(.1, .5))
    surface = rng.choices(["slab", "brick", "asphalt", "plain"], [.6, .18, .1, .12])[0]
    if surface == "slab":
        s = U(.9, 2)
        walk = M.make("walk", SIDEWALK, concrete, pattern=M.joints((s, s * U(.8, 1.2)), U(.006, .015)), **cas)
    elif surface == "brick":
        walk = M.make("walk", SIDEWALK, C([(.3, .11, .07), (.25, .2, .17), (.33, .28, .22)]),
                      pattern=M.joints((.2, .1), .006, .5), **cas)
    elif surface == "asphalt":     # hard case: sidewalk looks like the road
        walk = M.make("walk", SIDEWALK, tuple(c * U(.9, 1.5) for c in asphalt), **ras[1])
    else:
        walk = M.make("walk", SIDEWALK, concrete, **cas)
    P["surface"] = surface
    curb_col = tuple(c * U(.8, 1.2) for c in concrete)
    if rng.random() < .1:
        curb_col = C([(.6, .42, .03), (.45, .04, .03)])   # painted curb
    mats = {
        "walk": walk,
        "curb": M.make("curb", CURB, curb_col, **cas),
        "ramp": M.make("ramp", RAMP, tuple(c * U(.85, 1.15) for c in concrete), **cas),
        "tactile": M.make("tactile", TACTILE, C([(.65, .4, .03), (.5, .1, .05), (.3, .3, .28), (.12, .12, .12)]),
                          bump=.2, pattern=M.joints((.06, .06), .012, 0, (.2, .15, .05))),
        "grass": M.make("grass", OTHER, (U(.05, .12), U(.12, .2), .03), var=.35, scale=4, bump=1),
    }
    road = M.make("road", ROAD, ras[0], **ras[1])
    gutter = M.make("gutter", ROAD, tuple(c * .8 for c in concrete), **cas)
    white = M.make("white", ROAD, (.75, .75, .72), var=.12)
    yellow = M.make("yellow", ROAD, (.65, .42, .05), var=.12)
    quad("road", -80, 80, -80, 80, 0, road)

    # four blocks around the intersection
    tact = rng.random() < .65
    has_gutter = rng.random() < .5
    blocks = []
    for ox, oy, sx, sy in ((0, 0, 1, -1), (0, W, 1, 1), (-Wp, 0, -1, -1), (-Wp, W, -1, 1)):
        b = Block((ox, oy), sx, sy, R, h, lip, [], L, flare, verge, mats)
        if ramp_kind == "aligned":
            b.ramps = [(b.u_of_p(xc), ramp_w)]
            if P["layout"] == "corner" and rng.random() < .6 and b.arc + 2 * (xc - R) > ramp_w + 2 * flare + .3:
                b.ramps.append((-b.u_of_p(xc), ramp_w))
        elif ramp_kind == "diagonal":
            b.ramps = [(0., ramp_w)]
        b.build(tact)
        if has_gutter:
            us = np.arange(-b.arc / 2 - 30, b.arc / 2 + 30, .3)
            v, f = [], []
            for i, u in enumerate(us):
                p, n = b.curve(u)
                v += [b.world(p + n * .01, .003), b.world(p - n * .4, .003)]
                if i:
                    f.append((2 * i - 2, 2 * i - 1, 2 * i + 1, 2 * i))
            add_mesh("gutter", v, f, [gutter])
        blocks.append(b)

    # markings
    style, per, wear = C(["lines", "bars", "bars", "ladder"]), U(.8, 1.3), U(.25, .52)
    if marked:
        m = M.make("cw", CROSSWALK, ras[0], pattern=M.paint(0, xc, cw_w, style, per, wear), **ras[1])
        quad("cw", xc - cw_w / 2, xc + cw_w / 2, .42 if has_gutter else .02, W - (.42 if has_gutter else .02), .005, m)
        if P["layout"] == "corner" and rng.random() < .6:
            m = M.make("cw2", CROSSWALK, ras[0], pattern=M.paint(1, -xc, cw_w, style, per, wear), **ras[1])
            quad("cw2", -Wp + .02, -.02, -xc - cw_w / 2, -xc + cw_w / 2, .005, m)
    if rng.random() < .7:
        lane = C([white, yellow])
        clear = xc + cw_w / 2 + 1.2 if P["layout"] == "corner" else R + 1
        for d in (-.12, .12):
            quad("l", clear if P["layout"] == "corner" else xc + cw_w, 60, W / 2 + d - .05, W / 2 + d + .05, .003, lane)
            quad("l", -Wp / 2 + d - .05, -Wp / 2 + d + .05, -60, -clear, .003, lane)
        if marked:
            quad("stop", xc + cw_w / 2 + .8, xc + cw_w / 2 + 1.2, W / 2 + .3, W - .4, .003, white)

    # distractors on the sidewalk: manholes, dark patches, puddle-like stains
    for _ in range(rng.randint(0, 3)):
        px, py = xc + U(-1.5, 1.5), -U(L + .8, 9)
        mm = M.make("patch", SIDEWALK, C([(.05, .05, .05), (.12, .11, .1), (.35, .33, .3)]), rough=U(.2, .9))
        if rng.random() < .5:
            cyl("manhole", (px, py, h), .33, .006, mm, n=32)
        else:
            quad("patch", px - U(.2, .8), px + U(.2, .8), py - U(.2, .8), py + U(.2, .8), h + .003, mm)

    # buildings / lawns
    urban = rng.random() < .55
    P["setting"] = "urban" if urban else "residential"
    for b in blocks:
        s0 = xc + ramp_w / 2 + U(.8, 2.5)
        bc = M.make("bld", OTHER, C([(.35, .15, .1), (.45, .42, .36), (.2, .2, .22), (.6, .56, .5)]), var=.1,
                    pattern=M.joints((U(.25, 2), U(.1, 1)), .01, .5))
        glass = M.make("glass", OTHER, (.04, .06, .08), rough=.1, bump=0)
        spans = [(s0, s0 + U(8, 18))]
        if P["layout"] == "midblock":
            spans.append((R + 3, xc - ramp_w / 2 - 1.5))
        for p0, p1 in spans:
            if p1 - p0 < 2:
                continue
            q0 = U(3, 5) + (0 if urban else 5)
            H = U(6, 25) if urban else U(4, 8)
            pc, qc, D = (p0 + p1) / 2, q0 + 10, 20
            cx, cy, _ = b.world((pc, qc), 0)
            box("bld", (cx, cy, h + H / 2), (p1 - p0, D, H), bc)
            for fl in range(int(H // 3)):
                for wx in np.arange(p0 + 1, p1 - 1.2, 2.2):
                    x, y, _ = b.world((wx + .6, q0), 0)
                    box("win", (x, y, h + 1.6 + fl * 3), (1.2, .06, 1.5), glass)
                    for side in (0, 1):
                        x, y, _ = b.world((p0 if side == 0 else p1, q0 + 1 + (wx - p0) * 1.4), 0)
                        box("win", (x, y, h + 1.6 + fl * 3), (.06, 1.2, 1.5), glass)
            if not urban:
                a_, b_ = b.world((p0, 2.6 + verge), 0), b.world((EXT if p0 == s0 else p1, EXT), 0)
                quad("lawn", *sorted((a_[0], b_[0])), *sorted((a_[1], b_[1])), h + .012, mats["grass"])

    # vegetation, street furniture, cars, people; keep the walking corridor mostly open
    metal = M.make("metal", OTHER, C([(.05, .05, .05), (.3, .3, .3), (.05, .1, .06)]), rough=.4, bump=0)
    bark = M.make("bark", OTHER, (.1, .06, .04), scale=8, bump=1)
    leaf = M.make("leaf", OTHER, C([(.05, .12, .02), (.1, .16, .03), (.25, .12, .02)]), var=.4, scale=6, bump=1)

    def free_spot(b):
        for _ in range(20):
            p, q = (U(.5, 1.1), U(R, 25)) if rng.random() < .5 else (U(R, 25), U(.5, 1.1))
            if abs(p - xc) > 1.7 and abs(q - xc) > 1.7:
                return b.world((p, q), h)
        return None

    for b in blocks:
        for _ in range(rng.randint(1, 5)):
            s = free_spot(b)
            if not s:
                continue
            x, y, z = s
            kind = C(["tree", "tree", "pole", "sign", "bin", "hydrant"])
            if kind == "tree":
                th = U(2.2, 4)
                cyl("trunk", (x, y, z + th / 2), U(.08, .2), th, bark)
                for _ in range(3):
                    r = U(.8, 1.7)
                    blob("leaf", (x + U(-.7, .7), y + U(-.7, .7), z + th + U(0, 1.3)), (r, r, r * .8), leaf, rng, .16)
            elif kind == "pole":
                cyl("pole", (x, y, z + 3.5), .09, 7, metal)
            elif kind == "sign":
                cyl("post", (x, y, z + 1.2), .03, 2.4, metal)
                box("sign", (x, y, z + 2.3), (.6, .03, .6), M.make("sg", OTHER, C([(.6, .03, .03), (.7, .7, .7), (.03, .2, .5)]), bump=0), U(0, 3))
            elif kind == "bin":
                cyl("bin", (x, y, z + .5), .28, 1, metal, r2=.33)
            else:
                red = M.make("hyd", OTHER, C([(.5, .04, .03), (.6, .45, .05)]), rough=.5)
                cyl("hyd", (x, y, z + .33), .12, .66, red)
                cyl("hyd", (x, y, z + .45), .07, .4, red, axis="x")

    rubber = M.make("rubber", OTHER, (.02, .02, .02), bump=0)

    def car(x, y, along_x):
        paint = M.make("car", OTHER, C([(.6, .6, .6), (.03, .03, .03), (.4, .03, .03), (.04, .08, .3), (.75, .75, .73)]), var=.02, rough=.25, bump=0)
        glass = M.make("cg", OTHER, (.02, .03, .03), rough=.05, bump=0)
        a = 0 if along_x else math.pi / 2
        lx, ly, tall = U(4.1, 5), U(1.7, 1.95), U(.5, .8)
        ca, sa = math.cos(a), math.sin(a)
        box("car", (x, y, .62), (lx, ly, .72), paint, a, .16)
        box("cab", (x - .2 * ca, y - .2 * sa, .95 + tall / 2), (lx * .55, ly * .86, tall), glass, a, .2)
        box("roof", (x - .2 * ca, y - .2 * sa, .97 + tall), (lx * .45, ly * .8, .06), paint, a, .02)
        for i in (-1, 1):
            for j in (-1, 1):
                dx, dy = i * lx * .31, j * (ly / 2 - .1)
                cyl("wh", (x + dx * ca - dy * sa, y + dx * sa + dy * ca, .32), .32, .22, rubber, axis="x", rot=a + math.pi / 2)

    keep = xc + cw_w / 2 + 3.5
    for y in (1.25, W - 1.25):
        x = keep + U(0, 4)
        while x < 40:
            if rng.random() < .4:
                car(x, y, True)
            x += U(5.8, 8)
    for x in (-1.25, -Wp + 1.25):
        y = -max(keep, R + 3.5) - U(0, 4)
        while y > -35:
            if rng.random() < .4:
                car(x, y, False)
            y -= U(5.8, 8)
    if rng.random() < .3:
        car(U(-Wp, xc + 5), W * C([.3, .7]), True)

    for _ in range(rng.choices([0, 1, 2, 4], [.4, .25, .2, .15])[0]):
        x, y = xc + U(-2.5, 2.5), C([-U(2, 14), U(1, W - 1), W + U(1, 5)])
        z = 0 if 0 < y < W else h
        top = M.make("cl", OTHER, tuple(U(.02, .5) for _ in range(3)))
        leg = M.make("lg", OTHER, C([(.02, .03, .08), (.03, .03, .03), (.25, .2, .13)]))
        skin = M.make("sk", OTHER, C([(.5, .3, .2), (.2, .1, .06), (.65, .45, .33)]), bump=0)
        for s_, st in ((-1, .16), (1, -.16)):
            cyl("leg", (x + s_ * .1, y + st, z + .42), .06, .84, leg, r2=.09)
            blob("arm", (x + s_ * .27, y - st * .5, z + 1.12), (.06, .08, .33), top, rng)
        blob("torso", (x, y, z + 1.13), (.23, .15, .36), top, rng)
        blob("head", (x, y, z + 1.63), (.1, .12, .14), skin, rng)

    # light
    world = bpy.data.worlds.new("w")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg, wo = nt.nodes.new("ShaderNodeBackground"), nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs[0], wo.inputs["Surface"])
    light = rng.choices(["sun", "overcast", "dusk"], [.6, .28, .12])[0]
    P["lighting"] = light
    sky = {"sun": (.35, .55, .95), "overcast": (.75, .8, .85), "dusk": (.3, .27, .4)}[light]
    clouds = Mats.noise(nt, nt.nodes.new("ShaderNodeTexCoord").outputs["Generated"], U(2, 5), 8)
    nt.links.new(Mats.mix(nt, clouds, sky, (.9, .9, .92) if light != "dusk" else (.5, .35, .3)), bg.inputs[0])
    bg.inputs[1].default_value = {"sun": U(.35, .7), "overcast": U(.8, 1.4), "dusk": U(.08, .25)}[light]
    if light != "overcast":
        sun = bpy.data.lights.new("sun", "SUN")
        sun.energy = U(5, 10) if light == "sun" else U(.1, .4)
        sun.angle = math.radians(U(.5, 3))
        el = U(12, 70) if light == "sun" else U(4, 12)
        sun.color = (1, .78 + .2 * el / 70, .6 + .35 * el / 70)
        so = bpy.data.objects.new("sun", sun)
        so.rotation_euler = (math.radians(90 - el), 0, U(0, 2 * math.pi))
        bpy.context.scene.collection.objects.link(so)
    if light == "dusk":
        for x, y in ((-.5, -.5), (xc + 6, -.6), (xc + 2, W + 1)):
            l = bpy.data.lights.new("lamp", "POINT")
            l.energy, l.color, l.shadow_soft_size = U(150, 500), (1, .8, .55), .15
            o = bpy.data.objects.new("lamp", l)
            o.location = (x, y, 5.5)
            bpy.context.scene.collection.objects.link(o)
    return rng, M, P, blocks, dict(xc=xc, h=h, W=W)


# ---------------------------------------------------------------- camera + labels
def sample_cameras(rng, n, S):
    """One simulated walker per scene: fixed rig, several distances to the curb."""
    U = rng.uniform
    height, pitch, fov = U(1.1, 1.7), U(8, 45), U(55, 78)
    away = rng.random() < .1            # walking away from the crossing: nothing ahead to detect
    cams = []
    for i in range(n):
        lo, hi = [(.15, 1.2), (1.2, 3), (3, 6), (6, 12)][i % 4]
        cams.append(dict(height=height, pitch=pitch + rng.gauss(0, 2.5), roll=rng.gauss(0, 2.5), vfov=fov,
                         x=S["xc"] + U(-.8, .8), y=-U(lo, hi),
                         yaw=rng.gauss(180 if away else 0, 9)))
    return cams


def ray_edge(pos, d, blocks):
    """Ground distance along heading d to the first road edge (2D), with its height drop."""
    best = None
    for b in blocks:
        s = b.edge_samples(.1)
        a = np.array([q[0][:2] for q in s])
        e, w = a[1:] - a[:-1], a[:-1] - pos
        den = d[0] * e[:, 1] - d[1] * e[:, 0]
        ok = np.abs(den) > 1e-9
        t = np.where(ok, (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / np.where(ok, den, 1), -1)
        k = np.where(ok, (w[:, 0] * d[1] - w[:, 1] * d[0]) / np.where(ok, den, 1), -1)
        for i in np.where((t > 0) & (k >= 0) & (k <= 1))[0]:
            if best is None or t[i] < best[0]:
                best = (float(t[i]), s[i][1], s[i][0])
    return best


def label_frame(cam, c, blocks, size):
    scene, dg = bpy.context.scene, bpy.context.evaluated_depsgraph_get()
    w, hgt = size
    f = hgt / 2 / math.tan(math.radians(c["vfov"]) / 2)
    inv, eye = cam.matrix_world.inverted(), cam.matrix_world.translation

    def project(p):
        q = inv @ Vector(p)
        return None if q.z > -.05 else (w / 2 + f * q.x / -q.z, hgt / 2 - f * q.y / -q.z)

    def visible(p):
        uv = project(p)
        if not uv or not (0 <= uv[0] < w and 0 <= uv[1] < hgt):
            return None
        d = Vector(p) - eye
        hit, loc, *_ = scene.ray_cast(dg, eye, d.normalized())
        return uv if not hit or (loc - eye).length > d.length - .1 else None

    pos = np.array([c["x"], c["y"]])
    yaw = math.radians(c["yaw"])
    heading = np.array([-math.sin(yaw), math.cos(yaw)])
    segs, cur = [], None
    for b in blocks:
        cur = None
        for p, h in b.edge_samples():
            gd = float(np.hypot(p[0] - pos[0], p[1] - pos[1]))
            uv = visible(p) if gd < MAX_LABEL_DIST else None
            if uv is None:
                cur = None
                continue
            kind = "flush" if h < FLUSH_MAX else "step"
            if cur is None or cur["type"] != kind:
                cur = dict(type=kind, points=[])
                segs.append(cur)
            cur["points"].append([round(uv[0], 1), round(uv[1], 1), round(gd, 3), round(h, 3)])
    segs = [s for s in segs if len(s["points"]) > 1]
    ahead = ray_edge(pos, heading, blocks)
    lab = dict(distance_ahead_m=None, ahead_type=None, ahead_px=None, ahead_visible=False, ahead_drop_m=None)
    if ahead and ahead[0] < MAX_LABEL_DIST:
        px = project(ahead[2])
        inside = px and 0 <= px[0] < w and 0 <= px[1] < hgt
        lab = dict(distance_ahead_m=round(ahead[0], 3), ahead_type="flush" if ahead[1] < FLUSH_MAX else "step",
                   ahead_px=[round(v, 1) for v in px] if inside else None,
                   ahead_visible=visible(ahead[2]) is not None, ahead_drop_m=round(ahead[1], 3))
    near = min(float(np.hypot(p[0] - pos[0], p[1] - pos[1])) for p, _ in blocks[0].edge_samples())
    return dict(**lab, nearest_edge_m=round(near, 3), transitions=segs), f


def set_camera(cam, c, h):
    cam.data.sensor_fit = "VERTICAL"
    cam.data.angle = math.radians(c["vfov"])
    cam.data.clip_start = .02
    R = (Matrix.Rotation(math.radians(c["yaw"]), 4, "Z") @ Matrix.Rotation(math.radians(90 - c["pitch"]), 4, "X")
         @ Matrix.Rotation(math.radians(c["roll"]), 4, "Z"))
    cam.matrix_world = Matrix.Translation((c["x"], c["y"], c["ground_z"] + c["height"])) @ R
    bpy.context.view_layer.update()


def render(path, samples, flat):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    s.cycles.device = "GPU"
    s.cycles.samples = 1 if flat else samples
    s.cycles.use_adaptive_sampling = not flat
    s.cycles.max_bounces = 4
    s.cycles.use_denoising = not flat
    s.cycles.denoising_use_gpu = True
    s.cycles.pixel_filter_type = "BOX" if flat else "BLACKMAN_HARRIS"
    s.cycles.filter_width = .01 if flat else 1.5
    s.view_settings.view_transform = "Raw" if flat else "AgX"
    s.render.dither_intensity = 0 if flat else 1
    im = s.render.image_settings
    im.file_format = "PNG" if flat else "JPEG"
    im.color_mode = "BW" if flat else "RGB"
    if not flat:
        im.quality = 92
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def run_scene(seed, out, frames, size, samples):
    rng, M, P, blocks, S = build_scene(seed)
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.view_settings.exposure = {"sun": -.2, "overcast": .3, "dusk": 1.8}[P["lighting"]] + rng.uniform(-.5, .5)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    dg = bpy.context.evaluated_depsgraph_get()
    recs = []
    for i, c in enumerate(sample_cameras(rng, frames, S)):
        b = blocks[0]      # stand on the ground actually underfoot (ramp or sidewalk)
        c["ground_z"] = b.z(b.u_of_p(c["x"]), -c["y"])
        set_camera(cam, c, S["h"])
        # skip views blocked by something right in front of the lens
        eye, fwd = cam.matrix_world.translation, cam.matrix_world.to_quaternion() @ Vector((0, 0, -1))
        hit, loc, *_ = scene.ray_cast(dg, eye, fwd)
        if hit and (loc - eye).length < .6:
            continue
        name = f"{seed:06d}_{i:02d}"
        lab, f = label_frame(cam, c, blocks, size)
        render(out / "images" / f"{name}.jpg", samples, False)
        recs.append((name, c, lab, f))
    for ob in scene.objects:          # swap to flat class colours for exact masks
        if ob.type == "MESH":
            for slot in ob.material_slots:
                slot.material = M.flat_for(M.cls[slot.material.name])
    for n in scene.world.node_tree.nodes:
        if n.type == "BACKGROUND":
            for l in list(n.inputs[0].links):
                scene.world.node_tree.links.remove(l)
            n.inputs[0].default_value = (0, 0, 0, 1)
    scene.view_settings.exposure = 0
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
    ap.add_argument("--out", default="data/sim")
    ap.add_argument("--start", type=int, default=0, help="first scene seed")
    ap.add_argument("--count", type=int, default=10, help="number of scenes")
    ap.add_argument("--frames", type=int, default=4, help="frames per scene")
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
