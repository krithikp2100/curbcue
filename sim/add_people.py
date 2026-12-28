"""Render 3D people standing at the curb into the photos of a walk, to test estimate.py --pedestrians.

    python sim/add_people.py data/corner_I                  # one person, a group of 5 and a crowd of 26
    python sim/add_people.py data/corner_* --people crowd

Writes data/people/<front|group|crowd>/<walk>/ with smaller copies of the photos and the same measurements.csv.
People keep their places at the curb while the camera approaches. The curb is placed where it is seen in each photo. Once
it is below the view, the measured distance is used if a photo is marked is_curb_line = yes, otherwise the clear-view
tracker's, which can be several tenths of a metre off. The photo at the curb (the marked one, or else the last) gets no
people: the camera has passed them.
Needs an NVIDIA RTX GPU, and sim/fetch_assets.py run once (for the sky that lights the people).
"""
import argparse, json, math, random, shutil, sys, tempfile
from pathlib import Path

import bpy
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from estimate import curb_line, load_net, load_walk, look
from generate import OTHER, ROAD, Mats, add_mesh, blob, box, quad, render, set_camera
from model import H, W, read_ahead
from pedestrians import GRID, road_bottom, visible_edge
from tracker import EdgeTracker

SKY = "overcast_industrial_courtyard"
START = 10.                     # the curb's position along the walk in the 3D scene, metres
SPOTS = dict(front=[(0, -.5)],  # (metres to the side, metres past the curb)
             group=[(-1.25, -.5), (-.62, -.6), (0, -.45), (.6, -.55), (1.2, -.5)])


def crowd(slope):
    """26 people in three rows that follow the direction of the curb."""
    rows, out = ((-.38, 0), (-.68, .2), (-.98, .4)), []
    for past, shift in rows:
        for i in range(-7, 8):
            x = i * .44 + shift * .55
            if abs(x) <= 1.9:
                out.append((round(x, 2), round(past + slope * x, 2)))
    return out


def find_curb(net, device, folder, rows):
    """-> photo, pose and distance to the curb for every row, and how much the curb runs forward per metre to the right."""
    line, at = curb_line(rows), [float(r["distance_from_first_m"]) for r in rows]
    truth = None if line is None else [at[line] - x for x in at]
    trk, shots, best = EdgeTracker(float(rows[0]["camera_height"])), [], None
    for i, r in enumerate(rows):
        im, surface, edge, pose = look(net, device, folder, r)
        state, dist, blind = read_ahead(surface, edge, *pose)
        o = trk.update(float(r["distance_m"]) if i else 0., state, dist, blind)
        d = dist if state == "ahead" else truth[i] if truth else o.distance      # seen, else measured, else remembered
        shots.append((im, pose, d))
        if d is not None and d > 1.9 and (best is None or abs(d - 5) < abs(best[0] - 5)):
            best = d, visible_edge(*road_bottom(surface), np.zeros((H, W), bool), *pose)
    slope = 0.
    if best:
        k = np.isfinite(best[1]) & (np.abs(GRID) < 2.2)
        if k.sum() > 5:
            slope = float(np.clip(np.polyfit(GRID[k], best[1][k], 1)[0], -.6, .6))
    return shots, slope


# ---------------------------------------------------------------- people
def loft(name, rings, mat, n=20):
    """Smooth tube through rings of (x, y, z, x radius, y radius)."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    v = [(x + rx * math.cos(t), y + ry * math.sin(t), z) for x, y, z, rx, ry in rings for t in a]
    f = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(rings) - 1) for j in range(n)]
    f += [tuple(range(n))[::-1], tuple(range((len(rings) - 1) * n, len(rings) * n))]
    o = add_mesh(name, v, f, [mat], smooth=True)
    m = o.modifiers.new("s", "SUBSURF")
    m.levels = m.render_levels = 1
    return o


def figure(M, q):
    """One standing person, facing the road. q: random source for build, clothes and pose."""
    U, C = q.uniform, q.choice
    top = M.make("cl", OTHER, C([(.03, .03, .035), (.02, .04, .12), (.3, .3, .3), (.35, .05, .04), (.08, .14, .07), (.55, .53, .48), (.05, .2, .35)]), var=.08, bump=.1)
    leg = M.make("lg", OTHER, C([(.02, .03, .08), (.02, .02, .022), (.25, .2, .13), (.06, .09, .18)]), var=.1, bump=.1)
    skin = M.make("sk", OTHER, C([(.5, .3, .2), (.12, .06, .04), (.6, .4, .3)]), var=.03, bump=0, rough=.6)
    hair = M.make("hr", OTHER, C([(.01, .008, .006), (.06, .03, .015), (.25, .16, .07)]), var=.1)
    shoe = M.make("sh", OTHER, C([(.02, .02, .02), (.6, .6, .6), (.15, .08, .04)]), var=.03, bump=0)
    w, st, obs = U(.95, 1.15), U(0, .05), []
    for s in (-1, 1):
        dy = s * st
        obs += [loft("leg", [(s * .105 * w, dy, .06, .05, .055), (s * .105 * w, dy, .12, .055, .06), (s * .1 * w, dy * .85, .3, .065, .072),
                             (s * .1 * w, dy * .6, .48, .068, .075), (s * .095 * w, dy * .35, .7, .085 * w, .095), (s * .085 * w, 0, .92, .095 * w, .12)], leg)]
        obs += [blob("shoe", (s * .11 * w, dy + .05, .045), (.05, .14, .05), shoe, q)]
        obs += [loft("arm", [(s * .27 * w, -dy * .8 + .02, .78, .04, .045), (s * .275 * w, -dy * .5, 1., .045, .05), (s * .26 * w, -dy * .2, 1.2, .052, .06),
                             (s * .215 * w, 0, 1.4, .06, .07), (s * .17 * w, 0, 1.45, .03, .04)], top),
                blob("hand", (s * .27 * w, -dy * .85 + .02, .73), (.035, .045, .08), skin, q)]
    obs += [loft("torso", [(0, 0, .84, .17 * w, .125), (0, 0, .95, .18 * w, .13), (0, 0, 1.1, .165 * w, .12), (0, 0, 1.28, .19 * w, .13),
                           (0, 0, 1.4, .195 * w, .115), (0, 0, 1.47, .12 * w, .08), (0, 0, 1.5, .06, .06)], top),
            loft("neck", [(0, 0, 1.46, .055, .06), (0, .01, 1.58, .05, .055)], skin),
            blob("head", (0, .015, 1.65), (.078, .098, .118), skin, q), blob("hair", (0, -.008, 1.672), (.086, .1, .112), hair, q)]
    if q.random() < .35:
        obs += [box("pack", (0, -.2, 1.2), (.3, .16, .42), M.make("bp", OTHER, C([(.03, .03, .03), (.3, .04, .04), (.04, .1, .2)]), var=.05), bevel=.06)]
    e = bpy.data.objects.new("person", None)
    bpy.context.scene.collection.objects.link(e)
    for o in obs:
        o.parent = e
    e.scale = (q.uniform(.9, 1.06),) * 3
    return e, obs


def new_scene(tmp):
    """Empty scene lit by the sky, with an invisible ground that only catches shadows. -> materials, camera"""
    sky = next((a for a in json.loads(Path("data/assets/manifest.json").read_text()) if a["name"] == SKY), None)
    if sky is None:
        raise SystemExit(f"{SKY} is missing from data/assets: run sim/fetch_assets.py")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc, M = bpy.context.scene, Mats(random.Random(1))
    w = sc.world = bpy.data.worlds.new("w")
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    env, bg, out = (nt.nodes.new(k) for k in ("ShaderNodeTexEnvironment", "ShaderNodeBackground", "ShaderNodeOutputWorld"))
    env.image = bpy.data.images.load(str(Path(sky["hdr"]).resolve()))
    bg.inputs[1].default_value = 1 / sky["irradiance"]
    nt.links.new(env.outputs[0], bg.inputs[0])
    nt.links.new(bg.outputs[0], out.inputs[0])
    quad("ground", -60, 60, -60, 60, 0, M.make("gr", ROAD, (.3, .3, .3), bump=0)).is_shadow_catcher = True
    cam = sc.camera = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    sc.collection.objects.link(cam)
    sc.render.resolution_x, sc.render.resolution_y, sc.render.film_transparent = 768, 1024, True
    render(tmp / "setup.jpg", 1, False)             # sets the shared render options
    sc.cycles.samples = 48
    sc.view_settings.look, sc.view_settings.exposure = "AgX - Medium High Contrast", .35
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGBA"
    return M, cam


def shrink(im):
    """Same field of view, just large enough to cover 768 x 1024; even margins, so the centre crop stays exact."""
    s = max(768 / im.width, 1024 / im.height)
    return im.resize(tuple(n + 2 * round((k * s - n) / 2) for k, n in zip(im.size, (768, 1024))), Image.LANCZOS).convert("RGBA")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("walks", nargs="+", type=Path)
    ap.add_argument("--people", nargs="+", choices=["front", "group", "crowd"], default=["front", "group", "crowd"])
    ap.add_argument("--out", type=Path, default=Path("data/people"))
    a = ap.parse_args()
    if not Path("data/assets/manifest.json").exists():
        raise SystemExit("data/assets is missing: run sim/fetch_assets.py from the project folder first")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = load_net(device)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for folder in a.walks:
            rows = load_walk(folder)
            marked = [i for i, r in enumerate(rows) if (r.get("is_curb_line") or "").strip().lower() == "yes"]
            last = marked[0] if marked else len(rows) - 1               # the photo at the curb
            shots, slope = find_curb(net, device, folder, rows)
            for kind in a.people:
                M, cam = new_scene(tmp)
                people = []
                for k, (x, past) in enumerate(crowd(slope) if kind == "crowd" else SPOTS[kind]):
                    q = random.Random(f"{folder.name}{k if kind != 'front' else 2}")
                    e, parts = figure(M, q)
                    e.location, e.rotation_euler = (x, START + past, 0), (0, 0, q.uniform(-.35, .35))
                    people.append((e, parts))
                out, n = a.out / kind / folder.name, 0
                out.mkdir(parents=True, exist_ok=True)
                for i, (r, (im, (height, tilt, focal), d)) in enumerate(zip(rows, shots)):
                    im = shrink(im)
                    shown = 0
                    if d is not None and i < last:
                        for e, parts in people:
                            hide = e.location.y - (START - d) < .8          # beside or behind the camera
                            shown += not hide
                            for o in parts:
                                o.hide_render = hide
                    if shown:
                        set_camera(cam, dict(x=0, y=START - d, yaw=0, roll=0, pitch=tilt, height=height, ground_z=0,
                                             vfov=math.degrees(2 * math.atan(H / 2 / focal))), 0)
                        bpy.context.scene.render.filepath = str(tmp / "people.png")
                        bpy.ops.render.render(write_still=True)
                        im.alpha_composite(Image.open(tmp / "people.png").convert("RGBA"), ((im.width - 768) // 2, (im.height - 1024) // 2))
                        n += 1
                    im.convert("RGB").save(out / r["file"], quality=95)
                shutil.copy(folder / "measurements.csv", out)
                print(f"@@ {out}: people in {n} of {len(rows)} photos", flush=True)


if __name__ == "__main__":
    main()
