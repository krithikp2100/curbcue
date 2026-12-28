"""Download CC0 photo textures and HDRI skies from polyhaven.com into data/assets (skips files already there)."""
import hashlib, json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path("data/assets")
UA = {"User-Agent": "synthetic-dataset-builder/1.0"}
TEX = {
    "asphalt": "aerial_asphalt_01 asphalt_01 asphalt_02 asphalt_03 asphalt_04 asphalt_05 asphalt_06 asphalt_track clean_asphalt "
               "road_damaged_clean worn_asphalt asphalt_floor asphalt_pit_lane bitumen",
    "concrete": "brushed_concrete brushed_concrete_03 brushed_concrete_2 concrete_floor concrete_floor_01 concrete_floor_worn_001 "
                "concrete_floor_worn_02 cracked_concrete cracked_concrete_02 dirty_concrete granular_concrete rough_concrete "
                "worn_concrete_floor gravel_concrete gravel_concrete_02 concrete_pavement concrete_pavement_02 concrete_pavement_03 garage_floor",
    "paver": "brick_pavement_02 brick_pavement_03 red_brick_pavers concrete_pavers rectangular_paving square_concrete_pavers "
             "herringbone_pavement pavement_02 pavement_04 stone_pavers",
    "grass": "leafy_grass sparse_grass withered_grass forrest_ground_01 aerial_grass_rock grass_path_2 grass_ground",
    "litter": "brown_mud_leaves_01 forest_leaves_02 forest_leaves_03 leaves_forest_ground winter_leaves dry_decay_leaves park_dirt raked_dirt",
    "bark": "bark_brown_01 bark_brown_02 bark_willow bark_platanus",
    "wall": "brick_wall_001 brick_wall_003 brick_wall_006 brick_wall_10 dark_brick_wall exterior_wall_cladding_02 factory_brick brown_brick_02",
}
HDRI = """suburban_garden suburban_parking_area suburban_soccer_park stuttgart_suburbs residential_garden urban_street_01 urban_street_02
urban_street_03 urban_street_04 wide_street_01 wide_street_02 autumn_road autumn_crossing autumn_hockey park_parking learner_park
rural_asphalt_road rural_winter_roadside small_rural_road small_rural_road_02 quadrangle_cloudy quadrangle_sunny red_hill_cloudy
cloudy_vondelpark overcast_industrial_courtyard mall_parking_lot tree_lined_driveway eilenriede_park zwartkops_straight_morning
modern_evening_street german_town_street whipple_creek_regional_park_04 turning_area crosswalk""".split()


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def fetch(job):
    kind, name = job
    try:
        files = json.loads(get(f"https://api.polyhaven.com/files/{name}"))
        want = {"hdr": files["hdri"]["4k"]["hdr"]} if kind == "hdri" else \
               {"diff": files["Diffuse"]["1k"]["jpg"]}
        rec = dict(kind=kind, name=name)
        for k, f in want.items():
            assert f["url"].startswith("https://dl.polyhaven.org/")
            p = OUT / kind / f"{name}_{k}{Path(f['url']).suffix}"
            p.parent.mkdir(parents=True, exist_ok=True)
            if not (p.exists() and hashlib.md5(p.read_bytes()).hexdigest() == f["md5"]):
                b = get(f["url"])
                assert hashlib.md5(b).hexdigest() == f["md5"], "checksum mismatch"
                p.write_bytes(b)
            rec[k] = p.as_posix()
        if kind != "hdri":
            info = json.loads(get(f"https://api.polyhaven.com/info/{name}"))
            rec["size_m"] = info["dimensions"][0] / 1000
            a = (np.asarray(Image.open(rec["diff"]).convert("RGB")) / 255.) ** 2.2
            rec["mean"] = a.mean((0, 1)).tolist()
        return rec
    except Exception as e:
        return f"{kind}/{name}: {type(e).__name__} {e}"


if __name__ == "__main__":
    jobs = [(k, n) for k, v in TEX.items() for n in v.split()] + [("hdri", n) for n in HDRI]
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(fetch, jobs))
    ok = [r for r in res if isinstance(r, dict)]
    print("\n".join(r for r in res if isinstance(r, str)))
    import bpy                                 # reads .hdr; brightness of the upper half, as light on flat ground
    for r in ok:
        if r["kind"] == "hdri":
            im = bpy.data.images.load(str(Path(r["hdr"]).resolve()))
            w, h = im.size
            px = np.empty(w * h * 4, np.float32)
            im.pixels.foreach_get(px)
            up = px.reshape(h, w, 4)[h // 2:, :, :3]
            lum = up @ np.array([.2126, .7152, .0722], np.float32)
            el = (np.arange(h - h // 2) + .5) / (h - h // 2) * np.pi / 2
            wt = np.sin(el) * np.cos(el)
            r["irradiance"] = float((lum.mean(1) * wt).sum() / wt.sum())
            r["rgb"] = ((up.mean(1) * wt[:, None]).sum(0) / wt.sum()).tolist()
            r["peak"] = float(lum.max())
            bpy.data.images.remove(im)
    (OUT / "manifest.json").write_text(json.dumps(ok, indent=1))
    print(len(ok), "assets ready")
