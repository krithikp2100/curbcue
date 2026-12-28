"""Contact sheet: image | class mask + transition line. Red=step, cyan=flush, yellow dot=point ahead."""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

root, dst = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
PAL = np.array([[40, 40, 40], [120, 180, 120], [255, 60, 60], [255, 170, 40], [90, 90, 160], [230, 230, 230], [255, 255, 0]], np.uint8)
fs = sorted((root / "labels").glob("*.json"))
fs = [fs[i] for i in np.linspace(0, len(fs) - 1, min(n, len(fs))).astype(int)]
cols, w, h = 6, 270, 360
sheet = Image.new("RGB", (cols * w, -(-len(fs) // (cols // 2)) * h))
for i, f in enumerate(fs):
    r = json.loads(f.read_text())
    im = Image.open(root / "images" / f"{r['name']}.jpg")
    m = Image.fromarray(PAL[np.asarray(Image.open(root / "masks" / f"{r['name']}.png"))])
    im = im.convert("RGB")
    d = ImageDraw.Draw(im)
    for s in r["transitions"]:
        d.line([tuple(p[:2]) for p in s["points"]], fill=(255, 0, 0) if s["type"] == "step" else (0, 255, 255), width=4)
    if r["ahead_px"]:
        x, y = r["ahead_px"]
        d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=(255, 255, 0))
    d.rectangle([0, 0, 330, 34], fill=(0, 0, 0))
    d.text((5, 3), f"{r['name']} {r['distance_ahead_m']}m {r['ahead_type']} vis={r['ahead_visible']}", fill=(255, 255, 255), font_size=20)
    for k, a in enumerate((im, m)):
        sheet.paste(a.resize((w, h)), ((i % (cols // 2) * 2 + k) * w, i // (cols // 2) * h))
sheet.save(dst)
