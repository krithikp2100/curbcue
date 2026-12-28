"""Train the network on scenes made by sim/generate_v2.py. Needs an NVIDIA GPU.
    python train.py --train data/sim_v2/train --val data/sim_v2/val --out runs/new
Saves the best epoch to <out>/best.pt. Copy it to weights/best.pt to use it."""
import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from model import H, SURFACES, W, Net


def load_split(roots):
    """All frames in memory as uint8: images (N,3,H,W), surfaces (N,H,W), edges (N,H,W)."""
    files = [f for r in roots for f in sorted((Path(r) / "labels").glob("*.json"))]
    if not files:
        raise SystemExit(f"no labels found in {', '.join(map(str, roots))}")

    def one(f):
        r, root = json.loads(f.read_text()), f.parent.parent
        im = Image.open(root / "images" / f"{r['name']}.jpg").convert("RGB").resize((W, H), Image.BILINEAR)
        m = Image.open(root / "masks" / f"{r['name']}.png").resize((W, H), Image.NEAREST)
        s = W / r["intrinsics"]["width"]
        t = Image.new("L", (W, H))         # redrawn at network size so the line keeps its width
        d = ImageDraw.Draw(t)
        for seg in r["transitions"]:
            d.line([(p[0] * s, p[1] * s) for p in seg["points"]], fill=1 if seg["type"] == "step" else 2, width=3)
        return np.array(im).transpose(2, 0, 1), np.array(m), np.array(t)

    with ThreadPoolExecutor(8) as ex:
        a = list(ex.map(one, files))
    return [torch.from_numpy(np.stack([x[i] for x in a])) for i in range(3)]


ap = argparse.ArgumentParser()
ap.add_argument("--train", nargs="+", required=True)
ap.add_argument("--val", nargs="+", required=True)
ap.add_argument("--out", default="runs/new")
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-3)
a = ap.parse_args()
torch.manual_seed(0)
dev = "cuda"
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
Xt, St, Tt = load_split(a.train)
Xv, Sv, Tv = load_split(a.val)
print(f"train {len(Xt)} val {len(Xv)} loaded in {time.time() - t0:.0f}s", flush=True)
Xt, St, Tt, Xv, Sv, Tv = [x.to(dev) for x in (Xt, St, Tt, Xv, Sv, Tv)]


def augment(x, s, t):
    """Strong, because the target is real photos: geometry, colour, blur, noise, shadows."""
    n = len(x)
    r = lambda lo, hi, *sh: torch.empty(n, *sh, device=dev).uniform_(lo, hi)
    z, th, fl = r(.6, 1.1), r(-.12, .12), (r(0, 1) < .5).float() * -2 + 1
    A = torch.stack([torch.stack([z * th.cos() * fl, -z * th.sin() * H / W, r(-.25, .25)], 1),
                     torch.stack([z * th.sin() * fl * W / H, z * th.cos(), r(-.25, .25)], 1)], 1)
    g = F.affine_grid(A, (n, 1, H, W), align_corners=False)
    x = F.grid_sample(x.float() / 255, g, padding_mode="reflection", align_corners=False)
    y = F.grid_sample(torch.stack([s, t], 1).float(), g, mode="nearest", padding_mode="reflection", align_corners=False)
    x = x * r(.8, 1.2, 3, 1, 1)
    x = (x - .5) * r(.6, 1.5, 1, 1, 1) + .5 + r(-.2, .2, 1, 1, 1)
    grey = x.mean(1, keepdim=True)
    x = (grey + (x - grey) * r(0, 1.6, 1, 1, 1)).clamp(1e-3, 1) ** r(.6, 1.6, 1, 1, 1)
    shade = F.interpolate(r(.45, 1.25, 1, 5, 4), size=(H, W), mode="bicubic").clamp(.3, 1.4)
    x = torch.where(r(0, 1, 1, 1, 1) < .4, x * shade, x)
    low = F.interpolate(F.interpolate(x, scale_factor=.4, mode="area"), size=(H, W), mode="bilinear")
    x = torch.where(r(0, 1, 1, 1, 1) < .3, low, x)
    x = (x + torch.randn_like(x) * r(0, .07, 1, 1, 1)).clamp(0, 1)
    return x, y[:, 0].long(), y[:, 1].long()


ws = torch.tensor([.5, 1, 3, 2, 1, 1, 3], device=dev)
wt = torch.tensor([1., 8, 8], device=dev)


def loss_fn(ps, pt, s, t):
    q, oh = pt.softmax(1)[:, 1:], F.one_hot(t, 3).permute(0, 3, 1, 2)[:, 1:].float()
    dice = 1 - (2 * (q * oh).sum((0, 2, 3)) + 1) / (q.sum((0, 2, 3)) + oh.sum((0, 2, 3)) + 1)
    return F.cross_entropy(ps, s, ws) + F.cross_entropy(pt, t, wt) + dice.mean()


@torch.no_grad()
def validate(net):
    net.eval()
    I = U = torch.zeros(len(SURFACES), device=dev)
    tp = np_ = ng = rec = 0
    grow = lambda m: F.max_pool2d(m[:, None].float(), 9, 1, 4)[:, 0] > 0      # 4 px tolerance
    for i in range(0, len(Xv), 32):
        with torch.autocast(dev, torch.float16):
            ps, pt = net(Xv[i:i + 32].float() / 255)
        s, l = ps.argmax(1), Sv[i:i + 32]
        I = I + torch.stack([((s == c) & (l == c)).sum() for c in range(len(SURFACES))])
        U = U + torch.stack([((s == c) | (l == c)).sum() for c in range(len(SURFACES))])
        p, g = pt.argmax(1) > 0, Tv[i:i + 32] > 0
        tp += (p & grow(g)).sum().item(); np_ += p.sum().item()
        rec += (g & grow(p)).sum().item(); ng += g.sum().item()
    pr, rc = tp / max(np_, 1), rec / max(ng, 1)
    return (I / U.clamp(min=1)), pr, rc, 2 * pr * rc / max(pr + rc, 1e-9)


net = Net(pretrained=True).to(dev)
print(f"parameters {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M", flush=True)
opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-2)
steps = a.epochs * (len(Xt) // a.bs)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=.1)
scaler = torch.amp.GradScaler()
best, log = -1, []
for ep in range(a.epochs):
    net.train()
    tot, te = 0., time.time()
    for idx in torch.randperm(len(Xt), device=dev)[:len(Xt) // a.bs * a.bs].view(-1, a.bs):
        x, s, t = augment(Xt[idx], St[idx], Tt[idx])
        with torch.autocast(dev, torch.float16):
            ps, pt = net(x)
        loss = loss_fn(ps.float(), pt.float(), s, t)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt); scaler.update(); sch.step()
        tot += loss.item()
    iou, pr, rc, f1 = validate(net)
    score = iou.mean().item() + f1
    log.append(dict(epoch=ep, loss=tot / (len(Xt) // a.bs), miou=iou.mean().item(), precision=pr, recall=rc, f1=f1))
    if score > best:
        best = score
        torch.save(dict(model=net.state_dict(), epoch=ep, val=log[-1]), out / "best.pt")
    if ep % 5 == 0 or ep == a.epochs - 1:
        print(f"ep {ep:3d} loss {log[-1]['loss']:.3f} | val mIoU {iou.mean():.3f} | line P {pr:.3f} R {rc:.3f} F1 {f1:.3f} | {time.time() - te:.1f}s", flush=True)
(out / "log.json").write_text(json.dumps(log))
print("best epoch", torch.load(out / "best.pt")["epoch"], "| total", round(time.time() - t0), "s")
