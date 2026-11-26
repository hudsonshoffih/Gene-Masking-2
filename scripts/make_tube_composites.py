"""Build stand-in 'full photos' of tube racks from the single-tube crops.

The reference set only has ~124x70 px crops, but real uploads will be phone
photos of several tubes. These composites (rows of 3-8 tubes, upscaled, on a
padded background sampled from the crops' own edges, then randomly rotated /
scaled / brightness-shifted / JPEG-compressed) let us test Stage 1 and tube
localisation on something closer to a real upload. They are NOT a substitute
for real photos — see the Phase 2 report.

Writes data/tube_composites/*.jpg and manifest.json (tube boxes + labels).
"""
import glob, json, random, sys
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.tube_features import TUBE_CLASSES

OUT = ROOT / "data/tube_composites"
TUBE_H = 480  # upscale each crop to this height (≈ phone photo scale)


def edge_colour(img):
    e = np.concatenate([img[:4].reshape(-1, 3), img[:, :3].reshape(-1, 3), img[:, -3:].reshape(-1, 3)])
    return np.median(e, axis=0)


def make(dye, rng, idx):
    files = {c: sorted(glob.glob(str(ROOT / f"data/tube/{c}/*.jpg"))) for c in TUBE_CLASSES if c.startswith(dye)}
    n = rng.randint(3, 8)
    picks = [(rng.choice(list(files)),) for _ in range(n)]
    tiles, labels = [], []
    for (c,) in picks:
        im = cv2.imread(rng.choice(files[c]))
        s = TUBE_H / im.shape[0]
        tiles.append(cv2.resize(im, (int(im.shape[1] * s), TUBE_H), interpolation=cv2.INTER_CUBIC))
        labels.append(c)
    bg = np.mean([edge_colour(t) for t in tiles], axis=0)
    gap = rng.randint(5, 40)
    W = sum(t.shape[1] for t in tiles) + gap * (n + 1)
    padv = rng.randint(150, 450)
    H = TUBE_H + 2 * padv
    canvas = np.empty((H, W, 3), np.float32); canvas[:] = bg
    canvas += np.random.default_rng(idx).normal(0, 4, canvas.shape)  # cloth/paper texture
    x, boxes = gap, []
    for t in tiles:
        canvas[padv:padv + TUBE_H, x:x + t.shape[1]] = t
        boxes.append([x, padv, x + t.shape[1], padv + TUBE_H]); x += t.shape[1] + gap
    img = np.clip(canvas, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0)

    # photometric + geometric jitter
    img = cv2.convertScaleAbs(img, alpha=rng.uniform(0.85, 1.15), beta=rng.uniform(-15, 15))
    ang = rng.uniform(-8, 8)
    M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    boxes = [_rot_box(b, M) for b in boxes]
    q = rng.randint(70, 95)
    img = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    return img, [{"box": b, "label": l} for b, l in zip(boxes, labels)]


def _rot_box(b, M):
    pts = np.array([[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]], np.float32)
    p = cv2.transform(pts[None], M)[0]
    return [int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max())]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(7)
    manifest = []
    for i in range(24):
        dye = "calcein" if i % 2 == 0 else "xylenol"
        img, tubes = make(dye, rng, i)
        name = f"{dye}_rack_{i:02d}.jpg"
        cv2.imwrite(str(OUT / name), img)
        manifest.append({"file": name, "dye": dye, "tubes": tubes})
    json.dump(manifest, open(OUT / "manifest.json", "w"), indent=1)
    print(f"wrote {len(manifest)} composites to {OUT}")
