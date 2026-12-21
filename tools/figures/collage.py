#!/usr/bin/env python3
"""README collage: one row of synthetic frames and one row of real frames, with ground-truth boxes.

Boxes come from the full two-class ground truth (green = healthy, red = diseased). Synthetic boxes are drawn only if
the evaluation keeps them (visibility >= 0.2 and >= 2 % of the frame); real boxes are all drawn.

Inputs (relative to the repository root):
  - data/ground_truth_full/          ground_truth_full.zip from Zenodo, extracted into data/
  - images: data/<split>/<seq>/img1/ (see data/README.md), or, with --zips, read directly from the per-sequence
    Zenodo archives cocoamot_<split>_<seq>.zip in that folder

    python tools/figures/collage.py --out docs/assets/cocoamot_collage.jpg
    python tools/figures/collage.py --out docs/assets/cocoamot_collage.jpg --zips downloads
"""

import argparse
import io
import os
import zipfile

from PIL import Image, ImageDraw, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

W_TOTAL, COLS, GAP = 1600, 4, 6
TILE_W = (W_TOTAL - GAP * (COLS - 1)) // COLS
GREEN, RED = (40, 220, 60), (235, 40, 40)  # 1 = healthy, 2 = diseased
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# (row label, ground_truth_full split, data/ split, zip prefix, image extension, [(sequence, frame), ...])
ROWS = [
    ("Synthetic", "synthetic", "synthetic", "synthetic", "png",
     [("seq_0003", 105), ("seq_0007", 196), ("seq_0008", 552), ("seq_0010", 250)]),
    ("Real", "real_verified", "real/verified", "real_verified", "jpg",
     [("seq_0001", 224), ("seq_0006", 826), ("seq_0007", 604), ("seq_0008", 188)]),
]


def load_frame(data_split, zip_prefix, seq, f, ext, zips):
    name = f"{f:06d}.{ext}"
    if zips:
        z = zipfile.ZipFile(os.path.join(zips, f"cocoamot_{zip_prefix}_{seq}.zip"))
        return Image.open(io.BytesIO(z.read(f"{seq}/img1/{name}"))).convert("RGB")
    return Image.open(os.path.join(REPO, "data", data_split, seq, "img1", name)).convert("RGB")


def load_boxes(gt_root, gt_split, seq, f, img_w, img_h):
    out = []
    for line in open(os.path.join(gt_root, gt_split, seq, "gt_full.txt")):
        p = line.strip().split(",")
        if int(float(p[0])) != f:
            continue
        x, y, w, h = map(float, p[2:6])
        cls, vis = int(float(p[7])), float(p[8])
        # synthetic: draw the boxes that the evaluation keeps (visibility >= 0.2, >= 2 % of the frame)
        if gt_split == "synthetic" and (vis < 0.2 or w < 0.02 * img_w or h < 0.02 * img_h):
            continue
        out.append((x, y, w, h, cls))
    return out


def make_tile(im, boxes):
    s = TILE_W / im.width
    t = im.resize((TILE_W, round(im.height * s)), Image.LANCZOS)
    d = ImageDraw.Draw(t)
    for x, y, w, h, c in boxes:
        d.rectangle([x * s, y * s, (x + w) * s, (y + h) * s], outline=GREEN if c == 1 else RED, width=2)
    return t


def add_label(img, text):
    d = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.truetype(FONT, 17)
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    pad = 6
    x0, y1 = 8, img.height - 8
    y0 = y1 - (b - t + 2 * pad)
    d.rectangle([x0, y0, x0 + r - l + 2 * pad, y1], fill=(0, 0, 0, 150))
    d.text((x0 + pad - l, y0 + pad - t), text, font=font, fill=(255, 255, 255, 235))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output JPEG, e.g. docs/assets/cocoamot_collage.jpg")
    ap.add_argument("--gt_root", default=os.path.join(REPO, "data", "ground_truth_full"),
                    help="extracted ground_truth_full.zip (default: <repo>/data/ground_truth_full)")
    ap.add_argument("--zips", default=None,
                    help="folder with the Zenodo per-sequence zips; read images from them instead of data/")
    ap.add_argument("--max_bytes", type=int, default=1_000_000, help="lower the JPEG quality until below this size")
    args = ap.parse_args()

    rows = []
    for label, gt_split, data_split, zip_prefix, ext, picks in ROWS:
        tiles = []
        for seq, f in picks:
            im = load_frame(data_split, zip_prefix, seq, f, ext, args.zips)
            boxes = load_boxes(args.gt_root, gt_split, seq, f, im.width, im.height)
            tiles.append(make_tile(im, boxes))
            print(f"{label:9s} {seq} frame {f:4d}: {len(boxes)} boxes drawn")
        row = Image.new("RGB", (W_TOTAL, max(t.height for t in tiles)), "white")
        for k, t in enumerate(tiles):
            row.paste(t, (k * (TILE_W + GAP), 0))
        add_label(row, label)
        rows.append(row)

    canvas = Image.new("RGB", (W_TOTAL, sum(r.height for r in rows) + GAP), "white")
    canvas.paste(rows[0], (0, 0))
    canvas.paste(rows[1], (0, rows[0].height + GAP))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for q in (90, 85, 80, 75):
        canvas.save(args.out, quality=q, optimize=True, progressive=True)
        if os.path.getsize(args.out) < args.max_bytes:
            break
    print(f"{args.out}: {canvas.width}x{canvas.height}, quality {q}, {os.path.getsize(args.out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
