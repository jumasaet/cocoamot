#!/usr/bin/env python3
"""README GIF: BoT-SORT vs BoT-SORT + EMTS, side by side, on one real verified sequence.

Each panel draws the tracker boxes with a fixed colour and the number of each ID, and counts the unique IDs shown so
far. EMTS keeps the oldest ID of a merged track, so a re-joined pod keeps its first colour and number in the right
panel. The default segment (seq_0008, frames 540-739) contains four pods that EMTS re-joins correctly
(analysis/emts_purity/emts_fusions.csv).

Inputs (relative to the repository root):
  - results/tracker_outputs/real/{botsort,botsort_stit}/data/<seq>.txt
  - images: data/real/verified/<seq>/img1/ (see data/README.md), or, with --zips, read directly from the Zenodo
    archive cocoamot_real_verified_<seq>.zip in that folder
Requires ffmpeg on the PATH (palette-based GIF encoding).

    python tools/figures/emts_gif.py --out docs/assets/cocoamot_emts.gif
    python tools/figures/emts_gif.py --out docs/assets/cocoamot_emts.gif --zips downloads
"""

import argparse
import colorsys
import io
import os
import subprocess
import tempfile
import zipfile
from collections import defaultdict

from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
PANELS = [("BoT-SORT", "botsort"), ("BoT-SORT + EMTS", "botsort_stit")]
GAP, HEADER = 4, 50


def load_tracks(trk_root, folder, seq):
    rows = defaultdict(list)
    for line in open(os.path.join(trk_root, folder, "data", f"{seq}.txt")):
        p = line.strip().split(",")
        rows[int(float(p[0]))].append((int(float(p[1])), *map(float, p[2:6])))
    return rows


def id_color(i):
    r, g, b = colorsys.hsv_to_rgb((i * 0.618034) % 1.0, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def render_frames(args, out_dir):
    tracks = [load_tracks(args.trk_root, folder, args.seq) for _, folder in PANELS]
    z = zipfile.ZipFile(os.path.join(args.zips, f"cocoamot_real_verified_{args.seq}.zip")) if args.zips else None
    f_title, f_cnt, f_id = (ImageFont.truetype(FONT_B, 18), ImageFont.truetype(FONT_R, 15),
                            ImageFont.truetype(FONT_B, 11))
    seen = [set() for _ in PANELS]
    pw = args.panel_w
    n = 0
    for k, f in enumerate(range(args.start, args.end + 1, args.step)):
        name = f"{f:06d}.jpg"
        if z:
            img = Image.open(io.BytesIO(z.read(f"{args.seq}/img1/{name}"))).convert("RGB")
        else:
            img = Image.open(os.path.join(REPO, "data", "real", "verified", args.seq, "img1", name)).convert("RGB")
        s = pw / img.width
        base = img.resize((pw, round(img.height * s)), Image.LANCZOS)
        if args.blur > 0:  # background only: keeps the GIF small; boxes and text are drawn afterwards
            base = base.filter(ImageFilter.GaussianBlur(args.blur))
        canvas = Image.new("RGB", (2 * pw + GAP, base.height + HEADER), (20, 20, 20))
        for p, (title, _) in enumerate(PANELS):
            panel = base.copy()
            d = ImageDraw.Draw(panel)
            for i, x, y, w, h in tracks[p].get(f, []):
                seen[p].add(i)
                c = id_color(i)
                box = [x * s, y * s, (x + w) * s, (y + h) * s]
                d.rectangle(box, outline=c, width=2)
                l, t, r, b = d.textbbox((0, 0), str(i), font=f_id)
                tx, ty = min(max(0, box[0]), pw - (r - l) - 4), max(0, box[1] - (b - t) - 4)
                d.rectangle([tx, ty, tx + r - l + 4, ty + b - t + 3], fill=c)
                d.text((tx + 2 - l, ty + 1 - t), str(i), font=f_id, fill=(0, 0, 0))
            x0 = p * (pw + GAP)
            canvas.paste(panel, (x0, HEADER))
            dc = ImageDraw.Draw(canvas)
            dc.text((x0 + 10, 4), title, font=f_title, fill=(255, 255, 255))
            dc.text((x0 + 10, 28), f"unique IDs so far: {len(seen[p])}", font=f_cnt, fill=(255, 215, 90))
        ImageDraw.Draw(canvas).text((2 * pw + GAP - 120, 30), f"frame {f}", font=f_cnt, fill=(170, 170, 170))
        canvas.save(os.path.join(out_dir, f"{k:03d}.png"))
        n += 1
    print(f"{n} frames, {canvas.width}x{canvas.height}; unique IDs: BoT-SORT {len(seen[0])}, "
          f"BoT-SORT + EMTS {len(seen[1])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output GIF, e.g. docs/assets/cocoamot_emts.gif")
    ap.add_argument("--trk_root", default=os.path.join(REPO, "results", "tracker_outputs", "real"),
                    help="tracker outputs in TrackEval layout (default: <repo>/results/tracker_outputs/real)")
    ap.add_argument("--zips", default=None,
                    help="folder with the Zenodo per-sequence zips; read images from them instead of data/")
    ap.add_argument("--seq", default="seq_0008")
    ap.add_argument("--start", type=int, default=540, help="first source frame")
    ap.add_argument("--end", type=int, default=739, help="last source frame")
    ap.add_argument("--step", type=int, default=4, help="keep one source frame (20 FPS) every STEP")
    ap.add_argument("--fps", type=int, default=5, help="GIF frame rate")
    ap.add_argument("--panel_w", type=int, default=498, help="width of each panel (total = 2 * panel_w + 4)")
    ap.add_argument("--blur", type=float, default=0.8, help="Gaussian blur radius of the background (0 = off)")
    ap.add_argument("--colors", type=int, default=128, help="GIF palette size")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        render_frames(args, tmp)
        frames, pal = os.path.join(tmp, "%03d.png"), os.path.join(tmp, "palette.png")
        ff = ["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(args.fps), "-i", frames]
        subprocess.run(ff + ["-vf", f"palettegen=max_colors={args.colors}:stats_mode=full", pal], check=True)
        subprocess.run(ff + ["-i", pal, "-lavfi", "paletteuse=dither=none", "-loop", "0", args.out], check=True)
    print(f"{args.out}: {os.path.getsize(args.out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
