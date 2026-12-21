# CocoaMOT dataset

CocoaMOT is a **synthetic–real benchmark for multi-object tracking of static cocoa pods** filmed from a moving
camera: a simulated ground vehicle in the synthetic half, and a hand-held smartphone walked along vehicle-like
trajectories in the real half. The pods are static, so all image motion is camera motion. The synthetic and real
sequences show different scenes; they are complementary halves, not paired recordings. Pods are annotated as
**healthy / diseased**; the evaluation ground truth merges both into a single cocoa pod class.

This folder holds the lightweight files of every sequence (ground truth, detections, sequence info). The images
are distributed on Zenodo because of their size — see [Downloading the images](#downloading-the-images).

```
data/
├── synthetic/seq_0001 … seq_0010/        rendered in Isaac Sim
├── real/verified/seq_0001, 0006, 0007, 0008/        the 4 real sequences used in the paper
└── real/pre_annotated/seq_0002, 0003, 0004, 0005/   extra real sequences, NOT used in the paper
        each sequence:  gt/gt.txt   det/det.txt   seqinfo.ini   img1/ (images, downloaded separately)
```

## Splits

| Split | Sequences | Resolution | FPS | Frames | Boxes | IDs | Source |
|---|---|---|---|---|---|---|---|
| `synthetic/` | 10 (`seq_0001`–`seq_0010`) | 1024×768 | 20 | 7,990 | 229,832 (54,815 evaluated + 175,017 ignored) | 744 | Isaac Sim; ground truth and per-object visibility from the renderer |
| `real/verified/` | 4 (`seq_0001`, `0006`, `0007`, `0008`) | 1920×1080 | 20 | 3,309 | 51,880 | 638 | Google Pixel 8 (recorded at 24 FPS, subsampled to 20 FPS); detector pre-annotations corrected in CVAT, each sequence annotated by one person and reviewed by a second |
| `real/pre_annotated/` | 4 (`seq_0002`, `0003`, `0004`, `0005`) | 1920×1080 | 20 | 3,070 | 67,584 | 8,589 tracklets | Same camera and site; raw detector pre-annotations, **not corrected** |

`real/pre_annotated/` is included to support future work and semi-supervised approaches. It is **NOT used in any
experiment reported in the paper**. Its `gt.txt` is the raw pre-annotation: detector outputs (confidence ≥ 0.25)
linked into tracklets by a greedy IoU tracker, exactly as imported into CVAT. Expect missed and false boxes, and
fragmented identities — the 8,589 ids are short tracklets, not object identities.

<details>
<summary>Per-sequence statistics</summary>

| Sequence | Frames | GT boxes | IDs | Evaluated / ignored | Detections |
|---|---|---|---|---|---|
| synthetic/seq_0001 | 950 | 9,646 | 35 | 4,249 / 5,397 | 4,540 |
| synthetic/seq_0002 | 360 | 2,532 | 10 | 1,108 / 1,424 | 1,427 |
| synthetic/seq_0003 | 480 | 3,287 | 19 | 2,214 / 1,073 | 2,584 |
| synthetic/seq_0004 | 540 | 2,451 | 11 | 1,464 / 987 | 1,799 |
| synthetic/seq_0005 | 900 | 46,478 | 150 | 2,851 / 43,627 | 6,052 |
| synthetic/seq_0006 | 1,010 | 38,151 | 119 | 5,984 / 32,167 | 8,818 |
| synthetic/seq_0007 | 1,170 | 64,574 | 219 | 11,942 / 52,632 | 17,193 |
| synthetic/seq_0008 | 620 | 12,534 | 47 | 5,007 / 7,527 | 6,553 |
| synthetic/seq_0009 | 830 | 26,794 | 74 | 5,496 / 21,298 | 8,074 |
| synthetic/seq_0010 | 1,130 | 23,385 | 60 | 14,500 / 8,885 | 16,923 |
| real/verified/seq_0001 | 765 | 31,111 | 363 | all / 0 | 25,829 |
| real/verified/seq_0006 | 839 | 3,571 | 58 | all / 0 | 3,337 |
| real/verified/seq_0007 | 872 | 10,369 | 101 | all / 0 | 9,076 |
| real/verified/seq_0008 | 833 | 6,829 | 116 | all / 0 | 5,452 |
| real/pre_annotated/seq_0002 | 740 | 19,364 | 2,272 | not used | 19,364 |
| real/pre_annotated/seq_0003 | 426 | 5,876 | 521 | not used | 5,876 |
| real/pre_annotated/seq_0004 | 865 | 19,642 | 2,388 | not used | 19,642 |
| real/pre_annotated/seq_0005 | 1,039 | 22,702 | 3,408 | not used | 22,702 |

</details>

## File formats

All files follow the **MOTChallenge** text format: one box per line, comma-separated, frames and ids 1-indexed,
boxes in pixels with a top-left origin.

**`gt/gt.txt`** (evaluation ground truth)

| # | Column | Meaning |
|---|---|---|
| 1 | `frame` | Frame number (1 = first image of `img1/`, sorted by file name) |
| 2 | `id` | Track identity, unique within the sequence |
| 3–4 | `x`, `y` | Top-left corner of the box |
| 5–6 | `w`, `h` | Box width and height |
| 7 | `conf` | Consider flag, always `1` |
| 8 | `class` | `1` = cocoa pod, evaluated (healthy and diseased merged); `7` = ignored (synthetic only). See [Ground-truth versions](#ground-truth-versions) |
| 9 | `visibility` | Visible fraction of the object in [0, 1] |
| 10 | `z` | Unused, `-1` (synthetic only) |

- **Synthetic:** 10 columns. `visibility` is available per object, from the Isaac Sim renderer. `class = 7` marks
  boxes excluded from evaluation: smaller than 2 % of the frame (width < 20.48 px or height < 15.36 px) or more
  than 80 % occluded (`visibility` < 0.2). Class 7 is a TrackEval distractor class: those boxes are ignored, not
  penalized. Setting every `class` back to `1` recovers the unfiltered ground truth.
- **Real:** 9 columns (no `z`). Visibility is **not** annotated: the column is the constant `1.0`. There is no
  ignore class; every box has class `1`.

**`det/det.txt`** — `frame, -1, x, y, w, h, conf, -1, -1, -1`: detector outputs, `conf` is the detection
confidence (boxes with confidence ≥ 0.25).

> The det/det.txt files are the canonical detector outputs used in all experiments. Re-running the detector
> weights may produce slightly different detections (see Section 3.4 of the paper: each detector was run once
> per sequence and its outputs were cached); use the cached det.txt for exact reproduction of reported metrics.

Exception: in `real/pre_annotated/`, `det.txt` holds the same boxes as `gt.txt` (the pre-annotation *is* the
detector output). Their confidences were not stored, so `conf` is set to `1.0000` for every box.

**`seqinfo.ini`** — sequence name, image folder (`img1`), frame rate, length, image size and extension
(`.png` synthetic, `.jpg` real).

## Downloading the images

The images are in the Zenodo record **[https://doi.org/10.5281/zenodo.23201170](https://doi.org/10.5281/zenodo.23201170)**
(open access), as 18 zip archives, one per sequence:

| Split | Archives | Extract into |
|---|---|---|
| synthetic | `cocoamot_synthetic_seq_0001.zip` … `cocoamot_synthetic_seq_0010.zip` | `data/synthetic/` |
| real, verified | `cocoamot_real_verified_seq_{0001,0006,0007,0008}.zip` | `data/real/verified/` |
| real, pre-annotated (optional, not needed for the paper) | `cocoamot_real_pre_annotated_seq_{0002,0003,0004,0005}.zip` | `data/real/pre_annotated/` |

Each archive contains a single `seq_XXXX/` folder (`img1/`, `gt/gt.txt`, `det/det.txt`, `seqinfo.ini`). The
synthetic and real splits reuse sequence names (`seq_0001` exists in both), so **each archive must be extracted
into its split folder**, never directly into `data/`. The annotation files inside the archives are identical to
the ones in this repository, so overwriting them changes nothing.

Download the archives from the Zenodo record into one folder (here `downloads/`), then run from the repository
root:

```bash
ZIPS=downloads   # folder with the downloaded cocoamot_*.zip archives
for z in "$ZIPS"/cocoamot_*_seq_*.zip; do
  case "$(basename "$z")" in
    cocoamot_synthetic_seq_*)          split=data/synthetic ;;
    cocoamot_real_verified_seq_*)      split=data/real/verified ;;
    cocoamot_real_pre_annotated_seq_*) split=data/real/pre_annotated ;;
    *) echo "skipping $z"; continue ;;
  esac
  unzip -oq "$z" -d "$split" && echo "$z -> $split/"
done
# -> data/synthetic/seq_XXXX/img1/000001.png, data/real/verified/seq_XXXX/img1/000001.jpg, ...
```

Images are named with six digits starting at `000001`, so that sorting by name gives the frame order. Check the
download — every sequence must have exactly `seqlength` images:

```bash
for d in data/synthetic/seq_* data/real/*/seq_*; do
  n=$(find "$d/img1" -name '*.png' -o -name '*.jpg' | wc -l)
  len=$(grep -i '^seqlength' "$d/seqinfo.ini" | tr -dc 0-9)
  [ "$n" = "$len" ] && echo "ok   $d ($n)" || echo "FAIL $d ($n images, expected $len)"
done
```

Sequences whose archive was not downloaded (e.g. the optional pre-annotated ones) report `FAIL … (0 images)`.
Until the images are downloaded, each `img1/` only contains a `DOWNLOAD.md` pointer.

## License

The CocoaMOT dataset (images, ground truth and detections — synthetic, `real/verified/` and
`real/pre_annotated/` alike, and `ground_truth_full.zip`) is released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The real sequences were captured and annotated by the authors. A YOLOv12m detector trained by AIRIX
(`weights/real_yolo12m/best.pt`, not part of this dataset) produced the pre-annotations and the real `det.txt`;
the pre-annotations of `real/verified/` were then corrected and verified by the authors. Those weights belong to
AIRIX, are for non-commercial research use only and are available on request from cacaohealth@outlook.com; their terms do **not** apply to
this dataset — see [ACKNOWLEDGMENTS.md](../ACKNOWLEDGMENTS.md) and the
[root README's License section](../README.md#license). The NVIDIA Isaac Sim scenes and 3D plant assets used to
render the synthetic half are not released.

## Ground-truth versions

Two versions of the ground truth are provided for `synthetic/` and `real/verified/`. They share the same boxes,
identities and (synthetic) visibility; they differ only in the class column (column 8).

| Version | Where | Class column |
|---|---|---|
| Evaluation GT, `gt/gt.txt` | this repository and every per-sequence zip on Zenodo | `1` = evaluated cocoa pod (healthy and diseased merged), `7` = ignored (synthetic only) |
| Full GT, `gt_full.txt` | `ground_truth_full.zip` in the Zenodo record | `1` = healthy, `2` = diseased; no box is ignored |

### `gt.txt` in the sequence folders (evaluation version)

The `gt/gt.txt` files in `synthetic/` and `real/verified/` are the version **used to evaluate the paper**, with no
healthy/diseased distinction: `1` = evaluated, `7` = ignored.

- **Synthetic:** class `7` marks boxes with `w < 20.48 px`, `h < 15.36 px` or `visibility < 0.2`.
- **Real:** no box is ignored; every box is evaluated.

The `gt/gt.txt` files in `real/pre_annotated/` have the same format (every box class `1`), but they hold the raw,
unverified pre-annotations and are **not used in the paper**.

### `ground_truth_full/` (recommended for other uses)

Complete ground truth with **two classes**: `1` = healthy, `2` = diseased (column 8). It is distributed in the
Zenodo record as `ground_truth_full.zip` and contains:

```
ground_truth_full/
├── synthetic/seq_0001 … seq_0010/gt_full.txt
├── real_verified/seq_0001, 0006, 0007, 0008/gt_full.txt
├── real_verified/cvat_xml/seq_XXXX.xml     original CVAT annotations (healthy / disease labels)
└── SHA256SUMS.txt
```

- Format: MOTChallenge, `frame,id,x,y,w,h,conf,class,visibility[,z]`; synthetic files have 10 columns (`z = -1`), real files have 9.
- **Synthetic:** the unfiltered ground truth, with per-object visibility from the renderer (column 9). No box is marked as ignored.
- **Real:** column 9 is the constant `1.0` and carries **no** visibility information. The class of each box comes from the `healthy` / `disease` label of the verified CVAT annotation (`cvat_xml/`); no other column differs from `real/verified/seq_XXXX/gt/gt.txt`.
- The files are named `gt_full.txt` so that they are not confused with the evaluation `gt.txt` files.
- Class names: healthy / diseased here; the original names are `healthy` / `disease` in CVAT and `health` / `sick` in the synthetic detector and generator. The synthetic detector uses `0 = health, 1 = sick` and the real detector `0 = sick, 1 = health` (class indices of the YOLO models); the full ground truth uses `1 = healthy, 2 = diseased`.

### Pre-annotated sequences

The four sequences in `real/pre_annotated/` (`seq_0002`–`seq_0005`) contain unverified detector boxes linked into short tracklets. These tracklets are **not verified identities**, and no full ground truth (`ground_truth_full/`) is provided for them.
