# CocoaMOT: A Synthetic-Real Benchmark for Tracking Static Fruit from a Moving Camera

Code and annotations for the paper **CocoaMOT: A Synthetic-Real Benchmark for Tracking Static Fruit from a Moving
Camera**, by Juan Saeteros, Nick J. Arévalo, Michael Estrada, Boris X. Vintimilla, Dennis Romero and Henry Medeiros.
VISAPP 2027 (VISIGRAPP 2027, SciTePress), to appear.

**Dataset:** [https://doi.org/10.5281/zenodo.23201170](https://doi.org/10.5281/zenodo.23201170) (CC BY 4.0)

![CocoaMOT synthetic and real frames with ground-truth boxes](docs/assets/cocoamot_collage.jpg)

*Synthetic (top, Isaac Sim) and real (bottom) CocoaMOT frames with ground-truth boxes. Synthetic boxes are shown only if evaluated (visibility >= 0.2, >= 2% of the frame); the released ground truth contains all boxes. Green: healthy, red: diseased.*

CocoaMOT is a benchmark for multi-object tracking of static cocoa pods filmed from a moving camera. The pods do not
move, so all of their image motion is induced by the camera.

- **Synthetic half:** 10 sequences rendered in NVIDIA Isaac Sim (7,990 frames, 229,832 boxes, 744 pods), with
  per-object visibility from the renderer, which enables an occlusion-stratified evaluation.
- **Real half:** 4 human-verified field sequences (3,309 frames, 51,880 boxes, 638 pods), plus 4 further field
  sequences with unverified detector pre-annotations (3,070 frames, 67,584 boxes) that are **not used in the paper**.
- Pods are annotated as healthy or diseased; the evaluation in the paper is class-agnostic.

The repository also contains the two static-prior baselines of the paper. Both are tracker-agnostic post-processing
steps that run on MOTChallenge `.txt` outputs of any tracker (ByteTrack, OC-SORT, Deep OC-SORT, BoT-SORT,
FloraTracktor+):

- **EMTS — Ego-Motion Tracking Stitcher** (`src/cocoamot/emts.py`): reconnects broken tracks by projecting the
  end of each track with the camera warps and matching it (warped IoU + Hungarian) to tracks that start later.
- **EMGI — Ego-Motion Gap Interpolation** (`src/cocoamot/emgi.py`): fills the closed gaps of every track by
  propagating the box with the camera warps (forward/backward fusion) instead of a straight line.

![BoT-SORT vs BoT-SORT + EMTS on a real CocoaMOT sequence](docs/assets/cocoamot_emts.gif)

*Illustrative segment (real seq_0008, frames 540-739) selected because EMTS re-joins four fragmented pods; across all BoT-SORT merges on the real half, 83% of those that can be checked against the ground truth are correct (paper, Sec. 5.2).*

FloraTracktor+ (Hernandez and Medeiros, 2024) is an external tracker; in the code and configs it is called `agt`.

```
configs/trackers/       tracker settings used in the paper (BoT-SORT verified, see "BoT-SORT" below)
configs/experiments/    one YAML per experiment (see "Reproducing the paper")
patches/                ultralytics_ours.patch (applied on top of ultralytics==8.4.84)
src/cocoamot/           io, warps/ (estimators, cache), emts, emgi, tracking, detection, gt, evaluation, significance
scripts/                CLI entry points; run_experiment.py reproduces a full table
tools/                  warp accuracy, dataset statistics, bounding-box statistics; figures/ regenerates the README figures
analysis/emts_purity/   correctness of the EMTS merges (Section 5.2 of the paper)
results/tracker_outputs/real/   tracker outputs of Table 2, real half (5 trackers × Base and +EMTS, TrackEval layout)
third_party/README.md   FloraTracktor+ (agt) and AppleMOTS
data/                   the CocoaMOT annotations: GT, detections, sequence info (images on Zenodo)
```

## Installation

Python ≥ 3.10. Tested with Python 3.11, PyTorch 2.14 (CUDA 12.6), Ultralytics 8.4.84.

```bash
conda create -n cocoamot python=3.11 -y && conda activate cocoamot
pip install torch torchvision                      # pick the build for your CUDA: https://pytorch.org
pip install -e ".[eval]"                           # ultralytics==8.4.84 + TrackEval (pinned commit)
pip install -e ".[learned]"                        # optional: LoFTR / DISK+LightGlue / XFeat warps (GMC ablation)

# apply the tracker patch to the installed ultralytics (required for every BoT-SORT result)
patch -p1 -d "$(python -c 'import ultralytics, os; print(os.path.dirname(os.path.dirname(ultralytics.__file__)))')" \
    < patches/ultralytics_ours.patch
python -c "from ultralytics.trackers.byte_tracker import BYTETracker; assert hasattr(BYTETracker, '_init_ablation_panel'); print('patch OK')"
```

The patch targets the PyPI release `ultralytics==8.4.84` (identical, for the five patched files, to commit
`cc8576c36f881e474a034ba5e1a534f89720bbf0`). For a source checkout use `git apply patches/ultralytics_ours.patch`.
The scripts refuse to run a tracker config that uses the patch keys on an unpatched install.

## Data and weights

The **CocoaMOT annotations** live in [`data/`](data/README.md): ground truth, detections and sequence info of every
sequence are part of this repository. The images are in the Zenodo record; see
[Downloading the images](data/README.md#downloading-the-images).

| Artifact | Where | License |
|---|---|---|
| CocoaMOT-synthetic: 10 sequences | annotations: [`data/synthetic/`](data/README.md); images: [Zenodo](https://doi.org/10.5281/zenodo.23201170) | CC BY 4.0 |
| CocoaMOT-real, verified: the 4 sequences used in the paper | annotations: [`data/real/verified/`](data/README.md); images: [Zenodo](https://doi.org/10.5281/zenodo.23201170) | CC BY 4.0 |
| CocoaMOT-real, pre-annotated: 4 extra sequences, **not used in the paper** | annotations: [`data/real/pre_annotated/`](data/README.md); images: [Zenodo](https://doi.org/10.5281/zenodo.23201170) | CC BY 4.0 |
| Full two-class ground truth (healthy / diseased) and original CVAT annotations | `ground_truth_full.zip` on [Zenodo](https://doi.org/10.5281/zenodo.23201170) | CC BY 4.0 |
| Synthetic detector `weights/synthetic_yolov8m/best.pt` (YOLOv8m), trained by the authors | [GitHub Releases](https://github.com/jumasaet/cocoamot/releases) | AGPL-3.0 |
| Field detector `weights/real_yolo12m/best.pt` (YOLOv12m, 1024 px), trained by [AIRIX](https://www.airixtech.com/) | not distributed; available on request from cacaohealth@outlook.com | Property of AIRIX; non-commercial research use only — see [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md) |
| AppleMOTS (optional, **not used in the paper**) | public dataset, goes to `data/applemot/` — see [third_party/README.md](third_party/README.md) | its own license |

**Not released:** the NVIDIA Isaac Sim scenes and the 3D plant assets (created by AIRIX) used to render the
synthetic half are not part of this repository or of the Zenodo record.

The real CocoaMOT sequences were captured and annotated by the authors. The AIRIX field detector was used to
pre-annotate them; the pre-annotations of the four verified sequences were then corrected and verified by the
authors (see [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md)). The dataset's CC BY 4.0 license is independent of the
license of either set of detector weights.

### Zenodo archive

The full dataset (18 sequences, 21.1 GB: images + annotations, one zip per sequence) is archived on Zenodo:
[CocoaMOT Dataset](https://doi.org/10.5281/zenodo.23201170). The deposit has its own, shorter README that describes
the archive contents and file formats; [data/README.md](data/README.md) is the complete reference (statistics,
ground-truth versions and download instructions).

```
data/                                     see data/README.md for formats, statistics and image download
├── synthetic/seq_0001 … seq_0010/        gt/gt.txt  det/det.txt  seqinfo.ini  img1/ (download)
├── real/verified/seq_0001, 0006, 0007, 0008/
├── real/pre_annotated/seq_0002 … 0005/
└── applemot/0006, 0007, 0008, 0010, 0011, 0012/     (optional, third-party, not used in the paper)
weights/real_yolo12m/best.pt, weights/synthetic_yolov8m/best.pt
```

**The published `det/det.txt` are the canonical input.** All tracking results start from them, so the detectors
are not needed to reproduce the tables. The AIRIX field detector available on request is equivalent but *not* the
exact model that produced the real `det.txt` (AP50 0.819 vs 0.828 on the real GT); re-detecting with it
(`--steps detect,...`) gives slightly different tracking numbers.

## Reproducing the paper

Download the images first ([data/README.md](data/README.md#downloading-the-images)). One entry point per
experiment; results go to `outputs/<experiment>/<dataset>/<run>/metrics*.csv` (per sequence + `COMBINED`; HOTA is
TrackEval's `HOTA___AUC`).

```bash
python scripts/run_experiment.py --config configs/experiments/main.yaml
```

The dataset root defaults to `data/`; use `--data_root` or the `COCOAMOT_DATA` environment variable to point
elsewhere.

| Paper | Content | Command |
|---|---|---|
| Table 2 | Main results: 5 trackers × {base, EMTS, EMGI, EMTS+EMGI} on the synthetic and real halves. `main.yaml` also runs AppleMOTS, which is not in the paper | `python scripts/run_experiment.py --config configs/experiments/main.yaml` |
| Section 5.5 | Camera-motion estimator comparison (sparseOptFlow, ORB, SIFT, ECC, LoFTR, DISK+LightGlue, XFeat), both baselines, four trackers, synthetic half | `python scripts/run_experiment.py --config configs/experiments/gmc_ablation.yaml` |
| Section 5.5 | EMGI horizon G sweep (2–60), BoT-SORT, synthetic half. The warp vs. linear interpolation runs of the same config are not in the paper | `python scripts/run_experiment.py --config configs/experiments/gap_ablation.yaml` |
| Section 5.5 | EMTS warped-IoU threshold τ sweep (0.00–0.55), BoT-SORT. This config covers the real half only | `python scripts/run_experiment.py --config configs/experiments/tau_ablation.yaml` |
| Table 3, Section 5.3 | Metrics per occlusion stratum, plus the combined 0–100 % table and Wilcoxon / Holm tests (protocol in Section 3.4) | `python scripts/run_experiment.py --config configs/experiments/occlusion.yaml` |
| Section 4 | Warp accuracy against the ground-truth motion. The paper reports the one-frame error and the effect of masking the pods; the errors after K > 1 frames, failure rates and timings are not in the paper | `python tools/warp_eval.py --seqs data/synthetic/seq_* data/real/verified/seq_* --out outputs/warp_eval --cache_root outputs/warp_eval_cache` |
| Table 1, Sections 3.1–3.2 | Dataset statistics (sequences, frames, boxes, identities) | `python tools/dataset_statistics.py data/real/verified --fps 20` |
| Not in the paper | Bounding-box size distribution | `python tools/bbox_stats.py data/real/verified --out_plots outputs/bbox_plots` |
| Section 5.2 | Correctness of the EMTS merges on the real half (correct / incorrect / undetermined merges, split and merged identities) | `python3 -B analysis/emts_purity/emts_purity.py` — see [analysis/emts_purity/README.md](analysis/emts_purity/README.md) |

FloraTracktor+ is an external tracker: put its outputs in `outputs/<experiment>/<dataset>/tracks/agt/` first
([third_party/README.md](third_party/README.md)). Useful flags: `--steps evaluate` (re-evaluate only),
`--datasets real`, `--sequences seq_0006`, `--out <dir>`.

### Table 2 (real half) and Section 5.2 from the released tracker outputs

[`results/tracker_outputs/real/`](results/tracker_outputs/real/) holds the MOTChallenge outputs of the ten real-half
runs of Table 2 — ByteTrack (`bytetrack`), OC-SORT (`ocsort`), Deep OC-SORT (`deepocsort`), BoT-SORT (`botsort`)
and FloraTracktor+ (`agt`), each as Base (`<tracker>/`) and +EMTS (`<tracker>_stit/`) — in TrackEval layout
(`<folder>/data/seq_XXXX.txt`). They need neither the images nor the trackers. The +EMGI and +EMGI+EMTS rows are not
included; run `main.yaml` for those.

Base and +EMTS rows of the real half of Table 2 (HOTA, IDF1, IDSW, MOTA; requires `pip install -e ".[eval]"`):

```bash
O=results/tracker_outputs/real
python scripts/evaluate.py --gt_root data/real/verified --seqs seq_0001,seq_0006,seq_0007,seq_0008 \
    --entry bytetrack:base=$O/bytetrack/data   --entry bytetrack:emts=$O/bytetrack_stit/data \
    --entry ocsort:base=$O/ocsort/data         --entry ocsort:emts=$O/ocsort_stit/data \
    --entry deepocsort:base=$O/deepocsort/data --entry deepocsort:emts=$O/deepocsort_stit/data \
    --entry botsort:base=$O/botsort/data       --entry botsort:emts=$O/botsort_stit/data \
    --entry agt:base=$O/agt/data               --entry agt:emts=$O/agt_stit/data \
    --out_csv outputs/table2_real/metrics.csv
```

The `COMBINED` rows printed at the end are the Table 2 values (as fractions: `HOTA=0.6023` is 60.23). N_pred is the
number of distinct identities in each sequence, summed over the four sequences (e.g. 942 for BoT-SORT Base, 792
with EMTS).

Section 5.2 (merge correctness) uses the same outputs by default:

```bash
python3 -B analysis/emts_purity/emts_purity.py
```

### README figures

`docs/assets/cocoamot_collage.jpg` and `docs/assets/cocoamot_emts.gif` are generated by the scripts in
[`tools/figures/`](tools/figures/) (Pillow; the GIF also needs `ffmpeg` on the `PATH`). The collage needs the images
(see [data/README.md](data/README.md#downloading-the-images)) and the full ground truth (`ground_truth_full.zip` from
Zenodo, extracted into `data/`); the GIF needs the real images and `results/tracker_outputs/real/`:

```bash
python tools/figures/collage.py  --out docs/assets/cocoamot_collage.jpg
python tools/figures/emts_gif.py --out docs/assets/cocoamot_emts.gif
# or read the images directly from the downloaded Zenodo zips, without extracting them:
python tools/figures/collage.py  --out docs/assets/cocoamot_collage.jpg --zips downloads
python tools/figures/emts_gif.py --out docs/assets/cocoamot_emts.gif  --zips downloads
```

The frames, the GIF segment and the encoding settings are fixed in the scripts (`--help` lists the GIF options), so
both commands reproduce the committed files byte for byte with the same library versions.

### Running stages by hand

```bash
R=data/real/verified
# Optional re-detection: writes outputs/manual/det/<seq>/det.txt. It is NOT used by the next line:
# track.py always reads <seq>/det/det.txt from --dataset, i.e. the published detections.
python scripts/detect.py      --model weights/real_yolo12m/best.pt --dataset $R --out_root outputs/manual/det
python scripts/track.py       --dataset $R --trackers botsort --out_root outputs/manual/tracks
python scripts/compute_warps.py --dataset $R --methods sparseOptFlow --no_mask --cache_root outputs/manual/warps
python scripts/run_emts.py    --input_txt outputs/manual/tracks/botsort/seq_0006.txt --img_dir $R/seq_0006/img1 \
                              --cache_dir outputs/manual/warps/seq_0006 --output_txt outputs/manual/emts/botsort/seq_0006.txt
python scripts/run_emgi.py    --input_txt outputs/manual/emts/botsort/seq_0006.txt --img_dir $R/seq_0006/img1 \
                              --cache_dir outputs/manual/warps/seq_0006 --max_gap 8 --no_mask --output_txt outputs/manual/emts_emgi/botsort/seq_0006.txt
python scripts/evaluate.py    --gt_root $R --seqs seq_0006 \
                              --entry botsort:base=outputs/manual/tracks/botsort --entry botsort:emts_emgi=outputs/manual/emts_emgi/botsort \
                              --out_csv outputs/manual/metrics.csv
python scripts/prepare_gt.py interval --dataset data/synthetic --dst gt/gt_occ_20_40.txt --min_occ 0.2 --max_occ 0.4 --min_wh 0.02
# Illustrative, not runnable as is: replace each "..." with the per-sequence metrics CSV of that bucket
# (output of scripts/evaluate.py), one --bucket per occlusion bucket from 00_20 to 80_100.
python scripts/significance.py --bucket 00_20=... --bucket 80_100=... --test_buckets 00_20,20_40,40_60,60_80 --out_dir outputs/sig
```

## Evaluation protocol

- TrackEval `MotChallenge2DBox`, metrics HOTA, CLEAR, Identity (IoU 0.5), commit `12c8791`.
- Synthetic GT (`data/synthetic/*/gt/gt.txt`): boxes smaller than 2 % of the frame (width or height) or more than
  80 % occluded are class 7, a TrackEval distractor class (ignored, not penalized). The real GT is used as
  annotated: no box is ignored.
- Occlusion buckets: only boxes with occlusion in [lo, hi] (both inclusive) and size ≥ 2 % are evaluated.

## BoT-SORT

All BoT-SORT results use `configs/trackers/botsort.yaml`: Ultralytics BoT-SORT (sparse optical-flow GMC, no ReID)
**plus the static-object velocity prior `static_prior_beta: 0.2`** (and `min_wh_clamp: 5.0`) from the patch.
For vanilla BoT-SORT set both to `0.0`. ByteTrack, OC-SORT and Deep OC-SORT use the stock Ultralytics 8.4.84 configs
(`configs/trackers/{bytetrack,ocsort,deepocsort}.yaml` are byte-identical copies of them).

## Reproducibility notes

- Tracking, EMTS and EMGI are deterministic given the same detections and library versions. RANSAC in the
  camera-motion estimate uses OpenCV's fixed-seed RNG; different OpenCV/NumPy builds can change a few boxes by
  a rounding unit (0.01 px).
- Exact Wilcoxon p-values with tied |deltas| (integer metrics such as IDSW) depend on SciPy: SciPy ≥ 1.13 handles
  ties exactly, SciPy ≤ 1.12 used the tie-free distribution.

## License

- **Code:** MIT ([LICENSE](LICENSE)), except files derived from Ultralytics, which are AGPL-3.0
  ([LICENSES/AGPL-3.0.txt](LICENSES/AGPL-3.0.txt)): `patches/ultralytics_ours.patch`,
  `src/cocoamot/warps/estimators.py` and `configs/trackers/*.yaml`. This code depends on Ultralytics (AGPL-3.0).
- **CocoaMOT dataset** (`data/` and the Zenodo record: synthetic and real, images and annotations, including
  `pre_annotated/` and `ground_truth_full.zip`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Synthetic detector weights** (`weights/synthetic_yolov8m/best.pt`, trained by the authors with Ultralytics):
  AGPL-3.0, published as an asset of a [GitHub Release](https://github.com/jumasaet/cocoamot/releases).
- **Field detector weights** (`weights/real_yolo12m/best.pt`, trained by AIRIX): property of AIRIX, for
  non-commercial research use only, not distributed in this repository; available on request from
  cacaohealth@outlook.com. See [ACKNOWLEDGMENTS.md](ACKNOWLEDGMENTS.md). These terms apply **only** to this one file;
  they do not extend to the dataset, which is CC BY 4.0 regardless of which detector produced its detections.
- **Tracker outputs** (`results/`, e.g. the real-half outputs of Table 2): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), like the dataset.
- **Isaac Sim scenes and 3D plant assets** (created by AIRIX): not released.

## Citation

If you use CocoaMOT in your research, please cite the paper and the dataset:

```bibtex
@inproceedings{saeteros2027cocoamot,
  author    = {Saeteros, Juan and Ar{\'e}valo, Nick J. and Estrada, Michael and
               Vintimilla, Boris X. and Romero, Dennis and Medeiros, Henry},
  title     = {{CocoaMOT}: A Synthetic-Real Benchmark for Tracking Static Fruit from a Moving Camera},
  booktitle = {Proceedings of the International Joint Conference on Computer Vision, Imaging and
               Computer Graphics Theory and Applications (VISIGRAPP 2027) -- VISAPP},
  publisher = {SciTePress},
  year      = {2027},
  note      = {To appear}
}

@dataset{saeteros2026cocoamotdata,
  author    = {Saeteros, Juan and Ar{\'e}valo, Nick J. and Estrada, Michael and
               Vintimilla, Boris X. and Romero, Dennis and Medeiros, Henry},
  title     = {{CocoaMOT}: A Synthetic-Real Multi-Object Tracking Dataset for Cocoa Pods},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23201170},
  url       = {https://doi.org/10.5281/zenodo.23201170}
}
```

FloraTracktor+: B. Hernandez and H. Medeiros, "Multi-Object Tracking in Agricultural Applications using a Vision
Transformer for Spatial Association", *Computers and Electronics in Agriculture*, 226:109379, 2024.
