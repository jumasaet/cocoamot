# Acknowledgments

## AIRIX

We gratefully acknowledge [AIRIX](https://www.airixtech.com/) for supporting this research in two key ways:
1. Creating the 3D plant assets (cocoa trees, cocoa pods, foliage, and related environmental elements) used to
   build the synthetic environment in NVIDIA Isaac Sim, which the authors used to generate the synthetic CocoaMOT
   video sequences. The Isaac Sim scenes and these 3D assets are **not released**.
2. Training the field detector (`weights/real_yolo12m/best.pt`, YOLOv12m) used to pre-annotate the real sequences
   and to produce their cached detections.

**Field detector weights:** these weights belong to AIRIX. They are not distributed in this repository and are
available on request from cacaohealth@outlook.com, for non-commercial research use only. AIRIX's terms: "The
provided model weights... are released strictly for academic, educational, and non-commercial research purposes.
Any commercial deployment, redistribution, or derivation requires prior written consent from the AIRIX project."
These terms apply **exclusively** to the AIRIX field detector weights (`weights/real_yolo12m/best.pt`). They do
**not** apply to the CocoaMOT dataset (synthetic or real), which is released under CC BY 4.0, nor to the synthetic
detector weights (`weights/synthetic_yolov8m/best.pt`, trained by the authors), which are released under
AGPL-3.0 — see the [License section of the README](README.md#license).

The AIRIX detector allowed us to efficiently pre-annotate the real CocoaMOT video sequences. The pre-annotations
of the verified sequences were subsequently corrected and manually verified in full by the authors of the paper.
The scene generation, simulation pipeline, synthetic dataset rendering, and real dataset capture/verification are
original contributions of the authors.

## Third-party software and data

- [Ultralytics](https://github.com/ultralytics/ultralytics) 8.4.84 (AGPL-3.0): detectors and trackers
  (BoT-SORT, ByteTrack, OC-SORT, Deep OC-SORT). Patched by `patches/ultralytics_ours.patch`.
- [TrackEval](https://github.com/JonathonLuiten/TrackEval) (MIT), commit `12c8791`: HOTA / CLEAR / Identity.
- [kornia](https://github.com/kornia/kornia) (Apache-2.0): LoFTR and DISK + LightGlue matchers.
- [XFeat](https://github.com/verlab/accelerated_features) (Apache-2.0), loaded with `torch.hub`.
- FloraTracktor+ (called `agt` in the code) and AppleMOTS: see `third_party/README.md`.
