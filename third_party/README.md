# Third-party baselines and data

## FloraTracktor+ (external tracker, `agt`)

FloraTracktor+ (B. Hernandez and H. Medeiros, "Multi-Object Tracking in Agricultural Applications using a Vision
Transformer for Spatial Association", *Computers and Electronics in Agriculture*, 226:109379, 2024) is the fifth
tracker of the paper. It is not part of this repository; its outputs are consumed as files. In the code, configs and
output folders it is called `agt`.

1. Get FloraTracktor+ from [https://github.com/Computer-Vision-and-Robotic-Perception/ag-tracking](https://github.com/Computer-Vision-and-Robotic-Perception/ag-tracking)
   (the exact commit used for the paper was not recorded).
2. Run it on the CocoaMOT detections. On both halves (synthetic and real) the paper uses the repository's default
   configuration, except for a confidence threshold of **0.05** and a max track age of **30**.
   The real-half outputs of Table 2 (Base and +EMTS) are released in
   [`results/tracker_outputs/real/agt/`](../results/tracker_outputs/real/agt/) and
   [`results/tracker_outputs/real/agt_stit/`](../results/tracker_outputs/real/agt_stit/).
3. FloraTracktor+ writes `seq001.txt, seq006.txt, ...`. Rename them to the dataset sequence names and place them
   where the experiment runner expects external trackers:

   ```bash
   # e.g. for experiment "main", dataset "real"
   mkdir -p outputs/main/real/tracks/agt
   for f in agt_out/seq*.txt; do n=$(basename "$f" .txt); n=${n#seq}; cp "$f" "outputs/main/real/tracks/agt/seq_0$n.txt"; done
   ```

`run_experiment.py` stops with an explicit error if an `external_trackers` entry has no result files.

## AppleMOTS (optional, not used in the paper)

AppleMOTS (S. De Jong et al., "APPLE MOTS: Detection, segmentation and tracking of homogeneous objects using
MOTS", *IEEE Robotics and Automation Letters*, 7(4), 2022) is **not used in the paper**.
`configs/experiments/main.yaml` can still evaluate it as an extra dataset. It is **not redistributed** here or in
the CocoaMOT Zenodo record, and must be obtained from its original authors, under their terms.

1. Sequences used by `main.yaml`: testing split `0006, 0007, 0008, 0010, 0011, 0012`.
2. Arrange them as `data/applemot/<seq>/{img1/, gt/gt.txt, det/det.txt, seqinfo.ini}` (MOTChallenge layout,
   see the main README). You have to provide `gt.txt` and `det.txt` yourself.
