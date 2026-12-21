# Correctness of the EMTS merges — real CocoaMOT (4 sequences)

This is the analysis behind the merge-correctness figures of Section 5.2 of the paper. It runs on **existing**
tracker outputs: no tracker or EMTS run is repeated, and no input file is modified.

To reproduce (needs only numpy and scipy; all inputs are in the repository):

```bash
python3 -B analysis/emts_purity/emts_purity.py
```

This rewrites the three CSV files of this folder (use `--out_dir` to write them elsewhere).

## Data used

- **GT:** `data/real/verified/seq_{0001,0006,0007,0008}/gt/gt.txt` (default `--gt_root`). It is byte-identical to
  the ground truth used for the TrackEval evaluation of the paper. Every box has class 1; no box is ignored.
- **Trackers:** the Base and +EMTS outputs of the paper's real-half runs, in
  [`results/tracker_outputs/real/`](../../results/tracker_outputs/real/) (default `--trk_root`; TrackEval layout,
  `<folder>/data/seq_XXXX.txt`), with these folders:

| Tracker | Base | +EMTS |
|---|---|---|
| ByteTrack | `bytetrack` | `bytetrack_stit` |
| OC-SORT | `ocsort` | `ocsort_stit` |
| DeepOC-SORT | `deepocsort` | `deepocsort_stit` |
| BoT-SORT | `botsort` | `botsort_stit` |
| FloraTracktor+ | `agt` | `agt_stit` |

Evaluating these folders with TrackEval reproduces the Base and +EMTS rows (HOTA, IDF1, IDSW, MOTA) of the real half
in Table 2 of the paper, and their identity counts match its N_pred column — see "Reproducing the paper" in the
[root README](../../README.md#reproducing-the-paper).

## Results (sum over the 4 sequences)

| Tracker | Merges | % correct | % incorrect | % undetermined | (a) Base | (a) EMTS | (b) Base | (b) EMTS | GT IDs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ByteTrack | 304 | 60.20 | 14.14 | 25.66 | 153 | 126 | 84 | 105 | 638 |
| OC-SORT | 257 | 59.14 | 13.62 | 27.24 | 146 | 125 | 89 | 109 | 638 |
| DeepOC-SORT | 256 | 60.94 | 15.62 | 23.44 | 143 | 121 | 83 | 105 | 638 |
| BoT-SORT | 150 | 54.00 | 11.33 | 34.67 | 133 | 123 | 115 | 126 | 638 |
| FloraTracktor+ | 447 | 45.19 | 10.74 | 44.07 | 198 | 178 | 247 | 251 | 638 |

- (a) = GT IDs matched to 2 or more distinct predicted IDs (fragmentation).
- (b) = predicted IDs matched to 2 or more distinct GT IDs (contamination).
- **Check:** the total number of GT IDs is 638 (363 + 58 + 101 + 116).

Excluding the undetermined merges, the precision of the merges (correct / (correct + incorrect)) is:
ByteTrack 81.0 %, OC-SORT 81.3 %, DeepOC-SORT 79.6 %, BoT-SORT 82.7 %, FloraTracktor+ 80.8 %.

For every tracker EMTS lowers (a), i.e. it reduces fragmentation, and raises (b), because some merges join
different objects. Change of (a) / (b) from Base to +EMTS: ByteTrack −27 / +21, OC-SORT −21 / +20,
DeepOC-SORT −22 / +22, BoT-SORT −10 / +11 and FloraTracktor+ −20 / +4. For FloraTracktor+, 44 % of the merges are
undetermined: 736 of its 1,783 base IDs are never matched to the GT with IoU ≥ 0.5.

## Method

1. **Per-frame matching:** Hungarian assignment (`scipy.optimize.linear_sum_assignment`) maximising the IoU between
   GT and predicted boxes. Before the assignment, IoU values < 0.5 are set to 0, as TrackEval does, so that a
   sub-threshold pair never takes up a box; only pairs with IoU ≥ 0.5 are accepted. Since the boxes of Base and
   +EMTS are identical, the matching is the same for both configurations. Check: the number of matched pairs equals
   TrackEval's `CLR_TP` exactly on the sequences that were checked (ByteTrack, BoT-SORT and FloraTracktor+).
2. **GT of each predicted ID:** the GT ID with the most matched frames. Ties (≤ 13 per sequence) are broken by taking
   the smallest GT ID. An ID that is never matched is labelled "no GT".
3. **Merges:** for each tracker × sequence pair, Base and +EMTS were checked to have the same rows
   (frame, x, y, w, h, conf), with a tolerance of 1e-6, no duplicate rows and a single EMTS ID per base ID.
   All 20 checks passed. The base fragments that share an EMTS ID are sorted by their first frame, and each
   consecutive pair counts as one merge. No pair of merged fragments overlaps in time, and
   merges = base IDs − EMTS IDs in every sequence. Each merge is:
   - **correct** if both fragments have the same GT ID;
   - **incorrect** if they have different GT IDs;
   - **undetermined** if at least one of them has "no GT".
4. **(a) and (b)** are computed over all matched pairs (not only over the majority assignment), per sequence, and
   then summed.

## Files

- `emts_purity.py`: the script; it only uses numpy and scipy.
- `emts_purity_summary.csv`: the table above, plus absolute counts and diagnostic columns.
- `emts_purity_per_sequence.csv`: the same, per sequence.
- `emts_fusions.csv`: one row per merge, with the base IDs, their frame intervals, the gap between them, the GT IDs
  and the label.

Column names: `n_merges` = number of merges; `correct` / `incorrect` / `undetermined` = merge counts by label
(`pct_` = percentage, `n_` = count); `a_*` / `b_*` = (a) / (b) above for Base and +EMTS; `base_ids_no_gt` = base IDs
never matched to the GT; `majority_ties` = predicted IDs whose majority GT ID was a tie. In `emts_fusions.csv`,
`label` is `correct`, `incorrect` or `undetermined`, and `gap` is the number of frames between the two fragments.
