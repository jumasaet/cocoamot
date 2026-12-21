#!/usr/bin/env python3
"""EMTS merge purity on the real CocoaMOT split (read-only analysis of existing outputs).

For each tracker (Base and +EMTS) and each real sequence:
  1. Per-frame Hungarian matching on IoU between GT and predicted boxes; pairs with IoU >= 0.5 are kept.
  2. Each predicted ID gets the GT ID it is matched to in most frames ("no GT" if never matched).
  3. Base and +EMTS outputs are checked to hold identical (frame, box, confidence) rows; the
     ID_base -> ID_EMTS map is built from the aligned rows. A merge (fusion) is every pair of
     temporally consecutive base fragments sharing an EMTS ID, classified as correct / incorrect /
     undetermined from the majority GT IDs of the two fragments.
  4. For Base and +EMTS: (a) GT IDs matched to >= 2 distinct predicted IDs, (b) predicted IDs matched
     to >= 2 distinct GT IDs.

Nothing is re-run and no input is modified; results are written to --out_dir only.

By default the inputs are taken from the repository: the GT from data/real/verified/ and the tracker
outputs of Table 2 (real half, Base and +EMTS) from results/tracker_outputs/real/ (TrackEval layout,
<tracker>/data/seq_XXXX.txt). Both can be overridden with --gt_root and --trk_root.

Usage (from any folder):
    python3 -B analysis/emts_purity/emts_purity.py
"""
import argparse
import csv
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

SEQS = ["seq_0001", "seq_0006", "seq_0007", "seq_0008"]
# Paper name -> (Base folder, +EMTS folder) inside --trk_root. Verified against the real half of Table 2 of
# the paper (TrackEval HOTA / IDF1 / IDSW / MOTA match to two decimals; ID counts match N_pred).
TRACKERS = {
    "ByteTrack": ("bytetrack", "bytetrack_stit"),
    "OC-SORT": ("ocsort", "ocsort_stit"),
    "DeepOC-SORT": ("deepocsort", "deepocsort_stit"),
    "BoT-SORT": ("botsort", "botsort_stit"),
    "FloraTracktor+": ("agt", "agt_stit"),
}
IOU_THR = 0.5
EXPECTED_GT_IDS = 638
TOL = 1e-6  # tolerance when comparing boxes / confidences between Base and +EMTS


class Mismatch(Exception):
    pass


def load_mot(path):
    """Rows of a MOTChallenge file as float array [frame, id, x, y, w, h, conf]."""
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    return a[:, :7].astype(np.float64)


def load_gt(path):
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    # Real split: no ignore class, every box evaluated. Fail loudly if that ever changes.
    if not (np.all(a[:, 6] == 1) and np.all(a[:, 7] == 1)):
        raise ValueError(f"{path}: unexpected conf/class values (ignore boxes present)")
    return a[:, :6].astype(np.float64)


def iou_matrix(a, b):
    """IoU between boxes a (n,4) and b (m,4), xywh."""
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(ax1[:, None], bx1[None]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(ay1[:, None], by1[None]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def match_rows(gt, pred):
    """Per-frame Hungarian matching. Returns list of (gt_row_idx, pred_row_idx).

    IoU below the threshold is set to 0 before the assignment (as TrackEval's CLEAR matching does), so the
    solver never spends a GT box on a sub-threshold pair; only pairs with IoU >= 0.5 are returned.
    """
    gt_by_f, pr_by_f = defaultdict(list), defaultdict(list)
    for i, f in enumerate(gt[:, 0].astype(int)):
        gt_by_f[f].append(i)
    for j, f in enumerate(pred[:, 0].astype(int)):
        pr_by_f[f].append(j)
    pairs = []
    for f, gi in gt_by_f.items():
        pj = pr_by_f.get(f)
        if not pj:
            continue
        gi, pj = np.array(gi), np.array(pj)
        iou = iou_matrix(gt[gi, 2:6], pred[pj, 2:6])
        score = np.where(iou >= IOU_THR - 1e-9, iou, 0.0)
        r, c = linear_sum_assignment(-score)
        for rr, cc in zip(r, c):
            if iou[rr, cc] >= IOU_THR - 1e-9:
                pairs.append((gi[rr], pj[cc]))
    return pairs


def align_base_emts(base, emts, where):
    """Verify Base and +EMTS hold the same (frame, box, conf) rows; return emts_row_for_base_row."""
    if len(base) != len(emts):
        raise Mismatch(f"{where}: {len(base)} rows in Base vs {len(emts)} in +EMTS")
    key_cols = [0, 2, 3, 4, 5, 6]  # frame, x, y, w, h, conf
    ob = np.lexsort(base[:, key_cols][:, ::-1].T)
    oe = np.lexsort(emts[:, key_cols][:, ::-1].T)
    diff = np.abs(base[ob][:, key_cols] - emts[oe][:, key_cols])
    if diff.max() > TOL:
        k = int(np.argmax(diff.max(axis=1)))
        raise Mismatch(f"{where}: rows differ (max |diff| = {diff.max():.6g}); "
                       f"Base row {base[ob[k]].tolist()} vs +EMTS row {emts[oe[k]].tolist()}")
    # Exact duplicate boxes in one frame would make the row alignment ambiguous.
    sk = base[ob][:, key_cols]
    dup = np.all(np.abs(sk[1:] - sk[:-1]) <= TOL, axis=1)
    if dup.any():
        raise Mismatch(f"{where}: {int(dup.sum())} duplicate (frame, box, conf) rows; alignment ambiguous")
    emts_row = np.empty(len(base), dtype=int)
    emts_row[ob] = oe
    return emts_row


def majority_gt(pairs, gt_ids, pred_ids):
    """pred ID -> (majority GT ID, tie flag). Ties broken by the smallest GT ID."""
    cnt = defaultdict(Counter)
    for gi, pj in pairs:
        cnt[pred_ids[pj]][gt_ids[gi]] += 1
    out = {}
    for p, c in cnt.items():
        top = max(c.values())
        winners = sorted(g for g, v in c.items() if v == top)
        out[p] = (winners[0], len(winners) > 1)
    return out


def fragmentation_counts(pairs, gt_ids, pred_ids):
    gt2pred, pred2gt = defaultdict(set), defaultdict(set)
    for gi, pj in pairs:
        gt2pred[gt_ids[gi]].add(pred_ids[pj])
        pred2gt[pred_ids[pj]].add(gt_ids[gi])
    a = sum(1 for s in gt2pred.values() if len(s) >= 2)
    b = sum(1 for s in pred2gt.values() if len(s) >= 2)
    return a, b


def analyse_sequence(gt_path, base_path, emts_path, where):
    gt = load_gt(gt_path)
    base, emts = load_mot(base_path), load_mot(emts_path)
    emts_row = align_base_emts(base, emts, where)

    gt_ids = gt[:, 1].astype(int)
    base_ids = base[:, 1].astype(int)
    emts_ids_on_base = emts[emts_row, 1].astype(int)  # EMTS ID of every Base row

    # ID_base -> ID_EMTS must be a function (EMTS relabels whole fragments).
    b2e = {}
    for b, e in zip(base_ids, emts_ids_on_base):
        if b2e.setdefault(b, e) != e:
            raise Mismatch(f"{where}: Base ID {b} maps to several EMTS IDs ({b2e[b]}, {e})")

    # Boxes are identical, so one matching serves both configurations.
    pairs = match_rows(gt, base)
    maj = majority_gt(pairs, gt_ids, base_ids)

    # Temporal extent of each Base fragment.
    first, last = {}, {}
    for f, b in zip(base[:, 0].astype(int), base_ids):
        first[b] = min(first.get(b, f), f)
        last[b] = max(last.get(b, f), f)

    groups = defaultdict(list)
    for b, e in b2e.items():
        groups[e].append(b)

    fusions = []
    for e, frags in groups.items():
        frags.sort(key=lambda b: (first[b], last[b], b))
        for b1, b2 in zip(frags[:-1], frags[1:]):
            g1, g2 = maj.get(b1, (None, False))[0], maj.get(b2, (None, False))[0]
            if g1 is None or g2 is None:
                label = "undetermined"
            elif g1 == g2:
                label = "correct"
            else:
                label = "incorrect"
            fusions.append({
                "emts_id": e, "base_id_a": b1, "base_id_b": b2,
                "a_first": first[b1], "a_last": last[b1], "b_first": first[b2], "b_last": last[b2],
                "gap": first[b2] - last[b1] - 1,
                "gt_id_a": "" if g1 is None else g1, "gt_id_b": "" if g2 is None else g2,
                "label": label,
            })

    a_base, b_base = fragmentation_counts(pairs, gt_ids, base_ids)
    a_emts, b_emts = fragmentation_counts(pairs, gt_ids, emts_ids_on_base)
    n_base_ids = len(set(base_ids))
    stats = {
        "gt_ids": len(set(gt_ids)),
        "matched_pairs": len(pairs),
        "base_ids": n_base_ids,
        "emts_ids": len(set(emts_ids_on_base)),
        "base_ids_no_gt": n_base_ids - len(maj),
        "majority_ties": sum(1 for _, t in maj.values() if t),
        "fragments_overlapping_in_merge": sum(1 for x in fusions if x["gap"] < 0),
        "a_base": a_base, "a_emts": a_emts, "b_base": b_base, "b_emts": b_emts,
    }
    return stats, fusions


def pct(n, d):
    return round(100.0 * n / d, 2) if d else float("nan")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, "..", ".."))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt_root", default=os.path.join(repo, "data", "real", "verified"),
                    help="folder with seq_XXXX/gt/gt.txt (default: <repo>/data/real/verified)")
    ap.add_argument("--trk_root", default=os.path.join(repo, "results", "tracker_outputs", "real"),
                    help="folder with <tracker>/data/seq_XXXX.txt (default: <repo>/results/tracker_outputs/real)")
    ap.add_argument("--out_dir", default=here, help="where the CSV files are written (default: this folder)")
    args = ap.parse_args()

    per_seq_rows, fusion_rows, summary_rows = [], [], []
    gt_total_ids = None
    for name, (base_dir, emts_dir) in TRACKERS.items():
        tot = Counter()
        n_lab = Counter()
        for seq in SEQS:
            where = f"{name}/{seq}"
            try:
                stats, fus = analyse_sequence(
                    os.path.join(args.gt_root, seq, "gt", "gt.txt"),
                    os.path.join(args.trk_root, base_dir, "data", f"{seq}.txt"),
                    os.path.join(args.trk_root, emts_dir, "data", f"{seq}.txt"),
                    where)
            except Mismatch as exc:
                print(f"STOP: Base and +EMTS do not match -> {exc}", file=sys.stderr)
                sys.exit(2)
            lab = Counter(x["label"] for x in fus)
            per_seq_rows.append({"tracker": name, "sequence": seq, "n_merges": len(fus),
                                 "correct": lab["correct"], "incorrect": lab["incorrect"],
                                 "undetermined": lab["undetermined"], **stats})
            for x in fus:
                fusion_rows.append({"tracker": name, "sequence": seq, **x})
            tot.update(stats)
            n_lab.update(lab)
        n = sum(n_lab.values())
        if gt_total_ids is None:
            gt_total_ids = tot["gt_ids"]
        summary_rows.append({
            "tracker": name,
            "n_merges": n,
            "pct_correct": pct(n_lab["correct"], n),
            "pct_incorrect": pct(n_lab["incorrect"], n),
            "pct_undetermined": pct(n_lab["undetermined"], n),
            "a_base": tot["a_base"], "a_emts": tot["a_emts"],
            "b_base": tot["b_base"], "b_emts": tot["b_emts"],
            "gt_ids_total": tot["gt_ids"],
            "n_correct": n_lab["correct"], "n_incorrect": n_lab["incorrect"],
            "n_undetermined": n_lab["undetermined"],
            "base_ids": tot["base_ids"], "emts_ids": tot["emts_ids"],
            "base_ids_no_gt": tot["base_ids_no_gt"], "majority_ties": tot["majority_ties"],
        })

    os.makedirs(args.out_dir, exist_ok=True)

    def write_csv(fname, rows):
        with open(os.path.join(args.out_dir, fname), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    write_csv("emts_purity_summary.csv", summary_rows)
    write_csv("emts_purity_per_sequence.csv", per_seq_rows)
    write_csv("emts_fusions.csv", fusion_rows)

    ok = gt_total_ids == EXPECTED_GT_IDS
    print(f"GT IDs total: {gt_total_ids} (expected {EXPECTED_GT_IDS}) -> {'OK' if ok else 'MISMATCH'}")
    hdr = ["tracker", "n_merges", "pct_correct", "pct_incorrect", "pct_undetermined",
           "a_base", "a_emts", "b_base", "b_emts", "gt_ids_total"]
    print("\t".join(hdr))
    for r in summary_rows:
        print("\t".join(str(r[h]) for h in hdr))
    if not ok:
        sys.exit(3)


if __name__ == "__main__":
    main()
