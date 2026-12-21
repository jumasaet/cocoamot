#!/usr/bin/env python3
"""Dataset statistics (sequences, frames, boxes, ids, duration) of a MOTChallenge dataset.

    python tools/dataset_statistics.py data/real/verified --fps 20
"""

import os
import glob
import configparser
import argparse



def get_dataset_metrics(dataset_path, fps):
    total_bboxes = 0
    total_frames = 0
    total_unique_ids = 0
    total_sequences = 0
    resolutions = set()

    # Every sub-folder of the dataset root is a candidate sequence (it must contain seqinfo.ini and gt/gt.txt)
    seq_dirs = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])

    print(f"Processing dataset: {dataset_path}")
    print("-" * 60)
    print(f"{'Sequence':<15} | {'Frames':<8} | {'BBoxes':<8} | {'Unique IDs':<10} | {'Resolution'}")
    print("-" * 60)

    for seq_name in seq_dirs:
        seq_path = os.path.join(dataset_path, seq_name)
        seqinfo_path = os.path.join(seq_path, 'seqinfo.ini')
        gt_path = os.path.join(seq_path, 'gt', 'gt.txt')

        # Skip folders that are not valid MOT sequences
        if not os.path.exists(seqinfo_path) or not os.path.exists(gt_path):
            continue

        total_sequences += 1

        # 1. Resolution and number of frames from seqinfo.ini
        config = configparser.ConfigParser()
        config.read(seqinfo_path)

        try:
            w = config['Sequence']['imWidth']
            h = config['Sequence']['imHeight']
            seq_frames = int(config['Sequence']['seqLength'])
            resolutions.add(f"{w}x{h}")
        except KeyError:
            print(f"Error reading {seqinfo_path}, check its format.")
            continue

        total_frames += seq_frames

        # 2. Boxes and identities from gt.txt
        seq_bboxes = 0
        seq_ids = set()

        with open(gt_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 2:
                    seq_bboxes += 1
                    # In MOT15/16/17/20 the object id is the second column (index 1)
                    obj_id = parts[1]
                    seq_ids.add(obj_id)

        total_bboxes += seq_bboxes
        # IDs are unique per sequence, so the per-sequence counts are summed
        num_seq_ids = len(seq_ids)
        total_unique_ids += num_seq_ids

        print(f"{seq_name:<15} | {seq_frames:<8} | {seq_bboxes:<8} | {num_seq_ids:<10} | {w}x{h}")

    print("-" * 60)

    # 3. Total duration
    total_duration_sec = total_frames / fps
    total_duration_min = total_duration_sec / 60

    # 4. Final report
    print("\n" + "=" * 30)
    print("GLOBAL DATASET METRICS")
    print("=" * 30)
    print(f"Total sequences  : {total_sequences}")
    print(f"Resolution(s)    : {', '.join(resolutions)}")
    print(f"Total frames     : {total_frames}")
    print(f"Total boxes      : {total_bboxes}")
    print(f"Total unique IDs : {total_unique_ids} (summed over sequences)")
    print(f"FPS used         : {fps}")
    print(f"Total duration   : {total_duration_sec:.2f} seconds ({total_duration_min:.2f} minutes)")
    print("=" * 30)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Compute the statistics of a dataset in MOTChallenge format.")
    parser.add_argument('path', type=str, help="Dataset root with <seq>/seqinfo.ini and <seq>/gt/gt.txt")
    parser.add_argument('--fps', type=float, default=20.0, help="Frame rate (FPS) of the dataset")
    args = parser.parse_args()

    get_dataset_metrics(args.path, args.fps)
