#!/usr/bin/env python3
"""Bounding-box size statistics (COCO small/medium/large, percentiles) and histograms of a MOT dataset GT.

    python tools/bbox_stats.py data/real/verified --out_plots outputs/bbox_plots
"""

import argparse
import os
import glob
import matplotlib.pyplot as plt
import numpy as np

def process_file(file_path):
    """Read the areas, widths and heights of the boxes of a MOTChallenge file."""
    areas, widths, heights = [], [], []
    try:
        with open(file_path, 'r') as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue

                parts = line.split(',')
                if len(parts) < 6:
                    continue

                try:
                    width = float(parts[4])
                    height = float(parts[5])
                except ValueError:
                    continue

                if width <= 0 or height <= 0:
                    continue

                areas.append(width * height)
                widths.append(width)
                heights.append(height)
    except Exception as e:
        print(f"Error reading {file_path}: {e}")

    return areas, widths, heights

def print_statistics(name, areas, widths, heights, is_global=False):
    """Compute and print the statistics, percentiles and size classes."""
    if not areas:
        print(f"No valid data for {name}.")
        return

    # Convert to numpy arrays for fast computation
    arr_areas = np.array(areas)
    arr_widths = np.array(widths)
    arr_heights = np.array(heights)
    total = len(arr_areas)

    # Basic statistics
    min_area, max_area, avg_area = np.min(arr_areas), np.max(arr_areas), np.mean(arr_areas)
    min_w, max_w, avg_w = np.min(arr_widths), np.max(arr_widths), np.mean(arr_widths)
    min_h, max_h, avg_h = np.min(arr_heights), np.max(arr_heights), np.mean(arr_heights)

    # Standard COCO thresholds
    # Small < 32^2 (1024) | Medium 32^2 - 96^2 (1024-9216) | Large > 96^2 (9216)
    small_mask = arr_areas < 1024
    medium_mask = (arr_areas >= 1024) & (arr_areas <= 9216)
    large_mask = arr_areas > 9216

    num_small = np.sum(small_mask)
    num_medium = np.sum(medium_mask)
    num_large = np.sum(large_mask)

    # Percentiles
    p_areas = np.percentile(arr_areas, [25, 50, 75, 90, 95])
    p_widths = np.percentile(arr_widths, [50, 90])
    p_heights = np.percentile(arr_heights, [50, 90])

    if is_global:
        print("\n" + "=" * 80)
        print(f"  {name}")
        print("=" * 80)
    else:
        print(f"\n[{name}]")

    print(f"Total bounding boxes: {total:,}")
    print(f"  AREA   | Min: {min_area:8.1f} | Mean: {avg_area:8.1f} | Max: {max_area:8.1f}")
    print(f"  WIDTH  | Min: {min_w:8.1f} | Mean: {avg_w:8.1f} | Max: {max_w:8.1f}")
    print(f"  HEIGHT | Min: {min_h:8.1f} | Mean: {avg_h:8.1f} | Max: {max_h:8.1f}\n")

    print(f"  > Size classes (COCO thresholds):")
    print(f"    - Small  (< 32x32 px)       : {num_small:,} ({(num_small/total)*100:.1f}%)")
    print(f"    - Medium (32x32 - 96x96)    : {num_medium:,} ({(num_medium/total)*100:.1f}%)")
    print(f"    - Large  (> 96x96 px)       : {num_large:,} ({(num_large/total)*100:.1f}%)\n")

    print(f"  > AREA percentiles:")
    print(f"    25%: {p_areas[0]:.1f} | 50% (median): {p_areas[1]:.1f} | 75%: {p_areas[2]:.1f} | 90%: {p_areas[3]:.1f} | 95%: {p_areas[4]:.1f}")
    print(f"  > Median size: width={p_widths[0]:.1f} px | height={p_heights[0]:.1f} px")
    print(f"  > 90% of the objects are smaller than: width={p_widths[1]:.1f} px | height={p_heights[1]:.1f} px")

    if not is_global:
        print("-" * 80)

def plot_distributions(name, areas, widths, heights, output_dir):
    """Create and save the area histogram and the width-vs-height scatter plot of the boxes."""
    if not areas:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.hist(areas, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    ax1.set_title(f'Area distribution - {name}')
    ax1.set_xlabel('Area (px²)')
    ax1.set_ylabel('Frequency')
    ax1.grid(True, linestyle='--', alpha=0.6)

    ax2.scatter(widths, heights, alpha=0.3, color='coral', s=10)
    ax2.set_title(f'Width vs height - {name}')
    ax2.set_xlabel('Width (px)')
    ax2.set_ylabel('Height (px)')
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    safe_name = name.replace(" ", "_")
    save_path = os.path.join(output_dir, f"{safe_name}_dist.png")
    plt.savefig(save_path, dpi=150)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Compute bounding-box statistics and plots for a MOT dataset.")
    parser.add_argument("dataset_dir", help="Dataset root with <seq>/gt/gt.txt (e.g. data/real/verified/)")
    parser.add_argument("--out_plots", default="bbox_plots", help="Folder where the plots are saved (default: bbox_plots)")
    args = parser.parse_args()

    search_pattern = os.path.join(args.dataset_dir, "*", "gt", "gt.txt")
    gt_files = sorted(glob.glob(search_pattern))

    if not gt_files:
        print(f"No gt.txt files found with the pattern: {search_pattern}")
        return

    os.makedirs(args.out_plots, exist_ok=True)

    all_areas = []
    all_widths = []
    all_heights = []

    print(f"Analysing: {args.dataset_dir}")
    print(f"Files found: {len(gt_files)}")
    print(f"Plots will be saved to: ./{args.out_plots}/")
    print("-" * 80)

    for file_path in gt_files:
        seq_name = os.path.basename(os.path.dirname(os.path.dirname(file_path)))

        areas, widths, heights = process_file(file_path)

        print_statistics(seq_name, areas, widths, heights, is_global=False)
        plot_distributions(seq_name, areas, widths, heights, args.out_plots)

        all_areas.extend(areas)
        all_widths.extend(widths)
        all_heights.extend(heights)

    if all_areas:
        print_statistics("GLOBAL DATASET SUMMARY", all_areas, all_widths, all_heights, is_global=True)
        plot_distributions("GLOBAL_DATASET", all_areas, all_widths, all_heights, args.out_plots)
    else:
        print("\nNo valid bounding boxes found in the whole dataset.")

if __name__ == "__main__":
    main()
