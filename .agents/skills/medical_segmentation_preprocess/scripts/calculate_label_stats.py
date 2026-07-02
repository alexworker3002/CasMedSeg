import os
import sys
import json
import csv
import argparse
import numpy as np
import nibabel as nib
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Fully generalized label statistics (volume/area/voxels & ratios) generator.")
    parser.add_argument("--config", type=str, required=True, help="Path to the JSON configuration file.")
    parser.add_argument("--output", type=str, required=True, help="Target path to save the output CSV statistics file.")
    return parser.parse_args()

def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)

def run_statistics(config, output_csv_path):
    output_csv = Path(output_csv_path)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    
    # Resolve target root and label folder dynamically
    nnunet_raw = os.environ.get("nnUNet_raw", "nnUNet_data/nnUNet_raw")
    if "target_dir" in config:
        target_dir = Path(config["target_dir"])
    else:
        dataset_name = f"Dataset{config['dataset_id']:03d}_{config['dataset_name']}"
        nnunet_raw_dir = Path(config.get("nnunet_raw_dir", nnunet_raw))
        target_dir = nnunet_raw_dir / dataset_name
        
    layout = config.get("target_layout", {})
    labels_tr_rel = layout.get("labels_tr_rel", "labelsTr")
    labels_dir = target_dir / labels_tr_rel
    
    # Resolve label structure dynamically from metadata_config
    metadata = config.get("metadata_config", {})
    labels_config = metadata.get("labels", {})
    
    # Load stats specific config
    stats_config = config.get("stats_config", {})
    volume_unit = stats_config.get("volume_unit", "mm3").lower()
    ratio_denominator = stats_config.get("ratio_denominator", "foreground").lower()
    bg_val = int(stats_config.get("background_value", 0))
    
    # Map integer label to string name, skipping background
    label_mapping = {}
    for name, val in labels_config.items():
        val_int = int(val)
        if val_int != bg_val:
            label_mapping[val_int] = name
            
    if not label_mapping:
        print("Error: No foreground labels configured in metadata_config.labels.")
        sys.exit(1)
        
    # Find all NIfTI label files
    label_files = sorted(list(labels_dir.glob("*.nii.gz")))
    if not label_files:
        print(f"Error: No label files (*.nii.gz) found under {labels_dir}")
        sys.exit(1)
        
    print(f"Analyzing {len(label_files)} label files in {labels_dir}...")
    print(f"Configured foreground classes: {list(label_mapping.values())}")
    print(f"Background value: {bg_val}, Output unit: {volume_unit}, Ratio denominator: {ratio_denominator}")
    
    stats = []
    
    # Accumulators for percentile calculation
    metric_accumulators = {f"{name}_size": [] for name in label_mapping.values()}
    for name in label_mapping.values():
        metric_accumulators[f"{name}_ratio"] = []
    metric_accumulators["foreground_size"] = []

    for i, filepath in enumerate(label_files):
        case_id = filepath.name.replace(".nii.gz", "")
        
        from typing import Any
        img: Any = nib.load(filepath)
        data = img.get_fdata()
        zooms = img.header.get_zooms()
        
        # Determine dimensionality and spacing size dynamically
        dim = len(zooms)
        voxel_metric = np.prod(zooms) # Volume for 3D, Area for 2D
        
        # Calculate metric scale factor dynamically
        if volume_unit == "voxels":
            scale = 1.0
        elif volume_unit in ["cm3", "ml"]:
            scale = voxel_metric / 1000.0  # mm3 to cm3/ml
        elif volume_unit == "cm2":
            scale = voxel_metric / 100.0   # mm2 to cm2
        else:
            scale = voxel_metric            # defaults to mm3/mm2
            
        # Calculate voxel counts for each class
        case_counts = {}
        fg_count = 0
        for val_int, name in label_mapping.items():
            count = np.sum(data == val_int)
            case_counts[name] = count
            fg_count += count
            
        total_image_voxels = np.prod(data.shape)
        
        case_stats = {"case_id": case_id}
        fg_size = fg_count * scale
        case_stats["foreground_size"] = fg_size
        metric_accumulators["foreground_size"].append(fg_size)
        
        # Determine denominator count for ratio calculations
        if ratio_denominator == "total_image":
            denom_count = total_image_voxels
        else:
            denom_count = fg_count  # default: foreground
            
        for name in label_mapping.values():
            count = case_counts[name]
            size = count * scale
            ratio = count / denom_count if denom_count > 0 else 0.0
            
            case_stats[f"{name}_size"] = size
            case_stats[f"{name}_ratio"] = ratio
            
            metric_accumulators[f"{name}_size"].append(size)
            metric_accumulators[f"{name}_ratio"].append(ratio)
            
        stats.append(case_stats)
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(label_files)} cases...")

    # Calculate 1%, 50% and 99% percentiles for each column
    p1_stats = {"case_id": "1st_percentile"}
    p50_stats = {"case_id": "50th_percentile"}
    p99_stats = {"case_id": "99th_percentile"}
    
    p1_stats["foreground_size"] = np.percentile(metric_accumulators["foreground_size"], 1)
    p50_stats["foreground_size"] = np.percentile(metric_accumulators["foreground_size"], 50)
    p99_stats["foreground_size"] = np.percentile(metric_accumulators["foreground_size"], 99)
    
    for name in label_mapping.values():
        p1_stats[f"{name}_size"] = np.percentile(metric_accumulators[f"{name}_size"], 1)
        p50_stats[f"{name}_size"] = np.percentile(metric_accumulators[f"{name}_size"], 50)
        p99_stats[f"{name}_size"] = np.percentile(metric_accumulators[f"{name}_size"], 99)
        
        p1_stats[f"{name}_ratio"] = np.percentile(metric_accumulators[f"{name}_ratio"], 1)
        p50_stats[f"{name}_ratio"] = np.percentile(metric_accumulators[f"{name}_ratio"], 50)
        p99_stats[f"{name}_ratio"] = np.percentile(metric_accumulators[f"{name}_ratio"], 99)

    # Dynamic column naming based on selected unit
    size_col_name = f"_size_{volume_unit}" if volume_unit != "voxels" else "_count_voxels"
    
    headers = ["case_id"]
    for name in sorted(label_mapping.values()):
        headers.append(f"{name}{size_col_name}")
        headers.append(f"{name}_ratio")
    headers.append(f"foreground{size_col_name}")

    # Save output to CSV
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        
        # Write case rows
        for s in stats:
            row = [s["case_id"]]
            for name in sorted(label_mapping.values()):
                row.append(s[f"{name}_size"])
                row.append(s[f"{name}_ratio"])
            row.append(s["foreground_size"])
            writer.writerow(row)
            
        # Write percentile rows
        for p_stats in [p1_stats, p50_stats, p99_stats]:
            row = [p_stats["case_id"]]
            for name in sorted(label_mapping.values()):
                row.append(p_stats[f"{name}_size"])
                row.append(p_stats[f"{name}_ratio"])
            row.append(p_stats["foreground_size"])
            writer.writerow(row)

    # Print summaries
    print("\n--- Summary Statistics ---")
    for name in sorted(label_mapping.values()):
        p1_s = p1_stats[f"{name}_size"]
        p50_s = p50_stats[f"{name}_size"]
        p99_s = p99_stats[f"{name}_size"]
        p1_r = p1_stats[f"{name}_ratio"]
        p50_r = p50_stats[f"{name}_ratio"]
        p99_r = p99_stats[f"{name}_ratio"]
        print(f"{name:<10} Size 1st: {p1_s:.2f} {volume_unit}, 50th: {p50_s:.2f} {volume_unit}, 99th: {p99_s:.2f} {volume_unit}")
        print(f"{name:<10} Ratio  1st: {p1_r:.4f}, 50th: {p50_r:.4f}, 99th: {p99_r:.4f}")
    print(f"Foreground Size 1st: {p1_stats['foreground_size']:.2f} {volume_unit}, 50th: {p50_stats['foreground_size']:.2f} {volume_unit}, 99th: {p99_stats['foreground_size']:.2f} {volume_unit}")
    print(f"\nStats successfully exported to {output_csv}")

if __name__ == '__main__':
    args = parse_args()
    try:
        args_dict = vars(args)
        config = load_config(args_dict['config'])
        run_statistics(config, args_dict['output'])
    except Exception as e:
        import traceback
        print("Error during execution:")
        traceback.print_exc()
        sys.exit(1)
