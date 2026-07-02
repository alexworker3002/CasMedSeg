import os
import sys
import json
import csv
import shutil
import argparse
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Any

def parse_args():
    parser = argparse.ArgumentParser(description="Postprocess Model2 predictions using 50% percentile volume ratio from Ground Truth.")
    parser.add_argument("--probs_dir", type=str, required=True, help="Directory containing Model2 saved probability npz files.")
    parser.add_argument("--stats_csv", type=str, required=True, help="Path to label volume stats CSV.")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save final postprocessed binary predictions.")
    parser.add_argument("--config", type=str, required=True, help="Path to config file.")
    return parser.parse_args()

def load_percentiles(stats_csv_path, config):
    labels_config = config.get("metadata_config", {}).get("labels", {})
    bg_val = int(config.get("stats_config", {}).get("background_value", 0))
    
    foreground_classes = {name: int(val) for name, val in labels_config.items() if int(val) != bg_val}
    
    percentiles = {"50%": {}}
    with open(stats_csv_path, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = list(reader)
        
    for row in rows:
        if row[0] == "50th_percentile":
            for name in foreground_classes.keys():
                col_name = f"{name}_ratio"
                percentiles["50%"][name] = float(row[headers.index(col_name)])
                
    print(f"Loaded 50% volume ratio thresholds: {percentiles['50%']}")
    return percentiles

def main():
    args = parse_args()
    
    with open(args.config, 'r') as f:
        config = json.load(f)
        
    dataset101_id = config.get("dataset_id")
    dataset101_name = config.get("dataset_name")
    labels_config = config.get("metadata_config", {}).get("labels", {})
    bg_val = int(config.get("stats_config", {}).get("background_value", 0))
    
    foreground_classes = sorted(
        [(name, int(val)) for name, val in labels_config.items() if int(val) != bg_val],
        key=lambda x: x[1]
    )
    
    percentiles = load_percentiles(args.stats_csv, config)
    
    # Resolve directories
    nnunet_raw = os.environ.get("nnUNet_raw", "nnUNet_data/nnUNet_raw")
    nnunet_raw_dir = Path(config.get("nnunet_raw_dir", nnunet_raw))
    raw_dataset101_dir = nnunet_raw_dir / f"Dataset{dataset101_id:03d}_{dataset101_name}"
    
    probs_dir = Path(args.probs_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    npz_files = sorted(list(probs_dir.glob("*.npz")))
    if not npz_files:
        print(f"No .npz files found in {probs_dir}")
        return
        
    print(f"Postprocessing {len(npz_files)} predictions...")
    
    for filepath in npz_files:
        case_id = filepath.name.replace(".npz", "")
        
        # Load corresponding original scan as geometry reference
        ref_img_path = raw_dataset101_dir / "imagesTs" / f"{case_id}_0000.nii.gz"
        if not ref_img_path.exists():
            ref_img_path = raw_dataset101_dir / "imagesTr" / f"{case_id}_0000.nii.gz"
            
        if not ref_img_path.exists():
            print(f"Warning: Could not find reference image for {case_id} in raw dataset. Skipping.")
            continue
            
        ref_nib: Any = nib.load(str(ref_img_path))
        
        # Load predicted probabilities
        npz_data = np.load(filepath)
        probs = npz_data['probabilities']  # (num_classes, Z, Y, X)
        
        num_classes, Z, Y, X = probs.shape
        
        # Initialize output segmentations
        pred_seg = np.full((Z, Y, X), bg_val, dtype=np.int32)
        max_active_prob = np.full((Z, Y, X), -1.0, dtype=np.float32)
        
        # Calculate denominator voxels for ratio based on configuration
        ratio_denominator = config.get("stats_config", {}).get("ratio_denominator", "foreground").lower()
        if ratio_denominator == "total_image":
            denom_voxels = probs[0].size
        else:
            pred_class = np.argmax(probs, axis=0)
            denom_voxels = np.sum(pred_class != bg_val)
            
        for c_name, c_idx in foreground_classes:
            c_probs = probs[c_idx]
            flat_probs = c_probs.flatten()
            sorted_probs = np.sort(flat_probs)[::-1]
            
            ratio_50 = percentiles["50%"][c_name]
            n_50 = int(round(ratio_50 * denom_voxels))
            
            th_50 = sorted_probs[min(n_50, len(sorted_probs) - 1)] if n_50 > 0 else 1.0
            
            active_mask = (c_probs >= th_50)
            better_prob = active_mask & (c_probs > max_active_prob)
            pred_seg[better_prob] = c_idx
            max_active_prob[better_prob] = c_probs[better_prob]
            
        # Transpose back to spatial shape (X, Y, Z) matching the original image
        pred_seg_spatial = pred_seg.T
        
        # Save postprocessed NIfTI prediction
        out_nii = nib.Nifti1Image(pred_seg_spatial.astype(np.uint8), ref_nib.affine, ref_nib.header)
        nib.save(out_nii, output_dir / f"{case_id}.nii.gz")
        
    print(f"Model2 postprocessing completed. Results saved to {output_dir}")

if __name__ == '__main__':
    main()
