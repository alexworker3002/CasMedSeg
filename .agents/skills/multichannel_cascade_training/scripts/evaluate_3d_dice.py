import os
import sys
import json
import argparse
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Any

def parse_args():
    parser = argparse.ArgumentParser(description="Calculate 3D Dice score for segmentation predictions.")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory containing ground truth .nii.gz files.")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory containing predicted .nii.gz files.")
    parser.add_argument("--config", type=str, required=True, help="Path to project config file.")
    parser.add_argument("--output_report", type=str, default=None, help="Path to save markdown evaluation report.")
    return parser.parse_args()

def calculate_3d_dice(gt_arr: np.ndarray, pred_arr: np.ndarray, label_idx: int) -> float:
    gt_mask = (gt_arr == label_idx)
    pred_mask = (pred_arr == label_idx)
    
    intersection = np.sum(gt_mask & pred_mask)
    sum_gt = np.sum(gt_mask)
    sum_pred = np.sum(pred_mask)
    
    if sum_gt == 0 and sum_pred == 0:
        return 1.0
    elif sum_gt == 0 or sum_pred == 0:
        return 0.0
    else:
        return float(2.0 * intersection / (sum_gt + sum_pred))

def main():
    args = parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = json.load(f)
        
    labels_config = config.get("metadata_config", {}).get("labels", {})
    bg_val = int(config.get("stats_config", {}).get("background_value", 0))
    foreground_classes = sorted(
        [(name, int(val)) for name, val in labels_config.items() if int(val) != bg_val],
        key=lambda x: x[1]
    )
    
    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)
    
    gt_files = sorted(list(gt_dir.glob("*.nii.gz")))
    if not gt_files:
        print(f"Error: No ground truth NIfTI files found in {gt_dir}")
        sys.exit(1)
        
    results = []
    
    print(f"Evaluating predictions on {len(gt_files)} cases...")
    for gt_file in gt_files:
        case_id = gt_file.name.replace(".nii.gz", "")
        pred_file = pred_dir / f"{case_id}.nii.gz"
        
        if not pred_file.exists():
            print(f"Warning: Prediction file not found for {case_id} at {pred_file}. Skipping.")
            continue
            
        try:
            gt_nib: Any = nib.load(str(gt_file))
            gt_arr = gt_nib.get_fdata().astype(np.int32)
            
            pred_nib: Any = nib.load(str(pred_file))
            pred_arr = pred_nib.get_fdata().astype(np.int32)
            
            case_dice: dict[str, Any] = {"case_id": case_id}
            for c_name, c_idx in foreground_classes:
                dice = calculate_3d_dice(gt_arr, pred_arr, c_idx)
                case_dice[c_name] = dice
                
            # Average Dice across all foreground classes for this case
            case_dice["mean_foreground"] = float(np.mean([case_dice[c_name] for c_name, _ in foreground_classes]))
            results.append(case_dice)
        except Exception as e:
            print(f"Error processing case {case_id}: {e}")
            
    if not results:
        print("No cases evaluated successfully.")
        return
        
    # Calculate class-wise and overall means across all cases
    class_means = {}
    for c_name, _ in foreground_classes:
        class_means[c_name] = float(np.mean([r[c_name] for r in results]))
    overall_mean = float(np.mean([r["mean_foreground"] for r in results]))
    
    # Print results summary
    print("\n================ Evaluation Results (3D Dice) ================")
    for c_name in class_means:
        print(f"Class {c_name:<15}: {class_means[c_name]:.4f}")
    print("--------------------------------------------------------------")
    print(f"Overall Mean Dice     : {overall_mean:.4f}")
    print("==============================================================")
    
    # Output to markdown report if specified
    if args.output_report:
        report_path = Path(args.output_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        
        lines = []
        lines.append("# Model 3D Dice Evaluation Report\n")
        lines.append(f"- **Ground Truth Source**: `{gt_dir}`")
        lines.append(f"- **Prediction Source**: `{pred_dir}`\n")
        
        lines.append("## Summary Statistics\n")
        lines.append("| Class | Mean 3D Dice |")
        lines.append("| --- | --- |")
        for c_name in sorted(class_means.keys()):
            lines.append(f"| {c_name} | {class_means[c_name]:.4f} |")
        lines.append(f"| **Overall Mean** | **{overall_mean:.4f}** |")
        lines.append("\n")
        
        lines.append("## Detailed Case Results\n")
        headers = ["Case ID"] + [c_name for c_name, _ in foreground_classes] + ["Mean Foreground"]
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        
        for r in sorted(results, key=lambda x: x["case_id"]):
            row = [r["case_id"]]
            for c_name, _ in foreground_classes:
                row.append(f"{r[c_name]:.4f}")
            row.append(f"**{r['mean_foreground']:.4f}**")
            lines.append("| " + " | ".join(row) + " |")
            
        with open(report_path, 'w') as f:
            f.write("\n".join(lines) + "\n")
        print(f"Evaluation report successfully saved to {report_path}")

if __name__ == '__main__':
    main()
