import os
import sys
import json
import csv
import shutil
import argparse
import multiprocessing
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import Any

# Ensure fork start method is set for safe sub-processing
try:
    multiprocessing.set_start_method('fork', force=True)
except Exception as e:
    pass

def parse_args():
    parser = argparse.ArgumentParser(description="Generate (1 + 2N)-channel inputs using Model1 predictions and percentile thresholds.")
    parser.add_argument("--config", type=str, required=True, help="Path to config file.")
    parser.add_argument("--stats_csv", type=str, required=True, help="Path to volume/area stats CSV.")
    return parser.parse_args()

def load_percentiles(stats_csv_path, config):
    labels_config = config.get("metadata_config", {}).get("labels", {})
    bg_val = int(config.get("stats_config", {}).get("background_value", 0))
    volume_unit = config.get("stats_config", {}).get("volume_unit", "mm3").lower()
    
    foreground_classes = {name: int(val) for name, val in labels_config.items() if int(val) != bg_val}
    
    percentiles = {"1%": {}, "99%": {}}
    with open(stats_csv_path, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows = list(reader)
        
    size_col_suffix = f"_size_{volume_unit}" if volume_unit != "voxels" else "_count_voxels"
    
    for row in rows:
        if row[0] == "1st_percentile":
            for name in foreground_classes.keys():
                col_name = f"{name}_ratio"
                percentiles["1%"][name] = float(row[headers.index(col_name)])
        elif row[0] == "99th_percentile":
            for name in foreground_classes.keys():
                col_name = f"{name}_ratio"
                percentiles["99%"][name] = float(row[headers.index(col_name)])
                
    print(f"Loaded 1% volume ratio thresholds: {percentiles['1%']}")
    print(f"Loaded 99% volume ratio thresholds: {percentiles['99%']}")
    return percentiles

def run_predictions_on_folder(input_folder, output_folder, dataset_id, trainer_name, fold):
    import subprocess
    input_folder = Path(input_folder)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    
    print(f"Running predictions on {input_folder} -> {output_folder}...")
    
    python_code = f"""
import sys
import multiprocessing
try:
    multiprocessing.set_start_method('fork', force=True)
except:
    pass
from nnunetv2.inference.predict_from_raw_data import predict_entry_point
sys.argv = [
    'nnUNetv2_predict',
    '-i', '{str(input_folder)}',
    '-o', '{str(output_folder)}',
    '-d', '{dataset_id}',
    '-c', '2d',
    '-f', '{fold}',
    '-tr', '{trainer_name}',
    '--save_probabilities',
    '--disable_tta'
]
predict_entry_point()
"""
    cmd = [
        sys.executable,
        "-c",
        python_code
    ]
    
    subprocess.run(cmd, check=True)
    print(f"Predictions completed for folder {input_folder}")

def process_case(case_id, original_img_path, npz_path, percentiles, output_base_dir, subset_type, config):
    # Load original image spacing
    img_nib: Any = nib.load(original_img_path)
    zooms = img_nib.header.get_zooms()
    voxel_volume = np.prod(zooms)
    
    # Load predictions probability map
    npz_data = np.load(npz_path)
    probs = npz_data['probabilities'] # Shape: (num_classes, Z, Y, X)
    
    labels_config = config.get("metadata_config", {}).get("labels", {})
    bg_val = int(config.get("stats_config", {}).get("background_value", 0))
    foreground_classes = sorted(
        [(name, int(val)) for name, val in labels_config.items() if int(val) != bg_val],
        key=lambda x: x[1]
    )
    
    # Calculate denominator voxels for ratio based on configuration
    ratio_denominator = config.get("stats_config", {}).get("ratio_denominator", "foreground").lower()
    if ratio_denominator == "total_image":
        denom_voxels = probs[0].size
    else:
        pred_class = np.argmax(probs, axis=0)
        denom_voxels = np.sum(pred_class != bg_val)
        
    hp_channels = {}
    hr_channels = {}
    
    for c_name, c_idx in foreground_classes:
        # Get class probabilities slice (Z, Y, X)
        c_probs = probs[c_idx]
        flat_probs = c_probs.flatten()
        
        # Sort in descending order
        sorted_probs = np.sort(flat_probs)[::-1]
        
        # Calculate target voxel counts using ratio
        ratio_1 = percentiles["1%"][c_name]
        ratio_99 = percentiles["99%"][c_name]
        
        n_1 = int(round(ratio_1 * denom_voxels))
        n_99 = int(round(ratio_99 * denom_voxels))
        
        # Determine thresholds
        th_1 = sorted_probs[min(n_1, len(sorted_probs) - 1)] if n_1 > 0 else 1.0
        th_99 = sorted_probs[min(n_99, len(sorted_probs) - 1)] if n_99 > 0 else 1.0
        
        # Filter layers (Binary Masking)
        hp_array = (c_probs >= th_1).astype(np.float32)
        hr_array = (c_probs >= th_99).astype(np.float32)
        
        # Transpose back to NIfTI spatial shape (X, Y, Z)
        hp_channels[c_name] = hp_array.T
        hr_channels[c_name] = hr_array.T
        
    # Write channels to target directories
    out_img_dir = output_base_dir / subset_type
    out_img_dir.mkdir(parents=True, exist_ok=True)
    
    # Channel 0: Raw scan
    shutil.copy(original_img_path, out_img_dir / f"{case_id}_0000.nii.gz")
    
    # Write HP channels (Channel 1 to N)
    for idx, (c_name, _) in enumerate(foreground_classes, start=1):
        hp_nii = nib.Nifti1Image(hp_channels[c_name].astype(np.float32), img_nib.affine, img_nib.header)
        nib.save(hp_nii, out_img_dir / f"{case_id}_{idx:04d}.nii.gz")
        
    # Write HR channels (Channel N+1 to 2N)
    start_hr_idx = len(foreground_classes) + 1
    for idx, (c_name, _) in enumerate(foreground_classes, start=start_hr_idx):
        hr_nii = nib.Nifti1Image(hr_channels[c_name].astype(np.float32), img_nib.affine, img_nib.header)
        nib.save(hr_nii, out_img_dir / f"{case_id}_{idx:04d}.nii.gz")

def main():
    args = parse_args()
    
    # Load config file
    with open(args.config, 'r') as f:
        config = json.load(f)
        
    dataset101_id = config.get("dataset_id")
    dataset101_name = config.get("dataset_name")
    
    # Allow specifying cascade parameters in config, or use defaults
    cascade_config = config.get("cascade_config", {})
    dataset102_id = cascade_config.get("dataset_id", dataset101_id + 1)
    dataset102_name = cascade_config.get("dataset_name", f"{dataset101_name}_Multichannel")
    trainer_name = cascade_config.get("trainer_name", "nnUNetTrainer_50epochs")
    fold = cascade_config.get("fold", 0)
    
    # Resolve directories
    nnunet_raw = os.environ.get("nnUNet_raw", "nnUNet_data/nnUNet_raw")
    nnunet_preprocessed = os.environ.get("nnUNet_preprocessed", "nnUNet_data/nnUNet_preprocessed")
    nnunet_results = os.environ.get("nnUNet_results", "nnUNet_data/nnUNet_results")
    
    nnunet_raw_dir = Path(config.get("nnunet_raw_dir", nnunet_raw))
    nnunet_preprocessed_dir = Path(config.get("nnunet_preprocessed_dir", nnunet_preprocessed))
    nnunet_results_dir = Path(config.get("nnunet_results_dir", nnunet_results))
    
    # Set nnUNet results path for inference
    os.environ['nnUNet_raw'] = str(nnunet_raw_dir)
    os.environ['nnUNet_preprocessed'] = str(nnunet_preprocessed_dir)
    os.environ['nnUNet_results'] = str(nnunet_results_dir)
    
    raw_dataset101_dir = nnunet_raw_dir / f"Dataset{dataset101_id:03d}_{dataset101_name}"
    dataset102_dir = nnunet_raw_dir / f"Dataset{dataset102_id:03d}_{dataset102_name}"
    
    # Predictions folder for Dataset101
    pred_base_dir = nnunet_raw_dir.parent / f"Dataset{dataset101_id:03d}_predictions"
    pred_tr_dir = pred_base_dir / "imagesTr"
    pred_ts_dir = pred_base_dir / "imagesTs"
    
    # 1. Run full dataset predictions
    run_predictions_on_folder(raw_dataset101_dir / "imagesTr", pred_tr_dir, dataset101_id, trainer_name, fold)
    run_predictions_on_folder(raw_dataset101_dir / "imagesTs", pred_ts_dir, dataset101_id, trainer_name, fold)
    
    # 2. Load volume percentiles
    percentiles = load_percentiles(args.stats_csv, config)
    
    # 3. Create Dataset102 folders
    dataset102_dir.mkdir(parents=True, exist_ok=True)
    (dataset102_dir / "labelsTr").mkdir(parents=True, exist_ok=True)
    
    print(f"\nProcessing cases and building {dataset102_dir.name}...")
    
    # Process imagesTr
    tr_files = sorted(list((raw_dataset101_dir / "imagesTr").glob("*.nii.gz")))
    for i, filepath in enumerate(tr_files):
        # case_id: remove _0000 suffix
        case_id = filepath.name.replace("_0000.nii.gz", "")
        npz_path = pred_tr_dir / f"{case_id}.npz"
        
        process_case(case_id, filepath, npz_path, percentiles, dataset102_dir, "imagesTr", config)
        
        # Copy ground truth label
        shutil.copy(raw_dataset101_dir / "labelsTr" / f"{case_id}.nii.gz", dataset102_dir / "labelsTr" / f"{case_id}.nii.gz")
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(tr_files)} training cases...")
            
    # Process imagesTs (test)
    ts_files = sorted(list((raw_dataset101_dir / "imagesTs").glob("*.nii.gz")))
    for i, filepath in enumerate(ts_files):
        case_id = filepath.name.replace("_0000.nii.gz", "")
        npz_path = pred_ts_dir / f"{case_id}.npz"
        
        process_case(case_id, filepath, npz_path, percentiles, dataset102_dir, "imagesTs", config)
        if (i + 1) % 100 == 0:
            print(f"Processed {i + 1}/{len(ts_files)} testing cases...")
            
    # 4. Generate dataset.json
    labels_config = config.get("metadata_config", {}).get("labels", {})
    bg_val = int(config.get("stats_config", {}).get("background_value", 0))
    foreground_classes = sorted(
        [(name, int(val)) for name, val in labels_config.items() if int(val) != bg_val],
        key=lambda x: x[1]
    )
    
    # Construct channel_names dynamically
    channel_names = {"0": config["metadata_config"]["channel_names"].get("0", "MRI")}
    for idx, (c_name, _) in enumerate(foreground_classes, start=1):
        channel_names[str(idx)] = f"HP_{c_name}"
    start_hr_idx = len(foreground_classes) + 1
    for idx, (c_name, _) in enumerate(foreground_classes, start=start_hr_idx):
        channel_names[str(idx)] = f"HR_{c_name}"
        
    dataset_json = {
        "channel_names": channel_names,
        "labels": labels_config,
        "numTraining": len(tr_files),
        "file_ending": ".nii.gz"
    }
    with open(dataset102_dir / "dataset.json", 'w') as f:
        json.dump(dataset_json, f, indent=4)
        
    # 5. Copy custom splits file so Dataset102 inherits fold splits
    preprocessed101_dir = nnunet_preprocessed_dir / f"Dataset{dataset101_id:03d}_{dataset101_name}"
    preprocessed102_dir = nnunet_preprocessed_dir / f"Dataset{dataset102_id:03d}_{dataset102_name}"
    preprocessed102_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(
        preprocessed101_dir / "splits_final.json",
        preprocessed102_dir / "splits_final.json"
    )
    
    print(f"\n{dataset102_dir.name} successfully compiled!")
    print(f"Dataset location: {dataset102_dir}")
    print(f"Splits copied to: {preprocessed102_dir / 'splits_final.json'}")

if __name__ == '__main__':
    main()
