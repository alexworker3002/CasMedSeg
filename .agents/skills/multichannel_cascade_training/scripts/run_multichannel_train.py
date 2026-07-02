import os
import sys
import json
import argparse
import multiprocessing
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Run nnUNetv2 training for cascade multichannel dataset.")
    parser.add_argument("--config", type=str, required=True, help="Path to config file.")
    return parser.parse_args()

if __name__ == '__main__':
    # Force multiprocessing start method to fork on Linux
    try:
        multiprocessing.set_start_method('fork', force=True)
    except Exception as e:
        print(f"Warning setting start method: {e}")

    args = parse_args()
    with open(args.config, 'r') as f:
        config = json.load(f)

    dataset101_id = config.get("dataset_id")
    cascade_config = config.get("cascade_config", {})
    dataset102_id = cascade_config.get("dataset_id", dataset101_id + 1)
    trainer_name = cascade_config.get("trainer_name", "nnUNetTrainer_50epochs")
    fold = str(cascade_config.get("fold", 0))

    # Set environment variables
    nnunet_raw = os.environ.get("nnUNet_raw", "nnUNet_data/nnUNet_raw")
    nnunet_preprocessed = os.environ.get("nnUNet_preprocessed", "nnUNet_data/nnUNet_preprocessed")
    nnunet_results = os.environ.get("nnUNet_results", "nnUNet_data/nnUNet_results")

    os.environ['nnUNet_raw'] = config.get("nnunet_raw_dir", nnunet_raw)
    os.environ['nnUNet_preprocessed'] = config.get("nnunet_preprocessed_dir", nnunet_preprocessed)
    os.environ['nnUNet_results'] = config.get("nnunet_results_dir", nnunet_results)

    # Check if fold is "all" when custom splits are predefined to prevent mixing train and validation sets
    if fold == "all":
        preprocessed_dir = Path(os.environ['nnUNet_preprocessed'])
        ds_name_base = config.get('dataset_name', '')
        fallback_name = f"{ds_name_base}_Multichannel" if ds_name_base else ""
        dataset_name = f"Dataset{dataset102_id:03d}_{cascade_config.get('dataset_name', fallback_name)}"
        splits_file = preprocessed_dir / dataset_name / "splits_final.json"
        
        if not splits_file.exists():
            splits_file = preprocessed_dir / f"Dataset{dataset102_id:03d}_{ds_name_base}" / "splits_final.json"
            
        if splits_file.exists():
            try:
                with open(splits_file, 'r') as sf:
                    splits = json.load(sf)
                has_val_cases = any(len(f.get("val", [])) > 0 for f in splits)
                if has_val_cases:
                    print("Error: Training on fold 'all' is strictly forbidden because the dataset has predefined train/validation splits. Mixing train and validation sets for training is not allowed to prevent data leakage.")
                    sys.exit(1)
            except Exception as e:
                print(f"Warning: Could not parse splits file: {e}")

    # Set training arguments for Dataset 102 (multi-channel), specified fold and trainer
    sys.argv = ['nnUNetv2_train', str(dataset102_id), '2d', fold, '-tr', trainer_name]

    print(f"Starting nnUNetv2 training for Dataset{dataset102_id} (multichannel) on fold {fold} using trainer {trainer_name}...")
    try:
        from nnunetv2.run.run_training import run_training_entry
        run_training_entry()
        print("Training completed successfully.")
    except Exception as e:
        import traceback
        print("An error occurred during training:")
        traceback.print_exc()
        sys.exit(1)
