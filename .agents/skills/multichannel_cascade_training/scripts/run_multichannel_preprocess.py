import os
import sys
import json
import argparse
import multiprocessing

def parse_args():
    parser = argparse.ArgumentParser(description="Run nnUNetv2 preprocessing for cascade multichannel dataset.")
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

    # Set environment variables
    nnunet_raw = os.environ.get("nnUNet_raw", "nnUNet_data/nnUNet_raw")
    nnunet_preprocessed = os.environ.get("nnUNet_preprocessed", "nnUNet_data/nnUNet_preprocessed")
    nnunet_results = os.environ.get("nnUNet_results", "nnUNet_data/nnUNet_results")

    os.environ['nnUNet_raw'] = config.get("nnunet_raw_dir", nnunet_raw)
    os.environ['nnUNet_preprocessed'] = config.get("nnunet_preprocessed_dir", nnunet_preprocessed)
    os.environ['nnUNet_results'] = config.get("nnunet_results_dir", nnunet_results)

    # Set plan and preprocess arguments for Dataset 102
    sys.argv = ['nnUNetv2_plan_and_preprocess', '-d', str(dataset102_id), '-c', '2d', '--verify_dataset_integrity']

    print(f"Starting nnUNetv2 preprocessing for Dataset{dataset102_id}...")
    try:
        from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints import plan_and_preprocess_entry
        plan_and_preprocess_entry()
        print("Preprocessing completed successfully.")
    except Exception as e:
        import traceback
        print("An error occurred during preprocessing:")
        traceback.print_exc()
        sys.exit(1)
