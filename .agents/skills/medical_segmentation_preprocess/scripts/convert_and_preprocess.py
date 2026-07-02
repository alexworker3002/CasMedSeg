import os
import sys
import json
import csv
import shutil
import argparse
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Fully decoupled, framework-agnostic dataset preprocessing and split generator.")
    parser.add_argument("--config", type=str, required=True, help="Path to the JSON configuration file.")
    return parser.parse_args()

def load_config(config_path):
    with open(config_path, 'r') as f:
        return json.load(f)

def run_conversion(config):
    raw_data_dir = Path(config["raw_data_dir"])
    
    nnunet_raw = os.environ.get("nnUNet_raw", "nnUNet_data/nnUNet_raw")
    nnunet_preprocessed = os.environ.get("nnUNet_preprocessed", "nnUNet_data/nnUNet_preprocessed")
    
    # Resolve target root directory dynamically
    if "target_dir" in config:
        target_dir = Path(config["target_dir"])
    else:
        dataset_name = f"Dataset{config['dataset_id']:03d}_{config['dataset_name']}"
        nnunet_raw_dir = Path(config.get("nnunet_raw_dir", nnunet_raw))
        target_dir = nnunet_raw_dir / dataset_name
        
    preprocessed_dir = Path(config.get("preprocessed_dir", Path(nnunet_preprocessed) / target_dir.name))

    # Resolve layout folders dynamically
    layout = config.get("target_layout", {})
    images_tr_rel = layout.get("images_tr_rel", "imagesTr")
    labels_tr_rel = layout.get("labels_tr_rel", "labelsTr")
    images_ts_rel = layout.get("images_ts_rel", "imagesTs")
    
    images_tr_dir = target_dir / images_tr_rel
    labels_tr_dir = target_dir / labels_tr_rel
    images_ts_dir = target_dir / images_ts_rel
    
    # Create target directories
    images_tr_dir.mkdir(parents=True, exist_ok=True)
    labels_tr_dir.mkdir(parents=True, exist_ok=True)
    images_ts_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Target directory structure set up under: {target_dir}")

    # Resolve naming conventions dynamically
    conventions = config.get("naming_conventions", {})
    img_target_suffix = conventions.get("image_suffix", "")
    lbl_target_suffix = conventions.get("label_suffix", "")
    
    train_cases = []
    val_cases = []
    test_cases = []
    all_tr_cases = set()
    
    case_split_mapping = {}  # case_id -> split_name for CSV/TXT splits export
    case_path_mapping = {}   # case_id -> (dst_img_rel, dst_lab_rel)

    for subset in config["subsets"]:
        name = subset["name"]
        target_type = subset["target_type"] # e.g. "imagesTr" or "imagesTs"
        image_folder = raw_data_dir / subset["image_folder_rel"]
        
        has_labels = "label_folder_rel" in subset
        label_folder = raw_data_dir / subset["label_folder_rel"] if has_labels else None
        
        pattern = subset.get("image_pattern", "*.nii.gz")
        label_file_suffix = subset.get("label_file_suffix", "")
        split_name = subset.get("split_name", None) # "train", "val" or custom
        
        print(f"Processing subset '{name}' from {image_folder}...")
        
        count = 0
        for img_path in image_folder.glob(pattern):
            rel_path = img_path.relative_to(image_folder)
            case_id = img_path.name.split('.')[0]
            
            # Prevent double-processing same training case
            if target_type == "imagesTr" and case_id in all_tr_cases:
                continue
                
            # Determine destination path
            # For 3D NIfTI, file ending is usually .nii.gz, others might be .png, etc.
            suffix = "".join(img_path.suffixes)
            clean_case_id = case_id
            
            if target_type == "imagesTr":
                dst_filename = f"{clean_case_id}{img_target_suffix}{suffix}"
                dst_img = images_tr_dir / dst_filename
                dst_img_rel = dst_img.relative_to(target_dir)
                all_tr_cases.add(case_id)
            else:
                dst_filename = f"{clean_case_id}{img_target_suffix}{suffix}"
                dst_img = images_ts_dir / dst_filename
                dst_img_rel = dst_img.relative_to(target_dir)
                test_cases.append(case_id)
                
            shutil.copy(img_path, dst_img)
            count += 1
            
            dst_lab_rel = ""
            # Copy label if training data
            if target_type == "imagesTr" and has_labels:
                # Find label by suffixing image filename
                lab_filename = rel_path.name.replace(suffix, f"{label_file_suffix}{suffix}")
                lab_path = label_folder / rel_path.parent / lab_filename
                if not lab_path.exists():
                    lab_path = label_folder / lab_filename
                    
                if lab_path.exists():
                    dst_lab_filename = f"{clean_case_id}{lbl_target_suffix}{suffix}"
                    dst_lab = labels_tr_dir / dst_lab_filename
                    shutil.copy(lab_path, dst_lab)
                    dst_lab_rel = dst_lab.relative_to(target_dir)
                else:
                    print(f"Error: Label file not found at {lab_path} for image {img_path}")
            
            # Map paths and splits
            case_path_mapping[case_id] = (str(dst_img_rel), str(dst_lab_rel))
            if split_name:
                case_split_mapping[case_id] = split_name
                if split_name == "train":
                    train_cases.append(case_id)
                elif split_name == "val":
                    val_cases.append(case_id)
                    
        print(f"Copied {count} files for subset '{name}'.")

    # Generate metadata if requested
    metadata = config.get("metadata_config", {})
    if metadata.get("write_nnunet_json", False):
        dataset_json = {
            "channel_names": metadata.get("channel_names", {"0": "MRI"}),
            "labels": metadata.get("labels", {"background": 0}),
            "numTraining": len(all_tr_cases),
            "file_ending": ".nii.gz"
        }
        with open(target_dir / "dataset.json", 'w') as f:
            json.dump(dataset_json, f, indent=4)
        print("Generated dataset.json.")

    # Generate splits
    split_config = config.get("split_config", {})
    split_format = split_config.get("format", "nnunet_json")
    
    # Enforce strict separation to prevent data leakage across all splits (train, val, test)
    overlap_train_val = set(train_cases).intersection(set(val_cases))
    overlap_train_test = set(train_cases).intersection(set(test_cases))
    overlap_val_test = set(val_cases).intersection(set(test_cases))
    
    if overlap_train_val:
        print(f"Error: Strict split violation! The following case IDs overlap between train and validation splits: {list(overlap_train_val)}")
        sys.exit(1)
    if overlap_train_test:
        print(f"Error: Strict split violation! The following case IDs overlap between train and test splits: {list(overlap_train_test)}")
        sys.exit(1)
    if overlap_val_test:
        print(f"Error: Strict split violation! The following case IDs overlap between validation and test splits: {list(overlap_val_test)}")
        sys.exit(1)

    if train_cases or val_cases or case_split_mapping:
        preprocessed_dir.mkdir(parents=True, exist_ok=True)
        
        if split_format == "nnunet_json":
            splits = [{"train": sorted(train_cases), "val": sorted(val_cases)}]
            with open(preprocessed_dir / "splits_final.json", 'w') as f:
                json.dump(splits, f, indent=4)
            print(f"Generated nnUNet split file: {preprocessed_dir / 'splits_final.json'}")
            
        elif split_format == "json":
            splits = {"train": sorted(train_cases), "val": sorted(val_cases)}
            with open(preprocessed_dir / "splits.json", 'w') as f:
                json.dump(splits, f, indent=4)
            print(f"Generated JSON split file: {preprocessed_dir / 'splits.json'}")
            
        elif split_format == "csv":
            csv_path = preprocessed_dir / "splits.csv"
            with open(csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["case_id", "image_path", "label_path", "split"])
                for cid, split_name in sorted(case_split_mapping.items()):
                    img_path, lab_path = case_path_mapping.get(cid, ("", ""))
                    writer.writerow([cid, img_path, lab_path, split_name])
            print(f"Generated CSV split file: {csv_path}")
            
        elif split_format == "txt":
            # Write lists of case IDs to train.txt and val.txt
            with open(preprocessed_dir / "train.txt", 'w') as f:
                f.write("\n".join(sorted(train_cases)) + "\n")
            with open(preprocessed_dir / "val.txt", 'w') as f:
                f.write("\n".join(sorted(val_cases)) + "\n")
            print(f"Generated TXT split files train.txt and val.txt under {preprocessed_dir}")

if __name__ == '__main__':
    args = parse_args()
    try:
        config = load_config(args.config)
        run_conversion(config)
        print("Dataset conversion successfully completed.")
    except Exception as e:
        import traceback
        print("Error during execution:")
        traceback.print_exc()
        sys.exit(1)
