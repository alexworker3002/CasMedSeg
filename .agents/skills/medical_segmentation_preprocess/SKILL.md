---
name: medical-segmentation-preprocess
description: >
  Preprocess medical image segmentation datasets, configure train/validation splits, and analyze label statistics.
---

# Reusable Dataset Preprocessing & Custom Splits Guideline

This skill provides step-by-step instructions for preprocessing raw, unlabeled/labeled medical image segmentation datasets, reorganizing folder structures, and configuring custom train/val splits for deep learning frameworks (e.g. MONAI, MMSegmentation, nnU-Net, or custom PyTorch setups).

> [!IMPORTANT]
> **Agent notes**
> - Cold start: workspace may contain only `.agents/` — run §0 initialization first.
> - Covers **Model1** only; Model2 and evaluation are downstream ([AGENTS.md](../AGENTS.md)).
> - **Labels**: infer from dataset; do not ask the user unless ambiguous.
> - **Framework**: user-specified; **same stack for Model1 and Model2**. No default architecture (UNet, nnU-Net, etc.) — bundled examples are not prescriptions.
> - **Before Model2**: produce `documents/label_volume_stats.csv` (§5).

---

## 0. Skill Initialization

To start using this skill in a new workspace, you must initialize the workspace directories and copy the required configuration templates and python scripts:

```bash
# Run the workspace initializer script from the skill folder
<ENV_PYTHON> .agents/skills/medical_segmentation_preprocess/scripts/initialize_project.py --workspace <WORKSPACE_DIR>
```

This command will automatically set up `configs/`, `scripts/`, and `documents/` directories in your workspace, copy the default configuration template `configs/project_config.json`, and deploy all necessary execution scripts under `scripts/`.

---

## 1. Directory Layout & Prerequisites

A generalized preprocessing pipeline maps a raw source dataset into a structured output folder with split markers (JSON, CSV, or TXT).

### Configuration Options
This tool is configured via a JSON configuration file (e.g., `my_config.json`). Make a copy of:
`examples/example_config.json`

Modify the keys below to adapt to your target deep learning model framework:

### Option A: Standard Segmentation Multi-channel/Modal Layout
To target a standard multi-channel or multi-modal segmentation pipeline (including optional nnU-Net backend), structure your config as follows:
```json
{
    "target_layout": {
        "images_tr_rel": "imagesTr",
        "labels_tr_rel": "labelsTr",
        "images_ts_rel": "imagesTs"
    },
    "naming_conventions": {
        "image_suffix": "_0000",
        "label_suffix": ""
    },
    "metadata_config": {
        "write_nnunet_json": true,
        "channel_names": { "0": "Modality1" },
        "labels": { "background": 0, "Structure1": 1, "Structure2": 2, "Structure3": 3 }
    },
    "split_config": {
        "format": "nnunet_json"
    }
}
```

### Option B: Custom PyTorch Pipeline Layout
To output standard folders with split CSV mapping (e.g. for MONAI Dataset loaders or custom Dataloaders):
```json
{
    "target_layout": {
        "images_tr_rel": "images/train",
        "labels_tr_rel": "labels/train",
        "images_ts_rel": "images/test"
    },
    "naming_conventions": {
        "image_suffix": "",
        "label_suffix": ""
    },
    "metadata_config": {
        "write_nnunet_json": false
    },
    "split_config": {
        "format": "csv"
    }
}
```

---

## 2. Reorganizing and Reformatting the Dataset

To automatically copy and format the raw files into the configured target structure, run the generalized python script:

```bash
# Execute dataset conversion using config
<ENV_PYTHON> scripts/convert_and_preprocess.py --config /path/to/your_config.json
```

This script will parse your subsets (glob matching `train`, `valid`, `test`), copy and rename files to your target layout, and generate split configurations in the target format (`splits_final.json`, `splits.csv`, or `train.txt`/`val.txt`).

> [!IMPORTANT]
> **Strict Split Separation to Prevent Data Leakage**:
> - The case IDs in the `train`, `val`, and `test` subsets must be **completely mutually exclusive** to prevent any data leakage.
> - The preprocessing script enforces this strictly: if any case ID exists in more than one subset, a split violation error is raised and the execution terminates immediately.
> - **No Mixing of Train and Validation Data for Training**: If the dataset is already split into train and validation sets (or if custom train/val splits are configured), training the model on the combined/mixed training + validation data (e.g. using fold `all` in nnUNet) is **strictly prohibited**. The validation set must remain strictly held-out and only used for validation/evaluation metrics.
>
> **Ground Truth Class & Microscopic Structure Checks**:
> - Before preprocessing, verify whether the dataset is multi-class or single-class.
> - **Single-class Validation**: If the dataset is single-class, the agent MUST explicitly ask the user for confirmation before proceeding to downstream steps.
> - **Microscopic/Tiny Structure Warnings**: Inspect labels for micro-structures, tiny lesions, small tumors, or cancer. If detected, halt and ask the user for confirmation, or invoke `search_web` to search for optimal preprocessing methods (e.g. specialized spacing/resampling or loss weights) before completing preprocessing.

### Domain / Source Detection & Safety

During split inspection or preprocessing, the agent **MUST** detect whether samples come from multiple data domains or sources. Use this priority order:

1. Explicit metadata fields in index/split records: `domain`, `source`, `site`, `center`, `vendor`, `scanner`, `institution`.
2. Directory structure when metadata is absent, e.g. `<split>/img/<domain>/<case>.nii.gz`, `<split>/<domain>/images/...`, or equivalent source folder names.
3. Filename conventions only if documented by the dataset or clearly consistent across all samples.

For each split, report case count and patient count per detected domain/source. 

> [!WARNING]
> **Domain Selection & Validation Isolation**:
> - If training, testing, or validation subsets contain data from multiple domains, the agent MUST explicitly prompt the user to confirm which domains to select/include.
> - Custom mixed training, testing, and validation splits across different domains are strictly prohibited to prevent validation/testing leakage.
> - If the validation split contains more than one domain/source, record that fact in the generated setup/training documentation and carry the domain mapping forward for evaluation and visualization.

---

## 3. Preprocessing Execution

### For Standard Pipelines
Configure path variables first:
```bash
export RAW_DATA_DIR="<DATASET_DIR>/raw"
export PREPROCESSED_DIR="<DATASET_DIR>/preprocessed"
export RESULTS_DIR="<DATASET_DIR>/results"
```
Then, execute the planning and preprocessing using the framework-specific planner if applicable.

---

## 4. Model Training and Verification

To train **Model1**, use the **user-specified framework** (same stack as Model2 will use). Follow [training-monitor](../training_monitor/SKILL.md) for long runs. Do not default to nnU-Net, UNet, or any architecture unless the user chose it for this project.

> [!IMPORTANT]
> **Mandatory Per-Class 3D Dice Reporting**: During training and validation, the training code or logging system **MUST** report the Dice score for **each foreground class separately** (not only the mean). The Dice metric **MUST** be computed as the true **3D Dice** across the full volumetric case — do **NOT** compute 2D Dice slice-by-slice and average.
>
> **Required Dice Formula**:
> $$\text{Dice}(P, G) = \frac{2 \cdot |P \cap G|}{|P| + |G|}$$
> Where $P$ is the binary predicted mask and $G$ is the binary ground truth mask for a single class, computed **across all voxels in the 3D volume** (not per-slice).
>
> **If the training framework outputs 2D/pseudo-Dice, you MUST add a separate 3D Dice evaluation callback or post-training evaluation step using `scripts/evaluate_3d_dice.py` to report true 3D per-class Dice.**

---

## 5. Dataset Segmentation Volume & Ratio Analysis

To compute the volume (or area/voxel counts) and ratios for each segmented structure across the dataset, execute the statistics calculator script:

```bash
<ENV_PYTHON> scripts/calculate_label_stats.py \
  --config /path/to/your_config.json \
  --output documents/label_volume_stats.csv
```

> **Required for Model2**: Save to `documents/label_volume_stats.csv` (or path referenced in config). The cascade skill consumes this file for HP/HR thresholds and p50 postprocessing.
>
> [!IMPORTANT]
> **Volume Ratio Calculation Rules**:
> - If the dataset is multi-class, check if a membership/hierarchical relationship exists between classes.
> - **Membership Relationship Exists**: The total foreground volume (denominator) MUST be defined as the volume of the largest class.
> - **No Membership (Parallel/Co-existing Relations)**: The total foreground volume (denominator) MUST be defined as the sum of all individual foreground class volumes.

### Configuration Parameters
You can customize the calculation rules by modifying `stats_config` in your JSON configuration:

*   **Voxel Unit / Scaling (`volume_unit`)**:
    *   `"mm3"` (default for 3D): Cubic millimeters.
    *   `"voxels"`: Raw voxel counts (ignores voxel spacing).
    *   `"mm2"` (for 2D): Square millimeters.
*   **Ratio Calculation Denominator (`ratio_denominator`)**:
    *   `"foreground"` (default): Ratio relative to total foreground voxels.
    *   `"total_image"`: Ratio relative to total voxels in the entire image volume.
*   **Background Bypass (`background_value`)**:
    *   Set `"background_value"` (default `0`) to specify background voxel value to ignore.

### Mandatory Percentile Definition for Cascade Postprocessing

When the statistics are used by downstream cascade probability filtering or Model2 p50 postprocessing, the percentile values **MUST** be percentiles of foreground composition ratios, not percentiles of raw class volumes.

For each training case and each foreground class:

```text
class_ratio = class_voxel_count / total_foreground_voxel_count
```

Then compute p01, p50, p99, mean, or any other percentile by sorting these `class_ratio` values across training cases for the same class.

Hard constraints:

- The cascade prior/statistics output **MUST** expose only foreground composition-ratio percentiles and means for each class (for example: `class`, `ratio_denominator=foreground`, `p01`, `p50`, `p99`, `mean`).
- The cascade prior/statistics output **MUST NOT** include volume-sorted percentile columns, physical-volume percentile columns, raw-voxel percentile columns, or total-image-ratio percentile columns. If volume summaries are needed for unrelated documentation, write them to a separate file that is not consumed by cascade filtering or Model2 p50 postprocessing.
- The denominator for these cascade/postprocessing percentiles **MUST** be the case's total foreground voxel count, excluding background.
- The percentile **MUST NOT** be computed from raw class volume, physical volume, voxel count, or total image volume.
- The resulting percentile value is a foreground composition ratio. It is not a volume by itself.
- If a general statistics script supports other denominators for unrelated analysis, the agent **MUST NOT** use those alternatives for cascade percentile thresholds or Model2 p50 postprocessing.

---

## 6. End-to-End Clean, Preprocess, Train, and Auto-documentation Cycle

To execute a clean start, run the complete cycle using the following workflow:

### Step 1: Clean Up Old Runs
Remove target and output folders to avoid mixing configurations:
```bash
rm -rf <DATASET_DIR>/raw/DatasetXXX_Name/
rm -rf <DATASET_DIR>/preprocessed/DatasetXXX_Name/
rm -rf <DATASET_DIR>/results/DatasetXXX_Name/
```

### Step 2: Format & Preprocess
Run the layout converter to copy images and generate split configurations (the script enforces mutual exclusivity validation between train and validation cases).
```bash
python scripts/convert_and_preprocess.py --config config.json
```

### Step 3: Label statistics
```bash
python scripts/calculate_label_stats.py --config config.json --output documents/label_volume_stats.csv
```

### Step 4: Train Model1
Run training with the framework chosen for this project.

### Step 5: Document Results
Write the data preparation and model training guides under `documents/` describing configurations, splits, and validation metrics. The documentation **MUST** include:
- Per-class 3D Dice scores for each foreground structure across the validation set.
- The Dice formula used and how it was computed (3D volumetric, not per-slice).
- Domain/source distribution for train, validation, and test splits when such metadata can be inferred, including whether validation contains unseen or mixed domains.
- If any training framework uses 2D/pseudo Dice internally, record the post-hoc true 3D Dice via the [model-evaluation-visualization](../model_evaluation_visualization/SKILL.md) skill (`evaluate_3d_dice.py` or `evaluate_and_compare_models.py`).
- State whether Model2 and evaluation steps are **pending** (default full pipeline) or **skipped** (user narrowed scope).
