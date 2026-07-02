---
name: multichannel-cascade-training
description: Perform multi-channel probability filtering iterations and execute cascade model training.
---

# Multi-Channel Probability Filtering & Cascade Training

This skill outlines how to build an iterative multi-channel cascade training pipeline using prediction probabilities. It takes raw imaging data, ground truth labels, and probabilistic output segmentations from a pre-trained single-modality model (Model1) to build a multi-channel dataset (Model2) with $1 + 2N$ input channels (where $N$ is the number of foreground classes).

> [!IMPORTANT]
> **Agent notes**
> - Requires Model1 checkpoint, splits, and `documents/label_volume_stats.csv`.
> - **Same framework as Model1** for training and inference. Bundled `nnUNetv2_*` scripts apply only if that framework was chosen.
> - If helpers do not match the chosen stack, implement the same algorithm steps (prob export → HP/HR → 7ch dataset → train → p50) — do not skip Model2.

---

## 0. Sequential Dependency
This skill has a strict sequential dependency:
1. You **MUST** first execute the dataset formatting, splitting, and training workflow detailed in the [medical-segmentation-preprocess](../medical_segmentation_preprocess/SKILL.md) skill to obtain a trained single-modality model (Model1) and a dataset statistics report (e.g. `label_volume_stats.csv`).
2. Only after Model1 is trained to completion should you proceed with this multi-channel iteration.

---

## 1. Multi-Channel Dataset Compilation

To generate the probability maps, apply the dynamic percentile thresholds, and compile the new $(1 + 2N)$-channel dataset dynamically, execute the inputs generator:

```bash
<ENV_PYTHON> scripts/generate_multichannel_inputs.py \
  --config configs/project_config.json \
  --stats_csv documents/label_volume_stats.csv
```

When the project's framework is **not** nnU-Net: export Model1 softmax probabilities and build the 7-channel dataset using the same inference stack as Model1; reuse HP/HR logic from this script where possible.

### Under the Hood: Dynamic Filtering & HP/HR Masking
For each case, the script:
1. Generates class probability maps by calling prediction inference with Model1 and saving predicted probability maps.
2. Loads the 1% and 99% foreground composition-ratio percentiles for each class from `label_volume_stats.csv`.
3. Computes the case-specific threshold $\theta$ using sorting:
   - **HP (High Probability filter layer)**: Threshold $\theta_{1\%}$ matches the 1% percentile of `class_voxel_count / total_foreground_voxel_count` (selective, high precision core).
   - **HR (High Recall filter layer)**: Threshold $\theta_{99\%}$ matches the 99% percentile of `class_voxel_count / total_foreground_voxel_count` (inclusive, high recall boundary).
4. Exports the HP and HR binary masks as float32 NIfTI files.
5. Declares all $1 + 2N$ input channels in the new configuration (Channel 0: raw image; Channels 1 to $N$: HP maps; Channels $N+1$ to $2N$: HR maps).

> [!IMPORTANT]
> **Percentile Source Is a Foreground Ratio, Not a Volume**: Percentile values used by this skill are computed by sorting each class's training-case ratio `class_voxel_count / total_foreground_voxel_count`. They are not percentiles of raw class volumes, physical volumes, voxel counts, or total-image ratios. Agents **MUST NOT** replace this with any denominator other than total foreground for cascade thresholds.
>
> The prior statistics consumed by this skill **MUST** contain only foreground composition-ratio percentile/mean columns for each class. If a statistics file exposes volume-sorted percentiles, physical-volume percentiles, raw-voxel percentiles, or total-image-ratio percentiles, agents **MUST NOT** use those columns for HP/HR masks or Model2 p50 postprocessing. If the denominator is not explicitly foreground, stop and regenerate the prior statistics.

---

## 2. Cascade Model Preprocessing & Training

### Step 1: Planning and Preprocessing
To plan and preprocess the new multi-channel dataset (which automatically copies and inherits the cross-validation splits of Model1), run:

```bash
<ENV_PYTHON> scripts/run_multichannel_preprocess.py \
  --config configs/project_config.json
```

### Step 2: Training the Cascade Model
To train the multi-channel model on the custom train/val split (e.g. fold 0), run it through the managed background process rules in [training-monitor](../training_monitor/SKILL.md). Training must be launched under `tmux`, `screen`, `nohup`, or `setsid`, with logs redirected and the process detached from the agent/Cursor/SSH parent session.

```bash
tmux new-session -d -s model2_train \
  "cd <project_root> && <ENV_PYTHON> scripts/run_multichannel_train.py \
    --config configs/project_config.json > model2_train.log 2>&1"
```

When not using nnU-Net, train Model2 with the **same framework entry point** as Model1 (multi-channel variant).

> [!WARNING]
> **Strict Validation Set Isolation**: Training on fold `all` (which mixes the training and validation sets) is **strictly prohibited** if the dataset has predefined train/validation splits. Doing so will lead to data leakage and invalid model evaluation. You must always train on a specific fold (e.g., fold 0).

---

## 3. Cascade Model Prediction & Postprocessing

To generate the final binary predictions of Model2, run the prediction command and then postprocess the output probability maps using the 50% percentile (median) of the foreground composition ratio calculated from the training ground truth:

### Step 1: Run Model2 Prediction with Probabilities

Example when the project uses **nnU-Net**:

```bash
nnUNetv2_predict \
  -i <input_images_dir> \
  -o <output_probs_dir> \
  -d <dataset102_id> \
  -c 2d \
  -f <fold> \
  -tr <trainer_name> \
  --save_probabilities
```

For non–nnU-Net projects: run inference with the Model2 stack and save per-class probability maps before postprocessing.

### Step 2: Postprocess Model2 Predictions using 50% Foreground-Ratio Threshold
```bash
<ENV_PYTHON> scripts/postprocess_model2.py \
  --probs_dir <output_probs_dir> \
  --stats_csv documents/label_volume_stats.csv \
  --output_dir <final_predictions_dir> \
  --config configs/project_config.json
```

### Mandatory Model2 p50 Postprocessing Algorithm

Agents **MUST** implement Model2 p50 postprocessing exactly as an ordered, non-overlapping foreground allocation. Do not substitute independent per-class top-k, total-image-ratio thresholding, raw-volume percentiles, or overlap resolution after the fact.

Definitions:

- Let `probs[c]` be Model2's probability map for foreground class `c`.
- Compute `argmax_pred = argmax(probs)` once.
- Define Model2's own predicted foreground as `F_mask = argmax_pred > 0`.
- Let `F = count(F_mask)`. All class target voxel counts are derived from `F`, not from the whole image volume.
- Load each class's percentile ratio `r_c` and mean ratio `mean_c` from the training statistics. These ratios are `class_voxel_count / total_foreground_voxel_count`.
- Sort foreground classes by `mean_c` ascending. Process the smallest average foreground-ratio class first and the largest last.

Ordered allocation:

1. Initialize `remaining = F_mask` and an all-background output label map.
2. For each class in the sorted order except the last:
   - Compute `target_c = round(F * r_c)`.
   - Clamp `target_c` to `[0, count(remaining)]`.
   - Within `remaining` only, sort voxels by `probs[c]` descending and select the top `target_c` voxels.
   - Assign those selected voxels to class `c`.
   - Remove selected voxels from `remaining` before processing the next class.
3. For the last class:
   - Compute the remaining ratio as `r_last = max(0, 1 - sum(r_c for already processed classes))`.
   - Compute `target_last = round(F * r_last)` for audit/logging, but assign the last class from the remaining foreground set so rounding cannot leave ambiguous foreground voxels.
   - Within `remaining` only, sort voxels by `probs[last_class]` descending; the threshold is the boundary probability for the remaining foreground allocation.
   - Assign all `remaining` voxels to the last class and clear `remaining`.
4. Leave all voxels outside `F_mask` as background.

Non-negotiable constraints:

- Class outputs **MUST** be mutually exclusive.
- Later classes **MUST NOT** select voxels already assigned to earlier classes.
- Thresholds and target counts **MUST** be computed from foreground composition ratios and Model2's own argmax foreground size.
- Agents **MUST NOT** process classes in arbitrary label order; the order is ascending training-set mean foreground ratio.
- Agents **MUST NOT** resolve overlaps by simply taking the highest probability among independently thresholded class masks.

---

## 4. Model Evaluation & Visualization (downstream skill)

After Model1 and Model2 training complete, proceed to the dedicated evaluation skill:

**[model-evaluation-visualization](../model_evaluation_visualization/SKILL.md)**

That skill covers:

- **True 3D Dice** on the held-out validation set (per-class + overall; not training pseudo-Dice).
- **Model1 vs Model2 comparison** with worst-case visualizations.
- **Argmax vs p50 decoding comparison** for both Model1 and Model2, with `Model2 - Model1` and `p50 - argmax` deltas.
- **Validation domain/source stratification** when validation metadata contains domain/source fields, including seen-in-train flags and per-domain Dice.
- **Model2 seven-channel input** inspection (HP/HR masks).

Quick entry points:

```bash
# Compare both models + worst-N case figures
<ENV_PYTHON> scripts/evaluate_and_compare_models.py --config configs/project_config.json

# Visualize Model2 cascade inputs for selected cases
<ENV_PYTHON> scripts/visualize_model2_inputs.py --cases <CASE_ID> ...

# Single-model 3D Dice on one prediction directory
<ENV_PYTHON> scripts/evaluate_3d_dice.py \
  --gt_dir <ground_truth_labels_dir> \
  --pred_dir <predictions_dir> \
  --config configs/project_config.json \
  --output_report documents/evaluation_report.md
```

> [!IMPORTANT]
> **Mandatory Per-Class 3D Dice Reporting**: Report Dice separately for each foreground class (LV, MYO, RV). Use original-resolution 3D volumes — not resampled training-space pseudo-Dice. For Model2 final output with 50% foreground-ratio truncation, run `postprocess_model2.py` before `evaluate_3d_dice.py` and follow this skill's mandatory ordered non-overlap algorithm. When asked to compare decoding behavior, evaluate both argmax and p50 for **both** Model1 and Model2; keep Model2 argmax as a labeled reference and Model2 p50 as the official final-output mode.
