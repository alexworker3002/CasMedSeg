#!/usr/bin/env python3
"""
Evaluate Model1 and Model2 on the validation set (true 3D Dice),
then visualize Model1's worst N cases alongside Model2 predictions.
"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.colors import ListedColormap

# Re-use model definitions from training scripts
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_3d_unet import UNet3D_3Layer as UNet3D_Model1
from train_3d_unet_model2 import UNet3D_3Layer as UNet3D_Model2


TARGET_SHAPE = (128, 128, 16)
NUM_CASCADE_CHANNELS = 7

LABEL_COLORS = {
    0: (0.0, 0.0, 0.0, 0.0),
    1: (1.0, 0.2, 0.2, 0.55),   # LV - red
    2: (0.2, 0.8, 0.2, 0.55),   # MYO - green
    3: (0.2, 0.4, 1.0, 0.55),   # RV - blue
}


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate and compare Model1 vs Model2.")
    p.add_argument("--config", default="configs/project_config.json")
    p.add_argument("--cascade_dir", default="data/raw/Dataset102_MnM_EDES_Cascade")
    p.add_argument("--splits", default="data/preprocessed/Dataset101_MnM_EDES/splits.json")
    p.add_argument("--model1_ckpt", default="data/results/best_model.pth")
    p.add_argument("--model2_ckpt", default="data/results/best_model2.pth")
    p.add_argument("--pred_dir1", default="data/results/predictions_model1")
    p.add_argument("--pred_dir2", default="data/results/predictions_model2")
    p.add_argument("--output_dir", default="documents/model_comparison")
    p.add_argument("--worst_n", type=int, default=10)
    p.add_argument("--skip_inference", action="store_true",
                   help="Skip inference if prediction niftis already exist.")
    return p.parse_args()


def calculate_3d_dice(gt_arr, pred_arr, label_idx):
    gt_mask = gt_arr == label_idx
    pred_mask = pred_arr == label_idx
    inter = np.sum(gt_mask & pred_mask)
    sum_gt = np.sum(gt_mask)
    sum_pred = np.sum(pred_mask)
    if sum_gt == 0 and sum_pred == 0:
        return 1.0
    if sum_gt == 0 or sum_pred == 0:
        return 0.0
    return float(2.0 * inter / (sum_gt + sum_pred))


def run_model1_inference(model, img_path, device):
    img_obj = nib.load(str(img_path))
    img_data = img_obj.get_fdata().astype(np.float32)
    orig_shape = img_data.shape
    img_obj.uncache()

    mu, sigma = img_data.mean(), img_data.std()
    img_t = torch.from_numpy((img_data - mu) / (sigma + 1e-8)).float().unsqueeze(0).unsqueeze(0)
    img_r = F.interpolate(img_t, size=TARGET_SHAPE, mode="trilinear", align_corners=False)

    model.eval()
    with torch.no_grad():
        logits = model(img_r.to(device))
        probs = F.softmax(logits, dim=1).cpu()

    probs_orig = F.interpolate(probs, size=orig_shape, mode="trilinear", align_corners=False)
    pred = torch.argmax(probs_orig, dim=1).squeeze(0).numpy().astype(np.int32)
    return pred, img_data


def run_model2_inference(model, case_id, cascade_images_dir, device):
    channels = []
    for ch in range(NUM_CASCADE_CHANNELS):
        ch_path = cascade_images_dir / f"{case_id}_{ch:04d}.nii.gz"
        obj = nib.load(str(ch_path))
        arr = obj.get_fdata().astype(np.float32)
        obj.uncache()
        channels.append(arr)

    img_np = np.stack(channels, axis=0)
    orig_shape = img_np.shape[1:]
    mu, sigma = img_np[0].mean(), img_np[0].std()
    img_np[0] = (img_np[0] - mu) / (sigma + 1e-8)

    img_t = torch.from_numpy(img_np).float().unsqueeze(0)
    img_r = F.interpolate(img_t, size=TARGET_SHAPE, mode="trilinear", align_corners=False)

    model.eval()
    with torch.no_grad():
        logits = model(img_r.to(device))
        probs = F.softmax(logits, dim=1).cpu()

    probs_orig = F.interpolate(probs, size=orig_shape, mode="trilinear", align_corners=False)
    pred = torch.argmax(probs_orig, dim=1).squeeze(0).numpy().astype(np.int32)
    return pred


def overlay_segmentation(ax, image_slice, seg_slice, title):
    ax.imshow(image_slice, cmap="gray", vmin=np.percentile(image_slice, 1),
              vmax=np.percentile(image_slice, 99))
    rgba = np.zeros((*seg_slice.shape, 4))
    for lbl, color in LABEL_COLORS.items():
        if lbl == 0:
            continue
        mask = seg_slice == lbl
        rgba[mask] = color
    ax.imshow(rgba)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def pick_best_slice(gt_vol):
    """Slice with most foreground voxels (best anatomical view)."""
    fg = gt_vol > 0
    if not fg.any():
        return gt_vol.shape[2] // 2
    per_slice = fg.sum(axis=(0, 1))
    return int(np.argmax(per_slice))


def visualize_case(case_result, img_data, gt, pred1, pred2, out_path, foreground_classes):
    z = pick_best_slice(gt)
    img_sl = img_data[:, :, z]
    gt_sl = gt[:, :, z]
    p1_sl = pred1[:, :, z]
    p2_sl = pred2[:, :, z]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    cid = case_result["case_id"]
    m1 = case_result["model1_mean"]
    m2 = case_result["model2_mean"]
    delta = m2 - m1

    overlay_segmentation(axes[0], img_sl, gt_sl, "Ground Truth")
    overlay_segmentation(axes[1], img_sl, p1_sl,
                         f"Model1 (Dice={m1:.3f})")
    overlay_segmentation(axes[2], img_sl, p2_sl,
                         f"Model2 (Dice={m2:.3f})")
    overlay_segmentation(axes[3], img_sl, p2_sl,
                         f"Δ Dice = {delta:+.3f}")

    # Per-class dice text
    detail_lines = [f"Case: {cid}  |  Model1 worst-10 comparison"]
    for name, _ in foreground_classes:
        d1 = case_result[f"model1_{name}"]
        d2 = case_result[f"model2_{name}"]
        detail_lines.append(f"{name}: M1={d1:.3f}  M2={d2:.3f}  (Δ{d2-d1:+.3f})")
    fig.suptitle("\n".join(detail_lines), fontsize=10, y=1.02)

    patches = [
        mpatches.Patch(color=LABEL_COLORS[1][:3], label="LV"),
        mpatches.Patch(color=LABEL_COLORS[2][:3], label="MYO"),
        mpatches.Patch(color=LABEL_COLORS[3][:3], label="RV"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_markdown_report(results, class_means1, class_means2, overall1, overall2,
                          out_path, worst_n):
    fg_names = [n for n in class_means1]
    lines = [
        "# Model1 vs Model2 — 3D Dice Evaluation\n",
        "## Summary (Validation Set)\n",
        "| Class | Model1 | Model2 | Δ (M2−M1) |",
        "| --- | --- | --- | --- |",
    ]
    for name in fg_names:
        d = class_means2[name] - class_means1[name]
        lines.append(f"| {name} | {class_means1[name]:.4f} | {class_means2[name]:.4f} | {d:+.4f} |")
    od = overall2 - overall1
    lines.append(f"| **Overall Mean** | **{overall1:.4f}** | **{overall2:.4f}** | **{od:+.4f}** |")
    lines.append("\n")

    sorted_by_m1 = sorted(results, key=lambda x: x["model1_mean"])
    worst = sorted_by_m1[:worst_n]
    lines.append(f"## Model1 Worst {worst_n} Cases (with Model2 comparison)\n")
    lines.append("| Rank | Case ID | Model1 Dice | Model2 Dice | Δ |")
    lines.append("| --- | --- | --- | --- | --- |")
    for i, r in enumerate(worst, 1):
        d = r["model2_mean"] - r["model1_mean"]
        lines.append(
            f"| {i} | {r['case_id']} | {r['model1_mean']:.4f} | {r['model2_mean']:.4f} | {d:+.4f} |"
        )
    lines.append("\n## Visualizations\n")
    for i, r in enumerate(worst, 1):
        fname = f"worst_{i:02d}_{r['case_id']}.png"
        lines.append(f"### #{i}: {r['case_id']}\n")
        lines.append(f"![{r['case_id']}]({fname})\n")

    out_path.write_text("\n".join(lines) + "\n")


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent.parent

    config_path = root / args.config
    with open(config_path) as f:
        config = json.load(f)

    labels_config = config["metadata_config"]["labels"]
    bg_val = int(config["stats_config"]["background_value"])
    foreground_classes = sorted(
        [(n, int(v)) for n, v in labels_config.items() if int(v) != bg_val],
        key=lambda x: x[1],
    )

    target_dir = Path(config["target_dir"])
    if not target_dir.is_absolute():
        target_dir = root / target_dir
    images_tr = target_dir / config["target_layout"]["images_tr_rel"]
    labels_tr = target_dir / config["target_layout"]["labels_tr_rel"]

    cascade_dir = root / args.cascade_dir
    cascade_images = cascade_dir / "imagesTr"

    splits_path = root / args.splits
    with open(splits_path) as f:
        val_cases = json.load(f)["val"]

    pred_dir1 = root / args.pred_dir1
    pred_dir2 = root / args.pred_dir2
    output_dir = root / args.output_dir
    pred_dir1.mkdir(parents=True, exist_ok=True)
    pred_dir2.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Evaluating {len(val_cases)} validation cases...")

    if not args.skip_inference:
        model1 = UNet3D_Model1(in_channels=1, num_classes=4).to(device)
        model1.load_state_dict(torch.load(root / args.model1_ckpt, map_location=device))
        model1.eval()

        model2 = UNet3D_Model2(in_channels=7, num_classes=4).to(device)
        model2.load_state_dict(torch.load(root / args.model2_ckpt, map_location=device))
        model2.eval()

        for i, case_id in enumerate(val_cases, 1):
            img_path = images_tr / f"{case_id}.nii.gz"
            lab_path = labels_tr / f"{case_id}.nii.gz"
            lab_obj = nib.load(str(lab_path))
            affine, header = lab_obj.affine, lab_obj.header
            lab_obj.uncache()

            if not (pred_dir1 / f"{case_id}.nii.gz").exists():
                pred1, _ = run_model1_inference(model1, img_path, device)
                nib.save(nib.Nifti1Image(pred1.astype(np.uint8), affine, header),
                         pred_dir1 / f"{case_id}.nii.gz")

            if not (pred_dir2 / f"{case_id}.nii.gz").exists():
                pred2 = run_model2_inference(model2, case_id, cascade_images, device)
                nib.save(nib.Nifti1Image(pred2.astype(np.uint8), affine, header),
                         pred_dir2 / f"{case_id}.nii.gz")

            if i % 10 == 0:
                print(f"  Inference {i}/{len(val_cases)}")

    # Evaluate per-case Dice for both models
    results = []
    for case_id in val_cases:
        gt_obj = nib.load(str(labels_tr / f"{case_id}.nii.gz"))
        gt = gt_obj.get_fdata().astype(np.int32)
        gt_obj.uncache()

        p1_obj = nib.load(str(pred_dir1 / f"{case_id}.nii.gz"))
        pred1 = p1_obj.get_fdata().astype(np.int32)
        p1_obj.uncache()

        p2_obj = nib.load(str(pred_dir2 / f"{case_id}.nii.gz"))
        pred2 = p2_obj.get_fdata().astype(np.int32)
        p2_obj.uncache()

        row = {"case_id": case_id}
        dices1, dices2 = [], []
        for name, idx in foreground_classes:
            d1 = calculate_3d_dice(gt, pred1, idx)
            d2 = calculate_3d_dice(gt, pred2, idx)
            row[f"model1_{name}"] = d1
            row[f"model2_{name}"] = d2
            dices1.append(d1)
            dices2.append(d2)
        row["model1_mean"] = float(np.mean(dices1))
        row["model2_mean"] = float(np.mean(dices2))
        results.append(row)

    class_means1 = {n: float(np.mean([r[f"model1_{n}"] for r in results])) for n, _ in foreground_classes}
    class_means2 = {n: float(np.mean([r[f"model2_{n}"] for r in results])) for n, _ in foreground_classes}
    overall1 = float(np.mean([r["model1_mean"] for r in results]))
    overall2 = float(np.mean([r["model2_mean"] for r in results]))

    print("\n================ 3D Dice Evaluation ================")
    print(f"{'Class':<10} {'Model1':>10} {'Model2':>10} {'Delta':>10}")
    print("-" * 44)
    for name, _ in foreground_classes:
        d = class_means2[name] - class_means1[name]
        print(f"{name:<10} {class_means1[name]:>10.4f} {class_means2[name]:>10.4f} {d:>+10.4f}")
    print("-" * 44)
    print(f"{'Overall':<10} {overall1:>10.4f} {overall2:>10.4f} {overall2-overall1:>+10.4f}")
    print("=" * 44)

    # Visualize worst Model1 cases
    worst = sorted(results, key=lambda x: x["model1_mean"])[: args.worst_n]
    print(f"\nGenerating visualizations for Model1's worst {args.worst_n} cases...")

    for rank, case_result in enumerate(worst, 1):
        case_id = case_result["case_id"]
        img_obj = nib.load(str(images_tr / f"{case_id}.nii.gz"))
        img_data = img_obj.get_fdata()
        img_obj.uncache()

        gt_obj = nib.load(str(labels_tr / f"{case_id}.nii.gz"))
        gt = gt_obj.get_fdata().astype(np.int32)
        gt_obj.uncache()

        p1_obj = nib.load(str(pred_dir1 / f"{case_id}.nii.gz"))
        pred1 = p1_obj.get_fdata().astype(np.int32)
        p1_obj.uncache()

        p2_obj = nib.load(str(pred_dir2 / f"{case_id}.nii.gz"))
        pred2 = p2_obj.get_fdata().astype(np.int32)
        p2_obj.uncache()

        out_png = output_dir / f"worst_{rank:02d}_{case_id}.png"
        visualize_case(case_result, img_data, gt, pred1, pred2, out_png, foreground_classes)
        print(f"  Saved {out_png.name}")

    # Summary bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    names = [n for n, _ in foreground_classes] + ["Overall"]
    m1_vals = [class_means1[n] for n, _ in foreground_classes] + [overall1]
    m2_vals = [class_means2[n] for n, _ in foreground_classes] + [overall2]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, m1_vals, w, label="Model1", color="#e74c3c")
    ax.bar(x + w / 2, m2_vals, w, label="Model2 (Cascade)", color="#3498db")
    ax.set_ylabel("Mean 3D Dice")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 1.0)
    ax.legend()
    ax.set_title("Model1 vs Model2 — Validation 3D Dice")
    for i, (v1, v2) in enumerate(zip(m1_vals, m2_vals)):
        ax.text(i - w / 2, v1 + 0.01, f"{v1:.3f}", ha="center", fontsize=8)
        ax.text(i + w / 2, v2 + 0.01, f"{v2:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    summary_plot = output_dir / "dice_comparison_summary.png"
    fig.savefig(summary_plot, dpi=150)
    plt.close(fig)

    report_path = output_dir / "evaluation_report.md"
    write_markdown_report(results, class_means1, class_means2, overall1, overall2,
                          report_path, args.worst_n)
    print(f"\nReport saved to {report_path}")
    print(f"Summary plot saved to {summary_plot}")


if __name__ == "__main__":
    main()
