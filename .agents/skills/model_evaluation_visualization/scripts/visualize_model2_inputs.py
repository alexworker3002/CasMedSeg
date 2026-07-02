#!/usr/bin/env python3
"""Visualize Model2's 7-channel cascade inputs (MRI + HP/HR masks)."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import nibabel as nib
import numpy as np


CHANNEL_NAMES = [
    ("0000", "MRI", "gray"),
    ("0001", "HP_LV", "Reds"),
    ("0002", "HP_MYO", "Greens"),
    ("0003", "HP_RV", "Blues"),
    ("0004", "HR_LV", "Reds"),
    ("0005", "HR_MYO", "Greens"),
    ("0006", "HR_RV", "Blues"),
]

HP_COLORS = {"LV": "#e74c3c", "MYO": "#2ecc71", "RV": "#3498db"}
GT_LABELS = {1: "LV", 2: "MYO", 3: "RV"}


def _mask_overlay(mask, rgb, alpha=0.55):
    rgba = np.zeros((*mask.shape, 4))
    rgba[mask] = (*rgb, alpha)
    return rgba


def parse_args():
    p = argparse.ArgumentParser(description="Visualize Model2 7-channel cascade inputs.")
    p.add_argument("--cascade_dir", default="data/raw/Dataset102_MnM_EDES_Cascade")
    p.add_argument("--labels_dir", default=None,
                   help="Optional labels dir for GT overlay (default: cascade_dir/labelsTr)")
    p.add_argument("--cases", nargs="+", required=True, help="Case IDs to visualize.")
    p.add_argument("--output_dir", default="documents/model2_inputs")
    p.add_argument("--slice_idx", type=int, default=None,
                   help="Fixed slice index; auto-pick if omitted.")
    return p.parse_args()


def load_channels(case_id, images_dir):
    channels = {}
    for suffix, name, _ in CHANNEL_NAMES:
        path = images_dir / f"{case_id}_{suffix}.nii.gz"
        obj = nib.load(str(path))
        channels[name] = obj.get_fdata().astype(np.float32)
        obj.uncache()
    return channels


def pick_slice(channels, labels=None):
    if labels is not None:
        fg = labels > 0
        if fg.any():
            per_slice = fg.sum(axis=(0, 1))
            return int(np.argmax(per_slice))
    mri = channels["MRI"]
    return mri.shape[2] // 2


def plot_raw_channels(case_id, channels, z, out_path):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()

    mri_sl = channels["MRI"][:, :, z]
    vmin, vmax = np.percentile(mri_sl, 1), np.percentile(mri_sl, 99)

    for ax, (suffix, name, cmap) in zip(axes, CHANNEL_NAMES):
        sl = channels[name][:, :, z]
        if name == "MRI":
            ax.imshow(sl, cmap=cmap, vmin=vmin, vmax=vmax)
        else:
            ax.imshow(sl, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.axis("off")

    axes[-1].axis("off")
    fig.suptitle(f"Model2 Input — {case_id} (slice z={z})", fontsize=13, y=1.0)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_overlay_comparison(case_id, channels, labels, z, out_path):
    mri_sl = channels["MRI"][:, :, z]
    vmin, vmax = np.percentile(mri_sl, 1), np.percentile(mri_sl, 99)
    gt_sl = labels[:, :, z] if labels is not None else None

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))

    # Row 1: MRI + GT
    axes[0, 0].imshow(mri_sl, cmap="gray", vmin=vmin, vmax=vmax)
    axes[0, 0].set_title("MRI (ch0)", fontweight="bold")
    axes[0, 0].axis("off")

    if gt_sl is not None:
        axes[0, 1].imshow(mri_sl, cmap="gray", vmin=vmin, vmax=vmax)
        for lbl, cls in GT_LABELS.items():
            rgb = plt.matplotlib.colors.to_rgb(HP_COLORS[cls])
            axes[0, 1].imshow(_mask_overlay(gt_sl == lbl, rgb))
        axes[0, 1].set_title("Ground Truth", fontweight="bold")
    else:
        axes[0, 1].text(0.5, 0.5, "No GT", ha="center", va="center")
        axes[0, 1].set_title("Ground Truth", fontweight="bold")
    axes[0, 1].axis("off")

    # HP composite on MRI
    axes[0, 2].imshow(mri_sl, cmap="gray", vmin=vmin, vmax=vmax)
    for cls, key in [("LV", "HP_LV"), ("MYO", "HP_MYO"), ("RV", "HP_RV")]:
        mask = channels[key][:, :, z] > 0.5
        overlay = np.zeros((*mask.shape, 4))
        rgb = plt.matplotlib.colors.to_rgb(HP_COLORS[cls])
        overlay[mask] = (*rgb, 0.55)
        axes[0, 2].imshow(overlay)
    axes[0, 2].set_title("HP masks on MRI (ch1-3, 1% ratio)", fontweight="bold")
    axes[0, 2].axis("off")

    # Row 2: individual HP vs HR per class
    for col, cls in enumerate(["LV", "MYO", "RV"]):
        ax = axes[1, col]
        ax.imshow(mri_sl, cmap="gray", vmin=vmin, vmax=vmax)

        hp_mask = channels[f"HP_{cls}"][:, :, z] > 0.5
        hr_mask = channels[f"HR_{cls}"][:, :, z] > 0.5
        rgb = plt.matplotlib.colors.to_rgb(HP_COLORS[cls])

        hp_overlay = _mask_overlay(hp_mask, rgb, alpha=0.7)
        ax.imshow(hp_overlay)

        hr_only = hr_mask & ~hp_mask
        hr_overlay = _mask_overlay(hr_only, rgb, alpha=0.35)
        ax.imshow(hr_overlay)

        ax.contour(hr_mask.astype(float), levels=[0.5], colors=[HP_COLORS[cls]],
                   linewidths=1.2, linestyles="--")
        ax.set_title(f"{cls}: HP (solid) vs HR (dashed contour)", fontweight="bold")
        ax.axis("off")

    patches = [
        mpatches.Patch(color=HP_COLORS["LV"], label="LV"),
        mpatches.Patch(color=HP_COLORS["MYO"], label="MYO"),
        mpatches.Patch(color=HP_COLORS["RV"], label="RV"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        f"Model2 Cascade Input — {case_id} (slice z={z})\n"
        "HP = 1% volume ratio (high precision)  |  HR = 99% volume ratio (high recall)",
        fontsize=12, y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent.parent
    cascade_dir = root / args.cascade_dir
    images_dir = cascade_dir / "imagesTr"
    labels_dir = Path(args.labels_dir) if args.labels_dir else cascade_dir / "labelsTr"
    output_dir = root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(cascade_dir / "dataset.json") as f:
        dataset_info = json.load(f)
    channel_map = dataset_info["channel_names"]

    index_lines = [
        "# Model2 七通道输入可视化\n",
        "通道构成（来自 `dataset.json`）：\n",
        "| 通道 | 名称 | 说明 |",
        "| --- | --- | --- |",
        "| 0 | MRI | 原始 MRI |",
        "| 1-3 | HP_LV / HP_MYO / HP_RV | Model1 概率图按 **1%** 体积比截断（高精度） |",
        "| 4-6 | HR_LV / HR_MYO / HR_RV | Model1 概率图按 **99%** 体积比截断（高召回） |",
        "\n## 病例可视化\n",
    ]

    for case_id in args.cases:
        print(f"Visualizing {case_id}...")
        channels = load_channels(case_id, images_dir)

        labels = None
        lab_path = labels_dir / f"{case_id}.nii.gz"
        if lab_path.exists():
            lab_obj = nib.load(str(lab_path))
            labels = lab_obj.get_fdata().astype(np.int32)
            lab_obj.uncache()

        z = args.slice_idx if args.slice_idx is not None else pick_slice(channels, labels)

        raw_png = output_dir / f"{case_id}_7ch_raw.png"
        overlay_png = output_dir / f"{case_id}_7ch_overlay.png"
        plot_raw_channels(case_id, channels, z, raw_png)
        plot_overlay_comparison(case_id, channels, labels, z, overlay_png)
        print(f"  Saved {raw_png.name}, {overlay_png.name}")

        index_lines.append(f"### {case_id} (slice z={z})\n")
        index_lines.append(f"**7 通道原图：**\n\n![{case_id} raw]({raw_png.name})\n")
        index_lines.append(f"**HP/HR 叠加对比：**\n\n![{case_id} overlay]({overlay_png.name})\n")

    (output_dir / "README.md").write_text("\n".join(index_lines) + "\n")
    print(f"\nIndex saved to {output_dir / 'README.md'}")


if __name__ == "__main__":
    main()
