# -*- coding: utf-8 -*-
"""从数据集抽取若干带框样本叠加显示，人工校验波形图与标签是否正确。

用法:
    python preview.py [--data-dir yolo_data_v2]
"""

import argparse
import json
import os
import random

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUTPUT_DIR = "yolo_data_v2"
N = 12
SEED = 42


def draw_boxes(img, label_path):
    img = np.asarray(img)
    fig, ax = plt.subplots(figsize=(8, 4), dpi=100)
    ax.imshow(img)
    ax.axis("off")
    h, w = img.shape[:2]
    if os.path.exists(label_path):
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                _, xc, yc, bw, bh = map(float, parts[:5])
                x0 = (xc - bw / 2) * w
                y0 = (yc - bh / 2) * h
                ax.add_patch(
                    plt.Rectangle(
                        (x0, y0),
                        bw * w,
                        bh * h,
                        fill=False,
                        edgecolor="red",
                        linewidth=2,
                    )
                )
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="yolo_data_v2")
    args = p.parse_args()
    OUTPUT_DIR = args.data_dir
    PREVIEW_DIR = os.path.join(OUTPUT_DIR, "preview")
    manifest = json.load(
        open(os.path.join(OUTPUT_DIR, "manifest.json"), encoding="utf-8")
    )
    os.makedirs(PREVIEW_DIR, exist_ok=True)
    positive = [m for m in manifest.values() if m["boxes"] > 0]
    negative = [m for m in manifest.values() if m["boxes"] == 0]
    rng = random.Random(SEED)
    picks = rng.sample(positive, min(N, len(positive)))
    picks += rng.sample(negative, min(N // 3, len(negative)))
    rng.shuffle(picks)

    figs = []
    for m in picks:
        split = m["split"]
        img_path = os.path.join(OUTPUT_DIR, "images", split, m["name"] + ".png")
        lbl_path = os.path.join(OUTPUT_DIR, "labels", split, m["name"] + ".txt")
        img = Image.open(img_path)
        fig = draw_boxes(img, lbl_path)
        figs.append(fig)

    for i, fig in enumerate(figs):
        fig.savefig(
            os.path.join(PREVIEW_DIR, f"sample_{i:02d}.png"), bbox_inches="tight"
        )
        plt.close(fig)

    cols = 3
    rows = (len(figs) + cols - 1) // cols
    grid, axes = plt.subplots(rows, cols, figsize=(8 * cols, 4 * rows))
    for ax, m in zip(axes.ravel(), picks):
        img_path = os.path.join(OUTPUT_DIR, "images", m["split"], m["name"] + ".png")
        lbl_path = os.path.join(OUTPUT_DIR, "labels", m["split"], m["name"] + ".txt")
        ax.imshow(np.asarray(Image.open(img_path)))
        ax.axis("off")
        h, w = 256, 512
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                _, xc, yc, bw, bh = map(float, parts[:5])
                ax.add_patch(
                    plt.Rectangle(
                        ((xc - bw / 2) * w, (yc - bh / 2) * h),
                        bw * w,
                        bh * h,
                        fill=False,
                        edgecolor="red",
                        linewidth=2,
                    )
                )
    for ax in axes.ravel()[len(picks) :]:
        ax.axis("off")
    grid.savefig(os.path.join(PREVIEW_DIR, "montage.png"), bbox_inches="tight", dpi=100)
    plt.close(grid)
    print(f"Preview saved to {PREVIEW_DIR} ({len(figs)} samples)")


if __name__ == "__main__":
    main()
