# -*- coding: utf-8 -*-
"""数据准备：将 1D 眼动波形渲染为 512x128 图像 + YOLO 标签。

单通道设计:
    - 每张图只含一个通道波形 (Left_X 或 Left_Y)，512x128，X/Y 不做区分，单类 abnormal
    - segmentsLeftX -> X 图, segmentsLeftY -> Y 图
    - 每个标注段映射为一个水平条状检测框 (高=整幅图 h=1.0, 宽=该段时间在窗口内的采样区间)
    - 长段过滤: 时长 > max_seg_samples 采样点的标注被剔除 (默认 128 点, ~0.67s)

用法:
    python prepare_data.py [--out yolo_data_v2] [--old] [--max-seg-samples 128]
      --old  使用旧数据源 (datav2 / data3) 而非 origin-dataset-check

输出目录:
    <out>/
        images/{train,val}/*.png
        labels/{train,val}/*.txt
        data.yaml
        manifest.json
"""

import argparse
import hashlib
import json
import os

import numpy as np

from common import (
    IMG_H,
    IMG_W,
    SAMPLE_STEP,
    STRIDE,
    WINDOW_ORIG,
    downsample,
    filter_long_segments,
    parse_file,
    render_wave_image,
    window_boxes,
)

VAL_SPLIT = 0.2
SEED = 42
CLASS_NAMES = ["abnormal"]

NEW_SOURCES = [
    {
        "base": "../origin-dataset-check/convert-01",
        "annotation": "../origin-dataset-check/convert-01/.vngmark-selections.json",
    },
    {
        "base": "../origin-dataset-check/convert-02",
        "annotation": "../origin-dataset-check/convert-02/.vngmark-selections.json",
    },
    {
        "base": "../origin-dataset-check/convert-03",
        "annotation": "../origin-dataset-check/convert-03/.vngmark-selections.json",
    },
    {
        "base": "../origin-dataset-check/convert-04",
        "annotation": "../origin-dataset-check/convert-04/.vngmark-selections.json",
    },
]

OLD_SOURCES = [
    {"base": "../datav2", "annotation": "../datav2/.vngmark-selections.json"},
    {
        "base": "../data3/convert-05",
        "annotation": "../data3/convert-05/.vngmark-selections.json",
    },
    {
        "base": "../data3/convert-06",
        "annotation": "../data3/convert-06/.vngmark-selections.json",
    },
]


def split_of(rel_path):
    h = hashlib.sha1(rel_path.encode("utf-8")).hexdigest()
    return "val" if int(h[:2], 16) < int(VAL_SPLIT * 255) else "train"


def collect_files(ann):
    """标注文件 = markedFiles ∪ segmentsLeftX keys ∪ segmentsLeftY keys。"""
    return sorted(
        set(ann.get("markedFiles", []))
        | set(ann.get("segmentsLeftX", {}))
        | set(ann.get("segmentsLeftY", {}))
    )


def process_file(src, ann, rel_path, file_id, output_dir, max_seg_samples):
    full_path = os.path.join(src["base"], rel_path)
    parsed = parse_file(full_path)
    if parsed is None:
        return []
    time, left_x, left_y = parsed
    segs_x = filter_long_segments(
        time, ann.get("segmentsLeftX", {}).get(rel_path, []), max_seg_samples
    )
    segs_y = filter_long_segments(
        time, ann.get("segmentsLeftY", {}).get(rel_path, []), max_seg_samples
    )

    split = split_of(rel_path)
    img_dir = os.path.join(output_dir, "images", split)
    lbl_dir = os.path.join(output_dir, "labels", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    results = []
    if len(time) < WINDOW_ORIG:
        return results
    for w0 in range(0, len(time) - WINDOW_ORIG + 1, STRIDE):
        w1 = w0 + WINDOW_ORIG
        for ch, wave, segs in (("X", left_x, segs_x), ("Y", left_y, segs_y)):
            if np.isnan(wave[w0:w1]).mean() > 0.5:
                continue
            boxes = window_boxes(time, w0, w1, segs)
            name = f"{file_id:04d}_{w0:05d}_{ch}"
            img_path = os.path.join(img_dir, name + ".png")
            lbl_path = os.path.join(lbl_dir, name + ".txt")
            render_wave_image(downsample(wave[w0:w1]), img_path)
            with open(lbl_path, "w", encoding="utf-8") as f:
                for b in boxes:
                    f.write(f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}\n")
            results.append(
                {
                    "name": name,
                    "split": split,
                    "file": rel_path,
                    "w0": w0,
                    "w1": w1,
                    "channel": ch,
                    "time0": float(time[w0]),
                    "time1": float(time[w1 - 1]),
                    "boxes": len(boxes),
                }
            )
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="yolo_data_v2")
    p.add_argument("--old", action="store_true", help="使用旧数据源 (datav2/data3)")
    p.add_argument(
        "--max-seg-samples",
        type=int,
        default=128,
        help="剔除时长超过该采样点数的标注段 (0=不过滤)",
    )
    p.add_argument(
        "--neg-ratio",
        type=float,
        default=0.0,
        help="负样本裁剪: 每 split 最多保留 正样本x此比例 的负样本 (0=不裁剪)",
    )
    args = p.parse_args()
    OUTPUT_DIR = args.out
    SOURCES = OLD_SOURCES if args.old else NEW_SOURCES
    max_seg = args.max_seg_samples

    print(
        f"image: {IMG_W}x{IMG_H}, window_orig={WINDOW_ORIG}, ds={SAMPLE_STEP}, "
        f"stride={STRIDE}, out={OUTPUT_DIR}, "
        f"max_seg_samples={max_seg}, neg_ratio={args.neg_ratio}"
    )
    print("sources:", [s["base"] for s in SOURCES])

    for src in SOURCES:
        with open(src["annotation"], "r", encoding="utf-8") as f:
            src["ann"] = json.load(f)

    manifest = {}
    stats = {
        "train": {"img": 0, "pos": 0, "boxes": 0},
        "val": {"img": 0, "pos": 0, "boxes": 0},
    }

    file_id = 0
    for src in SOURCES:
        ann = src["ann"]
        for rel_path in collect_files(ann):
            full_path = os.path.join(src["base"], rel_path)
            if not os.path.exists(full_path):
                print(f"  SKIP not found: {full_path}")
                continue
            for meta in process_file(src, ann, rel_path, file_id, OUTPUT_DIR, max_seg):
                manifest[meta["name"]] = meta
                st = stats[meta["split"]]
                st["img"] += 1
                if meta["boxes"]:
                    st["pos"] += 1
                st["boxes"] += meta["boxes"]
            file_id += 1
            if file_id % 10 == 0:
                print(
                    f"  {file_id} files processed, {sum(s['img'] for s in stats.values())} images"
                )

    if args.neg_ratio > 0:
        rng = np.random.RandomState(SEED)
        for split in ("train", "val"):
            items = [m for m in manifest.values() if m["split"] == split]
            pos = [m for m in items if m["boxes"] > 0]
            neg = [m for m in items if m["boxes"] == 0]
            max_neg = max(1, int(len(pos) * args.neg_ratio))
            if len(neg) <= max_neg:
                continue
            drop_idx = rng.choice(len(neg), size=len(neg) - max_neg, replace=False)
            for di in drop_idx:
                m = neg[di]
                for sub in ("images", "labels"):
                    ext = "txt" if sub == "labels" else "png"
                    p = os.path.join(OUTPUT_DIR, sub, split, m["name"] + "." + ext)
                    if os.path.exists(p):
                        os.remove(p)
                manifest.pop(m["name"])
                stats[split]["img"] -= 1
            print(f"  trim negatives {split}: {len(neg)} -> {max_neg}")

    with open(os.path.join(OUTPUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(OUTPUT_DIR).replace(os.sep, '/')}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(CLASS_NAMES)}\n")
        f.write(
            "names: " + json.dumps({i: n for i, n in enumerate(CLASS_NAMES)}) + "\n"
        )

    print("\n=== Stats ===")
    for s in ("train", "val"):
        st = stats[s]
        print(
            f"{s}: {st['img']} images, {st['pos']} positive, "
            f"{st['boxes']} boxes (pos ratio {st['pos'] / max(st['img'], 1):.2%})"
        )
    print(f"Output -> {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
