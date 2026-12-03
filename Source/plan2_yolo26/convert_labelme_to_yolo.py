# -*- coding: utf-8 -*-
"""LabelMe(JSON) -> YOLO 数据集转换。

读取人工标注的 LabelMe 目录 (每张图旁同名 .json)，按 manifest 的 train/val 文件级划分，
输出 ultralytics YOLO 结构:
    <out>/images/{train,val}/*.png
    <out>/labels/{train,val}/*.txt
    <out>/data.yaml
    <out>/classes.txt

用法:
    python convert_labelme_to_yolo.py --labelme ../dataset_labelme \
        --manifest yolo_data_v2/manifest.json --out yolo_data_v2
"""

import argparse
import json
import os
import shutil

IMG_W, IMG_H = 512, 128


def shape_to_yolo(shape):
    """LabelMe rectangle -> (class_id, xc, yc, w, h) 归一化坐标。"""
    label = shape.get("label", "")
    pts = shape.get("points", [])
    if shape.get("shape_type") != "rectangle" or len(pts) < 2:
        return None
    (x1, y1), (x2, y2) = pts[0], pts[1]
    x1 = min(max(x1, 0.0), IMG_W)
    x2 = min(max(x2, 0.0), IMG_W)
    y1 = min(max(y1, 0.0), IMG_H)
    y2 = min(max(y2, 0.0), IMG_H)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    xc = (x1 + x2) / 2.0 / IMG_W
    yc = (y1 + y2) / 2.0 / IMG_H
    bw = (x2 - x1) / IMG_W
    bh = (y2 - y1) / IMG_H
    return (label, xc, yc, bw, bh)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labelme", default="../dataset_labelme")
    p.add_argument("--manifest", default="yolo_data_v2/manifest.json")
    p.add_argument("--out", default="yolo_data_v2")
    p.add_argument("--class-name", default="wave", help="labels 中使用的类别名")
    args = p.parse_args()

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    labels = []
    if os.path.exists(os.path.join(args.labelme, "labels.txt")):
        labels = [
            l.strip()
            for l in open(os.path.join(args.labelme, "labels.txt"), encoding="utf-8")
            if l.strip()
        ]
    if args.class_name not in labels:
        labels.append(args.class_name)
    class_id = {name: i for i, name in enumerate(labels)}

    stats = {
        "train": {"img": 0, "pos": 0, "boxes": 0},
        "val": {"img": 0, "pos": 0, "boxes": 0},
    }
    n_conv = 0
    n_skip = 0
    for name, meta in manifest.items():
        split = meta["split"]
        json_path = os.path.join(args.labelme, name + ".json")
        png_path = os.path.join(args.labelme, name + ".png")
        if not os.path.exists(json_path):
            n_skip += 1
            continue
        img_dir = os.path.join(args.out, "images", split)
        lbl_dir = os.path.join(args.out, "labels", split)
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        shutil.copy(png_path, os.path.join(img_dir, name + ".png"))
        data = json.load(open(json_path, encoding="utf-8"))
        lines = []
        for shape in data.get("shapes", []):
            r = shape_to_yolo(shape)
            if r is None:
                continue
            label, xc, yc, bw, bh = r
            if label not in class_id:
                class_id[label] = len(labels)
                labels.append(label)
            lines.append(f"{class_id[label]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        with open(os.path.join(lbl_dir, name + ".txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        st = stats[split]
        st["img"] += 1
        if lines:
            st["pos"] += 1
        st["boxes"] += len(lines)
        n_conv += 1

    with open(os.path.join(args.out, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(labels) + "\n")
    with open(os.path.join(args.out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(args.out).replace(os.sep, '/')}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(labels)}\n")
        f.write("names: " + json.dumps({i: n for i, n in enumerate(labels)}) + "\n")

    print(f"converted: {n_conv}, skipped(missing json): {n_skip}")
    print("classes:", labels)
    for s in ("train", "val"):
        st = stats[s]
        print(
            f"{s}: {st['img']} img, {st['pos']} pos, {st['boxes']} boxes "
            f"(pos {st['pos'] / max(st['img'], 1):.1%})"
        )
    print(f"Output -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
