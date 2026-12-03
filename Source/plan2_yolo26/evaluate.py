# -*- coding: utf-8 -*-
"""评估：YOLO26 检测指标 + 时间域段级/逐点指标。

Part A: 标准目标检测指标 (mAP50 / mAP50-95)
Part B: 在验证集文件上做完整推理，回映射到时间段，逐点 & 段级指标:
        Accuracy / Precision / Recall / F1 / IoU（分 X、Y 通道和总体）
用法:
    python evaluate.py --weights yolo26_best.pt
"""

import argparse
import json
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
from ultralytics import YOLO

from common import mask_to_segments, parse_file
from infer import detect_file

DATA_YAML = os.path.join("yolo_data_v2", "data.yaml")
MANIFEST = os.path.join("yolo_data_v2", "manifest.json")
SOURCE_BASES = [
    "../origin-dataset-check/convert-01",
    "../origin-dataset-check/convert-02",
    "../origin-dataset-check/convert-03",
    "../origin-dataset-check/convert-04",
]


def point_metrics(y_true, y_pred):
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return acc, prec, rec, f1, iou


def seg_iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union else 0.0


def segment_metrics(gt_mask, pred_mask):
    gt = mask_to_segments(gt_mask)
    pr = mask_to_segments(pred_mask)
    tp = 0
    used = [False] * len(pr)
    for a in gt:
        for j, b in enumerate(pr):
            if not used[j] and seg_iou(a, b) >= 0.5:
                tp += 1
                used[j] = True
                break
    fp = len(pr) - tp
    fn = len(gt) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return len(gt), len(pr), tp, fp, fn, prec, rec, f1


def locate_file(rel):
    for base in SOURCE_BASES:
        p = os.path.join(base, rel)
        if os.path.exists(p):
            return p
    return None


def main():
    p = argparse.ArgumentParser(description="YOLO26 evaluation")
    p.add_argument("--weights", default="yolo26_best.pt")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--merge_gap", type=int, default=10)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--limit", type=int, default=0, help="limit to first N val files (0=all)"
    )
    args = p.parse_args()

    model = YOLO(args.weights)

    print("=== Part A: detection metrics (yolo_data_v2 val) ===")
    metrics = model.val(data=DATA_YAML, imgsz=512, device=args.device, verbose=False)
    for k in ("metrics/mAP50(B)", "metrics/mAP50-95(B)"):
        v = getattr(metrics, k, None)
        if v is not None:
            print(f"  {k}: {float(v):.4f}")

    print("\n=== Part B: time-domain metrics on val files ===")
    manifest = json.load(open(MANIFEST, encoding="utf-8"))
    val_files = sorted({m["file"] for m in manifest.values() if m["split"] == "val"})
    if args.limit > 0:
        val_files = val_files[: args.limit]
    print(f"  val files: {len(val_files)}")

    agg = {}
    for ch in ("X", "Y"):
        agg[ch] = {
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "gt_seg": 0,
            "pred_seg": 0,
            "tp_seg": 0,
        }

    for rel in val_files:
        full = locate_file(rel)
        if full is None:
            print(f"  SKIP missing: {rel}")
            continue
        parsed = parse_file(full)
        if parsed is None:
            continue
        time, left_x, left_y = parsed
        pred_x, pred_y = detect_file(
            model,
            time,
            left_x,
            left_y,
            conf=args.conf,
            merge_gap=args.merge_gap,
            device=args.device,
        )
        from infer import build_gt_from_dataset

        gx = build_gt_from_dataset("yolo_data_v2", manifest, rel, time, "X")
        gy = build_gt_from_dataset("yolo_data_v2", manifest, rel, time, "Y")
        for ch, pred, gt in (("X", pred_x, gx), ("Y", pred_y, gy)):
            a = agg[ch]
            m = point_metrics(gt, pred)
            a["tp"] += int(((pred == 1) & (gt == 1)).sum())
            a["tn"] += int(((pred == 0) & (gt == 0)).sum())
            a["fp"] += int(((pred == 1) & (gt == 0)).sum())
            a["fn"] += int(((pred == 0) & (gt == 1)).sum())
            s = segment_metrics(gt, pred)
            a["gt_seg"] += s[0]
            a["pred_seg"] += s[1]
            a["tp_seg"] += s[2]

    print(
        "\n  channel |  Acc     Prec    Rec     F1      IoU   |  GT_seg  Pred_seg  TP_seg  SegP   SegR   SegF1"
    )
    overall_tp = overall_tn = overall_fp = overall_fn = 0
    for ch in ("X", "Y"):
        a = agg[ch]
        # compute from raw counts
        tp, tn, fp, fn = a["tp"], a["tn"], a["fp"], a["fn"]
        acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else 0
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        iou = tp / (tp + fp + fn) if tp + fp + fn else 0
        sp = a["tp_seg"] / a["pred_seg"] if a["pred_seg"] else 0
        sr = a["tp_seg"] / a["gt_seg"] if a["gt_seg"] else 0
        sf1 = 2 * sp * sr / (sp + sr) if sp + sr else 0
        overall_tp += tp
        overall_tn += tn
        overall_fp += fp
        overall_fn += fn
        print(
            f"  {ch}      | {acc:.4f}  {prec:.4f}  {rec:.4f}  {f1:.4f}  {iou:.4f}  | "
            f"{a['gt_seg']:7d}  {a['pred_seg']:8d}  {a['tp_seg']:6d}  {sp:.3f}  {sr:.3f}  {sf1:.3f}"
        )

    tp, tn, fp, fn = overall_tp, overall_tn, overall_fp, overall_fn
    acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) else 0
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0
    print(f"  ALL    | {acc:.4f}  {prec:.4f}  {rec:.4f}  {f1:.4f}  {iou:.4f}")


if __name__ == "__main__":
    main()
