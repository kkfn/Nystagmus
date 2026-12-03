# -*- coding: utf-8 -*-
"""在验证文件上扫描置信度阈值，评估 P/R/F1/IoU，寻找最佳工作点。

用法:
    python threshold_sweep.py --weights <best.pt> --data-dir yolo_data_v2 [--device 0]
"""

import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
from ultralytics import YOLO

from common import mask_to_segments, parse_file
from infer import build_gt_from_dataset, detect_file

SOURCE_BASES = [
    "../origin-dataset-check/convert-01",
    "../origin-dataset-check/convert-02",
    "../origin-dataset-check/convert-03",
    "../origin-dataset-check/convert-04",
]


def seg_iou(a, b):
    inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
    union = (a[1] - a[0] + 1) + (b[1] - b[0] + 1) - inter
    return inter / union if union else 0.0


def metrics(gt, pred):
    tp = int(((pred == 1) & (gt == 1)).sum())
    fp = int(((pred == 1) & (gt == 0)).sum())
    fn = int(((pred == 0) & (gt == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return prec, rec, f1, iou, tp, fp, fn


def seg_metrics(gt, pred):
    g = mask_to_segments(gt)
    p = mask_to_segments(pred)
    tp = 0
    used = [False] * len(p)
    for a in g:
        for j, b in enumerate(p):
            if not used[j] and seg_iou(a, b) >= 0.5:
                tp += 1
                used[j] = True
                break
    fp = len(p) - tp
    fn = len(g) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return len(g), len(p), tp, fp, fn, prec, rec, f1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--data-dir", default="yolo_data_v2")
    p.add_argument("--device", default="cuda")
    p.add_argument("--merge_gap", type=int, default=10)
    p.add_argument("--tta", action="store_true")
    p.add_argument(
        "--conf",
        type=float,
        nargs="+",
        default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
    )
    args = p.parse_args()

    manifest = json.load(
        open(os.path.join(args.data_dir, "manifest.json"), encoding="utf-8")
    )
    val_files = sorted({m["file"] for m in manifest.values() if m["split"] == "val"})
    print(f"val files: {len(val_files)}")

    model = YOLO(args.weights)
    confs = args.conf

    gts = {}
    for rel in val_files:
        full = None
        for b in SOURCE_BASES:
            cand = os.path.join(b, rel)
            if os.path.exists(cand):
                full = cand
                break
        if full is None:
            continue
        parsed = parse_file(full)
        if parsed is None:
            continue
        time, lx, ly = parsed
        gx = build_gt_from_dataset(args.data_dir, manifest, rel, time, "X")
        gy = build_gt_from_dataset(args.data_dir, manifest, rel, time, "Y")
        gts[rel] = (time, lx, ly, gx, gy)

    print(
        f"\n{'conf':>5} | {'P':>6} {'R':>6} {'F1':>6} {'IoU':>6} | {'X_F1':>6} {'Y_F1':>6} | "
        f"{'SegP':>6} {'SegR':>6} {'SegF1':>6} | {'TP':>6} {'FP':>6} {'FN':>6}"
    )
    print("-" * 90)
    results = []
    for conf in confs:
        agg = {ch: dict(tp=0, fp=0, fn=0) for ch in ("X", "Y")}
        tot = dict(tp=0, fp=0, fn=0)
        seg_tot = dict(g=0, p=0, tp=0)
        for rel, (time, lx, ly, gx, gy) in gts.items():
            px, py = detect_file(
                model,
                time,
                lx,
                ly,
                conf=conf,
                merge_gap=args.merge_gap,
                device=args.device,
                tta=args.tta,
            )
            for ch, pred, gt in (("X", px, gx), ("Y", py, gy)):
                a = agg[ch]
                _, _, _, _, tp, fp, fn = metrics(gt, pred)
                a["tp"] += tp
                a["fp"] += fp
                a["fn"] += fn
                tot["tp"] += tp
                tot["fp"] += fp
                tot["fn"] += fn
                g, p_, tp_, fp_, fn_, sp, sr, sf1 = seg_metrics(gt, pred)
                seg_tot["g"] += g
                seg_tot["p"] += p_
                seg_tot["tp"] += tp_

        def f1(tp, fp, fn):
            prec = tp / (tp + fp) if tp + fp else 0
            rec = tp / (tp + fn) if tp + fn else 0
            return 2 * prec * rec / (prec + rec) if prec + rec else 0

        P = tot["tp"] / (tot["tp"] + tot["fp"]) if tot["tp"] + tot["fp"] else 0
        R = tot["tp"] / (tot["tp"] + tot["fn"]) if tot["tp"] + tot["fn"] else 0
        F1 = 2 * P * R / (P + R) if P + R else 0
        IoU = (
            tot["tp"] / (tot["tp"] + tot["fp"] + tot["fn"])
            if tot["tp"] + tot["fp"] + tot["fn"]
            else 0
        )
        sp = seg_tot["tp"] / seg_tot["p"] if seg_tot["p"] else 0
        sr = seg_tot["tp"] / seg_tot["g"] if seg_tot["g"] else 0
        sf1 = 2 * sp * sr / (sp + sr) if sp + sr else 0
        print(
            f"{conf:>5.2f} | {P:>6.3f} {R:>6.3f} {F1:>6.3f} {IoU:>6.3f} | "
            f"{f1(agg['X']['tp'], agg['X']['fp'], agg['X']['fn']):>6.3f} "
            f"{f1(agg['Y']['tp'], agg['Y']['fp'], agg['Y']['fn']):>6.3f} | "
            f"{sp:>6.3f} {sr:>6.3f} {sf1:>6.3f} | "
            f"{tot['tp']:>6} {tot['fp']:>6} {tot['fn']:>6}"
        )
        results.append(dict(conf=conf, P=P, R=R, F1=F1, IoU=IoU, segF1=sf1))

    best = max(results, key=lambda r: r["F1"])
    print(
        f"\nBest F1 point: conf={best['conf']:.2f} P={best['P']:.3f} R={best['R']:.3f} "
        f"F1={best['F1']:.3f} IoU={best['IoU']:.3f}"
    )


if __name__ == "__main__":
    main()
