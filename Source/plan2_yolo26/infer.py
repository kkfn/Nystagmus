# -*- coding: utf-8 -*-
"""推理：将 .dat.txt 波形渲染为图像，用 YOLO26 检测异常段并回映射为时间段。

用法:
    python infer.py --weights yolo26_best.pt --input <file.dat.txt> [--annotation <json> --rel <rel_path>]
    python infer.py --weights yolo26_best.pt --input <file.dat.txt> --output out.csv
"""

import argparse
import json
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
from ultralytics import YOLO

from common import (
    IMG_H,
    IMG_W,
    SAMPLE_STEP,
    STRIDE,
    WINDOW_ORIG,
    WINDOW_SIZE,
    downsample,
    mask_to_segments,
    parse_file,
    render_wave_to_array,
)

ANNOTATION_SOURCES = [
    "../origin-dataset-check/convert-01/.vngmark-selections.json",
    "../origin-dataset-check/convert-02/.vngmark-selections.json",
    "../origin-dataset-check/convert-03/.vngmark-selections.json",
    "../origin-dataset-check/convert-04/.vngmark-selections.json",
]


def fill_gaps(mask, max_gap):
    if max_gap <= 0:
        return mask.copy()
    segs = mask_to_segments(mask)
    if len(segs) < 2:
        return mask.copy()
    out = mask.copy()
    for i in range(len(segs) - 1):
        s_end, t_start = segs[i][1], segs[i + 1][0]
        gap = t_start - s_end - 1
        if 0 < gap <= max_gap:
            out[s_end + 1 : t_start] = 1.0
    return out


def load_annotation(annotation_path):
    if not annotation_path:
        return None
    with open(annotation_path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_annotation_for(file_path):
    full = os.path.normpath(os.path.abspath(file_path))
    for ann_rel in ANNOTATION_SOURCES:
        ann_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ann_rel)
        if not os.path.exists(ann_path):
            continue
        ann = load_annotation(ann_path)
        base_dir = os.path.normpath(os.path.dirname(ann_path))
        rel_paths = (
            set(ann.get("markedFiles", []))
            | set(ann.get("segmentsLeftX", {}))
            | set(ann.get("segmentsLeftY", {}))
        )
        for rel in rel_paths:
            candidate = os.path.normpath(os.path.join(base_dir, rel))
            if os.path.normpath(os.path.abspath(candidate)) == full:
                return ann, rel
    return None, None


def remove_tiny_segments(mask, min_len):
    if min_len <= 0:
        return mask.copy()
    out = mask.copy()
    for s, e in mask_to_segments(mask):
        if e - s + 1 < min_len:
            out[s : e + 1] = 0.0
    return out


def detect_channel(
    model, wave, time, conf=0.15, merge_gap=0, device="cpu", min_seg_len=0, tta=False
):
    """逐点最大置信度累积 + 阈值判定。

    - 以低阈值(0.001)取回全部候选框，每个采样点记录所有覆盖窗口中的最大检测置信度
    - 再按 conf 阈值判定：真实段在重叠窗口里置信度高，弱检出也能保留
    - tta=True: 测试时增强(原图+翻转融合)，可明显提升召回
    - 后处理: 合并间隙 + 去除超短噪声段
    """
    n = len(time)
    if n < WINDOW_ORIG:
        return np.zeros(n)
    conf_map = np.zeros(n)
    arrays = []
    windows = []
    for w0 in range(0, n - WINDOW_ORIG + 1, STRIDE):
        w1 = w0 + WINDOW_ORIG
        # render_wave_to_array 返回 RGB, 而 ultralytics predict 对 numpy 数组按 BGR 解析,
        # 故此处反转为 BGR 再送入 (predict 内部再转回 RGB), 保证与训练/C++ 一致。
        arrays.append(render_wave_to_array(downsample(wave[w0:w1]))[:, :, ::-1])
        windows.append((w0, w1))

    results = model.predict(
        arrays,
        conf=0.001,
        imgsz=[IMG_H, IMG_W],
        device=device,
        verbose=False,
        augment=tta,
    )
    for r, (w0, w1) in zip(results, windows):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        for box, c in zip(xyxy, confs):
            x0, y0, x1, y1 = box
            xc = (x0 + x1) / 2.0 / IMG_W
            bw = (x1 - x0) / IMG_W
            px0 = max(0, int(round((xc - bw / 2) * IMG_W)))
            px1 = min(WINDOW_SIZE, int(round((xc + bw / 2) * IMG_W)))
            # 像素 px 覆盖原始采样 [w0 + px*SAMPLE_STEP, w0 + px*SAMPLE_STEP + SAMPLE_STEP-1]
            o0 = w0 + px0 * SAMPLE_STEP
            o1 = w0 + (px1 + 1) * SAMPLE_STEP
            seg = conf_map[o0:o1]
            np.maximum(seg, c, out=seg)

    mask = (conf_map >= conf).astype(np.float32)
    mask = fill_gaps(mask, merge_gap)
    mask = remove_tiny_segments(mask, min_seg_len)
    return mask


def detect_file(
    model,
    time,
    left_x,
    left_y,
    conf=0.15,
    merge_gap=0,
    device="cpu",
    min_seg_len=0,
    tta=False,
):
    mask_x = detect_channel(
        model, left_x, time, conf, merge_gap, device, min_seg_len, tta
    )
    mask_y = detect_channel(
        model, left_y, time, conf, merge_gap, device, min_seg_len, tta
    )
    return mask_x, mask_y


def make_gt_masks(time, ann, rel):
    gx = np.zeros(len(time))
    gy = np.zeros(len(time))
    if not ann or not rel:
        return gx, gy
    for seg in ann.get("segmentsLeftX", {}).get(rel, []):
        gx[(time >= seg["start"]) & (time <= seg["end"])] = 1.0
    for seg in ann.get("segmentsLeftY", {}).get(rel, []):
        gy[(time >= seg["start"]) & (time <= seg["end"])] = 1.0
    return gx, gy


def build_gt_from_dataset(data_dir, manifest, rel, time, channel):
    """从数据集(修正后的)标签重建某文件某通道的逐点 GT 掩码。

    数据集标签是训练实际所用标注(每张图一个 .txt 框)，按 manifest 的窗口位置
    反算回原始采样点。评估必须用它，而不是旧的 origin-dataset-check 标注。
    """
    from common import IMG_W, SAMPLE_STEP

    mask = np.zeros(len(time))
    for name, m in manifest.items():
        if m["file"] != rel or m.get("channel") != channel:
            continue
        lp = os.path.join(data_dir, "labels", m["split"], name + ".txt")
        if not os.path.exists(lp):
            continue
        w0 = m["w0"]
        for line in open(lp, encoding="utf-8"):
            p = line.split()
            if len(p) < 5:
                continue
            xc, yc, bw, bh = map(float, p[1:5])
            px0 = max(0, int(round((xc - bw / 2) * IMG_W)))
            px1 = min(IMG_W, int(round((xc + bw / 2) * IMG_W)))
            o0 = w0 + px0 * SAMPLE_STEP
            o1 = min(len(time), w0 + px1 * SAMPLE_STEP)
            mask[o0:o1] = 1.0
    return mask


def main():
    p = argparse.ArgumentParser(description="YOLO26 waveform inference")
    p.add_argument("--weights", default="yolo26_best.pt")
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="")
    p.add_argument("--conf", type=float, default=0.15)
    p.add_argument(
        "--merge_gap", type=int, default=0, help="merge close segments (samples), 0=off"
    )
    p.add_argument(
        "--min_seg_len",
        type=int,
        default=0,
        help="remove segments shorter than N samples, 0=off",
    )
    p.add_argument(
        "--tta", action="store_true", help="测试时增强(原图+翻转融合), 提召回"
    )
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--annotation", default="", help="optional annotation json for label cols"
    )
    p.add_argument("--rel", default="", help="rel path within annotation")
    args = p.parse_args()

    if not os.path.exists(args.input):
        print(f"ERROR: input not found: {args.input}")
        sys.exit(1)

    parsed = parse_file(args.input)
    if parsed is None:
        print(f"ERROR: cannot parse {args.input}")
        sys.exit(1)
    time, left_x, left_y = parsed
    print(f"Loaded {args.input}: {len(time)} points")

    model = YOLO(args.weights)
    pred_x, pred_y = detect_file(
        model,
        time,
        left_x,
        left_y,
        conf=args.conf,
        merge_gap=args.merge_gap,
        device=args.device,
        min_seg_len=args.min_seg_len,
        tta=args.tta,
    )

    ann, rel = None, None
    if args.annotation and args.rel:
        ann, rel = load_annotation(args.annotation), args.rel
    else:
        ann, rel = find_annotation_for(args.input)
    if rel:
        print(f"Annotation matched: {rel}")
    label_x, label_y = make_gt_masks(time, ann, rel)

    out_path = args.output or (args.input + ".predictions.csv")
    df = pd.DataFrame(
        {
            "time": time,
            "Left_X": left_x,
            "Left_Y": left_y,
            "prediction_X": pred_x.astype(int),
            "prediction_Y": pred_y.astype(int),
            "label_X": label_x.astype(int),
            "label_Y": label_y.astype(int),
        }
    )
    df.to_csv(out_path, index=False)
    print(f"CSV -> {out_path}")

    seg_path = out_path + ".segments.txt"
    with open(seg_path, "w", encoding="utf-8") as f:
        f.write("channel,start_time,end_time\n")
        for ch, mask in (("X", pred_x), ("Y", pred_y)):
            for s, e in mask_to_segments(mask):
                f.write(f"{ch},{time[s]:.4f},{time[e]:.4f}\n")
    print(f"Segments -> {seg_path}")

    for ch, mask in (("X", pred_x), ("Y", pred_y)):
        n_seg = len(mask_to_segments(mask))
        print(f"  channel {ch}: {n_seg} segments, {mask.mean():.2%} positive samples")


if __name__ == "__main__":
    main()
