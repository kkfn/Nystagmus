# -*- coding: utf-8 -*-
"""YOLO26 目标检测训练。

训练前需先运行 prepare_data.py 生成 yolo_data_v2/。
说明: ultralytics 训练 imgsz 必须是整数。图像统一为 512x128，故用 imgsz=512 + rect=True
      矩形训练，批内实际输入为 128x512，与推理/导出保持一致。
      左右反转(fliplr)开启: 时间轴镜像不影响眼震判定, 起增广作用。
用法:
    python train.py --model yolo26s --epochs 200 --data yolo_data_v2/data.yaml --imgsz 512
"""

import argparse
import glob
import os
import shutil

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("MPLBACKEND", "Agg")

import torch
from ultralytics import YOLO

DATA_YAML = os.path.join("yolo_data_v2", "data.yaml")
PROJECT = "runs"


def parse_args():
    p = argparse.ArgumentParser(description="YOLO26 waveform detection training")
    p.add_argument("--model", default="yolo26s", help="yolo26s / yolo26n / yolo26m ...")
    p.add_argument(
        "--weights",
        default="",
        help="从已有训练权重继续训练(如 runs/detect/runs/xxx/weights/best.pt)，留空则用 --model 预训练权重",
    )
    p.add_argument("--data", default=DATA_YAML)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument(
        "--imgsz", type=int, default=512, help="integer (max side); rect=True"
    )
    p.add_argument(
        "--rect", action="store_true", default=True, help="rectangular training"
    )
    p.add_argument("--device", default="", help="cuda / cpu / empty=auto")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--name", default="yolo26_wave")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--mosaic", type=float, default=1.0)
    p.add_argument("--fliplr", type=float, default=0.5, help="左右反转(时间轴镜像)概率")
    p.add_argument(
        "--flipud", type=float, default=0.0, help="上下反转概率(单通道下安全)"
    )
    p.add_argument(
        "--hscale", type=float, default=0.25, help="仅水平方向缩放幅度(0=禁用)"
    )
    p.add_argument("--hscale_p", type=float, default=0.5, help="仅水平方向缩放增广概率")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        print(
            "WARNING: no GPU detected, CPU training will be slow. "
            "建议在带 GPU 的机器上训练（yolo26s ~22.8 GFLOPs）。"
        )

    if args.hscale > 0:
        import hscale_aug

        hscale_aug.install(scale=args.hscale, p=args.hscale_p)
        print(
            f"Horizontal-scale aug installed: scale=±{args.hscale}, p={args.hscale_p}"
        )

    if args.weights and os.path.exists(args.weights):
        model = YOLO(args.weights)
        print("Continue training from:", args.weights)
    else:
        model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        rect=args.rect,
        device=device,
        workers=args.workers,
        seed=args.seed,
        project=PROJECT,
        name=args.name,
        exist_ok=True,
        resume=args.resume,
        mosaic=args.mosaic,
        fliplr=args.fliplr,
        flipud=args.flipud,
        val=True,
    )

    best_pt = glob.glob(
        os.path.join(PROJECT, "**", args.name, "weights", "best.pt"), recursive=True
    )
    best_pt = best_pt[0] if best_pt else None
    if best_pt and os.path.exists(best_pt):
        shutil.copy(best_pt, "yolo26_best.pt")
        print(f"\nBest weights -> {os.path.abspath('yolo26_best.pt')}")
        print(
            f"Run dir      -> {os.path.abspath(os.path.dirname(os.path.dirname(os.path.dirname(best_pt))))}"
        )
    else:
        print(f"\nTraining done, but best.pt not found under {PROJECT}/")


if __name__ == "__main__":
    main()
