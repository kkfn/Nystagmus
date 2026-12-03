# -*- coding: utf-8 -*-
"""导出 YOLO26 检测模型为 ONNX（end2end，输出已含 NMS，C++ 无需后处理）。

用法:
    python export_onnx.py --weights yolo26_best.pt
输出:
    cpp_demo/model.onnx
"""

import argparse
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import onnx
from ultralytics import YOLO

from common import IMG_H, IMG_W


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="yolo26_best.pt")
    p.add_argument(
        "--imgsz", type=int, nargs="+", default=[IMG_H, IMG_W], help="[H, W]"
    )
    p.add_argument("--opset", type=int, default=17)
    p.add_argument(
        "--simplify",
        action="store_true",
        help="onnxslim 优化（需 onnxruntime/onnxruntime-gpu，联网安装会卡住时勿开）",
    )
    p.add_argument("--out", default=os.path.join("cpp_demo", "model.onnx"))
    args = p.parse_args()

    model = YOLO(args.weights)
    exported = model.export(
        format="onnx", imgsz=args.imgsz, opset=args.opset, simplify=args.simplify
    )
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # 脱敏: 清除 ultralytics 写入的算法/训练元数据（供交付使用）
    onnx_model = onnx.load(exported)
    del onnx_model.metadata_props[:]
    onnx.save(onnx_model, args.out)
    if os.path.abspath(exported) != os.path.abspath(args.out):
        os.remove(exported)

    onnx_model = onnx.load(args.out)
    inputs = [
        (i.name, [d.dim_value for d in i.type.tensor_type.shape.dim])
        for i in onnx_model.graph.input
    ]
    outputs = [
        (o.name, [d.dim_value for d in o.type.tensor_type.shape.dim])
        for o in onnx_model.graph.output
    ]
    print("ONNX ->", os.path.abspath(args.out))
    print("  inputs :", inputs)
    print("  outputs:", outputs)
    size_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"  size   : {size_mb:.2f} MB")


if __name__ == "__main__":
    main()
