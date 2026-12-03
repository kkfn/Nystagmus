# -*- coding: utf-8 -*-
"""C++ demo 与 Python infer 结果一致性对比。

对若干文件分别用 C++(eyetrack_infer.exe) 与 Python(infer.detect_file) 推理，
逐点比较 prediction_X / prediction_Y 的一致率。

用法: python consistency_check.py [conf] [stride]
"""

import os
import subprocess
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
from ultralytics import YOLO

from common import parse_file
from infer import detect_file

DEMO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp_demo")
EXE = os.path.join(DEMO, "eyetrack_infer.exe")
WEIGHTS = "yolo26_best.pt"


def main():
    conf = sys.argv[1] if len(sys.argv) > 1 else "0.20"
    stride = sys.argv[2] if len(sys.argv) > 2 else "512"
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "un_labeled")
    files = []
    for d in sorted(os.listdir(base)):
        sd = os.path.join(base, d)
        if os.path.isdir(sd):
            for f in sorted(os.listdir(sd)):
                if f.endswith(".dat.txt"):
                    files.append(os.path.join(sd, f))
    files = files[:8]  # 取前 8 个做对比

    model = YOLO(WEIGHTS)
    print(f"{'file':<30}{'X一致率':>9}{'Y一致率':>9}{'X段(C/P)':>12}{'Y段(C/P)':>12}")
    print("-" * 76)
    tot_agree_x, tot_agree_y, tot_n = 0.0, 0.0, 0
    for inp in files:
        # C++
        subprocess.run(
            [EXE, "model.onnx", inp, conf, stride],
            cwd=DEMO,
            capture_output=True,
            text=True,
        )
        cpp = pd.read_csv(inp + ".predictions.csv")
        # Python
        t, x, y = parse_file(inp)
        px, py = detect_file(
            model,
            t,
            x,
            y,
            conf=float(conf),
            merge_gap=0,
            min_seg_len=0,
            device="cuda" if __import__("torch").cuda.is_available() else "cpu",
        )
        ax = (cpp["prediction_X"].values == px.astype(int)).mean()
        ay = (cpp["prediction_Y"].values == py.astype(int)).mean()
        cx = cpp["prediction_X"].values.sum()
        cy = cpp["prediction_Y"].values.sum()
        name = os.path.basename(os.path.dirname(inp)) + "/" + os.path.basename(inp)
        print(
            f"{name:<30}{ax:>9.2%}{ay:>9.2%}{int(cx):>6}/{int(px.sum()):<5}{int(cy):>6}/{int(py.sum()):<5}"
        )
        tot_agree_x += ax
        tot_agree_y += ay
        tot_n += 1
    print("-" * 76)
    print(f"平均一致率: X={tot_agree_x / tot_n:.2%}  Y={tot_agree_y / tot_n:.2%}")


if __name__ == "__main__":
    main()
