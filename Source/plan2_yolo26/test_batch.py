# -*- coding: utf-8 -*-
"""批量测试 un_labeled 下所有 .dat.txt：C++ demo 推理 + 结果可视化。

用法: python test_batch.py [conf] [stride]
"""

import os
import re
import subprocess
import sys

DEMO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpp_demo")
EXE = os.path.join(DEMO, "eyetrack_infer.exe")
BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "un_labeled")


def main():
    conf = sys.argv[1] if len(sys.argv) > 1 else "0.20"
    stride = sys.argv[2] if len(sys.argv) > 2 else "512"
    dirs = sorted(d for d in os.listdir(BASE) if os.path.isdir(os.path.join(BASE, d)))
    rows = []
    for d in dirs:
        subj_dir = os.path.join(BASE, d)
        files = sorted(f for f in os.listdir(subj_dir) if f.endswith(".dat.txt"))
        for f in files:
            inp = os.path.join(subj_dir, f)
            r = subprocess.run(
                [EXE, "model.onnx", inp, conf, stride],
                cwd=DEMO,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            out = r.stdout or ""
            mx = re.search(r"Left_X:\s*(\d+)\s*segments,\s*([\d.]+)%", out)
            my = re.search(r"Left_Y:\s*(\d+)\s*segments,\s*([\d.]+)%", out)
            sx = f"{mx.group(1)}/{mx.group(2)}%" if mx else "ERR"
            sy = f"{my.group(1)}/{my.group(2)}%" if my else "ERR"
            rows.append((d, f, sx, sy))
            print(f"{d}/{f:>12s}  X={sx:<14s} Y={sy}")

    print("\n=== 汇总 ===")
    print(f"{'subject':<26}{'file':<12}{'X seg/pos%':<16}{'Y seg/pos%'}")
    for d, f, sx, sy in rows:
        print(f"{d:<26}{f:<12}{sx:<16}{sy}")

    # 可视化
    print("\n=== 生成可视化 ===")
    viz = os.path.join(DEMO, "visualize_cpp_result.py")
    for d, f, sx, sy in rows:
        csv = os.path.join(BASE, d, f + ".predictions.csv")
        if os.path.exists(csv):
            subprocess.run(
                [sys.executable, "-X", "utf8", viz, csv], capture_output=True, text=True
            )
    print("可视化完成，输出 *.visualize.png 在各数据文件旁。")


if __name__ == "__main__":
    main()
