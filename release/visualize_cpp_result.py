# -*- coding: utf-8 -*-
"""结果可视化：读取 eyetrack_infer.exe / infer.py 输出的 predictions.csv，
在原始波形上直接标注异常段（亮红色投影区域 + 红色波形），GT 标注用绿色。

用法:
    python visualize_cpp_result.py <predictions.csv>
"""

import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

RED = "#e60000"
GREEN = "#00a600"


def highlight_runs(ax, t, pred, color, alpha, label):
    """把 pred==1 的连续段用纵向色带投影到图上。"""
    n = len(pred)
    i = 0
    first = True
    while i < n:
        if pred[i]:
            j = i
            while j < n and pred[j]:
                j += 1
            x0, x1 = t[i], t[j - 1] if j - 1 < n else t[-1]
            if x1 > x0:
                ax.axvspan(
                    x0, x1, color=color, alpha=alpha, label=label if first else None
                )
                first = False
            i = j
        else:
            i += 1


def main():
    if len(sys.argv) < 2:
        print("Usage: python visualize_cpp_result.py <predictions.csv>")
        sys.exit(1)
    path = sys.argv[1]
    df = pd.read_csv(path)
    n = len(df)
    print(f"Loaded {n} rows from {path}")
    t = df["time"].values

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    channels = [
        ("Left_X", "prediction_X", "label_X", "blue", "Left_X (横方向)"),
        ("Left_Y", "prediction_Y", "label_Y", "orange", "Left_Y (纵方向)"),
    ]

    for ax, (col, pred_col, label_col, wcolor, title) in zip(axes, channels):
        y = df[col].values
        pred = df[pred_col].values.astype(bool)

        # GT 标注段: 绿色投影
        if label_col in df.columns:
            gt = df[label_col].values.astype(bool)
            if gt.any():
                highlight_runs(ax, t, gt, GREEN, 0.15, "标注(GT)")

        # 预测异常段: 亮红色投影
        if pred.any():
            highlight_runs(ax, t, pred, RED, 0.22, "检测异常段")
            yn = y.copy()
            yn[~pred] = np.nan
            ax.plot(t, yn, color=RED, linewidth=0.8, zorder=5)

        ax.plot(t, y, color=wcolor, linewidth=0.6, zorder=4, label=f"{col} 波形")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.8)

    seg_x = int(df["prediction_X"].diff().eq(1).sum() + int(df["prediction_X"].iloc[0]))
    seg_y = int(df["prediction_Y"].diff().eq(1).sum() + int(df["prediction_Y"].iloc[0]))
    fig.suptitle(
        f"{os.path.basename(path)}   |  X 异常段: {seg_x} 段 |  Y 异常段: {seg_y} 段",
        fontsize=12,
    )
    axes[-1].set_xlabel("time")

    plt.tight_layout()
    out = os.path.splitext(path)[0] + ".visualize.png"
    plt.savefig(out, dpi=150)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
