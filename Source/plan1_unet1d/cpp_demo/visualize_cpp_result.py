# visualize_cpp_result.py - Visualize predictions from C++ inference output
# Usage: python visualize_cpp_result.py <predictions.csv>

import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

if len(sys.argv) < 2:
    print("Usage: python visualize_cpp_result.py <predictions.csv>")
    sys.exit(1)

csv_path = sys.argv[1]
df = pd.read_csv(csv_path)

time = df["time"].values
left_x = df["Left_X"].values
left_y = df["Left_Y"].values

# Detect CSV format: old (prediction,label) or new (prediction_X,label_X,prediction_Y,label_Y)
has_dual = "prediction_X" in df.columns and "prediction_Y" in df.columns

if has_dual:
    pred_x = df["prediction_X"].values
    label_x = df["label_X"].values
    pred_y = df["prediction_Y"].values
    label_y = df["label_Y"].values
    print(f"Total points: {len(df)}")
    print(f"Left_X pos: {label_x.sum()} ({100 * label_x.sum() / len(df):.2f}%)")
    print(f"Left_Y pos: {label_y.sum()} ({100 * label_y.sum() / len(df):.2f}%)")

    fig, axes = plt.subplots(6, 1, figsize=(16, 16), sharex=True)

    # Left_Xԭʼ���� + labelǳɫ����
    axes[0].plot(time, left_x, color="blue", linewidth=0.5, alpha=0.8, label="Left_X")
    # ��ǳɫ��͸������label
    label_x_indices = np.where(label_x > 0.5)[0]
    if len(label_x_indices) > 0:
        axes[0].scatter(time[label_x_indices], left_x[label_x_indices], 
                       color="red", s=2, alpha=0.3, label="Label X (pos)")
    axes[0].set_ylabel("Left_X")
    axes[0].set_title(f"U-Net 1D Predictions - {csv_path}")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Left_Yԭʼ���� + labelǳɫ����
    axes[1].plot(time, left_y, color="orange", linewidth=0.5, alpha=0.8, label="Left_Y")
    label_y_indices = np.where(label_y > 0.5)[0]
    if len(label_y_indices) > 0:
        axes[1].scatter(time[label_y_indices], left_y[label_y_indices],
                       color="red", s=2, alpha=0.3, label="Label Y (pos)")
    axes[1].set_ylabel("Left_Y")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # prediction_X
    axes[2].plot(time, pred_x, color="blue", linewidth=0.6, alpha=0.8)
    axes[2].axhline(y=0.5, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
    axes[2].set_ylabel("Left_X Prob")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].grid(True, alpha=0.3)

    # prediction_Y
    axes[3].plot(time, pred_y, color="orange", linewidth=0.6, alpha=0.8)
    axes[3].axhline(y=0.5, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
    axes[3].set_ylabel("Left_Y Prob")
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].grid(True, alpha=0.3)

    # label_X (������ʾ������鿴)
    axes[4].plot(time, label_x, color="blue", linewidth=0.6, alpha=0.8)
    axes[4].set_ylabel("Left_X Label")
    axes[4].set_ylim(-0.05, 1.05)
    axes[4].grid(True, alpha=0.3)

    # label_Y (������ʾ������鿴)
    axes[5].plot(time, label_y, color="orange", linewidth=0.6, alpha=0.8)
    axes[5].set_ylabel("Left_Y Label")
    axes[5].set_xlabel("Time (s)")
    axes[5].set_ylim(-0.05, 1.05)
    axes[5].grid(True, alpha=0.3)

else:
    pred = df["prediction"].values
    label = df["label"].values
    print(f"Total points: {len(df)}")
    print(f"Predicted positive: {label.sum()} ({100 * label.sum() / len(df):.2f}%)")

    fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)

    # Left_Xԭʼ���� + labelǳɫ����
    axes[0].plot(time, left_x, color="blue", linewidth=0.5, alpha=0.8, label="Left_X")
    label_indices = np.where(label > 0.5)[0]
    if len(label_indices) > 0:
        axes[0].scatter(time[label_indices], left_x[label_indices],
                       color="red", s=2, alpha=0.3, label="Label (pos)")
    axes[0].set_ylabel("Left_X")
    axes[0].set_title(f"U-Net 1D Predictions - {csv_path}")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Left_Yԭʼ���� + labelǳɫ����
    axes[1].plot(time, left_y, color="orange", linewidth=0.5, alpha=0.8, label="Left_Y")
    label_indices = np.where(label > 0.5)[0]
    if len(label_indices) > 0:
        axes[1].scatter(time[label_indices], left_y[label_indices],
                       color="red", s=2, alpha=0.3, label="Label (pos)")
    axes[1].set_ylabel("Left_Y")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].grid(True, alpha=0.3)

    # prediction
    axes[2].plot(time, pred, color="green", linewidth=0.6, alpha=0.8)
    axes[2].axhline(y=0.5, color="red", linestyle="--", linewidth=0.8, alpha=0.5)
    axes[2].set_ylabel("Prob")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].grid(True, alpha=0.3)

    # label
    axes[3].plot(time, label, color="purple", linewidth=0.6, alpha=0.8)
    axes[3].set_ylabel("Label")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].grid(True, alpha=0.3)

plt.tight_layout()
out_name = csv_path.replace(".csv", ".png")
plt.savefig(out_name, dpi=150)
plt.close()
print(f"Plot saved to: {out_name}")