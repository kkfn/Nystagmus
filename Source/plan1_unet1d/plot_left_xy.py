import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

left_dir = "left_eye_plot"
right_dir = "right_eye_plot"
os.makedirs(left_dir, exist_ok=True)
os.makedirs(right_dir, exist_ok=True)

txt_files = glob.glob(os.path.join("../data", "**/*.txt"), recursive=True)


def min_max_normalize(data):
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val - min_val == 0:
        return np.zeros_like(data)
    return (data - min_val) / (max_val - min_val)


def robust_normalize(data):
    median = np.median(data)
    q75, q25 = np.percentile(data, [75, 25])
    iqr = q75 - q25
    if iqr == 0:
        return np.zeros_like(data)
    normalized = (data - median) / iqr
    normalized = (np.tanh(normalized) + 1) / 2
    return normalized


def zscore_normalize(data):
    mean = np.mean(data)
    std = np.std(data)
    if std == 0:
        return np.zeros_like(data)
    return (data - mean) / std


count_left = 0
count_right = 0

BLOCK_SIZE = 512

for txt_file in txt_files:
    try:
        with open(txt_file, "r", encoding="utf-8") as f:
            lines = f.readlines()

        header_idx = None
        for i, line in enumerate(lines):
            if line.startswith("time\t"):
                header_idx = i
                break

        if header_idx is None:
            continue

        df = pd.read_csv(txt_file, sep="\t", skiprows=header_idx, on_bad_lines="skip")

        file_name = (
            txt_file.replace("\\", "_").replace("data_", "").replace(".txt", ".png")
        )

        if "Left_X" in df.columns and "Left_Y" in df.columns:
            left_x = pd.to_numeric(df["Left_X"], errors="coerce")
            left_y = pd.to_numeric(df["Left_Y"], errors="coerce")

            valid_mask = ~(left_x.isna() | left_y.isna())
            left_x = left_x[valid_mask].values
            left_y = left_y[valid_mask].values

            data_len = len(left_x)
            num_blocks = (data_len + BLOCK_SIZE - 1) // BLOCK_SIZE

            for block_idx in range(num_blocks):
                start_idx = block_idx * BLOCK_SIZE
                end_idx = min(start_idx + BLOCK_SIZE, data_len)

                left_x_block = left_x[start_idx:end_idx]
                left_y_block = left_y[start_idx:end_idx]

                left_x_block_norm = robust_normalize(left_x_block)
                left_y_block_norm = robust_normalize(left_y_block)

                ids = range(len(left_x_block))

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
                fig.dpi = 64

                ax1.plot(
                    ids,
                    left_x_block_norm,
                    label="Vx (Robust)",
                    color="blue",
                    alpha=0.8,
                    linewidth=0.8,
                )
                ax1.set_xlabel("Index")
                ax1.set_ylabel("Vx")
                ax1.set_title(
                    f"左眼 X方向 Block{block_idx + 1} - {os.path.basename(txt_file)}"
                )
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                ax2.plot(
                    ids,
                    left_y_block_norm,
                    label="Vy (Robust)",
                    color="orange",
                    alpha=0.8,
                    linewidth=0.8,
                )
                ax2.set_xlabel("Index")
                ax2.set_ylabel("Vy")
                ax2.set_title(
                    f"左眼 Y方向 Block{block_idx + 1} - {os.path.basename(txt_file)}"
                )
                ax2.legend()
                ax2.grid(True, alpha=0.3)

                plt.tight_layout()

                if num_blocks == 1:
                    save_name = file_name
                else:
                    save_name = file_name.replace(".png", f"_block{block_idx + 1}.png")
                output_path = os.path.join(left_dir, save_name)
                plt.savefig(output_path, dpi=64)
                plt.close()

                count_left += 1
                print(f"Saved: {output_path}")

        if "Right_X" in df.columns and "Right_Y" in df.columns:
            right_x = pd.to_numeric(df["Right_X"], errors="coerce")
            right_y = pd.to_numeric(df["Right_Y"], errors="coerce")

            valid_mask = ~(right_x.isna() | right_y.isna())
            right_x = right_x[valid_mask].values
            right_y = right_y[valid_mask].values

            data_len = len(right_x)
            num_blocks = (data_len + BLOCK_SIZE - 1) // BLOCK_SIZE

            for block_idx in range(num_blocks):
                start_idx = block_idx * BLOCK_SIZE
                end_idx = min(start_idx + BLOCK_SIZE, data_len)

                right_x_block = right_x[start_idx:end_idx]
                right_y_block = right_y[start_idx:end_idx]

                right_x_block_norm = robust_normalize(right_x_block)
                right_y_block_norm = robust_normalize(right_y_block)

                ids = range(len(right_x_block))

                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
                fig.dpi = 64

                ax1.plot(
                    ids,
                    right_x_block_norm,
                    label="Vx (Robust)",
                    color="blue",
                    alpha=0.8,
                    linewidth=0.8,
                )
                ax1.set_xlabel("Index")
                ax1.set_ylabel("Vx")
                ax1.set_title(
                    f"右眼 X方向 Block{block_idx + 1} - {os.path.basename(txt_file)}"
                )
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                ax2.plot(
                    ids,
                    right_y_block_norm,
                    label="Vy (Robust)",
                    color="orange",
                    alpha=0.8,
                    linewidth=0.8,
                )
                ax2.set_xlabel("Index")
                ax2.set_ylabel("Vy")
                ax2.set_title(
                    f"右眼 Y方向 Block{block_idx + 1} - {os.path.basename(txt_file)}"
                )
                ax2.legend()
                ax2.grid(True, alpha=0.3)

                plt.tight_layout()

                if num_blocks == 1:
                    save_name = file_name
                else:
                    save_name = file_name.replace(".png", f"_block{block_idx + 1}.png")
                output_path = os.path.join(right_dir, save_name)
                plt.savefig(output_path, dpi=64)
                plt.close()

                count_right += 1
                print(f"Saved: {output_path}")

    except Exception as e:
        print(f"Error processing {txt_file}: {e}")

print(f"\nTotal Left Eye saved: {count_left} files")
print(f"Total Right Eye saved: {count_right} files")
