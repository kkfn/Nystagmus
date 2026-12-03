import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False


def validate_columns(df: pd.DataFrame) -> None:
    required = {
        "time",
        "Left_X",
        "Left_Y",
        "label_X",
        "label_Y",
        "prediction_X",
        "prediction_Y",
    }
    missing = required - set(df.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"CSV 缺少必要列: {missing_str}")


def add_shading(ax, time, values, color, legend_label, alpha=0.22):
    in_region = False
    start_time = None
    first_region = True

    for idx, value in enumerate(values):
        is_positive = int(value) == 1

        if is_positive and not in_region:
            in_region = True
            start_time = time.iloc[idx]
        elif not is_positive and in_region:
            ax.axvspan(
                start_time,
                time.iloc[idx],
                color=color,
                alpha=alpha,
                linewidth=0,
                label=legend_label if first_region else None,
            )
            first_region = False
            in_region = False
            start_time = None

    if in_region:
        ax.axvspan(
            start_time,
            time.iloc[-1],
            color=color,
            alpha=alpha,
            linewidth=0,
            label=legend_label if first_region else None,
        )


def plot_segment(
    axes,
    time,
    left_x,
    left_y,
    label_x,
    label_y,
    prediction_x,
    prediction_y,
    title_suffix,
):
    axes[0].plot(time, left_x, color="tab:blue", linewidth=0.8, label="Left_X 波形")
    add_shading(axes[0], time, label_x, color="tab:green", legend_label="人工标注")
    add_shading(axes[0], time, prediction_x, color="tab:red", legend_label="模型预测")
    axes[0].set_ylabel("Left_X")
    axes[0].set_title(f"Left_X 波形、人工标注与模型预测 - {title_suffix}")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right")

    axes[1].plot(
        time, left_y, color="tab:orange", linewidth=0.8, label="Left_Y 波形"
    )
    add_shading(axes[1], time, label_y, color="tab:green", legend_label="人工标注")
    add_shading(axes[1], time, prediction_y, color="tab:red", legend_label="模型预测")
    axes[1].set_ylabel("Left_Y")
    axes[1].set_xlabel("Time")
    axes[1].set_title("Left_Y 波形、人工标注与模型预测")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right")


def main():
    if len(sys.argv) < 2:
        print(
            "用法: python plot_label_shaded_waveform.py <predictions.csv> "
            "[每段点数] [--output-dir <目录>]"
        )
        sys.exit(1)

    csv_path = Path(sys.argv[1])
    if not csv_path.exists():
        print(f"文件不存在: {csv_path}")
        sys.exit(1)

    segment_size = 2000
    argument_index = 2
    if len(sys.argv) > argument_index and sys.argv[argument_index] != "--output-dir":
        segment_size = int(sys.argv[argument_index])
        if segment_size <= 0:
            raise ValueError("每段点数必须大于 0")
        argument_index += 1

    output_dir = csv_path.parent
    if len(sys.argv) > argument_index:
        if sys.argv[argument_index] != "--output-dir" or len(sys.argv) != argument_index + 2:
            raise ValueError("输出目录请使用 --output-dir <目录>")
        output_dir = Path(sys.argv[argument_index + 1])
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    validate_columns(df)

    total_points = len(df)
    segment_count = (total_points + segment_size - 1) // segment_size

    if segment_count == 1:
        fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
        plot_segment(
            axes,
            df["time"],
            df["Left_X"],
            df["Left_Y"],
            df["label_X"],
            df["label_Y"],
            df["prediction_X"],
            df["prediction_Y"],
            csv_path.name,
        )
        plt.tight_layout()
        output_path = output_dir / (csv_path.stem + ".label_shaded.png")
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"已保存图片: {output_path}")
        return

    for segment_index in range(segment_count):
        start = segment_index * segment_size
        end = min(start + segment_size, total_points)
        segment = df.iloc[start:end]

        fig, axes = plt.subplots(2, 1, figsize=(18, 10), sharex=True)
        title_suffix = (
            f"{csv_path.name} | 第 {segment_index + 1}/{segment_count} 段 "
            f"({start}-{end - 1})"
        )
        plot_segment(
            axes,
            segment["time"],
            segment["Left_X"],
            segment["Left_Y"],
            segment["label_X"],
            segment["label_Y"],
            segment["prediction_X"],
            segment["prediction_Y"],
            title_suffix,
        )
        plt.tight_layout()

        output_path = output_dir / (
            f"{csv_path.stem}.label_shaded.part{segment_index + 1:02d}.png"
        )
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"已保存图片: {output_path}")


if __name__ == "__main__":
    main()
