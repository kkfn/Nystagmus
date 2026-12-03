"""批量分析文件夹中的眼动数据，并生成模型预测和标注对比图片。"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


TOOL_DIR = Path(__file__).resolve().parent
INFERENCE_EXE = TOOL_DIR / "eyetrack_infer.exe"
MODEL_PATH = TOOL_DIR / "model.onnx"
PREDICTION_VISUALIZER = TOOL_DIR / "visualize_cpp_result.py"
LABEL_VISUALIZER = TOOL_DIR / "plot_label_shaded_waveform.py"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="批量识别眼震并生成预测图、人工标注/模型预测对比图。"
    )
    parser.add_argument("input_dir", type=Path, help="包含 .dat.txt 数据的文件夹")
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="检测置信度阈值（默认：0.25）",
    )
    parser.add_argument(
        "--window-step",
        type=int,
        default=256,
        help="滑动窗口步长（默认：256）",
    )
    parser.add_argument(
        "--segment-size",
        type=int,
        default=2000,
        help="标签/预测对比图每张包含的采样点数（默认：2000）",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="仅处理指定文件夹第一层，不处理其子文件夹",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只列出将处理的文件，不执行推理或绘图",
    )
    return parser.parse_args()


def require_runtime_files() -> None:
    required = [INFERENCE_EXE, MODEL_PATH, PREDICTION_VISUALIZER, LABEL_VISUALIZER]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少运行所需文件：\n" + "\n".join(missing))


def find_inputs(input_dir: Path, recursive: bool) -> list[Path]:
    pattern = "*.dat.txt"
    files = input_dir.rglob(pattern) if recursive else input_dir.glob(pattern)
    return sorted(path for path in files if path.is_file())


def run_command(command: list[str], description: str) -> None:
    print(f"  {description}")
    completed = subprocess.run(command, cwd=TOOL_DIR, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"命令失败，退出码：{completed.returncode}")


def process_file(data_file: Path, args: argparse.Namespace) -> None:
    generated_csv = Path(f"{data_file}.predictions.csv")
    generated_segments = Path(f"{generated_csv}.segments.txt")
    result_dir = data_file.parent / "results" / data_file.name
    prediction_csv = result_dir / generated_csv.name

    print(f"\n处理：{data_file}")
    run_command(
        [
            str(INFERENCE_EXE),
            str(MODEL_PATH),
            str(data_file),
            str(args.confidence),
            str(args.window_step),
        ],
        "1/3 运行模型推理",
    )

    for generated_file in (generated_csv, generated_segments):
        if not generated_file.is_file():
            raise FileNotFoundError(f"未生成结果文件：{generated_file}")

    result_dir.mkdir(parents=True, exist_ok=True)
    generated_csv.replace(prediction_csv)
    generated_segments.replace(result_dir / generated_segments.name)

    run_command(
        [sys.executable, str(PREDICTION_VISUALIZER), str(prediction_csv)],
        "2/3 生成模型预测总览图",
    )
    run_command(
        [
            sys.executable,
            str(LABEL_VISUALIZER),
            str(prediction_csv),
            str(args.segment_size),
            "--output-dir",
            str(result_dir),
        ],
        "3/3 生成人工标注/模型预测分段图",
    )


def main() -> int:
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "nystagmus_matplotlib")
    )
    args = parse_arguments()
    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        print(f"输入文件夹不存在：{input_dir}", file=sys.stderr)
        return 2
    if args.segment_size <= 0:
        print("--segment-size 必须大于 0", file=sys.stderr)
        return 2

    inputs = find_inputs(input_dir, recursive=not args.no_recursive)
    if not inputs:
        print(f"未在 {input_dir} 找到 .dat.txt 文件", file=sys.stderr)
        return 1

    print(f"找到 {len(inputs)} 个数据文件：")
    for data_file in inputs:
        print(f"- {data_file}")

    if args.dry_run:
        print("\n预演完成：未执行推理或生成图片。")
        return 0

    try:
        require_runtime_files()
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 2

    failures: list[tuple[Path, Exception]] = []
    for data_file in inputs:
        try:
            process_file(data_file, args)
        except (FileNotFoundError, RuntimeError, subprocess.SubprocessError) as error:
            failures.append((data_file, error))
            print(f"  失败：{error}", file=sys.stderr)

    print("\n" + "=" * 50)
    print(f"完成：成功 {len(inputs) - len(failures)} 个，失败 {len(failures)} 个。")
    if failures:
        print("失败文件：", file=sys.stderr)
        for data_file, error in failures:
            print(f"- {data_file}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
