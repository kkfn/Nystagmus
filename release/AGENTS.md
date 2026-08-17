# Repository Guidelines

## Project Structure & Module Organization

This repository is a packaged eye-movement anomaly detection tool. Keep the runtime bundle together at the repository root:

- `eyetrack_infer.exe` runs ONNX inference using `model.onnx` and `onnxruntime.dll`.
- `*.dat.txt` files are input waveform samples.
- `*.predictions.csv` and `*.segments.txt` are generated inference outputs.
- `visualize_cpp_result.py` visualizes predictions and ground-truth labels.
- `plot_label_shaded_waveform.py` renders label-only waveform views.
- `使用说明.txt` is the end-user command reference; update it when CLI behavior changes.

There is no separate source, build, or automated-test directory in this release bundle. Avoid editing or replacing the executable, model, DLL, or supplied sample data unless the task explicitly requires it.

## Build, Test, and Development Commands

Run inference from the repository root:

```powershell
.\eyetrack_infer.exe .\model.onnx .\13_1_.dat.txt 0.25 10 256
```

The optional values are confidence threshold, merge gap, and sliding-window step. The command writes results alongside the input file.

For visualization, install Python dependencies in an external environment, then run:

```powershell
python visualize_cpp_result.py 13_1_.dat.txt.predictions.csv
python plot_label_shaded_waveform.py 13_1_.dat.txt.predictions.csv 2000
```

These scripts require `pandas` and `matplotlib`. Treat successful inference plus inspection of the generated PNG as the release smoke test.

## Coding Style & Naming Conventions

Python uses four-space indentation, standard-library imports before third-party imports, `snake_case` functions and variables, and concise docstrings or comments where behavior is non-obvious. Keep CLI messages and plot labels consistent with the existing Chinese-language interface. Preserve output naming patterns such as `<input>.predictions.csv` and `<input>.label_shaded.part01.png`.

## Testing Guidelines

No automated test framework or coverage target is included. For script changes, run the affected script against a supplied CSV, confirm expected output files are created, and check required columns (`time`, `Left_X`, `Left_Y`, labels/predictions) remain supported.

## Commit & Pull Request Guidelines

The available history uses a short, descriptive Chinese release-style subject (for example, `眼震识别新方案`). Use similarly concise imperative subjects; add a body when behavior, model assets, or output formats change. Pull requests should state the command used for validation, identify affected sample/output files, and include a screenshot for visualization changes. Do not commit regenerated large outputs or model binaries unless they are intentional release artifacts.

实验数据在E:\眼震标注20260626\release_新方案\data文件夹下。
按照使用说明分析这些实验数据后，分别用plot_label_shaded_waveform.py和visualize_cpp_result.py生成可视化图片，并将图片保存在以分析的文件名为命名的文件夹下