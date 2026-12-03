# Repository Guidelines

## Project Structure & Module Organization

This repository detects eye-movement anomalies from waveform data using two model pipelines.

- `Source/plan1_unet1d/` contains the 1D U-Net model, training, evaluation, ONNX export, and C++ inference demo.
- `Source/plan2_yolo26/` contains waveform rendering, YOLO training, evaluation, export, and inference. Shared parsing/rendering lives in `common.py`; native inference lives in `cpp_demo/`.
- Dataset, weights, and experiment artifacts reside alongside each pipeline, including `yolo_data_v2/`, `unet1d_data/`, and `runs/`.
- `release/` contains the packaged executable, ONNX model, runtime DLL, batch runner, and visualization scripts. Read its local `AGENTS.md` before editing that directory.
- `Source/方案对比说明.md` and each pipeline's README explain the architectures.

## Build, Test, and Development Commands

Use an isolated Python environment; follow the selected pipeline's environment documentation for training dependencies.

From `Source/plan2_yolo26/`:

```powershell
python preview.py --data-dir yolo_data_v2
python train.py --model yolo26s --data yolo_data_v2/data.yaml --epochs 200 --batch 32 --imgsz 512
.\cpp_demo\build.bat
```

These commands preview annotations, train YOLO, and build the C++17 executable using Visual Studio 2019/2022 and the bundled ONNX Runtime headers.

From `release/`:

```powershell
python batch_analyze_folder.py data --dry-run
python batch_analyze_folder.py data
```

The first lists inputs; the second runs inference and generates plots under each input directory's `results/<input filename>/`.

## Coding Style & Naming Conventions

Use four-space Python indentation, `snake_case` functions and variables, and standard-library imports before third-party imports. Match surrounding C++ conventions. Preserve Chinese user-facing messages and existing output suffixes such as `.predictions.csv`. No repository-wide formatter or linter configuration is present.

## Testing Guidelines

Validation uses scripts and smoke tests; no centralized test framework or coverage threshold is configured. Run changed inference paths on representative `.dat.txt` samples, inspect CSV columns and segment boundaries, and visually check PNG outputs. For Python/C++ parity, run `python consistency_check.py 0.20 512` from the YOLO directory after verifying its configured data paths. `test_batch.py` requires `Source/un_labeled/` data.

## Commit & Pull Request Guidelines

History uses short Chinese subjects such as `批量处理更新` and `源码交付`; follow that descriptive style. PRs should explain behavior changes, list validation commands and results, link relevant issues, and include screenshots for visualization changes. Update usage documentation when CLI behavior changes. Include regenerated datasets, weights, or binaries only when intentional deliverables.
