# 眼动波形异常检测（YOLO 目标检测）

将 1D 眼动波形（Left_X / Left_Y）渲染为图像，用 YOLO 目标检测识别异常段（如眼球震颤、扫视）。

**交付内容**：训练数据集 `yolo_data_v2/`（图像 + YOLO 标签 + `data.yaml` + `manifest.json`）、
训练/评估/导出代码、已训练权重 `yolo26_best.pt`、以及可直接运行的 C++ 推理 demo（`cpp_demo/`）。

---

## 1. 核心设计

### 1.1 波形 → 图像
- **单通道**：每张图只含一个通道波形（Left_X 或 Left_Y），X/Y 不做区分，统一单类。
- 图像尺寸 **512×128**（宽 512 像素、高 128 像素），白底蓝线。
- **窗口取 1024 个原始采样点，按下采样 2 倍到 512 像素**：单图时间跨度翻倍，
  长周期波形在一个窗口内可见更多周期，提升信息密度。
- 归一化：在**下采样后的 512 点**上取 min/max 线性拉伸到 [0,1]，垂直居中、上下各 10px padding。
- 滑窗：窗口 1024 点、步长 512 点（**50% 重叠**）；窗口内 NaN 占比 >50% 则跳过。

### 1.2 标签 → 检测框
- 每个标注段映射为一个**高=整幅图**的水平条状检测框（宽=该段时间在窗口内的采样区间）。
- 标准 YOLO 格式：`class x_center y_center w h`（归一化），单类。

### 1.3 数据增广
| 增广 | 说明 |
|---|---|
| 左右反转 `fliplr` | 时间轴镜像，不影响判定 |
| 上下反转 `flipud` | 单通道下安全（幅度符号无关） |
| 仅水平缩放 `hscale` | 时间轴随机缩放（±25%），模拟不同眼震周期 |

---

## 2. 目录结构

```
plan2_yolo26/
├── README.md                # 本文档
├── 环境与训练说明.md         # 环境安装 + 训练指令
│
├── common.py                # 公共: 解析波形 / 渲染图像 / 标签(训练·推理·C++ 共用)
├── prepare_data.py          # 原始数据 → 512x128 图像 + YOLO 标签
├── convert_labelme_to_yolo.py  # LabelMe(.json) → YOLO(.txt)
├── preview.py               # 数据集抽样预览(叠加红框)
│
├── train.py                 # 训练(含水平缩放增广)
├── hscale_aug.py            # 仅水平方向缩放增广
├── evaluate.py              # 检测 mAP + 时间域/段级指标
├── threshold_sweep.py       # 阈值扫描(找最优工作点)
│
├── infer.py                 # 单文件推理(.dat.txt → CSV + 时间段)
├── export_onnx.py           # 导出 end2end ONNX(输入 128x512)
├── test_batch.py            # 批量测试(调 C++ demo + 可视化)
│
├── yolo_data_v2/            # 训练数据集
│   ├── images/{train,val}/*.png
│   ├── labels/{train,val}/*.txt
│   ├── data.yaml
│   ├── classes.txt
│   ├── manifest.json        # 图像 → 文件/窗口/时间/通道 映射
│   └── preview/
│
├── yolo26s.pt               # 预训练权重(训练起点)
├── yolo26_best.pt           # 训练得到的最佳权重
├── runs/detect/runs/        # 训练日志/曲线/权重
│
└── cpp_demo/                # C++ 独立推理 demo（无需 Python）
    ├── model.onnx           # 由 export_onnx.py 生成 (输入 [1,3,128,512], 输出 [1,300,6])
    ├── onnxruntime.dll
    ├── eyetrack_infer.exe   # 已编译好的命令行程序
    ├── yolo26_infer.h       # 推理库头文件(只依赖 <vector>)
    ├── yolo26_infer.cpp     # 推理库实现(编译需 ONNX Runtime 头)
    ├── main.cpp             # 命令行入口(演示库用法)
    ├── render_check.cpp     # 渲染一致性校验工具(可选)
    ├── build.bat            # 编译脚本(VS2019/2022)
    ├── visualize_cpp_result.py
    ├── 使用说明.txt
    └── include/             # ONNX Runtime 头文件(编译 yolo26_infer.cpp 用)
```

---

## 3. 处理原始标注文件 → 转成 YOLO 格式

### 3.1 原始数据格式
每个受试者目录下有若干文件对：

- **波形数据 `*.dat.txt`**：制表符分隔，含表头行 `time	Left_X	Left_Y ...`，
  其后每行一个采样点（`time` + 各通道数值）。
- **标注文件 `.vngmark-selections.json`**：JSON，含
  - `markedFiles`：被标注的文件列表；
  - `segmentsLeftX` / `segmentsLeftY`：`{ 相对路径: [ {start, end}, ... ] }`，异常段的起止时间。

### 3.2 方式 A：从原始数据直接生成（首次）
```bat
python prepare_data.py --out yolo_data_v2 --neg-ratio 1.0
```
流程：遍历标注源 → 解析 `.dat.txt` → 切 1024 点窗口 → 下采样 2× → 渲染 512×128 图像
→ 按 `segmentsLeftX/Y` 生成检测框 → 长段过滤 → 按**文件**划分 train/val(80/20，同一文件的样本不同时进入训练与验证)
→ 输出 `yolo_data_v2/`。

- `--neg-ratio 1.0`：负样本裁剪到与正样本 1:1（0=不裁剪）
- `--max-seg-samples 128`：剔除时长超过该采样点数的标注

### 3.3 方式 B：人工修正标注后转回（推荐迭代方式）
在标注工具（LabelMe）中修正后，把 LabelMe 的 `.json` 转回 YOLO：
```bat
python convert_labelme_to_yolo.py --labelme ../dataset_labelme --manifest yolo_data_v2/manifest.json --out yolo_data_v2
```
- `--labelme`：LabelMe 标注目录（每张图旁一个同名 `.json`，矩形框 `shape_type=rectangle`）
- `--manifest`：沿用原数据集的 train/val 文件级划分（同一文件不会同时进入训练与验证）
- `--out`：输出目录（覆盖/更新 `yolo_data_v2`）

### 3.4 交付数据集结构（`yolo_data_v2/`）
```
yolo_data_v2/
├── images/train/*.png     # 训练图像(512x128)
├── images/val/*.png       # 验证图像
├── labels/train/*.txt     # YOLO 标签: "class xc yc w h"(归一化)
├── labels/val/*.txt
├── data.yaml              # ultralytics 数据集配置(path/train/val/nc/names)
├── classes.txt            # 类别名(单类)
└── manifest.json          # 每张图 → {file, w0, w1, channel, time0, time1, split, boxes}
```
> `manifest.json` 把每张图映射回原始文件与时间，推理回映射/评估时依赖它。

### 3.5 抽查
```bat
python preview.py --data-dir yolo_data_v2
```
生成 `yolo_data_v2/preview/`（红框=标注段）。

---

## 4. 训练

### 4.1 命令
```bat
python train.py --model yolo26s --data yolo_data_v2/data.yaml ^
    --epochs 200 --batch 32 --imgsz 512 ^
    --fliplr 0.5 --flipud 0.5 --hscale 0.25 --hscale_p 0.5 ^
    --workers 8 --name yolo26s_v6
```

### 4.2 参数
| 参数 | 说明 |
|---|---|
| `--model` | `yolo26s` / `yolo26n` / `yolo26m`（默认 yolo26s） |
| `--data` | 数据集 `data.yaml` 路径 |
| `--epochs` | 训练轮数（默认 200，patience=100 自动早停） |
| `--batch` | 批大小（16GB 显存用 32） |
| `--imgsz` | 整数 + `rect=True` 矩形训练，实际输入 128×512 |
| `--fliplr` / `--flipud` | 左右 / 上下反转概率 |
| `--hscale` / `--hscale_p` | 仅水平方向缩放幅度 / 概率（0=禁用） |
| `--weights` | 从已有权重继续训练（留空则用 `--model` 预训练权重） |
| `--name` | 训练名，产物在 `runs/detect/runs/<name>/` |

> ultralytics 训练 `imgsz` 必须是整数；用 `imgsz=512 + rect=True` 得到 128×512 的实际输入，
> 与推理/导出一致。训练日志出现 `Horizontal-scale aug installed` 表示水平缩放增广生效。

### 4.3 产物
- 最佳权重：`yolo26_best.pt`（训练结束自动拷贝）
- 日志/曲线/权重：`runs/detect/runs/<name>/`，每轮指标在 `results.csv`

### 4.4 断点续训
```bat
python train.py --weights runs/detect/runs/<name>/weights/best.pt --data yolo_data_v2/data.yaml --hscale 0.25 --name <name>_cont
```

### 4.5 训练实测（RTX 4080）
- 200 epochs 约 1.15 小时。
- 验证集（956 图 / 2033 实例）各指标最优值（取自 `runs/detect/runs/yolo26s_v6/results.csv`）：

| 指标 | 最优值 | 出现轮次 |
|---|---|---|
| mAP50 | 0.9021 | ep145 |
| mAP50-95 | 0.7495 | ep120 |
| Precision | 0.8599 | ep185 |
| Recall | 0.8264 | ep84 |
| F1 | 0.8243 | ep121 |

---

## 5. 评估

```bat
:: 检测 mAP + 时间域/段级指标(逐点 P/R/F1/IoU、段级 P/R/F1)
python evaluate.py --weights yolo26_best.pt --device 0 --conf 0.30 --merge_gap 0

:: 阈值扫描:找漏检/误检的最优权衡点
python threshold_sweep.py --weights yolo26_best.pt --data-dir yolo_data_v2 --conf 0.15 0.20 0.25 0.30 0.35 --merge_gap 0 --device cuda
```

**指标说明**
- **mAP**：检测框排序指标（IoU≥0.5），适合看模型"有没有找到框"；训练/验证指标见 `results.csv`。
- **时间域 P/R/F1/IoU**：逐采样点判定，反映部署效果；**段级**指标按 IoU≥0.5 匹配时间段。
- 评估的 GT 由 `yolo_data_v2` 的标注重建（`infer.build_gt_from_dataset`），与训练一致。

**参考工作点（框级，conf=0.30）**：P = 0.810 / R = 0.835 / F1 = 0.822。
框级 P/R 随阈值可调：提高 conf 可提高 P、降低 R（如 conf=0.60 → P≈0.91 / R≈0.71）。

---

## 6. 导出 ONNX

```bat
python export_onnx.py --weights yolo26_best.pt
```
- 生成 `cpp_demo/model.onnx`，输入 **`images` [1,3,128,512]**（RGB, float32, 0~1, NCHW），
  输出 **`output0` [1,300,6]**（`x1,y1,x2,y2,conf,cls`，**end2end 已含 NMS**）。
- 导出时自动清除元数据；CUDA 可用时不要加 `--simplify`（会触发联网装 onnxruntime-gpu 卡住）。

---

## 7. 使用 C++ Demo

### 7.1 编译（Windows + VS2019/2022）
```bat
cd cpp_demo
build.bat
```

### 7.2 运行
```bat
eyetrack_infer.exe model.onnx <数据文件.dat.txt> [检测阈值=0.15] [滑窗步长=512]
```
- 依赖同目录三文件：`eyetrack_infer.exe`、`model.onnx`、`onnxruntime.dll`
- 输出（生成在输入文件旁）：
  - `<文件名>.predictions.csv`：逐点 `time,Left_X,Left_Y,prediction_X,label_X,prediction_Y,label_Y`
  - `<文件名>.predictions.csv.segments.txt`：`channel,start_time,end_time`
- 仅对**重叠滑窗区域**做合并，不做任何邻近目标合并。

### 7.3 结果可视化（可选，需 Python）
```bat
python visualize_cpp_result.py <文件名>.predictions.csv
```

### 7.4 批量测试（可选）
```bat
cd ..
python test_batch.py 0.20 512     :: 对 ../un_labeled 下所有文件推理 + 可视化
```

---

## 8. 使用 C++ 推理库

> 实现见 `cpp_demo/yolo26_infer.h` / `yolo26_infer.cpp`。调用时**必须**保证预处理与训练一致，否则精度骤降。

### 8.1 编译与运行
- 用 `build.bat` 编译（`yolo26_infer.cpp + main.cpp`）。
- 编译 `yolo26_infer.cpp` 需要 `include/` 里的 `onnxruntime_cxx_api.h` / `onnxruntime_ep_c_api.h`。
- 运行目录需放置 `onnxruntime.dll` 与 `model.onnx`。
- `yolo26_infer.h` 只依赖 `<vector>`，不含第三方头（ONNX Runtime 由 PImpl 隐藏）。

### 8.2 模型 I/O
| | 名称 | 形状 | 说明 |
|---|---|---|---|
| 输入 | `images` | [1,3,128,512] | float32，**RGB**，值域 0~1，NCHW |
| 输出 | `output0` | [1,300,6] | 每行 `x1,y1,x2,y2,conf,cls`（像素坐标，已含 NMS） |

### 8.3 调用方式
```cpp
#include "yolo26_infer.h"

Yolo26Infer infer;
infer.loadModel("model.onnx");

std::vector<float> win(1024);                    // 一段 1024 点单通道波形(可含 NaN)
auto dets = infer.detectWindow(win, 0.15f);      // 阈值
for (const auto& d : dets)                        // 每段 (start-end, 类别 wave)
    printf("%s [%d,%d] conf=%.3f\n", Yolo26Infer::CLASS_NAME, d.start, d.end, d.conf);
```

`detectWindow` 内部自动完成：下采样 2× → 归一化 → 渲染 512×128 → ONNX 推理 → 框映射回采样点。
- 输入：`std::vector<float>`，长度 1024（单通道，可含 NaN）
- 输出：`std::vector<Detection>`，`Detection{ int start; int end; int class_id; float conf; }`
  - `start/end`：相对这 1024 点的采样索引 `[0,1023]`（含端点）
  - 类别固定 **`"wave"`**（`class_id=0`，常量 `Yolo26Infer::CLASS_NAME`）

### 8.4 接口一览（`yolo26_infer.h`）
| 接口 | 作用 |
|---|---|
| `loadModel(path)` | 加载 end2end ONNX |
| `detectWindow(win, thr)` | 核心：1024 点波形 → 检测段列表 |
| `run(data.txt, Config)` | 便捷：处理整个 `.dat.txt`（逐通道滑窗 + 重叠区合并），结果存内部掩码 |
| `maskX()` / `maskY()` | 逐点 0/1 预测 |
| `saveCsv(path)` | 输出逐点 CSV 与时间段文件 |
| `Config{ threshold, stride }` | 阈值 / 滑窗步长 |

---

## 9. 环境依赖

见 `环境与训练说明.md`。核心：Python 3.13 + **CUDA 版 PyTorch** + `ultralytics==8.4.30`。
C++ demo 仅需 `eyetrack_infer.exe`、`model.onnx`、`onnxruntime.dll` 三文件同目录。
