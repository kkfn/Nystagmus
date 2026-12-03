# U-Net 1D 眼动波形分析系统 - 交付文档

## 1. 项目概述

本项目基于 1D U-Net 深度学习模型，对眼动仪采集的 Left_X / Left_Y 波形进行时间序列语义分割，自动识别标注段（如眼球震颤、扫视等异常眼动）。

### 1.1 核心功能
- 解析 `.dat.txt` 原始数据 + `.vngmark-selections.json` 标注
- 训练 1D U-Net 语义分割模型
- 导出 ONNX 模型用于 C++ 独立推理
- C++ 推理 demo（零 Python 依赖），含后处理

### 1.2 系统要求
| 组件 | 版本 |
|------|------|
| Python | >= 3.10 |
| PyTorch | >= 2.0 (CPU 可运行) |
| ONNX Runtime | 1.24.4 |
| MSVC | VS 2019/2022 (仅编译 C++ 时需要) |
| OS | Windows x64 |

---

## 2. 目录结构

```
oned_analysis/
├── datav2/                  # 数据源 1（4人，23文件）(.vngmark-selections.json)
├── data3/                   # 数据源 2+3（11人，54文件）
│   ├── convert-05/
│   └── convert-06/
├── data/                    # 数据源 4（18人）
│
└── plan1_unet1d/            # ===== 本方案目录 =====
    ├── prepare_data.py      # 数据预处理
    ├── train.py             # 模型训练
    ├── unet1d.py            # U-Net 1D 模型定义
    ├── export_onnx.py       # 导出 ONNX 模型
    ├── visualize.py         # 训练结果可视化
    ├── visualize_data.py    # 数据预览可视化
    ├── eval_merge.py        # 评估后处理合并效果
    ├── plot_left_xy.py      # 原始数据波形批量绘图
    │
    ├── unet1d_data/         # 预处理后的训练数据
    │   ├── train.npz        # 训练集
    │   └── val.npz          # 验证集
    ├── unet1d_output/       # 模型输出
    │   ├── best_model.pth   # 最佳模型权重
    │   ├── losses.npz       # 训练 loss 历史
    │   ├── loss_curve.png   # Loss 曲线
    │   └── predictions.png  # 预测对比图
    ├── cpp_demo/            # C++ 独立推理 demo
    │   ├── onet1d_infer.cpp
    │   ├── onet1d_infer.exe
    │   ├── build.bat
    │   ├── model.onnx
    │   ├── onnxruntime.dll
    │   ├── include/
    │   └── visualize_cpp_result.py
    │
    ├── left_eye_plot/       # 批量生成的波形图
    └── right_eye_plot/
```

---

## 3. 数据格式

### 3.1 原始数据（.dat.txt）

制表符分隔，前 8 行为文件头（元信息），第 9 行为列名，第 10 行起为数据：

```
文件主版本=1
次版本=2
...
数据个数=23944

time    Left_X    Left_Y    Right_X    Right_Y    ...    （共43列）
15.0864 -2.31476  -21.2144  -2.31476   -21.2144   ...
```

### 3.2 标注文件（.vngmark-selections.json）

```json
{
    "markedFiles": ["subject/10_1_.dat.txt", ...],
    "segmentsLeftX": {
        "subject/10_1_.dat.txt": [
            { "start": 38618.17, "end": 39614.40 },
            ...
        ]
    },
    "segmentsLeftY": {
        "subject/10_1_.dat.txt": [ ... ]
    }
}
```

- `markedFiles`：被标注的文件列表
- `segmentsLeftX`：Left_X 波形的标注段（start/end 时间戳）
- `segmentsLeftY`：Left_Y 波形的标注段（可选，仅部分文件有）

### 3.3 预处理后数据（.npz）

```python
train_x: (N, 512, 1)   # N 个窗口，每窗口 512 点，1 通道
train_y: (N, 512)      # 每点二值标签 (0/1)
```

---

## 4. 使用方法

### 4.1 数据准备

```bash
python prepare_data.py
```

读取 `datav2`、`data3/convert-05`、`data3/convert-06` 三个数据源，合并生成 `unet1d_data/train.npz` 和 `val.npz`。

每个 `.dat.txt` 文件生成两倍样本：Left_X 用 `segmentsLeftX` 标注，Left_Y 用 `segmentsLeftY` 标注。

### 4.2 模型训练

```bash
python train.py
```

**模型结构**：1D U-Net
- 输入：`(batch, 1, 512)` 单通道波形
- 输出：`(batch, 1, 512)` 每点二分类 logits
- 4 层编码器 (base_filters=32) + 瓶颈层 + 4 层解码器 + 跳跃连接

**损失函数**：BCEWithLogitsLoss + DiceLoss（联合优化逐点分类和段重叠度）

**训练参数**：
| 参数 | 值 |
|------|-----|
| Epochs | 200 |
| Batch Size | 16 |
| Optimizer | Adam (lr=1e-3) |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=5) |
| Val Split | 20% |

### 4.3 模型导出

```bash
python export_onnx.py
```

导出为 `cpp_demo/model.onnx`（自包含，无外部数据依赖）。

### 4.4 训练评估

```bash
python visualize.py
```

生成 `unet1d_output/loss_curve.png` 和 `predictions.png`，输出验证集指标（Accuracy, Precision, Recall, F1, IoU）。

### 4.5 C++ 独立推理

```bash
cd cpp_demo
# 编译（如需要）
build.bat

# 运行
onet1d_infer.exe model.onnx data.txt [threshold] [close_r]
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `threshold` | 分类阈值 | 0.5 |
| `close_r` | 闭操作半径（0=禁用） | 5 |

**输出**：`data.txt.predictions.csv`

```csv
time,Left_X,Left_Y,prediction_X,label_X,prediction_Y,label_Y
15.0864,-2.3148,-21.2144,0.0356,0,0.0021,0
...
```

### 4.6 结果可视化

```bash
python cpp_demo/visualize_cpp_result.py predictions.csv
```

生成 6 通道图：Left_X 波形 → Left_Y 波形 → X 概率 → X 标签 → Y 概率 → Y 标签

---

## 5. 模型指标

### 5.1 模型指标（合并数据集，BCE+Dice loss）

| 指标 | 值 |
|------|------|
| 训练样本 | 8,328 窗口 |
| 验证样本 | 2,276 窗口 |
| 逐点 Accuracy | 87.6% |
| Val Acc（训练曲线最优） | 88.0% |

> 说明：逐点 Accuracy 指每个采样点判对的比例。由于正常采样点占绝大多数（约 85%），
> 该指标主要由"正常点判对"贡献，**不能反映异常段的检出能力**；实际使用中本方案存在
> 漏检偏多、结果不连续的问题（详见根目录《方案说明》）。

### 5.2 推理示例（10_1_.dat.txt）

| 通道 | 预测正样本 | 比例 |
|------|-----------|------|
| Left_X | 6,814 | 29.02% |
| Left_Y | 29 | 0.12% |

---

## 6. C++ Demo 详细说明

### 6.1 依赖文件

运行时需以下 3 个文件在同一目录：

| 文件 | 说明 |
|------|------|
| `onet1d_infer.exe` | 推理程序 |
| `onnxruntime.dll` | ONNX Runtime 运行库 |
| `model.onnx` | ONNX 模型 |

### 6.2 推理流程

```
data.txt → Parse(47列→提取time/Left_X/Left_Y)
        → Z-score 归一化 (按整文件统计 mean/std)
        → 滑动窗口: window=512, stride=256
        → ONNX 推理: input(1,1,512) → output(1,1,512)
        → Sigmoid → 重叠平均合并
        → 后处理: Open(r=2) 去噪 + Close(r=5) 填缝
        → 输出 CSV
```

### 6.3 后处理算法

```
腐蚀 (Erode):  窗口内任意0 → 当前位置=0 → 缩小白色区域
膨胀 (Dilate): 窗口内任意1 → 当前位置=1 → 扩大白色区域

开操作 (Open):  先腐蚀再膨胀 → 擦除孤立噪声点 (r=2)
闭操作 (Close): 先膨胀再腐蚀 → 填补小间隙 (r=可配置)
```

### 6.4 编译说明

```batch
cd cpp_demo
build.bat
```

`build.bat` 自动查找 VS2022/VS2019，设置 x64 编译环境，执行：

```
cl /EHsc /utf-8 /I. onet1d_infer.cpp /Fe:onet1d_infer.exe
```

---

## 7. 添加新数据

### 7.1 数据目录结构

```
new_batch/
├── subject_dir/
│   ├── 9_1_.dat.txt
│   ├── 10_1_.dat.txt
│   └── ...
└── .vngmark-selections.json
```

### 7.2 配置步骤

1. 将数据放入项目目录（如 `datav3/`）
2. 编辑 `prepare_data.py`，在 `SOURCES` 列表添加：

```python
SOURCES = [
    {"base": "../datav2", "annotation": "../datav2/.vngmark-selections.json"},
    {"base": "../data3/convert-05", "annotation": "../data3/convert-05/.vngmark-selections.json"},
    {"base": "../data3/convert-06", "annotation": "../data3/convert-06/.vngmark-selections.json"},
    {"base": "../datav3", "annotation": "../datav3/.vngmark-selections.json"},  # 新增
]
```

3. 重新执行：`prepare_data.py` → `train.py` → `export_onnx.py`

---

## 8. 环境依赖

```bash
pip install torch numpy pandas matplotlib onnxruntime onnx scikit-learn
```

---

## 9. 文件清单

| 文件 | 用途 |
|------|------|
| `prepare_data.py` | 数据预处理 |
| `train.py` | 模型训练 |
| `unet1d.py` | U-Net 1D 模型定义 |
| `export_onnx.py` | 导出 ONNX |
| `visualize.py` | 训练结果可视化 |
| `visualize_data.py` | 数据预览 |
| `eval_merge.py` | 后处理评估 |
| `plot_left_xy.py` | 批量波形图生成 |
| `cpp_demo/onet1d_infer.cpp` | C++ 推理源码 |
| `cpp_demo/onet1d_infer.exe` | C++ 推理可执行文件 |
| `cpp_demo/build.bat` | C++ 编译脚本 |
| `cpp_demo/model.onnx` | 导出模型 (10.3 MB) |
| `cpp_demo/onnxruntime.dll` | ONNX Runtime 库 (15.4 MB) |
| `cpp_demo/visualize_cpp_result.py` | 结果可视化 |
| `unet1d_data/train.npz` | 训练数据 |
| `unet1d_data/val.npz` | 验证数据 |
| `unet1d_output/best_model.pth` | 模型权重 (10.4 MB) |
